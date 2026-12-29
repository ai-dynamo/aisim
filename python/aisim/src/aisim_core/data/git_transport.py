# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read dataset files with ``git`` and ``git-lfs`` instead of one Hub request per file.

A Hugging Face dataset repository is a git repository. The Hub limits the number of requests, not the bytes
(anonymous: 3,000 ``/resolve/`` requests per five minutes per IP address), and the Hub client spends at least one
such request on every file. The op-latency data is about 4,400 files, so a cold download cannot finish inside one
window. Git moves files in bulk:

* one shallow fetch of the pinned commit brings all non-LFS files and LFS pointers, even for unselected paths;
* ``git lfs fetch`` asks the Hub for download addresses 100 files at a time and reads the files from the CDN.

:class:`GitTransport` implements :class:`~aisim_core.data.fetch.Transport` on top of that:

* Nothing is checked out. Files are read from the object store (``git cat-file``), so a repository cannot place a
  file, a link or a hook on the local disk. The scratch repository lives in the temporary directory and is removed
  with the transport; it holds the pack and the LFS files read so far. A process that is killed cannot remove its
  own, so each new scratch repository first removes those whose process is gone.
* Bytes are verified where they always were: the cache checks size, SHA-256 and the Parquet schema of every file
  before it is installed. This module adds no trust in what git returns.
* :meth:`GitTransport.prefetch` is the bulk step. A caller that is about to open many files names them first, so
  their LFS files arrive in a few batches. ``open_file`` still works without it, one file at a time.
* Bounded plans read uncached metadata individually through the fallback before any pack transfer. Git alone
  needs cached metadata or an already fetched commit because a shallow fetch includes unrelated blobs.
* With a ``fallback`` transport, a git failure is reported once on standard error and every later call uses the
  fallback. Without one, the failure is a :class:`~aisim_core.data.fetch.TransferError`.

Credentials are the standard Hugging Face ones. The token goes to git through its environment, never on a command
line, and is never stored or printed here.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

from aisim_core.data.fetch import (
    _CHUNK,
    _FULL_SHA,
    _METADATA_CAP_BYTES,
    DATASET_INDEX_PATH,
    IntegrityError,
    RevisionError,
    TransferError,
    Transport,
    _check_repo,
)

try:
    import fcntl
except ImportError:  # Windows: scratch repositories of killed processes are not swept
    fcntl = None

ENDPOINT_ENV = "HF_ENDPOINT"
DEFAULT_ENDPOINT = "https://huggingface.co"

_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1\n"
_POINTER_MAX_BYTES = 1024
_POINTER_OID = re.compile(rb"^oid sha256:([0-9a-f]{64})$", re.MULTILINE)
_POINTER_SIZE = re.compile(rb"^size (\d+)$", re.MULTILINE)
# ``git lfs fetch --include`` takes comma-separated gitignore patterns. A path made of these characters only is its
# own pattern; any other path is left to the fallback rather than escaped.
_INCLUDE_SAFE = re.compile(r"^[A-Za-z0-9._/+=@~-]+$")
# Bytes of include patterns per ``git lfs fetch`` call, far below the operating system's limit for one argument.
_INCLUDE_BYTES = 32_000
# A scratch repository is ``<temporary directory>/aisim-git-<random>``. Its process holds a lock on the file below for
# as long as it lives; the kernel releases the lock when the process ends, however it ends.
_SCRATCH_PREFIX = "aisim-git-"
_LOCK_NAME = "aisim.lock"
# A scratch repository younger than this is never swept: its process may not hold the lock yet.
_SWEEP_MIN_AGE_S = 300
# Variables that would point git at another repository (set, for example, inside a git hook).
_REPOSITORY_ENV = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_NAMESPACE",
)


def git_available() -> bool:
    """True when both ``git`` and ``git-lfs`` are on ``PATH``."""
    return shutil.which("git") is not None and shutil.which("git-lfs") is not None


class _GitError(Exception):
    """A git command failed, or git cannot serve this request. Never leaves this module."""


class _UnsupportedPathError(_GitError):
    """Git cannot name this path (in a commit or in an include pattern); only this file goes to the fallback."""


def _plain(path: str) -> bool:
    """True when git reads ``<commit>:<path>`` as a file of the commit.

    A line break would split the request to ``git cat-file``, and a leading ``./`` or ``../`` means "relative to the
    work tree", which a bare repository does not have: git ends the reader process instead of answering.
    """
    return not ("\n" in path or "\0" in path or path.startswith(("./", "../")))


def _pointer(blob: bytes) -> tuple[str, int] | None:
    """``(sha256, size)`` if ``blob`` is a Git LFS pointer, else ``None``."""
    if len(blob) > _POINTER_MAX_BYTES or not blob.startswith(_POINTER_PREFIX):
        return None
    oid, size = _POINTER_OID.search(blob), _POINTER_SIZE.search(blob)
    if oid is None or size is None:
        return None
    return oid.group(1).decode(), int(size.group(1))


def _chunks(data: bytes) -> Iterator[bytes]:
    for start in range(0, len(data), _CHUNK):
        yield data[start : start + _CHUNK]


def _dispose(root: str, readers: dict[bool, subprocess.Popen], held: list) -> None:
    for reader in readers.values():
        try:
            reader.kill()
            reader.wait(timeout=10)
        except (OSError, subprocess.SubprocessError):
            pass
    for lock in held:
        try:
            lock.close()
        except OSError:
            pass
    shutil.rmtree(root, ignore_errors=True)


def _sweep(parent: Path) -> None:
    """Remove the scratch repositories in ``parent`` whose process is gone (killed before it could clean up)."""
    if fcntl is None:
        return
    try:
        entries = [entry for entry in parent.iterdir() if entry.name.startswith(_SCRATCH_PREFIX)]
    except OSError:
        return
    now = time.time()
    for entry in entries:
        try:
            if now - entry.stat().st_mtime < _SWEEP_MIN_AGE_S:
                continue
            with (entry / _LOCK_NAME).open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # fails while the owner lives
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:  # in use, another user's, or already gone
            continue


class _Mirror:
    """A bare scratch repository for one dataset: its fetched commits and the LFS files read from them."""

    def __init__(self, url: str, env: Mapping[str, str]):
        self.url = url
        self._env = dict(env)
        _sweep(Path(tempfile.gettempdir()))
        self.root = Path(tempfile.mkdtemp(prefix=_SCRATCH_PREFIX))
        self._readers: dict[bool, subprocess.Popen] = {}  # body reader and header-only size reader
        self._held: list = []
        self._finalizer = weakref.finalize(self, _dispose, str(self.root), self._readers, self._held)
        if fcntl is not None:
            lock = (self.root / _LOCK_NAME).open("wb")
            self._held.append(lock)
            fcntl.flock(lock, fcntl.LOCK_EX)
        self._commits: set[str] = set()
        self._ready = False
        self._network = threading.RLock()  # one fetch at a time
        self._reading = threading.Lock()  # one request on the cat-file pipe at a time
        # Explicit settings, so the user's git configuration cannot redirect, filter or prompt for this transfer.
        self._options = (
            "-c",
            "credential.helper=",
            "-c",
            "gc.auto=0",
            "-c",
            "lfs.fetchexclude=",
            "-c",
            "http.lowSpeedLimit=1000",
            "-c",
            "http.lowSpeedTime=120",
        )

    def _command(self, *args: str) -> list[str]:
        return ["git", *self._options, f"--git-dir={self.root}", *args]

    def git(self, *args: str) -> bytes:
        return _run(self._command(*args), self._env)

    def _prepare(self) -> None:
        if not self._ready:
            _run(["git", "init", "--bare", "--template=", "--quiet", str(self.root)], self._env)
            self.git("remote", "add", "origin", self.url)
            # The repository's own setting outranks a user-wide ``lfs.storage``, which would put the files elsewhere.
            # A relative value is resolved inside the repository that reads it, so a ``file://`` remote, whose helper
            # inherits this repository's settings, still finds its own files.
            self.git("config", "lfs.storage", "lfs")
            self._ready = True

    def has_commit(self, sha: str) -> bool:
        return sha in self._commits

    def ensure_commit(self, sha: str) -> None:
        """Fetch ``sha`` (all its Git blobs, including LFS pointers) unless it is already here."""
        if sha in self._commits:
            return
        if not _FULL_SHA.fullmatch(sha):
            raise _GitError(f"git can only fetch a full commit SHA, got {sha!r}")
        with self._network:
            if sha in self._commits:
                return
            self._prepare()
            self.git("fetch", "--quiet", "--depth=1", "--no-tags", "origin", f"+{sha}:refs/aisim/{sha}")
            self._commits.add(sha)

    def blob(self, sha: str, path: str, *, max_bytes: int | None = None) -> bytes | None:
        """Bytes of ``path`` at ``sha`` as git stores them (an LFS file is its pointer); ``None`` if absent."""
        return self._query(sha, path, max_bytes=max_bytes)

    def blob_size(self, sha: str, path: str) -> int | None:
        """Size from the object header, without reading a body (an LFS file reports its pointer's size)."""
        return self._query(sha, path, size_only=True)

    def _query(
        self, sha: str, path: str, *, size_only: bool = False, max_bytes: int | None = None
    ) -> bytes | int | None:
        if not _plain(path):
            raise _UnsupportedPathError("git cannot read this path from a commit")
        with self._reading:
            try:
                reader = self._reader(size_only=size_only)
                reader.stdin.write(f"{sha}:{path}\n".encode())
                reader.stdin.flush()
                header = reader.stdout.readline()
                if not header:
                    raise OSError("the process ended")
                if header.endswith(b" missing\n"):
                    return None
                _, kind, size = header.rsplit(b" ", 2)
                size = int(size)
                if kind != b"blob":
                    if not size_only:
                        self._stop_reader()
                    return None
                if size_only:
                    return size
                if max_bytes is not None and size > max_bytes:
                    self._stop_reader()  # do not drain the rejected body; the next request starts a fresh pipe
                    raise IntegrityError(path, f"metadata is {size} bytes, over the {max_bytes}-byte cap")
                data = reader.stdout.read(size)
                reader.stdout.read(1)  # the line feed that ends every object
            except (OSError, ValueError) as exc:
                self._stop_reader()  # the pipe is out of step: the next call starts a new process
                raise _GitError(f"git cat-file failed: {exc}") from exc
        return data

    def _stop_reader(self) -> None:
        for reader in self._readers.values():
            try:
                reader.kill()
                reader.wait(timeout=10)
            except (OSError, subprocess.SubprocessError):
                pass
        self._readers.clear()

    def _reader(self, *, size_only: bool = False) -> subprocess.Popen:
        if size_only in self._readers and self._readers[size_only].poll() is None:
            return self._readers[size_only]
        try:
            reader = subprocess.Popen(
                self._command("cat-file", "--batch-check" if size_only else "--batch"),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=self._env,
            )
        except OSError as exc:
            raise _GitError(f"cannot start git: {exc}") from exc
        self._readers[size_only] = reader
        return reader

    def object_path(self, oid: str) -> Path:
        return self.root / "lfs" / "objects" / oid[:2] / oid[2:4] / oid

    def has_object(self, oid: str, size: int) -> bool:
        try:
            return self.object_path(oid).stat().st_size == size
        except OSError:
            return False

    def lfs_fetch(self, sha: str, wanted: Mapping[str, tuple[str, int]]) -> None:
        """Download the LFS files of ``wanted`` (``{path: (sha256, size)}``) that are not here yet."""
        with self._network:
            missing = sorted(path for path, (oid, size) in wanted.items() if not self.has_object(oid, size))
            batch: list[str] = []
            used = 0
            for path in [*missing, None]:
                if batch and (path is None or used + len(path) + 1 > _INCLUDE_BYTES):
                    self.git("lfs", "fetch", "origin", sha, f"--include={','.join(batch)}")
                    batch, used = [], 0
                if path is not None:
                    batch.append(path)
                    used += len(path) + 1
            absent = [path for path in missing if not self.has_object(*wanted[path])]
        if absent:
            raise _GitError(f"git lfs fetch did not download {len(absent)} file(s), first {absent[0]}")


def _run(command: Sequence[str], env: Mapping[str, str]) -> bytes:
    try:
        done = subprocess.run(command, env=dict(env), capture_output=True, check=False)
    except OSError as exc:
        raise _GitError(f"cannot run git: {exc}") from exc
    if done.returncode != 0:
        lines = [line.strip() for line in done.stderr.decode(errors="replace").splitlines() if line.strip()]
        verb = next((arg for arg in command[1:] if not arg.startswith("-") and "=" not in arg), "git")
        raise _GitError(f"git {verb} exited {done.returncode}: {(lines[-1] if lines else 'no message')[:300]}")
    return done.stdout


class GitTransport:
    """Hugging Face dataset transport over ``git`` and ``git-lfs``; see the module docstring.

    ``token=None`` uses the token ``huggingface_hub`` would send (``HF_TOKEN`` or a saved login), unless
    ``HF_HUB_DISABLE_IMPLICIT_TOKEN`` is enabled; ``token=False`` sends no credential. An explicit token string or
    ``token=True`` still opts into authentication. ``endpoint`` defaults to ``HF_ENDPOINT``, then
    ``https://huggingface.co``.
    """

    label = "git"

    def __init__(
        self,
        token: str | bool | None = None,
        *,
        fallback: Transport | None = None,
        endpoint: str | None = None,
    ):
        self._token = token
        self._fallback = fallback
        self._endpoint = (endpoint or os.environ.get(ENDPOINT_ENV) or DEFAULT_ENDPOINT).rstrip("/")
        self._lock = threading.Lock()
        self._mirrors: dict[str, _Mirror] = {}
        self._failure: str | None = None  # set by the first git failure; later calls go straight to the fallback

    # ------------------------------------------------------------------ Transport

    def resolve_revision(self, repo: str, revision: str) -> str:
        if self._failure is None:
            try:
                sha = self._ls_remote(repo, revision)
            except _GitError as exc:
                self._fail(exc)
            else:
                if sha is not None:
                    return sha
        if self._fallback is None:
            raise RevisionError(f"{repo}@{revision} is not a branch or tag git can resolve")
        return self._fallback.resolve_revision(repo, revision)

    def _has_commit(self, repo: str, sha: str) -> bool:
        with self._lock:
            mirror = self._mirrors.get(repo)
            return mirror is not None and mirror.has_commit(sha)

    def metadata_transport(self, repo: str, sha: str) -> Transport:
        """Read metadata without fetching unselected blobs before a budget decision."""
        if self._failure is None and self._has_commit(repo, sha):
            return self
        if self._fallback is None:
            raise TransferError(
                "Git-only downloads with a byte limit (including automatic data loading) need cached metadata; "
                "use AISIM_DATA_TRANSPORT=auto to read metadata before fetching the commit"
            )
        return self._fallback

    def file_size(self, repo: str, sha: str, path: str) -> int | None:
        """Probe an existing commit without fetching a pack or any LFS payloads."""
        if self._failure is None:
            if not self._has_commit(repo, sha):
                return None
            try:
                size = self._mirror(repo).blob_size(sha, path)
                if size is None or size > _POINTER_MAX_BYTES:
                    return size
                # Only small objects can be LFS pointers. Never read a large ordinary blob to measure it.
                blob = self._blob(repo, sha, path, max_bytes=_POINTER_MAX_BYTES)
            except _UnsupportedPathError:
                pass  # only the fallback can tell
            except _GitError as exc:
                self._fail(exc)
            except TransferError:
                return None  # not in the commit: opening the file reports it
            else:
                pointer = _pointer(blob)
                return size if pointer is None else pointer[1]
        probe = getattr(self._fallback, "file_size", None)
        return None if probe is None else probe(repo, sha, path)

    def open_metadata(self, repo: str, sha: str, path: str, *, max_bytes: int) -> Iterator[bytes]:
        """Refuse oversized metadata at its object header, before buffering a Git blob or fetching LFS bytes."""
        return self.open_file(repo, sha, path, max_bytes=max_bytes)

    def open_file(self, repo: str, sha: str, path: str, *, max_bytes: int | None = None) -> Iterator[bytes]:
        if self._failure is None:
            try:
                source = self._read(repo, sha, path, max_bytes=max_bytes)
            except _UnsupportedPathError as exc:
                if self._fallback is None:
                    raise TransferError(f"{path}: {exc}") from exc
            except _GitError as exc:
                self._fail(exc)
            else:
                if isinstance(source, bytes):
                    yield from _chunks(source)
                else:
                    with source.open("rb") as stream:
                        while chunk := stream.read(_CHUNK):
                            yield chunk
                return
        yield from self._fallback.open_file(repo, sha, path)

    def prefetch(self, repo: str, sha: str, paths: Iterable[str]) -> None:
        """Download the LFS files among ``paths`` in bulk, so ``open_file`` finds them locally.

        Optional for callers: a file that was not named here is fetched when it is opened. A path git cannot name
        in an include pattern is skipped and served by ``open_file`` through the fallback.
        """
        if self._failure is not None:
            return
        try:
            mirror = self._mirror(repo)
            mirror.ensure_commit(sha)
            wanted: dict[str, tuple[str, int]] = {}
            for path in paths:
                if not (_INCLUDE_SAFE.fullmatch(path) and _plain(path)):
                    continue
                size = mirror.blob_size(sha, path)
                if size is None or size > _POINTER_MAX_BYTES:
                    continue  # only LFS pointers need a bulk transfer; never buffer ordinary artifact bodies
                blob = mirror.blob(sha, path)
                pointer = None if blob is None else _pointer(blob)
                if pointer is not None:
                    wanted[path] = pointer
            if wanted:
                mirror.lfs_fetch(sha, wanted)
        except _GitError as exc:
            self._fail(exc)

    # ------------------------------------------------------------------ git

    def _blob(self, repo: str, sha: str, path: str, *, max_bytes: int | None = None) -> bytes:
        mirror = self._mirror(repo)
        mirror.ensure_commit(sha)
        blob = mirror.blob(sha, path, max_bytes=max_bytes)
        if blob is None:
            raise TransferError(f"{path}: not in {repo}@{sha}")
        return blob

    def _read(self, repo: str, sha: str, path: str, *, max_bytes: int | None = None) -> bytes | Path:
        """The bytes of a small file, or the local path of a downloaded LFS file."""
        if path == DATASET_INDEX_PATH:
            max_bytes = _METADATA_CAP_BYTES if max_bytes is None else min(max_bytes, _METADATA_CAP_BYTES)
        # A small metadata payload can have a larger LFS pointer. Inspect at most that fixed overhead first.
        blob_limit = None if max_bytes is None else max(max_bytes, _POINTER_MAX_BYTES)
        blob = self._blob(repo, sha, path, max_bytes=blob_limit)
        pointer = _pointer(blob)
        size = len(blob) if pointer is None else pointer[1]
        if max_bytes is not None and size > max_bytes:
            raise IntegrityError(path, f"metadata is {size} bytes, over the {max_bytes}-byte cap")
        if pointer is None:
            return blob
        mirror = self._mirror(repo)
        if not mirror.has_object(*pointer):
            if not _INCLUDE_SAFE.fullmatch(path):
                raise _UnsupportedPathError("git lfs cannot select this path")
            mirror.lfs_fetch(sha, {path: pointer})
        return mirror.object_path(pointer[0])

    def _ls_remote(self, repo: str, revision: str) -> str | None:
        """The commit a branch, tag or full ref names on the remote; ``None`` when it names none of them."""
        if not revision or any(c in revision for c in " \t\n\0~^:?*[\\"):
            return None
        if revision.startswith("refs/tags/"):
            refs = (f"{revision}^{{}}", revision)
        elif revision.startswith("refs/"):
            refs = (revision,)
        else:
            refs = (f"refs/heads/{revision}", f"refs/tags/{revision}^{{}}", f"refs/tags/{revision}")
        out = _run(["git", "-c", "credential.helper=", "ls-remote", "--", self._url(repo), *refs], self._environment())
        found = dict(reversed(line.split("\t", 1)) for line in out.decode().splitlines() if "\t" in line)
        return next((found[ref] for ref in refs if _FULL_SHA.fullmatch(found.get(ref, ""))), None)

    def _url(self, repo: str) -> str:
        _check_repo(repo)
        return f"{self._endpoint}/datasets/{repo}"

    def _mirror(self, repo: str) -> _Mirror:
        with self._lock:
            mirror = self._mirrors.get(repo)
            if mirror is None:
                mirror = self._mirrors[repo] = _Mirror(self._url(repo), self._environment())
            return mirror

    def _environment(self) -> dict[str, str]:
        env = {name: value for name, value in os.environ.items() if name not in _REPOSITORY_ENV}
        env.update(GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="")  # never wait for a person
        token = self._resolved_token()
        if token:
            # Configuration from the environment (git 2.31 and later) keeps the token off every command line.
            declared = env.get("GIT_CONFIG_COUNT", "")
            count = int(declared) if declared.isdigit() else 0
            credential = base64.b64encode(f"aisim:{token}".encode()).decode()
            env[f"GIT_CONFIG_KEY_{count}"] = f"http.{self._endpoint}/.extraheader"
            env[f"GIT_CONFIG_VALUE_{count}"] = f"Authorization: Basic {credential}"
            env["GIT_CONFIG_COUNT"] = str(count + 1)
        return env

    def _resolved_token(self) -> str | None:
        if self._token is False:
            return None
        if isinstance(self._token, str):
            return self._token
        if self._token is None and os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").upper() in (
            "1",
            "ON",
            "YES",
            "TRUE",
        ):
            return None
        try:
            from huggingface_hub import get_token
        except ImportError:
            return None
        return get_token()

    def _fail(self, exc: _GitError) -> None:
        """Without a fallback, raise. With one, switch to it for good and say so once."""
        if self._fallback is None:
            raise TransferError(f"git transfer failed: {exc}") from exc
        with self._lock:
            first = self._failure is None
            self._failure = str(exc)
        if first:
            print(f"aisim: git download failed ({exc}); using the Hugging Face Hub client instead", file=sys.stderr)
