# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The git transport against a local repository served over ``file://``: no network, real git and git-lfs."""

import base64
import gc
import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from aisim_core.data import fetch as fetch_module
from aisim_core.data import git_transport
from aisim_core.data.fetch import (
    BudgetExceededError,
    Cache,
    HfTransport,
    IntegrityError,
    RevisionError,
    Selection,
    TransferError,
    default_transport,
    fetch,
)
from aisim_core.data.git_transport import GitTransport, git_available

from .test_fetch import REPO, NoNetwork, build_repo

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(not git_available(), reason="needs the git and git-lfs commands"),
]

# The helper commands that build the remote ignore the machine's git configuration (signing, hooks, templates).
_HELPER_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
}


def _git(cwd: Path, *args: str) -> str:
    env = {name: value for name, value in os.environ.items() if name not in git_transport._REPOSITORY_ENV}
    env.update(_HELPER_ENV)
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


class LocalHub:
    """A stand-in for the Hub: one bare repository at ``<root>/datasets/<repo>`` with its LFS files beside it."""

    def __init__(self, root: Path):
        self.bare = root / "datasets" / REPO
        self.work = root / "work"
        self.bare.mkdir(parents=True)
        self.work.mkdir()
        _git(self.bare, "init", "--bare", "--quiet")
        _git(self.work, "init", "--quiet")
        self.endpoint = f"file://{root}"

    def commit(self, files: dict[str, bytes], lfs=lambda path: path.endswith(".parquet"), branch: str = "main") -> str:
        """Commit ``files`` (LFS files as pointers, their bytes stored on the remote) and return the commit SHA."""
        for path, data in files.items():
            target = self.work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if lfs(path):
                oid = hashlib.sha256(data).hexdigest()
                stored = self.bare / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
                stored.parent.mkdir(parents=True, exist_ok=True)
                stored.write_bytes(data)
                data = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(data)}\n".encode()
            target.write_bytes(data)
        _git(self.work, "add", "--all")
        _git(self.work, "commit", "--quiet", "--message", "data")
        _git(self.work, "push", "--quiet", str(self.bare), f"HEAD:refs/heads/{branch}")
        return _git(self.work, "rev-parse", "HEAD")

    def tag(self, name: str, annotated: bool = False) -> None:
        _git(self.work, "tag", *(["--annotate", "--message", name] if annotated else []), name)
        _git(self.work, "push", "--quiet", str(self.bare), f"refs/tags/{name}")


class Recorder:
    """A fallback transport that records what reaches it."""

    def __init__(self, files=None, refs=None):
        self.files, self.refs = files or {}, refs or {}
        self.opened: list[str] = []
        self.resolved: list[str] = []

    def resolve_revision(self, repo, revision):
        self.resolved.append(revision)
        return self.refs[revision]

    def open_file(self, repo, sha, path):
        self.opened.append(path)
        yield self.files[path]


FILES = {
    "catalog/dataset.json": b'{"name": "dataset"}',
    "data/a/one.parquet": b"first parquet " * 400,
    "data/a/two.parquet": b"second parquet " * 300,
    "data/b/three.parquet": b"third parquet " * 200,
    "data/b/notes.yaml": b"note: small\n",
}
LFS_PATHS = sorted(path for path in FILES if path.endswith(".parquet"))


@pytest.fixture
def hub(tmp_path):
    return LocalHub(tmp_path / "hub")


@pytest.fixture
def commands(monkeypatch):
    """Every git command the transport runs, in order."""
    seen: list[list[str]] = []
    real = git_transport._run

    def run(command, env):
        seen.append(list(command))
        return real(command, env)

    monkeypatch.setattr(git_transport, "_run", run)
    return seen


def _lfs_fetches(commands) -> list[list[str]]:
    return [command for command in commands if "lfs" in command and "fetch" in command]


def _read(transport, sha, path) -> bytes:
    return b"".join(transport.open_file(REPO, sha, path))


def test_every_file_comes_from_git_and_none_from_the_fallback(hub, commands):
    sha = hub.commit(FILES)
    fallback = Recorder()
    transport = GitTransport(token=False, fallback=fallback, endpoint=hub.endpoint)

    transport.prefetch(REPO, sha, list(FILES))

    assert {path: _read(transport, sha, path) for path in FILES} == FILES
    assert fallback.opened == [] and fallback.resolved == []
    # One fetch of the commit and one bulk LFS fetch: the request count does not grow with the number of files.
    assert [c[-1] for c in commands if "fetch" in c and "lfs" not in c] == [f"+{sha}:refs/aisim/{sha}"]
    assert [c[-1] for c in _lfs_fetches(commands)] == ["--include=" + ",".join(LFS_PATHS)]


def test_a_file_that_was_not_prefetched_is_fetched_when_opened(hub, commands):
    sha = hub.commit(FILES)
    transport = GitTransport(token=False, endpoint=hub.endpoint)

    assert _read(transport, sha, "data/a/two.parquet") == FILES["data/a/two.parquet"]
    assert _read(transport, sha, "data/a/two.parquet") == FILES["data/a/two.parquet"]  # already local: no second fetch

    assert [c[-1] for c in _lfs_fetches(commands)] == ["--include=data/a/two.parquet"]


def test_a_long_file_list_is_split_and_still_complete(hub, commands, monkeypatch):
    sha = hub.commit(FILES)
    monkeypatch.setattr(git_transport, "_INCLUDE_BYTES", 40)  # room for two of the three paths
    transport = GitTransport(token=False, endpoint=hub.endpoint)

    transport.prefetch(REPO, sha, list(FILES))

    assert [c[-1] for c in _lfs_fetches(commands)] == [
        "--include=data/a/one.parquet,data/a/two.parquet",
        "--include=data/b/three.parquet",
    ]
    assert all(_read(transport, sha, path) == FILES[path] for path in LFS_PATHS)
    assert len(_lfs_fetches(commands)) == 2


def test_concurrent_readers_get_the_right_bytes(hub):
    sha = hub.commit(FILES)
    transport = GitTransport(token=False, endpoint=hub.endpoint)
    paths = list(FILES) * 8

    with ThreadPoolExecutor(max_workers=16) as pool:
        read = list(pool.map(lambda path: _read(transport, sha, path), paths))

    assert read == [FILES[path] for path in paths]


def test_file_size_never_fetches_a_commit(hub, commands):
    sha = hub.commit(FILES)
    transport = GitTransport(token=False, endpoint=hub.endpoint)

    assert transport.file_size(REPO, sha, "catalog/dataset.json") is None
    assert not commands
    assert _read(transport, sha, "catalog/dataset.json") == FILES["catalog/dataset.json"]
    assert transport.file_size(REPO, sha, "data/a/one.parquet") == len(FILES["data/a/one.parquet"])
    assert transport.file_size(REPO, sha, "catalog/dataset.json") == len(FILES["catalog/dataset.json"])
    assert transport.file_size(REPO, sha, "no/such/file") is None
    assert _lfs_fetches(commands) == []


def test_resolve_revision_reads_branches_and_tags(hub):
    first = hub.commit(FILES)
    hub.tag("v1")
    second = hub.commit({"data/b/notes.yaml": b"note: changed\n"})
    hub.tag("v2", annotated=True)
    transport = GitTransport(token=False, endpoint=hub.endpoint)

    assert transport.resolve_revision(REPO, "main") == second
    assert transport.resolve_revision(REPO, "refs/heads/main") == second
    assert transport.resolve_revision(REPO, "v1") == first
    assert transport.resolve_revision(REPO, "refs/tags/v1") == first
    assert transport.resolve_revision(REPO, "v2") == second  # the commit an annotated tag points at, not the tag object
    assert transport.resolve_revision(REPO, "refs/tags/v2") == second
    with pytest.raises(RevisionError, match="not a branch or tag"):
        transport.resolve_revision(REPO, "no-such-branch")


def test_a_revision_git_cannot_name_is_left_to_the_fallback(hub):
    hub.commit(FILES)
    fallback = Recorder(refs={"abc1234": "c" * 40})
    transport = GitTransport(token=False, fallback=fallback, endpoint=hub.endpoint)

    assert transport.resolve_revision(REPO, "abc1234") == "c" * 40  # a short SHA: only the Hub can expand it
    assert transport._failure is None  # git itself did not fail, so files still come from git


def test_a_file_the_commit_does_not_have_is_an_error_not_a_fallback(hub):
    sha = hub.commit(FILES)
    fallback = Recorder(files={"data/none.parquet": b"from the hub"})
    transport = GitTransport(token=False, fallback=fallback, endpoint=hub.endpoint)

    with pytest.raises(TransferError, match="data/none.parquet: not in"):
        _read(transport, sha, "data/none.parquet")
    assert fallback.opened == []


def test_a_git_failure_switches_to_the_fallback_once_and_says_so(tmp_path, commands, capsys):
    fallback = Recorder(files=FILES, refs={"main": "d" * 40})
    transport = GitTransport(token=False, fallback=fallback, endpoint=f"file://{tmp_path / 'nowhere'}")
    sha = "d" * 40

    transport.prefetch(REPO, sha, list(FILES))
    attempted = len(commands)
    assert attempted > 0
    assert _read(transport, sha, "data/a/one.parquet") == FILES["data/a/one.parquet"]
    assert transport.resolve_revision(REPO, "main") == sha
    assert _read(transport, sha, "data/b/notes.yaml") == FILES["data/b/notes.yaml"]

    assert len(commands) == attempted  # git is not tried again after it failed
    assert fallback.opened == ["data/a/one.parquet", "data/b/notes.yaml"]
    assert capsys.readouterr().err.count("git download failed") == 1


def test_a_git_failure_without_a_fallback_is_a_transfer_error(tmp_path):
    transport = GitTransport(token=False, endpoint=f"file://{tmp_path / 'nowhere'}")

    for _ in range(2):  # the same typed error every time, never an attribute error on a missing fallback
        with pytest.raises(TransferError, match="git transfer failed"):
            _read(transport, "e" * 40, "catalog/dataset.json")
    with pytest.raises(TransferError, match="git transfer failed"):
        transport.prefetch(REPO, "e" * 40, ["catalog/dataset.json"])
    with pytest.raises(TransferError, match="git transfer failed"):
        transport.resolve_revision(REPO, "main")


def test_a_size_probe_reaches_the_fallback_once_git_has_failed(tmp_path, capsys):
    class Sized(Recorder):
        def file_size(self, repo, sha, path):
            return len(self.files[path])

    transport = GitTransport(token=False, fallback=Sized(files=FILES), endpoint=f"file://{tmp_path / 'nowhere'}")

    assert transport.file_size(REPO, "d" * 40, "catalog/dataset.json") is None
    assert _read(transport, "d" * 40, "catalog/dataset.json") == FILES["catalog/dataset.json"]
    assert transport.file_size(REPO, "d" * 40, "catalog/dataset.json") == len(FILES["catalog/dataset.json"])
    assert transport.file_size(REPO, "d" * 40, "data/b/notes.yaml") == len(FILES["data/b/notes.yaml"])
    assert capsys.readouterr().err.count("git download failed") == 1


@pytest.mark.parametrize("path", ["./catalog/dataset.json", "../outside.json", "catalog/two\nlines.json"])
def test_a_path_git_cannot_read_from_a_commit_uses_the_fallback_for_that_file_only(hub, path):
    sha = hub.commit(FILES)
    fallback = Recorder(files={path: b"from the fallback"})
    transport = GitTransport(token=False, fallback=fallback, endpoint=hub.endpoint)

    transport.prefetch(REPO, sha, [path, *FILES])
    assert _read(transport, sha, path) == b"from the fallback"
    assert transport.file_size(REPO, sha, path) is None  # this fallback offers no size probe
    # Git would end its reader process on such a path; it was never asked, so the next file still comes from git.
    assert _read(transport, sha, "data/a/one.parquet") == FILES["data/a/one.parquet"]
    assert fallback.opened == [path] and transport._failure is None

    with pytest.raises(TransferError, match="git cannot read this path"):
        _read(GitTransport(token=False, endpoint=hub.endpoint), sha, path)


def test_a_path_git_lfs_cannot_select_uses_the_fallback_for_that_file_only(hub):
    odd = "data/a/x,y.parquet"  # a comma separates include patterns
    files = {**FILES, odd: b"odd parquet " * 100}
    sha = hub.commit(files)
    fallback = Recorder(files={odd: files[odd]})
    transport = GitTransport(token=False, fallback=fallback, endpoint=hub.endpoint)

    transport.prefetch(REPO, sha, list(files))

    assert {path: _read(transport, sha, path) for path in files} == files
    assert fallback.opened == [odd]
    assert transport._failure is None
    with pytest.raises(TransferError, match="cannot select this path"):
        _read(GitTransport(token=False, endpoint=hub.endpoint), sha, odd)


def test_the_token_reaches_git_through_the_environment_only(hub, commands, monkeypatch):
    sha = hub.commit(FILES)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "user.name")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "kept")
    transport = GitTransport(token="hf_secret", endpoint=hub.endpoint)

    env = transport._environment()
    assert _read(transport, sha, "data/a/one.parquet") == FILES["data/a/one.parquet"]

    assert (env["GIT_CONFIG_COUNT"], env["GIT_CONFIG_KEY_0"], env["GIT_CONFIG_VALUE_0"]) == ("2", "user.name", "kept")
    assert env["GIT_CONFIG_KEY_1"] == f"http.{hub.endpoint}/.extraheader"
    assert env["GIT_CONFIG_VALUE_1"].startswith("Authorization: Basic ")
    assert (env["GIT_TERMINAL_PROMPT"], env["GIT_ASKPASS"]) == ("0", "")
    arguments = [argument for command in commands for argument in command]
    assert not any("hf_secret" in argument or "Authorization" in argument for argument in arguments)
    assert "GIT_CONFIG_KEY_1" not in GitTransport(token=False, endpoint=hub.endpoint)._environment()


@pytest.mark.parametrize("disabled", [None, "0", "1", "ON", "yes", "TrUe"])
@pytest.mark.parametrize("token", [None, False, "hf_explicit", True])
@pytest.mark.parametrize("token_source", ["environment", "saved-login"])
def test_git_auth_honors_the_implicit_token_opt_out(hub, monkeypatch, mocker, disabled, token, token_source):
    import huggingface_hub
    from huggingface_hub import constants

    sha = hub.commit({"catalog/dataset.json": FILES["catalog/dataset.json"]})
    monkeypatch.setenv("AISIM_DATA_TRANSPORT", "auto")
    monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)
    if disabled is not None:
        monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", disabled)
    if token_source == "environment":
        monkeypatch.setenv("HF_TOKEN", "hf_implicit")
    else:
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        token_file = hub.work.parent / "token"
        token_file.write_text("hf_implicit")
        monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(token_file))
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    lookup = mocker.spy(huggingface_hub, "get_token")
    run = mocker.spy(git_transport, "_run")
    monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)

    transport = default_transport(token=token)
    assert isinstance(transport, GitTransport)
    assert transport.resolve_revision(REPO, "main") == sha

    implicit_disabled = disabled not in (None, "0")
    if isinstance(token, str):
        expected = token
    elif token is True or (token is None and not implicit_disabled):
        expected = "hf_implicit"
    else:
        expected = None
    assert lookup.call_count == int(expected == "hf_implicit")
    command, env = run.call_args.args
    assert not any("hf_" in argument or "Authorization" in argument for argument in command)
    if expected is None:
        assert "GIT_CONFIG_COUNT" not in env
    else:
        credential = base64.b64encode(f"aisim:{expected}".encode()).decode()
        assert env["GIT_CONFIG_COUNT"] == "1"
        assert env["GIT_CONFIG_KEY_0"] == f"http.{hub.endpoint}/.extraheader"
        assert env["GIT_CONFIG_VALUE_0"] == f"Authorization: Basic {credential}"


def test_fixture_ignores_git_variables_of_an_enclosing_repository(hub, tmp_path, monkeypatch):
    original = hub.commit(FILES)
    index = hub.work / ".git" / "hook-index"
    with monkeypatch.context() as hook:
        hook.setenv("GIT_DIR", str(hub.work / ".git"))
        hook.setenv("GIT_WORK_TREE", str(hub.work))
        hook.setenv("GIT_INDEX_FILE", str(index))
        other = LocalHub(tmp_path / "other")
        sha = other.commit({"note": b"other"})

    assert _git(other.bare, "rev-parse", "refs/heads/main") == sha
    assert _git(hub.work, "rev-parse", "HEAD") == original
    assert not index.exists()


def test_git_variables_of_an_enclosing_repository_are_not_passed_on(hub, monkeypatch):
    sha = hub.commit(FILES)
    monkeypatch.setenv("GIT_DIR", str(hub.work / ".git"))  # as inside a git hook
    monkeypatch.setenv("GIT_WORK_TREE", str(hub.work))
    transport = GitTransport(token=False, endpoint=hub.endpoint)

    assert _read(transport, sha, "data/a/one.parquet") == FILES["data/a/one.parquet"]
    assert not (hub.work / ".git" / "refs" / "aisim").exists()


def test_the_scratch_repository_is_removed_with_the_transport(hub):
    sha = hub.commit(FILES)
    transport = GitTransport(token=False, endpoint=hub.endpoint)
    _read(transport, sha, "data/a/one.parquet")
    mirror = next(iter(transport._mirrors.values()))
    root, reader = mirror.root, mirror._readers[False]
    assert root.is_dir() and reader.poll() is None

    del transport, mirror
    gc.collect()

    assert not root.exists() and reader.poll() is not None


def test_a_scratch_repository_left_by_a_killed_process_is_removed_by_the_next_one(hub, tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")  # the sweep relies on file locks; it is off where they do not exist
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    old = 1_000_000_000  # an mtime far older than the sweep's minimum age

    def leftover(name, age=old):
        root = scratch / f"aisim-git-{name}"
        (root / "lfs").mkdir(parents=True)
        (root / "aisim.lock").write_bytes(b"")
        (root / "lfs" / "object").write_bytes(b"x" * 100)
        if age is not None:
            os.utime(root, (age, age))
        return root

    dead, young, alive, other = leftover("dead"), leftover("young", age=None), leftover("alive"), scratch / "unrelated"
    other.mkdir()
    with (alive / "aisim.lock").open("rb") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # what a live process holds on its own scratch repository

        sha = hub.commit(FILES)
        transport = GitTransport(token=False, endpoint=hub.endpoint)
        assert _read(transport, sha, "data/a/one.parquet") == FILES["data/a/one.parquet"]

        mine = next(iter(transport._mirrors.values())).root
        assert mine.parent == scratch
        # Only the one whose process is gone: not a new one, not one in use, not another program's directory.
        assert not dead.exists()
        assert young.is_dir() and alive.is_dir() and other.is_dir()

        # A second transport in this process does not take the first one's scratch repository, however old it is.
        os.utime(mine, (old, old))
        again = GitTransport(token=False, endpoint=hub.endpoint)
        assert _read(again, sha, "data/a/two.parquet") == FILES["data/a/two.parquet"]
        assert mine.is_dir() and _read(transport, sha, "data/b/three.parquet") == FILES["data/b/three.parquet"]


def _dataset(tmp_path):
    files = build_repo(tmp_path)
    ids = tuple(entry["configuration_id"] for entry in json.loads(files["catalog/fpm.json"])["entries"])
    return files, Selection(category="fpm", configuration_ids=ids)


def test_auto_fetch_cli_downloads_from_git(hub, tmp_path, monkeypatch, capsys):
    from aisim.main import main

    files, selection = _dataset(tmp_path)
    sha = hub.commit(files)
    hub.tag("v2", annotated=True)
    monkeypatch.setenv("AISIM_DATA_TRANSPORT", "auto")
    monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    monkeypatch.setattr(fetch_module, "HfTransport", NoNetwork)
    monkeypatch.delenv("AISIM_DATA_OFFLINE", raising=False)
    monkeypatch.delenv("AISIM_DATA_MAX_BYTES", raising=False)
    cache = tmp_path / "cache"
    args = ["data", "fetch", "--repo", REPO, "--revision", "refs/tags/v2", "--cache-dir", str(cache)]

    assert main([*args, "--category", "fpm", "--configuration", ",".join(selection.configuration_ids)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["plan"]["revision"] == sha
    assert Path(result["root"]) == Cache(cache).commit_root(REPO, sha)
    assert {path: Path(local).read_bytes() for path, local in result["paths"].items()} == files


def test_zero_budget_refuses_uncached_catalog_before_git_fetch(hub, tmp_path, commands):
    files, selection = _dataset(tmp_path)
    sha = hub.commit({**files, "unselected.bin": b"not stored in LFS"})
    transport = GitTransport(token=False, endpoint=hub.endpoint)

    with pytest.raises(BudgetExceededError) as refused:
        fetch(selection, repo=REPO, revision=sha, transport=transport, cache=Cache(tmp_path / "cache"), max_bytes=0)

    assert [file.path for file in refused.value.plan.files] == ["catalog/dataset.json"]
    assert not any("fetch" in command for command in commands)


def test_dry_run_cli_respects_zero_metadata_budget(hub, tmp_path, commands, monkeypatch, capsys):
    from aisim.main import main

    files, selection = _dataset(tmp_path)
    sha = hub.commit(files)
    monkeypatch.setenv("AISIM_DATA_TRANSPORT", "git")
    monkeypatch.setenv("HF_ENDPOINT", hub.endpoint)
    monkeypatch.setenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    monkeypatch.setenv("AISIM_DATA_MAX_BYTES", "0")
    monkeypatch.delenv("AISIM_DATA_OFFLINE", raising=False)
    args = ["data", "fetch", "--dry-run", "--repo", REPO, "--revision", sha, "--cache-dir", str(tmp_path / "cache")]

    assert main([*args, "--category", "fpm", "--configuration", ",".join(selection.configuration_ids)]) == 1
    error = json.loads(capsys.readouterr().err.splitlines()[-1])
    assert error["error"] == "over-budget" and error["max_bytes"] == 0
    assert not any("fetch" in command for command in commands)


def test_unbounded_plan_checks_catalog_pointer_before_lfs_transfer(hub, tmp_path, commands):
    files, selection = _dataset(tmp_path)
    path = "catalog/dataset.json"
    files[path] = (
        "version https://git-lfs.github.com/spec/v1\n"
        f"oid sha256:{'a' * 64}\nsize {fetch_module._METADATA_CAP_BYTES + 1}\n"
    ).encode()
    sha = hub.commit(files)
    transport = GitTransport(token=False, endpoint=hub.endpoint)
    with pytest.raises(IntegrityError, match="metadata"):
        fetch_module.plan(selection, repo=REPO, revision=sha, transport=transport, cache=Cache(tmp_path / "cache"))
    assert not _lfs_fetches(commands)


@pytest.mark.parametrize("limit_kind", ["below_catalog", "below_total", "exact"])
def test_bounded_plan_defers_git_until_accepted(hub, tmp_path, commands, limit_kind):
    files, selection = _dataset(tmp_path)
    sha = hub.commit({**files, "unselected.bin": b"not stored in LFS"})
    metadata = {path: data for path, data in files.items() if not path.endswith(".parquet")}
    fallback = Recorder(files=metadata)
    transport = GitTransport(token=False, fallback=fallback, endpoint=hub.endpoint)
    cache = Cache(tmp_path / "cache")
    total = sum(map(len, files.values()))
    kwargs = dict(repo=REPO, revision=sha, transport=transport, cache=cache)

    if limit_kind == "exact":
        result = fetch(selection, **kwargs, max_bytes=total)
        assert {path: local.read_bytes() for path, local in result.paths.items()} == files
        assert set(fallback.opened) == set(metadata)
        assert len(_lfs_fetches(commands)) == 1
        return

    limit = 1 if limit_kind == "below_catalog" else total - 1
    with pytest.raises(BudgetExceededError):
        fetch(selection, **kwargs, max_bytes=limit)

    assert not any("fetch" in command for command in commands)
    assert not list(cache.root.rglob("*.parquet"))


def test_bounded_git_only_requires_cached_metadata(hub, tmp_path, commands):
    files, selection = _dataset(tmp_path)
    sha = hub.commit(files)
    cache = Cache(tmp_path / "cache")
    transport = GitTransport(token=False, endpoint=hub.endpoint)
    kwargs = dict(repo=REPO, revision=sha, cache=cache, max_bytes=sum(map(len, files.values())))
    with pytest.raises(TransferError, match="metadata"):
        fetch(selection, **kwargs, transport=transport)
    assert not commands

    fetch_module.plan(selection, **kwargs, transport=Recorder(files=files))
    result = fetch(selection, **kwargs, transport=transport)
    assert {path: local.read_bytes() for path, local in result.paths.items()} == files
    assert len(_lfs_fetches(commands)) == 1


def test_fetch_plans_downloads_and_verifies_through_git(hub, tmp_path, commands):
    files, selection = _dataset(tmp_path)
    sha = hub.commit(files)
    fallback = Recorder()
    transport = GitTransport(token=False, fallback=fallback, endpoint=hub.endpoint)

    result = fetch(selection, repo=REPO, revision="main", transport=transport, cache=Cache(tmp_path / "cache"))

    assert result.plan.revision == sha
    assert {path: local.read_bytes() for path, local in result.paths.items()} == files
    assert fallback.opened == [] and fallback.resolved == []
    assert [c[-1] for c in _lfs_fetches(commands)] == ["--include=fpm/m1/data.parquet,fpm/m2/data.parquet"]


def test_bytes_from_git_still_pass_the_cache_checks(hub, tmp_path):
    files, selection = _dataset(tmp_path)
    sha = hub.commit(files)
    transport = GitTransport(token=False, endpoint=hub.endpoint)
    transport.prefetch(REPO, sha, ["fpm/m1/data.parquet"])
    mirror = next(iter(transport._mirrors.values()))
    stored = mirror.object_path(hashlib.sha256(files["fpm/m1/data.parquet"]).hexdigest())
    stored.chmod(0o644)
    stored.write_bytes(bytes(len(files["fpm/m1/data.parquet"])))  # same size, other content

    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        fetch(selection, repo=REPO, revision=sha, transport=transport, cache=Cache(tmp_path / "cache"))


class _Bulk:
    """A fake transport that offers ``prefetch`` and records the order of calls."""

    def __init__(self, files):
        self.files = files
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def resolve_revision(self, repo, revision):
        raise AssertionError("a full SHA needs no resolution")

    def prefetch(self, repo, sha, paths):
        self.calls.append(("prefetch", tuple(paths)))

    def open_file(self, repo, sha, path):
        self.calls.append(("open", (path,)))
        yield self.files[path]


def test_fetch_names_the_uncached_files_before_it_opens_them(tmp_path):
    files, selection = _dataset(tmp_path)
    transport = _Bulk(files)
    cache = Cache(tmp_path / "cache")

    fetch(selection, repo=REPO, revision="a" * 40, transport=transport, cache=cache)

    artifacts = ("fpm/m1/data.parquet", "fpm/m2/data.parquet")
    bulk = [index for index, call in enumerate(transport.calls) if call[0] == "prefetch"]
    assert [transport.calls[index] for index in bulk] == [("prefetch", artifacts)]
    assert [call[1][0] for call in transport.calls[bulk[0] + 1 :]] == list(artifacts)

    transport.calls.clear()  # everything is cached now: nothing to name, nothing to open
    fetch(selection, repo=REPO, revision="a" * 40, transport=transport, cache=cache)
    assert transport.calls == []


@pytest.mark.parametrize(
    "choice,installed,expected",
    [
        (None, True, ("GitTransport", "HfTransport")),
        ("auto", True, ("GitTransport", "HfTransport")),
        ("auto", False, ("HfTransport", None)),
        ("GIT", True, ("GitTransport", None)),
        ("hub", True, ("HfTransport", None)),
    ],
)
def test_default_transport_follows_the_setting(monkeypatch, choice, installed, expected):
    monkeypatch.delenv(fetch_module.TRANSPORT_ENV, raising=False)
    if choice is not None:
        monkeypatch.setenv(fetch_module.TRANSPORT_ENV, choice)
    monkeypatch.setattr(git_transport, "git_available", lambda: installed)

    transport = default_transport(token=False)

    fallback = getattr(transport, "_fallback", None)
    assert (type(transport).__name__, None if fallback is None else type(fallback).__name__) == expected
    assert transport._token is False and (fallback is None or fallback._token is False)


def test_default_transport_rejects_git_without_git_and_an_unknown_setting(monkeypatch):
    monkeypatch.setattr(git_transport, "git_available", lambda: False)
    monkeypatch.setenv(fetch_module.TRANSPORT_ENV, "git")
    with pytest.raises(TransferError, match="needs the git and git-lfs commands"):
        default_transport()
    monkeypatch.setenv(fetch_module.TRANSPORT_ENV, "rsync")
    with pytest.raises(ValueError, match="must be auto, git or hub"):
        default_transport()


def test_tests_run_on_the_hub_client_unless_they_ask_for_git():
    assert os.environ[fetch_module.TRANSPORT_ENV] == "hub"  # the autouse fixture in tests/conftest.py
    assert isinstance(default_transport(), HfTransport)
