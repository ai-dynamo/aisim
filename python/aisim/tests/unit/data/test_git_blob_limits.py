# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded Git metadata reads against real local repositories; git-lfs is not needed."""

import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from aisim_core.data import fetch as fetch_module
from aisim_core.data import git_transport
from aisim_core.data.fetch import Cache, IntegrityError
from aisim_core.data.git_transport import GitTransport

from .test_git_transport import REPO, LocalHub, Recorder, _dataset, _read

pytestmark = [pytest.mark.unit, pytest.mark.skipif(shutil.which("git") is None, reason="needs git")]


@pytest.fixture
def hub(tmp_path):
    return LocalHub(tmp_path / "hub")


@pytest.fixture
def body_reads(monkeypatch):
    """Record actual pipe body reads, so a late planner rejection cannot pass as an early check."""
    reads = []
    original = git_transport._Mirror._reader

    class TrackedStream:
        def __init__(self, stream):
            self.stream = stream

        def read(self, size=-1):
            reads.append(size)
            return self.stream.read(size)

        def __getattr__(self, name):
            return getattr(self.stream, name)

    def reader(self, *args, **kwargs):
        process = original(self, *args, **kwargs)
        if not isinstance(process.stdout, TrackedStream):
            process.stdout = TrackedStream(process.stdout)
        return process

    monkeypatch.setattr(git_transport._Mirror, "_reader", reader)
    return reads


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_plain_catalog_cap_is_checked_before_reading_the_body(hub, tmp_path, monkeypatch, body_reads, warm, delta):
    files, selection = _dataset(tmp_path)
    path = "catalog/dataset.json"
    cap = 4096  # Exercise both sides of the inclusive cap without a large test fixture.
    monkeypatch.setattr(fetch_module, "_METADATA_CAP_BYTES", cap)
    monkeypatch.setattr(git_transport, "_METADATA_CAP_BYTES", cap)
    files[path] = files[path].ljust(cap + delta, b" ")
    sha = hub.commit({**files, "probe.txt": b"still synchronized"}, lfs=lambda path: False)
    fallback = Recorder(files=files)
    transport = GitTransport(token=False, fallback=fallback, endpoint=hub.endpoint)
    if warm:
        transport._mirror(REPO).ensure_commit(sha)
    cache = Cache(tmp_path / "cache")
    kwargs = dict(repo=REPO, revision=sha, transport=transport, cache=cache)

    if delta > 0:
        with pytest.raises(IntegrityError, match="metadata"):
            fetch_module.plan(selection, **kwargs)
        assert body_reads == []
        assert not cache.path_for(REPO, sha, path).exists()
    else:
        fetch_module.plan(selection, **kwargs)
        assert cache.path_for(REPO, sha, path).read_bytes() == files[path]

    assert transport._failure is None and fallback.opened == []
    assert _read(transport, sha, "probe.txt") == b"still synchronized"


@pytest.mark.parametrize("path", ["catalog/fpm.json", "fpm/m1/manifest.json"])
def test_declared_metadata_is_bounded_even_if_its_blob_exceeds_the_declaration(
    hub, tmp_path, monkeypatch, body_reads, path
):
    files, selection = _dataset(tmp_path)
    cap = 4096
    monkeypatch.setattr(fetch_module, "_METADATA_CAP_BYTES", cap)
    monkeypatch.setattr(git_transport, "_METADATA_CAP_BYTES", cap)
    # Leave the original size and digest in the parent: corrupt metadata must be stopped before its body is read.
    files[path] = files[path].ljust(cap + 1, b" ")
    sha = hub.commit({**files, "probe.txt": b"ok"}, lfs=lambda path: False)
    fallback = Recorder(files=files)
    transport = GitTransport(token=False, fallback=fallback, endpoint=hub.endpoint)
    cache = Cache(tmp_path / "cache")

    with pytest.raises(IntegrityError, match="metadata"):
        fetch_module.plan(selection, repo=REPO, revision=sha, transport=transport, cache=cache)

    assert cap + 1 not in body_reads
    assert not cache.path_for(REPO, sha, path).exists()
    assert transport._failure is None and fallback.opened == []
    assert _read(transport, sha, "probe.txt") == b"ok"


def test_size_probe_and_prefetch_do_not_read_large_plain_blobs(hub, body_reads, monkeypatch):
    data = b"x" * 4097
    monkeypatch.setattr(git_transport, "_METADATA_CAP_BYTES", 4096)
    sha = hub.commit({"artifact.bin": data}, lfs=lambda path: False)
    transport = GitTransport(token=False, endpoint=hub.endpoint)

    assert transport.file_size(REPO, sha, "artifact.bin") is None
    assert transport._mirrors == {}  # A cold size probe still cannot fetch the pack.
    transport._mirror(REPO).ensure_commit(sha)
    assert transport.file_size(REPO, sha, "artifact.bin") == len(data)
    transport.prefetch(REPO, sha, ["artifact.bin"])
    assert body_reads == []
    # An artifact is allowed to exceed the metadata cap.
    assert _read(transport, sha, "artifact.bin") == data


def test_size_probe_reads_only_small_lfs_pointers_and_keeps_the_reader_in_step(hub, body_reads):
    pointer = (f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\nsize 99999999\n").encode()
    sha = hub.commit({"pointer": pointer, "small": b"ok", "large": b"x" * 4097}, lfs=lambda path: False)
    transport = GitTransport(token=False, endpoint=hub.endpoint)
    transport._mirror(REPO).ensure_commit(sha)

    assert transport.file_size(REPO, sha, "pointer") == 99999999
    assert transport.file_size(REPO, sha, "large") == 4097
    assert transport.file_size(REPO, sha, "missing") is None
    assert transport.file_size(REPO, sha, "small") == 2
    assert body_reads == [len(pointer), 1, 2, 1]
    assert _read(transport, sha, "small") == b"ok"


@pytest.mark.parametrize("path", ["catalog/dataset.json", "catalog/fpm.json", "fpm/m1/manifest.json"])
def test_lfs_metadata_is_rejected_before_fetching_an_oversized_payload(hub, tmp_path, monkeypatch, path):
    files, selection = _dataset(tmp_path)
    monkeypatch.setattr(fetch_module, "_METADATA_CAP_BYTES", 4096)
    monkeypatch.setattr(git_transport, "_METADATA_CAP_BYTES", 4096)
    files[path] = (f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\nsize 4097\n").encode()
    sha = hub.commit(files, lfs=lambda path: False)
    transport = GitTransport(token=False, fallback=Recorder(), endpoint=hub.endpoint)
    monkeypatch.setattr(git_transport._Mirror, "lfs_fetch", lambda *a: pytest.fail("must not fetch the LFS payload"))

    with pytest.raises(IntegrityError, match="metadata"):
        fetch_module.plan(selection, repo=REPO, revision=sha, transport=transport, cache=Cache(tmp_path / "cache"))

    assert transport._failure is None and transport._fallback.opened == []


def test_small_metadata_payload_can_have_a_larger_lfs_pointer(hub):
    import hashlib

    payload = b"ok"
    oid = hashlib.sha256(payload).hexdigest()
    pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize 2\n".encode()
    sha = hub.commit({"metadata": pointer}, lfs=lambda path: False)
    transport = GitTransport(token=False, endpoint=hub.endpoint)
    # Prepopulate the fetched object without requiring git-lfs; the bounded read must accept its pointer overhead.
    stored = transport._mirror(REPO).object_path(oid)
    stored.parent.mkdir(parents=True)
    stored.write_bytes(payload)

    assert b"".join(transport.open_metadata(REPO, sha, "metadata", max_bytes=2)) == payload


def test_alias_keeps_metadata_limit_when_it_rewrites_the_path(hub, body_reads):
    from aisim_core.data.fetch import _AliasTransport
    from aisim_core.data.repos import RETIRED_FPM_REPO, resolve_ref

    logical_path = "data/m1/manifest.json"
    reference = resolve_ref(RETIRED_FPM_REPO, "main")
    sha = hub.commit({reference.path(logical_path): b"x" * 4097}, lfs=lambda path: False)
    transport = GitTransport(token=False, endpoint=hub.endpoint)
    alias = _AliasTransport(transport, reference)

    with pytest.raises(IntegrityError, match="metadata"):
        b"".join(alias.open_metadata(REPO, sha, logical_path, max_bytes=4096))

    assert body_reads == [] and transport._failure is None


def test_parallel_size_probes_and_body_reads_stay_synchronized(hub):
    files = {f"file-{i}": bytes([i]) * (1024 + i) for i in range(16)}
    sha = hub.commit(files, lfs=lambda path: False)
    transport = GitTransport(token=False, endpoint=hub.endpoint)
    transport._mirror(REPO).ensure_commit(sha)

    def probe_and_read(path):
        return transport.file_size(REPO, sha, path), _read(transport, sha, path)

    paths = list(files) * 4
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(probe_and_read, paths))

    assert results == [(len(files[path]), files[path]) for path in paths]
