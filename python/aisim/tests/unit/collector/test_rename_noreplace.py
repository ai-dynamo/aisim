# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The collector's no-clobber rename on filesystems that refuse RENAME_NOREPLACE.

Lustre, for one, rejects renameat2(RENAME_NOREPLACE) with EINVAL. The rename
helpers then fall back to link() and unlink(), which must still never replace
an existing target. These tests stand in a C library whose no-replace rename
fails with a chosen errno, so they run on any local filesystem.
"""

import ctypes
import errno
import logging
import os
import sys

import collector.helper as helper_mod
import pytest

pytestmark = pytest.mark.unit

_REFUSED_ERRNOS = [errno.ENOSYS, errno.EOPNOTSUPP] + ([errno.EINVAL] if sys.platform.startswith("linux") else [])


class _RefusingLibc:
    """C library stand-in whose no-replace rename fails with one errno."""

    def __init__(self, error_number: int):
        def refuse(*_args):
            ctypes.set_errno(error_number)
            return -1

        self.renameat2 = refuse
        self.renamex_np = refuse
        self.renameatx_np = refuse


class _LibcWithoutNoReplace:
    """C library stand-in that predates renameat2()."""


def _refuse_noreplace(monkeypatch, error_number: int) -> None:
    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: _RefusingLibc(error_number))


@pytest.fixture
def directory_fd(tmp_path):
    descriptor = os.open(tmp_path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    yield descriptor
    os.close(descriptor)


@pytest.mark.parametrize("error_number", _REFUSED_ERRNOS, ids=errno.errorcode.get)
def test_rename_at_falls_back_to_link_when_filesystem_refuses_noreplace(
    tmp_path, directory_fd, monkeypatch, error_number
):
    _refuse_noreplace(monkeypatch, error_number)
    source = tmp_path / ".checkpoint.json.tmp"
    source.write_bytes(b"published")
    source_inode = source.stat().st_ino

    helper_mod._rename_noreplace_at(source.name, "checkpoint.json", directory_fd)

    target = tmp_path / "checkpoint.json"
    assert not source.exists()
    assert target.read_bytes() == b"published"
    assert target.stat().st_ino == source_inode
    assert target.stat().st_nlink == 1


@pytest.mark.parametrize("error_number", _REFUSED_ERRNOS, ids=errno.errorcode.get)
def test_rename_at_fallback_never_replaces_existing_target(tmp_path, directory_fd, monkeypatch, error_number):
    _refuse_noreplace(monkeypatch, error_number)
    source = tmp_path / ".checkpoint.json.tmp"
    source.write_bytes(b"new")
    target = tmp_path / "checkpoint.json"
    target.write_bytes(b"existing")

    with pytest.raises(FileExistsError):
        helper_mod._rename_noreplace_at(source.name, target.name, directory_fd)

    assert target.read_bytes() == b"existing"
    assert source.read_bytes() == b"new"
    assert source.stat().st_nlink == 1
    assert target.stat().st_nlink == 1


@pytest.mark.parametrize("error_number", _REFUSED_ERRNOS, ids=errno.errorcode.get)
def test_path_rename_falls_back_without_replacing(tmp_path, monkeypatch, error_number):
    _refuse_noreplace(monkeypatch, error_number)
    source = tmp_path / "perf.txt.retained"
    source.write_bytes(b"rows")
    target = tmp_path / "perf.txt"

    helper_mod._rename_noreplace(source, target)

    assert not source.exists()
    assert target.read_bytes() == b"rows"
    assert target.stat().st_nlink == 1

    source.write_bytes(b"other rows")
    with pytest.raises(FileExistsError):
        helper_mod._rename_noreplace(source, target)
    assert target.read_bytes() == b"rows"
    assert source.read_bytes() == b"other rows"


def test_rename_falls_back_when_c_library_lacks_noreplace_call(tmp_path, directory_fd, monkeypatch):
    monkeypatch.setattr(ctypes, "CDLL", lambda *_args, **_kwargs: _LibcWithoutNoReplace())
    (tmp_path / "source").write_bytes(b"data")

    helper_mod._rename_noreplace_at("source", "target", directory_fd)

    assert not (tmp_path / "source").exists()
    assert (tmp_path / "target").read_bytes() == b"data"


def test_rename_reports_filesystem_that_refuses_hard_links_too(tmp_path, directory_fd, monkeypatch):
    _refuse_noreplace(monkeypatch, errno.EOPNOTSUPP)

    def refuse_link(*_args, **_kwargs):
        raise OSError(errno.EPERM, os.strerror(errno.EPERM))

    monkeypatch.setattr(os, "link", refuse_link)
    (tmp_path / "source").write_bytes(b"data")

    with pytest.raises(RuntimeError, match="unsupported by this filesystem"):
        helper_mod._rename_noreplace_at("source", "target", directory_fd)

    assert (tmp_path / "source").read_bytes() == b"data"
    assert not (tmp_path / "target").exists()


@pytest.mark.parametrize("error_number", [errno.EACCES, errno.EXDEV, errno.ENOENT], ids=errno.errorcode.get)
def test_rename_does_not_fall_back_on_other_errors(tmp_path, directory_fd, monkeypatch, error_number):
    _refuse_noreplace(monkeypatch, error_number)

    def unexpected_link(*_args, **_kwargs):
        raise AssertionError("only a refused no-replace flag may fall back to link()")

    monkeypatch.setattr(os, "link", unexpected_link)
    (tmp_path / "source").write_bytes(b"data")

    with pytest.raises(OSError) as raised:
        helper_mod._rename_noreplace_at("source", "target", directory_fd)

    assert raised.value.errno == error_number
    assert (tmp_path / "source").read_bytes() == b"data"
    assert not (tmp_path / "target").exists()


def test_rename_fallback_warns_once_per_process(tmp_path, directory_fd, monkeypatch, caplog):
    _refuse_noreplace(monkeypatch, errno.EOPNOTSUPP)
    monkeypatch.setattr(helper_mod, "_noreplace_fallback_logged", False)
    (tmp_path / "first").write_bytes(b"1")
    (tmp_path / "second").write_bytes(b"2")

    with caplog.at_level(logging.WARNING, logger=helper_mod.__name__):
        helper_mod._rename_noreplace_at("first", "first.done", directory_fd)
        helper_mod._rename_noreplace_at("second", "second.done", directory_fd)

    warnings = [record for record in caplog.records if "link()+unlink() no-clobber fallback" in record.getMessage()]
    assert len(warnings) == 1
    assert errno.errorcode[errno.EOPNOTSUPP] in warnings[0].getMessage()
