# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Use local Git refs in place of the Hub; never depend on contributor credentials."""

import shutil
import subprocess
import sys

import pytest

from scripts.ci import verify_hub_pr as hub
from scripts.ci.check_dataset_compatibility import Snapshot, compare


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


@pytest.fixture
def remote(tmp_path, monkeypatch):
    repo = tmp_path / "dataset"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "fixture@example.org")
    git(repo, "config", "user.name", "Fixture")
    git(repo, "config", "commit.gpgsign", "false")
    git(repo, "config", "core.hooksPath", "/dev/null")
    (repo / "docs").mkdir()
    (repo / "docs/verification.md").write_text("published")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "switch", "-qc", "change")
    (repo / "docs/verification.md").write_text("candidate")
    git(repo, "commit", "-qam", "change")
    head = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/pr/1", head)
    monkeypatch.setattr(hub, "REMOTE", repo.as_uri())
    monkeypatch.setattr(hub, "check_coverage", lambda *args: None)
    return repo, base, head


@pytest.mark.parametrize("pr,base,head", [(0, "a" * 40, "b" * 40), (1, "main", "b" * 40), (1, "a" * 40, "a" * 40)])
def test_bad_input_never_fetches(tmp_path, monkeypatch, pr, base, head):
    monkeypatch.setattr(hub, "_git", lambda *args: pytest.fail("unexpected Git call"))
    with pytest.raises(ValueError, match="distinct full"):
        hub.verify(tmp_path, pr, base, head)


@pytest.mark.parametrize(
    "name", [".lfsconfig", "data/.gitattributes", "data/code.py", "docs/unreviewed.py", "docs/new.md", "LICENSE"]
)
def test_reject_control_files_before_checkout(remote, name):
    repo, base, _ = remote
    path = repo / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("not a dataset contribution")
    git(repo, "add", name)
    git(repo, "commit", "-qm", "unreviewed file")
    with pytest.raises(ValueError, match="outside ordinary"):
        hub._check_tree(repo, base, git(repo, "rev-parse", "HEAD"))


def test_reject_symlink_before_checkout(remote):
    repo, base, _ = remote
    (repo / "docs/link.md").symlink_to("test.md")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "symlink")
    with pytest.raises(ValueError, match="regular"):
        hub._check_tree(repo, base, git(repo, "rev-parse", "HEAD"))


def test_guide_changes_receive_public_content_checks(remote):
    repo, base, head = remote
    guides = hub._check_tree(repo, base, head)
    assert guides == ["docs/verification.md"]
    (repo / guides[0]).write_text("node7.corp.nvidia.com")
    with pytest.raises(ValueError, match="internal-host"):
        hub._check_guides(repo, guides)


def test_divergent_head_requires_rebase(remote):
    repo, _, head = remote
    git(repo, "switch", "-q", "main")
    git(repo, "commit", "--allow-empty", "-qm", "new base")
    with pytest.raises(subprocess.CalledProcessError):
        hub._check_tree(repo, git(repo, "rev-parse", "HEAD"), head)


@pytest.mark.skipif(not shutil.which("git-lfs"), reason="Hub verification requires Git LFS")
@pytest.mark.parametrize("move", [None, "refs/pr/1", "refs/heads/main"])
def test_verify_fresh_refs_and_invalidate_mid_run_move(tmp_path, monkeypatch, remote, move):
    repo, base, head = remote
    seen = []

    def inspect(root, *, baseline):
        assert (baseline is None) == (not seen)
        seen.append((root / "docs/verification.md").read_text())
        if move and len(seen) == 2:
            git(repo, "update-ref", move, head if move == "refs/heads/main" else base)
        return Snapshot()

    monkeypatch.setattr(hub, "inspect_tree", inspect)
    if move:
        with pytest.raises(ValueError, match="moved"):
            hub.verify(tmp_path, 1, base, head)
    else:
        assert hub.verify(tmp_path, 1, base, head)["errors"] == []
    assert seen == ["published", "candidate"]


@pytest.mark.skipif(not shutil.which("git-lfs"), reason="Hub verification requires Git LFS")
def test_hydrates_lfs_in_detached_worktrees(tmp_path, remote, monkeypatch):
    repo, _, _ = remote
    git(repo, "lfs", "install", "--local", "--skip-repo")
    (repo / ".gitattributes").write_text("*.parquet filter=lfs diff=lfs merge=lfs -text\n")
    (repo / "data").mkdir()
    artifact = "data/example.parquet"
    (repo / artifact).write_bytes(b"first payload")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "publish")
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/heads/main", base)
    (repo / artifact).write_bytes(b"second payload")
    git(repo, "commit", "-qam", "new payload")
    head = git(repo, "rev-parse", "HEAD")
    git(repo, "update-ref", "refs/pr/1", head)
    assert "oid sha256:" in git(repo, "show", f"{head}:{artifact}")
    seen = []

    def inspect(root, *, baseline):
        assert (baseline is None) == (not seen)
        seen.append((root / artifact).read_bytes())
        return Snapshot()

    monkeypatch.setattr(hub, "inspect_tree", inspect)
    assert hub.verify(tmp_path, 1, base, head)["errors"] == []
    assert seen == [b"first payload", b"second payload"]


def test_existing_drift_cannot_hide_a_changed_table_or_changed_expected_result():
    path = "catalog/systems.parquet"
    base = Snapshot(coverage_drift={path: ("published", "expected")})
    assert not compare(base, base)
    assert not compare(base, Snapshot())
    for changed in (("other", "expected"), ("published", "new"), (None, "expected")):
        assert compare(base, Snapshot(coverage_drift={path: changed})) == [f"stale or missing discovery table: {path}"]


def test_cli_invalidates_changed_validator(monkeypatch, capsys):
    revisions = iter(["a" * 40, "b" * 40])
    monkeypatch.setattr(hub, "_trusted_revision", lambda: next(revisions))
    monkeypatch.setattr(hub, "verify", lambda *args: {"errors": []})
    monkeypatch.setattr(sys, "argv", ["verify", "--pr", "1", "--base", "a" * 40, "--head", "b" * 40])
    assert hub.main() == 1
    assert "validator changed" in capsys.readouterr().out
