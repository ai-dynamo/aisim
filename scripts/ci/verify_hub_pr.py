# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the exact public Hub PR and main commits reviewed by a maintainer."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

import aisim_core.data
from aisim_core.data.mirror import METADATA_FILES, CandidateFile, TreeReport, _check_repository_metadata
from scripts.ci.check_dataset_compatibility import Snapshot, check_coverage, comparison_report, inspect_tree

REMOTE = "https://huggingface.co/datasets/ai-dynamo/aisim-data"


def _git(root: Path, *args: str) -> str:
    # Never run hooks, credential prompts or smudge filters from a checkout.
    return subprocess.check_output(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "credential.helper=", *args],
        cwd=root,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"},
        encoding="utf-8",
    )


def _check_refs(root: Path, refs: dict[str, str]) -> None:
    lines = _git(root, "ls-remote", "--refs", REMOTE, *refs).splitlines()
    if {ref: sha for sha, ref in (line.split("\t") for line in lines)} != refs:
        raise ValueError("Hub main or PR head moved or disappeared; review both revisions again")


def _check_tree(root: Path, base: str, head: str) -> list[str]:
    _git(root, "merge-base", "--is-ancestor", base, head)
    # Validate modes and paths before materializing the untrusted candidate.
    for item in _git(root, "ls-tree", "-rz", head).split("\0"):
        if item and not item.startswith("100644 blob "):
            raise ValueError("expected only regular non-executable files")
    changed = _git(root, "diff", "--no-renames", "--name-only", "-z", base, head).split("\0")
    guides = []
    for name in filter(None, changed):
        path = PurePosixPath(name)
        if name.startswith("docs/") and name in METADATA_FILES:
            guides.append(name)
        elif (
            any(part.startswith(".") for part in path.parts)
            or not name.startswith(("catalog/", "data/"))
            or path.suffix not in {".parquet", ".json", ".gz", ".yaml"}
        ):
            raise ValueError(f"outside ordinary dataset review: {name!r}")
    return guides


def _check_guides(directory: Path, guides: list[str]) -> None:
    files = [CandidateFile(name, (directory / name).stat().st_size) for name in guides]
    report = TreeReport(None, "public")
    _check_repository_metadata(directory, files, "public", report)
    if report.errors:
        raise ValueError(f"public guide checks failed: {[(f.path, f.code) for f in report.errors]}")


def _trusted_revision() -> str:
    root = Path(__file__).resolve().parents[2]
    if Path(aisim_core.data.__file__).resolve() != root / "python/aisim/src/aisim_core/data/__init__.py":
        raise ValueError("set PYTHONPATH to this checkout's python/aisim/src")
    if _git(root, "status", "--porcelain"):
        raise ValueError("run the Hub check from a clean AISim checkout")
    return _git(root, "rev-parse", "HEAD").strip()


def verify(root: Path, pr: int, base: str, head: str) -> dict:
    if pr <= 0 or base == head or not all(re.fullmatch("[0-9a-f]{40}", sha) for sha in (base, head)):
        raise ValueError("expected positive Hub PR number and distinct full base and head SHAs")
    refs = {"refs/heads/main": base, f"refs/pr/{pr}": head}
    _check_refs(root, refs)
    repo = root / "objects.git"
    _git(root, "init", "--bare", "--quiet", str(repo))
    _git(repo, "remote", "add", "origin", REMOTE)
    _git(repo, "fetch", "--quiet", "--no-tags", "--depth=64", "origin", *refs)
    guides = _check_tree(repo, base, head)

    def snapshot(name: str, sha: str, baseline: Snapshot | None = None) -> Snapshot:
        directory = root / name
        _git(repo, "worktree", "add", "--quiet", "--detach", str(directory), sha)
        _git(directory, "lfs", "pull", "origin")
        _git(directory, "lfs", "fsck", "--objects")
        if _git(directory, "rev-parse", "HEAD").strip() != sha or _git(directory, "status", "--porcelain"):
            raise ValueError(f"{name} checkout differs from {sha}")
        if sha == head:
            _check_guides(directory, guides)
        result = inspect_tree(directory, baseline=baseline)
        check_coverage(directory, result)
        return result

    published = snapshot("base", base)
    result = comparison_report(published, snapshot("candidate", head, published))
    _check_refs(root, refs)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr", type=int, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    args = parser.parse_args()
    try:
        trusted = _trusted_revision()
        with tempfile.TemporaryDirectory() as temp:
            report = verify(Path(temp), args.pr, args.base, args.head)
        if _trusted_revision() != trusted:
            raise ValueError("validator changed during verification")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({**vars(args), "validator": trusted, "ok": not report["errors"], **report}, indent=2))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
