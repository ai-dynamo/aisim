#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hold an automatic pull request Full CI run until review has settled, and rerun held runs afterwards.

``check`` runs inside Full CI. It stops a push run on a trusted ``pull-request/<number>`` copy before any
expensive job starts, unless the pull request is approved and every review conversation is resolved.
``admit`` runs from the default branch on a schedule. It reruns the attempts that ``check`` held once
their pull request has settled. Neither command copies pull request code or admits a new commit.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode

WORKFLOW = ".github/workflows/ci.yml"
# Keep equal to the name of the review-gate job in the Full CI workflow.
GATE_JOB = "Require Settled Review"
# The hold mirrors the merge rule of this branch: one approval and resolved conversations.
HELD_BASE = "main"
COPY_REF = re.compile(r"refs/heads/pull-request/([1-9][0-9]*)")
# GitHub accepts a limited number of attempts per run; stop well before that.
MAX_ATTEMPTS = 10
THREAD_PAGES = 50

PULL_REQUEST_QUERY = """
query($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      state
      baseRefName
      headRefOid
      reviewDecision
      reviewThreads(first: 100, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes { isResolved }
      }
    }
  }
}
"""

OPEN_PULL_REQUESTS_QUERY = """
query($owner: String!, $name: String!, $base: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, baseRefName: $base, first: 50, after: $cursor) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        headRefOid
        reviewDecision
        reviewThreads(first: 100) {
          pageInfo { hasNextPage endCursor }
          nodes { isResolved }
        }
      }
    }
  }
}
"""


class GateError(RuntimeError):
    """Review or run evidence cannot be read or is inconsistent."""


class ReadError(GateError):
    """GitHub did not answer; the same request may succeed later."""


class Held(GateError):
    """The pull request has not settled; no validation may start."""


@dataclass(frozen=True)
class Review:
    number: int
    head: str
    decision: str | None
    unresolved: int
    base: str = HELD_BASE

    @property
    def blockers(self) -> list[str]:
        blockers = []
        if self.decision != "APPROVED":
            blockers.append(f"review decision is {self.decision or 'not available'}")
        if self.unresolved:
            blockers.append(f"{self.unresolved} unresolved review conversation(s)")
        return blockers

    @property
    def settled(self) -> bool:
        return not self.blockers


def github_graphql(query: str, variables: dict) -> dict:
    command = ["gh", "api", "graphql", "-f", f"query={query}"]
    for name, value in variables.items():
        if value is not None:
            command += ["-F" if isinstance(value, int) else "-f", f"{name}={value}"]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
        payload = json.loads(result.stdout)
        if not isinstance(payload, dict) or payload.get("errors") or not isinstance(payload.get("data"), dict):
            raise ValueError("expected GraphQL data without errors")
        return payload["data"]
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ReadError(f"Cannot read review state from GitHub ({type(error).__name__})") from error


def github_api(endpoint: str) -> list[dict]:
    try:
        result = subprocess.run(
            ["gh", "api", "--paginate", "--slurp", endpoint],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        pages = json.loads(result.stdout)
        if not isinstance(pages, list) or not pages or not all(isinstance(page, dict) for page in pages):
            raise ValueError("expected GitHub object pages")
        return pages
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ReadError(f"Cannot read Full CI metadata for {endpoint} ({type(error).__name__})") from error


def rerun_workflow(repository: str, run_id: int) -> None:
    try:
        subprocess.run(
            ["gh", "api", "--method", "POST", f"repos/{repository}/actions/runs/{run_id}/rerun"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise GateError(f"GitHub did not accept the rerun request for run {run_id}") from error


def _split(repository: str) -> tuple[str, str]:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repository):
        raise GateError("Expected a repository owner/name")
    owner, name = repository.split("/")
    return owner, name


def _unresolved(threads: dict) -> tuple[int, str | None]:
    """Count one page of conversations and return the cursor of the next page, if any."""
    count = sum(1 for thread in threads["nodes"] if not thread["isResolved"])
    page = threads["pageInfo"]
    return count, page["endCursor"] if page["hasNextPage"] else None


def pull_request_review(repository: str, number: int, graphql: Callable) -> Review:
    """Read one pull request's review state, counting every page of its conversations."""
    owner, name = _split(repository)
    unresolved, cursor = 0, None
    for _ in range(THREAD_PAGES):
        variables = {"owner": owner, "name": name, "number": number, "cursor": cursor}
        pull = graphql(PULL_REQUEST_QUERY, variables)["repository"]["pullRequest"]
        if pull is None or pull["state"] != "OPEN":
            raise GateError(f"PR #{number} is not open")
        count, cursor = _unresolved(pull["reviewThreads"])
        unresolved += count
        if cursor is None:
            # The last page is the newest read of the head, target and decision.
            return Review(number, pull["headRefOid"], pull["reviewDecision"], unresolved, pull["baseRefName"])
    raise GateError(f"PR #{number} has more review conversations than this gate reads")


def open_reviews(repository: str, graphql: Callable) -> Iterator[Review]:
    """Yield the review state of every open pull request that targets the held branch."""
    owner, name = _split(repository)
    cursor = None
    while True:
        variables = {"owner": owner, "name": name, "base": HELD_BASE, "cursor": cursor}
        pulls = graphql(OPEN_PULL_REQUESTS_QUERY, variables)["repository"]["pullRequests"]
        for pull in pulls["nodes"]:
            unresolved, more = _unresolved(pull["reviewThreads"])
            review = Review(pull["number"], pull["headRefOid"], pull["reviewDecision"], unresolved)
            if more is not None and review.settled:
                # The listing shows the first hundred conversations only.
                review = pull_request_review(repository, review.number, graphql)
            yield review
        if not pulls["pageInfo"]["hasNextPage"]:
            return
        cursor = pulls["pageInfo"]["endCursor"]


def check(
    repository: str,
    ref: str,
    sha: str,
    event: str,
    *,
    graphql: Callable | None = None,
    attempts: int = 3,
    interval: float = 10,
    sleep: Callable = time.sleep,
) -> str:
    """Return why this run may proceed, or raise ``Held`` when it must wait for review."""
    copy = COPY_REF.fullmatch(ref)
    if event != "push" or copy is None:
        # Lifecycle pushes validate merged code. A manual run is a maintainer's own admission.
        return "This is not an automatic pull request run, so the review hold does not apply."
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise GateError("Expected a full lowercase commit SHA")
    number = int(copy[1])
    for attempt in range(1, attempts + 1):
        try:
            review = pull_request_review(repository, number, graphql or github_graphql)
            break
        except ReadError as error:
            if attempt == attempts:
                raise
            print(f"Review state unavailable ({error}); retrying", flush=True)
            sleep(interval)
    if review.base != HELD_BASE:
        return f"PR #{number} targets `{review.base}`; the review hold applies only to PRs that target `{HELD_BASE}`."
    if review.head != sha:
        raise GateError(f"trusted copy {sha} is not the head of PR #{number}")
    if not review.settled:
        raise Held(f"PR #{number}: {'; '.join(review.blockers)}")
    return f"PR #{number} is approved and has no unresolved review conversation."


def _held_run(repository: str, review: Review, api: Callable) -> tuple[dict | None, str]:
    """Find the newest automatic run for the reviewed head and say whether the gate held it."""
    branch = f"pull-request/{review.number}"
    query = urlencode({"branch": branch, "head_sha": review.head, "event": "push", "per_page": 100})
    runs = [
        run
        for page in api(f"repos/{repository}/actions/workflows/ci.yml/runs?{query}")
        for run in page["workflow_runs"]
        if run.get("path") == WORKFLOW
        and run.get("head_sha") == review.head
        and run.get("head_branch") == branch
        and run.get("event") == "push"
        and (run.get("head_repository") or {}).get("full_name") == repository
    ]
    run = max(runs, key=lambda run: run["id"], default=None)
    if run is None:
        return None, "no-run-for-head"
    if run["status"] != "completed":
        return run, "running"
    attempt = run["run_attempt"]
    jobs_endpoint = f"repos/{repository}/actions/runs/{run['id']}/attempts/{attempt}/jobs?per_page=100"
    gates = [job for page in api(jobs_endpoint) for job in page["jobs"] if job["name"] == GATE_JOB]
    if len(gates) != 1 or gates[0].get("status") != "completed" or gates[0].get("conclusion") != "failure":
        # The gate passed (the result is real validation) or it never ran.
        return run, "not-held"
    if attempt >= MAX_ATTEMPTS:
        return run, "attempt-limit"
    return run, "held"


def admit(
    repository: str,
    *,
    graphql: Callable | None = None,
    api: Callable | None = None,
    rerun: Callable | None = None,
) -> list[dict]:
    """Rerun each held attempt whose pull request has settled; report every settled pull request."""
    api, rerun = api or github_api, rerun or rerun_workflow
    results = []
    for review in open_reviews(repository, graphql or github_graphql):
        if not review.settled:
            continue
        result = {"pr": review.number, "head": review.head}
        try:
            run, outcome = _held_run(repository, review, api)
            if run is not None:
                result["run"] = run["id"]
            if outcome == "held":
                # A rerun addresses a run, not an attempt. Read it again immediately
                # before writing so that two sweeps cannot both rerun one held attempt.
                current = api(f"repos/{repository}/actions/runs/{run['id']}")
                identity = [(item.get("run_attempt"), item.get("status"), item.get("head_sha")) for item in current]
                if identity != [(run["run_attempt"], "completed", review.head)]:
                    outcome = "changed"
                else:
                    rerun(repository, run["id"])
                    outcome = "rerun-requested"
        except GateError as error:
            # One unreadable pull request must not stop the others. Nothing was rerun for it.
            result["error"] = str(error)
            outcome = "error"
        results.append({**result, "outcome": outcome})
    return results


def _write_summary(summary: str) -> None:
    print(summary)
    if path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(path).open("a", encoding="utf-8") as handle:
            handle.write(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "admit"])
    parser.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--ref", default=os.environ.get("GITHUB_REF", ""))
    parser.add_argument("--sha", default=os.environ.get("GITHUB_SHA", ""))
    parser.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    args = parser.parse_args()
    try:
        if args.command == "check":
            reason = check(args.repository, args.ref, args.sha, args.event)
            _write_summary(f"### Review gate\n\n{reason}\n")
            return
        results = admit(args.repository)
    except Held as error:
        _write_summary(
            f"### Full CI held for review\n\n{error}.\n\nNo validation ran, so this is not a test failure. "
            "The run is rerun automatically once the pull request is approved and every review conversation "
            "is resolved. A manual rerun is decided by the same rule. A maintainer who needs results earlier "
            "can dispatch Full CI for this commit; a dispatched run does not satisfy the required check.\n"
        )
        raise SystemExit(f"::error title=Full CI held for review::{error}. No validation ran.") from error
    except (GateError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"::error::{error}") from error
    rows = [
        f"| #{result['pr']} | `{result['head']}` | {result.get('run', '')} | `{result['outcome']}` |"
        for result in results
    ]
    table = "\n".join(["| Settled PR | Head | Run | Outcome |", "| --- | --- | --- | --- |", *rows])
    _write_summary(
        "### Full CI review admission\n\n"
        f"{table}\n\nThis controller reruns held attempts only. It does not produce validation evidence.\n"
    )
    for result in results:
        if result["outcome"] == "error":
            print(f"::warning::PR #{result['pr']} was not examined: {result['error']}")


if __name__ == "__main__":
    main()
