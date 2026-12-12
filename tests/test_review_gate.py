# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Full CI review hold and its rerun controller without calling GitHub."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml

from scripts.ci import review_gate as gate

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "ai-dynamo/aisim"
SHA = "a" * 40
OLD_SHA = "b" * 40
COPY = "refs/heads/pull-request/100"


def pull(decision="APPROVED", threads=(), *, head=SHA, base="main", state="OPEN"):
    """One pull request; ``threads`` holds the resolved flag of each review conversation."""
    return {"head": head, "decision": decision, "threads": list(threads), "base": base, "state": state}


def run_record(**overrides):
    return {
        "id": 42,
        "run_attempt": 1,
        "path": gate.WORKFLOW,
        "event": "push",
        "head_sha": SHA,
        "head_branch": "pull-request/100",
        "head_repository": {"full_name": REPOSITORY},
        "status": "completed",
        "conclusion": "failure",
        **overrides,
    }


def job(name=gate.GATE_JOB, conclusion="failure", **overrides):
    return {"name": name, "status": "completed", "conclusion": conclusion, **overrides}


HELD_JOBS = [job(), job("Full CI Success")]
TESTED_JOBS = [job(conclusion="success"), job("Application Tests (amd64, unit, 1)"), job("Full CI Success")]


class GitHub:
    """A repository with pull requests, Full CI runs and the jobs of each run's latest attempt."""

    def __init__(self, pulls, runs=(), jobs=None):
        self.pulls = pulls
        self.runs = list(runs)
        self.jobs = {42: HELD_JOBS} if jobs is None else jobs
        self.queries = []
        self.calls = []
        self.reruns = []

    def _threads(self, record, cursor):
        start = int(cursor or 0)
        page = record["threads"][start : start + 100]
        more = start + 100 < len(record["threads"])
        return {
            "pageInfo": {"hasNextPage": more, "endCursor": str(start + 100) if more else None},
            "nodes": [{"isResolved": resolved} for resolved in page],
        }

    def graphql(self, query, variables):
        self.queries.append(variables)
        assert (variables["owner"], variables["name"]) == ("ai-dynamo", "aisim")
        if "number" in variables:
            record = self.pulls.get(variables["number"])
            node = record and {
                "state": record["state"],
                "baseRefName": record["base"],
                "headRefOid": record["head"],
                "reviewDecision": record["decision"],
                "reviewThreads": self._threads(record, variables["cursor"]),
            }
            return {"repository": {"pullRequest": node}}
        listed = sorted(
            number
            for number, record in self.pulls.items()
            if record["state"] == "OPEN" and record["base"] == variables["base"]
        )
        start = int(variables["cursor"] or 0)
        more = start + 50 < len(listed)
        nodes = [
            {
                "number": number,
                "headRefOid": self.pulls[number]["head"],
                "reviewDecision": self.pulls[number]["decision"],
                "reviewThreads": self._threads(self.pulls[number], None),
            }
            for number in listed[start : start + 50]
        ]
        page = {"hasNextPage": more, "endCursor": str(start + 50) if more else None}
        return {"repository": {"pullRequests": {"pageInfo": page, "nodes": nodes}}}

    def api(self, endpoint):
        self.calls.append(endpoint)
        url = urlsplit(endpoint)
        if url.path.endswith("/workflows/ci.yml/runs"):
            query = parse_qs(url.query)
            assert query["event"] == ["push"]
            branch = query["branch"][0]
            # GitHub filters by branch; this controller must still check the commit itself.
            return [{"workflow_runs": [run for run in self.runs if run["head_branch"] == branch]}]
        run_id = int(url.path.split("/runs/")[1].split("/")[0])
        run = next(run for run in self.runs if run["id"] == run_id)
        if url.path.endswith("/jobs"):
            assert f"/attempts/{run['run_attempt']}/jobs" in url.path
            return [{"jobs": self.jobs[run_id]}]
        return [run]

    def rerun(self, repository, run_id):
        assert repository == REPOSITORY
        self.reruns.append(run_id)
        run = next(run for run in self.runs if run["id"] == run_id)
        run.update(run_attempt=run["run_attempt"] + 1, status="queued", conclusion=None)

    def check(self, ref=COPY, sha=SHA, event="push", **options):
        return gate.check(REPOSITORY, ref, sha, event, graphql=self.graphql, sleep=lambda _: None, **options)

    def admit(self):
        results = gate.admit(REPOSITORY, graphql=self.graphql, api=self.api, rerun=self.rerun)
        return {result["pr"]: result["outcome"] for result in results}


@pytest.mark.parametrize(
    ("decision", "threads", "blockers"),
    [
        ("APPROVED", [], []),
        ("APPROVED", [True, True], []),
        ("REVIEW_REQUIRED", [], ["review decision is REVIEW_REQUIRED"]),
        ("CHANGES_REQUESTED", [True], ["review decision is CHANGES_REQUESTED"]),
        (None, [], ["review decision is not available"]),
        ("APPROVED", [True, False], ["1 unresolved review conversation(s)"]),
        (
            "REVIEW_REQUIRED",
            [False, False],
            ["review decision is REVIEW_REQUIRED", "2 unresolved review conversation(s)"],
        ),
    ],
)
def test_review_settles_only_with_approval_and_resolved_conversations(decision, threads, blockers):
    server = GitHub({100: pull(decision, threads)})
    review = gate.pull_request_review(REPOSITORY, 100, server.graphql)
    assert review.blockers == blockers
    assert review.settled is (not blockers)


def test_every_page_of_conversations_is_counted():
    server = GitHub({100: pull(threads=[True] * 230 + [False])})
    review = gate.pull_request_review(REPOSITORY, 100, server.graphql)
    assert review.unresolved == 1
    assert [query["cursor"] for query in server.queries] == [None, "100", "200"]


def test_an_endless_conversation_listing_fails_closed():
    server = GitHub({100: pull(threads=[True] * (100 * gate.THREAD_PAGES + 1))})
    with pytest.raises(gate.GateError, match="more review conversations"):
        gate.pull_request_review(REPOSITORY, 100, server.graphql)


@pytest.mark.parametrize(
    ("ref", "event"),
    [
        ("refs/heads/main", "push"),
        ("refs/heads/release/0.15.0", "push"),
        (COPY, "workflow_dispatch"),
        ("refs/heads/main", "workflow_dispatch"),
        ("refs/heads/pull-request/0", "push"),
        ("refs/heads/pull-request/100/extra", "push"),
    ],
)
def test_only_automatic_pull_request_runs_are_examined(ref, event):
    server = GitHub({100: pull("REVIEW_REQUIRED")})
    assert "does not apply" in server.check(ref=ref, event=event)
    assert not server.queries


def test_an_approved_pull_request_with_resolved_conversations_proceeds():
    assert "approved" in GitHub({100: pull(threads=[True])}).check()


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (pull("REVIEW_REQUIRED"), "PR #100: review decision is REVIEW_REQUIRED"),
        (pull("CHANGES_REQUESTED"), "review decision is CHANGES_REQUESTED"),
        (pull(None), "review decision is not available"),
        (pull(threads=[False]), "1 unresolved review conversation"),
    ],
)
def test_an_unsettled_pull_request_is_held(record, message):
    with pytest.raises(gate.Held, match=message):
        GitHub({100: record}).check()


def test_other_target_branches_keep_their_automatic_run():
    """Release and stacked pull requests have other merge rules, so their run is not held."""
    for base in ("release/0.15.0", "jasonzho/parent-branch"):
        server = GitHub({100: pull("REVIEW_REQUIRED", [False], base=base)})
        assert f"targets `{base}`" in server.check()


@pytest.mark.parametrize(
    ("record", "sha", "message"),
    [
        (pull(head=OLD_SHA), SHA, "is not the head of PR #100"),
        (pull(state="MERGED"), SHA, "PR #100 is not open"),
        (pull(state="CLOSED"), SHA, "PR #100 is not open"),
        (pull(), "abc123", "full lowercase commit SHA"),
    ],
)
def test_inconsistent_evidence_fails_without_being_reported_as_held(record, sha, message):
    with pytest.raises(gate.GateError, match=message) as failure:
        GitHub({100: record}).check(sha=sha)
    assert not isinstance(failure.value, gate.Held)


def test_a_missing_pull_request_fails_closed():
    with pytest.raises(gate.GateError, match="PR #100 is not open"):
        GitHub({}).check()


def test_a_transient_read_failure_is_retried_and_a_lasting_one_fails_closed():
    server = GitHub({100: pull()})
    failures = iter([gate.ReadError("unavailable"), gate.ReadError("unavailable")])

    def flaky(query, variables):
        if (error := next(failures, None)) is not None:
            raise error
        return server.graphql(query, variables)

    assert "approved" in gate.check(REPOSITORY, COPY, SHA, "push", graphql=flaky, sleep=lambda _: None)

    reads = []

    def down(query, variables):
        reads.append(variables)
        raise gate.ReadError("unavailable")

    with pytest.raises(gate.GateError, match="unavailable") as failure:
        gate.check(REPOSITORY, COPY, SHA, "push", graphql=down, sleep=lambda _: None)
    assert not isinstance(failure.value, gate.Held)
    assert len(reads) == 3


def test_a_held_attempt_is_rerun_once_its_pull_request_settles():
    server = GitHub({100: pull(threads=[True])}, [run_record()])
    assert server.admit() == {100: "rerun-requested"}
    assert server.reruns == [42]
    # The next sweep sees the new attempt and leaves it alone.
    assert server.admit() == {100: "running"}
    assert server.reruns == [42]


@pytest.mark.parametrize("record", [pull("REVIEW_REQUIRED"), pull("CHANGES_REQUESTED"), pull(threads=[True, False])])
def test_an_unsettled_pull_request_is_never_rerun(record):
    server = GitHub({100: record}, [run_record()])
    assert server.admit() == {}
    assert not server.reruns
    assert not server.calls


@pytest.mark.parametrize(
    ("run", "jobs", "outcome"),
    [
        # Real validation ran: a failure, a cancellation and a pass all stay as they are.
        (run_record(), TESTED_JOBS, "not-held"),
        (run_record(conclusion="cancelled"), TESTED_JOBS, "not-held"),
        (run_record(conclusion="success"), [job(conclusion="success")], "not-held"),
        # The gate was cancelled or never ran, so nothing says that review was the reason.
        (run_record(conclusion="cancelled"), [job(conclusion="cancelled")], "not-held"),
        (run_record(), [job("Verify Exact Target")], "not-held"),
        (run_record(status="in_progress", conclusion=None), HELD_JOBS, "running"),
        (run_record(status="queued", conclusion=None), HELD_JOBS, "running"),
        (run_record(run_attempt=gate.MAX_ATTEMPTS), HELD_JOBS, "attempt-limit"),
    ],
)
def test_only_a_completed_held_attempt_is_rerun(run, jobs, outcome):
    server = GitHub({100: pull()}, [run], {42: jobs})
    assert server.admit() == {100: outcome}
    assert not server.reruns


@pytest.mark.parametrize(
    "changes",
    [
        {"head_sha": OLD_SHA},
        {"event": "workflow_dispatch"},
        {"path": ".github/workflows/fast-ci.yml"},
        {"head_branch": "pull-request/1000"},
        {"head_repository": {"full_name": "fork/aisim"}},
        {"head_repository": None},
    ],
)
def test_a_run_of_another_commit_source_or_workflow_is_ignored(changes):
    server = GitHub({100: pull()}, [run_record(**changes)])
    assert server.admit() == {100: "no-run-for-head"}
    assert not server.reruns


def test_the_newest_run_of_the_head_decides():
    held_then_tested = [run_record(id=41), run_record(id=42)]
    server = GitHub({100: pull()}, held_then_tested, {41: HELD_JOBS, 42: TESTED_JOBS})
    assert server.admit() == {100: "not-held"}
    assert not server.reruns


def test_a_held_cancelled_run_is_rerun():
    """The fail-fast controller cancels a run after the gate fails; the gate job still says why."""
    server = GitHub({100: pull()}, [run_record(conclusion="cancelled")])
    assert server.admit() == {100: "rerun-requested"}


def test_a_run_that_changed_before_the_write_is_not_rerun():
    server = GitHub({100: pull()}, [run_record()])
    original = server.api

    def api(endpoint):
        pages = original(endpoint)
        if endpoint.endswith("/actions/runs/42"):
            # Another sweep or a maintainer started attempt 2 after the jobs were read.
            return [{**pages[0], "run_attempt": 2, "status": "in_progress"}]
        return pages

    results = gate.admit(REPOSITORY, graphql=server.graphql, api=api, rerun=server.rerun)
    assert [result["outcome"] for result in results] == ["changed"]
    assert not server.reruns


def test_only_settled_pull_requests_that_target_main_are_swept():
    pulls = {
        100: pull(),
        101: pull("REVIEW_REQUIRED", head="c" * 40),
        102: pull(base="release/0.15.0", head="d" * 40),
        103: pull(state="CLOSED", head="e" * 40),
        104: pull(head="f" * 40),
    }
    runs = [
        run_record(),
        run_record(id=43, head_sha="c" * 40, head_branch="pull-request/101"),
        run_record(id=44, head_sha="d" * 40, head_branch="pull-request/102"),
        run_record(id=45, head_sha="e" * 40, head_branch="pull-request/103"),
    ]
    server = GitHub(pulls, runs, dict.fromkeys((42, 43, 44, 45), HELD_JOBS))
    assert server.admit() == {100: "rerun-requested", 104: "no-run-for-head"}
    assert server.reruns == [42]


def test_the_sweep_reads_every_page_of_pull_requests():
    pulls = {number: pull("REVIEW_REQUIRED", head=f"{number:040x}") for number in range(1, 121)}
    pulls[120] = pull()
    server = GitHub(pulls, [run_record(head_branch="pull-request/120")])
    assert server.admit() == {120: "rerun-requested"}
    assert [query["cursor"] for query in server.queries] == [None, "50", "100"]


def test_a_long_conversation_list_is_read_in_full_before_a_rerun():
    """The listing shows a hundred conversations; an unresolved one beyond them still holds the run."""
    server = GitHub({100: pull(threads=[True] * 150 + [False])}, [run_record()])
    assert server.admit() == {}
    assert not server.reruns
    server = GitHub({100: pull(threads=[True] * 151)}, [run_record()])
    assert server.admit() == {100: "rerun-requested"}


def test_one_unreadable_pull_request_does_not_stop_the_sweep():
    pulls = {100: pull(), 101: pull(head="c" * 40)}
    runs = [run_record(), run_record(id=43, head_sha="c" * 40, head_branch="pull-request/101")]
    server = GitHub(pulls, runs, {42: HELD_JOBS, 43: HELD_JOBS})
    original = server.api

    def api(endpoint):
        if "pull-request%2F100" in endpoint:
            raise gate.GateError("unavailable")
        return original(endpoint)

    results = gate.admit(REPOSITORY, graphql=server.graphql, api=api, rerun=server.rerun)
    assert {result["pr"]: result["outcome"] for result in results} == {100: "error", 101: "rerun-requested"}
    assert server.reruns == [43]


def test_a_rejected_rerun_is_reported_and_an_unreadable_listing_stops_the_sweep():
    server = GitHub({100: pull()}, [run_record()])

    def reject(repository, run_id):
        raise gate.GateError("GitHub did not accept the rerun request for run 42")

    results = gate.admit(REPOSITORY, graphql=server.graphql, api=server.api, rerun=reject)
    error = "GitHub did not accept the rerun request for run 42"
    assert results == [{"pr": 100, "head": SHA, "run": 42, "error": error, "outcome": "error"}]

    def down(query, variables):
        raise gate.GateError("unavailable")

    with pytest.raises(gate.GateError, match="unavailable"):
        gate.admit(REPOSITORY, graphql=down, api=server.api, rerun=server.rerun)


@pytest.mark.parametrize("repository", ["aisim", "ai-dynamo/aisim/extra", "ai dynamo/aisim", ""])
def test_a_malformed_repository_is_rejected(repository):
    with pytest.raises(gate.GateError, match="owner/name"):
        gate.pull_request_review(repository, 100, lambda *_: pytest.fail("no request expected"))


def test_adapters_send_only_the_intended_requests():
    reply = subprocess.CompletedProcess([], 0, '{"data": {"repository": {}}}')
    with patch.object(subprocess, "run", return_value=reply) as call:
        variables = {"owner": "ai-dynamo", "name": "aisim", "number": 100, "cursor": None}
        assert gate.github_graphql("query", variables) == {"repository": {}}
        assert call.call_args.args[0] == [
            "gh",
            "api",
            "graphql",
            "-f",
            "query=query",
            "-f",
            "owner=ai-dynamo",
            "-f",
            "name=aisim",
            "-F",
            "number=100",
        ]
    with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, '[{"jobs": []}]')) as call:
        assert gate.github_api("fixture") == [{"jobs": []}]
        assert call.call_args.args[0] == ["gh", "api", "--paginate", "--slurp", "fixture"]
    with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "")) as call:
        gate.rerun_workflow(REPOSITORY, 42)
        assert call.call_args.args[0] == ["gh", "api", "--method", "POST", f"repos/{REPOSITORY}/actions/runs/42/rerun"]


@pytest.mark.parametrize(
    "output",
    ['{"errors": [{"message": "denied"}], "data": {"repository": null}}', '{"data": null}', "[]", "not json"],
)
def test_a_graphql_error_or_malformed_reply_is_not_review_evidence(output):
    reply = subprocess.CompletedProcess([], 0, output)
    with patch.object(subprocess, "run", return_value=reply), pytest.raises(gate.ReadError, match="review state"):
        gate.github_graphql("query", {})


def test_adapter_failures_become_gate_errors():
    failure = subprocess.CalledProcessError(1, ["gh"], stderr="HTTP 403")
    with patch.object(subprocess, "run", side_effect=failure):
        with pytest.raises(gate.ReadError, match="Cannot read review state"):
            gate.github_graphql("query", {})
        with pytest.raises(gate.ReadError, match="Cannot read Full CI metadata"):
            gate.github_api("fixture")
        with pytest.raises(gate.GateError, match="did not accept the rerun"):
            gate.rerun_workflow(REPOSITORY, 42)


def _main(monkeypatch, tmp_path, command, **environment):
    summary = tmp_path / "summary.md"
    monkeypatch.setattr("sys.argv", ["review_gate.py", command])
    for key, value in {"GITHUB_REPOSITORY": REPOSITORY, "GITHUB_STEP_SUMMARY": str(summary), **environment}.items():
        monkeypatch.setenv(key, value)
    return summary


def test_check_reports_a_hold_as_waiting_for_review_not_as_a_test_failure(tmp_path, monkeypatch):
    summary = _main(monkeypatch, tmp_path, "check", GITHUB_REF=COPY, GITHUB_SHA=SHA, GITHUB_EVENT_NAME="push")
    server = GitHub({100: pull("REVIEW_REQUIRED", [False])})
    with patch.object(gate, "github_graphql", server.graphql), pytest.raises(SystemExit) as stopped:
        gate.main()
    assert str(stopped.value).startswith("::error title=Full CI held for review::PR #100: review decision is")
    assert "No validation ran" in str(stopped.value)
    assert "### Full CI held for review" in summary.read_text()
    assert "not a test failure" in summary.read_text()


def test_check_reports_unreadable_evidence_as_a_plain_error(tmp_path, monkeypatch):
    summary = _main(monkeypatch, tmp_path, "check", GITHUB_REF=COPY, GITHUB_SHA=SHA, GITHUB_EVENT_NAME="push")
    with patch.object(gate, "github_graphql", GitHub({}).graphql), pytest.raises(SystemExit) as stopped:
        gate.main()
    assert str(stopped.value) == "::error::PR #100 is not open"
    assert not summary.exists()


def test_check_passes_a_lifecycle_push_without_reading_review_state(tmp_path, monkeypatch):
    environment = {"GITHUB_REF": "refs/heads/main", "GITHUB_SHA": SHA, "GITHUB_EVENT_NAME": "push"}
    summary = _main(monkeypatch, tmp_path, "check", **environment)
    with patch.object(gate, "github_graphql", side_effect=AssertionError("no request expected")):
        gate.main()
    assert "does not apply" in summary.read_text()


def test_admit_writes_a_summary_and_warns_about_an_unexamined_pull_request(tmp_path, monkeypatch, capsys):
    summary = _main(monkeypatch, tmp_path, "admit")
    results = [
        {"pr": 100, "head": SHA, "run": 42, "outcome": "rerun-requested"},
        {"pr": 101, "head": OLD_SHA, "outcome": "error", "error": "unavailable"},
    ]
    with patch.object(gate, "admit", return_value=results):
        gate.main()
    text = summary.read_text()
    assert f"| #100 | `{SHA}` | 42 | `rerun-requested` |" in text
    assert "does not produce validation evidence" in text
    assert "::warning::PR #101 was not examined: unavailable" in capsys.readouterr().out


def load_workflow(name):
    return yaml.load((ROOT / ".github/workflows" / name).read_text(), Loader=yaml.BaseLoader)


def test_full_ci_holds_every_expensive_job_behind_the_review_gate():
    jobs = load_workflow("ci.yml")["jobs"]
    review = jobs["review-gate"]
    assert review["name"] == gate.GATE_JOB
    assert review["needs"] == "verify-target"
    assert review["runs-on"] == "ubuntu-24.04"
    assert review["permissions"] == {"contents": "read", "pull-requests": "read"}
    assert "if" not in review
    checkout, check = review["steps"]
    assert checkout["with"]["ref"] == "${{ github.sha }}"
    assert checkout["with"]["persist-credentials"] == "false"
    assert check["run"] == "python3 scripts/ci/review_gate.py check"
    assert set(check["env"]) == {"GH_TOKEN"}
    assert "review-gate" in jobs["fast-ci"]["needs"]
    assert "review-gate" in jobs["readiness"]["needs"]

    def prerequisites(name):
        found, pending = set(), [name]
        while pending:
            needs = jobs[pending.pop()].get("needs", [])
            for need in [needs] if isinstance(needs, str) else needs:
                if need not in found:
                    found.add(need)
                    pending.append(need)
        return found

    # Only the two entry checks may run before the gate; neither uses a protected runner.
    before_gate = {"verify-target", "select-full-ci", "review-gate"}
    for name in before_gate:
        assert jobs[name]["runs-on"] == "ubuntu-24.04"
    for name in set(jobs) - before_gate:
        assert "review-gate" in prerequisites(name), name


def test_controller_executes_only_default_branch_code_with_scoped_permissions():
    workflow = load_workflow("full-ci-review-admit.yml")
    assert set(workflow["on"]) == {"schedule", "workflow_dispatch"}
    assert workflow["on"]["schedule"] == [{"cron": "*/5 * * * *"}]
    assert workflow["permissions"] == {}
    assert workflow["concurrency"] == {"group": "full-ci-review-admit", "cancel-in-progress": "false"}
    (job_config,) = workflow["jobs"].values()
    assert job_config["if"] == "github.event_name == 'schedule' || github.ref == 'refs/heads/main'"
    assert job_config["permissions"] == {"contents": "read", "pull-requests": "read", "actions": "write"}
    assert job_config["runs-on"] == "ubuntu-24.04"
    checkout, sweep = job_config["steps"]
    assert checkout["with"]["ref"] == "${{ github.workflow_sha }}"
    assert checkout["with"]["persist-credentials"] == "false"
    assert checkout["with"]["sparse-checkout"] == "scripts/ci"
    assert sweep["run"] == "python3 scripts/ci/review_gate.py admit"
    assert set(sweep["env"]) == {"GH_TOKEN"}
    text = json.dumps(workflow)
    assert "pull_request" not in workflow["on"] and "github.event.pull_request" not in text
    assert "actions" not in load_workflow("ci.yml")["permissions"]


def test_fast_ci_runs_these_regression_tests():
    policy = load_workflow("fast-ci.yml")["jobs"]["policy"]
    step = next(step for step in policy["steps"] if step.get("name") == "Check active workflow contracts")
    assert "tests/test_review_gate.py" in step["env"]["WORKFLOW_CONTRACT_TESTS"].split()
