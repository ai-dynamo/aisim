# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retry one scheduled release qualification when its self-hosted containers were killed."""

import json
import os
import re
import subprocess

REPO = "ai-dynamo/aisim"
WORKFLOW = "release-nightly-ci.yml"
RUNNER = "prod-aisim-default-amd64-v1"
KILLED = re.compile(
    r"Error: failed to run script step: command terminated with non-zero exit code: "
    r"error executing command \[sh -e /__w/_temp/[0-9a-f-]+\.sh\], exit code 137"
)


def get(path, *, paginate=False):
    flags = ["--paginate", "--slurp"] if paginate else []
    return json.loads(subprocess.check_output(["gh", "api", *flags, f"repos/{REPO}/{path}"], timeout=60))


def current_failure(run_id, sha):
    # A newer run or a manual retry supersedes this completion event.
    runs = get(f"actions/workflows/{WORKFLOW}/runs?branch=main&per_page=1")["workflow_runs"]
    if len(runs) != 1:
        return False
    run = runs[0]
    return (
        run["id"] == run_id
        and run["path"] == f".github/workflows/{WORKFLOW}"
        and run["repository"]["full_name"] == run["head_repository"]["full_name"] == REPO
        and run["head_branch"] == "main"
        and run["head_sha"] == sha
        and run["event"] == "schedule"
        and run["run_attempt"] == 1
        and run["status"] == "completed"
        and run["conclusion"] == "failure"
    )


def interrupted(job):
    # Require the probe/packager failure AND the runner's subsequent teardown failure.
    if job["labels"] != [RUNNER] or not re.fullmatch(
        r"FPE Support Matrix \(release/[\w.-]+\) / (Release FPE \(.+\)|Qualify release FPE artifact)", job["name"]
    ):
        return False
    failed = [s["name"] for s in job["steps"] if s["conclusion"] == "failure"]
    operation = (
        "Probe the complete release shard"
        if " / Release FPE (" in job["name"]
        else "Require complete same-wheel coverage and all required probes"
    )
    if not failed or failed[0] != operation:
        return False
    if not any(name.startswith("Post Run actions/checkout@") for name in failed):
        return False
    if any(not name.startswith(("Run actions/upload-artifact@", "Post Run actions/checkout@")) for name in failed[1:]):
        return False

    job_id = job["id"]
    if job["check_run_url"] != f"https://api.github.com/repos/{REPO}/check-runs/{job_id}":
        return False
    annotations = get(f"check-runs/{job_id}/annotations?per_page=100", paginate=True)
    kinds = set()
    for page in annotations:
        for annotation in page:
            if annotation["annotation_level"] != "failure":
                continue
            message = annotation["message"]
            if KILLED.fullmatch(message):
                kinds.add("killed")
            elif message.startswith("TypeError: Converting circular structure to JSON\n"):
                kinds.add("cleanup")
            elif message.startswith("Executing the custom container implementation failed."):
                kinds.add("container")
            elif message != "Process completed with exit code 1.":
                return False
    return kinds == {"killed", "cleanup", "container"}


def main():
    run_id = int(os.environ["RELEASE_RUN_ID"])
    sha = os.environ["RELEASE_SHA"]
    if not current_failure(run_id, sha):
        print("No matching failed first attempt.")
        return
    pages = get(f"actions/runs/{run_id}/attempts/1/jobs?per_page=100", paginate=True)
    jobs = [job for page in pages for job in page["jobs"]]
    if (
        not jobs
        or any(page["total_count"] != len(jobs) for page in pages)
        or len({j["id"] for j in jobs}) != len(jobs)
        or any(
            j["run_id"] != run_id
            or j["run_attempt"] != 1
            or j["head_sha"] != sha
            or j["status"] != "completed"
            or j["conclusion"] not in {"failure", "skipped", "success"}
            for j in jobs
        )
    ):
        raise SystemExit("Incomplete, inconsistent or cancelled attempt. Leaving qualification unchanged.")
    failures = [job for job in jobs if job["conclusion"] == "failure"]
    if not failures or not all(interrupted(job) for job in failures):
        print("Failures do not all match interrupted release containers. No retry.")
        return
    if current_failure(run_id, sha):
        print(f"Retrying {len(failures)} interrupted job(s) and their dependents for run {run_id}.")
        subprocess.run(
            ["gh", "api", "--method", "POST", f"repos/{REPO}/actions/runs/{run_id}/rerun-failed-jobs"],
            check=True,
            timeout=60,
        )


if __name__ == "__main__":
    main()
