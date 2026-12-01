# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify per-source and per-repeat integrity of the grouped replay evidence."""

import gzip
import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EVIDENCE = Path(__file__).resolve().parents[1] / "benchmarks/evidence/grouped-pd-replay"


@pytest.mark.parametrize(
    ("file", "fault", "error"),
    [
        ("predictions.json.gz", "missing source", "prediction sources differ for short"),
        ("cli-runs.json.gz", "wrong digest", "CLI output digests differ for pd"),
        ("cli-runs.json.gz", "missing repeat", "CLI output digests differ for pd"),
        ("cli-runs.json.gz", "missing suite", "matrix suites differ"),
        ("cli-runs.json.gz", "null suite", "CLI cases differ for pd"),
        ("cli-runs.json.gz", "list suite", "CLI cases differ for pd"),
        ("cli-runs.json.gz", "missing raw checksums", "invalid raw CLI checksums for pd"),
        ("cli-runs.json.gz", "missing host metrics", "invalid CLI host metrics for pd"),
    ],
)
def test_rehashed_evidence_must_still_match_the_recorded_runs(tmp_path, file, fault, error):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    path = copied / file
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    if fault == "missing source":
        del data["short"]["b9aa0cc1e"]
    elif fault == "missing suite":
        del data["pd"]
    elif fault == "null suite":
        data["pd"] = None
    elif fault == "list suite":
        data["pd"] = []
    else:
        run = next(iter(data["pd"].values()))["4c830ee59"]
        if fault == "wrong digest":
            run["output_sha256"][0] = "0" * 64
        elif fault == "missing raw checksums":
            del run["raw_sha256"]
        elif fault == "missing host metrics":
            del run["host_metrics"]
        else:
            run["output_sha256"].pop()
    with gzip.open(path, "wt", compresslevel=1) as stream:
        json.dump(data, stream)
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["hashes"][file] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))

    result = subprocess.run([sys.executable, copied / "replay.py", "verify"], capture_output=True, text=True)
    assert result.returncode == 1
    assert error in result.stderr


def test_short_matrix_verifies_without_separate_cli_runs():
    result = subprocess.run([sys.executable, EVIDENCE / "replay.py", "verify"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "short: 288 verified inputs, 1 run(s) per case and source" in result.stdout


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("raw_sha256", None, "invalid raw CLI checksums"),
        ("raw_sha256", "a" * 64, "invalid raw CLI checksums"),
        ("raw_sha256", ["a" * 64], "invalid raw CLI checksums"),
        ("raw_sha256", ["a" * 64, "A" * 64], "invalid raw CLI checksums"),
        ("raw_sha256", ["a" * 64, "g" * 64], "invalid raw CLI checksums"),
        ("raw_sha256", ["a" * 64, "a" * 63], "invalid raw CLI checksums"),
        ("raw_sha256", ["a" * 64, 1], "invalid raw CLI checksums"),
        ("host_metrics", None, "invalid CLI host metrics"),
        ("host_metrics", {}, "invalid CLI host metrics"),
        ("host_metrics", [{}], "invalid CLI host metrics"),
        ("host_metrics", [{}, {}], "missing CLI host metrics"),
        ("wall_time_ms", True, "invalid CLI host metric wall_time_ms"),
        ("wall_time_ms", "3", "invalid CLI host metric wall_time_ms"),
        ("wall_time_ms", float("inf"), "invalid CLI host metric wall_time_ms"),
        ("wall_time_ms", float("nan"), "invalid CLI host metric wall_time_ms"),
        ("wall_time_ms", 10**400, None),
    ],
)
def test_per_repeat_cli_measurements(field, value, error):
    verify_cli_run = runpy.run_path(str(EVIDENCE / "replay.py"))["verify_cli_run"]
    expected = ["b" * 64] * 2
    run = {
        "output_sha256": expected,
        "raw_sha256": ["a" * 64] * 2,
        "host_metrics": [
            {"processed_output_tokens_per_s": 1.5, "processed_tokens_per_s": 4.5, "wall_time_ms": 42} for _ in expected
        ],
    }
    if field == "wall_time_ms":
        run["host_metrics"][1][field] = value
    else:
        run[field] = value
    if error:
        with pytest.raises(ValueError, match=error):
            verify_cli_run(run, expected, "pd fixture")
    else:
        verify_cli_run(run, expected, "pd fixture")
