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
        ("comparisons.json.gz", "invented intermediate value", "stage attribution differs for short"),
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
    elif fault == "invented intermediate value":
        stages = data["short"]["0.31.0 full_conv_ring both True False"]["stages"]
        field = "committed_prefill_tokens"
        assert [stage["fields"][field] for stage in stages] == [[100, 114], [114, 98]]
        stages[0]["fields"][field][1] = stages[1]["fields"][field][0] = 110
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
    ("suite", "name", "stage_index", "fault"),
    [
        ("pd", "tight-coarse-on-async", 0, "missing"),
        ("pd", "tight-coarse-on-async", 0, "duplicate"),
        ("aggregate", "glm-0.31.0-coarse-off-async", 0, "incorrect cause"),
        ("short", "0.31.0 full_conv_ring neither True True", 1, "incorrect restoring mask"),
    ],
)
def test_recorded_stages_follow_adjacent_source_predictions(suite, name, stage_index, fault):
    verifier = runpy.run_path(str(EVIDENCE / "replay.py"))
    read = verifier["read"]
    inputs = (
        read(EVIDENCE / "inputs/short.json.gz")
        if suite == "short"
        else read(EVIDENCE / "inputs/configs.json.gz")[suite]
    )
    row = read(EVIDENCE / "comparisons.json.gz")[suite][name]
    predictions = read(EVIDENCE / "predictions.json.gz")[suite]
    masks = read(EVIDENCE / "manifest.json")["controls"]["admission-and-prefix"]["short_restoring_masks"]
    check = verifier["verify_stages"]
    check(suite, name, inputs[name], row, predictions, masks)
    stages = row["stages"]
    if fault == "missing":
        stages.pop(stage_index)
    elif fault == "duplicate":
        stages.insert(stage_index, stages[stage_index])
    elif fault == "incorrect cause":
        stages[stage_index]["cause"] = "aggregate_prefix_and_admission"
    else:
        assert stages[stage_index]["restoring_mask"] == 1
        stages[stage_index]["restoring_mask"] = 5
    with pytest.raises(ValueError, match="stage attribution differs|restoring mask differs"):
        check(suite, name, inputs[name], row, predictions, masks)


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
