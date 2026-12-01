# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify per-source and per-repeat integrity of the grouped replay evidence."""

import gzip
import hashlib
import json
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
        run = next(iter(data["pd"].values()))["4c830ee59"]["output_sha256"]
        if fault == "wrong digest":
            run[0] = "0" * 64
        else:
            run.pop()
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
