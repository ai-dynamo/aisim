# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8-Flash-Next MTP constants at nextn 2 equal their evidence.

benchmarks/evidence/qwen38-mtp-iteration-nextn2/recompute.py derives MTP_ITERATION_NEXTN2_US, MTP_GRAPH_NEXTN2_US,
VERIFY_GRAPH_NEXTN2_US and DRAFT_QSA_ATTENTION_NEXTN2_US from the committed per-bucket, FPM and graph-term tables; the
Rust source must hold exactly what it prints, and the README's tables must be its output.
"""

import csv
import importlib.util
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[6]
RUST = ROOT / "crates/core/src/perfmodel/operators/qwen38.rs"
SCRIPT = ROOT / "benchmarks/evidence/qwen38-mtp-iteration-nextn2/recompute.py"
NUMBER = r"\s*(-?[\d.]+)\s*"
PAIR = rf"\({NUMBER},{NUMBER}\)"
ITERATION_ROW = (
    rf'\(\s*"(\w+)",\s*(\d+),\s*(\d+),\s*\[\s*{PAIR},\s*{PAIR},\s*{PAIR},?\s*\],{NUMBER},'
    r"\s*\(\s*(\d+),\s*(\d+)\s*\),?\s*\)"
)
GRAPH_ROW = rf'\(\s*"(\w+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*{PAIR},\s*{PAIR},?\s*\)'
VERIFY_ROW = rf'\(\s*"(\w+)",\s*(\d+),\s*(\d+),\s*(\d+),{NUMBER},\s*(true|false),?\s*\)'
QSA_ROW = rf'\(\s*"(\w+)",\s*(\d+),\s*(\d+),\s*(\d+),{NUMBER},{NUMBER}\)'


def block(name):
    return RUST.read_text(encoding="utf-8").split(f"const {name}", 1)[1].split("];", 1)[0]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("qwen38_mtp_nextn2", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def evidence(script):
    return script.rounded(script.derive(*script.load()))


def test_iteration_rows_are_the_script_output(evidence):
    rust = []
    for match in re.findall(ITERATION_ROW, block("MTP_ITERATION_NEXTN2_US")):
        system, tp, ep, *values, lo, hi = match
        numbers = [float(v) for v in values]
        parts = tuple(zip(numbers[0:6:2], numbers[1:6:2], strict=True))
        rust.append(((system, int(tp), int(ep)), parts, numbers[6], (int(lo), int(hi))))
    assert len(rust) == 3
    assert rust == evidence[0]


def test_graph_rows_are_the_script_output(evidence):
    rust = [
        ((system, int(tp), 1), (int(lo), int(hi)), (float(eb), float(ep)), (float(db), float(dp)))
        for system, tp, lo, hi, eb, ep, db, dp in re.findall(GRAPH_ROW, block("MTP_GRAPH_NEXTN2_US"))
    ]
    assert len(rust) == 3
    assert rust == evidence[1]


def test_draft_qsa_rows_are_the_script_output(evidence):
    rust = [
        ((system, int(tp), 1), (int(lo), int(hi)), float(base), float(per))
        for system, tp, lo, hi, base, per in re.findall(QSA_ROW, block("DRAFT_QSA_ATTENTION_NEXTN2_US"))
    ]
    assert len(rust) == 4
    assert rust == evidence[2]


def test_verify_rows_are_the_script_output(evidence):
    rust = [
        ((system, int(tp), 1), (int(lo), int(hi)), float(us), flag == "true")
        for system, tp, lo, hi, us, flag in re.findall(VERIFY_ROW, block("VERIFY_GRAPH_NEXTN2_US"))
    ]
    assert len(rust) == 3
    assert rust == evidence[3]


def test_lanes_are_the_served_lanes_of_the_evidence():
    """Each deployment's GDN verify lane and state dtype in the Rust key are the ones its traces served with."""
    names = {"FlashInfer": "flashinfer", "ReplaySsm": "replayssm", "Triton": "triton"}
    rust = {
        (system, int(tp), int(ep)): (names[lane], dtype)
        for system, tp, ep, lane, dtype in re.findall(
            r'\(\s*\(\s*"(\w+)",\s*(\d+),\s*(\d+)\s*\),\s*GdnVerifyLane::(\w+),\s*"(\w+)"\s*\)',
            block("MTP_ITERATION_NEXTN2_LANE"),
        )
    }
    with open(SCRIPT.parent / "buckets.csv", newline="") as stream:
        served = {
            (r["system"], int(r["tp"]), int(r["ep"])): (r["gdn_verify_lane"], r["ssm_dtype"])
            for r in csv.DictReader(stream)
        }
    assert rust == served


def readme_table(first_line):
    lines = (SCRIPT.parent / "README.md").read_text(encoding="utf-8").splitlines()
    start = lines.index(first_line)
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines))
    return lines[start:end]


def test_readme_tables_are_the_script_output(script, evidence):
    buckets, fpm, graph = script.load()
    rows = [(cell, parts, idle, span) for cell, parts, idle, span in evidence[0]]
    residuals = script.residual_table(rows, fpm)
    assert readme_table(residuals[0]) == residuals
    validation = script.validation_table(script.validation(buckets, graph))
    assert readme_table(validation[0]) == validation
