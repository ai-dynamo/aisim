# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8-Flash-Next MTP decode-iteration table equals its evidence.

benchmarks/evidence/qwen38-mtp-iteration/recompute.py derives MTP_ITERATION_US
from the committed per-bucket and FPM tables; the Rust source must hold exactly
what it prints.
"""

import csv
import importlib.util
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[6]
RUST = ROOT / "crates/core/src/perfmodel/operators/qwen38.rs"
SCRIPT = ROOT / "benchmarks/evidence/qwen38-mtp-iteration/recompute.py"
NUMBER = r"\s*([\d.]+)\s*"
PAIR = rf"\({NUMBER},{NUMBER}\)"
CELL = r'\(\s*"(\w+)",\s*(\d+),\s*(\d+),'
RANGE = r"\s*\(\s*(\d+),\s*(\d+)\s*\),?\s*\)"
ROW = rf"{CELL}\s*\[\s*{PAIR},\s*{PAIR},\s*{PAIR},?\s*\],{NUMBER},{RANGE}"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("qwen38_mtp_iteration", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def evidence(script):
    return script.rounded(script.derive(*script.load()))


def test_readme_residual_table_is_the_script_output(script, evidence):
    """The README's model-against-FPM table is, line for line, what the script prints for the table the code holds."""
    expected = script.residual_table(evidence, script.load()[1])
    lines = (SCRIPT.parent / "README.md").read_text(encoding="utf-8").splitlines()
    start = lines.index(expected[0])
    end = next((i for i in range(start, len(lines)) if not lines[i].startswith("|")), len(lines))
    assert lines[start:end] == expected


def test_mtp_iteration_table_is_the_script_output(evidence):
    block = RUST.read_text(encoding="utf-8").split("const MTP_ITERATION_US", 1)[1].split("];", 1)[0]
    rust = {}
    for match in re.findall(ROW, block):
        system, tp, ep, *values, lo, hi = match
        numbers = [float(v) for v in values]
        parts = tuple(zip(numbers[0:6:2], numbers[1:6:2], strict=True))
        rust[(system, int(tp), int(ep))] = {"parts": parts, "idle": numbers[6], "range": (int(lo), int(hi))}
    assert len(rust) == 8
    assert rust == evidence


def test_mtp_iteration_lanes_are_the_served_lanes_of_the_evidence(script):
    """Each cell's GDN verify lane and state dtype in the Rust key are the ones its traces served with; the raw FPM
    table holds one capture served on another lane (H200 TP2/EP2 c1, FlashInfer), which the script's filter leaves
    out, and every capture it keeps served the cell's lane and dtype."""
    names = {"FlashInfer": "flashinfer", "ReplaySsm": "replayssm", "Triton": "triton"}
    block = RUST.read_text(encoding="utf-8").split("const MTP_ITERATION_LANE", 1)[1].split("];", 1)[0]
    rust = {
        (system, int(tp), int(ep)): (names[lane], dtype)
        for system, tp, ep, lane, dtype in re.findall(
            r'\(\s*\(\s*"(\w+)",\s*(\d+),\s*(\d+)\s*\),\s*GdnVerifyLane::(\w+),\s*"(\w+)"\s*\)', block
        )
    }
    buckets, fpm = script.load()
    served = {cell: {(r["gdn_verify_lane"], r["ssm_dtype"]) for r in rows.values()} for cell, rows in buckets.items()}
    assert rust == {cell: next(iter(lanes)) for cell, lanes in served.items()}
    with open(SCRIPT.parent / "fpm_bybs.csv", newline="") as stream:
        raw = list(csv.DictReader(stream))
    off_lane = {
        (r["capture"], r["gdn_verify_lane"], r["ssm_dtype"])
        for r in raw
        if (r["gdn_verify_lane"], r["ssm_dtype"]) not in served[(r["system"], int(r["tp"]), int(r["ep"]))]
    }
    assert off_lane == {("447793-s42-c1", "flashinfer", "float32")}
    kept = {(cell, capture) for cell, captures in fpm.items() for capture in captures}
    raw_captures = {((r["system"], int(r["tp"]), int(r["ep"])), r["capture"]) for r in raw}
    assert raw_captures - kept == {(("h200_sxm", 2, 2), "447793-s42-c1")}
    for cell, captures in fpm.items():
        for rows in captures.values():
            assert {(r["gdn_verify_lane"], r["ssm_dtype"]) for r in rows.values()} == served[cell], cell
