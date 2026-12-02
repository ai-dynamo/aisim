# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8-Flash-Next MTP decode-iteration table equals its evidence.

benchmarks/evidence/qwen38-mtp-iteration/recompute.py derives MTP_ITERATION_US
from the committed per-bucket and FPM tables; the Rust source must hold exactly
what it prints.
"""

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
    """The README's model-against-FPM table is what the script prints for the table the code holds."""
    readme = (SCRIPT.parent / "README.md").read_text(encoding="utf-8")
    fpm = script.load()[1]
    for cell, (inside, outside) in script.residuals(evidence, fpm).items():
        row = (
            f"| {cell[0]} TP{cell[1]}/EP{cell[2]} | {script.span(inside)} | {script.span(outside, with_batches=True)} |"
        )
        assert row in readme.splitlines(), row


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
