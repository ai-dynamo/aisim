# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8-Flash-Next nextn-3 graph terms by batch equal their evidence.

benchmarks/evidence/qwen38-mtp-graph-by-batch/derive.py derives VERIFY_GRAPH_BY_BATCH_US,
DRAFT_DECODE_GRAPH_BY_BATCH_US and the B300 TP1 rows of DRAFT_QSA_ATTENTION_US from terms.csv and the per-batch medians
of the nextn-3 cells; the Rust source must hold exactly what it derives.
"""

import importlib.util
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[6]
RUST = ROOT / "crates/core/src/perfmodel/operators/qwen38.rs"
SCRIPT = ROOT / "benchmarks/evidence/qwen38-mtp-graph-by-batch/derive.py"
NUMBER = r"\s*(-?[\d.]+)\s*"
ROW = rf'\(\s*"(\w+)",\s*(\d+),\s*(\d+),\s*(\d+),{NUMBER},{NUMBER}\)'


def rows(name):
    text = RUST.read_text(encoding="utf-8").split(f"const {name}", 1)[1].split("];", 1)[0]
    return [
        (system, int(tp), int(lo), int(hi), float(base), float(per))
        for system, tp, lo, hi, base, per in re.findall(ROW, text)
    ]


@pytest.fixture(scope="module")
def evidence():
    spec = importlib.util.spec_from_file_location("qwen38_mtp_by_batch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.derive(*module.load())


def test_verify_rows_are_the_script_output(evidence):
    # Sort by deployment only: the sort is stable, so each deployment's rows keep
    # their order on both sides and the comparison checks it too.
    key = lambda row: (row[0], row[1])
    assert sorted(rows("VERIFY_GRAPH_BY_BATCH_US"), key=key) == sorted(evidence[0], key=key)


def test_draft_decode_rows_are_the_script_output(evidence):
    assert rows("DRAFT_DECODE_GRAPH_BY_BATCH_US") == evidence[1]


def test_b300_draft_qsa_rows_are_the_script_output(evidence):
    b300 = [row for row in rows("DRAFT_QSA_ATTENTION_US") if row[:2] == ("b300_sxm", 1)]
    assert b300 == evidence[2]


def test_the_levels_are_the_priced_cells(evidence):
    """The ranges above a step read the cells the table prices (VERIFY_GRAPH_US, MTP_GRAPH_US)."""
    text = RUST.read_text(encoding="utf-8")
    cells = evidence[3]["cells"]
    assert '("h200_sxm", 4, 1008.2)' in text
    assert '("b300_sxm", 1, 453.8)' in text
    assert '("b300_sxm", 1, 78.2, 105.1)' in text
    assert round(cells["h200_tp4_verify"], 1) == 1008.2
    assert round(cells["b300_tp1_verify"], 1) == 453.8
    assert round(cells["b300_tp1_draft_decode"], 1) == 105.1
