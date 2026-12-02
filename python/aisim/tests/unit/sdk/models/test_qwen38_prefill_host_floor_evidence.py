# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8-Flash-Next prefill host floor constants equal their evidence.

benchmarks/evidence/qwen38-prefill-host-floor/recompute.py derives
PREFILL_LAUNCH_COST and PREFILL_HOST_EXPOSED from the committed per-shape
table; the Rust source must hold exactly what it prints.
"""

import importlib.util
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[6]
RUST = ROOT / "crates/core/src/perfmodel/operators/qwen38.rs"
SCRIPT = ROOT / "benchmarks/evidence/qwen38-prefill-host-floor/recompute.py"


@pytest.fixture(scope="module")
def evidence():
    spec = importlib.util.spec_from_file_location("qwen38_prefill_host_floor", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = module.load()
    table = module.launch_cost(rows)
    return table, module.exposed_share(rows, table)


def _rust() -> str:
    return RUST.read_text(encoding="utf-8")


def test_launch_cost_table_is_the_script_output(evidence):
    table, _ = evidence
    block = _rust().split("const PREFILL_LAUNCH_COST", 1)[1].split("];", 1)[0]
    rust = {
        (system, int(tp), int(ep)): (int(short), int(long), float(us))
        for system, tp, ep, short, long, us in re.findall(
            r'\(\s*"(\w+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*([\d.]+)\s*\)', block
        )
    }
    assert rust == {cell: (c["short"], c["long"], c["us"]) for cell, c in table.items()}


def test_exposed_share_is_the_script_output(evidence):
    _, share = evidence
    (rust,) = re.findall(r"pub const PREFILL_HOST_EXPOSED: f64 = ([\d.]+);", _rust())
    assert share["shapes"] == 12
    assert float(rust) == share["b"]
