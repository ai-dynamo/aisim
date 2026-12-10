# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
from collector.vllm import plans_xpu
from collector.vllm.plans_xpu import XPU_SKIPS, get_xpu_system, xpu_skipped

pytestmark = pytest.mark.unit

_ATTENTION_FIELDS = ("batch_size", "input_len", "num_heads", "num_kv_heads", "head_dim", "window_size")
_ATTENTION_PROPS = {"q_per_kv": lambda row: row.num_heads // row.num_kv_heads}


@pytest.mark.parametrize("value", [None, "", "b200_sxm"])
def test_xpu_collection_needs_a_known_system(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("COLLECTOR_SYSTEM", raising=False)
    else:
        monkeypatch.setenv("COLLECTOR_SYSTEM", value)
    with pytest.raises(RuntimeError, match="--gpu"):
        get_xpu_system()


def test_every_entry_names_an_op_and_a_known_system():
    for entry in XPU_SKIPS:
        assert entry["op"]
        systems = entry["system"] if isinstance(entry["system"], list) else [entry["system"]]
        assert set(systems) <= set(plans_xpu.SYSTEMS)


def test_b60_attention_leaves_out_unsupported_head_configs(monkeypatch):
    monkeypatch.setenv("COLLECTOR_SYSTEM", "b60")
    rows = [
        [1, 64, 8, 8, 128, 0],  # kept
        [1, 64, 8, 8, 64, 128],  # kept: head_dim 64 with a 128 window
        [1, 64, 8, 8, 256, 0],  # head_dim outside the sweep
        [1, 64, 8, 8, 64, 1024],  # window outside the sweep
        [1, 64, 64, 2, 128, 0],  # GQA ratio 32 > 16
        [1, 64, 8, 8, 128, 128],  # sliding window with head_dim 128
    ]

    @xpu_skipped("attention_context", fields=_ATTENTION_FIELDS, props=_ATTENTION_PROPS)
    def getter():
        return rows

    assert getter() == rows[:2]


def test_b60_moe_leaves_out_tp_and_ep_together(monkeypatch):
    monkeypatch.setenv("COLLECTOR_SYSTEM", "b60")
    rows = [[1, 1], [2, 1], [1, 4], [2, 2]]

    @xpu_skipped(
        "moe",
        fields=("tp", "ep"),
        props={"parallel": lambda row: "tp_ep" if row.tp > 1 and row.ep > 1 else ("ep" if row.ep > 1 else "tp")},
    )
    def getter():
        return rows

    assert getter() == rows[:3]
