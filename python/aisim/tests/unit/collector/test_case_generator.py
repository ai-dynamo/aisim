# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for model-specific collector case declarations."""

from __future__ import annotations

import pytest
from collector import case_generator
from collector.case_generator import get_attention_head_configs, get_common_moe_test_cases, get_sglang_moe_backend

pytestmark = pytest.mark.unit


# Two profiles at the same physical (heads, kv, head_dim, window) tuple: one no-sink,
# one with sink. population_key omits sink, so they collide on the same key.
_SINK_COLLISION_SWEEP = {
    "head_profiles": [
        {"id": "nosink", "head_dim": 64, "window_sizes": [0], "query_head_counts": [8], "kv_head_options": [1]},
        {
            "id": "sink",
            "head_dim": 64,
            "window_sizes": [0],
            "query_head_counts": [8],
            "kv_head_options": [1],
            "has_attention_sink": True,
        },
    ],
}


def _dedup_sink(monkeypatch, *, xpu):
    monkeypatch.setattr(case_generator, "_xpu_available", lambda: xpu)
    configs = get_attention_head_configs(_SINK_COLLISION_SWEEP, phase="context", include_model_profiles=False)
    assert len(configs) == 1  # both fold onto one persisted key either way
    return configs[0]


def test_sink_wins_shared_key_on_xpu(monkeypatch) -> None:
    # XPU: sink selects a distinct kernel, so it replaces the no-sink first-seen case.
    assert _dedup_sink(monkeypatch, xpu=True).has_attention_sink is True


def test_sink_dedup_is_noop_off_xpu(monkeypatch) -> None:
    # NV/default: sink is a same-kernel arg, so the upstream first-seen (no-sink) case stands.
    assert _dedup_sink(monkeypatch, xpu=False).has_attention_sink is False


QWEN38_MAX_FP8 = "Qwen/Qwen3.8-2.4T-A95B-FP8"


def test_qwen38_fp8_recipe_pins_only_blackwell_moe_runner(monkeypatch):
    """The FP8 artifact follows its serving recipe; bf16 keeps the base default."""
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", QWEN38_MAX_FP8)

    cases = get_common_moe_test_cases()
    assert cases

    for sm_version in (100, 103):
        assert {get_sglang_moe_backend(case, "fp8_block", sm_version) for case in cases} == {"flashinfer_trtllm"}
        assert {get_sglang_moe_backend(case, "bfloat16", sm_version) for case in cases} == {"triton"}


# --- MoE model sweeps ------------------------------------------------------------

_SWEEPS = {
    "verify": {
        "token_counts": [1, 2, 4],
        "token_expert_distributions": [{"name": "zipf", "power_law_alpha": 1.04}],
    }
}


def _moe_row(**overrides):
    row = {
        "model_path": "example/moe",
        "hidden_size": 2560,
        "inter_size": 640,
        "topk": 10,
        "num_experts": 512,
        "quantization_modes": ["nvfp4", "fp8_block"],
        "model_sweeps": [{"sweep": "verify", "quantization_modes": ["nvfp4"], "parallel_sizes": [[1, 2], [2, 1]]}],
    }
    return {**row, **overrides}


def _model_sweep_cases(monkeypatch, rows, sweeps=_SWEEPS):
    base = {**case_generator._required_base_common_case_values("moe"), "model_sweeps": sweeps}
    monkeypatch.setattr(case_generator, "_required_base_common_case_values", lambda name: base)
    monkeypatch.setattr(case_generator, "_model_case_values", lambda op, **_kw: rows if op == "moe" else [])
    return case_generator.get_model_sweep_moe_test_cases()


def test_moe_model_sweep_adds_its_tokens_and_routing_at_the_rows_layouts(monkeypatch):
    cases = _model_sweep_cases(monkeypatch, [_moe_row(), _moe_row(model_path="other/moe", model_sweeps=None)])
    assert [(case.tp, case.ep) for case in cases] == [(1, 2), (2, 1)]
    for case in cases:
        assert (case.model_name, case.num_tokens_list) == ("example/moe", [1, 2, 4])
        assert (case.token_expert_distribution, case.power_law_alpha) == ("zipf", 1.04)
        assert case.quantization_modes == ("nvfp4",)
        assert case.hidden_size == 2560 and case.num_experts == 512


def test_moe_model_sweep_without_modes_plans_the_rows_modes(monkeypatch):
    row = _moe_row(model_sweeps=[{"sweep": "verify", "parallel_sizes": [[1, 4]]}])
    (case,) = _model_sweep_cases(monkeypatch, [row])
    assert case.quantization_modes == ("nvfp4", "fp8_block")


@pytest.mark.parametrize(
    ("entry", "row_modes", "error"),
    [
        ({"sweep": "missing", "parallel_sizes": [[1, 1]]}, ["nvfp4"], "names sweep 'missing'"),
        ({"sweep": "verify", "quantization_modes": ["bfloat16"], "parallel_sizes": [[1, 1]]}, ["nvfp4"], "subset"),
        ({"sweep": "verify", "quantization_modes": ["nvfp4"], "parallel_sizes": [[1, 1]]}, None, "subset"),
        ({"sweep": "verify", "quantization_modes": [], "parallel_sizes": [[1, 1]]}, ["nvfp4"], "subset"),
        ({"sweep": "verify", "parallel_sizes": [[1, 3]]}, ["nvfp4"], "cannot shard"),
        ({"sweep": "verify", "parallel_sizes": [[3, 1]]}, ["nvfp4"], "cannot shard"),
        ({"sweep": "verify", "parallel_sizes": [[1, 2, 1]]}, ["nvfp4"], "not a \\[tp, ep\\] pair"),
        ({"sweep": "verify", "parallel_sizes": []}, ["nvfp4"], "non-empty list"),
    ],
)
def test_moe_model_sweep_declarations_that_do_not_resolve_raise(monkeypatch, entry, row_modes, error):
    row = _moe_row(model_sweeps=[entry], quantization_modes=row_modes)
    with pytest.raises((TypeError, ValueError), match=error):
        _model_sweep_cases(monkeypatch, [row])


def test_moe_model_sweep_rows_keep_the_shared_grid(monkeypatch):
    """A row's model sweeps leave its shared-grid cases as they were."""
    rows = [_moe_row()]
    monkeypatch.setattr(case_generator, "_model_case_values", lambda op, **_kw: rows if op == "moe" else [])
    shared = get_common_moe_test_cases()
    assert {case.token_expert_distribution for case in shared} == {"balanced", "power_law"}
    assert {case.quantization_modes for case in shared} == {("nvfp4", "fp8_block")}


@pytest.mark.parametrize(
    "distributions",
    [
        [{"name": "power_law", "power_law_alpha": 1.2}],
        [{"name": "zipf", "power_law_alpha": 1.04}, {"name": "balanced", "power_law_alpha": 0.0}],
        [{"name": "balanced"}],
    ],
)
def test_moe_model_sweep_rejects_a_distribution_the_shared_grid_times(monkeypatch, distributions):
    sweeps = {"verify": {"token_counts": [1, 2, 4], "token_expert_distributions": distributions}}
    with pytest.raises(ValueError, match="repeats the shared grid's distributions"):
        _model_sweep_cases(monkeypatch, [_moe_row()], sweeps)
