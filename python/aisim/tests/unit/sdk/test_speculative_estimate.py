# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Includes changes adapted from:
# https://github.com/ai-dynamo/aiconfigurator/blob/6290c161a354da5250c391bd43372b2e9c6f4a51/tests/unit/cli/test_estimate_speculative.py

"""Speculative decoding in single-point estimates (agg/static paths).

Uses Qwen3-8B model metadata and checked-in h100_sxm vLLM tables with the
eagle3 scheme (chain k3) to exercise scheme resolution, model construction,
native draft cost estimation, and the accepted-token progress of an aggregated
run together.

The tests compose one estimate from ``aisim_core`` (``speculative_estimate``).
"""

from __future__ import annotations

import pytest

from aisim_core.sdk.speculation import SpeculationConfig

from .estimate_support import speculative_estimate

pytestmark = pytest.mark.unit

EAGLE3_CONFIG = {
    "model_type": "llama",
    "num_hidden_layers": 1,
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "draft_vocab_size": 32000,
    "sliding_window": None,
    "use_sliding_window": False,
}
ACCEPTED_TOKENS = 1.8  # measured gsm8k chain E+1 = 2.80


def _eagle3(**params) -> SpeculationConfig:
    return SpeculationConfig(
        kind="eagle3", params=params or {"num_speculative_tokens": 3}, draft_config=dict(EAGLE3_CONFIG)
    )


COMMON = dict(
    model_path="Qwen/Qwen3-8B",
    system_name="h100_sxm",
    backend_name="vllm",
    backend_version="0.24.0",
    isl=64,
    osl=261,
    batch_size=8,
    gemm_quant_mode="bfloat16",
    kvcache_quant_mode="bfloat16",
    fmha_quant_mode="bfloat16",
)


def _tpot(mode, **inputs):
    return speculative_estimate(mode, **inputs).get_result_dict()["tpot"]


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.parametrize("mode", ["static_gen", "agg"])
def test_fpm_target_with_op_draft_is_rejected_and_op_level_still_prices_the_draft(mode):
    from aisim_core.sdk.errors import InvalidEngineConfigurationError

    inputs = dict(**{**COMMON, "osl": 2}, speculation=_eagle3(), accepted_tokens=ACCEPTED_TOKENS)
    # AISim 0.15.0 was the last release that priced an FPM target plus OP draft operations.
    with pytest.raises(InvalidEngineConfigurationError, match="Hybrid FPM/OP speculative decoding") as caught:
        speculative_estimate(mode, forward_model="fpm", **inputs)
    assert "Option 1" in str(caught.value) and "Option 2" in str(caught.value)

    # The same request with operation-level timing prices target and draft work.
    summary = speculative_estimate(mode, forward_model="op_level", **inputs)
    costs = summary.get_generation_latency_dict() if mode == "static_gen" else summary.get_per_ops_data()["mix_step"]
    drafts = {name: cost for name, cost in costs.items() if name.startswith("draft_")}
    target = {name: cost for name, cost in costs.items() if not name.startswith("draft_")}
    assert sum(drafts.values()) > 0 and sum(target.values()) > 0
    assert not any(name.startswith("fpm_forward") for name in costs)
    assert summary.get_result_dict()["tpot"] > 0


@pytest.mark.usefixtures("raw_data_coordinates")
def test_aggregate_prices_different_draft_work_at_identical_verification_width():
    from aisim_core.sdk import common, models
    from aisim_core.sdk.config import ModelConfig
    from aisim_core.sdk.perf_database import get_database_view
    from aisim_core.sdk.rust_engine_step import _cached_engine_handle

    costs, tpots = [], []
    for tree in ([1, 1, 1], [3]):
        args = {**COMMON, "isl": 4000, "osl": 64}
        tpots.append(
            _tpot("agg", ctx_tokens=128, speculation=_eagle3(tree_shape=tree), accepted_tokens=ACCEPTED_TOKENS, **args)
        )
        model = models.get_model(
            COMMON["model_path"],
            ModelConfig(
                tp_size=1,
                pp_size=1,
                gemm_quant_mode=common.GEMMQuantMode.bfloat16,
                kvcache_quant_mode=common.KVCacheQuantMode.bfloat16,
                fmha_quant_mode=common.FMHAQuantMode.bfloat16,
                speculation=_eagle3(tree_shape=tree),
            ),
            "vllm",
        )
        handle = _cached_engine_handle(model, get_database_view("h100_sxm", "vllm", "0.24.0"))
        indices = [i for i, op in enumerate(model.generation_ops) if op._name.startswith("draft_")]
        costs.append(sum(row[1] for row in handle.evaluate_generation_ops(indices, batch_size=28, s=4033)))
    # Target width, acceptance and prefill graph are equal; the measured
    # native draft-query difference must reach the aggregate TPOT.
    assert costs[0] > costs[1]
    assert tpots[0] > tpots[1]
    assert tpots[0] - tpots[1] == pytest.approx((costs[0] - costs[1]) / 2.8, rel=1e-10)


@pytest.mark.usefixtures("raw_data_coordinates")
def test_agg_scheme_folds_acceptance():
    baseline = _tpot("agg", **COMMON)
    spec = _tpot("agg", speculation=_eagle3(), accepted_tokens=ACCEPTED_TOKENS, **COMMON)
    # verify-width rounds cost more than an AR step but commit 2.8
    # tokens: TPOT must land strictly between round/1 and baseline.
    assert 0 < spec < baseline
    # progress fold is 1 + accepted = 2.8: the speedup cannot exceed it.
    assert baseline / spec < 2.8
    # accepted_tokens must actually drive the scheduled progress: the same
    # scheme at zero acceptance pays the verify round for one token
    # per step and must be strictly slower.
    zero = _tpot("agg", speculation=_eagle3(), accepted_tokens=0.0, **COMMON)
    assert spec < zero


@pytest.mark.usefixtures("raw_data_coordinates")
def test_aggregate_draft_model_prices_full_native_draft_work():
    import math

    tpots, draft_costs = [], []
    for draft_path in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"):
        # A standalone draft model that proposes three tokens, of which 1.8 are accepted.
        scheme = SpeculationConfig(
            kind="draft_model", params={"num_speculative_tokens": 3}, draft_model_path=draft_path
        )
        tpots.append(
            _tpot(
                "agg",
                ctx_tokens=128,
                speculation=scheme,
                accepted_tokens=ACCEPTED_TOKENS,
                **{**COMMON, "isl": 4000, "osl": 64},
            )
        )
        # Independent width-one checkpoint estimates: one full prefill
        # amortized over chunks, plus three forwards for seven decode requests.
        prefill = speculative_estimate(
            "static_ctx", **{**COMMON, "model_path": draft_path, "batch_size": 1, "isl": 4000, "osl": 2}
        )
        generation = _tpot("static_gen", **{**COMMON, "model_path": draft_path, "batch_size": 7, "isl": 4032, "osl": 2})
        draft_costs.append(prefill.get_result_dict()["ttft"] / math.ceil(4000 / 128) + 3 * generation)
    assert tpots[1] > tpots[0]
    assert tpots[1] - tpots[0] == pytest.approx((draft_costs[1] - draft_costs[0]) / 2.8, rel=1e-10)
