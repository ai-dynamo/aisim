# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical GDN/PLE pool capacity; expectations calculated from tensor shapes."""

from unittest.mock import patch

import pytest

from aiconfigurator_core.sdk import memory

from .test_qwen38_flash_next import _model

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("tp,token_bytes", [(1, 25344), (8, 13056)])
@pytest.mark.parametrize("state_slots", [1, 17, 1025])
@pytest.mark.parametrize("ssm_dtype,ssm_bytes", [("float32", 4), ("bfloat16", 2)])
def test_physical_state_slots_and_qsa_request_slots_are_independent(tp, token_bytes, state_slots, ssm_dtype, ssm_bytes):
    model = _model(tp=tp)
    model._mamba_ssm_dtype = ssm_dtype
    # 36 GDN layers: recurrence in resolved SSM dtype plus BF16 convolution history.
    gdn = 36 * ((48 // tp) * 128 * 128 * ssm_bytes + ((2 * 16 * 128 + 48 * 128) // tp) * 3 * 2)
    # One PLE layer: BF16 [10240,9] convolution plus shared int64 [2] history.
    ple = 10240 * 9 * 2 + 2 * 8
    budget = state_slots * (gdn + ple) + 17 * 12384 + (1024 + 64) * token_bytes
    options = dict(qwen_mamba_state_slots=state_slots, qwen_qsa_request_slots=17, qwen_qsa_page_size=64)
    assert model.get_kvcache_max_tokens(budget, **options) == 1024
    assert model.get_kvcache_max_tokens(budget - 1, **options) == 960
    assert model.get_kvcache_max_tokens(0, **options) == 0


def test_omitted_state_count_keeps_legacy_default_and_explicit_count_can_stand_alone():
    model = _model()
    budget = model.get_kvcache_bytes_per_sequence(100)
    assert model.get_kvcache_max_tokens(budget) == 100
    assert model.get_kvcache_max_tokens(budget, qwen_mamba_state_slots=1) == 100
    assert model.get_kvcache_max_tokens(budget, qwen_mamba_state_slots=2) == 0


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "17", 2**32])
def test_invalid_state_count_fails_before_model_build_or_fallback(bad):
    with patch.object(memory.KVCacheEstimator, "from_request") as build:
        with pytest.raises(ValueError, match="qwen_mamba_state_slots"):
            memory.estimate_kv_cache(
                "unused",
                "b300_sxm",
                "sglang",
                max_num_tokens=128,
                max_batch_size=16,
                memory_fraction_kind="of_total",
                memory_fraction_value=0.8,
                qwen_mamba_state_slots=bad,
                allow_naive_fallback=True,
            )
        build.assert_not_called()
    with pytest.raises(ValueError, match="qwen_mamba_state_slots"):
        _model().get_kvcache_max_tokens(1e12, qwen_mamba_state_slots=bad)


def test_explicit_state_count_cannot_use_naive_fallback():
    with (
        patch.object(memory.KVCacheEstimator, "from_request", side_effect=ValueError("native unavailable")),
        patch.object(memory.NaiveKVCacheEstimator, "from_model_path") as fallback,
    ):
        with pytest.raises(ValueError, match="native unavailable"):
            memory.estimate_kv_cache(
                "unused",
                "b300_sxm",
                "sglang",
                max_num_tokens=128,
                max_batch_size=16,
                memory_fraction_kind="of_total",
                memory_fraction_value=0.8,
                qwen_mamba_state_slots=17,
                allow_naive_fallback=True,
            )
        fallback.assert_not_called()


def test_explicit_state_count_rejects_non_qwen_model():
    # A normal non-Qwen model exposes the inverse but cannot interpret Qwen slots.
    class OtherModel:
        def get_kvcache_max_tokens(self, budget):
            return int(budget)

    with (
        patch.object(memory, "get_model", return_value=OtherModel()),
        pytest.raises(ValueError, match="Qwen pool inputs require"),
    ):
        memory.KVCacheEstimator.from_request(
            "unused",
            "b300_sxm",
            "sglang",
            max_num_tokens=128,
            max_batch_size=16,
            qwen_mamba_state_slots=17,
        )
