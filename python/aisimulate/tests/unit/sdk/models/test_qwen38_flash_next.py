# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import pickle
from unittest.mock import patch

import pytest

from aiconfigurator_core.sdk import common, config, memory, models
from aiconfigurator_core.sdk.errors import SolNotImplementedError
from aiconfigurator_core.sdk.perf_database import get_database_view
from aiconfigurator_core.sdk.utils import _parse_hf_config_json

pytestmark = pytest.mark.unit


def _raw_config() -> dict:
    layer_types = ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 12
    return {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "quant_algo": "nvfp4",
        "quantization_config": {
            "ignore": [
                "*.self_attn.*",
                "*.linear_attn.*",
                "*.mlp.shared_expert.*",
                "*hyper_connection*",
                "*.ple.*",
            ]
        },
        "text_config": {
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hidden_size": 2560,
            "intermediate_size": 0,
            "vocab_size": 248320,
            "max_position_embeddings": 262144,
            "layer_types": layer_types,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 20_000_000,
            "make_ngram_vocab_size_divisible_by": 128,
            "ple_embedding_dtype": "float8_e4m3fn",
        },
    }


def _model(*, placement: str | None = "resident", tp: int = 8):
    raw = _raw_config()
    info = _parse_hf_config_json(raw)
    info["raw_config"] = raw
    model_config = config.ModelConfig(
        tp_size=tp,
        moe_tp_size=1,
        moe_ep_size=tp,
        qwen_ple_placement=placement,
    )
    with patch.object(models, "_get_model_info", return_value=info):
        return models.get_model("RadixArk/Qwen3.8-Flash-Next-NVFP4", model_config, "sglang")


def _spec(op) -> tuple[str, dict]:
    document = json.loads(op._spec_json())
    return next(iter(document.items()))


def test_qwen38_flash_next_config_parses_pinned_geometry() -> None:
    parsed = _parse_hf_config_json(_raw_config())
    extra = parsed["extra_params"]

    assert parsed["architecture"] == "Qwen4ExpForConditionalGeneration"
    assert isinstance(extra, common.Qwen38FlashNextConfig)
    assert extra.layer_types.count("linear_attention") == 36
    assert extra.layer_types.count("full_attention") == 12
    assert (extra.num_experts, extra.topk, extra.moe_inter_size) == (512, 10, 640)
    assert (extra.indexer_n_heads, extra.indexer_kv_heads, extra.indexer_budget) == (4, 1, 2048)
    assert extra.ple_layer_ids == (2,)
    assert extra.ple_placement == "unresolved"


def test_qwen38_flash_next_requires_explicit_ple_placement() -> None:
    with pytest.raises(ValueError, match="qwen_ple_placement"):
        _model(placement=None)


def test_qwen38_flash_next_builds_qsa_hc_ple_and_mixed_precision() -> None:
    model = _model(placement="pinned")
    specs = {op._name: _spec(op) for op in model.context_ops}

    assert specs["context_qsa_module"][0] == "QwenQsa"
    assert specs["context_qsa_module"][1]["scale_factor"] == 12.0
    assert specs["context_qsa_module"][1]["projection_dtype"] == "bfloat16"
    assert specs["context_qsa_module"][1]["kv_dtype"] == "bfloat16"
    assert specs["context_qsa_module"][1]["indexer_budget"] == 2048
    assert specs["context_hc_mix"][1]["scale_factor"] == 97.0
    assert specs["context_hc_combine"][1]["scale_factor"] == 96.0
    assert specs["context_ple_module"][1]["placement"] == "pinned"
    assert specs["context_ple_module"][1]["table_dtype"] == "float8_e4m3fn"
    assert specs["context_gdn_moe"][1]["quant_mode"] == "nvfp4"
    assert specs["context_gdn_shared_gate_up_gemm"][1]["quant_mode"] == "bfloat16"
    assert "context_attention" not in specs
    assert model.activation_hidden_size == 4 * 2560
    assert model.ple_host_weight_bytes > 6_000_000_000


@pytest.mark.parametrize("placement", ["resident", "pinned", "file"])
def test_qwen_module_ops_pickle_round_trip(placement: str) -> None:
    model = _model(placement=placement)
    for name in ("context_qsa_module", "context_hc_mix", "context_ple_module"):
        op = next(op for op in model.context_ops if op._name == name)
        restored = pickle.loads(pickle.dumps(op))
        assert restored._spec_json() == op._spec_json()


def test_qwen38_flash_next_memory_keeps_full_kv_and_fixed_state() -> None:
    model = _model(placement="resident")
    fixed = model.get_kvcache_bytes_per_sequence(0)
    one_token = model.get_kvcache_bytes_per_sequence(1) - fixed

    assert fixed > 0
    assert one_token == 13056
    assert model.get_kvcache_elements_per_token() == 6528
    assert model._qsa_state_bytes_per_request() == 12384
    assert fixed == model._gdn_state_bytes_per_request() + model._ple_state_bytes_per_request() + 12384
    assert model.get_kvcache_bytes_per_sequence(2048) > model.get_kvcache_bytes_per_sequence(1)


@pytest.mark.parametrize("tp,token_bytes", [(1, 25344), (2, 13056), (4, 13056), (8, 13056)])
def test_qsa_memory_retains_replicated_index_keys(tp: int, token_bytes: int) -> None:
    model = _model(tp=tp)
    assert model._qsa_kv_bytes_per_token() == token_bytes
    assert model._qsa_state_bytes_per_request() == 12384
    fixed = model.get_kvcache_bytes_per_sequence(0)
    assert model.get_kvcache_max_tokens(fixed) == 0
    assert model.get_kvcache_max_tokens(fixed + 100 * token_bytes) == 100


def test_qsa_index_state_stays_bf16_with_fp8_full_kv() -> None:
    model = _model()
    model.config.kvcache_quant_mode = common.KVCacheQuantMode.fp8
    # 12 full-KV layers at 512 bytes/token plus 768 bytes of BF16 index K.
    assert model._qsa_kv_bytes_per_token() == 6912
    assert model.get_kvcache_elements_per_token() == 6912
    assert model._qsa_state_bytes_per_request() == 12384


@pytest.mark.parametrize("slots,page", [(1, 4), (17, 64), (257, 256)])
def test_qsa_pool_capacity_counts_reserved_slots_and_padding(slots: int, page: int) -> None:
    model = _model()
    capacity = 1024
    # Runtime buffers: full K/V, compressed K, layered pending K, shared RoPE.
    pool_bytes = (capacity + page) * 12 * 2 * 256 * 2
    pool_bytes += ((capacity + page) // 4) * 12 * 128 * 2
    pool_bytes += slots * 4 * (12 * 128 * 2 + 3 * 8)
    budget = pool_bytes + model._gdn_state_bytes_per_request() + model._ple_state_bytes_per_request()
    kwargs = dict(qwen_qsa_request_slots=slots, qwen_qsa_page_size=page)
    assert model.get_kvcache_max_tokens(budget, **kwargs) == capacity
    assert model.get_kvcache_max_tokens(budget - 1, **kwargs) == capacity - page


@pytest.mark.parametrize("slots,page", [(None, 64), (2, None), (True, 64), (0, 64), (2, 1), (2, 6)])
def test_qsa_pool_capacity_rejects_invalid_layout(slots, page) -> None:
    with pytest.raises(ValueError, match="qwen_qsa"):
        _model().get_kvcache_max_tokens(1e9, qwen_qsa_request_slots=slots, qwen_qsa_page_size=page)


def test_public_memory_preserves_qsa_pool_inverse() -> None:
    model = _model()
    with patch.object(memory, "get_model", return_value=model):
        estimator = memory.KVCacheEstimator.from_request(
            "test",
            "b300_sxm",
            "sglang",
            "0.5.17",
            max_num_tokens=128,
            max_batch_size=16,
            qwen_qsa_request_slots=17,
            qwen_qsa_page_size=64,
        )
    inverse = estimator.breakdown["tokens_from_kv_bytes"]
    budget = model._gdn_state_bytes_per_request() + model._ple_state_bytes_per_request()
    budget += 17 * 12384 + (1024 + 64) * 13056
    assert inverse(budget) == 1024


def test_qwen_modules_execute_through_rust_sol_and_reject_offload_guessing() -> None:
    database = get_database_view(
        "b300_sxm",
        "sglang",
        "0.5.17",
        allow_missing_data=True,
        database_mode="SOL",
        allow_unlisted_version=True,
    )
    resident = _model(placement="resident")
    for name in ("context_qsa_module", "context_hc_mix", "context_ple_module"):
        op = next(op for op in resident.context_ops if op._name == name)
        result = op._engine_query(database, batch_size=2, s=128, prefix=64, x=256)
        assert float(result) > 0
        assert result.source == "sol"

    offloaded = _model(placement="pinned")
    ple = next(op for op in offloaded.context_ops if op._name == "context_ple_module")
    with pytest.raises(SolNotImplementedError, match="requires measured transfer/prefetch overlap"):
        ple._engine_query(database, batch_size=2, s=128)
