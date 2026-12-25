# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for MXFP4/MXFP8 block-32 weight scales and per-token KV ceiling."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest

import aisim_core.sdk.operations as ops
from aisim.capacity import estimate_kv_bytes_per_token, estimate_num_gpu_blocks
from aisim_core.sdk import common, config
from aisim_core.sdk.backends.factory import get_backend
from aisim_core.sdk.models import get_model
from aisim_core.sdk.models.base import _MODEL_REGISTRY, BaseModel
from aisim_core.sdk.models.glm53flash import Glm53FlashModel
from aisim_core.sdk.models.helpers import MXFP8_BLOCK_SIZE, infer_mxfp8_scale_lanes
from aisim_core.sdk.models.kimi_k3 import KimiK3Model
from aisim_core.sdk.models.llama import LLAMAModel

pytestmark = pytest.mark.unit

_MXFP4_MOE_MODES = frozenset(
    {
        common.MoEQuantMode.w4a16_mxfp4,
        common.MoEQuantMode.w4a8_mxfp4_mxfp8,
        common.MoEQuantMode.w4a8_mxfp4_mxfp8_trtllm,
        common.MoEQuantMode.w4a16_mxfp4_cutlass,
        common.MoEQuantMode.w4a16_mxfp4_humming,
    }
)


def _write_dir(root, name: str, raw_config: dict, hf_quant_config: dict | None = None) -> str:
    target = root / name
    target.mkdir(parents=True, exist_ok=True)
    (target / "config.json").write_text(json.dumps(raw_config))
    if hf_quant_config is not None:
        (target / "hf_quant_config.json").write_text(json.dumps(hf_quant_config))
    return str(target)


def test_weight_memory_parity_between_rust_and_python():
    for mode in common.GEMMQuantMode:
        assert mode.weight_memory == float(mode.value.memory)
        op = ops.GEMM("g", 1, 64, 64, mode)
        assert op.get_weights() == 64 * 64 * mode.weight_memory

    for mode in common.MoEQuantMode:
        if mode in _MXFP4_MOE_MODES:
            assert mode.value.memory == 0.5
            assert mode.weight_memory == 17 / 32
        else:
            assert mode.weight_memory == float(mode.value.memory)
        op = ops.MoE("m", 1, 64, 64, 2, 8, 1, 1, mode, "uniform", 1)
        assert op.get_weights() == 3 * 64 * 64 * 8 * mode.weight_memory


def test_mxfp4_scale_bytes_across_moe_ops_and_models(tmp_path):
    elements = 3 * 512 * 1024 * 16 // 4
    expected_scales = elements / 32

    for mode in _MXFP4_MOE_MODES:
        moe_mxfp4 = ops.MoE("m", 1, 512, 1024, 2, 16, 2, 2, mode, "uniform", 1)
        moe_int4 = ops.MoE("m", 1, 512, 1024, 2, 16, 2, 2, common.MoEQuantMode.int4_wo, "uniform", 1)
        assert moe_mxfp4.get_weights() - moe_int4.get_weights() == expected_scales

        ec_mxfp4 = ops.MoEExpertCompute(
            "ec",
            1,
            hidden_size=512,
            inter_size=1024,
            topk=2,
            num_experts=16,
            moe_ep_size=4,
            quant_mode=mode,
            workload_distribution="uniform",
            attention_dp_size=1,
            inference_phase="context",
        )
        ec_int4 = ops.MoEExpertCompute(
            "ec",
            1,
            hidden_size=512,
            inter_size=1024,
            topk=2,
            num_experts=16,
            moe_ep_size=4,
            quant_mode=common.MoEQuantMode.w4afp8,
            workload_distribution="uniform",
            attention_dp_size=1,
            inference_phase="context",
        )
        assert ec_mxfp4.get_weights() - ec_int4.get_weights() == expected_scales

        mega_mxfp4 = ops.DeepSeekV4MegaMoEModule("mm", 1, 512, 1024, 2, 16, 2, 2, mode, "balanced")
        mega_int4 = ops.DeepSeekV4MegaMoEModule("mm", 1, 512, 1024, 2, 16, 2, 2, common.MoEQuantMode.w4afp8, "balanced")
        assert mega_mxfp4.get_weights() - mega_int4.get_weights() == expected_scales

    gpt_oss_raw = {
        "architectures": ["GptOssForCausalLM"],
        "model_type": "gpt_oss",
        "num_hidden_layers": 2,
        "hidden_size": 512,
        "intermediate_size": 512,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 1024,
        "max_position_embeddings": 4096,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "quantization_config": {"quant_method": "mxfp4"},
    }
    gpt_dir = _write_dir(tmp_path, "gpt_oss_mxfp4", gpt_oss_raw)
    mxfp4_model = get_model(gpt_dir, config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1), "vllm")
    assert mxfp4_model.config.moe_quant_mode == common.MoEQuantMode.w4a16_mxfp4
    int4_model = get_model(
        gpt_dir,
        config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, moe_quant_mode=common.MoEQuantMode.int4_wo),
        "vllm",
    )
    gpt_expert_scales = 2 * 3 * 512 * 512 * 8 / 32
    assert mxfp4_model.get_resident_weights_bytes() - int4_model.get_resident_weights_bytes() == gpt_expert_scales

    fpm_model = get_model(
        gpt_dir,
        config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, forward_model="fpm"),
        "vllm",
    )
    assert fpm_model.get_resident_weights_bytes() == mxfp4_model.get_resident_weights_bytes()

    # DeepSeekModel.get_weight_memory_bytes must stay consistent with weight_memory
    # when swapping out dense layers from an MXFP4-routed timing graph.
    dsv3_raw = {
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "num_hidden_layers": 4,
        "first_k_dense_replace": 1,
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "moe_intermediate_size": 512,
        "num_attention_heads": 16,
        "num_key_value_heads": 16,
        "kv_lora_rank": 512,
        "q_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 16,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "vocab_size": 2048,
        "max_position_embeddings": 4096,
    }
    dsv3_dir = _write_dir(tmp_path, "dsv3_mxfp4", dsv3_raw)
    dsv3_mxfp4 = get_model(
        dsv3_dir,
        config.ModelConfig(
            tp_size=2,
            moe_tp_size=2,
            moe_ep_size=1,
            gemm_quant_mode=common.GEMMQuantMode.fp8_block,
            moe_quant_mode=common.MoEQuantMode.w4a8_mxfp4_mxfp8,
        ),
        "sglang",
    )
    dsv3_w4afp8 = get_model(
        dsv3_dir,
        config.ModelConfig(
            tp_size=2,
            moe_tp_size=2,
            moe_ep_size=1,
            gemm_quant_mode=common.GEMMQuantMode.fp8_block,
            moe_quant_mode=common.MoEQuantMode.w4afp8,
        ),
        "sglang",
    )
    # Only the 3 MoE layers (not the 1 dense layer) carry MXFP4 routed experts.
    dsv3_expected_scales = 3 * 3 * 1024 * 512 * 16 / 2 / 32
    assert dsv3_mxfp4.get_weight_memory_bytes() - dsv3_w4afp8.get_weight_memory_bytes() == dsv3_expected_scales


def test_mxfp8_scale_bytes_on_ops_and_validation():
    gemm = ops.GEMM("g", 3, 64, 48, common.GEMMQuantMode.fp8_block)
    assert gemm._mxfp8_scale_bytes([], []) == 0.0
    assert gemm._mxfp8_scale_bytes(["fp8"], []) == 0.0
    assert gemm._mxfp8_scale_bytes(["fp8_block"], []) == 64 * 2 * 3

    emb = ops.Embedding("emb", 1, 128, 40, 0.3, quant_mode=common.GEMMQuantMode.fp8_block)
    host_emb = ops.HostEmbedding("host_emb", 1, 128, 40, quant_mode=common.GEMMQuantMode.fp8_block)
    assert emb._mxfp8_scale_bytes(["fp8_block"], []) == 128 * 2
    assert host_emb._mxfp8_scale_bytes(["fp8_block"], []) == 0.0

    bf16_gemm = ops.GEMM("bf16", 1, 64, 64, common.GEMMQuantMode.bfloat16)
    fb_primary_owned = ops.FallbackOp("fb_primary", primary=bf16_gemm, fallback=[gemm])
    assert fb_primary_owned._mxfp8_scale_bytes(["fp8_block"], []) == 0.0

    ew = ops.ElementWise("ew", 1, 64, 64, 0.8)
    fb_fallback = ops.FallbackOp("fb_fallback", primary=ew, fallback=[gemm])
    assert fb_fallback._mxfp8_scale_bytes(["fp8_block"], []) == 64 * 2 * 3

    with pytest.raises(ValueError, match="unknown GEMM quant mode"):
        gemm._mxfp8_scale_bytes(["not_a_mode"], [])
    with pytest.raises(ValueError, match="unknown GEMM quant mode"):
        gemm._mxfp8_scale_bytes(["fp8_ootb"], [])
    with pytest.raises(ValueError, match="unknown MoE quant mode"):
        gemm._mxfp8_scale_bytes([], ["not_a_moe_mode"])


def test_mxfp8_scale_residency_on_minimax_m3_qwen35_qwen4exp_and_nemotron_shortcut(tmp_path):
    # 1. MiniMax-M3 MIXED_PRECISION: MXFP8 non-expert GEMMs + NVFP4 routed experts.
    m3_raw = {
        "architectures": ["MiniMaxM3ForCausalLM"],
        "model_type": "minimax_m3",
        "num_hidden_layers": 2,
        "hidden_size": 512,
        "intermediate_size": 1024,
        "moe_intermediate_size": 512,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 1024,
        "max_position_embeddings": 4096,
    }
    m3_mxfp8_dir = _write_dir(
        tmp_path,
        "m3_mxfp8",
        m3_raw,
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.0.mlp.shared_experts.gate_proj": {"quant_algo": "MXFP8"},
                    "model.layers.0.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
                },
            }
        },
    )
    m3_fp8_128_dir = _write_dir(
        tmp_path,
        "m3_fp8_128",
        m3_raw,
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.0.mlp.shared_experts.gate_proj": {"quant_algo": "FP8_BLOCK_SCALES"},
                    "model.layers.0.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
                },
            }
        },
    )
    m3_mxfp8 = get_model(m3_mxfp8_dir, config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1), "sglang")
    m3_fp8_128 = get_model(m3_fp8_128_dir, config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1), "sglang")
    m3_explicit_same = get_model(
        m3_mxfp8_dir,
        config.ModelConfig(
            tp_size=1,
            moe_tp_size=1,
            moe_ep_size=1,
            gemm_quant_mode=common.GEMMQuantMode.fp8_block,
        ),
        "sglang",
    )
    m3_explicit_bf16 = get_model(
        m3_mxfp8_dir,
        config.ModelConfig(
            tp_size=1,
            moe_tp_size=1,
            moe_ep_size=1,
            gemm_quant_mode=common.GEMMQuantMode.bfloat16,
        ),
        "sglang",
    )
    assert m3_mxfp8._mxfp8_gemm_scale_modes == ("fp8_block",)
    assert m3_mxfp8._mxfp8_moe_scale_modes == ()
    assert m3_fp8_128._mxfp8_gemm_scale_modes == ()
    assert m3_explicit_same._mxfp8_gemm_scale_modes == ("fp8_block",)
    # Shared expert gate_up (2*512 x 512) + ffn2 (512 x 512) across 2 layers.
    expected_m3_scales = 2 * (2 * 512 * 512 + 512 * 512) / MXFP8_BLOCK_SIZE
    assert m3_mxfp8.get_resident_weights_bytes() - m3_fp8_128.get_resident_weights_bytes() == expected_m3_scales
    # Explicitly forwarding the checkpoint's inferred fp8_block pricing lane must
    # preserve physical MXFP8 scale bytes rather than dropping them.
    assert m3_explicit_same.get_resident_weights_bytes() == m3_mxfp8.get_resident_weights_bytes()
    # Switching to BF16 does not add MXFP8 scale bytes to BF16 GEMMs.
    assert m3_explicit_bf16.get_resident_weights_bytes() == sum(op.get_weights() for op in m3_explicit_bf16.context_ops)

    # Final-consumer check: backend memory usage and replay capacity both observe MXFP8 scales,
    # and estimate_num_gpu_blocks agrees whether gemm_dtype is omitted or explicitly set to fp8_block.
    zero_db = SimpleNamespace(system_spec={"misc": {"nccl_mem": {1: 0.0}, "other_mem": 0.0}})
    m3_mem = get_backend("sglang")._get_memory_usage(m3_mxfp8, zero_db, batch_size=1, beam_width=1, isl=64, osl=1)
    assert m3_mem["weights"] * (1 << 30) == m3_mxfp8.get_resident_weights_bytes()

    diag_inferred: dict = {}
    diag_explicit: dict = {}
    diag_fp8_128: dict = {}
    blocks_inferred = estimate_num_gpu_blocks(
        backend_name="sglang",
        system="h200_sxm",
        model_path=m3_mxfp8_dir,
        tp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        block_size=16,
        max_num_batched_tokens=256,
        diagnostics=diag_inferred,
    )
    blocks_explicit = estimate_num_gpu_blocks(
        backend_name="sglang",
        system="h200_sxm",
        model_path=m3_mxfp8_dir,
        tp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        block_size=16,
        max_num_batched_tokens=256,
        gemm_dtype="fp8_block",
        diagnostics=diag_explicit,
    )
    estimate_num_gpu_blocks(
        backend_name="sglang",
        system="h200_sxm",
        model_path=m3_fp8_128_dir,
        tp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        block_size=16,
        max_num_batched_tokens=256,
        diagnostics=diag_fp8_128,
    )
    assert blocks_explicit == blocks_inferred
    assert diag_explicit["memory_breakdown"]["weights_bytes"] == diag_inferred["memory_breakdown"]["weights_bytes"]
    assert (
        diag_inferred["memory_breakdown"]["weights_bytes"] - diag_fp8_128["memory_breakdown"]["weights_bytes"]
        == expected_m3_scales
    )

    m3_fpm = get_model(
        m3_mxfp8_dir,
        config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, forward_model="fpm"),
        "sglang",
    )
    assert m3_fpm.get_resident_weights_bytes() == m3_mxfp8.get_resident_weights_bytes()

    # 2. Qwen3.5 MIXED_PRECISION maps per-layer MXFP8 projections to GEMMQuantMode.fp8.
    qwen35_raw = {
        "architectures": ["Qwen3_5MoeForCausalLM"],
        "model_type": "qwen3_5_moe",
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "hidden_size": 512,
        "intermediate_size": 1024,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "linear_num_key_heads": 4,
        "linear_key_head_dim": 64,
        "linear_num_value_heads": 8,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 1024,
        "max_position_embeddings": 4096,
    }
    qwen35_dir = _write_dir(
        tmp_path,
        "qwen35_mxfp8",
        qwen35_raw,
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.0.linear_attn.in_proj_qkvz": {"quant_algo": "MXFP8"},
                    "model.layers.1.self_attn.q_proj": {"quant_algo": "MXFP8"},
                    "model.layers.0.mlp.shared_expert.gate_proj": {"quant_algo": "FP8"},
                    "model.layers.0.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
                },
            }
        },
    )
    qwen35_fp8_128_dir = _write_dir(
        tmp_path,
        "qwen35_fp8_128",
        qwen35_raw,
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.layers.0.linear_attn.in_proj_qkvz": {"quant_algo": "FP8_BLOCK_SCALES"},
                    "model.layers.1.self_attn.q_proj": {"quant_algo": "FP8_BLOCK_SCALES"},
                    "model.layers.0.mlp.shared_expert.gate_proj": {"quant_algo": "FP8"},
                    "model.layers.0.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
                },
            }
        },
    )
    q35_mxfp8 = get_model(qwen35_dir, config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1), "sglang")
    q35_fp8_128 = get_model(qwen35_fp8_128_dir, config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1), "sglang")
    assert "fp8" in q35_mxfp8._mxfp8_gemm_scale_modes
    # Independently derived closed-form projection parameters (1 GDN + 1 full-attn layer, TP1):
    # GDN in_proj_qkvz (1536x512) + out_proj (512x512) + gated full-attn qkv (1280x512) + proj (512x512).
    # Unlisted in_proj_ba stays BF16, shared_expert stays fp8_static, experts stay NVFP4.
    expected_q35_scales = (1536 * 512 + 512 * 512 + 1280 * 512 + 512 * 512) / MXFP8_BLOCK_SIZE
    assert expected_q35_scales == 61_440
    assert q35_mxfp8.get_resident_weights_bytes() - q35_fp8_128.get_resident_weights_bytes() == expected_q35_scales

    # 3. Qwen4-Exp MIXED_PRECISION with MXFP8 QSA projections, PLE table, and MTP experts.
    q4_raw = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": {
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "hidden_size": 512,
            "intermediate_size": 1024,
            "moe_intermediate_size": 256,
            "shared_expert_intermediate_size": 256,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "linear_num_key_heads": 8,
            "linear_key_head_dim": 64,
            "linear_num_value_heads": 16,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 64,
            "indexer_budget": 1024,
            "indexer_compress_ratio": 2,
            "hc_count": 4,
            "hc_lowrank": 64,
            "ple_layer_ids": [1],
            "ple_embed_dim": 256,
            "ple_conv_kernel_size": 4,
            "ngram_size": 2,
            "heads_per_ngram": 4,
            "ngram_vocab_size_base": 1024,
            "split_ngram_parts": 1,
            "num_experts": 16,
            "num_experts_per_tok": 2,
            "mtp_num_hidden_layers": 1,
            "vocab_size": 2048,
            "max_position_embeddings": 4096,
        },
    }
    q4_exclusions = ["*hyper_connection*", "*.ple.key_proj*", "*.ple.value_proj*", "*fc_embedding*", "*fc_hidden*"]
    q4_mxfp8_dir = _write_dir(
        tmp_path,
        "q4_mxfp8",
        q4_raw,
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "exclude_modules": q4_exclusions,
                "quantized_layers": {
                    "model.layers.0.self_attn.q_proj": {"quant_algo": "MXFP8"},
                    "model.layers.0.mlp.shared_expert.gate_proj": {"quant_algo": "FP8"},
                    "model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
                    "model.layers.0.ple.ngram_embedding": {"quant_algo": "MXFP8"},
                    "mtp.layers.0.mlp.experts": {"quant_algo": "MXFP8"},
                },
            }
        },
    )
    q4_fp8_128_dir = _write_dir(
        tmp_path,
        "q4_fp8_128",
        q4_raw,
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "exclude_modules": q4_exclusions,
                "quantized_layers": {
                    "model.layers.0.self_attn.q_proj": {"quant_algo": "FP8_BLOCK_SCALES"},
                    "model.layers.0.mlp.shared_expert.gate_proj": {"quant_algo": "FP8"},
                    "model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
                    "model.layers.0.ple.ngram_embedding": {"quant_algo": "FP8_BLOCK_SCALES"},
                    "mtp.layers.0.mlp.experts": {"quant_algo": "FP8_BLOCK_SCALES"},
                },
            }
        },
    )
    q4_mxfp8 = get_model(q4_mxfp8_dir, config.ModelConfig(tp_size=2, moe_tp_size=1, moe_ep_size=2, nextn=1), "vllm")
    q4_fp8_128 = get_model(q4_fp8_128_dir, config.ModelConfig(tp_size=2, moe_tp_size=1, moe_ep_size=2, nextn=1), "vllm")
    assert q4_mxfp8._mtp_moe_mxfp8_scale_modes() == ("fp8_block",)
    assert q4_fp8_128._mtp_moe_mxfp8_scale_modes() == ()
    # Exact closed-form MXFP8 elements per rank at TP2 / EP2 (excluded HC, PLE key/value,
    # MTP fc_*, FP8 shared experts, and NVFP4 trunk experts must contribute 0):
    # - GDN projections (1 layer): ((3072 + 32) // 2) * 512 + (1024 // 2) * 512 = 1_056_768
    # - QSA projections (1 full + 1 physical MTP): 2 * 512 * (2*4*64 + 2*1*64 + 4*64 + 5*64) = 1_245_184
    # - PLE n-gram table (resident on vLLM, pinned on TRT-LLM): (1024 // 2) * 256 = 131_072
    # - MTP draft routed experts (TRT-LLM uses _mtp_moe_quant_mode=fp8_block; vLLM inherits trunk nvfp4):
    #   3 * 512 * 256 * 16 // 2 = 3_145_728
    expected_q4_vllm_scales = (1_056_768 + 1_245_184 + 131_072) / MXFP8_BLOCK_SIZE
    assert expected_q4_vllm_scales == 76_032
    assert q4_mxfp8.get_resident_weights_bytes() - q4_fp8_128.get_resident_weights_bytes() == expected_q4_vllm_scales

    q4_trtllm_mxfp8 = get_model(
        q4_mxfp8_dir, config.ModelConfig(tp_size=2, moe_tp_size=1, moe_ep_size=2, nextn=1), "trtllm"
    )
    q4_trtllm_fp8_128 = get_model(
        q4_fp8_128_dir, config.ModelConfig(tp_size=2, moe_tp_size=1, moe_ep_size=2, nextn=1), "trtllm"
    )
    expected_q4_trtllm_scales = (1_056_768 + 1_245_184 + 3_145_728) / MXFP8_BLOCK_SIZE
    assert expected_q4_trtllm_scales == 170_240
    assert (
        q4_trtllm_mxfp8.get_resident_weights_bytes() - q4_trtllm_fp8_128.get_resident_weights_bytes()
        == expected_q4_trtllm_scales
    )

    # 4. NemotronShortcut TRT-LLM MIXED_PRECISION with MXFP8 routed experts.
    ns_raw = {
        "architectures": ["NemotronShortcutForCausalLM"],
        "model_type": "nemotron4_text",
        "hidden_size": 5632,
        "num_attention_heads": 32,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "vocab_size": 262272,
        "max_position_embeddings": 1048576,
        "intermediate_size": 22528,
        "layer_types": ["linear_attention", "shortcut_moe_attn"],
        "gdp_num_heads": 40,
        "gdp_num_groups": 40,
        "gdp_head_dim": 64,
        "gdp_key_head_dim": 128,
        "gdp_num_householder": 3,
        "gdp_conv_kernel": 4,
        "index_head_dim": 128,
        "index_topk": 2048,
        "n_routed_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 7168,
        "moe_latent_size": 1536,
        "moe_shared_expert_intermediate_size": 7168,
        "wide_residual_num_streams": 3,
        "residual_in_fp32": True,
        "num_nextn_predict_layers": 2,
        "mtp_use_repeated_layer": True,
        "moe_shortcut_disable_mtp": True,
    }
    ns_mxfp8_dir = _write_dir(
        tmp_path,
        "ns_mxfp8",
        ns_raw,
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.language_model.layers.1.moe.experts": {"quant_algo": "MXFP8"},
                },
            }
        },
    )
    ns_fp8_128_dir = _write_dir(
        tmp_path,
        "ns_fp8_128",
        ns_raw,
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.language_model.layers.1.moe.experts": {"quant_algo": "FP8_BLOCK_SCALES"},
                },
            }
        },
    )
    ns_mxfp8 = get_model(ns_mxfp8_dir, config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1), "trtllm")
    ns_fp8_128 = get_model(ns_fp8_128_dir, config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1), "trtllm")
    ns_explicit_same = get_model(
        ns_mxfp8_dir,
        config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1, moe_quant_mode=common.MoEQuantMode.fp8_block),
        "trtllm",
    )
    # 1 MoE layer, non-gated (2 GEMMs), 512 experts, latent=1536, inter=7168.
    ns_expected_scales = 2 * 1536 * 7168 * 512 / MXFP8_BLOCK_SIZE
    assert ns_mxfp8.get_resident_weights_bytes() - ns_fp8_128.get_resident_weights_bytes() == ns_expected_scales
    assert ns_explicit_same.get_resident_weights_bytes() == ns_mxfp8.get_resident_weights_bytes()

    # 128x128 FP8 block config must never activate MXFP8 scales, while explicit
    # per-tensor fp8 on Qwen3.5 must not inherit the checkpoint split's fp8 lane.
    assert infer_mxfp8_scale_lanes({"quant_algo": "fp8_block"}) == ((), ())
    assert infer_mxfp8_scale_lanes(
        {
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "quant_algo": "mixed_precision",
            "hf_quant_config": {
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {"model.layers.0.self_attn.q_proj": {"quant_algo": "MXFP8"}},
                }
            },
        },
        gemm_explicit=True,
    ) == (("fp8_block",), ())


def test_estimate_kv_bytes_per_token_ceils_fractional_rates_and_uses_model_hook(tmp_path, monkeypatch):
    assert BaseModel.owns_rank_kv_bytes_per_token() is False
    assert LLAMAModel.owns_rank_kv_bytes_per_token() is False
    assert KimiK3Model.owns_rank_kv_bytes_per_token() is True
    assert Glm53FlashModel.owns_rank_kv_bytes_per_token() is True

    # 1. Kimi-K3 on sglang with fractional DCP-striped rank KV rate:
    #    1 full-attention layer (layer 2), 1 KDA layer (layer 1),
    #    kv_lora_rank=516, qk_rope_head_dim=64 -> 580 / 8 = 72.5 -> ceil = 73.
    k3_raw = {
        "architectures": ["KimiK3ForConditionalGeneration"],
        "model_type": "kimi_k3",
        "text_config": {
            "num_hidden_layers": 2,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "moe_intermediate_size": 512,
            "routed_expert_hidden_size": 512,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "q_lora_rank": 512,
            "kv_lora_rank": 516,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "num_experts": 16,
            "num_experts_per_token": 2,
            "num_shared_experts": 1,
            "first_k_dense_replace": 1,
            "vocab_size": 2048,
            "max_position_embeddings": 4096,
            "linear_attn_config": {
                "kda_layers": [1],
                "full_attn_layers": [2],
                "num_heads": 16,
                "head_dim": 64,
                "short_conv_kernel_size": 4,
            },
        },
    }
    k3_dir = _write_dir(tmp_path, "kimi_k3_frac", k3_raw)
    assert (
        estimate_kv_bytes_per_token(
            k3_dir,
            tp_size=8,
            pp_size=1,
            dcp_size=8,
            backend="sglang",
            kvcache_quant_mode="fp8",
        )
        == 73
    )

    # 2. NaiveKVCacheEstimator NVFP4 fractional per-token KV rate:
    #    1 layer, 1 KV head, head_dim=36 -> 2 * 36 * (9/16) = 40.5 -> ceil = 41;
    #    at tp=2, dcp=2 -> ceil(40.5 / 2) = 21.
    gqa_raw = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 144,
        "intermediate_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 36,
        "vocab_size": 1024,
        "max_position_embeddings": 4096,
    }
    gqa_dir = _write_dir(tmp_path, "gqa_nvfp4_frac", gqa_raw)
    assert (
        estimate_kv_bytes_per_token(
            gqa_dir,
            tp_size=1,
            pp_size=1,
            kvcache_quant_mode="nvfp4",
        )
        == 41
    )
    assert (
        estimate_kv_bytes_per_token(
            gqa_dir,
            tp_size=2,
            pp_size=1,
            dcp_size=2,
            kvcache_quant_mode="nvfp4",
        )
        == 21
    )

    # 3. Declarative BaseModel hook routes a newly registered subclass without
    #    editing capacity.py, ceils fractional output, and rejects non-finite/non-positive rates.
    class _CustomKvModel(BaseModel):
        _rate: float = 123.25

        @classmethod
        def create(cls, model_info, model_config, backend_name):
            return cls(
                model_info["model_path"],
                model_info["model_family"],
                model_info["architecture"],
                1,
                4,
                1,
                64,
                256,
                512,
                1024,
                4096,
                model_config,
            )

        def get_kvcache_rank_bytes_per_token(self) -> float:
            return self._rate

    assert _CustomKvModel.owns_rank_kv_bytes_per_token() is True
    monkeypatch.setitem(common.ARCHITECTURE_TO_MODEL_FAMILY, "CustomHybridKvForCausalLM", "CUSTOM_HYBRID_KV")
    monkeypatch.setitem(_MODEL_REGISTRY, "CUSTOM_HYBRID_KV", _CustomKvModel)
    custom_dir = _write_dir(
        tmp_path,
        "custom_kv",
        {
            "architectures": ["CustomHybridKvForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 1,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 1024,
            "max_position_embeddings": 4096,
        },
    )
    assert estimate_kv_bytes_per_token(custom_dir, tp_size=1, pp_size=1) == math.ceil(123.25)

    _CustomKvModel._rate = 0.0
    with pytest.raises(ValueError, match="could not derive KV bytes per token"):
        estimate_kv_bytes_per_token(custom_dir, tp_size=1, pp_size=1)

    _CustomKvModel._rate = float("nan")
    with pytest.raises(ValueError, match="could not derive KV bytes per token"):
        estimate_kv_bytes_per_token(custom_dir, tp_size=1, pp_size=1)
