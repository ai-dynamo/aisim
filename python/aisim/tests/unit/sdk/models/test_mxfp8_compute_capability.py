# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain MXFP8 checkpoints take fp8_block timing only on SM100-family GPUs (#979)."""

from types import SimpleNamespace

import pytest

from aisim_core.sdk import common
from aisim_core.sdk.config import ModelConfig
from aisim_core.sdk.errors import InvalidEngineConfigurationError
from aisim_core.sdk.models import _reject_unmodeled_mxfp8

pytestmark = pytest.mark.unit

MXFP8 = {"quant_algo": "mxfp8"}
FP8_BLOCK = dict(gemm_quant_mode=common.GEMMQuantMode.fp8_block, moe_quant_mode=common.MoEQuantMode.fp8_block)


def database(sm_version):
    return SimpleNamespace(system_spec={"gpu": {"sm_version": sm_version}})


@pytest.mark.parametrize(
    ("backend", "sm_version", "reason"),
    [("vllm", 90, "weight-only kernels"), ("vllm", 120, "weight-only kernels"), ("sglang", 90, "no verified")],
)
def test_fp8_block_timing_is_refused_outside_the_sm100_family(backend, sm_version, reason):
    with pytest.raises(InvalidEngineConfigurationError, match=f"on SM{sm_version}, .*{reason}"):
        _reject_unmodeled_mxfp8(MXFP8, ModelConfig(**FP8_BLOCK), backend, database(sm_version))


def test_a_gpu_without_an_sm_version_is_refused():
    # systems/b60.yaml (Intel Arc B60) declares no sm_version and has vLLM data.
    with pytest.raises(InvalidEngineConfigurationError, match="on a GPU without an SM version"):
        _reject_unmodeled_mxfp8(MXFP8, ModelConfig(**FP8_BLOCK), "vllm", database(None))


@pytest.mark.parametrize("sm_version", [100, 103])
def test_sm100_family_keeps_the_fp8_block_approximation(sm_version):
    _reject_unmodeled_mxfp8(MXFP8, ModelConfig(**FP8_BLOCK), "vllm", database(sm_version))


@pytest.mark.parametrize(
    ("raw_config", "modes", "db"),
    [
        ({"quant_algo": "mixed_precision"}, FP8_BLOCK, database(90)),
        ({"quant_algo": "fp8_block"}, FP8_BLOCK, database(90)),
        (
            MXFP8,
            dict(gemm_quant_mode=common.GEMMQuantMode.bfloat16, moe_quant_mode=common.MoEQuantMode.bfloat16),
            database(90),
        ),
        (MXFP8, FP8_BLOCK, None),
    ],
    ids=["mixed-precision", "fp8-block-checkpoint", "explicit-bf16", "no-database"],
)
def test_other_inputs_are_not_refused(raw_config, modes, db):
    _reject_unmodeled_mxfp8(raw_config, ModelConfig(**modes), "vllm", db)


def test_dense_mxfp8_explicit_bf16_gemm_override_allowed_on_sm90(tmp_path):
    """For dense models, an unused inferred moe_quant_mode=fp8_block must not reject an explicit BF16 GEMM override."""
    import json

    from aisim_core.sdk.models import get_model
    from aisim_core.sdk.operations import MoE
    from aisim_core.sdk.perf_database import get_database
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    db90 = get_database("h100_sxm", "vllm", "0.32.0")

    dense_cfg = _load_pre_downloaded_hf_config("Qwen/Qwen3-8B")
    dense_cfg["quantization_config"] = {"quant_method": "mxfp8", "weight_block_size": [1, 32]}
    dense_dir = tmp_path / "qwen3_8b_mxfp8"
    dense_dir.mkdir()
    (dense_dir / "config.json").write_text(json.dumps(dense_cfg))

    # Leaving moe_quant_mode unset on a dense model must match setting it to BF16.
    built = get_model(
        str(dense_dir),
        ModelConfig(gemm_quant_mode=common.GEMMQuantMode.bfloat16),
        "vllm",
        "0.32.0",
        database=db90,
    )
    explicit_both = get_model(
        str(dense_dir),
        ModelConfig(
            gemm_quant_mode=common.GEMMQuantMode.bfloat16,
            moe_quant_mode=common.MoEQuantMode.bfloat16,
        ),
        "vllm",
        "0.32.0",
        database=db90,
    )
    assert type(built).__name__ == "LLAMAModel"
    assert len(built.context_ops) == len(explicit_both.context_ops)
    assert len(built.generation_ops) == len(explicit_both.generation_ops)
    assert not any(isinstance(op, MoE) for op in (*built.context_ops, *built.generation_ops))

    # Dense plain-MXFP8 without a BF16 GEMM override is still rejected on SM90.
    with pytest.raises(InvalidEngineConfigurationError, match="only on SM100-family GPUs; on SM90"):
        get_model(str(dense_dir), ModelConfig(), "vllm", "0.32.0", database=db90)

    # Actual MoE models with explicit BF16 GEMM still reject inferred FP8-block MoE work on SM90.
    moe_cfg = _load_pre_downloaded_hf_config("Qwen/Qwen3-30B-A3B")
    moe_cfg["quantization_config"] = {"quant_method": "mxfp8", "weight_block_size": [1, 32]}
    moe_dir = tmp_path / "qwen3_30b_mxfp8"
    moe_dir.mkdir()
    (moe_dir / "config.json").write_text(json.dumps(moe_cfg))
    with pytest.raises(InvalidEngineConfigurationError, match="only on SM100-family GPUs; on SM90"):
        get_model(
            str(moe_dir),
            ModelConfig(gemm_quant_mode=common.GEMMQuantMode.bfloat16),
            "vllm",
            "0.32.0",
            database=db90,
        )


@pytest.mark.parametrize(
    "ignored_layers",
    [
        ["*.mlp.down_proj"],
        ["model.layers.0.self_attn.o_proj"],
        ["*.mlp.gate*"],
        ["model"],
        ["model.layers.47"],
        ["re:.*lm_head"],
    ],
)
def test_plain_mxfp8_rejects_modeled_projection_exclusions(tmp_path, ignored_layers):
    """Plain MXFP8 refuses exclusions covering modeled decoder projections or experts instead of sizing them as FP8."""
    import json

    from aisim_core.sdk.memory.kv_cache import KVCacheEstimator
    from aisim_core.sdk.models import get_model
    from aisim_core.sdk.perf_database import get_database
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    db100 = get_database("b200_sxm", "vllm", "0.32.0")
    llama = _load_pre_downloaded_hf_config("meta-llama/Meta-Llama-3.1-70B")
    llama["quantization_config"] = {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "ignored_layers": ignored_layers,
    }
    model_dir = tmp_path / "llama_mxfp8_excl"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(llama))

    with pytest.raises(ValueError, match="Unsupported MXFP8 exclusion"):
        get_model(str(model_dir), ModelConfig(tp_size=8), "vllm", "0.32.0", database=db100)
    with pytest.raises(ValueError, match="Unsupported MXFP8 exclusion"):
        KVCacheEstimator.from_request(
            str(model_dir),
            "b200_sxm",
            "vllm",
            "0.32.0",
            max_num_tokens=4096,
            max_batch_size=32,
            tp_size=8,
        )


def test_plain_mxfp8_rejects_moe_attention_exclusion_but_allows_router_and_non_decoder(tmp_path):
    """MoE attention-projection exclusions are refused; embeddings, vision, and router gates stay allowed."""
    import json

    from aisim_core.sdk.models import get_model
    from aisim_core.sdk.perf_database import get_database
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    db100 = get_database("b200_sxm", "vllm", "0.32.0")
    moe_cfg = _load_pre_downloaded_hf_config("Qwen/Qwen3-30B-A3B")
    moe_cfg["quantization_config"] = {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "ignored_layers": ["model.layers.0.self_attn.o_proj"],
    }
    bad_dir = tmp_path / "moe_bad_excl"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text(json.dumps(moe_cfg))
    with pytest.raises(ValueError, match="Unsupported MXFP8 exclusion"):
        get_model(str(bad_dir), ModelConfig(tp_size=2, moe_tp_size=2), "vllm", "0.32.0", database=db100)

    # Real MiniMax-M3-MXFP8 exclusions (embeddings, vision/projector, MoE router gates) remain accepted.
    m3_cfg = _load_pre_downloaded_hf_config("MiniMaxAI/MiniMax-M3")
    m3_cfg["quantization_config"] = {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
        "ignored_layers": [
            "lm_head",
            "model.embed_tokens",
            "vision_tower",
            "multi_modal_projector",
            "patch_merge_mlp",
            "language_model.model.layers.10.block_sparse_moe.gate",
        ],
    }
    good_dir = tmp_path / "m3_good_excl"
    good_dir.mkdir()
    (good_dir / "config.json").write_text(json.dumps(m3_cfg))
    built = get_model(str(good_dir), ModelConfig(tp_size=8, moe_tp_size=8), "vllm", "0.32.0", database=db100)
    assert built.config.gemm_quant_mode == common.GEMMQuantMode.fp8_block
    assert built.config.moe_quant_mode == common.MoEQuantMode.fp8_block


def test_compile_engine_rejects_h100_mxfp8_when_strict_provenance_drops_db(tmp_path, monkeypatch):
    """compile_engine still checks system metadata even when AIC_STRICT_PROVENANCE drops the optional Python DB view."""
    import json

    from aisim_core.sdk.engine import compile_engine
    from aisim_core.sdk.models import get_model
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    m3_cfg = _load_pre_downloaded_hf_config("MiniMaxAI/MiniMax-M3")
    m3_cfg["quantization_config"] = {"quant_method": "mxfp8", "weight_block_size": [1, 32]}
    model_dir = tmp_path / "m3_mxfp8"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(m3_cfg))

    # Minimal H100 systems tree with no collection_meta.yaml so strict provenance fails Python DB discovery.
    sys_dir = tmp_path / "systems"
    sys_dir.mkdir()
    (sys_dir / "h100_sxm.yaml").write_text("gpu: {sm_version: 90}\n")

    # Database-free structural get_model without system_spec remains allowed.
    assert get_model(str(model_dir), ModelConfig(tp_size=8, moe_tp_size=8), "vllm", "0.32.0", database=None)

    for strict_env in ("true", "false"):
        monkeypatch.setenv("AIC_STRICT_PROVENANCE", strict_env)
        with pytest.raises(InvalidEngineConfigurationError, match="only on SM100-family GPUs; on SM90"):
            compile_engine(
                str(model_dir),
                "h100_sxm",
                "vllm",
                "0.32.0",
                tp_size=8,
                moe_tp_size=8,
                systems_path=str(sys_dir),
            )


def test_afd_pool_mxfp8_check_matches_pool_role(tmp_path):
    """Each AFD pool validates only the precision used by the operations that pool executes."""
    import json

    from aisim_core.sdk.engine import compile_engine
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    moe_cfg = _load_pre_downloaded_hf_config("Qwen/Qwen3-30B-A3B")
    moe_cfg["quantization_config"] = {"quant_method": "mxfp8", "weight_block_size": [1, 32]}
    model_dir = tmp_path / "qwen3_30b_afd"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(moe_cfg))

    # Heterogeneous H100 A (explicit BF16 GEMM, inferred fp8_block MoE) + B200 F succeeds.
    assert compile_engine(
        str(model_dir),
        "h100_sxm",
        "sglang",
        None,
        afd_pool_role="a",
        tp_size=2,
        moe_ep_size=2,
        gemm_quant_mode="bfloat16",
    )
    assert compile_engine(
        str(model_dir),
        "b200_sxm",
        "sglang",
        None,
        afd_pool_role="f",
        tp_size=2,
        moe_ep_size=2,
    )
    # H100 A with inferred fp8_block GEMM is still rejected.
    with pytest.raises(InvalidEngineConfigurationError, match="only on SM100-family GPUs; on SM90"):
        compile_engine(str(model_dir), "h100_sxm", "sglang", None, afd_pool_role="a", tp_size=2, moe_ep_size=2)
    # H100 F with explicit BF16 GEMM and inferred fp8_block MoE is still rejected.
    with pytest.raises(InvalidEngineConfigurationError, match="only on SM100-family GPUs; on SM90"):
        compile_engine(
            str(model_dir),
            "h100_sxm",
            "sglang",
            None,
            afd_pool_role="f",
            tp_size=2,
            moe_ep_size=2,
            gemm_quant_mode="bfloat16",
        )
    # H100 F with explicit BF16 MoE (unused inferred fp8_block GEMM) succeeds.
    assert compile_engine(
        str(model_dir),
        "h100_sxm",
        "sglang",
        None,
        afd_pool_role="f",
        tp_size=2,
        moe_ep_size=2,
        moe_quant_mode="bfloat16",
    )


def test_quant_exclude_patterns_untouched_and_gemma4_vision_ignored_layers_keep_decoder_precision(tmp_path):
    """ignored_layers stays scoped to MXFP8 validation and never leaks vision exclusions into Gemma 4 decoder ops."""
    import json

    from aisim_core.sdk.models import get_model
    from aisim_core.sdk.models.helpers import quant_exclude_patterns
    from aisim_core.sdk.operations import GEMM
    from aisim_core.sdk.perf_database import get_database
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    assert quant_exclude_patterns({"quantization_config": {"ignored_layers": ["vision_tower.self_attn.q_proj"]}}) == []

    db100 = get_database("b200_sxm", "vllm", "0.32.0")
    gemma = _load_pre_downloaded_hf_config("google/gemma-4-26B-A4B")
    gemma_vision = {
        **gemma,
        "quantization_config": {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "ignored_layers": ["vision_tower.self_attn.q_proj"],
        },
    }
    vis_dir = tmp_path / "gemma4_vision_excl"
    vis_dir.mkdir()
    (vis_dir / "config.json").write_text(json.dumps(gemma_vision))
    built = get_model(str(vis_dir), ModelConfig(tp_size=2, moe_tp_size=2), "vllm", "0.32.0", database=db100)
    proj_gemms = [
        op
        for op in (*built.context_ops, *built.generation_ops)
        if isinstance(op, GEMM) and ("qkv" in op._name or "proj" in op._name)
    ]
    assert proj_gemms
    assert all(op._quant_mode == common.GEMMQuantMode.fp8_block for op in proj_gemms)

    gemma_decoder = {
        **gemma,
        "quantization_config": {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "ignored_layers": ["model.layers.0.self_attn.q_proj"],
        },
    }
    dec_dir = tmp_path / "gemma4_decoder_excl"
    dec_dir.mkdir()
    (dec_dir / "config.json").write_text(json.dumps(gemma_decoder))
    with pytest.raises(ValueError, match="Unsupported MXFP8 exclusion"):
        get_model(str(dec_dir), ModelConfig(tp_size=2, moe_tp_size=2), "vllm", "0.32.0", database=db100)
