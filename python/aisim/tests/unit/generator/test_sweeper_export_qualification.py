# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sweeper exports preserve the evaluated precision, geometry and runtime."""

import copy
import json
import subprocess

import pytest
import yaml

from aisim.generator.api import generate_from_request
from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate

from .test_sweeper_request import _agg_candidate, _cli_flag_value, _disagg_candidate

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("source", ["external", "estimator"])
@pytest.mark.usefixtures("raw_data_coordinates")
def test_mixed_profile_free_fpm_and_op_level_preserve_inferred_kv(source, tmp_path):
    from aisim_core.sdk import RustForwardPassPerfModel

    from ..sdk.test_fpm_forward import _median_pair_request

    settings, rows, _ = _median_pair_request(tmp_path, "sglang", model_path="Qwen/Qwen3-32B-FP8")
    assert {row["kv_cache_dtype"] for row in rows} == {"fp8"}
    candidate = _disagg_candidate(
        model_name=settings.model,
        hardware_sku=settings.system,
        backend=settings.backend,
        backend_version=settings.backend_version,
        prefill_tp=2,
        prefill_moe_tp=2,
        decode_tp=2,
        decode_moe_tp=2,
        prefill_replicas=1,
        decode_replicas=1,
        used_gpus=4,
        adapters={},
    )
    for role in ("prefill", "decode"):
        timing = {**settings.to_dict(), "worker_type": role}
        if role == "decode":
            timing.update(estimation_mode="op_level", database_mode="SOL", estimator_config={})
        model = RustForwardPassPerfModel.best_available(timing)
        try:
            diagnostics = model.diagnostics()
            assert diagnostics["readiness"] == "ready"
            expected = "fpm_interpolation" if role == "prefill" else "op_level"
            assert diagnostics["provenance"]["selected_estimation_mode"] == expected
            if role == "prefill":
                # Synthetic fixture medians, not a claim about serving accuracy.
                assert model.estimate_forward_pass_time_ms(
                    [{"scheduled_requests": {"num_prefill_requests": 1, "sum_prefill_tokens": 512}}]
                ) == pytest.approx(13.25)
        finally:
            model.close()
        if source == "external":
            candidate["config"][f"{role}_timing_model"] = {"type": "external", "provider": "aic", "config": timing}
        else:
            candidate["config"].setdefault("forward_pass_estimators", {})[role] = {
                "config": timing,
                "diagnostics": diagnostics,
            }
    original = copy.deepcopy(candidate)
    artifacts = generate_from_request(
        from_sweeper_candidate(
            json.loads(json.dumps(candidate)),
            workload={"isl": 1024, "osl": 128},
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            output_dir=str(tmp_path / "generated"),
        )
    )
    for role in ("prefill", "decode"):
        assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "fp8_e4m3"
    assert candidate == original
    subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("architecture", [None, "DeepseekV4ForCausalLM"])
@pytest.mark.parametrize("hardware", ["h200_sxm", "b200_sxm"])
def test_trtllm_deepseek_v4_bf16_checks_packed_cache_requirement(mode, architecture, hardware, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="deepseek-ai/DeepSeek-V4-Flash",
        backend="trtllm",
        backend_version="1.4.0rc2",
        hardware_sku=hardware,
        systems_paths=[str(PACKAGED_SYSTEMS_DIR)],
        kvcache_quant_mode="bfloat16",
        agg_block_size=128,
        prefill_block_size=128,
        decode_block_size=128,
        adapters={},
    )

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=True, architecture=architecture),
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                output_dir=str(tmp_path / "generated"),
            )
        )

    if hardware == "h200_sxm":
        with pytest.raises(SweeperCandidateError, match="DeepSeek V4 on Hopper requires packed FP8 KV"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            assert yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])["kv_cache_config"]["dtype"] == "auto"


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("block_size", [64, 128])
def test_sglang_fa4_keeps_evaluated_non_mla_page_size(mode, block_size, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-8B",
        backend="sglang",
        backend_version="0.5.23",
        hardware_sku="b200_sxm",
        systems_paths=[str(PACKAGED_SYSTEMS_DIR)],
        kvcache_quant_mode="bfloat16",
        attention_backend="fa4",
        agg_block_size=block_size,
        prefill_block_size=block_size,
        decode_block_size=block_size,
        adapters={},
    )

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                json.loads(json.dumps(candidate)),
                workload={"isl": 1024, "osl": 128},
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                output_dir=str(tmp_path / "generated"),
            )
        )

    if block_size == 64:
        with pytest.raises(SweeperCandidateError, match="SGLang FA4 non-MLA on SM100 requires a block size of 128"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            args = artifacts[f"cli_args_{role}"]
            assert _cli_flag_value(args, "--attention-backend") == "fa4"
            assert _cli_flag_value(args, "--page-size") == "128"


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("release", ["0.32.0", "0.32.1rc0", "0.33.0"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_vllm_fixed_blocks_validate_explicit_bf16_against_execution_dtype(mode, release, dtype, tmp_path):
    from aisim.capacity import estimate_kv_bytes_per_token
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    # Local text checkpoint uses existing bundled geometry; no weight files.
    raw = _load_pre_downloaded_hf_config("Qwen/Qwen3-0.6B")
    raw.update(dtype=dtype, torch_dtype=dtype)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"text_config": raw}))
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=str(checkpoint),
        backend="vllm",
        backend_version=release,
        hardware_sku="h200_sxm",
        kvcache_quant_mode="bfloat16",
        adapters={},
    )
    for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
        candidate["config"][f"{role}_gpu_memory_utilization"] = None
        candidate["config"][f"{role}_num_gpu_blocks"] = 1000

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                output_dir=str(tmp_path / "generated"),
            )
        )

    if dtype == "float16" and release != "0.32.0":
        with pytest.raises(ValueError, match="vLLM float16 model dtype"):
            estimate_kv_bytes_per_token(
                str(checkpoint), tp_size=1, pp_size=1, backend_version=release, kvcache_quant_mode="bfloat16"
            )
        with pytest.raises(SweeperCandidateError, match="vLLM float16 model dtype"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "bfloat16"


@pytest.mark.parametrize("version", ["0.24.0", "0.26.0"])
def test_dynamo_1_4_image_is_bound_to_its_known_vllm_release(version, tmp_path):
    from aisim.generator.utils import get_default_dynamo_version_mapping, resolve_backend_version_for_dynamo

    image = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.4.0"
    request = from_sweeper_candidate(
        _agg_candidate(backend_version=version, adapters={}),
        workload={"isl": 1024, "osl": 128},
        generator_overrides={"K8sConfig.k8s_image": image},
        output_dir=str(tmp_path / "generated"),
    )
    if version == "0.24.0":
        with pytest.raises(SweeperCandidateError, match="Dynamo 1.4.0 contains vllm 0.26.0.*evaluated with 0.24.0"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert image in artifacts["k8s_deploy.yaml"]
        subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)
    assert get_default_dynamo_version_mapping()[0] == "1.3.0"
    assert resolve_backend_version_for_dynamo("1.4.0", "vllm") == "0.26.0"
