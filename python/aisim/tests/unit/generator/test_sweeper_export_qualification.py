# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sweeper exports preserve the evaluated precision, geometry and runtime."""

import copy
import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
import yaml

from aisim.generator.api import generate_from_request
from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate

from .test_sweeper_request import _agg_candidate, _cli_flag_value, _disagg_candidate

pytestmark = pytest.mark.unit


@pytest.fixture
def recording_dynamo_modifier(monkeypatch):
    """Record AISim's real renderer boundary without requiring optional Dynamo."""
    calls = []

    def build_dgd_config(**kwargs):
        calls.append(kwargs)
        return {
            "kind": "DynamoGraphDeployment",
            "spec": {
                "services": {
                    "Worker": {
                        "componentType": "worker",
                        "extraPodSpec": {"mainContainer": {"image": kwargs["image"]}},
                        "model": kwargs.get("model_path", kwargs["model_name"]),
                    }
                }
            },
        }

    module = ModuleType("dynamo.profiler.utils.config_modifiers")
    module.CONFIG_MODIFIERS = {
        backend: SimpleNamespace(build_dgd_config=build_dgd_config) for backend in ("vllm", "sglang", "trtllm")
    }
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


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
@pytest.mark.parametrize("hardware", ["b200_sxm", "gb200", "b300_sxm", "gb300"])
def test_sglang_fa4_keeps_evaluated_non_mla_page_size(mode, block_size, hardware, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-8B",
        backend="sglang",
        backend_version="0.5.23",
        hardware_sku=hardware,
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
        with pytest.raises(SweeperCandidateError, match="SGLang FA4 non-MLA on SM10.*requires a block size of 128"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            args = artifacts[f"cli_args_{role}"]
            assert _cli_flag_value(args, "--attention-backend") == "fa4"
            assert _cli_flag_value(args, "--page-size") == "128"


@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
@pytest.mark.parametrize("dtype", ["fp8", "fp8_e4m3", "bfloat16"])
def test_sglang_fa4_fp8_kv_is_decode_only(role, dtype, tmp_path):
    candidate = (_agg_candidate if role == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-8B",
        backend="sglang",
        backend_version="0.5.23",
        hardware_sku="b200_sxm",
        kvcache_quant_mode=dtype,
        attention_backend="flashinfer",
        agg_block_size=128,
        prefill_block_size=128,
        decode_block_size=128,
        adapters={},
    )
    candidate["config"][f"{role}_timing_model"] = {
        "type": "external",
        "provider": "ais",
        "config": {"attention_backend": "fa4", "kvcache_quant_mode": dtype},
    }

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                workload={"isl": 1024, "osl": 128},
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                output_dir=str(tmp_path / "generated"),
            )
        )

    if role != "decode" and dtype != "bfloat16":
        with pytest.raises(SweeperCandidateError, match=f"{role}: SGLang FA4.*FP8 KV"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        args = export()[f"cli_args_{role}"]
        assert _cli_flag_value(args, "--attention-backend") == "fa4"
        assert _cli_flag_value(args, "--kv-cache-dtype") == ("bf16" if dtype == "bfloat16" else "fp8_e4m3")


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("block_size", [16, 32, 64, 128, 256])
@pytest.mark.parametrize("release", ["0.5.14", "0.5.16", "0.5.17", "0.5.19"])
@pytest.mark.parametrize(
    "attention_backend,model",
    [("trtllm_mha", "Qwen/Qwen3.5-35B-A3B"), ("trtllm_mla", "deepseek-ai/DeepSeek-V3")],
)
def test_sglang_trtllm_attention_keeps_evaluated_page_size(
    mode, block_size, release, attention_backend, model, tmp_path
):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=model,
        backend="sglang",
        backend_version=release,
        hardware_sku="b200_sxm",
        kvcache_quant_mode="bfloat16",
        attention_backend=attention_backend,
        agg_block_size=block_size,
        prefill_block_size=block_size,
        decode_block_size=block_size,
        agg_enable_prefix_caching=False,
        prefill_enable_prefix_caching=False,
        decode_enable_prefix_caching=False,
        adapters={},
    )

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                workload={"isl": 1024, "osl": 128},
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                output_dir=str(tmp_path / "generated"),
            )
        )

    supported = {32, 64} if attention_backend == "trtllm_mla" else {16, 32, 64}
    if attention_backend == "trtllm_mha" and release in {"0.5.17", "0.5.19"}:
        supported.add(128)
    if block_size not in supported:
        with pytest.raises(SweeperCandidateError, match=f"SGLang {attention_backend} requires a block size"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            args = artifacts[f"cli_args_{role}"]
            assert _cli_flag_value(args, "--attention-backend") == attention_backend
            assert _cli_flag_value(args, "--page-size") == str(block_size)
            assert "--disable-radix-cache" in args


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("release", ["0.32.0", "0.32.1rc0", "0.33.0"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("source", ["directory", "cached-hub"])
@pytest.mark.parametrize("shape", ["flat", "nested"])
def test_vllm_fixed_blocks_validate_explicit_bf16_against_execution_dtype(
    mode, release, dtype, source, shape, monkeypatch, tmp_path
):
    from aisim.capacity import estimate_kv_bytes_per_token
    from aisim_core.sdk.hf_model_files import ModelFileCache
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    # Local text checkpoint uses existing bundled geometry; no weight files.
    raw = _load_pre_downloaded_hf_config("Qwen/Qwen3-0.6B")
    raw.update(dtype=dtype, torch_dtype=dtype)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(raw if shape == "flat" else {"text_config": raw}))
    model_path = str(checkpoint)
    if source == "cached-hub":
        monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
        model_path = f"test-org/cached-qwen-{mode}-{release}-{dtype}"
        cache = ModelFileCache()
        sha = "a" * 40
        cache.write(model_path, sha, "config.json", (checkpoint / "config.json").read_bytes())
        # A real sidecar, pinned beside the config, must also be available offline.
        cache.write(model_path, sha, "hf_quant_config.json", b'{"quantization": {"quant_algo": "FP8"}}')
        cache.pin(model_path, "main", sha)
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=model_path,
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


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.usefixtures("raw_data_coordinates")
def test_vllm_flat_checkpoint_validates_inferred_op_level_bf16(dtype, tmp_path):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    raw = _load_pre_downloaded_hf_config("Qwen/Qwen3-0.6B")
    raw.update(dtype=dtype, torch_dtype=dtype)
    (checkpoint / "config.json").write_text(json.dumps(raw))
    config = ForwardPassPerfModelConfig(
        model=str(checkpoint),
        system="h200_sxm",
        backend="vllm",
        backend_version="0.33.0",
        worker_type="aggregated",
        tp=2,
        database_mode="SOL",
        estimation_mode="op_level",
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        diagnostics = estimator.diagnostics()
        assert diagnostics["readiness"] == "ready"
        assert diagnostics["provenance"]["selected_estimation_mode"] == "op_level"
    finally:
        estimator.close()
    candidate = _agg_candidate(model_name=str(checkpoint), backend_version="0.33.0", adapters={})
    candidate["config"]["forward_pass_estimators"] = {"agg": {"config": config.to_dict(), "diagnostics": diagnostics}}
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    if dtype == "float16":
        with pytest.raises(SweeperCandidateError, match="vLLM float16 model dtype"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        assert _cli_flag_value(generate_from_request(request)["cli_args_agg"], "--kv-cache-dtype") == "bfloat16"


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["model-name", "flat-override", "nested-override", "request-edit"])
@pytest.mark.parametrize("dtype", ["FP8", "BF16"])
def test_trtllm_bf16_validates_effective_serving_checkpoint(mode, source, dtype, tmp_path):
    from dataclasses import replace

    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(_load_pre_downloaded_hf_config("Qwen/Qwen3-32B")))
    (checkpoint / "hf_quant_config.json").write_text(json.dumps({"quantization": {"kv_cache_quant_algo": dtype}}))
    # Exercise a conflict introduced by the override, and a compatible override
    # that supersedes the original FP8 checkpoint.
    original_model = "Qwen/Qwen3-32B" if dtype == "FP8" else "Qwen/Qwen3-32B-FP8"
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=str(checkpoint) if source == "model-name" else original_model,
        backend="trtllm",
        backend_version="1.3.0rc21",
        kvcache_quant_mode="bfloat16",
        adapters={},
    )
    overrides = {"K8sConfig.k8s_image": "serving:test"}
    if source == "flat-override":
        overrides["ServiceConfig.model_path"] = str(checkpoint)
    elif source == "nested-override":
        overrides["ServiceConfig"] = {"model_path": str(checkpoint)}

    def export():
        request = from_sweeper_candidate(
            candidate,
            workload={"isl": 1024, "osl": 128},
            generator_overrides=overrides,
            output_dir=str(tmp_path / "generated"),
        )
        if source == "request-edit":
            request = replace(
                request,
                overrides=replace(
                    request.overrides, raw={**request.overrides.raw, "ServiceConfig.model_path": str(checkpoint)}
                ),
            )
        return generate_from_request(request)

    if dtype == "FP8":
        with pytest.raises(SweeperCandidateError, match="TRT-LLM cannot preserve evaluated BF16 KV"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        assert str(checkpoint) in artifacts["run_0.sh"]
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            assert yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])["kv_cache_config"]["dtype"] == "auto"


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["model-name", "flat-override", "nested-override", "request-edit"])
@pytest.mark.parametrize("release", ["0.10.2", "0.32.1rc0"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "FP8"])
def test_vllm_bf16_validates_effective_serving_checkpoint(mode, source, release, dtype, tmp_path):
    from dataclasses import replace

    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    raw = _load_pre_downloaded_hf_config("Qwen/Qwen3-32B")
    model_dtype = "bfloat16" if dtype == "FP8" else dtype
    raw.update(dtype=model_dtype, torch_dtype=model_dtype)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    # Use the same supported text wrapper as the execution-dtype regression
    # above, so the release-aware vLLM checkpoint validator is exercised.
    (checkpoint / "config.json").write_text(json.dumps({"text_config": raw}))
    if dtype == "FP8":
        (checkpoint / "hf_quant_config.json").write_text('{"quantization": {"kv_cache_quant_algo": "FP8"}}')
    # Check both an incompatible override and a compatible override replacing
    # an incompatible candidate checkpoint. Only the serving path is decisive.
    original = tmp_path / "original"
    original.mkdir()
    other_dtype = "bfloat16" if dtype == "float16" else "float16"
    (original / "config.json").write_text(
        json.dumps({"text_config": {**raw, "dtype": other_dtype, "torch_dtype": other_dtype}})
    )
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=str(checkpoint if source == "model-name" else original),
        backend="vllm",
        backend_version=release,
        hardware_sku="h200_sxm",
        kvcache_quant_mode="bfloat16",
        adapters={},
    )
    overrides = {"K8sConfig.k8s_image": "serving:test"}
    if source == "flat-override":
        overrides["ServiceConfig.model_path"] = str(checkpoint)
    elif source == "nested-override":
        overrides["ServiceConfig"] = {"model_path": str(checkpoint)}

    def export():
        request = from_sweeper_candidate(
            candidate,
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
            generator_overrides=overrides,
            output_dir=str(tmp_path / "generated"),
        )
        if source == "request-edit":
            request = replace(request, model=replace(request.model, model_path=str(checkpoint)))
        return generate_from_request(request)

    if dtype == "float16" or (dtype == "FP8" and release == "0.10.2"):
        with pytest.raises(
            SweeperCandidateError, match="(?:vLLM cannot preserve evaluated BF16 KV|vLLM float16 model dtype)"
        ):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        assert str(checkpoint) in artifacts["run_0.sh"]
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == (
                "auto" if release == "0.10.2" else "bfloat16"
            )


@pytest.mark.parametrize("mode,target", [("agg", "dynamo-j2"), ("disagg", "dynamo-j2"), ("agg", "fpm")])
@pytest.mark.parametrize(
    "release,image,error",
    [
        ("0.24.0", "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.6.0", "contains sglang"),
        ("0.24.0", "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.0", "serving image for Dynamo 1.6.0"),
        ("0.31.0", "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.0", None),
    ],
)
def test_sweeper_validates_final_worker_pod_image(mode, target, release, image, error, tmp_path):
    request = from_sweeper_candidate(
        (_agg_candidate if mode == "agg" else _disagg_candidate)(
            model_name="Qwen/Qwen3-32B",
            backend="vllm",
            backend_version=release,
            replicas=1,
            used_gpus=2 if mode == "agg" else 8,
            adapters={},
        ),
        workload={"isl": 1024, "osl": 128},
        deployment_target=target,
        generator_overrides={
            "K8sConfig.worker_extra_pod_spec": {"mainContainer": {"image": image}},
            # sflow is a separate worker image; keep it compatible so the pod
            # override is the only mismatch (or replacement of a stale default).
            "SflowConfig.dynamo_image": "serving:test",
        },
        output_dir=str(tmp_path / "generated"),
    )
    if target == "fpm":
        request.topology.roles["agg"].extra["extra_cli_args"] = ["--benchmark-mode", "agg"]
    if error:
        with pytest.raises(SweeperCandidateError, match=error):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        docs = list(yaml.safe_load_all(artifacts["k8s_deploy.yaml"]))
        if target == "fpm":
            workers = [container for doc in docs if doc["kind"] == "Pod" for container in doc["spec"]["containers"]]
        else:
            workers = [
                service["extraPodSpec"]["mainContainer"]
                for doc in docs
                if doc["kind"] == "DynamoGraphDeployment"
                for service in doc["spec"]["services"].values()
                if service["componentType"] == "worker"
            ]
        assert workers
        assert all(worker["image"] == image for worker in workers)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize(
    "base,overlay,error",
    [
        ("sglang-runtime:1.6.0", "vllm-runtime:1.6.0", "contains sglang"),
        ("vllm-runtime:1.4.0", "vllm-runtime:1.6.0", "contains vllm 0.26.0"),
        ("vllm-runtime:1.6.0", "sglang-runtime:1.6.0", None),
        ("vllm-runtime:1.6.0", "vllm-runtime:1.4.0", None),
    ],
)
def test_dynamo_python_qualifies_base_worker_image(mode, base, overlay, error, recording_dynamo_modifier, tmp_path):
    base_image = "nvcr.io/nvidia/ai-dynamo/" + base
    request = from_sweeper_candidate(
        (_agg_candidate if mode == "agg" else _disagg_candidate)(
            model_name="Qwen/Qwen3-32B", backend="vllm", backend_version="0.31.0", adapters={}
        ),
        workload={"isl": 1024, "osl": 128},
        deployment_target="dynamo-python",
        generator_overrides={
            "K8sConfig.k8s_image": base_image,
            "K8sConfig.worker_extra_pod_spec": {"mainContainer": {"image": "nvcr.io/nvidia/ai-dynamo/" + overlay}},
            "SflowConfig.dynamo_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.0",
        },
        output_dir=str(tmp_path / "generated"),
    )
    if error:
        with pytest.raises(SweeperCandidateError, match=error):
            generate_from_request(request)
        assert not recording_dynamo_modifier
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        worker = yaml.safe_load(artifacts["k8s_deploy.yaml"])["spec"]["services"]["Worker"]
        assert worker["extraPodSpec"]["mainContainer"]["image"] == base_image
        assert recording_dynamo_modifier[0]["image"] == base_image


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("release", ["0.10.2", "0.33.0"])
@pytest.mark.parametrize("incompatible", ["pvc", "service", "pvc-fp8", None])
@pytest.mark.parametrize("pvc_field", ["k8s_model_path_in_pvc", "k8s_pvc_model_path", "k8s_hf_home"])
def test_dynamo_python_validates_pvc_and_service_checkpoints(
    mode, release, incompatible, pvc_field, recording_dynamo_modifier, tmp_path
):
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    raw = _load_pre_downloaded_hf_config("Qwen/Qwen3-0.6B")
    for name in ("service", "pvc"):
        checkpoint = tmp_path / name
        checkpoint.mkdir()
        dtype = "float16" if name == incompatible else "bfloat16"
        (checkpoint / "config.json").write_text(json.dumps({**raw, "dtype": dtype, "torch_dtype": dtype}))
        if name == "pvc" and incompatible == "pvc-fp8":
            (checkpoint / "hf_quant_config.json").write_text('{"quantization": {"kv_cache_quant_algo": "FP8"}}')
    request = from_sweeper_candidate(
        (_agg_candidate if mode == "agg" else _disagg_candidate)(
            model_name=str(tmp_path / "service"),
            backend="vllm",
            backend_version=release,
            kvcache_quant_mode="bfloat16",
            adapters={},
        ),
        workload={"isl": 1024, "osl": 128},
        deployment_target="dynamo-python",
        generator_overrides={
            "K8sConfig.k8s_image": "serving:test",
            "K8sConfig.k8s_pvc_name": "checkpoints",
            "K8sConfig.k8s_pvc_mount_path": str(tmp_path),
            f"K8sConfig.{pvc_field}": "pvc",
        },
        output_dir=str(tmp_path / "generated"),
    )
    if incompatible in {"pvc", "service"} or (incompatible == "pvc-fp8" and release == "0.10.2"):
        with pytest.raises(
            SweeperCandidateError, match="(?:vLLM cannot preserve evaluated BF16 KV|vLLM float16 model dtype)"
        ):
            generate_from_request(request)
        assert not recording_dynamo_modifier
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert recording_dynamo_modifier[0]["model_path"] == str(tmp_path / "pvc")
        assert yaml.safe_load(artifacts["k8s_deploy.yaml"])["spec"]["services"]["Worker"]["model"] == str(
            tmp_path / "pvc"
        )
        # The accompanying script still loads the ServiceConfig checkpoint.
        assert str(tmp_path / "service") in artifacts["run_0.sh"]


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["flat-override", "nested-override", "request-edit"])
@pytest.mark.parametrize("system", ["h200_sxm", "b200_sxm"])
def test_sglang_qualifies_effective_checkpoint_architecture(mode, source, system, tmp_path):
    from dataclasses import replace

    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B",
        backend="sglang",
        backend_version="0.5.21",
        hardware_sku=system,
        kvcache_quant_mode="fp8",
        adapters={},
    )
    overrides = {"K8sConfig.k8s_image": "serving:test"}
    if source == "flat-override":
        overrides["ServiceConfig.model_path"] = "zai-org/GLM-5.3-Flash"
    elif source == "nested-override":
        overrides["ServiceConfig"] = {"model_path": "zai-org/GLM-5.3-Flash"}
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        generator_overrides=overrides,
        output_dir=str(tmp_path / "generated"),
    )
    if source == "request-edit":
        request = replace(request, model=replace(request.model, model_path="zai-org/GLM-5.3-Flash"))
    if system == "h200_sxm":
        with pytest.raises(SweeperCandidateError, match="GLM-5.3-Flash.*--dsa-prefill-backend.*--dsa-decode-backend"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert "zai-org/GLM-5.3-Flash" in artifacts["run_0.sh"]
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "fp8_e4m3"


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("system", ["h200_sxm", "b200_sxm"])
def test_sglang_trtllm_page_128_requires_per_rank_gqa(mode, tp, block_size, system, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3.5-35B-A3B",
        backend="sglang",
        backend_version="0.5.17",
        hardware_sku=system,
        kvcache_quant_mode="bfloat16",
        attention_backend="trtllm_mha",
        adapters={},
    )
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    for role in roles:
        prefix = "" if role == "agg" else role + "_"
        candidate["config"].update({f"{prefix}tp": tp, f"{prefix}moe_tp": tp, f"{role}_block_size": block_size})
    candidate["used_gpus"] = candidate["config"]["used_gpus"] = sum(
        tp * candidate["config"]["replicas" if role == "agg" else role + "_replicas"] for role in roles
    )
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    # The checkpoint has 16 Q heads and 2 KV heads. TP16 replicates one KV
    # head per rank and leaves just one Q head; TP8 retains a 2:1 GQA ratio.
    if system == "b200_sxm" and tp == 16 and block_size == 128:
        with pytest.raises(SweeperCandidateError, match="page size 128.*requires GQA.*got 1/1 heads"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        for role in roles:
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--page-size") == str(block_size)
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--tensor-parallel-size") == str(tp)


@pytest.mark.parametrize("value_dim", [128, 256])
def test_sglang_trtllm_page_128_requires_equal_qk_value_dimensions(value_dim, tmp_path):
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    raw = _load_pre_downloaded_hf_config("Qwen/Qwen3-0.6B")
    raw.update(head_dim=128, v_head_dim=value_dim)
    (checkpoint / "config.json").write_text(json.dumps(raw))
    request = from_sweeper_candidate(
        _agg_candidate(
            model_name=str(checkpoint),
            backend="sglang",
            backend_version="0.5.17",
            hardware_sku="b200_sxm",
            kvcache_quant_mode="bfloat16",
            attention_backend="trtllm_mha",
            agg_block_size=128,
            adapters={},
        ),
        workload={"isl": 1024, "osl": 128},
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    if value_dim != 128:
        with pytest.raises(SweeperCandidateError, match="equal QK/V head dimensions.*128/256 dimensions"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        assert _cli_flag_value(generate_from_request(request)["cli_args_agg"], "--page-size") == "128"


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("symmetric", [False, True])
def test_legacy_vllm_compressed_tensors_uses_release_aware_automatic_kv(nested, symmetric, tmp_path):
    from aisim.capacity import estimate_kv_bytes_per_token
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    raw = _load_pre_downloaded_hf_config("meta-llama/Meta-Llama-3.1-8B")
    raw.update(dtype="bfloat16", torch_dtype="bfloat16")
    raw["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "kv_cache_scheme": {
            "type": "float",
            "num_bits": 8,
            "strategy": "tensor",
            "symmetric": symmetric,
            "dynamic": False,
        },
    }
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"text_config": raw} if nested else raw))
    request = from_sweeper_candidate(
        _agg_candidate(
            model_name=str(checkpoint), backend_version="0.10.2", kvcache_quant_mode="bfloat16", adapters={}
        ),
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="LlamaForCausalLM"),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    if not symmetric:
        with pytest.raises(SweeperCandidateError, match="supported symmetric FP8 compressed-tensors KV scheme"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        # 32 layers * (8 KV heads / TP2) * 128 elements * K/V * BF16(2 B).
        for dtype in (None, "bfloat16"):
            assert (
                estimate_kv_bytes_per_token(
                    str(checkpoint), tp_size=2, pp_size=1, backend_version="0.10.2", kvcache_quant_mode=dtype
                )
                == 65536
            )
        assert _cli_flag_value(generate_from_request(request)["cli_args_agg"], "--kv-cache-dtype") == "auto"


@pytest.mark.parametrize("provider", ["aic", "ais"])
@pytest.mark.parametrize("available", [True, False])
@pytest.mark.usefixtures("raw_data_coordinates")
def test_legacy_regression_fallback_checks_native_selection_before_kv_inference(provider, available, tmp_path):
    from pathlib import Path

    from aisim_core.sdk import RustForwardPassPerfModel

    from ..sdk.test_fpm_forward import _median_pair_request

    settings, _, _ = _median_pair_request(tmp_path, "vllm", model_path="Qwen/Qwen3-0.6B", version="0.25.1")
    timing = {**settings.to_dict(), "fallback_policy": "regression"}
    model = RustForwardPassPerfModel.best_available(timing)
    try:
        assert model.diagnostics()["readiness"] == "ready"
        assert model.diagnostics()["provenance"]["selected_estimation_mode"] == "fpm_interpolation"
        # Synthetic fixture median; no claim about measured serving accuracy.
        assert model.estimate_forward_pass_time_ms(
            [{"scheduled_requests": {"num_decode_requests": 1, "sum_decode_kv_tokens": 512}}]
        ) == pytest.approx(7.125)
    finally:
        model.close()
    if not available:
        Path(timing["estimator_config"]["fpm_interpolation"]["fpm_parquet_path"]).unlink()
        model = RustForwardPassPerfModel.best_available(timing)
        try:
            diagnostics = model.diagnostics()
            assert diagnostics["provenance"]["selected_estimation_mode"] == "fpm_regression"
            assert diagnostics["readiness"] == "unsupported_config"
        finally:
            model.close()
    candidate = _agg_candidate(
        model_name=settings.model,
        hardware_sku=settings.system,
        backend_version=settings.backend_version,
        agg_timing_model={"type": "external", "provider": provider, "config": timing},
        adapters={},
    )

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

    if available:
        assert _cli_flag_value(export()["cli_args_agg"], "--kv-cache-dtype") == "bfloat16"
    else:
        with pytest.raises(SweeperCandidateError, match="evaluated timing estimator is not ready"):
            export()
        assert not (tmp_path / "generated").exists()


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


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["flat-override", "nested-override", "request-edit", "pvc"])
@pytest.mark.parametrize(
    "backend,model,target,system,dtype,block_size,error",
    [
        ("trtllm", "Qwen/Qwen3-8B", "deepseek-ai/DeepSeek-V4-Flash", "h200_sxm", "fp8", 128, "KV-cache layout"),
        ("trtllm", "Qwen/Qwen3-8B", "deepseek-ai/DeepSeek-V4-Flash", "h200_sxm", "bfloat16", 128, "packed FP8"),
        ("trtllm", "Qwen/Qwen3-8B", "deepseek-ai/DeepSeek-V4-Flash", "b200_sxm", "fp8", 64, "128 or 256"),
        ("trtllm", "Qwen/Qwen3-8B", "deepseek-ai/DeepSeek-V4-Flash", "b200_sxm", "fp8", 128, None),
        ("trtllm", "deepseek-ai/DeepSeek-V4-Flash", "Qwen/Qwen3-8B", "h200_sxm", "fp8", 128, "KV-cache layout"),
        (
            "sglang",
            "deepseek-ai/DeepSeek-V3",
            "Qwen/Qwen3-8B",
            "b200_sxm",
            "bfloat16",
            64,
            "requires a block size of 128",
        ),
        ("sglang", "deepseek-ai/DeepSeek-V3", "Qwen/Qwen3-8B", "b200_sxm", "bfloat16", 128, None),
    ],
)
def test_checkpoint_overrides_preserve_evaluated_cache_layout(
    mode, source, backend, model, target, system, dtype, block_size, error, recording_dynamo_modifier, tmp_path
):
    from dataclasses import replace

    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=model,
        backend=backend,
        backend_version="1.4.0rc2" if backend == "trtllm" else "0.5.23",
        hardware_sku=system,
        systems_paths=[str(PACKAGED_SYSTEMS_DIR)],
        kvcache_quant_mode=dtype,
        agg_block_size=block_size,
        prefill_block_size=block_size,
        decode_block_size=block_size,
        adapters={},
        **({"attention_backend": "fa4"} if backend == "sglang" else {}),
    )
    overrides = {"K8sConfig.k8s_image": "serving:test"}
    if source == "flat-override":
        overrides["ServiceConfig.model_path"] = target
    elif source == "nested-override":
        overrides["ServiceConfig"] = {"model_path": target}
    elif source == "pvc":
        checkpoint = tmp_path / "checkpoint"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text(json.dumps(_load_pre_downloaded_hf_config(target)))
        overrides.update(
            {
                "K8sConfig.k8s_pvc_name": "checkpoints",
                "K8sConfig.k8s_pvc_mount_path": str(tmp_path),
                "K8sConfig.k8s_model_path_in_pvc": "checkpoint",
            }
        )
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        generator_overrides=overrides,
        deployment_target="dynamo-python" if source == "pvc" else "dynamo-j2",
        output_dir=str(tmp_path / "generated"),
    )
    if source == "request-edit":
        request = replace(request, model=replace(request.model, model_path=target))
    if error:
        with pytest.raises(SweeperCandidateError, match=error):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        for role in request.topology.roles:
            if backend == "trtllm":
                assert yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])["kv_cache_config"]["dtype"] == "fp8"
            else:
                assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--page-size") == str(block_size)
        subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("architecture", [None, "MistralForCausalLM"])
@pytest.mark.parametrize("dtype,attention", [(None, None), ("bfloat16", "fa4")])
def test_sglang_fixed_timing_model_needs_no_op_level_parser(mode, architecture, dtype, attention, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    checkpoint = tmp_path / "mistral"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps({"architectures": ["MistralForCausalLM"], "torch_dtype": "bfloat16"})
    )
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=str(checkpoint),
        backend="sglang",
        backend_version="0.5.23",
        hardware_sku="b200_sxm",
        systems_paths=[str(PACKAGED_SYSTEMS_DIR)],
        kvcache_quant_mode=dtype,
        attention_backend=attention,
        adapters={},
    )
    for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
        candidate["config"].pop(f"{role}_gpu_memory_utilization", None)
        candidate["config"].update(
            {
                f"{role}_num_gpu_blocks": 32,
                f"{role}_block_size": 128,
                f"{role}_timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            }
        )
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture=architecture),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    artifacts = generate_from_request(request)
    for role in request.topology.roles:
        assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--page-size") == "128"
        assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--max-total-tokens") == "4096"
        if dtype:
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "bf16"
    assert str(checkpoint) in artifacts["run_0.sh"]
    subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("source", ["top-level", "external", "estimator"])
@pytest.mark.parametrize("selected_resources", [True, False])
def test_fpm_export_requires_resources_only_on_selected_deployment(source, selected_resources, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    from .test_sweeper_kv_cache_dtype import _candidate_with_runtime_profile

    version = "0.25.1"
    candidate = _candidate_with_runtime_profile("agg", version, version, resolved=False)
    config = candidate["config"]
    config.update(kvcache_quant_mode="fp8", systems_paths=[str(PACKAGED_SYSTEMS_DIR)])
    profile = config["fpm_profile"]
    selected = profile["deployments"][0]
    selected.update(kv_cache_dtype="fp8")
    unused = {**copy.deepcopy(selected), "tp": 1}
    unused.pop("resources")
    profile["deployments"].append(unused)
    if not selected_resources:
        selected.pop("resources")
    if source != "top-level":
        identity = {
            "model": config["model_name"],
            "system": config["hardware_sku"],
            "backend": "vllm",
            "backend_version": version,
            "tp": 2,
            "fpm_profile": config.pop("fpm_profile"),
        }
        if source == "external":
            config["agg_timing_model"] = {"type": "external", "provider": "aic", "config": identity}
        else:
            config["forward_pass_estimators"] = {"agg": {"config": identity}}
    original = copy.deepcopy(candidate)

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

    if selected_resources:
        args = export()["cli_args_agg"]
        assert _cli_flag_value(args, "--tensor-parallel-size") == "2"
        assert _cli_flag_value(args, "--kv-cache-dtype") == "fp8"
    else:
        with pytest.raises(SweeperCandidateError, match="FPM resources are pending"):
            export()
        assert not (tmp_path / "generated").exists()
    assert candidate == original


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("version", ["0.10.1", "0.10.2", "0.11.0"])
def test_vllm_bf16_before_first_versioned_template(mode, explicit, version, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-0.6B",
        backend="vllm",
        backend_version=version,
        kvcache_quant_mode="bfloat16" if explicit else None,
        estimation_mode="op_level",
        adapters={},
    )

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                workload={"isl": 1024, "osl": 128},
                generator_overrides={"K8sConfig.k8s_image": f"vllm/vllm-openai:v{version}"},
                output_dir=str(tmp_path / "generated"),
            )
        )

    if version == "0.10.1":
        with pytest.raises(SweeperCandidateError, match="BF16.*vLLM.*0.10.2"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == (
                "auto" if version == "0.10.2" else "bfloat16"
            )


@pytest.mark.parametrize("target", ["deepseek-ai/DeepSeek-V3.2", "Qwen/Qwen3-8B"])
def test_sglang_checkpoint_override_preserves_cp_layout(target, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    request = from_sweeper_candidate(
        _agg_candidate(
            model_name="deepseek-ai/DeepSeek-V3.2",
            backend="sglang",
            backend_version="0.5.23",
            systems_paths=[str(PACKAGED_SYSTEMS_DIR)],
            cp=2,
            used_gpus=16,
            adapters={},
        ),
        workload={"isl": 1024, "osl": 128},
        generator_overrides={"ServiceConfig.model_path": target, "K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    if target == "Qwen/Qwen3-8B":
        with pytest.raises(SweeperCandidateError, match="different SGLang CP cache layout"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert _cli_flag_value(artifacts["cli_args_agg"], "--cp-strategy") == "interleave"
