# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selected cache precision and vLLM's DSA spelling reach serving artifacts."""

import json
import shlex
import subprocess

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

from aisim.generator.api import generate_from_request
from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate

from .test_sweeper_request import _agg_candidate, _cli_flag_value, _disagg_candidate, _slot_systems

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize(
    ("backend", "version", "selected", "rendered"),
    [
        ("vllm", "0.29.0", "fp8", "fp8"),
        ("vllm", "0.29.0", "bfloat16", "bfloat16"),
        ("vllm", "0.25.1", "nvfp4", "nvfp4"),
        ("sglang", "0.5.18", "fp8", "fp8_e4m3"),
        ("sglang", "0.5.16", "nvfp4", "nvfp4"),
        ("sglang", "current", "nvfp4", "nvfp4"),
        ("sglang", "0.5.18", "bfloat16", "bf16"),
        ("sglang", "0.5.4.post3", "bfloat16", "bf16"),
        ("sglang", "current", "bfloat16", "bf16"),
        ("trtllm", "1.3.0rc14", "fp8", "fp8"),
        ("trtllm", "1.4.0rc2", "fp8", "fp8"),
        ("trtllm", "1.3.0rc14", "bfloat16", "auto"),
    ],
)
def test_selected_kv_dtype_reaches_every_worker(mode, backend, version, selected, rendered, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B-FP8",
        backend=backend,
        backend_version=version,
        kvcache_quant_mode=selected,
        hardware_sku="gb200" if selected == "nvfp4" else "h200_sxm",
        adapters={},
    )
    if version == "current":
        candidate["config"]["systems_paths"] = [_slot_systems(tmp_path, system=candidate["config"]["hardware_sku"])]
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
    )

    artifacts = generate_from_request(request)

    for role, sizing in request.topology.roles.items():
        assert sizing.extra["kv_cache_dtype"] == ("bf16" if rendered == "bf16" else selected)
        if backend == "trtllm":
            config = yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])
            assert config["kv_cache_config"]["dtype"] == rendered
        else:
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == rendered
    script = tmp_path / "run_0.sh"
    assert script.read_text() == artifacts["run_0.sh"]
    if backend != "trtllm":
        tokens = shlex.split(script.read_text())
        assert tokens.count("--kv-cache-dtype") == len(request.topology.roles)
        for i, token in enumerate(tokens):
            if token == "--kv-cache-dtype":
                assert tokens[i + 1] == rendered
    subprocess.run(["bash", "-n", str(script)], check=True)


@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
@pytest.mark.parametrize("resolved", [False, True])
@pytest.mark.parametrize(
    ("backend", "version", "selected", "error"),
    [
        ("vllm", "0.27.0", "int8", "vLLM 0.27.0 does not support KV-cache dtype 'int8'"),
        ("sglang", "0.5.18", "int8", "SGLang 0.5.18 does not support KV-cache dtype 'int8'"),
        ("sglang", "current", "int8", "SGLang 0.5.18 does not support KV-cache dtype 'int8'"),
        ("trtllm", "1.4.0rc2", "int8", "TRT-LLM 1.4.0rc2 does not support KV-cache dtype 'int8'"),
        ("sglang", "0.5.15.post1", "nvfp4", "NVFP4 KV-cache deployment requires SGLang >= 0.5.16"),
        ("sglang", "0.5.16rc1", "nvfp4", "NVFP4 KV-cache deployment requires SGLang >= 0.5.16"),
        ("vllm", "0.19.0", "nvfp4", "NVFP4 KV-cache deployment requires vLLM >= 0.21.0"),
    ],
)
def test_saved_candidate_rejects_unsupported_kv_before_writing_artifacts(
    role, resolved, backend, version, selected, error, tmp_path
):
    candidate = (_agg_candidate if role == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-8B", backend=backend, backend_version=version, adapters={}
    )
    if version == "current":
        candidate["config"]["systems_paths"] = [_slot_systems(tmp_path, system=candidate["config"]["hardware_sku"])]
    if resolved:
        candidate["config"]["forward_pass_estimators"] = {role: {"config": {"kvcache_quant_mode": selected}}}
    else:
        candidate["config"]["kvcache_quant_mode"] = selected
    saved = tmp_path / "candidate.json"
    saved.write_text(json.dumps(candidate))

    with pytest.raises(SweeperCandidateError, match=error):
        request = from_sweeper_candidate(
            json.loads(saved.read_text()),
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
            output_dir=str(tmp_path / "generated"),
        )
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("resolved", [False, True])
@pytest.mark.parametrize("backend,version", [("vllm", "0.32.0"), ("sglang", "0.5.18"), ("trtllm", "1.3.0rc14")])
def test_snapshot_sentinels_do_not_reach_launch_scripts(mode, resolved, backend, version, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-8B", backend=backend, backend_version=version, adapters={}
    )
    unknown = {"kvcache_quant_mode": "unknown", "attention_backend": "unknown"}
    if resolved:
        # Resolved unknown fields must not fall back to a top-level selection.
        candidate["config"].update(kvcache_quant_mode="fp8", attention_backend="fa3")
        candidate["config"]["forward_pass_estimators"] = {
            role: {"config": unknown} for role in (("agg",) if mode == "agg" else ("prefill", "decode"))
        }
    else:
        candidate["config"].update(unknown)
    request = from_sweeper_candidate(
        json.loads(json.dumps(candidate)),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path),
    )
    for sizing in request.topology.roles.values():
        assert "kv_cache_dtype" not in sizing.extra
        assert "attention_backend" not in sizing.extra

    artifacts = generate_from_request(request)

    script = tmp_path / "run_0.sh"
    assert script.read_text() == artifacts["run_0.sh"]
    assert "unknown" not in script.read_text()
    assert "--attention-backend" not in shlex.split(script.read_text())
    for role in request.topology.roles:
        assert "unknown" not in artifacts[f"cli_args_{role}"]
        if backend == "trtllm":
            assert yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])["kv_cache_config"]["dtype"] != "unknown"
    subprocess.run(["bash", "-n", str(script)], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_sglang_dsa_bf16_remains_explicit_on_blackwell(mode, tmp_path):
    # SGLang 0.5.23 _dsa_kv_cache_dtype_default selects FP8 for auto on SM100,
    # but honors bf16/bfloat16 explicitly. Do not let the legacy mapping select auto.
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="zai-org/GLM-5",
        backend="sglang",
        backend_version="0.5.23",
        hardware_sku="b200",
        kvcache_quant_mode="bfloat16",
        adapters={},
    )
    if mode == "agg":
        candidate["config"]["moe_tp"] = candidate["config"]["tp"]
    request = from_sweeper_candidate(
        candidate,
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=True, architecture="GlmMoeDsaForCausalLM"),
        output_dir=str(tmp_path),
    )

    artifacts = generate_from_request(request)

    for role in request.topology.roles:
        assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "bf16"
    script = tmp_path / "run_0.sh"
    assert script.read_text() == artifacts["run_0.sh"]
    tokens = shlex.split(script.read_text())
    assert tokens.count("--kv-cache-dtype") == len(request.topology.roles)
    for i, token in enumerate(tokens):
        if token == "--kv-cache-dtype":
            assert tokens[i + 1] == "bf16"
    subprocess.run(["bash", "-n", str(script)], check=True)


def test_sglang_rejects_bf16_without_qualified_explicit_spelling(tmp_path):
    with pytest.raises(SweeperCandidateError, match="explicit BF16 KV-cache deployment requires SGLang >= 0.5.4.post3"):
        from_sweeper_candidate(
            _agg_candidate(backend="sglang", backend_version="0.5.3.post2", kvcache_quant_mode="bfloat16"),
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False),
            output_dir=str(tmp_path / "generated"),
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize(
    ("model", "architecture"),
    [
        ("nvidia/GLM-5.3-NVFP4", "GlmMoeDsaForCausalLM"),
        ("nvidia/DeepSeek-V3.2-NVFP4", "DeepseekV32ForCausalLM"),
    ],
)
@pytest.mark.parametrize("selected", [None, "unknown", "fp8_e4m3", "fp8"])
def test_nvfp4_dsa_candidate_prescribes_fp8_in_launch_script(mode, model, architecture, selected, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=model,
        backend="vllm",
        backend_version="0.29.0",
        hardware_sku="h200_sxm",
        gemm_quant_mode="nvfp4",
        kvcache_quant_mode=selected,
        adapters={},
    )
    if mode == "agg":
        candidate["config"].update(tp=8, replicas=1)
    request = from_sweeper_candidate(
        candidate,
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        output_dir=str(tmp_path),
    )

    artifacts = generate_from_request(request)

    assert request.model_facts.architecture == architecture
    for role, sizing in request.topology.roles.items():
        assert sizing.extra["kv_cache_dtype"] == "fp8"
        assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "fp8"
    script = tmp_path / "run_0.sh"
    assert script.read_text() == artifacts["run_0.sh"]
    tokens = shlex.split(script.read_text())
    assert tokens.count("--kv-cache-dtype") == len(request.topology.roles)
    for i, token in enumerate(tokens):
        if token == "--kv-cache-dtype":
            assert tokens[i + 1] == "fp8"
    subprocess.run(["bash", "-n", str(script)], check=True)


@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
@pytest.mark.parametrize("resolved", [False, True])
@pytest.mark.parametrize("selected", ["int8", "bfloat16", "nvfp4"])
def test_nvfp4_dsa_rejects_conflicting_evaluated_kv_before_artifacts(role, resolved, selected, tmp_path):
    candidate = (_agg_candidate if role == "agg" else _disagg_candidate)(
        model_name="nvidia/GLM-5.3-NVFP4",
        backend="vllm",
        backend_version="0.29.0",
        gemm_quant_mode="nvfp4",
        kvcache_quant_mode="fp8",
        adapters={},
    )
    if resolved:
        candidate["config"]["forward_pass_estimators"] = {
            role: {"config": {"gemm_quant_mode": "nvfp4", "kvcache_quant_mode": selected}}
        }
    else:
        candidate["config"]["kvcache_quant_mode"] = selected
    message = (
        "does not support KV-cache dtype 'int8'" if selected == "int8" else "conflicts with the vLLM DSA prescription"
    )
    with pytest.raises(SweeperCandidateError, match=message):
        request = from_sweeper_candidate(
            json.loads(json.dumps(candidate)),
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            output_dir=str(tmp_path / "generated"),
        )
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("source", ["top-level", "external", "estimator"])
@pytest.mark.parametrize("metadata_kv", ["bfloat16", "none", "fp8"])
def test_local_nvfp4_dsa_checkpoint_metadata_controls_export(source, metadata_kv, tmp_path):
    from aisim_core.sdk.models.helpers import _infer_quant_modes_from_raw_config
    from aisim_core.sdk.utils import get_model_config_from_model_path

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    raw = json.loads(json.dumps(get_model_config_from_model_path("nvidia/GLM-5.3-NVFP4")["raw_config"]))
    # Start from checkpoint metadata, without the loader's cached derived fields.
    for field in ("quant_algo", "kv_cache_quant_algo", "quant_dynamic", "hf_quant_config"):
        raw.pop(field, None)
    raw["quantization_config"] = {"quant_algo": "NVFP4", "kv_cache_quant_algo": metadata_kv}
    (checkpoint / "config.json").write_text(json.dumps(raw))

    parsed = get_model_config_from_model_path(str(checkpoint))
    modes = _infer_quant_modes_from_raw_config(parsed["raw_config"], parsed["architecture"])
    assert modes["gemm_quant_mode"].name == "nvfp4"
    assert modes["kvcache_quant_mode"].name == ("fp8" if metadata_kv == "fp8" else "bfloat16")
    candidate = _agg_candidate(
        model_name=str(checkpoint),
        backend_version="0.29.0",
        **{key: value.name for key, value in modes.items()},
    )
    if source != "top-level":
        identity = {
            "model": str(checkpoint),
            "system": "h200_sxm",
            "backend": "vllm",
            "estimation_mode": "op_level",
            "gemm_quant_mode": "nvfp4",
        }
        candidate["config"].pop("kvcache_quant_mode")
        if source == "external":
            candidate["config"]["agg_timing_model"] = {"type": "external", "provider": "aic", "config": identity}
        else:
            candidate["config"]["forward_pass_estimators"] = {"agg": {"config": identity}}

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                workload={"isl": 1024, "osl": 128},
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                output_dir=str(tmp_path / "generated"),
            )
        )

    if metadata_kv == "fp8":
        assert _cli_flag_value(export()["cli_args_agg"], "--kv-cache-dtype") == "fp8"
    else:
        with pytest.raises(SweeperCandidateError, match="conflicts with the vLLM DSA prescription"):
            export()
        assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("profile", ["expanded", "minimal"])
@pytest.mark.parametrize("prefill,decode", [("unknown", "fp8"), ("fp8", "unknown")])
def test_sglang_sflow_rejects_unproven_cache_compatibility(profile, prefill, decode, tmp_path):
    candidate = _disagg_candidate(
        model_name="Qwen/Qwen3-32B",
        backend="sglang",
        backend_version="0.5.18",
        adapters={},
        forward_pass_estimators={
            "prefill": {"config": {"kvcache_quant_mode": prefill}},
            "decode": {"config": {"kvcache_quant_mode": decode}},
        },
    )
    with pytest.raises(SweeperCandidateError, match="SGLang disaggregated workers require matching KV-cache dtypes"):
        request = from_sweeper_candidate(
            json.loads(json.dumps(candidate)),
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
            generator_overrides={"SflowConfig.variable_profile": profile},
            output_dir=str(tmp_path / "generated"),
        )
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize(
    "prefill,decode",
    [("bfloat16", "fp8"), ("fp8", "bfloat16"), ("fp8", "nvfp4"), (None, "fp8"), ("fp8", None)],
)
@pytest.mark.parametrize(
    "backend,version,runtime", [("sglang", "0.5.18", "SGLang"), ("trtllm", "1.3.0rc14", "TRT-LLM")]
)
def test_disagg_rejects_incompatible_kv_dtypes_before_writing_artifacts(
    prefill, decode, backend, version, runtime, tmp_path
):
    # SGLang v0.5.18 disaggregation/common/conn.py checks the cache dtype
    # advertised by prefill against decode's dtype during bootstrap.
    candidate = _disagg_candidate(
        model_name="Qwen/Qwen3-32B",
        backend=backend,
        backend_version=version,
        adapters={},
        forward_pass_estimators={
            "prefill": {"config": {"kvcache_quant_mode": prefill}},
            "decode": {"config": {"kvcache_quant_mode": decode}},
        },
    )
    with pytest.raises(
        SweeperCandidateError, match=f"{runtime} disaggregated workers require matching KV-cache dtypes"
    ):
        request = from_sweeper_candidate(
            json.loads(json.dumps(candidate)),
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
            output_dir=str(tmp_path / "generated"),
        )
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("selected,rendered", [("unknown", "auto"), ("fp8", "fp8_e4m3"), ("bfloat16", "bf16")])
def test_sglang_sflow_shared_kv_override_changes_every_worker(mode, selected, rendered, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B",
        backend="sglang",
        backend_version="0.5.18",
        kvcache_quant_mode=selected,
        adapters={},
    )
    if mode == "disagg" and selected == "fp8":
        # Both spellings select the same runtime cache dtype and remain a
        # compatible pair even though their saved identities differ.
        candidate["config"]["forward_pass_estimators"] = {
            "prefill": {"config": {"kvcache_quant_mode": "fp8"}},
            "decode": {"config": {"kvcache_quant_mode": "fp8_e4m3"}},
        }
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={"K8sConfig.k8s_image": "serving:test", "SflowConfig.variable_profile": "expanded"},
        output_dir=str(tmp_path),
    )
    artifacts = generate_from_request(request)
    sflow = yaml.safe_load(artifacts["sflow.yaml"])
    variables = {name: spec["value"] for name, spec in sflow["variables"].items()}
    assert variables["KV_CACHE_DTYPE"] == rendered
    env = Environment(variable_start_string="${{", variable_end_string="}}", undefined=StrictUndefined, autoescape=True)
    for role in request.topology.roles:
        task = next(task for task in sflow["workflow"]["tasks"] if task["name"] == f"{role}_server")
        script = env.from_string("\n".join(task["script"]))
        for override in (rendered, "fp8_e5m2"):
            resolved = script.render(
                variables={**variables, "KV_CACHE_DTYPE": override},
                artifacts={"LOCAL_MODEL_PATH": {"path": "/models/Qwen3-32B"}},
            )
            assert _cli_flag_value(resolved, "--kv-cache-dtype") == override


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize(
    "model,architecture,hardware,expected",
    [
        ("deepseek-ai/DeepSeek-V4-Flash", "DeepseekV4ForCausalLM", "h200_sxm", "fp8_ds_mla"),
        ("deepseek-ai/DeepSeek-V4-Flash", "DeepseekV4ForCausalLM", "h100_sxm", "fp8_ds_mla"),
        ("deepseek-ai/DeepSeek-V4-Flash", "DeepseekV4ForCausalLM", "b200_sxm", "fp8"),
        ("Qwen/Qwen3-32B", "Qwen3ForCausalLM", "h200_sxm", "fp8"),
    ],
)
def test_trtllm_deepseek_v4_fp8_uses_hardware_layout(mode, model, architecture, hardware, expected, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    request = from_sweeper_candidate(
        (_agg_candidate if mode == "agg" else _disagg_candidate)(
            model_name=model,
            backend="trtllm",
            backend_version="1.4.0rc2",
            hardware_sku=hardware,
            systems_paths=[str(PACKAGED_SYSTEMS_DIR)],
            kvcache_quant_mode="fp8",
            agg_block_size=128,
            prefill_block_size=128,
            decode_block_size=128,
            adapters={},
        ),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=architecture == "DeepseekV4ForCausalLM", architecture=architecture),
        output_dir=str(tmp_path),
    )
    artifacts = generate_from_request(request)
    for role in request.topology.roles:
        cache = yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])["kv_cache_config"]
        assert cache["dtype"] == expected
        assert cache["tokens_per_block"] == 128


def _candidate_with_runtime_profile(mode, label, runtime, *, resolved):
    """Synthetic cache evidence, validated by the production FPM profile selector."""
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B",
        backend="vllm",
        backend_version=label,
        kvcache_quant_mode="nvfp4",
        hardware_sku="gb200",
        adapters={},
    )
    config = candidate["config"]
    deployments = []
    for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
        prefix = "" if role == "agg" else f"{role}_"
        deployments.append(
            {
                "system": config["hardware_sku"],
                "backend": "vllm",
                "backend_version": label,
                "worker_type": "aggregated" if role == "agg" else role,
                "tp": config[f"{prefix}tp"],
                "dp": config[f"{prefix}attention_dp"],
                "moe_tp": config[f"{prefix}moe_tp"],
                "moe_ep": config[f"{prefix}moe_ep"],
                "gemm_quant_mode": "bfloat16",
                "moe_quant_mode": "bfloat16",
                "fmha_quant_mode": "bfloat16",
                "comm_quant_mode": "half",
                "kv_cache_dtype": "nvfp4",
                "resources": {
                    "runtime_memory": {
                        "kv_cache_bytes": 1024**3,
                        "gpu_memory_utilization": 0.9,
                        "max_model_len": 8192,
                        "runtime_framework_version": runtime,
                        "provenance": "Synthetic runtime-version regression fixture; no GPU measurement.",
                    },
                    "cache_layout": "linear",
                    "kv_bytes_per_token": 512,
                    "max_num_tokens": 16384,
                    "max_batch_size": 512,
                    "provenance": "Synthetic cache geometry for export tests.",
                },
            }
        )
    profile = {
        "schema_version": 1,
        "model": config["model_name"],
        "model_revision": "export-regression-v1",
        "architecture": "Qwen3ForCausalLM",
        "context_length": 8192,
        "num_experts": 0,
        "provenance": "Synthetic profile, no timing or silicon accuracy claim.",
        "deployments": deployments,
    }
    if resolved:
        config["forward_pass_estimators"] = {
            role: {
                "config": {
                    "fpm_profile": profile,
                    "kvcache_quant_mode": "nvfp4",
                    **{
                        key: config[f"{'' if role == 'agg' else role + '_'}{field}"]
                        for key, field in (
                            ("tp", "tp"),
                            ("pp", "pp"),
                            ("attention_dp", "attention_dp"),
                            ("moe_tp_size", "moe_tp"),
                            ("moe_ep_size", "moe_ep"),
                        )
                    },
                }
            }
            for role in (("agg",) if mode == "agg" else ("prefill", "decode"))
        }
    else:
        config["fpm_profile"] = profile
    return json.loads(json.dumps(candidate))


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["top-level", "estimator", "external"])
@pytest.mark.parametrize("label", ["my-vllm-patch-3", "0.1.0"])
def test_fpm_export_uses_observed_runtime_for_capabilities_and_templates(mode, source, label, tmp_path):
    candidate = _candidate_with_runtime_profile(mode, label, "0.25.1", resolved=source != "top-level")
    if source != "top-level":
        # External roles can use a dataset coordinate different from the search's.
        candidate["config"]["backend_version"] = "0.29.0"
        for estimator in candidate["config"]["forward_pass_estimators"].values():
            estimator["config"]["backend_version"] = label
    if source == "external":
        for role, estimator in candidate["config"].pop("forward_pass_estimators").items():
            candidate["config"][f"{role}_timing_model"] = {
                "type": "external",
                "provider": "aic",
                "config": estimator["config"],
            }
    request = from_sweeper_candidate(
        candidate,
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path),
    )
    assert request.backend.generated_config_version == "0.25.1"
    artifacts = generate_from_request(request)
    for role in request.topology.roles:
        assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "nvfp4"
    assert label not in artifacts["run_0.sh"]
    subprocess.run(["bash", "-n", str(tmp_path / "run_0.sh")], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["top-level", "estimator", "external"])
@pytest.mark.parametrize("runtime", ["0.25.1", "0.19.0"])
def test_fpm_export_preserves_profile_precision_without_redundant_override(mode, source, runtime, tmp_path):
    candidate = _candidate_with_runtime_profile(mode, "my-vllm-patch-3", runtime, resolved=source != "top-level")
    config = candidate["config"]
    if source == "top-level":
        config.pop("kvcache_quant_mode")
    else:
        # The raw role delegates precision to its FPM deployment, even though
        # the unresolved search inputs contain a different precision.
        config["kvcache_quant_mode"] = "bfloat16"
        for role, estimator in config["forward_pass_estimators"].items():
            estimator["config"].pop("kvcache_quant_mode")
            if source == "external":
                config[f"{role}_timing_model"] = {"type": "external", "provider": "aic", "config": estimator["config"]}
        if source == "external":
            config.pop("forward_pass_estimators")

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                json.loads(json.dumps(candidate)),
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
                output_dir=str(tmp_path / "generated"),
            )
        )

    if runtime == "0.19.0":
        with pytest.raises(SweeperCandidateError, match="NVFP4 KV-cache deployment requires vLLM"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        roles = ("agg",) if mode == "agg" else ("prefill", "decode")
        for role in roles:
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "nvfp4"
        tokens = shlex.split(artifacts["run_0.sh"])
        assert tokens.count("--kv-cache-dtype") == len(roles)
        assert all(tokens[i + 1] == "nvfp4" for i, token in enumerate(tokens) if token == "--kv-cache-dtype")
        subprocess.run(["bash", "-n", str(tmp_path / "generated" / "run_0.sh")], check=True)


@pytest.mark.parametrize("key", ["kvcache_quant_mode", "kv_cache_dtype"])
def test_fpm_export_rejects_precision_override_conflicting_with_profile(key, tmp_path):
    candidate = _candidate_with_runtime_profile("agg", "my-vllm-patch-3", "0.25.1", resolved=True)
    identity = candidate["config"]["forward_pass_estimators"]["agg"]["config"]
    identity.pop("kvcache_quant_mode")
    identity[key] = "bfloat16"
    with pytest.raises(SweeperCandidateError, match="FPM profile identity conflict: kvcache_quant_mode"):
        from_sweeper_candidate(
            candidate,
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False),
            output_dir=str(tmp_path / "generated"),
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("runtime", ["0.19.0", "not-a-version", None])
def test_fpm_export_rejects_unsupported_or_unknown_observed_runtime(mode, runtime, tmp_path):
    label = "9.0.0" if runtime == "0.19.0" else "my-vllm-patch-3"
    candidate = _candidate_with_runtime_profile(mode, label, runtime, resolved=True)
    error = (
        "NVFP4 KV-cache deployment requires vLLM"
        if runtime == "0.19.0"
        else "could not establish the serving runtime version"
    )
    with pytest.raises(SweeperCandidateError, match=error):
        request = from_sweeper_candidate(
            candidate,
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False),
            output_dir=str(tmp_path / "generated"),
        )
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()


def test_disagg_fpm_export_requires_one_runtime_version(tmp_path):
    candidate = _candidate_with_runtime_profile("disagg", "my-vllm-patch-3", "0.25.1", resolved=False)
    candidate["config"]["fpm_profile"]["deployments"][1]["resources"]["runtime_memory"]["runtime_framework_version"] = (
        "0.26.0"
    )
    with pytest.raises(SweeperCandidateError, match="one serving runtime version for all roles"):
        from_sweeper_candidate(
            candidate,
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False),
            output_dir=str(tmp_path / "generated"),
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
def test_external_aic_role_settings_reach_launch_script(role, tmp_path):
    candidate = (_agg_candidate if role == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B",
        backend="sglang",
        backend_version="0.5.18",
        kvcache_quant_mode="bfloat16",
        attention_backend="fa3",
        adapters={},
    )
    evaluated = {"kvcache_quant_mode": "fp8", "attention_backend": "flashinfer"}
    candidate["config"][f"{role}_timing_model"] = {"type": "external", "provider": "aic", "config": evaluated}
    # A sparse estimator map is normal when only one role uses external timing.
    candidate["config"]["forward_pass_estimators"] = {
        other: {"config": evaluated} for other in ("prefill", "decode") if role != "agg" and other != role
    }
    request = from_sweeper_candidate(
        json.loads(json.dumps(candidate)),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path),
    )
    artifacts = generate_from_request(request)
    for active_role in request.topology.roles:
        cli = artifacts[f"cli_args_{active_role}"]
        assert _cli_flag_value(cli, "--kv-cache-dtype") == "fp8_e4m3"
        assert _cli_flag_value(cli, "--attention-backend") == "flashinfer"
    tokens = shlex.split(artifacts["run_0.sh"])
    for flag, expected in [("--kv-cache-dtype", "fp8_e4m3"), ("--attention-backend", "flashinfer")]:
        assert tokens.count(flag) == len(request.topology.roles)
        assert all(tokens[i + 1] == expected for i, token in enumerate(tokens) if token == flag)
    subprocess.run(["bash", "-n", str(tmp_path / "run_0.sh")], check=True)


@pytest.mark.parametrize("invalid", [None, "not-a-config", {}])
def test_external_aic_export_rejects_missing_or_invalid_config(invalid, tmp_path):
    candidate = _agg_candidate(agg_timing_model={"type": "external", "provider": "aic", "config": invalid})
    with pytest.raises(SweeperCandidateError, match=r"agg_timing_model\.config"):
        request = from_sweeper_candidate(
            candidate,
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False),
            output_dir=str(tmp_path / "generated"),
        )
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize(
    "prefill,decode",
    [("bfloat16", "fp8"), ("fp8", "bfloat16"), ("fp8", "fp8")],
)
def test_vllm_linear_fpm_export_checks_nixl_cache_dtype(prefill, decode, tmp_path):
    candidate = _candidate_with_runtime_profile("disagg", "linear-fpm", "0.31.0", resolved=True)
    config = candidate["config"]
    # Two GPUs, one TP1 worker per role, with synthetic linear-cache evidence.
    candidate["used_gpus"] = config["used_gpus"] = 2
    for role, dtype in [("prefill", prefill), ("decode", decode)]:
        config.update({f"{role}_tp": 1, f"{role}_moe_tp": 1, f"{role}_replicas": 1})
        resolved = config["forward_pass_estimators"][role]["config"]
        resolved.update(kvcache_quant_mode=dtype, tp=1, moe_tp_size=1)
        for deployment in resolved["fpm_profile"]["deployments"]:
            deployment.update(tp=1, moe_tp=1)
            deployment["kv_cache_dtype"] = prefill if deployment["worker_type"] == "prefill" else decode

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                json.loads(json.dumps(candidate)),
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
                output_dir=str(tmp_path / "generated"),
            )
        )

    if prefill != decode:
        with pytest.raises(
            SweeperCandidateError, match="vLLM NIXL disaggregated workers require matching KV-cache dtypes"
        ):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        tokens = shlex.split(artifacts["run_0.sh"])
        assert tokens.count("--kv-cache-dtype") == 2
        assert all(tokens[i + 1] == prefill for i, token in enumerate(tokens) if token == "--kv-cache-dtype")
        assert artifacts["run_0.sh"].count("NixlConnector") == 2
        subprocess.run(["bash", "-n", str(tmp_path / "generated" / "run_0.sh")], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["estimator", "external"])
@pytest.mark.parametrize("roots_key", ["systems_paths", "systems_path"])
def test_trtllm_deepseek_v4_export_uses_evaluated_system_roots(mode, source, roots_key, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk.perf_database import explicit_systems_paths, load_system_spec

    previous_roots = explicit_systems_paths()
    roots = tmp_path / "custom-systems"
    roots.mkdir()
    (roots / "custom_h200.yaml").write_text(
        yaml.safe_dump(load_system_spec("h200_sxm", systems_paths=[str(PACKAGED_SYSTEMS_DIR)]))
    )
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="deepseek-ai/DeepSeek-V4-Flash",
        backend="trtllm",
        backend_version="1.4.0rc2",
        hardware_sku="custom_h200",
        kvcache_quant_mode="fp8",
        agg_block_size=128,
        prefill_block_size=128,
        decode_block_size=128,
        # The unresolved roots cannot locate the custom SKU.
        systems_paths=["default"],
        adapters={},
    )
    active_roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    for role in active_roles:
        resolved = {
            "kvcache_quant_mode": "fp8",
            roots_key: [str(roots)] if roots_key == "systems_paths" else str(roots),
        }
        if source == "external":
            candidate["config"][f"{role}_timing_model"] = {"type": "external", "provider": "aic", "config": resolved}
        else:
            candidate["config"].setdefault("forward_pass_estimators", {})[role] = {"config": resolved}
    request = from_sweeper_candidate(
        json.loads(json.dumps(candidate)),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=True, architecture="DeepseekV4ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
    )
    artifacts = generate_from_request(request)
    for role in active_roles:
        engine = yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])
        assert engine["kv_cache_config"]["dtype"] == "fp8_ds_mla"
        assert engine["kv_cache_config"]["tokens_per_block"] == 128
    # No process-global systems-path mutation was needed to find SM90.
    assert explicit_systems_paths() == previous_roots


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("sm_version", [None, -1, "invalid", False])
def test_trtllm_deepseek_v4_export_rejects_unknown_gpu_generation(mode, sm_version, tmp_path):
    roots = tmp_path / "systems-on-sweep-host"
    if sm_version is not None:
        roots.mkdir()
        (roots / "h200_sxm.yaml").write_text(yaml.safe_dump({"gpu": {"sm_version": sm_version}}))
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="deepseek-ai/DeepSeek-V4-Flash",
        backend="trtllm",
        backend_version="1.4.0rc2",
        hardware_sku="h200_sxm",
        adapters={},
    )
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    candidate["config"]["forward_pass_estimators"] = {
        role: {"config": {"kvcache_quant_mode": "fp8", "systems_paths": [str(roots)]}} for role in roles
    }
    with pytest.raises(SweeperCandidateError, match="DeepSeek V4 FP8 KV-cache layout requires a known GPU SM version"):
        request = from_sweeper_candidate(
            json.loads(json.dumps(candidate)),
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=True, architecture="DeepseekV4ForCausalLM"),
            output_dir=str(tmp_path / "generated"),
        )
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()
