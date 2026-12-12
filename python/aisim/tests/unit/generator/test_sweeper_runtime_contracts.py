# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluated serving identities constrain the final deployment artifacts."""

import copy
import json
import subprocess

import pytest
import yaml
from jinja2 import Environment, StrictUndefined

from aisim.generator.api import generate_backend_artifacts, generate_from_request
from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate

from .test_engine_limit_preservation import _params
from .test_sweeper_kv_cache_dtype import _candidate_with_runtime_profile
from .test_sweeper_request import _agg_candidate, _cli_flag_value, _disagg_candidate, _slot_systems

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("provider", ["aic", "ais"])
@pytest.mark.parametrize("version_field", [{}, {"backend_version": None}, {"backend_version": "0.25.1"}])
@pytest.mark.usefixtures("raw_data_coordinates")
def test_sweeper_external_fallback_inherits_deployment_version(provider, version_field, tmp_path):
    import shutil
    from pathlib import Path

    from aisim.runner import canonical_performance_config
    from aisim_core.sdk import RustForwardPassPerfModel

    from ..sdk.test_fpm_forward import _median_pair_request

    settings, _, _ = _median_pair_request(tmp_path, "vllm", model_path="Qwen/Qwen3-0.6B", version="0.25.1")
    timing = settings.to_dict()
    root = Path(settings.systems_paths[0])
    parquet = Path(timing["estimator_config"]["fpm_interpolation"]["fpm_parquet_path"])
    pinned = root / "data/gb300/vllm/0.25.1"
    pinned.mkdir(parents=True)
    for path in parquet.parent.iterdir():
        shutil.move(path, pinned / path.name)
    (root / "data/gb300/vllm/0.31.0").mkdir()
    (root / "query_versions.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "defaults": {"vllm": {"current": "0.31.0", "previous": "0.25.1"}}})
    )
    timing.update(estimator_config={}, fallback_policy="allow")
    timing.pop("backend_version")
    timing.update(version_field)
    # Only the deployment-pinned directory contains synthetic timing rows.
    # Replay supplies this pin before asking the native constructor to select.
    canonical = canonical_performance_config({**timing, "backend_version": "0.25.1"}, worker_type="aggregated")
    model = RustForwardPassPerfModel.best_available(canonical)
    try:
        diagnostics = model.diagnostics()
        assert diagnostics["readiness"] == "ready"
        assert diagnostics["provenance"]["selected_estimation_mode"] == "fpm_interpolation"
        assert model.estimate_forward_pass_time_ms(
            [{"scheduled_requests": {"num_decode_requests": 1, "sum_decode_kv_tokens": 512}}]
        ) == pytest.approx(7.125)
    finally:
        model.close()
    candidate = _agg_candidate(
        model_name=settings.model,
        hardware_sku=settings.system,
        backend_version="0.25.1",
        moe_tp=2,
        agg_timing_model={"type": "external", "provider": provider, "config": timing},
        adapters={},
    )
    original = copy.deepcopy(candidate)
    request = from_sweeper_candidate(
        json.loads(json.dumps(candidate)),
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={"K8sConfig.k8s_image": "vllm/vllm-openai:v0.25.1"},
        output_dir=str(tmp_path / "generated"),
    )
    artifacts = generate_from_request(request)
    assert request.backend.generated_config_version == "0.25.1"
    assert "--tensor-parallel-size" in artifacts["cli_args_agg"]
    assert candidate == original


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("provider", ["aic", "ais"])
@pytest.mark.parametrize(
    "selection", [{"estimation_mode": "op_level"}, {"estimation_mode": "auto"}, {"forward_model": "op_level"}, {}]
)
def test_external_op_level_kv_inference_uses_replay_mode(mode, provider, selection, tmp_path):
    from aisim.runner import canonical_performance_config
    from aisim_core.sdk import RustForwardPassPerfModel

    roots = _slot_systems(tmp_path, current="0.5.23")
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B-FP8",
        backend="sglang",
        backend_version="0.5.23",
        hardware_sku="h200_sxm",
        moe_tp=2,
        adapters={},
    )
    identity = {
        "model": "Qwen/Qwen3-32B-FP8",
        "system": candidate["config"]["hardware_sku"],
        "backend": "sglang",
        "backend_version": "0.5.23",
        "systems_paths": [roots],
        "database_mode": "SOL",
        **selection,
    }
    _with_identity(candidate, "external", identity)
    for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
        candidate["config"][f"{role}_timing_model"]["provider"] = provider
        timing = candidate["config"][f"{role}_timing_model"]["config"]
        canonical = canonical_performance_config(timing, worker_type="aggregated" if role == "agg" else role)
        assert canonical["estimation_mode"] in {"op_level", "auto"}
        estimator = RustForwardPassPerfModel.best_available(canonical)
        try:
            assert estimator.diagnostics()["readiness"] == "ready"
            assert estimator.diagnostics()["provenance"]["selected_estimation_mode"] == "op_level"
        finally:
            estimator.close()
    original = copy.deepcopy(candidate)
    artifacts = generate_from_request(
        from_sweeper_candidate(
            json.loads(json.dumps(candidate)),
            workload={"isl": 1024, "osl": 128},
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            output_dir=str(tmp_path / "generated"),
        )
    )
    for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
        assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "fp8_e4m3"
    assert candidate == original


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["external", "estimator"])
@pytest.mark.parametrize("changed_identity", [{"model": "Qwen/Qwen3-32B-FP8"}, {"backend": "vllm"}])
def test_op_level_kv_inference_rejects_different_evaluated_identity(mode, source, changed_identity, tmp_path):
    candidate = _with_identity(
        (_agg_candidate if mode == "agg" else _disagg_candidate)(
            model_name="Qwen/Qwen3-32B", backend="sglang", backend_version="0.5.23", moe_tp=2, adapters={}
        ),
        source,
        {"estimation_mode": "op_level", **changed_identity},
    )
    expected = (
        "evaluated timing backend 'vllm' differs from deployment target 'sglang'"
        if "backend" in changed_identity
        else "evaluated op-level model .* differs from deployment target"
    )
    with pytest.raises(SweeperCandidateError, match=expected):
        generate_from_request(
            from_sweeper_candidate(
                candidate,
                workload={"isl": 1024, "osl": 128},
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("version", ["0.20.0rc1", "0.25.1"])
@pytest.mark.parametrize("system", ["h200_sxm", "gb200", "rtx_pro_6000_server"])
def test_vllm_nvfp4_checks_runtime_and_gpu_before_artifact_emission(mode, version, system, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B-FP8",
        backend="vllm",
        backend_version=version,
        hardware_sku=system,
        kvcache_quant_mode="nvfp4",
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

    if version == "0.20.0rc1" or system != "gb200":
        with pytest.raises(
            SweeperCandidateError, match="NVFP4 KV-cache deployment requires vLLM|vLLM NVFP4 KV requires SM10x"
        ):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "nvfp4"
        subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("explicit_kv", [None, "bfloat16"])
def test_op_level_inferred_kv_precision_reaches_worker(explicit_kv, tmp_path):
    from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

    roots = _slot_systems(tmp_path, current="0.5.23")
    estimator = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model="Qwen/Qwen3-32B-FP8",
            system="h200_sxm",
            backend="sglang",
            backend_version="0.5.23",
            worker_type="aggregated",
            tp=2,
            systems_paths=(roots,),
            database_mode="SOL",
            estimation_mode="auto",
            kvcache_quant_mode=explicit_kv,
        )
    )
    diagnostics = estimator.diagnostics()
    estimator.close()
    assert diagnostics["readiness"] == "ready"
    identity = diagnostics["provenance"]["config"]
    assert identity["kvcache_quant_mode"] == explicit_kv
    candidate = _with_identity(
        _agg_candidate(backend="sglang", backend_version="0.5.23", adapters={}), "estimator", identity
    )
    request = from_sweeper_candidate(
        json.loads(json.dumps(candidate)),
        workload={"isl": 1024, "osl": 128},
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    artifacts = generate_from_request(request)
    # Block-FP8 checkpoint inference prices one byte per KV element; the
    # explicit BF16 override prices two. SGLang's auto would choose BF16 here.
    expected = "fp8_e4m3" if explicit_kv is None else "bf16"
    assert _cli_flag_value(artifacts["cli_args_agg"], "--kv-cache-dtype") == expected
    subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("provider", ["aic", "ais"])
def test_external_fpm_omitted_moe_width_uses_replay_default(provider, tmp_path):
    from aisim_core.sdk.fpm_profile import load_fpm_profile

    candidate = _candidate_with_runtime_profile("agg", "profile-label", "0.29.0", resolved=False)
    config = candidate["config"]
    config["moe_tp"] = 2
    config.pop("kvcache_quant_mode")
    profile = config.pop("fpm_profile")
    evaluated = profile["deployments"][0]
    target = copy.deepcopy(evaluated)
    target["moe_tp"] = 2
    evaluated["kv_cache_dtype"] = "fp8"
    profile["deployments"].append(target)
    identity = {
        "model": config["model_name"],
        "system": config["hardware_sku"],
        "backend": config["backend"],
        "backend_version": "profile-label",
        "worker_type": "aggregated",
        "tp": config["tp"],
        "fpm_profile": profile,
    }
    # Replay defaults omitted pp/DP/CP to 1 and nullable MoE widths to
    # the selector's canonical 1, independently of the deployment target.
    selected = load_fpm_profile(profile).select(
        model=identity["model"],
        system=identity["system"],
        backend=identity["backend"],
        backend_version="profile-label",
        worker_type="aggregated",
        tp_size=identity["tp"],
        pp_size=1,
        attention_dp_size=1,
    )
    assert selected.kv_cache_dtype == "fp8"
    config["agg_timing_model"] = {"type": "external", "provider": provider, "config": identity}
    with pytest.raises(SweeperCandidateError, match="evaluated FPM identity.*deployment target"):
        generate_from_request(
            from_sweeper_candidate(
                candidate,
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("attention", ["flashmla", "trtllm_mla"])
@pytest.mark.parametrize("partial_facts", [False, True])
@pytest.mark.parametrize("source", ["op", "fpm"])
def test_vllm_kimi_k31_explicit_cache_layout_fails_before_emission(
    attention, partial_facts, source, kimi_k31_checkpoint, tmp_path
):
    candidate = _agg_candidate(
        model_name=kimi_k31_checkpoint,
        backend="vllm",
        backend_version="0.31.0",
        hardware_sku="gb300",
        kvcache_quant_mode="fp8",
        attention_backend=attention,
        adapters={},
    )
    if source == "fpm":
        profile = _candidate_with_runtime_profile("agg", "0.31.0", "0.31.0", resolved=False)["config"]["fpm_profile"]
        profile.update(model=kimi_k31_checkpoint, architecture="KimiK31ForConditionalGeneration", num_experts=384)
        row = profile["deployments"][0]
        row.update(system="gb300", moe_tp=2, kv_cache_dtype="fp8", attention_backend=attention)
        candidate["config"].update(fpm_profile=profile, moe_tp=2)
    with pytest.raises(SweeperCandidateError, match="Kimi K3.1.*--attention-config.*indexer_kv_dtype"):
        generate_from_request(
            from_sweeper_candidate(
                candidate,
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=True) if partial_facts else None,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("dynamo_version", ["1.0.0", None])
def test_sweeper_validates_resolved_default_template_version(dynamo_version, tmp_path):
    from dataclasses import replace

    from aisim.generator.request import BackendSpec

    request = from_sweeper_candidate(
        _agg_candidate(backend="sglang", backend_version="0.5.21", attention_backend="fa3", adapters={}),
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={"K8sConfig.k8s_image": "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.6.0"},
    )
    request = replace(request, backend=BackendSpec(name="sglang", dynamo_version=dynamo_version))
    output = tmp_path / "generated"
    if dynamo_version is not None:
        with pytest.raises(SweeperCandidateError, match="evaluated with 0.5.21 but templates request 0.5.9"):
            generate_from_request(request, output_dir=str(output))
        assert not output.exists()
    else:
        # No version intent must retain the evaluated templates, rather than
        # silently rendering the unversioned (older) base template.
        artifacts = generate_from_request(request, output_dir=str(output))
        assert _cli_flag_value(artifacts["cli_args_agg"], "--attention-backend") == "fa3"
        assert "--cuda-graph-bs-decode " in artifacts["cli_args_agg"]


@pytest.mark.parametrize("image_backend,release", [("vllm", "1.6.0"), ("sglang", "1.0.0"), ("sglang", "1.6.0")])
def test_slurm_pyxis_official_image_identity_is_validated(image_backend, release, tmp_path):
    image = f"nvcr.io#nvidia/ai-dynamo/{image_backend}-runtime:{release}"
    request = from_sweeper_candidate(
        _agg_candidate(backend="sglang", backend_version="0.5.21", adapters={}),
        workload={"isl": 1024, "osl": 128},
        deployment_target="slurm",
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={
            "SlurmConfig.container_image": image,
            "SlurmConfig.account": "test",
            "SlurmConfig.partition": "batch",
        },
        output_dir=str(tmp_path / "generated"),
    )
    if image_backend != "sglang" or release != "1.6.0":
        with pytest.raises(SweeperCandidateError, match="candidate requires sglang|serving image for Dynamo 1.0.0"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert image in artifacts["environment.sh"]
        assert "dynamo.sglang" in artifacts["deployment.json"]


def _with_identity(candidate, source, identity):
    roles = ("agg",) if candidate["config"]["deployment_mode"] == "agg" else ("prefill", "decode")
    for role in roles:
        if source == "external":
            prefix = "" if role == "agg" else f"{role}_"
            # External timing is parsed independently by Replay. Use complete
            # geometry when this fixture intends to price the candidate's row.
            geometry = {
                key: candidate["config"].get(f"{prefix}{field}", 1)
                for key, field in (
                    ("tp", "tp"),
                    ("pp", "pp"),
                    ("attention_dp", "attention_dp"),
                    ("moe_tp_size", "moe_tp"),
                    ("moe_ep_size", "moe_ep"),
                    ("cp_size", "cp"),
                )
                if key not in identity
                and {"tp": "tp_size", "pp": "pp_size", "attention_dp": "attention_dp_size"}.get(key) not in identity
            }
            candidate["config"][f"{role}_timing_model"] = {
                "type": "external",
                "provider": "aic",
                "config": {**geometry, **identity},
            }
        else:
            candidate["config"].setdefault("forward_pass_estimators", {})[role] = {"config": dict(identity)}
    return candidate


@pytest.mark.parametrize("versions", [("0.29.0", "0.29"), ("0.29.0", "0.29.0.0"), ("0.29.0", "0.30.0")])
def test_fpm_role_runtime_versions_use_release_equality(versions, tmp_path):
    from packaging.version import Version

    candidate = _candidate_with_runtime_profile("disagg", "profile-label", versions[0], resolved=False)
    candidate["config"]["fpm_profile"]["deployments"][1]["resources"]["runtime_memory"]["runtime_framework_version"] = (
        versions[1]
    )
    original = copy.deepcopy(candidate)

    def export():
        return from_sweeper_candidate(
            candidate,
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
            output_dir=str(tmp_path / "generated"),
        )

    if Version(versions[0]) != Version(versions[1]):
        with pytest.raises(SweeperCandidateError, match="one serving runtime version for all roles"):
            generate_from_request(export())
        assert not (tmp_path / "generated").exists()
    else:
        request = export()
        assert Version(request.backend.generated_config_version) == Version(versions[0])
        artifacts = generate_from_request(request)
        for role in ("prefill", "decode"):
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "nvfp4"
        subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)
    assert candidate == original


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("partial_facts", [False, True])
@pytest.mark.parametrize("system", ["h200_sxm", "gb200"])
def test_glm53flash_sglang_fp8_requires_representable_dsa_layout(mode, partial_facts, system, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="zai-org/GLM-5.3-Flash",
        backend="sglang",
        backend_version="0.5.22",
        hardware_sku=system,
        systems_paths=[_slot_systems(tmp_path, system=system, current="0.5.22")],
        kvcache_quant_mode="fp8",
        adapters={},
    )
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    for role in roles:
        prefix = "" if role == "agg" else f"{role}_"
        candidate["config"].update({f"{prefix}tp": 8, f"{prefix}moe_tp": 8, f"{role}_block_size": 64})
        candidate["config"]["replicas" if role == "agg" else f"{role}_replicas"] = 1
    candidate["used_gpus"] = candidate["config"]["used_gpus"] = 8 * len(roles)

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(
                    is_moe=True, architecture=None if partial_facts else "Glm5NextForConditionalGeneration"
                ),
                output_dir=str(tmp_path / "generated"),
            )
        )

    if system == "h200_sxm":
        with pytest.raises(SweeperCandidateError, match="GLM-5.3-Flash.*--dsa-prefill-backend.*--dsa-decode-backend"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in roles:
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "fp8_e4m3"
        subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["external", "estimator"])
@pytest.mark.parametrize("backend,version", [("sglang", "0.5.18"), ("vllm", "0.29.0"), ("trtllm", "1.4.0rc2")])
def test_timing_kv_cache_aliases_produce_identical_worker_arguments(mode, source, backend, version, tmp_path):
    outputs = []
    for key in ("kvcache_quant_mode", "kv_cache_dtype"):
        candidate = _with_identity(
            (_agg_candidate if mode == "agg" else _disagg_candidate)(
                model_name="Qwen/Qwen3-32B",
                backend=backend,
                backend_version=version,
                kvcache_quant_mode="bfloat16",
                adapters={},
            ),
            source,
            {key: "fp8"},
        )
        candidate = json.loads(json.dumps(candidate))
        original = copy.deepcopy(candidate)
        output_dir = tmp_path / key
        request = from_sweeper_candidate(
            candidate,
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
            output_dir=str(output_dir),
        )
        artifacts = generate_from_request(request)
        worker_args = {}
        for role, sizing in request.topology.roles.items():
            assert sizing.extra["kv_cache_dtype"] == "fp8"
            cli = artifacts[f"cli_args_{role}"]
            if backend == "trtllm":
                engine = artifacts[f"extra_engine_args_{role}.yaml"]
                assert yaml.safe_load(engine)["kv_cache_config"]["dtype"] == "fp8"
                worker_args[f"engine_{role}"] = engine
            else:
                expected = "fp8_e4m3" if backend == "sglang" else "fp8"
                assert _cli_flag_value(cli, "--kv-cache-dtype") == expected
            worker_args[role] = cli
        outputs.append(worker_args)
        assert candidate == original
        subprocess.run(["bash", "-n", str(output_dir / "run_0.sh")], check=True)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["external", "estimator"])
@pytest.mark.parametrize("slot,expected", [("current", "0.5.18"), ("previous", "0.5.2"), ("next", "0.5.18")])
@pytest.mark.parametrize("identity_version", ["literal", "slot", "omitted"])
@pytest.mark.parametrize("roots_key", ["systems_paths", "systems_path"])
def test_non_fpm_runtime_version_reaches_artifacts(mode, source, slot, expected, identity_version, roots_key, tmp_path):
    from aisim_core.sdk.perf_database import explicit_systems_paths

    previous_roots = explicit_systems_paths()
    roots = _slot_systems(tmp_path)
    identity = {"kvcache_quant_mode": "fp8", roots_key: [roots] if roots_key == "systems_paths" else roots}
    if identity_version != "omitted":
        identity["backend_version"] = expected if identity_version == "literal" else slot
    candidate = _with_identity(
        (_agg_candidate if mode == "agg" else _disagg_candidate)(
            model_name="Qwen/Qwen3-32B",
            backend="sglang",
            backend_version=slot,
            hardware_sku="h200_sxm",
            systems_paths=[str(tmp_path / "unresolved-roots")],
            adapters={},
        ),
        source,
        identity,
    )
    request = from_sweeper_candidate(
        json.loads(json.dumps(candidate)),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
    )
    assert request.backend.generated_config_version == expected
    artifacts = generate_from_request(request)
    for role in request.topology.roles:
        assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "fp8_e4m3"
        assert "--cuda-graph-bs " in artifacts[f"cli_args_{role}"]
        assert "--cuda-graph-bs-decode" not in artifacts[f"cli_args_{role}"]
    subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)
    assert explicit_systems_paths() == previous_roots


@pytest.mark.parametrize("source", ["external", "estimator"])
@pytest.mark.parametrize("slot", ["current", "previous"])
@pytest.mark.parametrize("dtype", ["bf16", "bfloat16"])
def test_non_fpm_old_serving_version_rejects_bf16_before_artifacts(source, slot, dtype, tmp_path):
    roots = _slot_systems(tmp_path, current="0.5.3.post2")
    candidate = _with_identity(
        _agg_candidate(model_name="Qwen/Qwen3-32B", backend="sglang", backend_version=slot),
        source,
        {"backend_version": slot, "systems_paths": [roots], "kvcache_quant_mode": dtype},
    )
    with pytest.raises(SweeperCandidateError, match="explicit BF16 KV-cache deployment requires SGLang >= 0.5.4.post3"):
        generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False),
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("source", ["external", "estimator"])
def test_non_fpm_literal_role_version_wins_over_unresolved_search_slot(source, tmp_path):
    candidate = _with_identity(
        _agg_candidate(backend="sglang", backend_version="previous"),
        source,
        {"backend_version": "0.5.18", "kvcache_quant_mode": "bfloat16", "systems_paths": [str(tmp_path)]},
    )
    request = from_sweeper_candidate(
        candidate,
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
    )
    artifacts = generate_from_request(request)
    assert request.backend.generated_config_version == "0.5.18"
    assert _cli_flag_value(artifacts["cli_args_agg"], "--kv-cache-dtype") == "bf16"


def test_non_fpm_unknown_role_version_retains_concrete_deployment_version(tmp_path):
    candidate = _with_identity(
        _agg_candidate(backend="sglang", backend_version="0.5.18"),
        "estimator",
        {"backend_version": "unknown", "kvcache_quant_mode": "fp8"},
    )
    request = from_sweeper_candidate(
        candidate,
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
    )
    artifacts = generate_from_request(request)
    assert request.backend.generated_config_version == "0.5.18"
    assert _cli_flag_value(artifacts["cli_args_agg"], "--kv-cache-dtype") == "fp8_e4m3"


def test_non_fpm_unresolvable_slot_fails_before_artifacts(tmp_path):
    candidate = _agg_candidate(backend="sglang", backend_version="previous", systems_paths=[str(tmp_path)])
    with pytest.raises(SweeperCandidateError, match="could not resolve the serving runtime version"):
        from_sweeper_candidate(candidate, workload={"isl": 1024, "osl": 128}, model_facts=ModelFacts(is_moe=False))


def test_non_fpm_disagg_export_rejects_different_evaluated_versions(tmp_path):
    candidate = _with_identity(
        _disagg_candidate(backend="sglang", backend_version="current", adapters={}),
        "external",
        {"backend_version": "0.5.18", "kvcache_quant_mode": "fp8"},
    )
    candidate["config"]["decode_timing_model"]["config"]["backend_version"] = "0.5.23"
    with pytest.raises(SweeperCandidateError, match="one serving runtime version for all roles"):
        from_sweeper_candidate(candidate, workload={"isl": 1024, "osl": 128}, model_facts=ModelFacts(is_moe=False))


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["fixed", "external", "estimator"])
@pytest.mark.parametrize("explicit_roots", [False, True])
def test_serving_version_systems_roots_precedence(mode, source, explicit_roots, tmp_path):
    roots = {}
    for name, version in [("global", "0.5.18"), ("role", "0.5.21"), ("evaluated", "0.5.23")]:
        parent = tmp_path / name
        parent.mkdir()
        roots[name] = _slot_systems(parent, system="gb200", current=version)
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B",
        backend="sglang",
        backend_version="current",
        hardware_sku="gb200",
        systems_paths=[roots["global"]],
        adapters={},
    )
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    for role in roles:
        candidate["config"][f"{role}_systems_paths"] = [roots["role"]]
    if source == "fixed":
        for role in roles:
            candidate["config"][f"{role}_timing_model"] = {"type": "fixed", "prefill_ms": 1, "decode_ms": 1}
    else:
        identity = {"kvcache_quant_mode": "fp8"}
        if explicit_roots:
            identity["systems_paths"] = [roots["evaluated"]]
        _with_identity(candidate, source, identity)
    request = from_sweeper_candidate(
        json.loads(json.dumps(candidate)),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
    )
    assert request.backend.generated_config_version == ("0.5.23" if source != "fixed" and explicit_roots else "0.5.21")
    artifacts = generate_from_request(request)
    for role in roles:
        assert "--cuda-graph-bs-decode " in artifacts[f"cli_args_{role}"]
        assert "--cuda-graph-bs " not in artifacts[f"cli_args_{role}"]
    subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("source", ["external", "estimator"])
@pytest.mark.parametrize("coordinate", ["model", "system", "tp", "moe_tp_size", "worker_type"])
@pytest.mark.parametrize("aliases", [False, True])
def test_fpm_export_rejects_timing_identity_different_from_target(source, coordinate, aliases, tmp_path):
    from aisim_core.sdk.fpm_profile import load_fpm_profile

    candidate = _candidate_with_runtime_profile("agg", "profile-label", "0.29.0", resolved=False)
    config = candidate["config"]
    config.pop("kvcache_quant_mode")
    profile = config["fpm_profile"]
    target = profile["deployments"][0]
    evaluated = copy.deepcopy(target)
    identity = {"fpm_profile": profile}
    field, value = {
        "model": ("model", "Qwen/Qwen3-8B"),
        "system": ("system", "h200_sxm"),
        "tp": ("tp", 4),
        "moe_tp_size": ("moe_tp", 2),
        "worker_type": ("worker_type", "decode"),
    }[coordinate]
    identity[coordinate] = value
    if coordinate == "model":
        profile["model"] = value
    else:
        evaluated[field] = value
        evaluated["kv_cache_dtype"] = "fp8"
        evaluated["resources"]["runtime_memory"]["runtime_framework_version"] = "0.19.0"
        profile["deployments"].append(evaluated)
    _with_identity(candidate, source, identity)
    # Independently select the timing row using the replay identity contract.
    selected = load_fpm_profile(profile).select(
        model=identity.get("model", config["model_name"]),
        system=identity.get("system", config["hardware_sku"]),
        backend=identity.get("backend", config["backend"]),
        backend_version="profile-label",
        tp_size=identity.get("tp", config["tp"]),
        pp_size=identity.get("pp", config["pp"]),
        attention_dp_size=identity.get("attention_dp", config["attention_dp"]),
        moe_tp_size=identity.get("moe_tp_size", config["moe_tp"]),
        moe_ep_size=identity.get("moe_ep_size", config["moe_ep"]),
        cp_size=identity.get("cp_size", 1),
        worker_type=identity.get("worker_type", "aggregated"),
    )
    if coordinate != "model":
        assert selected.kv_cache_dtype == "fp8"
        assert selected.resources.runtime_memory.runtime_framework_version == "0.19.0"
    if aliases:
        alias = {"model": "model_path", "tp": "tp_size", "pp": "pp_size", "attention_dp": "attention_dp_size"}.get(
            coordinate
        )
        if alias:
            identity[alias] = identity.pop(coordinate)
            _with_identity(candidate, source, identity)
    with pytest.raises(SweeperCandidateError, match="evaluated FPM identity.*deployment target"):
        generate_from_request(
            from_sweeper_candidate(
                json.loads(json.dumps(candidate)),
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("source", ["external", "estimator"])
@pytest.mark.parametrize("nullable_moe", [False, True])
@pytest.mark.parametrize("cp_size", [None, 1])
@pytest.mark.parametrize("aliases", [False, True])
def test_fpm_export_preserves_matching_complete_timing_identity(source, nullable_moe, cp_size, aliases, tmp_path):
    from aisim_core.sdk import ForwardPassPerfModelConfig

    candidate = _candidate_with_runtime_profile("agg", "profile-label", "0.29.0", resolved=False)
    config = candidate["config"]
    identity = ForwardPassPerfModelConfig(
        fpm_profile=config.pop("fpm_profile"),
        model=config["model_name"],
        system=config["hardware_sku"],
        backend=config["backend"],
        backend_version="profile-label",
        tp=config["tp"],
        pp=config["pp"],
        attention_dp=config["attention_dp"],
        moe_tp_size=None if nullable_moe else config["moe_tp"],
        moe_ep_size=None if nullable_moe else config["moe_ep"],
        worker_type="aggregated",
        **({} if cp_size is None else {"cp_size": cp_size}),
    ).to_dict(resolve_systems_paths=False)
    assert identity["cp_size"] == cp_size
    if aliases:
        for canonical, alias in (
            ("model", "model_path"),
            ("tp", "tp_size"),
            ("pp", "pp_size"),
            ("attention_dp", "attention_dp_size"),
        ):
            identity[alias] = identity.pop(canonical)
    config["backend_version"] = "0.19.0"
    _with_identity(candidate, source, identity)
    request = from_sweeper_candidate(
        json.loads(json.dumps(candidate)),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
    )
    artifacts = generate_from_request(request)
    assert request.backend.generated_config_version == "0.29.0"
    assert _cli_flag_value(artifacts["cli_args_agg"], "--kv-cache-dtype") == "nvfp4"
    subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.fixture
def kimi_k31_checkpoint(tmp_path):
    from aisim_core.sdk.utils import get_model_config_from_model_path

    # Synthetic extension of the bundled K3 config, with no Hub dependency.
    raw = copy.deepcopy(get_model_config_from_model_path("moonshotai/Kimi-K3")["raw_config"])
    raw["architectures"] = ["KimiK31ForConditionalGeneration"]
    raw["model_type"] = "kimi_k31"
    raw["text_config"]["dsa_config"] = {
        "dsa_layers": list(raw["text_config"]["linear_attn_config"]["full_attn_layers"]),
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_num_heads": 32,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    }
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(raw))
    return str(checkpoint)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("partial_facts", [False, True])
def test_kimi_k31_analytical_bf16_is_rejected_before_artifacts(mode, partial_facts, kimi_k31_checkpoint, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=kimi_k31_checkpoint,
        backend="sglang",
        backend_version="0.5.21",
        hardware_sku="gb300",
        kvcache_quant_mode="bfloat16",
        adapters={},
    )
    if mode == "agg":
        candidate["config"]["moe_tp"] = candidate["config"]["tp"]
    with pytest.raises(SweeperCandidateError, match="Kimi K3.1.*requires FP8 KV"):
        generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(
                    is_moe=True, architecture=None if partial_facts else "KimiK31ForConditionalGeneration"
                ),
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize(
    "prefill,decode",
    [
        ("flashmla", "trtllm_mla"),
        ("trtllm_mla", "flashmla"),
        ("flashmla", "flashmla"),
        ("trtllm_mla", "trtllm_mla"),
        (None, "flashmla"),
    ],
)
@pytest.mark.parametrize("partial_facts", [False, True])
def test_kimi_k31_disagg_requires_matching_physical_cache_layout(
    prefill, decode, partial_facts, kimi_k31_checkpoint, tmp_path
):
    candidate = _with_identity(
        _disagg_candidate(
            model_name=kimi_k31_checkpoint,
            backend="sglang",
            backend_version="0.5.21",
            hardware_sku="gb300",
            adapters={},
        ),
        "external",
        {"kvcache_quant_mode": "fp8"},
    )
    for role, attention_backend in [("prefill", prefill), ("decode", decode)]:
        candidate["config"][f"{role}_timing_model"]["config"]["attention_backend"] = attention_backend

    def export():
        request = from_sweeper_candidate(
            candidate,
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(
                is_moe=True,
                architecture=None if partial_facts else "KimiK31ForConditionalGeneration",
                prefix=128,
            ),
            output_dir=str(tmp_path / "generated"),
        )
        assert request.model_facts.architecture == "KimiK31ForConditionalGeneration"
        assert request.model_facts.prefix == 128
        return generate_from_request(request)

    # Even matching logical lanes are unsafe when rendered through the global
    # selector: K3.1's DSA selectors, not --attention-backend, choose KV layout.
    with pytest.raises(SweeperCandidateError, match="Kimi K3.1.*--dsa-prefill-backend.*--dsa-decode-backend"):
        export()
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("architecture", [None, "KimiK31ForConditionalGeneration"])
@pytest.mark.parametrize("attention", [None, "auto", "default", "unknown"])
def test_sglang_disagg_identical_defaults_export_without_checkpoint(architecture, attention, monkeypatch, tmp_path):
    def unexpected_lookup(*args, **kwargs):
        pytest.fail("identical default layouts must not require checkpoint lookup")

    monkeypatch.setattr("aisim.generator.request.sweeper._resolve_model_facts", unexpected_lookup)
    checkpoint = tmp_path / "serving-host-only" / "checkpoint"
    candidate = _disagg_candidate(
        model_name=str(checkpoint),
        backend="sglang",
        backend_version="1.0.0",
        hardware_sku="gb300",
        kvcache_quant_mode="fp8",
        attention_backend=attention,
        adapters={},
    )
    facts = ModelFacts(is_moe=True, architecture=architecture, prefix=128)
    request = from_sweeper_candidate(
        candidate,
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=facts,
        output_dir=str(tmp_path / "generated"),
    )
    assert request.model_facts == facts
    artifacts = generate_from_request(request)
    for role in ("prefill", "decode"):
        cli = artifacts[f"cli_args_{role}"]
        assert _cli_flag_value(cli, "--kv-cache-dtype") == "fp8_e4m3"
        assert _cli_flag_value(cli, "--disaggregation-transfer-backend") == "nixl"
        assert "--attention-backend" not in cli
        assert "--dsa-prefill-backend" not in cli
        assert "--dsa-decode-backend" not in cli
    assert not checkpoint.exists()
    subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["external", "estimator"])
@pytest.mark.parametrize("canonical", ["omitted", None, "NVFP4"])
def test_nvfp4_dsa_gemm_aliases_produce_identical_worker_arguments(mode, source, canonical, tmp_path):
    outputs = []
    checkpoint = tmp_path / "serving-host-only" / "checkpoint"
    for key in ("gemm_quant_mode", "gemm_dtype"):
        identity = {key: "nvfp4"}
        if key == "gemm_dtype" and canonical != "omitted":
            identity["gemm_quant_mode"] = canonical
        candidate = _with_identity(
            (_agg_candidate if mode == "agg" else _disagg_candidate)(
                model_name=str(checkpoint),
                backend="vllm",
                backend_version="0.29.0",
                adapters={},
                **({"tp": 8, "moe_tp": 8, "replicas": 1} if mode == "agg" else {}),
            ),
            source,
            identity,
        )
        original = copy.deepcopy(candidate)
        output_dir = tmp_path / key
        request = from_sweeper_candidate(
            candidate,
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=True, architecture="DeepseekV32ForCausalLM"),
            output_dir=str(output_dir),
        )
        artifacts = generate_from_request(request)
        workers = {role: artifacts[f"cli_args_{role}"] for role in request.topology.roles}
        for cli in workers.values():
            assert _cli_flag_value(cli, "--kv-cache-dtype") == "fp8"
        outputs.append(workers)
        assert candidate == original
        subprocess.run(["bash", "-n", str(output_dir / "run_0.sh")], check=True)
    assert outputs[0] == outputs[1]
    assert not checkpoint.exists()


@pytest.mark.parametrize("source", ["external", "estimator"])
def test_conflicting_gemm_aliases_rejected_before_artifacts(source, tmp_path):
    candidate = _with_identity(
        _agg_candidate(backend="vllm", backend_version="0.29.0"),
        source,
        {"gemm_dtype": "nvfp4", "gemm_quant_mode": "bfloat16"},
    )
    with pytest.raises(SweeperCandidateError, match="conflicting timing aliases gemm_quant_mode and gemm_dtype"):
        generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=True, architecture="DeepseekV32ForCausalLM"),
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("architecture", ["DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"])
def test_sm120_dsa_fp8_export_rejected_before_artifacts(mode, architecture, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="deepseek-ai/DeepSeek-V3.2" if architecture == "DeepseekV32ForCausalLM" else "zai-org/GLM-5",
        backend="trtllm",
        backend_version="1.4.0rc2",
        hardware_sku="rtx_pro_6000_server",
        systems_paths=[str(PACKAGED_SYSTEMS_DIR)],
        kvcache_quant_mode="fp8",
        adapters={},
    )
    with pytest.raises(SweeperCandidateError, match="SM120 requires the packed fp8_ds_mla layout"):
        generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=True, architecture=architecture),
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("version", ["0.20.0", "1.0.0rc2", "1.0.0rc3", "1.0.0rc4"])
def test_trtllm_explicit_kv_requires_a_template_that_emits_precision(mode, version, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B", backend="trtllm", backend_version=version, kvcache_quant_mode="fp8", adapters={}
    )

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
                output_dir=str(tmp_path / "generated"),
            )
        )

    if version in {"0.20.0", "1.0.0rc2", "1.0.0rc3"}:
        with pytest.raises(SweeperCandidateError, match="explicit KV-cache precision.*TRT-LLM.*1.0.0rc4"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            engine = yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])
            assert engine["kv_cache_config"]["dtype"] == "fp8"
        subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_trtllm_bf16_export_does_not_require_serving_checkpoint(mode, tmp_path):
    checkpoint = tmp_path / "serving-host-only" / "checkpoint"
    assert not checkpoint.exists()
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=str(checkpoint),
        backend="trtllm",
        backend_version="1.4.0rc2",
        hardware_sku="h200_sxm",
        kvcache_quant_mode="bfloat16",
        adapters={},
    )
    facts = ModelFacts(is_moe=False)
    request = from_sweeper_candidate(
        candidate,
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=facts,
        output_dir=str(tmp_path / "generated"),
    )
    assert request.model_facts == facts
    artifacts = generate_from_request(request)
    for role in request.topology.roles:
        assert request.topology.roles[role].extra["kv_cache_dtype"] == "bfloat16"
        engine = yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])
        # trtllm.rule maps BF16 to auto: TRT-LLM rejects the literal spelling.
        assert engine["kv_cache_config"]["dtype"] == "auto"
    subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_hopper_deepseek_v4_export_uses_environment_systems_root(mode, monkeypatch, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    roots = tmp_path / "environment-systems"
    roots.mkdir()
    (roots / "h200_sxm.yaml").write_bytes((PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml").read_bytes())
    # Isolate the environment root from process overrides and the default dataset.
    default_roots = tmp_path / "default-systems"
    default_roots.mkdir()
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.setattr(perf_database, "_default_systems_path", lambda: str(default_roots))
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(roots))
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="deepseek-ai/DeepSeek-V4-Flash",
        backend="trtllm",
        backend_version="1.4.0rc2",
        hardware_sku="h200_sxm",
        kvcache_quant_mode="fp8",
        adapters={},
    )
    for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
        candidate["config"][f"{role}_block_size"] = 128
    request = from_sweeper_candidate(
        candidate,
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=True, architecture="DeepseekV4ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
    )
    artifacts = generate_from_request(request)
    for role in request.topology.roles:
        engine = yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])
        assert engine["kv_cache_config"]["dtype"] == "fp8_ds_mla"
        assert engine["kv_cache_config"]["tokens_per_block"] == 128
    subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("facts", [None, ModelFacts(is_moe=True, nextn=1, prefix=128)])
def test_partial_facts_preserve_hopper_deepseek_v4_cache_layout(mode, facts, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="deepseek-ai/DeepSeek-V4-Flash",
        backend="trtllm",
        backend_version="1.4.0rc2",
        hardware_sku="h200_sxm",
        kvcache_quant_mode="fp8",
        systems_paths=[str(PACKAGED_SYSTEMS_DIR)],
        adapters={},
    )
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    for role in roles:
        candidate["config"][f"{role}_block_size"] = 128
    request = from_sweeper_candidate(
        candidate,
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=facts,
        output_dir=str(tmp_path / "generated"),
    )
    assert request.model_facts.architecture == "DeepseekV4ForCausalLM"
    if facts is not None:
        assert (request.model_facts.is_moe, request.model_facts.nextn, request.model_facts.prefix) == (True, 1, 128)
    artifacts = generate_from_request(request)
    for role in roles:
        engine = yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])
        assert engine["kv_cache_config"]["dtype"] == "fp8_ds_mla"
        assert engine["kv_cache_config"]["tokens_per_block"] == 128
    subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("block_size", [128, 256])
@pytest.mark.parametrize("partial_facts", [False, True])
def test_sm120_deepseek_v4_export_rejected_before_artifacts(mode, block_size, partial_facts, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="deepseek-ai/DeepSeek-V4-Flash",
        backend="trtllm",
        backend_version="1.4.0rc2",
        hardware_sku="rtx_pro_6000_server",
        kvcache_quant_mode="fp8",
        systems_paths=[str(PACKAGED_SYSTEMS_DIR)],
        adapters={},
    )
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    for role in roles:
        candidate["config"][f"{role}_block_size"] = block_size
    with pytest.raises(
        SweeperCandidateError, match="SM120 requires the packed fp8_ds_mla layout and qualified block geometry"
    ):
        generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=True, architecture=None if partial_facts else "DeepseekV4ForCausalLM"),
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("prefill,decode", [("fp8", "auto"), ("auto", "fp8"), ("fp8", "fp8")])
def test_sflow_only_advertises_cache_dtype_controls_used_by_workers(prefill, decode):
    params = _params(preserve=True)
    params["params"]["prefill"]["kv_cache_dtype"] = prefill
    params["params"]["decode"]["kv_cache_dtype"] = decode
    artifacts = generate_backend_artifacts(params, "sglang", backend_version="0.5.18")
    sflow = yaml.safe_load(artifacts["sflow.yaml"])
    variables = {name: spec["value"] for name, spec in sflow["variables"].items()}
    assert ("KV_CACHE_DTYPE" in variables) == (prefill == decode)
    for role, prefix in [("prefill", "CTX"), ("decode", "GEN")]:
        variable = "KV_CACHE_DTYPE" if prefill == decode else f"{prefix}_KV_CACHE_DTYPE"
        task = next(task for task in sflow["workflow"]["tasks"] if task["name"] == f"{role}_server")
        script = "\n".join(task["script"])
        assert "${{ variables." + variable + " }}" in script
        env = Environment(
            variable_start_string="${{", variable_end_string="}}", undefined=StrictUndefined, autoescape=True
        )
        expanded = env.from_string(script).render(
            variables={**variables, variable: "bf16"},
            artifacts={"LOCAL_MODEL_PATH": {"path": "/model"}},
        )
        assert _cli_flag_value(expanded, "--kv-cache-dtype") == "bf16"


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("block_size", [64, 128, 256, None])
def test_deepseek_v4_fp8_block_geometry_is_preserved_or_rejected(mode, block_size, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="deepseek-ai/DeepSeek-V4-Flash",
        backend="trtllm",
        backend_version="1.4.0rc2",
        hardware_sku="h200_sxm",
        kvcache_quant_mode="fp8",
        adapters={},
    )
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    for role in roles:
        candidate["config"][f"{role}_block_size"] = block_size
    original = copy.deepcopy(candidate)

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=True, architecture="DeepseekV4ForCausalLM"),
                output_dir=str(tmp_path / "generated"),
            )
        )

    if block_size == 64:
        with pytest.raises(SweeperCandidateError, match="DeepSeek V4 FP8 requires a block size of 128 or 256"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in roles:
            cache = yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])["kv_cache_config"]
            assert cache["dtype"] == "fp8_ds_mla"
            assert cache.get("tokens_per_block") == block_size
    assert candidate == original


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("system", ["h200_sxm", "gb200", "rtx_pro_6000_server"])
def test_sglang_nvfp4_checks_gpu_before_artifact_emission(mode, system, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B-FP8",
        backend="sglang",
        backend_version="0.5.22",
        hardware_sku=system,
        kvcache_quant_mode="nvfp4",
        adapters={},
        attention_backend="triton",
    )

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
                output_dir=str(tmp_path / "generated"),
            )
        )

    if system == "h200_sxm":
        with pytest.raises(SweeperCandidateError, match="SGLang NVFP4 KV requires SM10x or SM12x; got SM90"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "nvfp4"


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["external", "estimator"])
@pytest.mark.parametrize("target_dcp,timing_dcp", [(1, None), (1, 1), (1, 2), (2, 1), (2, 2), (2, None)])
def test_fpm_export_requires_representable_decode_cp(mode, source, target_dcp, timing_dcp, tmp_path):
    candidate = _candidate_with_runtime_profile(mode, "profile-label", "0.29.0", resolved=False)
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    for role in roles:
        candidate["config"]["dcp" if role == "agg" else f"{role}_dcp"] = target_dcp
    _with_identity(candidate, source, {"fpm_profile": candidate["config"]["fpm_profile"], "dcp": timing_dcp})

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
                output_dir=str(tmp_path / "generated"),
            )
        )

    if target_dcp > 1 or timing_dcp == 2:
        with pytest.raises(SweeperCandidateError, match="FPM.*dcp"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in roles:
            assert "--decode-context-parallel-size" not in artifacts[f"cli_args_{role}"]


@pytest.mark.parametrize("architecture", [None, "Qwen3ForCausalLM", "Glm5NextForConditionalGeneration"])
def test_sglang_hopper_fp8_offline_export_requires_architecture(architecture, monkeypatch, tmp_path):
    from aisim_core.sdk import hf_model_files

    monkeypatch.setattr(hf_model_files, "make_transport", lambda: pytest.fail("must remain offline"))
    candidate = _agg_candidate(
        model_name=str(tmp_path / "serving-host-only"),
        backend="sglang",
        backend_version="0.5.22",
        kvcache_quant_mode="fp8",
        adapters={},
    )

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture=architecture),
                output_dir=str(tmp_path / "generated"),
            )
        )

    if architecture == "Qwen3ForCausalLM":
        assert _cli_flag_value(export()["cli_args_agg"], "--kv-cache-dtype") == "fp8_e4m3"
    else:
        with pytest.raises(SweeperCandidateError, match="pass model_facts explicitly|GLM-5.3-Flash"):
            export()
        assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("source", ["typed", "override", "image"])
@pytest.mark.parametrize("version", ["0.5.18", "0.5.21", "0.5.21.0"])
def test_sweeper_rejects_known_image_mismatch_after_request_edit(source, version, tmp_path):
    from dataclasses import replace

    candidate = _agg_candidate(
        backend="sglang",
        backend_version="current",
        adapters={},
        systems_paths=[_slot_systems(tmp_path, current=version)],
    )
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
    )
    if source == "typed":
        request = replace(request, backend=replace(request.backend, dynamo_version="1.6.0"))
    else:
        key, value = (
            ("generator_dynamo_version", "1.6.0")
            if source == "override"
            else ("K8sConfig.k8s_image", "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.6.0")
        )
        request = replace(request, overrides=replace(request.overrides, raw={**request.overrides.raw, key: value}))
    if version == "0.5.18":
        with pytest.raises(SweeperCandidateError, match="serving image for Dynamo 1.6.0.*evaluated with 0.5.18"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert "--cuda-graph-bs-decode " in artifacts["cli_args_agg"]
        assert "sglang-runtime:1.6.0" in artifacts["k8s_deploy.yaml"]


def test_sweeper_custom_image_retains_evaluated_templates(tmp_path):
    from dataclasses import replace

    request = from_sweeper_candidate(
        _agg_candidate(backend="sglang", backend_version="0.5.18", adapters={}),
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
        generator_overrides={"K8sConfig.k8s_image": "registry/custom:sgl018"},
    )
    request = replace(request, backend=replace(request.backend, dynamo_version="1.6.0"))
    artifacts = generate_from_request(request)
    assert "--cuda-graph-bs " in artifacts["cli_args_agg"]
    assert "registry/custom:sgl018" in artifacts["k8s_deploy.yaml"]


@pytest.mark.parametrize("override", ["template", "sflow"])
@pytest.mark.parametrize("trace", [False, True])
def test_sweeper_checks_final_template_and_separate_sflow_image(override, trace, tmp_path):
    from dataclasses import replace

    request = from_sweeper_candidate(
        _agg_candidate(backend="sglang", backend_version="0.5.21" if override == "template" else "0.5.18", adapters={}),
        workload={"source_type": "trace", "trace_path": "/synthetic/trace.jsonl"}
        if trace
        else {"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
    )
    if override == "template":
        request = replace(
            request, backend=replace(request.backend, dynamo_version="1.6.0", generated_config_version="0.5.18")
        )
    else:
        request = replace(
            request,
            overrides=replace(
                request.overrides,
                raw={
                    **request.overrides.raw,
                    "K8sConfig.k8s_image": "custom:test",
                    "SflowConfig.dynamo_image": "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.6.0",
                },
            ),
        )
    error = (
        "evaluated with 0.5.21 but templates request 0.5.18"
        if override == "template"
        else "serving image for Dynamo 1.6.0"
    )
    with pytest.raises(SweeperCandidateError, match=error):
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("backend,version", [("vllm", "0.29.0"), ("trtllm", "1.3.0rc21")])
@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["external", "estimator"])
def test_bf16_aliases_render_identical_worker_settings(backend, version, mode, source, tmp_path):
    outputs = []
    for spelling in ("bf16", "bfloat16"):
        candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
            model_name="Qwen/Qwen3-32B", backend=backend, backend_version=version, adapters={}
        )
        _with_identity(candidate, source, {"kvcache_quant_mode": spelling})
        if mode == "disagg":
            # Mixed aliases must pass the same transfer checks as a uniform pair.
            identity = (
                candidate["config"]["decode_timing_model"]["config"]
                if source == "external"
                else candidate["config"]["forward_pass_estimators"]["decode"]["config"]
            )
            identity["kvcache_quant_mode"] = "bfloat16"
        request = from_sweeper_candidate(
            candidate,
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            output_dir=str(tmp_path / spelling),
        )
        artifacts = generate_from_request(request)
        roles = ("agg",) if mode == "agg" else ("prefill", "decode")
        for role in roles:
            assert request.topology.roles[role].extra["kv_cache_dtype"] == "bfloat16"
            if backend == "trtllm":
                assert yaml.safe_load(artifacts[f"extra_engine_args_{role}.yaml"])["kv_cache_config"]["dtype"] == "auto"
            else:
                assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "bfloat16"
        outputs.append(artifacts)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["external", "estimator"])
def test_runtime_slot_uses_evaluated_timing_system(mode, source, tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    root = tmp_path / "systems"
    root.mkdir()
    for system in ("h200_sxm", "a100_sxm"):
        spec = yaml.safe_load((PACKAGED_SYSTEMS_DIR / f"{system}.yaml").read_text())
        (root / f"{system}.yaml").write_text(yaml.safe_dump(spec))
        # Slot aliases apply only to systems with backend version directories.
        version = "0.5.18" if system == "a100_sxm" else "0.5.21"
        (root / spec["data_dir"] / "sglang" / version).mkdir(parents=True, exist_ok=True)
    (root / "query_versions.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "defaults": {"sglang": {"current": "0.5.21", "previous": None}},
                "overrides": {"a100_sxm": {"sglang": {"current": "0.5.18", "previous": None}}},
            }
        )
    )
    candidate = _with_identity(
        (_agg_candidate if mode == "agg" else _disagg_candidate)(
            backend="sglang", backend_version="current", hardware_sku="h200_sxm", moe_tp=2, adapters={}
        ),
        source,
        {"system": "a100_sxm", "backend_version": "current", "systems_paths": [str(root)]},
    )
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={"K8sConfig.k8s_image": "serving:sglang-0.5.18"},
        output_dir=str(tmp_path / "generated"),
    )
    assert request.backend.generated_config_version == "0.5.18"
    artifacts = generate_from_request(request)
    for role in request.topology.roles:
        assert "--cuda-graph-bs " in artifacts[f"cli_args_{role}"]
        assert "--cuda-graph-bs-decode" not in artifacts[f"cli_args_{role}"]


@pytest.mark.parametrize("target", ["dynamo-j2", "dynamo-python", "llm-d-helm", "llm-d-kustomize", "slurm"])
@pytest.mark.parametrize("image_backend", ["vllm", "sglang", "tensorrtllm"])
def test_effective_official_image_backend_must_match_candidate(target, image_backend, tmp_path):
    backend = "vllm" if target == "llm-d-kustomize" else "sglang"
    version = "0.31.0" if backend == "vllm" else "0.5.21"
    image = f"nvcr.io/nvidia/ai-dynamo/{image_backend}-runtime:1.6.0"
    key = (
        "SlurmConfig.container_image"
        if target == "slurm"
        else f"LlmdConfig.{backend}_image"
        if target.startswith("llm-d")
        else "K8sConfig.k8s_image"
    )
    request = from_sweeper_candidate(
        _agg_candidate(backend=backend, backend_version=version, adapters={}),
        workload={"isl": 1024, "osl": 128},
        deployment_target=target,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={
            "K8sConfig.k8s_image": "serving:test",
            "SlurmConfig.account": "test",
            "SlurmConfig.partition": "batch",
            key: image,
        },
        output_dir=str(tmp_path / "generated"),
    )
    if image_backend != backend:
        with pytest.raises(SweeperCandidateError, match=f"candidate requires {backend}"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    elif target == "dynamo-python":
        # Dynamo itself is an optional downstream dependency. The other targets
        # exercise actual emission; this one checks the effective image boundary.
        from aisim.generator.request import to_legacy_params
        from aisim.generator.request.sweeper import _validate_sweeper_deployment

        _validate_sweeper_deployment(request, to_legacy_params(request))
    else:
        artifacts = generate_from_request(request)
        assert any(image in content for content in artifacts.values())


@pytest.mark.parametrize("target", ["llm-d-helm", "llm-d-kustomize"])
def test_llmd_checks_its_image_and_separate_sflow_image(target, tmp_path):
    from dataclasses import replace

    backend = "vllm" if target == "llm-d-kustomize" else "sglang"
    version = "0.31.0" if backend == "vllm" else "0.5.21"
    request = from_sweeper_candidate(
        _agg_candidate(backend=backend, backend_version=version, adapters={}),
        workload={"isl": 1024, "osl": 128},
        deployment_target=target,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={
            "K8sConfig.k8s_image": "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.0",
            f"LlmdConfig.{backend}_image": f"nvcr.io/nvidia/ai-dynamo/{backend}-runtime:1.6.0",
            "SflowConfig.dynamo_image": "custom:sglang-0.5.21",
        },
        output_dir=str(tmp_path / "generated"),
    )
    artifacts = generate_from_request(request)
    assert any(f"{backend}-runtime:1.6.0" in content for content in artifacts.values())
    bad = replace(
        request,
        overrides=replace(
            request.overrides,
            raw={
                **request.overrides.raw,
                "K8sConfig.k8s_image": "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.6.0",
                f"LlmdConfig.{backend}_image": f"nvcr.io/nvidia/ai-dynamo/{backend}-runtime:1.3.0",
            },
        ),
    )
    output = tmp_path / "rejected"
    with pytest.raises(SweeperCandidateError, match="serving image for Dynamo 1.3.0"):
        generate_from_request(bad, output_dir=str(output))
    assert not output.exists()


@pytest.mark.parametrize(
    "target,backend,version",
    [
        ("dynamo-j2", "vllm", "0.24.0"),
        ("dynamo-j2", "sglang", "0.5.21"),
        ("fpm", "vllm", "0.24.0"),
    ],
)
def test_default_official_image_is_validated(target, backend, version, tmp_path):
    request = from_sweeper_candidate(
        _agg_candidate(backend=backend, backend_version=version, replicas=1, used_gpus=2, adapters={}),
        workload={"isl": 1024, "osl": 128},
        deployment_target=target,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        output_dir=str(tmp_path / "generated"),
    )
    if target == "fpm":
        request.topology.roles["agg"].extra["extra_cli_args"] = ["--benchmark-mode", "agg"]
    if backend == "sglang":
        with pytest.raises(SweeperCandidateError, match="serving image for Dynamo 1.3.0"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert any("vllm-runtime:1.3.0" in content for content in artifacts.values())


@pytest.mark.parametrize("target", ["dynamo-j2", "llm-d-helm", "slurm"])
def test_custom_image_cannot_override_evaluated_template_version(target, tmp_path):
    from dataclasses import replace

    key = (
        "SlurmConfig.container_image"
        if target == "slurm"
        else "LlmdConfig.sglang_image"
        if target == "llm-d-helm"
        else "K8sConfig.k8s_image"
    )
    request = from_sweeper_candidate(
        _agg_candidate(backend="sglang", backend_version="0.5.21", attention_backend="fa3", adapters={}),
        workload={"isl": 1024, "osl": 128},
        deployment_target=target,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={
            "K8sConfig.k8s_image": "custom:sglang-0.5.21",
            "SlurmConfig.account": "test",
            "SlurmConfig.partition": "batch",
            key: "custom:sglang-0.5.21",
        },
        output_dir=str(tmp_path / "generated"),
    )
    artifacts = generate_from_request(request)
    if target == "slurm":
        launch = json.loads(artifacts["deployment.json"])["workers"][0]["argv"]
        assert launch[launch.index("--attention-backend") + 1] == "fa3"
    else:
        assert _cli_flag_value(artifacts["cli_args_agg"], "--attention-backend") == "fa3"
    bad = replace(request, backend=replace(request.backend, generated_config_version="0.5.9"))
    output = tmp_path / "rejected"
    with pytest.raises(SweeperCandidateError, match="evaluated with 0.5.21 but templates request 0.5.9"):
        generate_from_request(bad, output_dir=str(output))
    assert not output.exists()


@pytest.mark.parametrize("source", ["typed", "override", "both"])
@pytest.mark.parametrize("image", [None, "serving:vllm-0.24.0", "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.0"])
def test_fpm_dynamo_provenance_does_not_change_effective_artifacts(source, image, tmp_path):
    from dataclasses import replace

    raw = {} if image is None else {"K8sConfig.k8s_image": image}
    request = from_sweeper_candidate(
        _agg_candidate(backend="vllm", backend_version="0.24.0", replicas=1, used_gpus=2, adapters={}),
        workload={"isl": 1024, "osl": 128},
        deployment_target="fpm",
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides=raw,
        output_dir=str(tmp_path / "generated"),
    )
    request.topology.roles["agg"].extra["extra_cli_args"] = ["--benchmark-mode", "agg"]
    if image and image.endswith(":1.6.0"):
        with pytest.raises(SweeperCandidateError, match="serving image for Dynamo 1.6.0"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
        return
    original = copy.deepcopy(request)
    expected = generate_from_request(request)
    if source in {"typed", "both"}:
        request = replace(request, backend=replace(request.backend, dynamo_version="1.6.0"))
    if source in {"override", "both"}:
        request = replace(
            request,
            overrides=replace(
                request.overrides,
                raw={
                    **request.overrides.raw,
                    "generator_dynamo_version": "1.6.0",
                },
            ),
        )
    assert generate_from_request(request) == expected
    assert original.backend.dynamo_version is None
    assert "generator_dynamo_version" not in original.overrides.raw
    for script in ("run.sh", "fpm_env.sh"):
        subprocess.run(["bash", "-n", str(tmp_path / "generated" / script)], check=True)


def test_documented_recipe_renders_with_its_pinned_serving_runtime(tmp_path):
    import os
    import sys
    from pathlib import Path

    from aisim.config.cli import CoreRecommendationConfig
    from aisim.generator.utils import resolve_backend_version_for_dynamo

    root = Path(__file__).resolve().parents[5]
    recipe = CoreRecommendationConfig.from_yaml(root / "examples/cli/dynamo-deployment-recommend.yaml")
    assert recipe.engine.backend_version == resolve_backend_version_for_dynamo("1.3.0", "vllm")
    # Exercise the documented renderer using a synthetic feasible ledger. This
    # checks selection, pins and emitted artifacts; it does not measure accuracy.
    candidate = _agg_candidate(
        backend=recipe.engine.backend,
        backend_version=recipe.engine.backend_version,
        model_name=recipe.engine.model,
        hardware_sku=recipe.engine.hardware,
        adapters={},
    )
    candidate.update(
        candidate_id="synthetic-example", status="feasible", provenance={"workload": {"isl": 1024, "osl": 128}}
    )
    study = tmp_path / "deployment-study"
    (study / "recommendation").mkdir(parents=True)
    (study / "recommendation/recommendation.json").write_text(
        json.dumps(
            {
                "views": {"top_n": ["synthetic-example"]},
                "candidates": [candidate],
            }
        )
    )
    guide = (root / "docs/sweeper/deployment-generation.md").read_text()
    script = guide.split("```python\n", 1)[1].split("\n```", 1)[0]
    (study / "render.py").write_text(script)
    subprocess.run(
        [sys.executable, str(study / "render.py")],
        cwd=tmp_path,
        env={**os.environ, "AISIM_DATA_OFFLINE": "1"},
        check=True,
    )
    manifest = (study / "generated/k8s_deploy.yaml").read_text()
    assert "vllm-runtime:1.3.0" in manifest
    assert json.loads((study / "selected-candidate.json").read_text())["candidate_id"] == "synthetic-example"
    for name in ("run_0.sh", "bench_run.sh"):
        subprocess.run(["bash", "-n", str(study / "generated" / name)], check=True)


@pytest.mark.parametrize("tag", ["", ":1.6.0"])
def test_official_image_digest_still_identifies_its_backend(tag, tmp_path):
    request = from_sweeper_candidate(
        _agg_candidate(backend="sglang", backend_version="0.5.21", adapters={}),
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={"K8sConfig.k8s_image": f"nvcr.io/nvidia/ai-dynamo/vllm-runtime{tag}@sha256:" + "a" * 64},
        output_dir=str(tmp_path / "generated"),
    )
    with pytest.raises(SweeperCandidateError, match="contains vllm.*candidate requires sglang"):
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_external_provider_aliases_preserve_evaluated_worker_settings(mode, tmp_path):
    outputs = []
    for provider in ("aic", "ais"):
        candidate = _with_identity(
            (_agg_candidate if mode == "agg" else _disagg_candidate)(
                model_name="Qwen/Qwen3-32B-FP8",
                backend="sglang",
                backend_version="0.5.23",
                kvcache_quant_mode="bfloat16",
                attention_backend="auto",
                adapters={},
            ),
            "external",
            {"kvcache_quant_mode": "fp8", "attention_backend": "fa3"},
        )
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            candidate["config"][f"{role}_timing_model"]["provider"] = provider
        original = copy.deepcopy(candidate)
        artifacts = generate_from_request(
            from_sweeper_candidate(
                json.loads(json.dumps(candidate)),
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                output_dir=str(tmp_path / provider),
            )
        )
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == "fp8_e4m3"
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--attention-backend") == "fa3"
        assert candidate == original
        outputs.append(artifacts)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("provider", ["aic", "ais"])
def test_external_learned_timing_preserves_artifact_configuration(provider, tmp_path):
    from aisim.runner import canonical_performance_config
    from aisim_core.sdk import RustForwardPassPerfModel

    from ..sdk.test_fpm_learned import _stump_artifact

    artifact = tmp_path / "learned.json"
    artifact.write_text(json.dumps(_stump_artifact()))
    identity = {
        "model": "Qwen/Qwen3-32B",
        "system": "h200_sxm",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "tp": 4,
        "worker_type": "decode",
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    canonical = canonical_performance_config(identity, worker_type="decode")
    model = RustForwardPassPerfModel.best_available(canonical)
    try:
        assert model.diagnostics()["readiness"] == "ready"
        assert model.estimate_forward_pass_time_ms(
            [
                {
                    "version": 1,
                    "wall_time": 0.0,
                    "scheduled_requests": {"num_decode_requests": 2, "sum_decode_kv_tokens": 100},
                }
            ]
        ) == pytest.approx(10.0)
    finally:
        model.close()
    candidate = _disagg_candidate(
        model_name="Qwen/Qwen3-32B",
        backend="sglang",
        backend_version="0.5.23",
        hardware_sku="h200_sxm",
        decode_timing_model={"type": "external", "provider": provider, "config": identity},
        adapters={},
    )
    original = copy.deepcopy(candidate)
    artifacts = generate_from_request(
        from_sweeper_candidate(
            json.loads(json.dumps(candidate)),
            workload={"isl": 1024, "osl": 128},
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            output_dir=str(tmp_path / "generated"),
        )
    )
    assert _cli_flag_value(artifacts["cli_args_decode"], "--tensor-parallel-size") == "4"
    assert "--kv-cache-dtype" not in artifacts["cli_args_decode"]
    assert candidate == original


@pytest.mark.parametrize(
    "target,backend,version,repository",
    [
        ("llm-d-helm", "sglang", "0.5.16", "lmsysorg/sglang"),
        ("llm-d-helm", "vllm", "0.24.0", "vllm/vllm-openai"),
        ("llm-d-kustomize", "vllm", "0.24.0", "vllm/vllm-openai"),
    ],
)
@pytest.mark.parametrize("tag_kind", ["matching", "different", "opaque"])
@pytest.mark.parametrize("registry", ["", "docker.io/"])
def test_llmd_upstream_worker_release_tags_match_evaluated_runtime(
    target, backend, version, repository, tag_kind, registry, tmp_path
):
    tag = "v" + (version if tag_kind == "matching" else "0.5.21" if backend == "sglang" else "0.31.0")
    if tag_kind == "opaque":
        tag = "custom-build"
    image = f"{registry}{repository}:{tag}"
    request = from_sweeper_candidate(
        _agg_candidate(backend=backend, backend_version=version, adapters={}),
        workload={"isl": 1024, "osl": 128},
        deployment_target=target,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={
            f"LlmdConfig.{backend}_image": image,
            "SflowConfig.dynamo_image": f"nvcr.io/nvidia/ai-dynamo/{backend}-runtime:1.3.0",
        },
        output_dir=str(tmp_path / "generated"),
    )
    if tag_kind == "different":
        with pytest.raises(SweeperCandidateError, match="serving image .*but the Sweeper candidate was evaluated"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert any(image in content for content in artifacts.values())
        if backend == "sglang":
            assert "--cuda-graph-bs " in artifacts["cli_args_agg"]
            assert "--cuda-graph-bs-decode" not in artifacts["cli_args_agg"]


@pytest.mark.parametrize("backend,version", [("sglang", "0.5.21"), ("vllm", "0.25.1")])
@pytest.mark.parametrize("system", ["h200_sxm", "gb200"])
def test_final_nvfp4_validation_uses_role_roots_after_edits(backend, version, system, tmp_path):
    # Give the role a custom system name so falling back to packaged roots
    # cannot accidentally qualify the edited dtype.
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    roots = tmp_path / "systems"
    roots.mkdir()
    (roots / "custom.yaml").write_bytes((PACKAGED_SYSTEMS_DIR / f"{system}.yaml").read_bytes())
    candidate = _agg_candidate(
        backend=backend,
        backend_version=version,
        hardware_sku="custom",
        adapters={},
        kvcache_quant_mode="bfloat16",
        systems_paths=[str(roots)],
    )
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    request.topology.roles["agg"].extra["kv_cache_dtype"] = "nvfp4"
    if system == "h200_sxm":
        with pytest.raises(SweeperCandidateError, match="NVFP4 KV requires SM10x"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert _cli_flag_value(artifacts["cli_args_agg"], "--kv-cache-dtype") == "nvfp4"


@pytest.mark.parametrize("page", [16, 32, 64, 256])
def test_final_sglang_mha_validation_rechecks_full_page_set(page, tmp_path):
    request = from_sweeper_candidate(
        _agg_candidate(backend="sglang", backend_version="0.5.21", attention_backend="trtllm_mha", adapters={}),
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    request.topology.roles["agg"].extra["tokens_per_block"] = page
    if page == 256:
        with pytest.raises(SweeperCandidateError, match="trtllm_mha requires a block size"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert _cli_flag_value(artifacts["cli_args_agg"], "--page-size") == str(page)


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("version", ["0.5.10.post1", "0.5.11"])
@pytest.mark.parametrize("selector", [None, "fa3"])
def test_final_sglang_attention_selector_requires_a_template_that_emits_it(mode, version, selector, tmp_path):
    # A serving-host-only checkpoint plus supplied facts exercises the gate
    # without requiring the private model configurations restored by Full CI.
    request = from_sweeper_candidate(
        (_agg_candidate if mode == "agg" else _disagg_candidate)(
            model_name=str(tmp_path / "checkpoint"), backend="sglang", backend_version=version, adapters={}
        ),
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    edited_role = "agg" if mode == "agg" else "decode"
    if selector is not None:
        request.topology.roles[edited_role].extra["attention_backend"] = selector

    if selector is not None and version == "0.5.10.post1":
        with pytest.raises(
            SweeperCandidateError, match="attention_backend deployment requires SGLang templates >= 0.5.11"
        ):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        cli = artifacts[f"cli_args_{edited_role}"]
        if selector is None:
            assert "--attention-backend" not in cli
        else:
            assert _cli_flag_value(cli, "--attention-backend") == selector


@pytest.mark.parametrize("target", ["llm-d-helm", "llm-d-kustomize"])
@pytest.mark.parametrize("image", [None, "vllm/vllm-openai:v0.20.1", "serving:custom"])
def test_llmd_worker_requires_its_own_image_qualification(target, image, tmp_path):
    overrides = {"SflowConfig.dynamo_image": "vllm/vllm-openai:v0.20.1"}
    if image:
        overrides["LlmdConfig.vllm_image"] = image
    request = from_sweeper_candidate(
        _agg_candidate(adapters={}),
        workload={"isl": 1024, "osl": 128},
        deployment_target=target,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides=overrides,
        output_dir=str(tmp_path / "generated"),
    )
    if image is None:
        with pytest.raises(SweeperCandidateError, match="requires an explicit LlmdConfig.vllm_image"):
            generate_from_request(request)
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = generate_from_request(request)
        assert any(image in text for text in artifacts.values())


@pytest.mark.parametrize("edited", [False, True])
@pytest.mark.parametrize(
    "system,selector,valid",
    [
        ("gb200", "flashinfer", False),
        ("rtx_pro_6000_server", None, False),
        ("gb200", "trtllm_mha", True),
        ("rtx_pro_6000_server", "triton", True),
    ],
)
def test_sglang_nvfp4_qualifies_effective_mha_backend(edited, system, selector, valid, tmp_path):
    candidate = _agg_candidate(
        backend="sglang",
        backend_version="0.5.16",
        hardware_sku=system,
        adapters={},
        kvcache_quant_mode="bfloat16" if edited else "nvfp4",
        attention_backend=selector,
    )

    def export():
        request = from_sweeper_candidate(
            candidate,
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            output_dir=str(tmp_path / "generated"),
        )
        if edited:
            request.topology.roles["agg"].extra["kv_cache_dtype"] = "nvfp4"
        return generate_from_request(request)

    if valid:
        assert _cli_flag_value(export()["cli_args_agg"], "--kv-cache-dtype") == "nvfp4"
    else:
        with pytest.raises(SweeperCandidateError, match="NVFP4 KV.*attention_backend"):
            export()
        assert not (tmp_path / "generated").exists()
