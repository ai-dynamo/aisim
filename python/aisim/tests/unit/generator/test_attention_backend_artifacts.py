# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rendering of a worker's ``attention_backend`` parameter into backend launch flags."""

from __future__ import annotations

import json
import shlex

import pytest

from aisim.generator.api import generate_backend_artifacts, generate_from_request
from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate

from .test_sweeper_request import _agg_candidate, _disagg_candidate, _slot_systems

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize(
    ("model", "architecture", "version", "selector"),
    [
        ("Qwen/Qwen3-32B-FP8", "Qwen3ForCausalLM", "0.5.11", "fa3"),
        ("Qwen/Qwen3-32B-FP8", "Qwen3ForCausalLM", "0.5.14", "fa3"),
        ("Qwen/Qwen3-32B-FP8", "Qwen3ForCausalLM", "current", "fa3"),
    ],
)
@pytest.mark.parametrize("resolved", [False, True])
def test_sweeper_attention_backend_reaches_every_worker(
    mode, model, architecture, version, selector, resolved, tmp_path
):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name=model, backend="sglang", backend_version=version, adapters={}
    )
    if version == "current":
        candidate["config"]["systems_paths"] = [_slot_systems(tmp_path, system=candidate["config"]["hardware_sku"])]
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    if resolved:
        candidate["config"]["forward_pass_estimators"] = {
            role: {"config": {"attention_backend": selector}} for role in roles
        }
    else:
        candidate["config"]["attention_backend"] = selector
    request = from_sweeper_candidate(
        candidate,
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture=architecture),
        output_dir=str(tmp_path),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
    )

    artifacts = generate_from_request(request)

    for role in roles:
        assert _flag_value(artifacts[f"cli_args_{role}"], "--attention-backend") == selector
    script = tmp_path / "run_0.sh"
    assert script.read_text() == artifacts["run_0.sh"]
    tokens = shlex.split(script.read_text())
    assert tokens.count("--attention-backend") == len(roles)
    assert [tokens[i + 1] for i, token in enumerate(tokens) if token == "--attention-backend"] == [selector] * len(
        roles
    )


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("version", ["0.5.21", "1.0.0"])
@pytest.mark.parametrize("resolved", [False, True])
@pytest.mark.parametrize("selector", ["flashmla", "trtllm_mla"])
def test_kimi_k31_explicit_layout_requires_dsa_selectors(mode, version, resolved, selector, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="moonshotai/Kimi-K3.1",
        backend="sglang",
        backend_version=version,
        hardware_sku="gb300",
        kvcache_quant_mode="fp8",
        adapters={},
    )
    if mode == "agg":
        candidate["config"].update(tp=8, moe_tp=8, replicas=1)
    roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    if resolved:
        candidate["config"]["forward_pass_estimators"] = {
            role: {"config": {"attention_backend": selector, "kvcache_quant_mode": "fp8"}} for role in roles
        }
    else:
        candidate["config"]["attention_backend"] = selector
    with pytest.raises(SweeperCandidateError, match="Kimi K3.1.*--dsa-prefill-backend.*--dsa-decode-backend"):
        generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=True, architecture="KimiK31ForConditionalGeneration"),
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("selector", [None, "auto", "default", "unknown"])
@pytest.mark.parametrize("version", ["0.5.10.post1", "0.5.14", "current"])
def test_sweeper_automatic_sglang_attention_backend_is_omitted(selector, version, tmp_path):
    candidate = _agg_candidate(backend="sglang", backend_version=version, attention_backend=selector)
    if version == "current":
        candidate["config"]["systems_paths"] = [_slot_systems(tmp_path)]
    request = from_sweeper_candidate(
        candidate,
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False),
    )

    artifacts = generate_from_request(request)

    assert "--attention-backend" not in shlex.split(artifacts["cli_args_agg"])


@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
@pytest.mark.parametrize("resolved", [False, True])
@pytest.mark.parametrize("version", ["0.5.9", "0.5.10.post1"])
def test_saved_candidate_rejects_sglang_template_that_drops_attention_backend(role, resolved, version, tmp_path):
    candidate = (_agg_candidate if role == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B-FP8", backend="sglang", backend_version=version, adapters={}
    )
    if resolved:
        candidate["config"]["forward_pass_estimators"] = {role: {"config": {"attention_backend": "fa3"}}}
    else:
        candidate["config"]["attention_backend"] = "fa3"
    saved = tmp_path / "candidate.json"
    saved.write_text(json.dumps(candidate))

    with pytest.raises(
        SweeperCandidateError, match="explicit attention_backend deployment requires SGLang templates >= 0.5.11"
    ):
        request = from_sweeper_candidate(
            json.loads(saved.read_text()),
            generator_overrides={"K8sConfig.k8s_image": "serving:test"},
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
            output_dir=str(tmp_path / "generated"),
        )
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()


def test_sweeper_rejects_sglang_fla_attention_selector():
    with pytest.raises(SweeperCandidateError, match="SGLang 0.5.14 does not support attention_backend='fla'"):
        from_sweeper_candidate(
            _agg_candidate(backend="sglang", backend_version="0.5.14", attention_backend="fla"),
            workload={"isl": 1024, "osl": 128},
            model_facts=ModelFacts(is_moe=False),
        )


def _worker(attention_backend: str | None, *, max_batch_size: int = 64) -> dict:
    worker = {
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "moe_tensor_parallel_size": 1,
        "moe_expert_parallel_size": 1,
        "max_batch_size": max_batch_size,
        "gpus_per_worker": 1,
    }
    if attention_backend is not None:
        worker["attention_backend"] = attention_backend
    return worker


def _params(mode: str, **workers: dict) -> dict:
    """Generator parameters for single-GPU workers of a dense model."""
    return {
        "ServiceConfig": {
            "model_path": "Qwen/Qwen3-32B-FP8",
            "served_model_path": "Qwen/Qwen3-32B-FP8",
            "served_model_name": "Qwen/Qwen3-32B-FP8",
            "include_frontend": True,
        },
        "K8sConfig": {"name_prefix": "test", "k8s_namespace": "default"},
        "DynConfig": {"mode": mode},
        "WorkerConfig": {
            **{f"{role}_workers": 1 for role in workers},
            **{f"{role}_gpus_per_worker": 1 for role in workers},
        },
        "NodeConfig": {"num_gpus_per_node": 4},
        "SlaConfig": {"isl": 1024, "osl": 256},
        "ModelConfig": {"is_moe": False, "prefix": 0, "nextn": 0},
        "BenchConfig": {},
        "params": dict(workers),
    }


def _flag_value(cli_args: str, flag: str) -> str:
    tokens = shlex.split(cli_args)
    assert tokens.count(flag) == 1
    return tokens[tokens.index(flag) + 1]


def test_sglang_artifact_renders_worker_attention_backend():
    artifacts = generate_backend_artifacts(
        _params("agg", agg=_worker("fa3")),
        "sglang",
        backend_version="0.5.14",
        deployment_target="dynamo-j2",
    )

    assert _flag_value(artifacts["cli_args_agg"], "--attention-backend") == "fa3"


def test_unset_attention_backend_is_omitted():
    artifacts = generate_backend_artifacts(
        _params("agg", agg=_worker(None)),
        "sglang",
        backend_version="0.5.14",
        deployment_target="dynamo-j2",
    )

    assert "--attention-backend" not in shlex.split(artifacts["cli_args_agg"])


def test_disaggregated_roles_render_their_own_attention_backend():
    artifacts = generate_backend_artifacts(
        _params("disagg", prefill=_worker(None, max_batch_size=8), decode=_worker("fa3")),
        "sglang",
        backend_version="0.5.14",
        deployment_target="dynamo-j2",
    )

    assert "--attention-backend" not in shlex.split(artifacts["cli_args_prefill"])
    assert _flag_value(artifacts["cli_args_decode"], "--attention-backend") == "fa3"


@pytest.mark.parametrize(
    ("backend", "backend_version"),
    [("vllm", "0.24.0"), ("trtllm", "1.3.0rc5")],
)
def test_non_sglang_artifact_omits_attention_backend(backend: str, backend_version: str):
    artifacts = generate_backend_artifacts(
        _params("agg", agg=_worker("fa3")),
        backend,
        backend_version=backend_version,
        deployment_target="dynamo-j2",
    )

    assert "--attention-backend" not in shlex.split(artifacts["cli_args_agg"])


def test_final_sglang_validation_rejects_edited_fla_before_writing(tmp_path):
    request = from_sweeper_candidate(
        _agg_candidate(backend="sglang", backend_version="0.5.14", adapters={}),
        workload={"isl": 1024, "osl": 128},
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={"K8sConfig.k8s_image": "serving:test"},
        output_dir=str(tmp_path / "generated"),
    )
    request.topology.roles["agg"].extra["attention_backend"] = "fla"
    with pytest.raises(SweeperCandidateError, match="does not support attention_backend='fla'"):
        generate_from_request(request)
    assert not (tmp_path / "generated").exists()
