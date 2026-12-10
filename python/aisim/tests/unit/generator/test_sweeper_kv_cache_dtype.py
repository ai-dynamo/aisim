# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selected cache precision and vLLM's DSA spelling reach serving artifacts."""

import json
import shlex
import subprocess

import pytest
import yaml

from aisim.generator.api import generate_from_request
from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate

from .test_sweeper_request import _agg_candidate, _cli_flag_value, _disagg_candidate

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize(
    ("backend", "version", "selected", "rendered"),
    [
        ("vllm", "0.29.0", "fp8", "fp8"),
        ("vllm", "0.29.0", "bfloat16", "bfloat16"),
        ("vllm", "0.20.0rc1", "nvfp4", "nvfp4"),
        ("sglang", "0.5.18", "fp8", "fp8_e4m3"),
        ("sglang", "0.5.16", "nvfp4", "nvfp4"),
        ("sglang", "current", "nvfp4", "nvfp4"),
        ("sglang", "0.5.18", "bfloat16", "bf16"),
        ("sglang", "0.5.4.post3", "bfloat16", "bf16"),
        ("sglang", "current", "bfloat16", "bf16"),
        ("trtllm", "1.3.0rc14", "fp8", "fp8"),
        ("trtllm", "1.3.0rc14", "bfloat16", "auto"),
    ],
)
def test_selected_kv_dtype_reaches_every_worker(mode, backend, version, selected, rendered, tmp_path):
    candidate = (_agg_candidate if mode == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-32B-FP8",
        backend=backend,
        backend_version=version,
        kvcache_quant_mode=selected,
        adapters={},
    )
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
        ("sglang", "current", "int8", "SGLang current does not support KV-cache dtype 'int8'"),
        ("sglang", "0.5.15.post1", "nvfp4", "NVFP4 KV-cache deployment requires SGLang >= 0.5.16"),
        ("sglang", "0.5.16rc1", "nvfp4", "NVFP4 KV-cache deployment requires SGLang >= 0.5.16"),
        ("vllm", "0.19.0", "nvfp4", "NVFP4 KV-cache deployment requires vLLM >= 0.20.0rc1"),
    ],
)
def test_saved_candidate_rejects_unsupported_kv_before_writing_artifacts(
    role, resolved, backend, version, selected, error, tmp_path
):
    candidate = (_agg_candidate if role == "agg" else _disagg_candidate)(
        model_name="Qwen/Qwen3-8B", backend=backend, backend_version=version, adapters={}
    )
    if resolved:
        candidate["config"]["forward_pass_estimators"] = {role: {"config": {"kvcache_quant_mode": selected}}}
    else:
        candidate["config"]["kvcache_quant_mode"] = selected
    saved = tmp_path / "candidate.json"
    saved.write_text(json.dumps(candidate))

    with pytest.raises(SweeperCandidateError, match=error):
        request = from_sweeper_candidate(
            json.loads(saved.read_text()),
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
@pytest.mark.parametrize("selected", [None, "bfloat16", "fp8_e4m3", "fp8"])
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
