# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Selected cache precision and vLLM's DSA spelling reach serving artifacts."""

import shlex
import subprocess

import pytest
import yaml

from aisim.generator.api import generate_from_request
from aisim.generator.request import ModelFacts, from_sweeper_candidate

from .test_sweeper_request import _agg_candidate, _cli_flag_value, _disagg_candidate

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize(
    ("backend", "version", "selected", "rendered"),
    [
        ("vllm", "0.29.0", "fp8", "fp8"),
        ("vllm", "0.29.0", "bfloat16", "bfloat16"),
        ("sglang", "0.5.18", "fp8", "fp8_e4m3"),
        ("sglang", "0.5.18", "bfloat16", "auto"),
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
    )

    artifacts = generate_from_request(request)

    for role, sizing in request.topology.roles.items():
        assert sizing.extra["kv_cache_dtype"] == selected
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
