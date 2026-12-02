# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SGLang prefill CUDA-graph backend a prediction priced reaches the launch arguments.

``cuda_graph_backend_prefill`` selects the priced prefill host launch cost, so
a Task or Sweeper candidate that sets it must launch with the matching
``--cuda-graph-backend-prefill``. The launch template is chosen from the
generated config version, which can differ from the performance-data version
a prediction used; a value the rendered template cannot emit fails instead of
being dropped.
"""

from __future__ import annotations

import json
import shlex
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml

from aisim.generator.api import generate_backend_artifacts, generate_from_request
from aisim.generator.module_bridge import task_config_to_generator_config
from aisim.generator.prefill_cuda_graph import require_rendered_prefill_cuda_graph
from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate, to_legacy_params

pytestmark = pytest.mark.unit

FIELD = "cuda_graph_backend_prefill"
FLAG = "--cuda-graph-backend-prefill"
VALUES = ("breakable", "full", "disabled")
AGG_ROW = pd.Series({"workers": 1, "tp": 1, "pp": 1, "dp": 1, "bs": 64})
DISAGG_ROW = pd.Series(
    {
        **{f"(p){key}": value for key, value in {"workers": 1, "tp": 1, "pp": 1, "dp": 1, "bs": 8}.items()},
        **{f"(d){key}": value for key, value in {"workers": 1, "tp": 1, "pp": 1, "dp": 1, "bs": 64}.items()},
    }
)


def _task(*, backend="sglang", version="0.5.23", serving_mode="agg", value=None):
    return SimpleNamespace(
        primary_backend_name=backend,
        primary_system_name="b200_sxm",
        primary_backend_version=version,
        primary_model_path="Qwen/Qwen3-32B-FP8",
        prefix=0,
        is_moe=False,
        nextn=0,
        nextn_accepted=None,
        serving_mode=serving_mode,
        total_gpus=0,
        system_name="b200_sxm",
        prefill_system_name="b200_sxm",
        decode_system_name="b200_sxm",
        isl=1024,
        osl=256,
        ttft=2000.0,
        tpot=50.0,
        attention_backend=None,
        cuda_graph_backend_prefill=value,
    )


def _rendered(cli_args: str) -> list[str]:
    tokens = shlex.split(cli_args)
    return [tokens[i + 1] for i, token in enumerate(tokens[:-1]) if token == FLAG]


def _render(params: dict, version: str, backend: str = "sglang") -> dict:
    return generate_backend_artifacts(params, backend, backend_version=version, deployment_target="dynamo-j2")


# 0.5.15/0.5.16 floor-match cli_args.0.5.15.j2, 0.5.17-0.5.19 cli_args.0.5.17.j2,
# 0.5.20 and later cli_args.0.5.20.j2.
@pytest.mark.parametrize("version", ["0.5.15", "0.5.16", "0.5.17", "0.5.19", "0.5.21", "0.5.23"])
@pytest.mark.parametrize("value", VALUES)
def test_task_value_renders_the_sglang_flag_and_unset_renders_nothing(version, value):
    result = task_config_to_generator_config(_task(version=version, value=value), AGG_ROW, num_gpus_per_node=4)
    assert result["params"]["agg"][FIELD] == value
    assert _rendered(_render(result, version)["cli_args_agg"]) == [value]

    unset = task_config_to_generator_config(_task(version=version), AGG_ROW, num_gpus_per_node=4)
    assert FIELD not in unset["params"]["agg"]
    assert _rendered(_render(unset, version)["cli_args_agg"]) == []


def test_disaggregated_prefill_worker_launches_with_the_value_and_decode_does_not():
    # A PD decode server runs no prefill forward; SGLang disables its prefill
    # graph unless the flag is set.
    result = task_config_to_generator_config(
        _task(serving_mode="disagg", value="disabled"), DISAGG_ROW, num_gpus_per_node=4
    )
    assert result["params"]["prefill"][FIELD] == "disabled"
    assert FIELD not in result["params"]["decode"]
    artifacts = _render(result, "0.5.23")
    assert _rendered(artifacts["cli_args_prefill"]) == ["disabled"]
    assert _rendered(artifacts["cli_args_decode"]) == []

    # An explicit decode-worker override renders.
    overridden = task_config_to_generator_config(
        _task(serving_mode="disagg", value="disabled"),
        DISAGG_ROW,
        generator_overrides={"Workers": {"decode": {FIELD: "breakable"}}},
        num_gpus_per_node=4,
    )
    assert _rendered(_render(overridden, "0.5.23")["cli_args_decode"]) == ["breakable"]


@pytest.mark.parametrize(
    ("backend", "value", "message"),
    [
        ("vllm", "disabled", "cuda_graph_backend_prefill='disabled' requires the SGLang backend"),
        ("trtllm", "full", "cuda_graph_backend_prefill='full' requires the SGLang backend"),
        ("sglang", "tc_piecewise", "cuda_graph_backend_prefill must be one of"),
    ],
)
def test_bridge_rejects_a_value_no_backend_version_can_launch(backend, value, message):
    with pytest.raises(ValueError, match=message):
        task_config_to_generator_config(_task(backend=backend, value=value), AGG_ROW, num_gpus_per_node=4)


def test_bridge_rejects_an_invalid_worker_override():
    with pytest.raises(ValueError, match="cuda_graph_backend_prefill must be one of"):
        task_config_to_generator_config(
            _task(), AGG_ROW, generator_overrides={"Workers": {"agg": {FIELD: "eager"}}}, num_gpus_per_node=4
        )


# (data version the prediction used, generated config version the template is chosen from)
@pytest.mark.parametrize(
    ("data_version", "generated_version"),
    [("0.5.23", "0.5.14"), ("0.5.23", "0.5.11"), ("0.5.23", "0.5.10.post1"), ("0.5.23", "0.5.9")],
)
def test_render_fails_when_the_generated_version_template_cannot_emit_the_flag(data_version, generated_version):
    result = task_config_to_generator_config(
        _task(version=data_version, value="disabled"), AGG_ROW, num_gpus_per_node=4
    )
    with pytest.raises(ValueError, match=r"agg worker: .* was not rendered as --cuda-graph-backend-prefill.*0\.5\.15"):
        _render(result, generated_version)
    # Without the value the old templates still render.
    unset = task_config_to_generator_config(_task(version=data_version), AGG_ROW, num_gpus_per_node=4)
    _render(unset, generated_version)


def test_rerendering_a_saved_config_for_another_backend_fails():
    # render-artifacts re-renders a saved generator config for any --backend.
    result = task_config_to_generator_config(_task(value="disabled"), AGG_ROW, num_gpus_per_node=4)
    with pytest.raises(ValueError, match="cuda_graph_backend_prefill='disabled' requires the SGLang backend"):
        _render(result, "0.20.1", backend="vllm")


def test_render_artifacts_cli_checks_the_requested_version(tmp_path, capsys):
    from aisim.generator.main import main as generator_main

    saved = tmp_path / "generator_input.yaml"
    saved.write_text(
        yaml.safe_dump(
            {
                "ServiceConfig": {"model_path": "Qwen/Qwen3-32B-FP8", "served_model_name": "qwen"},
                "K8sConfig": {"k8s_namespace": "test"},
                "WorkerConfig": {"agg_workers": 1},
                "Workers": {"agg": {"tensor_parallel_size": 1, FIELD: "disabled"}},
            }
        )
    )
    argv = ["render-artifacts", "--config", str(saved), "--backend", "sglang", "--deployment-target", "dynamo-j2"]
    with pytest.raises(ValueError, match="was not rendered as --cuda-graph-backend-prefill"):
        generator_main([*argv, "--version", "0.5.11"])
    generator_main([*argv, "--version", "0.5.23", "--output", str(tmp_path / "out")])
    assert '--cuda-graph-backend-prefill \\"disabled\\"' in capsys.readouterr().out


@pytest.mark.parametrize(
    ("cli_args", "message"),
    [
        ([], "was not rendered"),
        ([FLAG, "breakable"], "was not rendered"),
        ([FLAG, "disabled", FLAG, "disabled"], "was not rendered"),
    ],
)
def test_render_check_requires_exactly_the_set_value(cli_args, message):
    check = {
        "backend": "sglang",
        "version": "0.5.23",
        "template": "cli_args.0.5.20.j2",
        "worker": "prefill",
        "cli_args": cli_args,
    }
    with pytest.raises(ValueError, match=message):
        require_rendered_prefill_cuda_graph(**check, worker_params={FIELD: "disabled"})
    require_rendered_prefill_cuda_graph(**check, worker_params={})
    require_rendered_prefill_cuda_graph(**{**check, "cli_args": [FLAG, "disabled"]}, worker_params={FIELD: "disabled"})


def _agg_candidate(**overrides):
    config = {
        "deployment_mode": "agg",
        "model_name": "Qwen/Qwen3-32B-FP8",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "hardware_sku": "b200_sxm",
        "context_length": 8192,
        "tp": 1,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp": 1,
        "moe_ep": 1,
        "replicas": 1,
        "used_gpus": 1,
        "agg_max_num_batched_tokens": 8192,
        "agg_max_num_seqs": 256,
        "agg_block_size": 64,
        "agg_gpu_memory_utilization": 0.9,
        "agg_enable_prefix_caching": True,
        **overrides,
    }
    return {"config": config, "used_gpus": config["used_gpus"], "score": 1.0, "metrics": {}}


def _disagg_candidate(**overrides):
    role = {
        "tp": 1,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp": 1,
        "moe_ep": 1,
        "replicas": 1,
        "max_num_batched_tokens": 8192,
        "block_size": 64,
        "gpu_memory_utilization": 0.9,
        "enable_prefix_caching": True,
    }
    config = {
        "deployment_mode": "disagg",
        "model_name": "Qwen/Qwen3-32B-FP8",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "hardware_sku": "b200_sxm",
        "context_length": 8192,
        **{f"prefill_{key}": value for key, value in role.items()},
        "prefill_max_num_seqs": 4,
        **{f"decode_{key}": value for key, value in role.items()},
        "decode_max_num_seqs": 256,
        "used_gpus": 2,
        **overrides,
    }
    return {"config": config, "used_gpus": config["used_gpus"], "score": 1.0, "metrics": {}}


def _request(candidate, *, target="dynamo-j2"):
    return from_sweeper_candidate(
        candidate,
        workload={"isl": 4000, "osl": 1000},
        deployment_target=target,
        model_facts=ModelFacts(is_moe=False, architecture="Qwen3ForCausalLM"),
        generator_overrides={
            "K8sConfig": {"k8s_image": "example/sglang:0.5.23"},
            "SlurmConfig": {"account": "test", "partition": "batch", "container_image": "/images/sglang.sqsh"},
        },
    )


@pytest.mark.parametrize("target", ["dynamo-j2", "slurm"])
@pytest.mark.parametrize("value", VALUES)
def test_sweeper_candidate_value_reaches_the_agg_launch_line(value, target):
    request = _request(_agg_candidate(**{FIELD: value}), target=target)
    assert to_legacy_params(request)["params"]["agg"][FIELD] == value
    artifacts = generate_from_request(request)
    if target == "slurm":
        (worker,) = json.loads(artifacts["deployment.json"])["workers"]
        assert _rendered(shlex.join(worker["argv"])) == [value]
    else:
        assert _rendered(artifacts["cli_args_agg"]) == [value]

    unset = _request(_agg_candidate(), target=target)
    assert FIELD not in to_legacy_params(unset)["params"]["agg"]
    assert FIELD not in json.dumps(to_legacy_params(_request(_agg_candidate(**{FIELD: None})))["params"])


def test_sweeper_disaggregated_candidate_value_reaches_the_prefill_worker_only():
    request = _request(_disagg_candidate(**{FIELD: "disabled"}))
    params = to_legacy_params(request)["params"]
    assert params["prefill"][FIELD] == "disabled"
    assert FIELD not in params["decode"]
    artifacts = generate_from_request(request)
    assert _rendered(artifacts["cli_args_prefill"]) == ["disabled"]
    assert _rendered(artifacts["cli_args_decode"]) == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"backend": "vllm", "backend_version": "0.20.1"}, "requires the SGLang backend"),
        ({"backend": "trtllm", "backend_version": "1.3.0rc14"}, "requires the SGLang backend"),
        ({FIELD: "tc_piecewise"}, "must be one of"),
    ],
)
def test_sweeper_candidate_rejects_a_value_it_cannot_launch(overrides, message):
    candidate = _agg_candidate(**{FIELD: "disabled", **overrides})
    with pytest.raises(SweeperCandidateError, match=message):
        _request(candidate)


def test_sweeper_candidate_render_fails_on_an_sglang_version_without_the_flag():
    request = _request(_agg_candidate(**{FIELD: "disabled"}, backend_version="0.5.11"))
    with pytest.raises(ValueError, match="was not rendered as --cuda-graph-backend-prefill"):
        generate_from_request(request)
