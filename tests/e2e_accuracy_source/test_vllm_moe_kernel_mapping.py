# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from scripts.e2e_accuracy.source.checkpoint_quantization import (
    QuantizationMappingError,
    resolve_checkpoint_quantization,
)
from scripts.e2e_accuracy.source.replay import engine_args

MARLIN = "vllm_gptossmxfp4moe_marlin_marlinexperts"


def resolve(version, environment=None, hardware="h100", **server_args):
    """Resolve openai/gpt-oss-120b's MXFP4 checkpoint as a vLLM recipe serves it."""
    runtime_args = {"recipe_environment": environment} if environment is not None else {}
    runtime_args.update(server_args)
    return resolve_checkpoint_quantization(
        {"architectures": ["GptOssForCausalLM"], "quantization_config": {"quant_method": "mxfp4"}},
        backend="vllm",
        hardware=hardware,
        framework_version=version,
        runtime_args=runtime_args,
    )


@pytest.mark.parametrize("version", ["0.20.0", "0.21.0", "0.22.0", "0.23.0"])
@pytest.mark.parametrize("hardware", ["h100", "h200"])
def test_marlin_environment_pins_the_served_moe_kernel(version, hardware):
    # #978: the gpt-oss H100 recipe serves vLLM v0.21.0 with VLLM_MXFP4_USE_MARLIN=1.
    result = resolve(version, {"VLLM_MXFP4_USE_MARLIN": "1"}, hardware)

    assert (result["gemm"], result["moe"], result["moe_kernel_source"]) == ("bfloat16", "w4a16_mxfp4", MARLIN)
    mapping = result["evidence"]["moe_kernel_mapping"]
    assert mapping["moe_kernel_source"] == MARLIN
    assert mapping["source"].startswith(f"https://github.com/vllm-project/vllm/blob/v{version}/")


@pytest.mark.parametrize("version", ["0.24.0", "0.30.0", "0.32.0"])
@pytest.mark.parametrize("value", ["1", "true"])
def test_releases_without_the_variable_keep_automatic_selection(version, value):
    result = resolve(version, {"VLLM_MXFP4_USE_MARLIN": value})

    assert "moe_kernel_source" not in result
    assert result["evidence"]["moe_kernel_mapping"]["effect"].startswith("ignored")


def test_false_value_keeps_automatic_selection():
    result = resolve("0.21.0", {"VLLM_MXFP4_USE_MARLIN": "0"})

    assert "moe_kernel_source" not in result
    assert result["evidence"]["moe_kernel_mapping"]["effect"] == "automatic backend selection"


@pytest.mark.parametrize("environment", [None, {}, {"VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8": "1"}])
def test_recipes_without_the_variable_are_unchanged(environment):
    result = resolve("0.21.0", environment)

    assert "moe_kernel_source" not in result
    assert "moe_kernel_mapping" not in result["evidence"]


@pytest.mark.parametrize(
    ("version", "value"),
    [(None, "1"), ("0.19.0", "1"), ("0.1.dev17492+g454b47db8", "1"), ("0.21.0", "true")],
)
def test_unreviewed_versions_and_values_fail_instead_of_guessing(version, value):
    with pytest.raises(QuantizationMappingError) as error:
        resolve(version, {"VLLM_MXFP4_USE_MARLIN": value})

    assert error.value.kind == "unverified_kernel_mapping"


@pytest.mark.parametrize(
    ("environment", "server_args"),
    [
        ({"VLLM_USE_FLASHINFER_MOE_MXFP4_BF16": "1"}, {}),
        ({"VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8": "1"}, {}),
        ({"VLLM_USE_FLASHINFER_MOE_MXFP4_MXFP8_CUTLASS": "1"}, {}),
        ({}, {"moe_backend": "triton"}),
        ({}, {"enable_lora": True}),
        ({}, {"enable_expert_parallel": True}),
        ({}, {"data_parallel_size": 2}),
    ],
)
def test_controls_that_win_over_the_flag_are_not_mapped(environment, server_args):
    # vLLM checks the first four before the flag; the parallel layouts and LoRA are unverified.
    with pytest.raises(QuantizationMappingError, match="not mapped together with") as error:
        resolve("0.21.0", {"VLLM_MXFP4_USE_MARLIN": "1", **environment}, **server_args)

    assert error.value.kind == "unverified_kernel_mapping"


def test_false_preceding_controls_leave_the_flag_in_charge():
    environment = {"VLLM_MXFP4_USE_MARLIN": "1", "VLLM_USE_FLASHINFER_MOE_MXFP4_BF16": "0"}

    assert resolve("0.21.0", environment, moe_backend="auto")["moe_kernel_source"] == MARLIN


def deployment(quantization):
    role = {
        "topology": {"tp": 2, "pp": 1, "attention_dp": 1, "moe_tp": 2, "moe_ep": 1, "workers": 1},
        "quantization": quantization,
        "args": {"kv_cache_dtype": "auto"},
    }
    return {"backend": "vllm", "system": "h100_sxm", "model_path": "openai/gpt-oss-120b", "roles": {"aggregated": role}}


def test_replay_prices_only_the_pinned_kernel():
    pinned = engine_args(
        deployment({"gemm": "bfloat16", "moe": "w4a16_mxfp4", "moe_kernel_source": MARLIN}), "aggregated", "0.32.0"
    )
    automatic = engine_args(deployment({"gemm": "bfloat16", "moe": "w4a16_mxfp4"}), "aggregated", "0.32.0")

    assert pinned["aic_moe_kernel_source"] == MARLIN
    assert "aic_moe_kernel_source" not in automatic


@pytest.mark.parametrize(("environment", "expected"), [({"VLLM_MXFP4_USE_MARLIN": "1"}, MARLIN), ({}, None)])
def test_resolved_kernel_reaches_the_replay_timing_config(environment, expected):
    pytest.importorskip("aisim._runtime")
    from aisim.runner import _materialize_engine_role

    args = engine_args(deployment(resolve("0.21.0", environment)), "aggregated", "0.32.0")
    role = _materialize_engine_role("vllm", "0.32.0", {}, args | {"num_gpu_blocks": 100}, "aggregated")

    assert role["rank"]["timing_model"]["config"].get("moe_kernel_source") == expected
