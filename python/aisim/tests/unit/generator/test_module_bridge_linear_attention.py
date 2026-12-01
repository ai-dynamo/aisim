# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A Task's SGLang linear-attention lanes reach the generated launch arguments."""

from __future__ import annotations

import shlex
from types import SimpleNamespace

import pandas as pd
import pytest

from aisim.generator.api import generate_backend_artifacts
from aisim.generator.module_bridge import task_config_to_generator_config

pytestmark = pytest.mark.unit

FLAGS = ("--linear-attn-prefill-backend", "--linear-attn-decode-backend")
AGG_ROW = pd.Series({"workers": 1, "tp": 1, "pp": 1, "dp": 1, "bs": 64})
DISAGG_ROW = pd.Series(
    {
        **{f"(p){key}": value for key, value in {"workers": 1, "tp": 1, "pp": 1, "dp": 1, "bs": 8}.items()},
        **{f"(d){key}": value for key, value in {"workers": 1, "tp": 1, "pp": 1, "dp": 1, "bs": 64}.items()},
    }
)


def _task(*, backend="sglang", version="0.5.23", serving_mode="agg", prefill=None, decode=None):
    return SimpleNamespace(
        primary_backend_name=backend,
        primary_system_name="gb200",
        primary_backend_version=version,
        primary_model_path="Qwen/Qwen3-32B-FP8",
        prefix=0,
        is_moe=False,
        nextn=0,
        nextn_accepted=None,
        serving_mode=serving_mode,
        total_gpus=0,
        system_name="gb200",
        prefill_system_name="gb200",
        decode_system_name="gb200",
        isl=1024,
        osl=256,
        ttft=2000.0,
        tpot=50.0,
        attention_backend=None,
        linear_attention_prefill_backend=prefill,
        linear_attention_decode_backend=decode,
    )


def _flags(cli_args: str) -> dict[str, str]:
    tokens = shlex.split(cli_args)
    return {flag: tokens[tokens.index(flag) + 1] for flag in FLAGS if flag in tokens}


# 0.5.23 and 0.5.21 floor-match cli_args.0.5.20.j2; 0.5.11 is the first template with the flags.
@pytest.mark.parametrize("version", ["0.5.11", "0.5.15", "0.5.17", "0.5.21", "0.5.23"])
def test_lanes_render_sglang_flags_and_unset_lanes_render_nothing(version):
    result = task_config_to_generator_config(
        _task(version=version, prefill="flashinfer", decode="triton"), AGG_ROW, num_gpus_per_node=4
    )
    assert result["params"]["agg"]["linear_attention_prefill_backend"] == "flashinfer"
    assert result["params"]["agg"]["linear_attention_decode_backend"] == "triton"
    artifacts = generate_backend_artifacts(result, "sglang", backend_version=version, deployment_target="dynamo-j2")
    assert _flags(artifacts["cli_args_agg"]) == {
        "--linear-attn-prefill-backend": "flashinfer",
        "--linear-attn-decode-backend": "triton",
    }

    unset = task_config_to_generator_config(_task(version=version), AGG_ROW, num_gpus_per_node=4)
    assert not {"linear_attention_prefill_backend", "linear_attention_decode_backend"} & set(unset["params"]["agg"])
    artifacts = generate_backend_artifacts(unset, "sglang", backend_version=version, deployment_target="dynamo-j2")
    assert _flags(artifacts["cli_args_agg"]) == {}


def test_one_lane_renders_only_its_flag():
    result = task_config_to_generator_config(_task(decode="flashinfer"), AGG_ROW, num_gpus_per_node=4)
    artifacts = generate_backend_artifacts(result, "sglang", backend_version="0.5.23", deployment_target="dynamo-j2")
    assert _flags(artifacts["cli_args_agg"]) == {"--linear-attn-decode-backend": "flashinfer"}


def test_disaggregated_workers_launch_with_the_engine_wide_lanes_and_role_overrides():
    result = task_config_to_generator_config(
        _task(serving_mode="disagg", prefill="triton"),
        DISAGG_ROW,
        generator_overrides={"Workers": {"decode": {"linear_attention_decode_backend": "flashinfer"}}},
        num_gpus_per_node=4,
    )
    artifacts = generate_backend_artifacts(result, "sglang", backend_version="0.5.23", deployment_target="dynamo-j2")
    assert _flags(artifacts["cli_args_prefill"]) == {"--linear-attn-prefill-backend": "triton"}
    assert _flags(artifacts["cli_args_decode"]) == {
        "--linear-attn-prefill-backend": "triton",
        "--linear-attn-decode-backend": "flashinfer",
    }


@pytest.mark.parametrize(
    ("backend", "version", "lane", "message"),
    [
        ("sglang", "0.5.10.post1", "flashinfer", r"requires sglang >= 0\.5\.11"),
        ("sglang", "0.5.9", "triton", r"requires sglang >= 0\.5\.11"),
        ("vllm", "0.24.0", "triton", "requires the SGLang backend"),
        ("sglang", "0.5.23", "cutedsl", "must be one of"),
    ],
)
def test_lane_that_cannot_launch_fails_instead_of_being_dropped(backend, version, lane, message):
    with pytest.raises(ValueError, match=message):
        task_config_to_generator_config(
            _task(backend=backend, version=version, prefill=lane), AGG_ROW, num_gpus_per_node=4
        )
