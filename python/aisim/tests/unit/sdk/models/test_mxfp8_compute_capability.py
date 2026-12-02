# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plain MXFP8 checkpoints take fp8_block timing only on SM100-family GPUs (#979)."""

from types import SimpleNamespace

import pytest

from aisim_core.sdk import common
from aisim_core.sdk.config import ModelConfig
from aisim_core.sdk.errors import InvalidEngineConfigurationError
from aisim_core.sdk.models import _reject_unmodeled_mxfp8

pytestmark = pytest.mark.unit

MXFP8 = {"quant_algo": "mxfp8"}
FP8_BLOCK = dict(gemm_quant_mode=common.GEMMQuantMode.fp8_block, moe_quant_mode=common.MoEQuantMode.fp8_block)


def database(sm_version):
    return SimpleNamespace(system_spec={"gpu": {"sm_version": sm_version}})


@pytest.mark.parametrize(
    ("backend", "sm_version", "reason"),
    [("vllm", 90, "weight-only kernels"), ("vllm", 120, "weight-only kernels"), ("sglang", 90, "no verified")],
)
def test_fp8_block_timing_is_refused_outside_the_sm100_family(backend, sm_version, reason):
    with pytest.raises(InvalidEngineConfigurationError, match=f"on SM{sm_version}, .*{reason}"):
        _reject_unmodeled_mxfp8(MXFP8, ModelConfig(**FP8_BLOCK), backend, database(sm_version))


def test_a_gpu_without_an_sm_version_is_refused():
    # systems/b60.yaml (Intel Arc B60) declares no sm_version and has vLLM data.
    with pytest.raises(InvalidEngineConfigurationError, match="on a GPU without an SM version"):
        _reject_unmodeled_mxfp8(MXFP8, ModelConfig(**FP8_BLOCK), "vllm", database(None))


@pytest.mark.parametrize("sm_version", [100, 103])
def test_sm100_family_keeps_the_fp8_block_approximation(sm_version):
    _reject_unmodeled_mxfp8(MXFP8, ModelConfig(**FP8_BLOCK), "vllm", database(sm_version))


@pytest.mark.parametrize(
    ("raw_config", "modes", "db"),
    [
        ({"quant_algo": "mixed_precision"}, FP8_BLOCK, database(90)),
        ({"quant_algo": "fp8_block"}, FP8_BLOCK, database(90)),
        (
            MXFP8,
            dict(gemm_quant_mode=common.GEMMQuantMode.bfloat16, moe_quant_mode=common.MoEQuantMode.bfloat16),
            database(90),
        ),
        (MXFP8, FP8_BLOCK, None),
    ],
    ids=["mixed-precision", "fp8-block-checkpoint", "explicit-bf16", "no-database"],
)
def test_other_inputs_are_not_refused(raw_config, modes, db):
    _reject_unmodeled_mxfp8(raw_config, ModelConfig(**modes), "vllm", db)
