# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from scripts.e2e_accuracy.source.checkpoint_quantization import (
    QuantizationMappingError,
    resolve_checkpoint_quantization,
)


def mxfp8_checkpoint():
    """The quantization block of MiniMaxAI/MiniMax-M3-MXFP8 (issue #979), shortened."""
    return {
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        "quantization_config": {
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "ignored_layers": ["lm_head", "model.embed_tokens"],
        },
    }


@pytest.mark.parametrize("hardware", ["b200", "b300", "gb200", "gb300"])
def test_vllm_blackwell_mxfp8_keeps_the_labeled_fp8_block_approximation(hardware):
    result = resolve_checkpoint_quantization(mxfp8_checkpoint(), backend="vllm", hardware=hardware)

    assert (result["gemm"], result["moe"]) == ("fp8_block", "fp8_block")
    assert result["evidence"]["approximations"] == [
        {
            "source_algorithm": "mxfp8",
            "profile": "fp8_block",
            "difference": "32-element MXFP8 scales versus 128-element FP8 block scales",
        }
    ]


@pytest.mark.parametrize("hardware", ["h100", "h200"])
def test_vllm_hopper_mxfp8_is_not_priced_on_fp8_tensor_cores(hardware):
    with pytest.raises(QuantizationMappingError, match="weight-only Marlin/Humming") as error:
        resolve_checkpoint_quantization(mxfp8_checkpoint(), backend="vllm", hardware=hardware)

    assert error.value.kind == "unsupported_predictor_representation"
    assert error.value.details["algorithm"] == "mxfp8"


@pytest.mark.parametrize("backend", ["sglang", "trtllm"])
@pytest.mark.parametrize("hardware", ["h100", "h200"])
def test_other_backends_exclude_hopper_mxfp8_like_the_sdk(backend, hardware):
    with pytest.raises(QuantizationMappingError, match=f"{backend} has no verified MXFP8 kernel mapping") as error:
        resolve_checkpoint_quantization(mxfp8_checkpoint(), backend=backend, hardware=hardware)

    assert error.value.kind == "unsupported_predictor_representation"
