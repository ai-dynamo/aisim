# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Boundary cases for calc_vllm_swa_batch_cap."""

import pytest

from aisim_core.sdk.models.helpers import calc_vllm_swa_batch_cap

pytestmark = pytest.mark.unit


def test_calc_vllm_swa_batch_cap_rejects_nonpositive_max_model_len_and_block_size():
    with pytest.raises(ValueError, match="max_model_len and block_size must be positive"):
        calc_vllm_swa_batch_cap(1024, 8192, 0, 100.0, 100.0, 16, 1e9)
    with pytest.raises(ValueError, match="max_model_len and block_size must be positive"):
        calc_vllm_swa_batch_cap(1024, 8192, -1, 100.0, 100.0, 16, 1e9)
    with pytest.raises(ValueError, match="max_model_len and block_size must be positive"):
        calc_vllm_swa_batch_cap(1024, 8192, 4096, 100.0, 100.0, 0, 1e9)
    with pytest.raises(ValueError, match="max_model_len and block_size must be positive"):
        calc_vllm_swa_batch_cap(1024, 8192, 4096, 100.0, 100.0, -8, 1e9)


@pytest.mark.parametrize("budget", [0.0, -1.0, -1e6])
def test_calc_vllm_swa_batch_cap_returns_zero_for_nonpositive_budget(budget):
    assert calc_vllm_swa_batch_cap(1024, 8192, 4096, 100.0, 100.0, 16, budget) == 0
