# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Boundary cases for calc_vllm_swa_batch_cap."""

import math
from pathlib import Path

import pytest

from aisim_core.sdk.models.helpers import calc_vllm_swa_batch_cap

pytestmark = pytest.mark.unit

_VLLM_V014_SLIDING_WINDOW_SPEC = (
    "https://github.com/vllm-project/vllm/blob/"
    "b17039bccc17b94a2ea107272ad7bc93508708df/vllm/v1/kv_cache_interface.py"
)
_VLLM_V014_COMMIT = "b17039bccc17b94a2ea107272ad7bc93508708df"
_REPO_ROOT = Path(__file__).resolve().parents[6]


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


def test_calc_vllm_swa_batch_cap_matches_v014_sliding_window_spec_reservation():
    """Token reservation matches vLLM v0.14.0 SlidingWindowSpec block math."""
    window, max_batched, max_model_len, block_size = 1024, 8192, 4096, 16
    global_per_token, swa_per_token = 50.0, 250.0
    budget = 10_000_000.0

    swa_seq_tokens = min(window - 1 + max_batched, max_model_len)
    assert swa_seq_tokens == max_model_len  # capped path
    swa_reservation = (math.ceil(swa_seq_tokens / block_size) + 1) * block_size
    expected = int(budget / (global_per_token + swa_per_token * swa_reservation / max_model_len))
    assert (
        calc_vllm_swa_batch_cap(
            window, max_batched, max_model_len, global_per_token, swa_per_token, block_size, budget
        )
        == expected
    )

    # Uncapped path: window-1+batched < max_model_len.
    uncapped_len = 16384
    swa_seq_tokens = min(window - 1 + max_batched, uncapped_len)
    assert swa_seq_tokens == window - 1 + max_batched
    swa_reservation = (math.ceil(swa_seq_tokens / block_size) + 1) * block_size
    expected = int(budget / (global_per_token + swa_per_token * swa_reservation / uncapped_len))
    assert (
        calc_vllm_swa_batch_cap(
            window, max_batched, uncapped_len, global_per_token, swa_per_token, block_size, budget
        )
        == expected
    )


def test_vllm_swa_reservation_port_records_upstream_attribution():
    """AGENTS.md gate: derived files name immutable source, owner, license, modified."""
    helpers = (_REPO_ROOT / "python/aisim/src/aisim_core/sdk/models/helpers.py").read_text()
    base = (_REPO_ROOT / "python/aisim/src/aisim_core/sdk/models/base.py").read_text()
    notice = (_REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text()
    packaged = (_REPO_ROOT / "python/aisim/THIRD_PARTY_NOTICES.md").read_bytes()

    assert _VLLM_V014_SLIDING_WINDOW_SPEC in helpers
    assert _VLLM_V014_COMMIT in helpers
    assert _VLLM_V014_SLIDING_WINDOW_SPEC in base
    assert _VLLM_V014_COMMIT in base

    assert "src/aisim_core/sdk/models/helpers.py" in notice
    assert "src/aisim_core/sdk/models/base.py" in notice
    assert "calc_vllm_swa_batch_cap" in notice
    assert "_vllm_swa_batch_capacity" in notice
    assert "SlidingWindowSpec" in notice
    assert _VLLM_V014_COMMIT in notice
    assert _VLLM_V014_SLIDING_WINDOW_SPEC in notice
    assert "modified adaptation" in notice
    assert "contributors to the vLLM project" in notice
    assert "Apache-2.0" in notice or "Apache License, Version 2.0" in notice
    assert packaged == (_REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_bytes()
