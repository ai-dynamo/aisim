# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Boundary cases for calc_vllm_swa_batch_cap."""

import math
from pathlib import Path

import pytest

from aisim_core.sdk.models.helpers import calc_vllm_swa_batch_cap

pytestmark = pytest.mark.unit

_VLLM_V014_SLIDING_WINDOW_SPEC = (
    "https://github.com/vllm-project/vllm/blob/b17039bccc17b94a2ea107272ad7bc93508708df/vllm/v1/kv_cache_interface.py"
)
_VLLM_V014_COMMIT = "b17039bccc17b94a2ea107272ad7bc93508708df"
_VLLM_V026_IN_FLIGHT_COMMIT = "568afb3a13806beb53bb2e6bd518269357b237c0"
_REPO_ROOT = Path(__file__).resolve().parents[6]


def _sequence_kv_bytes(tokens: int, window_size: int, global_per_token: float, swa_per_token: float) -> float:
    """One sequence: sliding layers stop at the window, global layers do not."""
    length = max(0, int(tokens))
    swa_span = min(length, window_size) if window_size > 0 else length
    return float(global_per_token) * length + float(swa_per_token) * swa_span


@pytest.mark.parametrize(
    ("max_model_len", "block_size", "field"),
    [
        (0, 16, "max_model_len"),
        (-1, 16, "max_model_len"),
        (True, 16, "max_model_len"),
        (1.5, 16, "max_model_len"),
        (4096, 0, "block_size"),
        (4096, -8, "block_size"),
        (4096, True, "block_size"),
        (4096, 1.5, "block_size"),
    ],
)
def test_calc_vllm_swa_batch_cap_rejects_nonpositive_max_model_len_and_block_size(max_model_len, block_size, field):
    with pytest.raises(ValueError, match=f"{field} must be a positive integer"):
        calc_vllm_swa_batch_cap(1024, 8192, max_model_len, 100.0, 100.0, block_size, 1e9)


@pytest.mark.parametrize("budget", [True, False, float("nan"), float("inf"), float("-inf"), "0"])
def test_calc_vllm_swa_batch_cap_rejects_boolean_and_nonfinite_budgets(budget):
    with pytest.raises(ValueError, match="kv_budget_bytes must be a finite number"):
        calc_vllm_swa_batch_cap(1024, 8192, 4096, 100.0, 100.0, 16, budget)


@pytest.mark.parametrize("budget", [0.0, -1.0, -1e6])
def test_calc_vllm_swa_batch_cap_returns_zero_for_nonpositive_budget(budget):
    assert calc_vllm_swa_batch_cap(1024, 8192, 4096, 100.0, 100.0, 16, budget) == 0
    assert calc_vllm_swa_batch_cap(1024, 8192, 4096, 100.0, 100.0, 16, budget, async_scheduling=False) == 0


def test_nonpositive_budget_still_rejects_invalid_async_scheduling():
    with pytest.raises(ValueError, match="async_scheduling must be a bool or None"):
        calc_vllm_swa_batch_cap(1024, 8192, 4096, 100.0, 100.0, 16, 0.0, async_scheduling="yes")


def test_nonpositive_budget_still_rejects_invalid_per_token_rates():
    with pytest.raises(ValueError, match="finite nonnegative"):
        calc_vllm_swa_batch_cap(128, 8192, 131072, -1.0, 5.0, 16, 0.0)
    with pytest.raises(ValueError, match="finite nonnegative"):
        calc_vllm_swa_batch_cap(128, 8192, 131072, 1.0, float("nan"), 16, -1.0)
    assert calc_vllm_swa_batch_cap(128, 8192, 131072, 0.0, 1.0, 16, 0.0) == 0
    assert calc_vllm_swa_batch_cap(128, 8192, 131072, 1.0, 1.0, 16, -4.0, async_scheduling=False) == 0


@pytest.mark.parametrize(
    ("global_per_token", "swa_per_token"),
    [(-1.0, 5.0), (1.0, -5.0), (float("nan"), 5.0), (1.0, float("inf")), (True, 5.0), (1.0, "5")],
)
def test_calc_vllm_swa_batch_cap_rejects_invalid_per_token_rates(global_per_token, swa_per_token):
    with pytest.raises(ValueError, match="finite nonnegative"):
        calc_vllm_swa_batch_cap(128, 8192, 131072, global_per_token, swa_per_token, 16, 16 * 1024 * 1024)


def test_calc_vllm_swa_batch_cap_allows_a_zero_rate_for_an_absent_group():
    """Zero is a missing layer group. A negative rate must not be cancelled by the other group."""
    budget = 16 * 1024 * 1024
    context = 131072
    reservation = (math.ceil(min(128 - 1 + 8192, context) / 16) + 1) * 16
    swa_only = calc_vllm_swa_batch_cap(128, 8192, context, 0.0, 5.0, 16, budget)
    assert swa_only == int(budget / (5.0 * reservation / context))
    assert calc_vllm_swa_batch_cap(128, 8192, context, 1.0, 0.0, 16, budget) == int(budget)
    assert calc_vllm_swa_batch_cap(128, 8192, context, 0.0, 0.0, 16, budget) == 0


@pytest.mark.parametrize(
    ("window_size", "max_batched"),
    [(0, 8192), (-1, 8192), (True, 8192), (1.5, 8192), (128, 0), (128, -8), (128, True), (128, 8.0)],
)
def test_calc_vllm_swa_batch_cap_rejects_invalid_window_and_batch(window_size, max_batched):
    with pytest.raises(ValueError, match="positive integer"):
        calc_vllm_swa_batch_cap(window_size, max_batched, 131072, 1.0, 5.0, 16, 1e9)


def test_swa_capacity_follows_release_and_scheduling_at_pp1():
    """Synthetic PP=1 capacity for the review geometry.

    One in-flight batch reserves 8,336 SWA tokens and fits 12,729,364 tokens in
    a 16 MiB budget at 1 global byte and 5 SWA bytes per token. Two batches
    reserve 16,528 and fit 10,289,657. These are synthetic capacities, not
    measured vLLM cache totals. v0.26.0 through v0.33.0 share the two-batch
    async rule; older releases stay on one batch even when async is on.
    """
    window, batched, context, block = 128, 8192, 131072, 16
    budget = 16 * 1024 * 1024

    def reservation(batches: int) -> int:
        seq = min(window - 1 + batches * batched, context)
        return (math.ceil(seq / block) + 1) * block

    one, two = reservation(1), reservation(2)
    assert (one, two) == (8336, 16528)
    one_cap = int(budget / (1 + 5 * one / context))
    two_cap = int(budget / (1 + 5 * two / context))
    assert (one_cap, two_cap) == (12_729_364, 10_289_657)

    def capacity(**kwargs):
        return calc_vllm_swa_batch_cap(window, batched, context, 1.0, 5.0, block, budget, **kwargs)

    assert capacity() == one_cap
    assert capacity(async_scheduling=True) == one_cap
    assert capacity(backend_version="not-a-release", async_scheduling=True) == one_cap
    for version in ("0.14.0", "0.24.0", "0.25.1"):
        assert capacity(backend_version=version, async_scheduling=True) == one_cap
        assert capacity(backend_version=version, async_scheduling=False) == one_cap
    for version in ("0.26.0", "0.31.0", "0.32.0", "0.32.0+cu130", "0.33.0"):
        assert capacity(backend_version=version) == two_cap
        assert capacity(backend_version=version, async_scheduling=True) == two_cap
        assert capacity(backend_version=version, async_scheduling=False) == one_cap
    with pytest.raises(ValueError, match="async_scheduling"):
        capacity(backend_version="0.32.0", async_scheduling="yes")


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
        calc_vllm_swa_batch_cap(window, max_batched, max_model_len, global_per_token, swa_per_token, block_size, budget)
        == expected
    )

    # Uncapped path: window-1+batched < max_model_len.
    uncapped_len = 16384
    swa_seq_tokens = min(window - 1 + max_batched, uncapped_len)
    assert swa_seq_tokens == window - 1 + max_batched
    swa_reservation = (math.ceil(swa_seq_tokens / block_size) + 1) * block_size
    expected = int(budget / (global_per_token + swa_per_token * swa_reservation / uncapped_len))
    assert (
        calc_vllm_swa_batch_cap(window, max_batched, uncapped_len, global_per_token, swa_per_token, block_size, budget)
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
    assert _VLLM_V026_IN_FLIGHT_COMMIT in helpers
    assert _VLLM_V026_IN_FLIGHT_COMMIT in notice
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


def test_pp1_reservation_is_unchanged_and_larger_pp_is_rejected():
    """PP=1 keeps the synchronous one-batch capacity. PP>1 is an explicit error."""
    from types import SimpleNamespace

    from aisim_core.sdk.models.base import BaseModel

    class _Model:
        _backend_name = "vllm"
        _backend_version = "0.32.0"

        def __init__(self, pp_size: int) -> None:
            self.config = SimpleNamespace(
                max_model_len=131072,
                max_num_batched_tokens=8192,
                kv_block_size=16,
                dcp_size=1,
                pp_size=pp_size,
                async_scheduling=False,
            )

    budget = 16 * 1024 * 1024
    one = BaseModel._vllm_swa_batch_capacity(
        _Model(1),
        budget,
        window_size=128,
        swa_per_token=5.0,
        global_per_token=1.0,
    )
    assert one == calc_vllm_swa_batch_cap(
        128,
        8192,
        131072,
        1.0,
        5.0,
        16,
        budget,
        backend_version="0.32.0",
        async_scheduling=False,
    )
    assert one == 12_729_364
    with pytest.raises(NotImplementedError, match="pipeline parallelism"):
        BaseModel._vllm_swa_batch_capacity(
            _Model(2),
            budget,
            window_size=128,
            swa_per_token=5.0,
            global_per_token=1.0,
        )


def test_pool_capacity_is_not_the_sequence_that_fits_the_budget():
    """Gemma 4, gpt-oss, Muse Glimmer, and Step-3.7 share this helper.

    The pool token count spreads one sliding-window reservation across
    ``max_model_len``. Charging that count as one sequence can exceed the
    budget. The sequence that fits is the inverse of that window-capped charge.
    """
    window, max_batched, max_model_len, rate, budget, block = 16, 16, 1024, 64.0, 4096.0, 16
    pool = calc_vllm_swa_batch_cap(window, max_batched, max_model_len, rate, rate, block, budget)
    assert pool == 61
    assert _sequence_kv_bytes(pool, window, rate, rate) == 4928
    assert _sequence_kv_bytes(pool, window, rate, rate) > budget

    fit = pool
    while fit > 0 and _sequence_kv_bytes(fit, window, rate, rate) > budget:
        fit -= 1
    assert fit == 48
    assert _sequence_kv_bytes(fit, window, rate, rate) == budget
