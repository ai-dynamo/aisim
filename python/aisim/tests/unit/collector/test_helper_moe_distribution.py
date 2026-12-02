# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from AIConfigurator PR #1606:
# https://github.com/ai-dynamo/aiconfigurator/blob/a97c69677af23190eada7ee893afa6a04a0ef269/tests/unit/collector/test_helper_moe_distribution.py

"""Tests for MoE token distribution helpers in collector/helper.py.

Covers:
- _round_robin_adjust_per_rank: device preservation and exact-total invariant
- _generate_power_law_distribution: sum == num_tokens * topk, per-expert upper bound
- zipf_topk_ids / zipf_logits: the torch draws the routing core takes,
  reproducible draws, the logits and the CPU draw (the core's statistics are in
  test_helper_zipf_routing.py, which needs no torch)

The add_sequence_batch shim in collect_mla._run_attn_for_backend is embedded
inside a large function that takes live TRT-LLM objects; testing it in isolation
requires either extracting the dispatch to a helper or mocking the full TRT-LLM
KV-cache stack. That is left for a follow-up if the function is ever refactored.
"""

import sys

import pytest

from tests.unit.collector._real_torch import real_torch

with real_torch() as torch:
    from collector.helper import (
        _generate_power_law_distribution,
        _round_robin_adjust_per_rank,
        _zipf_topk_ids_from_draws,
        zipf_logits,
        zipf_routing_generator,
        zipf_topk_ids,
    )

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _real_torch_in_sys_modules(monkeypatch):
    """Pin the real torch for the duration of each test.

    ``collector/helper.py`` imports torch lazily inside the functions under
    test, so binding the real module at collection time is not enough — the
    call-time ``import torch`` resolves whatever sits in ``sys.modules`` at
    that moment.
    """
    monkeypatch.setitem(sys.modules, "torch", torch)


# ---------------------------------------------------------------------------
# _round_robin_adjust_per_rank
# ---------------------------------------------------------------------------


def _make_counts(rows, cols, fill=0):
    return torch.full((rows, cols), fill, dtype=torch.int64)


def test_round_robin_adjust_preserves_cpu_device():
    counts = _make_counts(2, 4)
    result = _round_robin_adjust_per_rank(
        counts, remaining=1, is_valid=lambda c: c < 10, pick_local_index=torch.argmin, step=1
    )
    assert result.device.type == "cpu"


def test_round_robin_adjust_exact_total_add():
    counts = _make_counts(2, 4)  # sum = 0
    remaining = 5
    result = _round_robin_adjust_per_rank(
        counts, remaining=remaining, is_valid=lambda c: c < 10, pick_local_index=torch.argmin, step=1
    )
    assert result.sum().item() == remaining


def test_round_robin_adjust_exact_total_subtract():
    counts = _make_counts(2, 4, fill=3)  # sum = 24
    remaining = 5
    result = _round_robin_adjust_per_rank(
        counts, remaining=remaining, is_valid=lambda c: c > 0, pick_local_index=torch.argmax, step=-1
    )
    assert result.sum().item() == 24 - remaining


def test_round_robin_adjust_zero_remaining_is_noop():
    counts = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
    result = _round_robin_adjust_per_rank(
        counts, remaining=0, is_valid=lambda c: c < 10, pick_local_index=torch.argmin, step=1
    )
    assert result.equal(counts)


def test_round_robin_adjust_stops_when_no_valid_slot():
    # All slots at upper bound — remaining cannot be exhausted
    counts = _make_counts(2, 4, fill=10)
    result = _round_robin_adjust_per_rank(
        counts, remaining=3, is_valid=lambda c: c < 10, pick_local_index=torch.argmin, step=1
    )
    # No slot was valid, so sum unchanged
    assert result.sum().item() == counts.sum().item()


# ---------------------------------------------------------------------------
# _generate_power_law_distribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_tokens, num_experts, topk, ep, alpha",
    [
        (128, 8, 2, 2, 1.5),
        (256, 16, 4, 4, 1.2),
        (64, 4, 1, 1, 2.0),
        (512, 32, 2, 8, 1.8),
    ],
)
def test_power_law_distribution_exact_sum(num_tokens, num_experts, topk, ep, alpha):
    counts, _ = _generate_power_law_distribution(num_tokens, num_experts, topk, ep, alpha)
    assert counts.sum().item() == num_tokens * topk
    rank_sums = counts.view(ep, num_experts // ep).sum(dim=1)
    assert rank_sums[0] == rank_sums.max()


@pytest.mark.parametrize(
    "num_tokens, num_experts, topk, ep, alpha",
    [
        (128, 8, 2, 2, 1.5),
        (256, 16, 4, 4, 1.2),
    ],
)
def test_power_law_distribution_per_expert_upper_bound(num_tokens, num_experts, topk, ep, alpha):
    counts, _ = _generate_power_law_distribution(num_tokens, num_experts, topk, ep, alpha)
    assert counts.max().item() <= num_tokens


@pytest.mark.parametrize(
    "num_tokens, num_experts, topk, ep, alpha",
    [
        (128, 8, 2, 2, 1.5),
        (256, 16, 4, 4, 1.2),
    ],
)
def test_power_law_distribution_length(num_tokens, num_experts, topk, ep, alpha):
    counts, _ = _generate_power_law_distribution(num_tokens, num_experts, topk, ep, alpha)
    assert len(counts) == num_experts


def test_power_law_distribution_assignment_shape():
    num_tokens, num_experts, topk, ep, alpha = 128, 8, 2, 2, 1.5
    _, assignments = _generate_power_law_distribution(num_tokens, num_experts, topk, ep, alpha)
    assert assignments.shape == (num_tokens, topk)


# ---------------------------------------------------------------------------
# zipf_topk_ids / zipf_logits
# ---------------------------------------------------------------------------


def test_zipf_topk_ids_feeds_the_core_the_points_draws_in_order():
    # The generator yields the expert order, then the uniforms; the core turns them into the routing.
    generator = zipf_routing_generator(32)
    order = torch.randperm(512, generator=generator)
    uniform = torch.rand(32, 512, generator=generator, dtype=torch.float64)
    expected = _zipf_topk_ids_from_draws(order.numpy(), uniform.numpy(), 10, 2, 1.04)
    topk_ids = zipf_topk_ids(32, 512, 10, 2, 1.04, zipf_routing_generator(32))
    assert topk_ids.dtype == torch.int64 and topk_ids.device.type == "cpu"
    assert topk_ids.tolist() == expected.tolist()


def test_zipf_routing_draws_are_reproducible_per_token_point():
    first = [zipf_topk_ids(8, 512, 10, 2, 1.04, zipf_routing_generator(8)) for _ in range(2)]
    assert torch.equal(*first)
    generator = zipf_routing_generator(8)
    draws = [zipf_topk_ids(8, 512, 10, 2, 1.04, generator) for _ in range(2)]
    assert torch.equal(draws[0], first[0])
    assert not torch.equal(draws[0], draws[1])  # the draws of one point differ
    # Another token point has its own seed.
    assert not torch.equal(zipf_topk_ids(8, 512, 10, 2, 1.04, zipf_routing_generator(12)), first[0])


def test_zipf_logits_route_each_token_to_its_drawn_experts():
    topk_ids = zipf_topk_ids(16, 64, 4, 2, 1.04, zipf_routing_generator(16))
    logits = zipf_logits(16, 64, 4, 2, 1.04, zipf_routing_generator(16))
    assert logits.shape == (16, 64) and logits.dtype == torch.bfloat16
    chosen = logits.float().topk(4, dim=-1).indices
    assert [set(row) for row in chosen.tolist()] == [set(row) for row in topk_ids.tolist()]


def test_zipf_routing_draws_on_the_cpu_under_a_device_default():
    # The SGLang worker sets the default device to its GPU before drawing.
    torch.set_default_device("meta")
    try:
        topk_ids = zipf_topk_ids(4, 512, 10, 2, 1.04, zipf_routing_generator(4))
    finally:
        torch.set_default_device("cpu")
    assert topk_ids.device.type == "cpu"
