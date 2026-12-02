# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from AIConfigurator PR #1606:
# https://github.com/ai-dynamo/aiconfigurator/blob/a97c69677af23190eada7ee893afa6a04a0ef269/tests/unit/collector/test_helper_moe_distribution.py

"""Tests for MoE token distribution helpers in collector/helper.py.

Covers:
- _round_robin_adjust_per_rank: device preservation and exact-total invariant
- _generate_power_law_distribution: sum == num_tokens * topk, per-expert upper bound
- zipf_topk_ids / zipf_logits: distinct top-k per token, the busiest EP rank on
  rank 0, reproducible draws, and the distinct-expert counts of the serving fit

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


def _distinct_per_rank(topk_ids, num_experts, ep):
    counts = torch.bincount(topk_ids.flatten(), minlength=num_experts).view(ep, num_experts // ep)
    return (counts > 0).sum(dim=1).tolist()


@pytest.mark.parametrize(("num_tokens", "ep"), [(1, 1), (4, 2), (32, 2), (64, 4), (40, 8)])
def test_zipf_routing_gives_every_token_topk_distinct_experts(num_tokens, ep):
    topk_ids = zipf_topk_ids(num_tokens, 512, 10, ep, 1.04, zipf_routing_generator(num_tokens))
    assert topk_ids.shape == (num_tokens, 10)
    assert topk_ids.dtype == torch.int64 and topk_ids.device.type == "cpu"
    assert all(len(set(row)) == 10 for row in topk_ids.tolist())
    assert int(topk_ids.min()) >= 0 and int(topk_ids.max()) < 512
    # Every token is counted: num_tokens * topk expert slots in all.
    assert int(torch.bincount(topk_ids.flatten(), minlength=512).sum()) == num_tokens * 10


@pytest.mark.parametrize("ep", [2, 4, 8])
def test_zipf_routing_puts_the_busiest_rank_on_rank_zero(ep):
    generator = zipf_routing_generator(32)
    for _ in range(50):
        distinct = _distinct_per_rank(zipf_topk_ids(32, 512, 10, ep, 1.04, generator), 512, ep)
        assert distinct[0] == max(distinct)


def test_zipf_routing_draws_are_reproducible_per_token_point():
    first = [zipf_topk_ids(8, 512, 10, 2, 1.04, zipf_routing_generator(8)) for _ in range(2)]
    assert torch.equal(*first)
    generator = zipf_routing_generator(8)
    draws = [zipf_topk_ids(8, 512, 10, 2, 1.04, generator) for _ in range(2)]
    assert torch.equal(draws[0], first[0])
    assert not torch.equal(draws[0], draws[1])  # the draws of one point differ
    # Another token point has its own seed.
    assert not torch.equal(zipf_topk_ids(8, 512, 10, 2, 1.04, zipf_routing_generator(12)), first[0])


@pytest.mark.parametrize(
    ("ep", "busiest", "typical"),
    # Serving's expert-distribution recorder (Qwen3.8-Flash-Next, H200 TP2/EP2,
    # 512 experts, top-10, 32 tokens) gives 71.8 distinct experts on rank 0 at EP2
    # and 36.4 on rank 0 at EP4 (experts 0..127); the fitted exponent 1.04 gives
    # 70.6 and 35.0 on a typical rank. The busiest rank sees more.
    [(2, 75.0, 71.0), (4, 40.8, 35.5)],
)
def test_zipf_routing_reproduces_the_serving_fit(ep, busiest, typical):
    generator = torch.Generator(device="cpu").manual_seed(0)
    rank0, mean = [], []
    for _ in range(600):
        distinct = _distinct_per_rank(zipf_topk_ids(32, 512, 10, ep, 1.04, generator), 512, ep)
        rank0.append(distinct[0])
        mean.append(sum(distinct) / ep)
    assert sum(rank0) / len(rank0) == pytest.approx(busiest, abs=1.0)
    assert sum(mean) / len(mean) == pytest.approx(typical, abs=1.0)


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


@pytest.mark.parametrize(("num_experts", "topk", "ep"), [(512, 10, 3), (512, 0, 2), (8, 9, 1)])
def test_zipf_routing_rejects_layouts_it_cannot_shard(num_experts, topk, ep):
    with pytest.raises(ValueError, match="zipf routing needs"):
        zipf_topk_ids(4, num_experts, topk, ep, 1.04, zipf_routing_generator(4))
