# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The zipf routing core (collector/helper.py ``_zipf_topk_ids_from_draws``), without torch.

The core turns one draw's random inputs into the routing and imports no
torch, so these tests run where CI has no torch. They feed it numpy draws;
``test_helper_moe_distribution.py`` checks, with real torch, that
``zipf_topk_ids`` hands it the draws of the point's torch generator.
"""

import numpy as np
import pytest
from collector.helper import _zipf_topk_ids_from_draws

pytestmark = pytest.mark.unit


def _draw(rng, num_tokens, ep, *, num_experts=512, topk=10, exponent=1.04):
    order = rng.permutation(num_experts)
    uniform = rng.random((num_tokens, num_experts))
    return _zipf_topk_ids_from_draws(order, uniform, topk, ep, exponent)


def _distinct_per_rank(topk_ids, num_experts, ep):
    counts = np.bincount(topk_ids.ravel(), minlength=num_experts).reshape(ep, num_experts // ep)
    return (counts > 0).sum(axis=1).tolist()


@pytest.mark.parametrize(("num_tokens", "ep"), [(1, 1), (4, 2), (32, 2), (64, 4), (40, 8)])
def test_zipf_routing_gives_every_token_topk_distinct_experts(num_tokens, ep):
    topk_ids = _draw(np.random.default_rng(num_tokens), num_tokens, ep)
    assert topk_ids.shape == (num_tokens, 10) and topk_ids.dtype == np.int64
    assert all(len(set(row)) == 10 for row in topk_ids.tolist())
    assert int(topk_ids.min()) >= 0 and int(topk_ids.max()) < 512
    # Every token is counted: num_tokens * topk expert slots in all.
    assert int(np.bincount(topk_ids.ravel(), minlength=512).sum()) == num_tokens * 10


@pytest.mark.parametrize("ep", [2, 4, 8])
def test_zipf_routing_puts_the_busiest_rank_on_rank_zero(ep):
    rng = np.random.default_rng(ep)
    for _ in range(50):
        distinct = _distinct_per_rank(_draw(rng, 32, ep), 512, ep)
        assert distinct[0] == max(distinct)


def test_zipf_routing_follows_the_expert_order_popularity():
    # With the same Gumbel noise on every expert, a token takes the experts in
    # popularity order: order[0] first, then order[1].
    order = np.array([3, 1, 0, 2])
    uniform = np.full((1, 4), 0.5)
    assert _zipf_topk_ids_from_draws(order, uniform, 1, 1, 50.0).tolist() == [[3]]
    assert _zipf_topk_ids_from_draws(order, uniform, 2, 1, 50.0).tolist() == [[3, 1]]


@pytest.mark.parametrize(
    ("ep", "busiest", "typical"),
    # Serving's expert-distribution recorder (Qwen3.8-Flash-Next, H200 TP2/EP2,
    # 512 experts, top-10, 32 tokens) gives 71.8 distinct experts on rank 0 at EP2
    # and 36.4 on rank 0 at EP4 (experts 0..127); the fitted exponent 1.04 gives
    # 70.6 and 35.0 on a typical rank. The busiest rank sees more.
    # benchmarks/evidence/qwen38-moe-zipf-routing/ ("Busiest rank") has the figures.
    [(2, 75.0, 71.0), (4, 40.8, 35.5)],
)
def test_zipf_routing_reproduces_the_serving_fit(ep, busiest, typical):
    rng = np.random.default_rng(0)
    rank0, mean = [], []
    for _ in range(600):
        distinct = _distinct_per_rank(_draw(rng, 32, ep), 512, ep)
        rank0.append(distinct[0])
        mean.append(sum(distinct) / ep)
    assert sum(rank0) / len(rank0) == pytest.approx(busiest, abs=1.0)
    assert sum(mean) / len(mean) == pytest.approx(typical, abs=1.0)


@pytest.mark.parametrize(("num_experts", "topk", "ep"), [(512, 10, 3), (512, 10, 0), (512, 0, 2), (8, 9, 1)])
def test_zipf_routing_rejects_layouts_it_cannot_shard(num_experts, topk, ep):
    with pytest.raises(ValueError, match="zipf routing needs"):
        _draw(np.random.default_rng(0), 4, ep, num_experts=num_experts, topk=topk)
