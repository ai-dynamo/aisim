# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_vllm_instrumented_scheduler.py at
# 77723136624bbcb3270725443f9026dcd6f45d27: the cases of the grid and of the warm-up plan and their expected values.
# See THIRD_PARTY_NOTICES.md.

"""CPU-only checks of ``runtime/vllmbench_grid.py``: which points a vLLM self-benchmark measures, and why.

No vLLM, no torch and no engine. An engine is a ``limits`` and a ``cache`` record here, and vLLM's rule for cutting
the prefill of a hybrid layout is a function that the test writes. ``RECORDED`` holds small plans that the methods
of the scheduler gave inside vLLM 0.35.0, with its own cutting rule, before the planning left the scheduler.
"""

from __future__ import annotations

import copy
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import pytest
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import selfbench_grid as core_grid
from collector.fpm_forward.runtime import vllmbench_grid as grid

pytestmark = pytest.mark.unit

RUNTIME = Path(grid.__file__).parent

CAPS = {
    "prefill_new_token_samples": 64,
    "prefill_cached_token_samples": 16,
    "prefill_batch_size_samples": 3,
    "decode_context_token_samples": 128,
    "decode_batch_size_samples": 128,
    "decode_max_batch_size": None,
}


def _manager(block_tokens: int | None = 16, **facts) -> dict:
    return {
        "type": "FullAttentionManager",
        "block_tokens": block_tokens,
        "cross_attention": False,
        "admission_cap": None,
        "ring_blocks": None,
        "mamba_mode": None,
        "checkpoint_blocks": 0,
        "speculative_blocks": 0,
        "state_role": None,
    } | facts


def _state(block_tokens: int = 16, **facts) -> dict:
    return _manager(block_tokens, **{"type": "MambaManager", "mamba_mode": "align"} | facts)


def _inputs(
    phases,
    *,
    points: list | None = None,
    caps: dict | None = None,
    blocks: int = 63,
    watermark: int = 0,
    block_tokens: int = 16,
    managers: list | None = None,
    model_length: int = 256,
    scheduled: int = 10_000,
    running: int = 10_000,
    prefill_sizes=(),
    decode_sizes=(),
    strategy: str = "none",
    ranks: int = 1,
    repeats: int = 3,
    decode_context: str = "auto",
    splits: list | None = None,
    **cache,
) -> dict:
    """The inputs of one plan. ``points`` are the coordinates of a points file for the one phase that runs."""
    phases = [phases] if isinstance(phases, str) else list(phases)
    manifest = None
    if points is not None:
        manifest = {"schema_version": 1, "prefill": [], "decode": []} | {phases[0]: [list(entry) for entry in points]}
    return {
        "workload": {
            "phases": phases,
            "source": "generated" if points is None else "manifest",
            "caps": CAPS | (caps or {}),
            "imbalanced": False,
            "manifest": manifest,
            "decode_context": decode_context,
            "decode_repeats": repeats,
            "ranks": ranks,
        },
        "limits": {
            "max_model_len": model_length,
            "max_num_scheduled_tokens": scheduled,
            "max_num_running_reqs": running,
            "usable_blocks_without_watermark": blocks,
            "usable_blocks_with_watermark": blocks - watermark,
        },
        "cache": {
            "block_tokens": block_tokens,
            "hash_block_tokens": block_tokens,
            "cache_block_tokens": block_tokens,
            "prefix_caching": True,
            "lookahead_tokens": 0,
            "prefix_proof_tokens": 0,
            "minimum_tail_tokens": 0,
            "long_prefill_token_threshold": 0,
            "block_aligned_split": False,
            "managers": [_manager(block_tokens)] if managers is None else managers,
        }
        | cache,
        "graphs": {
            "prefill_mode": "PIECEWISE" if prefill_sizes else "NONE",
            "decode_mode": "FULL" if decode_sizes else "NONE",
            "prefill_sizes": list(prefill_sizes),
            "decode_sizes": list(decode_sizes),
        },
        "splits": splits,
        "warmup": {"strategy": strategy, "skip_reason": None},
    }


def _decode(**settings) -> dict:
    return _inputs("decode", **{"decode_sizes": (8,)} | settings)


def _prefill(**settings) -> dict:
    """The engine of most prefill cases: 40 tokens a step, 8 requests, prompts below 128 tokens, blocks of 8."""
    small = {"block_tokens": 8, "model_length": 128, "scheduled": 40, "running": 8, "prefill_sizes": (8, 16)}
    return _inputs("prefill", **small | settings)


def _coordinates(planned: grid.Plan, phase: str | None = None) -> list[tuple[int, int, int]]:
    return [
        (point["batch_size"], point["total_prefill_tokens"], point["total_kv_read_tokens"])
        for point in planned.points
        if phase in (None, point["point_type"])
    ]


def _contexts(planned: grid.Plan, batch_size: int) -> list[int]:
    return [total for batch, _, total in _coordinates(planned) if batch == batch_size]


def _fits(inputs: dict) -> bool:
    """Whether the engine takes the one point of a points file."""
    try:
        return len(grid.plan(inputs).points) == 1
    except ValueError as error:
        assert "[0]: explicit benchmark point is infeasible" in str(error)
        return False


# ---------------------------------------------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------------------------------------------


def test_totals_are_split_evenly_and_exactly():
    assert grid.balanced_split(513, 4) == [(129, 1), (128, 3)]
    assert grid.balanced_split(512, 4) == [(128, 4)]
    assert grid.expanded(grid.balanced_split(40, 3, 8)) == [16, 16, 8]
    assert grid.expanded(grid.balanced_split(10, 3)) == [4, 3, 3]


@pytest.mark.parametrize(
    ("total", "count", "unit"), [(3, 4, 1), (17, 2, 8), (8, 2, 8), (0, 1, 1), (4, 0, 1), (4, 1, 0)]
)
def test_a_total_that_cannot_be_split_is_refused(total, count, unit):
    with pytest.raises(ValueError, match="cannot split"):
        grid.balanced_split(total, count, unit)


def test_two_splits_are_paired_in_the_order_of_the_request_slots():
    for total, cached_blocks, batch in ((17, 9, 4), (16, 8, 4), (23, 25, 7), (5, 5, 5), (9, 2, 2)):
        new, cached = grid.balanced_split(total, batch), grid.balanced_split(cached_blocks * 8, batch, 8)
        pairs = [(left, right) for left, right, count in grid._paired(new, cached) for _ in range(count)]
        assert pairs == list(zip(grid.expanded(new), grid.expanded(cached), strict=True))


def test_the_coordinate_of_a_decode_point_is_what_its_measured_step_reads():
    # A one-token context cannot be admitted one token short, so it reads two tokens at the measured step.
    assert grid.steady_decode_tokens(24, 24) == grid.steady_decode_tokens(24, 32) == 48
    assert grid.steady_decode_tokens(1, 1) == 2
    for batch in (1, 3, 8):
        for total in range(batch, 6 * batch):
            contexts = grid.expanded(grid.balanced_split(total, batch))
            assert grid.steady_decode_tokens(batch, total) == sum(max(context, 2) for context in contexts)
            assert grid.steady_decode_tokens(batch, total) == max(total, 2 * batch)


# ---------------------------------------------------------------------------------------------------------------
# Decode: what fits, and the axes
# ---------------------------------------------------------------------------------------------------------------


def test_decode_batches_are_sized_from_the_padded_allocation():
    planned = grid.plan(_decode())

    batches = {batch for batch, _, _ in _coordinates(planned)}
    assert {8, 9, 16, 32, 63} <= batches
    assert max(batches) == 63
    for batch, _, total in _coordinates(planned):
        # The measured step writes behind the context, so a context of 16 tokens takes two blocks of 16.
        assert sum(-(-(max(c, 2) + 1) // 16) for c in grid.expanded(grid.balanced_split(total, batch))) <= 63


@pytest.mark.parametrize(
    ("largest", "engine"),
    [
        # Two blocks for 16 tokens and the one behind them: 99 // 2.
        (49, {"blocks": 99}),
        # 2 + 1 blocks in two groups that share one pool: 99 // 3.
        (33, {"blocks": 99, "managers": [_manager(16), _manager(32)]}),
        # The watermark stays free, for a batch of one as well: (99 - 3) // 2.
        (48, {"blocks": 99, "watermark": 3}),
        # The benchmark sends no encoder tokens, so cross attention takes nothing.
        (49, {"blocks": 99, "managers": [_manager(16), _manager(16, cross_attention=True)]}),
        # Without a manager the block size of the scheduler counts.
        (49, {"blocks": 99, "managers": []}),
        (49, {"blocks": 99, "managers": [_manager(None)]}),
    ],
)
def test_the_pool_bounds_a_decode_point(largest, engine):
    assert _fits(_decode(points=[(largest, largest * 16)], **engine))
    assert not _fits(_decode(points=[(largest + 1, (largest + 1) * 16)], **engine))


def test_a_single_decode_request_leaves_the_watermark_free():
    assert _fits(_decode(points=[(1, 31)], blocks=5, watermark=3))
    assert not _fits(_decode(points=[(1, 32)], blocks=5, watermark=3))


def test_a_decode_point_keeps_two_positions_below_the_model_length():
    assert _fits(_decode(points=[(1, 6)], model_length=8))
    assert not _fits(_decode(points=[(1, 7)], model_length=8))
    assert max(_contexts(grid.plan(_decode(model_length=8)), 1), default=None) is None  # 8 is the smallest graph size
    assert max(_contexts(grid.plan(_decode(model_length=8, decode_sizes=(1,))), 1)) == 6


def test_state_groups_count_their_turnover_and_the_prefill_checkpoint():
    managers = [_state(1536, checkpoint_blocks=1) for _ in range(3)] + [_manager(12288)]
    engine = {"blocks": 2144, "block_tokens": 12288, "managers": managers, "model_length": 1048576, "running": 32}
    context = 1048573
    # 86 blocks of attention and three for each state group.
    assert grid.blocks_per_request(_decode(**engine)["cache"], context + 1) == 95
    assert _fits(_decode(points=[(22, 22 * context)], **engine))
    assert not _fits(_decode(points=[(23, 23 * context)], **engine))


def test_the_common_limits_of_the_ranks_give_one_large_grid():
    # The limits of four ranks of which two had a smaller pool. Each rank planning alone differed at the 20th point.
    sizes = [1, 2, 4, *range(8, 257, 8), *range(272, 513, 16)]
    planned = grid.plan(
        _decode(blocks=5485, block_tokens=64, model_length=351104, scheduled=8192, running=1024, decode_sizes=sizes)
    )

    assert len(planned.points) == 1266
    assert planned.points[18]["total_kv_read_tokens"] == 351039
    assert [point["benchmark_id"] for point in planned.points] == list(range(1, 1267))


def test_the_contexts_of_a_batch_double_up_to_the_exact_maximum():
    planned = grid.plan(_decode())
    # 9 and 16 tokens over 9 requests both measure 18, so they are one point.
    assert _contexts(planned, 9) == [18, 32, 64, 128, 256, 512, 999]


def test_totals_below_two_tokens_a_request_become_one_point():
    planned = grid.plan(_decode(decode_sizes=(1, 24)))
    for batch in (1, 24):
        contexts = _contexts(planned, batch)
        assert contexts[0] == 2 * batch
        assert contexts == sorted(set(contexts))
        assert all(grid.steady_decode_tokens(batch, total) == total for total in contexts)


def test_the_shortest_model_lengths():
    assert _contexts(grid.plan(_decode(model_length=4, decode_sizes=(4,))), 4) == [8]
    for length in (1, 2, 3):
        planned = grid.plan(_decode(model_length=length))
        assert planned.points == ()
        assert planned.missing_phases == ("decode",)


def test_the_decode_caps_cut_both_axes_evenly():
    caps = {"decode_batch_size_samples": 4, "decode_context_token_samples": 3}
    whole = grid.plan(_decode(decode_sizes=range(1, 64)))
    planned = grid.plan(_decode(decode_sizes=range(1, 64), caps=caps))

    assert sorted({batch for batch, _, _ in _coordinates(planned)}) == [1, 22, 42, 63]
    for batch in (1, 22, 42, 63):
        contexts, all_contexts = _contexts(planned, batch), _contexts(whole, batch)
        assert len(contexts) <= 3
        assert (contexts[0], contexts[-1]) == (all_contexts[0], all_contexts[-1])


def test_the_batch_cap_ends_the_decode_axis_and_is_named_as_its_limit():
    planned = grid.plan(_decode(caps={"decode_max_batch_size": 20}))
    reasons = {point["batch_size"]: point["sample_reasons"] for point in planned.points}
    assert reasons == {
        8: ["capture"],
        9: ["post_capture", "eager_tail", "geometric_tail"],
        16: ["eager_tail", "geometric_tail"],
        20: ["eager_tail", "engine_limit"],
    }


def test_decode_graph_sizes_above_the_request_limit_do_not_count():
    small, unfiltered = _decode(running=6, decode_sizes=(1, 2, 4)), _decode(running=6, decode_sizes=(1, 2, 4, 8, 16))
    assert grid.plan(small).points == grid.plan(unfiltered).points
    assert grid.plan(unfiltered).points[-1]["sample_reasons"] == ["eager_tail", "engine_limit"]


# ---------------------------------------------------------------------------------------------------------------
# Prefill: what fits, and the axes
# ---------------------------------------------------------------------------------------------------------------


def test_the_prefill_axis_has_both_sides_of_each_graph_size():
    planned = grid.plan(_prefill())

    assert {total for _, total, _ in _coordinates(planned)} == {8, 9, 16, 17, 32, 40}
    reasons = {point["total_prefill_tokens"]: point["sample_reasons"] for point in planned.points}
    assert reasons[8] == ["capture"]
    assert reasons[9] == ["post_capture"]
    assert reasons[17] == ["post_capture", "eager_tail", "geometric_tail"]
    assert reasons[32] == ["eager_tail", "geometric_tail"]
    assert reasons[40] == ["eager_tail", "engine_limit"]


def test_without_graphs_the_prefill_axis_doubles():
    planned = grid.plan(_prefill(prefill_sizes=(), scheduled=10))
    reasons = {point["total_prefill_tokens"]: point["sample_reasons"] for point in planned.points}
    assert sorted(reasons) == [1, 2, 4, 8, 10]
    assert reasons[4] == ["cudagraph_disabled", "geometric_axis"]
    assert reasons[10] == ["cudagraph_disabled", "engine_limit"]


def test_larger_prefill_points_run_first():
    order = [(new, batch, cached) for batch, new, cached in _coordinates(grid.plan(_prefill(blocks=511)))]
    assert order == sorted(order, reverse=True)


def test_the_prefill_caps_cut_the_axes():
    caps = {"prefill_new_token_samples": 4, "prefill_cached_token_samples": 3, "prefill_batch_size_samples": 1}
    planned = grid.plan(_prefill(blocks=511, prefill_sizes=range(1, 41), caps=caps))

    assert sorted({total for _, total, _ in _coordinates(planned)}) == [1, 14, 27, 40]
    assert {batch for batch, _, _ in _coordinates(planned)} == {1}
    for total in (1, 14, 27, 40):
        cached = [kv for _, new, kv in _coordinates(planned) if new == total]
        assert len(cached) <= 3
        assert cached[0] == (128 - 1 - total) // 8 * 8
        assert cached[-1] == 0


def test_cached_tokens_double_in_whole_blocks_up_to_the_exact_maximum():
    def cached(samples: int) -> list[int]:
        planned = grid.plan(_prefill(running=3, caps={"prefill_cached_token_samples": samples}))
        return sorted(kv for batch, total, kv in _coordinates(planned) if (batch, total) == (3, 16))

    assert cached(16) == [0, 24, 32, 64, 128, 256, 360]
    assert cached(4) == [0, 32, 128, 360]


def test_cached_tokens_come_in_the_units_of_a_cache_hit_and_not_in_the_blocks_of_the_smallest_group():
    """The five KV groups of DeepSeek-V4, whose prefix cache hits whole blocks of 256 tokens only."""
    layout = {
        "block_tokens": 256,
        "managers": [_manager(size) for size in (256, 256, 64, 8, 4)],
        "model_length": 8192,
        "scheduled": 2048,
        "blocks": 10_000,
    }
    planned = grid.plan(_prefill(**layout))

    cached = [(batch, total) for batch, _, total in _coordinates(planned) if total]
    assert len(cached) > 10
    assert all(length % 256 == 0 for batch, total in cached for length, _ in grid.balanced_split(total, batch, 256))
    # A points file may ask for no other length: the engine could never read it from its cache.
    assert _fits(_prefill(**layout, points=[(4, 64, 4 * 2048)]))
    assert not _fits(_prefill(**layout, points=[(4, 64, 4 * 2096)]))


def test_without_a_prefix_cache_nothing_is_cached():
    planned = grid.plan(_prefill(prefix_caching=False))
    assert planned.points
    assert {cached for _, _, cached in _coordinates(planned)} == {0}


def test_the_first_batch_sizes_are_kept():
    def batches(samples: int) -> list[int]:
        # Seven blocks of eight tokens and ten new tokens: seven requests are the most.
        planned = grid.plan(_prefill(blocks=7, scheduled=10, caps={"prefill_batch_size_samples": samples}))
        return sorted({batch for batch, total, _ in _coordinates(planned) if total == 10})

    assert batches(1) == [1]
    assert batches(3) == [1, 2, 4]
    assert batches(4) == [1, 2, 4, 7]
    assert batches(9) == [1, 2, 4, 7]


def test_a_batch_size_can_fit_where_a_smaller_one_does_not():
    planned = grid.plan(_prefill(model_length=5, scheduled=8))
    assert sorted({batch for batch, total, _ in _coordinates(planned) if total == 8}) == [2, 4, 8]


def test_a_long_prefill_is_cut_by_the_threshold_and_is_no_point():
    engine = {"blocks": 511, "long_prefill_token_threshold": 16}
    assert _fits(_prefill(points=[(2, 32, 0)], **engine))
    assert not _fits(_prefill(points=[(1, 32, 0)], **engine))


def test_a_single_prefill_request_may_use_the_watermark():
    assert _fits(_prefill(points=[(1, 40, 0)], blocks=5, watermark=1))
    assert not _fits(_prefill(points=[(2, 40, 0)], blocks=6, watermark=1))


def test_lookahead_tokens_take_blocks():
    assert _fits(_prefill(points=[(1, 40, 0)], blocks=5))
    assert not _fits(_prefill(points=[(1, 40, 0)], blocks=5, lookahead_tokens=1))


def test_the_tokens_that_prove_a_cache_hit_are_not_measured():
    # A drafter whose cache lookup drops the last block: eight tokens of the prompt only prove the hit.
    drops_a_block = {"prefix_proof_tokens": 8, "minimum_tail_tokens": 8}

    def cached(total: int) -> list[int]:
        planned = grid.plan(_prefill(prefill_sizes=(8,), scheduled=total, **drops_a_block))
        return sorted(kv for batch, new, kv in _coordinates(planned) if (batch, new) == (1, total))

    assert cached(8) == [0]
    # The seed prompt, the prefix and the proof, must fit below the model length too: 112 + 8 + 1 <= 128.
    assert cached(9)[-1] == 112
    assert not _fits(_prefill(points=[(2, 17, 16)], **drops_a_block))
    assert _fits(_prefill(points=[(2, 18, 16)], **drops_a_block))


def test_the_seed_of_a_cached_prefix_is_allocated_without_the_admission_cap():
    window = {"managers": [_manager(8, admission_cap=2)], "blocks": 4}
    assert _fits(_prefill(points=[(1, 8, 32)], **window))
    assert not _fits(_prefill(points=[(1, 8, 40)], **window))
    assert _fits(_prefill(points=[(1, 40, 0)], **window))


# ---------------------------------------------------------------------------------------------------------------
# Block arithmetic
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("manager", "tokens", "options", "blocks"),
    [
        (_manager(16), 17, {}, 2),
        (_manager(16, admission_cap=4), 160, {}, 10),
        (_manager(16, admission_cap=4), 160, {"admission_cap": True}, 4),
        (_manager(16, ring_blocks=1), 160, {}, 10),
        (_manager(16, ring_blocks=1), 160, {"admission_cap": True}, 1),
        # An aligned state group holds the old and the new state, and a checkpoint of the prefill.
        (_state(16), 160, {}, 2),
        (_state(16, checkpoint_blocks=1, speculative_blocks=2), 160, {"admission_cap": True}, 5),
        # A parked chain below its first block boundary holds the live state alone.
        (_state(16, checkpoint_blocks=1, speculative_blocks=2), 15, {"resident_chain": True}, 3),
        (_state(16, checkpoint_blocks=1, speculative_blocks=2), 16, {"resident_chain": True}, 5),
        # Another mode keeps one state in a block as long as the model.
        (_state(4096, mamba_mode="none", speculative_blocks=2), 160, {}, 3),
        (_manager(16, cross_attention=True), 160, {}, 0),
    ],
)
def test_blocks_of_one_request(manager, tokens, options, blocks):
    cache = _decode(managers=[manager])["cache"]
    assert grid.blocks_per_request(cache, tokens, **options) == blocks
    with_attention = _decode(managers=[_manager(16), manager])["cache"]
    assert grid.blocks_per_request(with_attention, tokens, **options) == blocks + -(-tokens // 16)


def test_tail_blocks_of_a_request_that_borrows_a_chain():
    def tail(context: int, *managers: dict) -> int:
        return grid.shadow_tail_blocks(_decode(managers=list(managers))["cache"], context, 3)

    assert [tail(context) for context in (32, 27, 28, 29)] == [1, 1, 1, 2]
    assert [tail(context, _manager(16)) for context in (32, 27, 28, 29)] == [1, 1, 1, 2]
    # A recurrent group also owns the state in front of its first token.
    for role in ("random", "hybrid_live"):
        assert tail(32, _state(16, state_role=role)) == 2
    assert tail(32, _state(16)) == 1
    # A circular table is private as a whole, whatever its state role.
    assert tail(255, _state(4, ring_blocks=1, state_role="hybrid_live")) == 1
    # A sliding window keeps a table by position.
    assert tail(32, _manager(16, admission_cap=4)) == 1


@pytest.mark.parametrize("seed", range(40))
def test_the_tail_bound_holds_for_every_context(seed):
    rng = random.Random(seed)
    managers = [
        rng.choice(
            [
                _manager(rng.choice([4, 16])),
                _state(rng.choice([4, 16]), state_role=rng.choice([None, "random", "hybrid_live"])),
            ]
        )
        for _ in range(rng.randint(0, 3))
    ]
    cache, repeats = _decode(managers=managers)["cache"], rng.randint(1, 20)
    bound = grid._shadow_tail_bound(cache, repeats)
    assert all(grid.shadow_tail_blocks(cache, context, repeats) <= bound for context in range(1, 200))


def test_native_prefills_count_admission_and_the_repeated_steps():
    # 511 prefilled tokens, the admission and three steps: 33 blocks of 16, and a window that stops at four.
    inputs = _decode(model_length=1024, managers=[_manager(16), _manager(4, admission_cap=4)])
    assert grid.native_required_blocks(inputs, [(511, 1)]) == 37
    # Near the model length fewer steps are repeated: 1021 + 1 + 1 tokens are 64 blocks, and 1025 would be 65.
    assert grid.native_required_blocks(_decode(model_length=1024), [(1021, 1)]) == 64


@pytest.mark.parametrize("modes", [("none",), ("align",), ("align", "align")])
def test_native_prefills_count_the_state_groups(modes):
    states = [
        _state(16, checkpoint_blocks=1) if mode == "align" else _state(4096, mamba_mode="none", speculative_blocks=2)
        for mode in modes
    ]
    inputs = _decode(model_length=4096, managers=[_manager(16), *states])
    # Each request: its attention blocks and three for each state group. Each aligned group one more for the point.
    state_blocks = 3 * len(modes)
    expected = (3 + state_blocks) + (1 + state_blocks) + modes.count("align")
    assert grid.native_required_blocks(inputs, [(31, 1), (12, 1)]) == expected


# ---------------------------------------------------------------------------------------------------------------
# Hybrid layouts: the answers of the engine
# ---------------------------------------------------------------------------------------------------------------


def _record(inputs: dict, ask) -> tuple[grid.Plan, dict]:
    """What the engine does: a first plan that asks, and the inputs with the answers in them."""
    recorder = grid.SplitRecorder(ask)
    first = grid.plan(inputs, splits=recorder)
    return first, inputs | {"splits": recorder.record()}


def _hybrid(**settings) -> dict:
    engine = {"block_aligned_split": True, "managers": [_manager(8), _state(8)], "blocks": 511}
    return _prefill(**engine | settings)


def _cut_at_blocks(new: int, cached: int) -> bool:
    """Eight-token blocks: a prefill that crosses a boundary runs in one step only when it ends on one."""
    return (new + cached) // 8 == cached // 8 or (new + cached) % 8 == 0


def test_a_hybrid_layout_plans_the_same_points_from_the_recorded_answers():
    first, inputs = _record(_hybrid(), _cut_at_blocks)

    assert inputs["splits"] == sorted(inputs["splits"])
    assert {whole for *_, whole in inputs["splits"]} == {True, False}
    again = grid.plan(json.loads(json.dumps(inputs)))
    assert again.points == first.points
    assert again.digest == first.digest
    for batch, new, cached in _coordinates(again):
        lengths = zip(
            grid.expanded(grid.balanced_split(new, batch)),
            grid.expanded(grid.balanced_split(cached, batch, 8)) if cached else [0] * batch,
            strict=True,
        )
        assert all(_cut_at_blocks(*pair) for pair in lengths)


def test_a_question_without_a_recorded_answer_is_refused():
    _, inputs = _record(_hybrid(), _cut_at_blocks)
    new, cached, _ = inputs["splits"].pop(0)
    with pytest.raises(ValueError, match=f"splits: no answer is recorded for {new} new tokens behind {cached} cached"):
        grid.plan(inputs)


def test_the_engine_is_asked_each_question_once_and_not_about_a_cut_prefill():
    asked = []

    def ask(new, cached):
        asked.append((new, cached))
        return True

    _record(_hybrid(long_prefill_token_threshold=16), ask)
    assert len(asked) == len(set(asked))
    assert max(new for new, _ in asked) == 16


@pytest.mark.parametrize(("total", "runs"), [(512, True), (768, False)])
def test_a_point_that_the_engine_would_cut_is_refused(total, runs):
    # Four prompts of 192 tokens first run 128 tokens each.
    inputs = _hybrid(points=[(4, total, 0)], scheduled=1024, model_length=1024, blocks=1023)
    if runs:
        assert _coordinates(_record(inputs, lambda new, cached: new <= 128)[0]) == [(4, total, 0)]
    else:
        with pytest.raises(ValueError, match=r"prefill\[0\].*infeasible"):
            _record(inputs, lambda new, cached: new <= 128)


def test_whole_block_totals_join_the_axis_before_its_cap():
    def totals(samples: int, sizes) -> list[int]:
        inputs = _hybrid(prefill_sizes=sizes, caps={"prefill_new_token_samples": samples})
        return sorted({total for _, total, _ in _coordinates(_record(inputs, lambda new, cached: True)[0])})

    assert totals(64, (1, 40)) == [1, 2, 16, 24, 32, 40]
    assert len(totals(4, range(1, 41))) == 4


def test_an_engine_that_cuts_everything_leaves_no_prefill_point():
    planned, inputs = _record(_hybrid(), lambda new, cached: False)
    assert planned.points == ()
    assert planned.missing_phases == ("prefill",)
    assert grid.plan(inputs).missing_phases == ("prefill",)


# ---------------------------------------------------------------------------------------------------------------
# Order, ids and the form of the block
# ---------------------------------------------------------------------------------------------------------------


def test_prefill_runs_before_decode_and_ids_follow_the_order():
    both = _inputs(
        ("prefill", "decode"), block_tokens=8, model_length=128, scheduled=40, running=8, prefill_sizes=(8, 16),
        decode_sizes=(1, 2, 4, 8),
    )  # fmt: skip
    planned = grid.plan(both)

    types = [point["point_type"] for point in planned.points]
    first_decode = types.index("decode")
    assert set(types[:first_decode]) == {"prefill"}
    assert set(types[first_decode:]) == {"decode"}
    assert [point["benchmark_id"] for point in planned.points] == list(range(1, len(types) + 1))
    assert planned.digest == core_grid.grid_digest(planned.points)
    # Each phase is what it is alone.
    for phase in ("prefill", "decode"):
        alone = grid.plan(both | {"workload": both["workload"] | {"phases": [phase]}})
        assert _coordinates(alone) == _coordinates(planned, phase)


@pytest.mark.parametrize(
    ("engine", "missing"),
    [
        ({}, ()),
        ({"model_length": 3}, ("decode",)),
        ({"blocks": 0}, ("prefill", "decode")),
        # Every prefill is cut by the threshold but for one token, and that one needs a graph size to be a candidate.
        ({"long_prefill_token_threshold": 1, "prefill_sizes": (8,), "running": 1}, ("prefill",)),
    ],
)
def test_a_phase_without_a_point_is_named(engine, missing):
    assert grid.plan(_inputs(("prefill", "decode"), **engine)).missing_phases == missing


def test_the_grid_block_has_the_form_of_the_contract():
    inputs = _decode(strategy="shared_chains", ranks=2, blocks=100, model_length=4096, running=16, decode_sizes=(1, 8))
    before = copy.deepcopy(inputs)
    block = grid.grid(inputs)

    assert inputs == before
    assert list(block) == [
        "points", "digest", "source", "rules", "inputs", "expected_points", "missing_phases", "excluded",
    ]  # fmt: skip
    assert block["rules"] == {"name": "aisim_vllmbench_grid", "version": 1}
    assert block["inputs"] == inputs
    assert block["expected_points"] == len(block["points"])
    assert json.loads(json.dumps(block)) == block
    assert grid.grid(json.loads(json.dumps(inputs))) == block
    for point in block["points"]:
        assert list(point) == [
            "point_type", "benchmark_id", "batch_size", "total_prefill_tokens", "total_kv_read_tokens",
            "sample_reasons",
        ]  # fmt: skip
    # The contract's own reader of the block, without the rules of a backend.
    request = {"workload": {"phases": ["decode"], "points": {"source": "generated"}}}
    contract._check_grid({key: value for key, value in block.items() if key != "points"}, request, None)


# ---------------------------------------------------------------------------------------------------------------
# Warm-up with shared chains
# ---------------------------------------------------------------------------------------------------------------


def _warmed(points, **settings) -> grid.Plan:
    engine = {"strategy": "shared_chains", "model_length": 8192, "blocks": 10**6, "decode_sizes": ()}
    return grid.plan(_decode(points=points, **engine | settings))


def test_a_chain_holds_the_longest_context_the_admission_and_the_repeated_steps():
    planned = _warmed([(4, 4 * 1000), (4, 4 * 10), (2, 2 * 50)])
    assert planned.depths == {(4, None): 1004, (2, None): 54}
    assert planned.depth(4, 40) == planned.depth(4, 4000) == 1004
    assert all(planned.covers(batch, total) for batch, _, total in _coordinates(planned))
    assert _warmed([(4, 4000)], repeats=7).depth(4, 4000) == 1008


def test_chains_leave_room_for_the_private_tails():
    # 63 blocks for each of four chains fill this pool. Without the tails the requests could not be injected.
    planned = _warmed([(4, 4 * 1000)], blocks=252)
    depth = planned.depth(4, 4000)
    assert 8 < depth < 1004
    # One tail block for each request at 999 tokens, and 95 percent of the pool.
    assert (-(-depth // 16) + 1) * 4 <= int(252 * 0.95) < (-(-(depth + 1) // 16) + 1) * 4
    assert not planned.covers(4, 4000)
    assert planned.fallbacks == ()
    # Each of several ranks must build the same chains, so more of the pool stays free. Among the generated contexts
    # some take two tail blocks: 51 blocks and two, four times, are 212 of int(252 * 0.85) = 214.
    engine = {"blocks": 252, "model_length": 8192, "running": 8, "decode_sizes": (4,)}
    generated = _decode(strategy="shared_chains", ranks=2, caps={"decode_max_batch_size": 4}, **engine)
    assert grid.plan(generated).depth(4, 0) == 51 * 16


@pytest.mark.parametrize(("context", "depth"), [(2, 6), (10, 8)])
def test_a_stage_that_does_not_fit_at_the_depth_floor_is_not_built(context, depth):
    # Four chains of one block fit, and four tail blocks more do not.
    planned = _warmed([(4, 4 * context)], blocks=7)
    assert planned.depths == {(4, None): 0}
    assert not planned.covers(4, 4 * context)
    assert _coordinates(planned) == [(4, 0, 4 * context)]
    assert planned.fallbacks == (
        {
            "batch_size": 4,
            "total_kv_read_tokens": None,
            "depth": depth,
            "required_blocks": 8,
            "usable_blocks": 7,
        },
    )
    fitting = _warmed([(4, 4 * context)], blocks=12)
    assert fitting.covers(4, 4 * context)
    assert fitting.fallbacks == ()


def test_the_model_length_caps_the_chain():
    # A chain of 125 tokens would be ended by the length stop when its prefill completes.
    planned = _warmed([(1, 126)], model_length=128)
    assert planned.depth(1, 126) == 124
    assert not planned.covers(1, 126)
    assert _warmed([(1, 121)], model_length=128).covers(1, 121)


@pytest.mark.parametrize("context", [12, 13, 14, 15])
def test_the_deepest_point_of_a_stage_is_covered_at_a_block_boundary(context):
    planned = _warmed([(1, context + 1)])
    assert planned.depth(1, context + 1) >= context + 1 + 3
    assert planned.covers(1, context + 1)


def test_a_long_context_of_a_hybrid_model_keeps_its_real_state():
    managers = [_state(1536, checkpoint_blocks=1) for _ in range(3)] + [_manager(12288)]
    engine = {"blocks": 2144, "block_tokens": 12288, "managers": managers, "model_length": 1048576}
    planned = _warmed([(8, 8 * 1_000_000)], **engine)
    assert grid.blocks_per_request(planned.inputs["cache"], 1_000_004, resident_chain=True) == 91
    assert planned.depth(8, 8_000_000) == 1_000_004
    assert planned.covers(8, 8_000_000)


def test_the_tail_is_reserved_at_the_length_of_the_admission():
    # At 33 tokens the request is admitted at 32, where a recurrent group reads the state of the block before.
    managers = [_manager(16), _state(16, mamba_mode="none", state_role="hybrid_live")]
    cache = _decode(managers=managers)["cache"]
    assert grid.shadow_tail_blocks(cache, 32, 3) == 3
    assert grid.shadow_tail_blocks(cache, 33, 4) == 2
    # Three blocks for each group and three of the tail, four times, are 36, and 95 percent of the pool are 35.
    planned = _warmed([(4, 4 * 33)], blocks=37, managers=managers)
    assert planned.depth(4, 132) == 32
    assert not planned.covers(4, 132)


def test_a_stage_needs_two_request_slots_for_each_request():
    planned = _warmed([(4, 40), (3, 30)], running=7)
    assert planned.depths == {(3, None): 14}
    assert planned.depth(4, 40) == 0
    # Points with a real state run first, each group from the largest batch size and context down.
    assert _coordinates(planned) == [(3, 0, 30), (4, 0, 40)]


def test_the_trimmed_depth_is_that_of_a_step_by_step_search():
    rng = random.Random(7)
    for _ in range(200):
        managers = [_manager(rng.choice([4, 16]))] + rng.choice(
            [[], [_state(16, checkpoint_blocks=1, state_role="random")], [_manager(8, admission_cap=3)]]
        )
        batch, context, blocks = rng.randint(1, 5), rng.randint(2, 400), rng.randint(20, 400)
        inputs = _decode(
            points=[(batch, batch * context)], strategy="shared_chains", managers=managers, blocks=blocks,
            model_length=1024,
        )  # fmt: skip
        try:
            planned = grid.plan(inputs)
        except ValueError:
            continue
        cache = inputs["cache"]
        tail = min(grid._shadow_tail_bound(cache, 3), grid.shadow_tail_blocks(cache, max(1, context - 1), 3))

        def need(depth, cache=cache, tail=tail, batch=batch):
            return (grid.blocks_per_request(cache, depth, admission_cap=True, resident_chain=True) + tail) * batch

        depth = context + 4
        while depth > 8 and need(depth) > int(blocks * 0.95):
            depth -= 1
        assert planned.depth(batch, batch * context) == (depth if need(depth) <= blocks else 0)


# ---------------------------------------------------------------------------------------------------------------
# Warm-up with native prefills
# ---------------------------------------------------------------------------------------------------------------


def _native(points, **settings) -> grid.Plan:
    return _warmed(points, **{"strategy": "native_exact_context"} | settings)


def test_each_native_point_is_priced_on_its_own():
    planned = _native([(2, 2 * 31), (2, 2 * 17), (2, 2 * 2)], blocks=4)
    # 30 prefilled tokens and four more take three blocks for each request; 16 and four more take two.
    assert planned.depths == {(2, 62): 0, (2, 34): 16, (2, 4): 1}
    assert not planned.covers(2, 62)
    assert planned.covers(2, 34)
    assert planned.covers(2, 4)
    assert _coordinates(planned) == [(2, 0, 34), (2, 0, 4), (2, 0, 62)]
    assert planned.fallbacks == (
        {"batch_size": 2, "total_kv_read_tokens": 62, "depth": 30, "required_blocks": 6, "usable_blocks": 4},
    )


def test_native_prefills_need_no_second_request_slot_and_end_below_the_model_length():
    assert _native([(4, 40)], running=4).covers(4, 40)
    assert _native([(1, 126)], model_length=128).depth(1, 126) == 125


# ---------------------------------------------------------------------------------------------------------------
# Points without a real state that a run must not measure
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("why", ["ranks", "request"])
@pytest.mark.parametrize("strategy", ["shared_chains", "native_exact_context"])
def test_points_without_a_real_state_are_left_out_and_reported(strategy, why):
    engine = {"strategy": strategy, "blocks": 40, "model_length": 1024, "running": 16, "decode_sizes": (1, 2, 4)}
    kept_apart = {"ranks": 2} if why == "ranks" else {"decode_context": "real"}
    synthetic_too = grid.plan(_decode(**engine | ({"ranks": 1})))
    planned = grid.plan(_decode(**engine | kept_apart))

    assert synthetic_too.excluded == ()
    assert planned.points
    assert all(planned.covers(batch, total) for batch, _, total in _coordinates(planned))
    left_out = [point for point in _coordinates(synthetic_too) if point not in _coordinates(planned)]
    (entry,) = planned.excluded
    assert entry["phase"] == "decode"
    assert entry["reason"] == "state_preparation_unavailable"
    assert entry["count"] == len(left_out)
    assert entry["bounds"] == {
        "batch_size": [min(p[0] for p in left_out), max(p[0] for p in left_out)],
        "total_kv_read_tokens": [min(p[2] for p in left_out), max(p[2] for p in left_out)],
    }
    assert ("data-parallel" if why == "ranks" else "the request asks") in entry["detail"]
    assert [point["benchmark_id"] for point in planned.points] == list(range(1, len(planned.points) + 1))


def test_a_decode_phase_that_loses_every_point_is_missing():
    planned = grid.plan(_decode(strategy="shared_chains", ranks=2, running=1, decode_sizes=(1,)))
    assert planned.points == ()
    assert planned.missing_phases == ("decode",)
    assert planned.excluded[0]["count"] > 0


def test_a_point_of_a_file_is_never_left_out():
    points = [(1, 16), (3, 1500)]
    assert len(_warmed(points, blocks=100).points) == 2
    text = r"decode\[1\]: the warm-up plan cannot cover the explicit point \(batch_size 3, total_kv_read_tokens 1500\)"
    with pytest.raises(ValueError, match=text):
        _warmed(points, blocks=100, ranks=2)
    with pytest.raises(ValueError, match=text):
        _warmed(points, blocks=100, decode_context="real")


def test_without_a_strategy_nothing_is_left_out():
    alone, several = grid.plan(_decode()), grid.plan(_decode(ranks=2))
    assert alone.points == several.points
    assert several.excluded == ()
    assert several.depths == {}
    assert not several.covers(8, 16)


# ---------------------------------------------------------------------------------------------------------------
# What the scheduler takes from a plan: eager shapes and the longest prompt
# ---------------------------------------------------------------------------------------------------------------


def test_the_source_of_an_eager_warmup_run_can_be_read_from_the_plan():
    """A shape above every graph size runs once before the sweep. Its source is the first planned point of the shape,
    and with a warm-up strategy the one with the shortest context, which the plan warms first of all."""
    prefill = grid.plan(_prefill(blocks=511))
    eager = [p for p in prefill.points if p["total_prefill_tokens"] > 16]
    first = {p["total_prefill_tokens"]: (p["batch_size"], p["total_kv_read_tokens"]) for p in reversed(eager)}
    # Prefill runs from the largest point down, so this is the largest batch size with its longest cached prefix:
    # below 128 tokens with the first output, 112 cached ones behind 10 or 8 new ones, and 120 behind 5 or 4.
    assert first == {40: (4, 448), 32: (4, 448), 17: (4, 480)}

    engine = {"decode_sizes": (1, 2), "blocks": 40, "model_length": 1024, "running": 16}
    plain = grid.plan(_decode(**engine))
    warmed = grid.plan(_decode(strategy="shared_chains", **engine))
    for batch in (4, 8, 16):
        assert _contexts(plain, batch)[0] == min(_contexts(warmed, batch)) == 2 * batch
    # Covered points run first, so a covered source stands in the covered part of the order.
    covered = [warmed.covers(batch, total) for batch, _, total in _coordinates(warmed)]
    assert covered == sorted(covered, reverse=True)
    assert warmed.covers(4, 8)
    assert not warmed.covers(16, 32)


def test_the_longest_prompt_covers_prefill_and_synthetic_decode():
    assert grid.plan(_prefill(points=[(3, 17, 80), (1, 9, 0)])).longest_prompt == 6 + 32
    assert grid.plan(_decode(points=[(1, 1)])).longest_prompt == 2
    assert grid.plan(_decode(points=[(3, 100)])).longest_prompt == 34
    assert grid.plan(_decode(model_length=4096, decode_sizes=(1,), blocks=10**6)).longest_prompt == 4094
    assert grid.plan(_decode(model_length=3)).longest_prompt == 0


# ---------------------------------------------------------------------------------------------------------------
# Points files
# ---------------------------------------------------------------------------------------------------------------


def _file(prefill=(), decode=(), version=1) -> str:
    return json.dumps({"schema_version": version, "prefill": list(prefill), "decode": list(decode)})


def _prefill_entry(batch: int, new: int, cached: int = 0, **extra) -> dict:
    return {"batch_size": batch, "total_prefill_tokens": new, "total_kv_read_tokens": cached} | extra


def _decode_entry(batch: int, total: int) -> dict:
    return {"batch_size": batch, "total_kv_read_tokens": total}


def test_the_points_of_a_file_run_in_its_order_with_their_reasons():
    planned = grid.plan(_prefill(points=[(1, 8, 0), (2, 40, 32), (1, 9, 0)]))
    assert planned.source == "manifest"
    assert _coordinates(planned) == [(1, 8, 0), (2, 40, 32), (1, 9, 0)]
    assert [point["sample_reasons"] for point in planned.points] == [
        ["explicit", "capture"],
        ["explicit", "eager_tail", "engine_limit"],
        ["explicit", "post_capture"],
    ]


def test_a_decode_point_of_a_file_is_planned_at_what_it_measures():
    planned = grid.plan(_decode(points=[(4, 5), (8, 16), (1, 1), (63, 126)]))
    assert _coordinates(planned) == [(4, 0, 8), (8, 0, 16), (1, 0, 2), (63, 0, 126)]
    assert [point["sample_reasons"] for point in planned.points] == [
        ["explicit", "context_clamped"],
        ["explicit", "capture"],
        ["explicit", "context_clamped"],
        ["explicit", "eager_tail", "engine_limit"],
    ]


def test_the_batch_cap_is_for_the_generated_axis():
    assert _fits(_decode(points=[(20, 100)], caps={"decode_max_batch_size": 5}))


@pytest.mark.parametrize(
    ("inputs", "text"),
    [
        (_prefill(points=[(1, 8, 0), (1, 41, 0)]), r"prefill\[1\]: .*infeasible: point=\{'batch_size': 1, 'total_pre"),
        (_prefill(points=[(9, 9, 0)]), r"prefill\[0\]: .*infeasible.*'max_num_running_reqs': 8"),
        (_prefill(points=[(1, 8, 12)]), r"prefill\[0\]: .*infeasible"),  # not a whole number of blocks
        (_prefill(points=[(1, 8, 8)], prefix_caching=False), r"prefill\[0\]: total_kv_read_tokens requires prefix"),
        (_decode(points=[(2, 2)], scheduled=1), r"decode\[0\]: .*infeasible"),
        (_decode(points=[(1, 5), (4, 5), (4, 8)]), r"decode\[2\]: measures the same coordinate as decode\[1\] \(batch"),
    ],
)
def test_a_point_of_a_file_that_cannot_run_is_named(inputs, text):
    with pytest.raises(ValueError, match=text):
        grid.plan(inputs)


def test_a_file_without_a_point_for_a_phase_leaves_the_phase_missing():
    inputs = _inputs(("prefill", "decode"), points=[(1, 8, 0)])
    assert grid.plan(inputs).missing_phases == ("decode",)


def test_rows_may_restate_the_balanced_split():
    text = _file([_prefill_entry(3, 17, rows=[[6, 0], [6, 0], [5, 0]])], version=3)
    assert grid.parse_points_manifest(text) == {"schema_version": 3, "prefill": [(3, 17, 0)], "decode": []}
    assert grid.parse_points_manifest(text.encode())["prefill"] == [(3, 17, 0)]
    absent = _file([_prefill_entry(3, 17, 24, rows=None, partition=None)])
    assert grid.parse_points_manifest(absent)["prefill"] == [(3, 17, 24)]


@pytest.mark.parametrize(
    ("version", "entry", "text"),
    [
        (3, _prefill_entry(2, 17, rows=[[8, 0], [9, 0]]), "must restate the balanced split"),
        (3, _prefill_entry(2, 17, rows=[[12, 0], [5, 0]]), "must restate the balanced split"),
        (3, _prefill_entry(2, 2, rows=[[True, 0], [1, 0]]), "must restate the balanced split"),
        (3, _prefill_entry(2, 16, rows=[[8.0, 0], [8, 0]]), "must restate the balanced split"),
        (3, _prefill_entry(10**15, 10**15, rows=[]), "must restate the balanced split"),
        (3, _prefill_entry(1, 16, rows="16"), "must restate the balanced split"),
        (3, _prefill_entry(1, 8, 16, rows=[[8, 16]]), "rows are not supported for a point with cached tokens"),
        (2, _prefill_entry(1, 8, rows=[[8, 0]]), "rows needs schema_version 3, got 2"),
        (2, _prefill_entry(2, 8, partition={"axis": "new", "high_count": 1, "fraction": 0.5}), "partition is not"),
        (1, _prefill_entry(4, 8, 3), "total_kv_read_tokens must be 0 or at least batch_size"),
    ],
)
def test_an_uneven_split_is_refused_by_name(version, entry, text):
    raw = _file([_prefill_entry(1, 8), entry], version=version)
    with pytest.raises(ValueError, match=r"prefill\[1\]: ") as refused:
        grid.parse_points_manifest(raw)
    assert text in str(refused.value)
    assert grid.manifest_refusal(raw, ["prefill"]) == str(refused.value)
    assert len(str(refused.value)) < 600


def test_what_is_known_of_a_file_without_an_engine():
    good = _file([_prefill_entry(1, 8)], [_decode_entry(4, 8), _decode_entry(4, 9)])
    twice = _file([_prefill_entry(1, 8)], [_decode_entry(4, 5), _decode_entry(1, 8), _decode_entry(4, 8)])
    assert grid.manifest_refusal(good, ["prefill", "decode"]) is None
    assert grid.manifest_refusal(_file([_prefill_entry(1, 8)]), ["prefill"]) is None
    assert grid.manifest_refusal(_file([_prefill_entry(1, 8)]), ["prefill", "decode"]) == (
        "decode: the points file holds no point for this phase"
    )
    assert grid.manifest_refusal(twice, ["prefill", "decode"]) == (
        "decode[2]: measures the same coordinate as decode[0] (batch_size 4, total_kv_read_tokens 8): "
        "every request keeps at least one computed token"
    )
    # A phase that does not run is not held.
    assert grid.manifest_refusal(twice, ["prefill"]) is None
    assert "not valid JSON" in grid.manifest_refusal("{", ["prefill"])


# ---------------------------------------------------------------------------------------------------------------
# The inputs
# ---------------------------------------------------------------------------------------------------------------


def _request(**changes) -> dict:
    workload = {"phases": ["decode"], "points": {"caps": {"decode_max_batch_size": 7}}}
    request = {
        "schema": contract.REQUEST_SCHEMA,
        "schema_version": contract.REQUEST_SCHEMA_VERSION,
        "run": {"cell_id": "cell", "plan_sha256": "0" * 64, "attempt_id": "attempt"},
        "target": {
            "backend": "vllm",
            "backend_version": "0.35.0",
            "model": {"path": "/model", "served_name": "model", "revision": None, "has_expert_layers": True},
            "layout": {"tp": 1, "pp": 1, "dp": 2, "cp": 1, "moe_tp": 1, "moe_ep": 2, "nodes": 1},
        },
        "engine": {"kv_cache_dtype": "auto"},
        "workload": workload,
    }
    return request | changes


def _planning(**settings) -> dict:
    inputs = _decode(**settings)
    return {key: inputs[key] for key in grid.PLANNING_KEYS}


def test_the_workload_comes_from_the_request_and_the_rest_from_the_engine():
    planning = _planning(strategy="shared_chains")
    inputs = grid.grid_inputs(_request(), planning)

    assert tuple(inputs) == grid.INPUT_KEYS
    assert inputs["workload"] == {
        "phases": ["decode"],
        "source": "generated",
        "caps": CAPS | {"decode_max_batch_size": 7},
        "imbalanced": False,
        "manifest": None,
        "decode_context": "auto",
        "decode_repeats": grid.DEFAULT_DECODE_REPEATS,
        "ranks": 2,
    }
    assert {key: inputs[key] for key in grid.PLANNING_KEYS} == planning
    # The request with its defaults, as the engine gets it, gives the same.
    assert grid.grid_inputs(contract.read_request(_request()), planning) == inputs
    asked = _request(measurement={"decode_repeats": 5}, state={"decode_context": "real"})
    assert grid.grid_inputs(asked, planning)["workload"]["decode_repeats"] == 5
    assert grid.grid_inputs(asked, planning)["workload"]["decode_context"] == "real"


def test_a_points_file_enters_the_inputs_as_it_was_written():
    text = _file([_prefill_entry(1, 8)], [_decode_entry(4, 5)], version=2)
    points = {"source": "manifest", "manifest": text, "sha256": contract.sha256_hex(text.encode())}
    inputs = grid.grid_inputs(_request(workload={"phases": ["decode"], "points": points}), _planning())
    # The coordinate is changed by the plan and not here.
    assert inputs["workload"]["manifest"] == {"schema_version": 2, "prefill": [[1, 8, 0]], "decode": [[4, 5]]}
    assert _coordinates(grid.plan(inputs)) == [(4, 0, 8)]


def test_the_first_planning_of_a_hybrid_layout_has_no_answers_yet():
    prefill = _hybrid()
    planning = {key: prefill[key] for key in grid.PLANNING_KEYS}
    request = _request(workload={"phases": ["prefill"]})
    inputs = grid.grid_inputs(request, planning)
    assert inputs["splits"] is None
    with pytest.raises(ValueError, match="splits: must hold the engine's answers"):
        grid.plan(inputs)
    first, recorded = _record(inputs, _cut_at_blocks)
    assert grid.plan(grid.grid_inputs(request, planning | {"splits": recorded["splits"]})).digest == first.digest


def test_inputs_that_the_request_or_the_engine_cannot_give_are_refused():
    with pytest.raises(ValueError, match=r"^workload\.imbalanced: must be false"):
        grid.grid_inputs(_request(workload={"phases": ["decode"], "imbalanced": True}), _planning())
    for planning in (_planning() | {"workload": {}}, {}, None):
        with pytest.raises(ValueError, match="^planning: must"):
            grid.grid_inputs(_request(), planning)


@pytest.mark.parametrize(
    ("path", "value", "text"),
    [
        ("limits.max_model_len", 0, "limits.max_model_len: must be an integer of at least 1, got 0"),
        ("limits.max_model_len", True, "limits.max_model_len: must be an integer"),
        ("limits.usable_blocks_with_watermark", -1, "limits.usable_blocks_with_watermark: must be"),
        ("limits.other", 1, "limits: must have exactly the keys"),
        ("limits", [], "limits: must be an object"),
        ("cache.hash_block_tokens", None, "cache.hash_block_tokens: must be an integer"),
        ("cache.prefix_caching", 1, "cache.prefix_caching: must be true or false"),
        ("cache.managers", None, "cache.managers: must be a list"),
        ("cache.managers.0.block_tokens", 0, "cache.managers[0].block_tokens: must be an integer of at least 1 or nul"),
        ("cache.managers.0.state_role", "native", "cache.managers[0].state_role: must be one of"),
        ("cache.managers.0.mamba_mode", "", "cache.managers[0].mamba_mode: must be a text or null"),
        ("graphs.decode_mode", "full", "graphs.decode_mode: must be one of"),
        ("graphs.decode_sizes", [8, 4], "graphs.decode_sizes: must be ascending"),
        ("graphs.prefill_sizes", [8], "graphs.prefill_sizes: must be empty for the mode NONE"),
        ("splits", [], "splits: must be null"),
        ("warmup.strategy", "off", "warmup.strategy: must be one of"),
        ("workload.phases", ["decode", "prefill"], "workload.phases: must name"),
        ("workload.caps.decode_context_token_samples", 1, "workload.caps.decode_context_token_samples: must be"),
        ("workload.decode_repeats", None, "workload.decode_repeats: must be an integer of at least 1, got None"),
        ("workload.manifest", {}, "workload.manifest: must be given for the source 'manifest' and must be null"),
        ("workload.imbalanced", True, "workload.imbalanced: must be false"),
        ("other", 1, "grid inputs: must have exactly the keys"),
    ],
)
def test_inputs_of_another_form_are_refused_by_their_path(path, value, text):
    inputs = _decode()
    *parents, key = path.split(".")
    holder = inputs
    for parent in parents:
        holder = holder[int(parent)] if isinstance(holder, list) else holder[parent]
    holder[key] = value
    with pytest.raises(ValueError) as refused:
        grid.plan(inputs)
    assert str(refused.value).startswith(text)


@pytest.mark.parametrize(
    ("splits", "text"),
    [
        ([[8, 0]], "splits[0]: must be [new tokens, cached tokens, whole]"),
        ([[8, 0, 1]], "splits[0][2]: must be true or false"),
        ([[8, 0, True], [8, 0, False]], "splits[1]: must come after the entry before it"),
        ({}, "splits: must be a list or null"),
    ],
)
def test_recorded_answers_of_another_form_are_refused(splits, text):
    with pytest.raises(ValueError) as refused:
        grid.plan(_hybrid(splits=splits))
    assert str(refused.value).startswith(text)


def test_a_strategy_goes_with_a_decode_phase_and_a_skip_reason_without_a_strategy():
    with pytest.raises(ValueError, match=r"^warmup\.strategy: must be 'none' without a decode phase"):
        grid.plan(_prefill(strategy="shared_chains"))
    with_reason = {"warmup": {"strategy": "none", "skip_reason": "flag_off"}}
    assert grid.plan(_decode() | with_reason).points
    for inputs in (_prefill() | with_reason, _decode() | {"warmup": {"strategy": "shared_chains", "skip_reason": "x"}}):
        with pytest.raises(ValueError, match=r"^warmup\.skip_reason: must be null"):
            grid.plan(inputs)


def test_a_rejected_value_is_cut_in_the_message():
    inputs = _decode()
    inputs["graphs"]["decode_sizes"] = list(range(5000, 0, -1))
    with pytest.raises(ValueError, match=r"^graphs\.decode_sizes: .*characters\)$") as refused:
        grid.plan(inputs)
    assert len(str(refused.value)) < 400


# ---------------------------------------------------------------------------------------------------------------
# Plans recorded from the scheduler
# ---------------------------------------------------------------------------------------------------------------

_EAGER_LIMIT = "eager_tail engine_limit"
_AXIS = "cudagraph_disabled geometric_axis"

RECORDED = {
    "two aligned state groups, cut below the block": (
        _inputs(
            "prefill",
            caps={"prefill_cached_token_samples": 2, "prefill_batch_size_samples": 1},
            blocks=60,
            block_tokens=8,
            model_length=5,
            scheduled=2048,
            running=64,
            managers=[_manager(4), _state(4), _state(8, speculative_blocks=2)],
            hash_block_tokens=2,
            long_prefill_token_threshold=64,
            block_aligned_split=True,
            splits=[
                [1, 0, True],
                [1, 2, True],
                [2, 0, True],
                [2, 2, True],
                [3, 0, False],
                [4, 0, False],
            ],
        ),
        [(8, 16, 16, _AXIS), (8, 16, 0, _AXIS), (1, 1, 2, _AXIS), (1, 1, 0, _AXIS)],
        {},
    ),
    "an aligned state group beside cross attention": (
        _inputs(
            "prefill",
            caps={"prefill_new_token_samples": 2, "prefill_batch_size_samples": 1},
            blocks=5000,
            watermark=3,
            block_tokens=64,
            model_length=200,
            scheduled=100,
            running=7,
            prefill_sizes=(1, 2, 4, 8, 16, 32),
            managers=[
                _manager(64),
                _state(32, checkpoint_blocks=1, speculative_blocks=2),
                _manager(64),
                _manager(32, cross_attention=True),
            ],
            prefix_proof_tokens=1,
            minimum_tail_tokens=1,
            block_aligned_split=True,
            splits=[
                [1, 0, True],
                [25, 0, True],
                [50, 0, True],
                [50, 64, True],
                [50, 128, True],
                [100, 0, False],
            ],
        ),
        [(2, 100, 256, _EAGER_LIMIT), (2, 100, 128, _EAGER_LIMIT), (2, 100, 0, _EAGER_LIMIT), (1, 1, 0, "capture")],
        {},
    ),
    "random state, two ranks, eight points without room": (
        _inputs(
            "decode",
            caps={"decode_context_token_samples": 2},
            blocks=20,
            block_tokens=16,
            model_length=1024,
            scheduled=16,
            running=33,
            decode_sizes=(1, 2, 4),
            managers=[_manager(8), _state(16, state_role="random")],
            hash_block_tokens=8,
            cache_block_tokens=32,
            prefix_caching=False,
            strategy="shared_chains",
            ranks=2,
        ),
        [(4, 0, 8, "capture"), (3, 0, 6, "post_capture"), (2, 0, 4, "capture post_capture"), (1, 0, 2, "capture")],
        {(6, None): 0, (5, None): 0, (4, None): 8, (3, None): 8, (2, None): 16, (1, None): 88},
    ),
    "a window and a circular table, two ranks": (
        _inputs(
            "decode",
            caps={"decode_batch_size_samples": 2},
            blocks=20,
            block_tokens=4,
            model_length=513,
            scheduled=2048,
            running=33,
            managers=[_manager(4), _manager(2, admission_cap=3), _manager(2, ring_blocks=1)],
            hash_block_tokens=2,
            cache_block_tokens=8,
            prefix_caching=False,
            strategy="shared_chains",
            ranks=2,
        ),
        [(1, 0, 15, _AXIS), (1, 0, 8, _AXIS), (1, 0, 4, _AXIS), (1, 0, 2, _AXIS)],
        {(1, None): 19},
    ),
    "native prefills of both kinds of state group, two ranks, one point without room": (
        _inputs(
            "decode",
            caps={"decode_batch_size_samples": 2},
            blocks=20,
            watermark=3,
            block_tokens=4,
            model_length=4096,
            scheduled=100,
            running=16,
            managers=[
                _manager(4),
                _manager(4, admission_cap=2, ring_blocks=2),
                _state(4, mamba_mode="none", speculative_blocks=1, state_role="random"),
                _state(8, checkpoint_blocks=1, state_role="random"),
            ],
            hash_block_tokens=2,
            prefix_proof_tokens=1,
            minimum_tail_tokens=1,
            block_aligned_split=True,
            splits=[],
            strategy="native_exact_context",
            ranks=2,
            repeats=1,
        ),
        [
            (2, 0, 4, "cudagraph_disabled engine_limit"),
            (1, 0, 15, _AXIS),
            (1, 0, 8, _AXIS),
            (1, 0, 4, _AXIS),
            (1, 0, 2, _AXIS),
        ],
        {(2, 4): 1, (1, 15): 14, (1, 8): 7, (1, 4): 3, (1, 2): 1},
    ),
}


@pytest.mark.parametrize("name", RECORDED)
def test_the_plan_is_the_one_the_scheduler_made(name):
    inputs, points, depths = RECORDED[name]
    planned = grid.plan(inputs)
    assert [
        (*coordinate, " ".join(point["sample_reasons"]))
        for coordinate, point in zip(_coordinates(planned), planned.points, strict=True)
    ] == points
    # A native plan also names the points it cannot warm, which the scheduler dropped.
    assert {key: depth for key, depth in planned.depths.items() if key in depths} == depths
    assert all(depth == 0 for key, depth in planned.depths.items() if key not in depths)


# ---------------------------------------------------------------------------------------------------------------
# Cost, and where the module runs
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", grid.STRATEGIES)
def test_a_million_token_grid_is_planned_in_a_moment(strategy):
    sizes = [1, 2, 4, *range(8, 257, 8), *range(272, 513, 16)]
    inputs = _inputs(
        ("prefill", "decode"), blocks=400_000, model_length=1048576, scheduled=16384, running=1024,
        prefill_sizes=sizes, decode_sizes=sizes, strategy=strategy,
    )  # fmt: skip
    began = time.process_time()
    planned = grid.plan(inputs)
    # Below a tenth of a second on a workstation: a search that walks the tokens one by one would take minutes.
    assert time.process_time() - began < 2
    assert len(planned.points) > 4000


def test_the_module_loads_flat_and_without_the_engine():
    """In the pod the files lie in one folder, and the host has no vLLM."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "import vllmbench_grid\n"
        "import selfbench_grid\n"
        "assert vllmbench_grid.core_grid is selfbench_grid\n"
        "print(sorted({name.split('.')[0] for name in sys.modules} & {'vllm', 'torch', 'numpy', 'aisim', 'collector'}))"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code, str(RUNTIME)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
