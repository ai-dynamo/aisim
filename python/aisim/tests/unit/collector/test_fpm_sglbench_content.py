# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
# The prefix-cache model PageCacheModel follows SGLang v0.5.22 and v0.5.23; see THIRD_PARTY_NOTICES.md.
# Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
# Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90
# The expected texts and chains restate the text recipe and the chain of ai-dynamo/dynamo (Apache-2.0,
# https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/instrumented_scheduler.py at
# b20fe6fe94021b854597965c7305931175e8f482, and the default dataset with its digest is the one of that file.
# See THIRD_PARTY_NOTICES.md.

"""CPU checks of the SGLang self-benchmark content plan and request ids. No SGLang, no GPU.

The cached-token counts asserted here come from ``PageCacheModel``, a model of SGLang's prefix cache written in
this file. They are model results, not measurements of an engine. The model is first checked against cached
counts that running engines reported, kept in ``benchmarks/evidence/collector/sglbench-engine-probe-20261113``
(check_3 and check_5) and called the engine probe below. It is then used to drive the content plan through
simulated runs, with seeded token ids and with text chains.

Every text, dataset record and conversation of token ids in this file is FAKE: it was typed in or generated
here. No tokenizer runs. The dataset files are FAKE too: the tests write them into pytest's folder of the test,
and the download is a FAKE function that writes bytes of this file. No connection is opened, and the default
address is never fetched. The result a word and a dataset record are put into is the FAKE result of
``test_fpm_selfbench_contract.py``.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import os
import random
import re
import stat
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest
from collector.fpm_forward.runtime import selfbench_content as core_content
from collector.fpm_forward.runtime import sglbench_content as content

from .test_fpm_selfbench_contract import contract, rank_result

pytestmark = pytest.mark.unit

LOW = 1000
HIGH = LOW + 50_000  # a mid-size token range for most tests
SMALL_HIGH = LOW + 4096  # the smallest range the plan accepts
# FAKE: how far the range of a FAKE text pool reaches above the token range of its plan. A pool keeps more ids
# than its plan allocates from, as the launcher's pool does.
FAKE_POOL_IDS_ABOVE = 1000
RANKS = 2


class PageCacheModel:
    """One rank's SGLang prefix cache, reduced to the three facts the content plan must respect.

    Read in the SGLang source at v0.5.22 (baa9befa381511cd4d56f83980951e5a45fffc6d) and
    v0.5.23 (297e54fd105e974cdf401e5b4d20253a22c16f90), under ``python/sglang/srt``:

    * a prefix is matched in whole pages from the start of the prompt (``mem_cache/radix_cache.py``,
      ``RadixKey.page_aligned`` and ``RadixKey.match_at``); at page size 1 that is token by token;
    * at most ``input_len - 1`` tokens are reported cached (``managers/schedule_batch.py``,
      ``Req._compute_max_prefix_len``);
    * a finished request stores, floored to whole pages, its prompt and the generated tokens that have KV
      (``mem_cache/common.py``, ``release_kv_cache``): none for a one-token prefill request, six for a
      seven-token decode run.

    The stored paths are kept as a trie of pages. ``test_fpm_sglbench_driver.py`` and
    ``test_fpm_sglbench_launcher.py`` import this class.
    """

    def __init__(self, page_size: int) -> None:
        if type(page_size) is not int or page_size < 1:
            raise ValueError(f"page_size must be a positive int, got {page_size!r}")
        self.page_size = page_size
        self._root: dict[tuple[int, ...], dict] = {}

    def _whole_pages(self, tokens: list[int], limit: int):
        """The pages of ``tokens`` that lie completely inside its first ``limit`` tokens."""
        page_size = self.page_size
        for start in range(0, limit - page_size + 1, page_size):
            yield tuple(tokens[start : start + page_size])

    def cached(self, prompt: list[int]) -> int:
        """Tokens of ``prompt`` an arriving request finds in the cache."""
        node = self._root
        matched = 0
        for page in self._whole_pages(prompt, len(prompt) - 1):
            node = node.get(page)
            if node is None:
                break
            matched += self.page_size
        return matched

    def _store(self, tokens: list[int]) -> None:
        node = self._root
        for page in self._whole_pages(tokens, len(tokens)):
            node = node.setdefault(page, {})

    def finish_prefill(self, prompt: list[int]) -> None:
        """A request with one output token finished: its prompt is stored."""
        self._store(list(prompt))

    def finish_decode(self, prompt: list[int], generated6: list[int]) -> None:
        """A decode run finished: its prompt and the six generated tokens that have KV are stored."""
        if len(generated6) != 6:
            raise ValueError(f"a decode run stores six generated tokens, got {len(generated6)}")
        self._store([*prompt, *generated6])


def _floor(tokens: int, page_size: int) -> int:
    return tokens // page_size * page_size


def _submit(cache: PageCacheModel, prompts: list[list[int]], one_by_one: bool) -> list[int]:
    """Cached counts of one batch call of one-token requests, which are then stored.

    ``one_by_one`` models a call that SGLang splits over several extend batches: later requests then see what
    earlier requests of the same call stored.
    """
    if one_by_one:
        counts = []
        for prompt in prompts:
            counts.append(cache.cached(prompt))
            cache.finish_prefill(prompt)
        return counts
    counts = [cache.cached(prompt) for prompt in prompts]
    for prompt in prompts:
        cache.finish_prefill(prompt)
    return counts


def _reference_stream(seed: str, token_low: int, token_high: int, kind: str, parts: tuple[int, ...], count: int):
    """The token stream that the docstring of ``sglbench_content`` documents ("Content layout"), restated
    without the module: returns (tokens, skipped words)."""
    vocab_size = token_high - token_low
    accept_below = 2**32 - 2**32 % vocab_size
    key = ":".join([kind, *map(str, parts)])
    tokens: list[int] = []
    skipped = 0
    block = 0
    while len(tokens) < count:
        text = f"sglbench-content-v1:{len(seed.encode('utf-8'))}:{seed}:{key}:{block}"
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        for start in range(0, 32, 4):
            word = int.from_bytes(digest[start : start + 4], "big")
            if word >= accept_below:
                skipped += 1
                continue
            tokens.append(token_low + word % vocab_size)
        block += 1
    return tokens[:count], skipped


def _reference_chain(seed: str, conversations: list[list[int]], kind: str, parts: tuple[int, ...]) -> list[int]:
    """The whole text chain that the docstring of ``sglbench_content`` documents ("Content layout"), restated
    without the module: every conversation once, in the order in which its index is first drawn."""
    total = len(conversations)
    accept_below = 2**32 - 2**32 % total
    key = ":".join([kind, *map(str, parts)])
    order: list[int] = []
    block = 0
    while len(order) < total:
        text = f"sglbench-content-v1:{len(seed.encode('utf-8'))}:{seed}:chain:{key}:{block}"
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        for start in range(0, 32, 4):
            word = int.from_bytes(digest[start : start + 4], "big")
            if word < accept_below and word % total not in order:
                order.append(word % total)
        block += 1
    return [token for index in order for token in conversations[index]]


# ---------------------------------------------------------------------------------------------------------
# The cache model against the engine probe
# ---------------------------------------------------------------------------------------------------------

# The engines of the probe report SGLang 0.5.22 and 0.5.23 and ran Qwen3-0.6B and Qwen3-8B at page sizes 1 and
# 64 with TP 1; check_3 also ran Qwen3-8B at page size 1 with TP 2. Which requests a case sends is read from the
# driver script saved in the evidence folder; the result files hold the counts.


# The engine probe (check_3): a 1021-token prompt (context 1024) reported 0 cached tokens when it was sent cold
# and, sent a second time, 1020 at page size 1 and 960 at page size 64 (cases "decode seed (cold)" and "decode
# measured run"). The extend batch of the two requests of that second call held 2 tokens at page size 1 and 122
# at page size 64 (decode_extend_tokens), which is 1 and 61 per request. The engine probe (check_5): sent once
# more after its seven-token run had finished, a prompt of that length again had 1 uncached token at page size
# 1 and 61 at page size 64 (rows with context 1024 and batch 2 or 1, seed_computed_tokens). The last assertion
# on the prompt below models that.
#
# The engine probe (check_3): a prefix of whole pages that an earlier request had stored was reported cached in
# full, 128 tokens at page size 1 and 512 at page size 64. A stored prefix seven tokens longer (135 and 519
# tokens) was reported as 135 tokens at page size 1 and as 512 at page size 64. The prefix lengths are those of
# the driver script: 8 * max(page size, 16) tokens, and 7 more.
@pytest.mark.parametrize(
    ("page_size", "context", "cached", "extend", "cached_of_a_stored_prefix"),
    [(64, 1024, 960, 61, {512: 512, 519: 512}), (1, 1024, 1020, 1, {128: 128, 135: 135})],
)
def test_cache_model_reproduces_the_engine_probe_counts(page_size, context, cached, extend, cached_of_a_stored_prefix):
    cache = PageCacheModel(page_size)
    prompt = list(range(5000, 5000 + context - 3))
    assert cache.cached(prompt) == 0  # cold seed
    cache.finish_prefill(prompt)
    assert cache.cached(prompt) == cached
    assert len(prompt) - cache.cached(prompt) == extend
    cache.finish_decode(prompt, [-1, -2, -3, -4, -5, -6])
    assert cache.cached(prompt) == cached
    for prefix, reported in cached_of_a_stored_prefix.items():
        cache = PageCacheModel(page_size)
        base = list(range(7000, 7000 + prefix))
        cache.finish_prefill(base)
        assert cache.cached([*base, -1, -2, -3]) == reported


# ---------------------------------------------------------------------------------------------------------
# Token streams: pinned vectors, and a stream does not depend on how it is consumed
# ---------------------------------------------------------------------------------------------------------


def test_pinned_vectors_identify_the_content_of_a_seed():
    # A change here changes what a recorded seed means, so it needs a new STREAM_DOMAIN version. These literals
    # are the only check of the stream recipe (key grammar, block counter, rejected words, byte length of the
    # seed). The first three were computed with _reference_stream (not with the module). The others were
    # computed twice, with the module and with a second restatement of the module docstring that shares no
    # code with the module or with _reference_stream, and are pinned because both gave the same values.
    assert content.STREAM_DOMAIN == "sglbench-content-v1"
    plan = content.ContentPlan("0", 0, 4096)
    assert plan.slot_prefix(0, 0, 6) == [466, 1165, 4085, 1625, 2493, 3690]
    assert plan.free_prompt(1, 4) == [1987, 2417, 3663, 1985]
    # A range that does not divide 2**32: the second word of this stream is rejected.
    wide = content.ContentPlan("0", 0, 3 * 2**30)
    assert wide.slot_prefix(0, 1, 5) == [811569619, 2340674644, 875598992, 2566159672, 2446927993]
    # The "off" and "shot" streams: the suffixes of the first two shots of one (rank, slot, k), whose three
    # numbers differ so that their order in the key shows. The first suffix token is the offset of
    # (1, 2, 16) for shot 0 and the next id upwards for shot 1 (the slot's own next token, 2588, is not near);
    # the three tokens after it come from the shot stream of (1, 2, 16, 0) and of (1, 2, 16, 1).
    assert plan.prefill_prompt(1, 2, 16, 4)[16:] == [1654, 1629, 2307, 1276]
    assert plan.prefill_prompt(1, 2, 16, 4)[16:] == [1655, 1040, 3893, 2203]
    # Block counters above 0. With 4,096 ids no word is rejected, so a block gives eight tokens and token i
    # of a slot is word i - 1 of its stream: tokens 8 to 10 span blocks 0 and 1, tokens 88 to 91 span blocks
    # 10 and 11 (where a counter not written in decimal would show).
    sequence = plan.slot_prefix(0, 0, 92)
    assert sequence[8:11] == [2368, 2836, 712]
    assert sequence[88:92] == [3778, 2655, 1359, 2640]
    # A seed of two characters and three UTF-8 bytes: the length in front of the seed counts bytes.
    assert content.ContentPlan("s\u00e9", 0, 4096).slot_prefix(0, 0, 3) == [3506, 440, 2731]


def test_a_stream_does_not_depend_on_how_it_is_consumed():
    whole = content.ContentPlan("0", LOW, HIGH).slot_prefix(0, 5, 1000)
    piecewise = content.ContentPlan("0", LOW, HIGH)
    for length in (1, 2, 3, 9, 10, 17, 64, 65, 999, 1000):
        assert piecewise.slot_prefix(0, 5, length) == whole[:length]
    backwards = content.ContentPlan("0", LOW, HIGH)
    for length in (1000, 64, 1):
        assert backwards.slot_prefix(0, 5, length) == whole[:length]
    # A shot needs seq[cached]; asking for it first must not change the sequence either.
    lookahead = content.ContentPlan("0", LOW, HIGH)
    assert lookahead.prefill_prompt(0, 5, 500, 2)[:500] == whole[:500]
    assert lookahead.slot_prefix(0, 5, 1000) == whole


# ---------------------------------------------------------------------------------------------------------
# Invariants I0 to I6
# ---------------------------------------------------------------------------------------------------------


def test_i0_prompt_shapes():
    plan = content.ContentPlan("0", LOW, HIGH)
    for rank, slot, cached, new in ((0, 0, 16, 1), (0, 0, 16, 9), (1, 4, 64, 128), (0, 2, 1, 1)):
        prompt = plan.prefill_prompt(rank, slot, cached, new)
        assert len(prompt) == cached + new
        assert prompt[:cached] == plan.slot_prefix(rank, slot, cached)
        assert plan.prefill_seed_prompt(rank, slot, cached) == plan.slot_prefix(rank, slot, cached)
    for new in (1, 2, 77):
        assert len(plan.prefill_prompt(0, 3, 0, new)) == new
        assert len(plan.free_prompt(0, new)) == new
    for context in (4, 5, 67, 1024):
        prompt = plan.decode_prompt(1, 2, context)
        assert len(prompt) == context - 3
        assert prompt == plan.slot_prefix(1, 2, context - 3)
        assert plan.decode_prompt(1, 2, context) == prompt  # the seed and the run use the same prompt


def test_i1_i4_i6_many_slots_fill_the_smallest_range():
    # 4,096 slots of 300 tokens on the smallest range: the first tokens must be all 4,096 ids, each once.
    plan = content.ContentPlan("0", LOW, SMALL_HIGH)
    firsts = []
    for slot in range(4096):
        prefix = plan.slot_prefix(0, slot, 300)
        assert min(prefix) >= LOW and max(prefix) < SMALL_HIGH
        assert plan.slot_prefix(0, slot, 7) == prefix[:7]
        firsts.append(prefix[0])
    assert sorted(firsts) == list(range(LOW, SMALL_HIGH))
    assert plan.stats() == {
        "slots": 4096,
        "slot_tokens": 4096 * 300,
        "seed_prompts": 0,
        "shots": 0,
        "zero_cached_prompts": 0,
        "free_prompts": 0,
        "decode_prompts": 0,
    }


def test_i3_zero_cached_first_tokens_are_distinct_from_each_other_and_from_slots():
    plan = content.ContentPlan("0", LOW, HIGH)
    zero_firsts = []
    slot_firsts = []
    for index in range(300):  # slots appear before, between and after the zero-cached prompts
        zero_firsts.append(plan.prefill_prompt(0, index % 4, 0, 3)[0])
        slot_firsts.append(plan.slot_prefix(0, index, 2)[0])
        zero_firsts.append(plan.free_prompt(0, 1)[0])
    assert len(set(zero_firsts)) == 600
    assert len(set(slot_firsts)) == 300
    assert not set(zero_firsts) & set(slot_firsts)


def test_i4_every_token_is_in_range_at_both_ends_of_the_id_space():
    for token_low, token_high in ((0, 4096), (2**32 - 4096, 2**32), (LOW, HIGH)):
        plan = content.ContentPlan("edge", token_low, token_high)
        prompts = [
            plan.slot_prefix(1, 4095, 500),  # the last slot the smallest range allows
            plan.prefill_seed_prompt(1, 0, 64),
            plan.decode_prompt(0, 9, 300),
            plan.free_prompt(0, 200),
            *(plan.prefill_prompt(0, 2, 0, 50) for _ in range(20)),
            *(plan.prefill_prompt(0, 2, 16, 50) for _ in range(20)),
        ]
        for prompt in prompts:
            assert min(prompt) >= token_low
            assert max(prompt) < token_high


# ---------------------------------------------------------------------------------------------------------
# Simulated runs through the cache model
# ---------------------------------------------------------------------------------------------------------


def _prefill_points(page_size: int) -> list[tuple[int, int, int]]:
    """(batch, new, cached) per request. Cached prefixes are page-aligned, as the grid plans them."""
    unit = -(-16 // page_size) * page_size
    cached_values = [0, unit, 2 * unit, 4 * unit]
    if page_size == 1:
        cached_values += [1, 2]  # legal at page size 1; a points manifest can ask for them
    new_values = sorted({1, 2, page_size, page_size + 1, 2 * page_size + 3})
    return [(batch, new, cached) for cached in cached_values for new in new_values for batch in (1, 2, 5)]


def _decode_points(page_size: int) -> list[tuple[int, int]]:
    """(batch, context) per request."""
    contexts = {4, 5, 6, 7, page_size + 3, page_size + 4, 2 * page_size + 3, 100, 131, 200}
    # Two contexts around a page boundary that lies above every prefill seed (those reach 4 * unit tokens): a
    # prompt that ends two tokens short of it and a prompt that reaches one token beyond it. Shortest first,
    # the cache holds the page that ends at the boundary for the second prompt only if a decode run of the
    # first one stored generated tokens that continue the slot's sequence.
    boundary = 5 * (-(-16 // page_size) * page_size)
    contexts |= {boundary - 2 + 3, boundary + 1 + 3}
    return [(batch, context) for context in sorted(contexts) for batch in (1, 3, 6)]


def _ordered(points: list, order: str) -> list:
    if order == "shuffled":
        shuffled = list(points)
        random.Random(20261114).shuffle(shuffled)
        return shuffled
    return sorted(points, key=lambda point: point[::-1], reverse=order == "descending")


def _rounds(index: int) -> int:
    """Every third point is re-staged: a second full round of seed, warm shot and measured shot."""
    return 2 if index % 3 == 0 else 1


@pytest.mark.parametrize("generated_in_range", [False, True], ids=["generated-outside", "generated-inside"])
@pytest.mark.parametrize("one_by_one", [False, True], ids=["one-batch", "split-batches"])
@pytest.mark.parametrize("order", ["ascending", "descending", "shuffled"])
@pytest.mark.parametrize("page_size", [1, 16, 64])
def test_simulated_run_gets_the_planned_cached_tokens(page_size, order, one_by_one, generated_in_range):
    _simulate_and_check(content.ContentPlan("0", LOW, HIGH), page_size, order, one_by_one, generated_in_range)


def _simulate_and_check(plan, page_size: int, order: str, one_by_one: bool, generated_in_range: bool) -> None:
    """Drive ``plan`` (over ``[LOW, HIGH)``) through a prefill sweep and a decode sweep on the cache model."""
    # "generated-outside": the six stored generated tokens of a decode run are ids above the token range and
    # above the range of every FAKE text pool, whose text can hold ids outside the token range. So they match
    # nothing. "generated-inside": they repeat the slot's own next tokens for 0, 1, ... 6 tokens (in
    # turn, so six runs in seven continue the slot's sequence) and go on with random ids of the range. The test
    # builds those tokens, so it knows how deep every slot is stored and every count is asserted exactly.
    caches = [PageCacheModel(page_size) for _ in range(RANKS)]
    # With a text pool the one new token of a shot is text and no token is allocated for it.
    text = plan.source == content.CONTENT_TEXT_CHAINS
    # Whole-page tokens of each slot's own sequence that the test knows to be stored: (rank, slot) -> depth.
    stored_depth: dict[tuple[int, int], int] = {}
    # The same depth counted from the prompts alone, as if no generated token had continued a sequence.
    prompt_depth: dict[tuple[int, int], int] = {}
    seeds_beyond_prompts = 0  # seeds that found more cached tokens than the prompts alone had stored
    outside = itertools.count(HIGH + FAKE_POOL_IDS_ABOVE)
    inside = random.Random(7)
    continued = itertools.cycle(range(7))

    def check_seeds(rank: int, prompts: list[list[int]]) -> None:
        nonlocal seeds_beyond_prompts
        counts = _submit(caches[rank], prompts, one_by_one)
        for slot, (prompt, count) in enumerate(zip(prompts, counts, strict=True)):
            limit = _floor(len(prompt) - 1, page_size)
            assert count == min(limit, stored_depth.get((rank, slot), 0)), (rank, slot, len(prompt))
            seeds_beyond_prompts += count > min(limit, prompt_depth.get((rank, slot), 0))
            for depths in (stored_depth, prompt_depth):
                depths[(rank, slot)] = max(depths.get((rank, slot), 0), _floor(len(prompt), page_size))

    def own_next_tokens(rank: int, slot: int, length: int) -> list[int]:
        return plan.slot_prefix(rank, slot, length + 6)[length:]

    def generated_tokens(rank: int, slot: int, length: int) -> list[int]:
        """The six generated tokens that a decode run with a prompt of ``length`` tokens leaves in the cache."""
        if not generated_in_range:
            return [next(outside) for _ in range(6)]
        repeated = next(continued)
        return [
            *own_next_tokens(rank, slot, length)[:repeated],
            *(inside.randrange(LOW, HIGH) for _ in range(6 - repeated)),
        ]

    def record_decode_run(rank: int, slot: int, length: int, generated: list[int]) -> None:
        """A decode run stored its prompt and ``generated``: note how deep the slot's own sequence now is."""
        if generated_in_range:  # compared token by token, so a random id that happens to continue counts too
            own = own_next_tokens(rank, slot, length)
            matching = next((index for index in range(6) if generated[index] != own[index]), 6)
            stored_depth[(rank, slot)] = max(stored_depth[(rank, slot)], _floor(length + matching, page_size))

    prefill = _ordered(_prefill_points(page_size), order)
    for index, (batch, new, cached) in enumerate(prefill):
        for _ in range(_rounds(index)):
            for rank in range(RANKS):
                if cached > 0:
                    seeds = [plan.prefill_seed_prompt(rank, slot, cached) for slot in range(batch)]
                    check_seeds(rank, seeds)
                for stage in ("warm", "meas"):
                    shots = [plan.prefill_prompt(rank, slot, cached, new) for slot in range(batch)]
                    counts = _submit(caches[rank], shots, one_by_one)
                    assert counts == [cached] * batch, (stage, rank, batch, new, cached)
                    assert [len(shot) - count for shot, count in zip(shots, counts, strict=True)] == [new] * batch
                    if text and new == 1 and cached > 0:
                        # The shot is the slot's own sequence one token further, the same prompt in the warm
                        # shot, the measured shot and a re-stage. It got its planned count each time, and it
                        # stored the slot one token deeper, in whole pages.
                        for slot, shot in enumerate(shots):
                            assert shot == plan.slot_prefix(rank, slot, cached + 1)
                            for depths in (stored_depth, prompt_depth):
                                depths[(rank, slot)] = max(depths.get((rank, slot), 0), _floor(cached + 1, page_size))
                    elif text and new == 1:
                        # One token of text, which no allocation keeps apart from another prompt's.
                        assert all(len(shot) == 1 for shot in shots)

    decode = _ordered(_decode_points(page_size), order)
    for index, (batch, context) in enumerate(decode):
        for _ in range(_rounds(index)):
            for rank in range(RANKS):
                prompts = [plan.decode_prompt(rank, slot, context) for slot in range(batch)]
                check_seeds(rank, prompts)
                run = [plan.decode_prompt(rank, slot, context) for slot in range(batch)]
                assert run == prompts
                counts = []
                tails = [generated_tokens(rank, slot, context - 3) for slot in range(batch)]
                if one_by_one:
                    for prompt, tail in zip(run, tails, strict=True):
                        counts.append(caches[rank].cached(prompt))
                        caches[rank].finish_decode(prompt, tail)
                else:
                    counts = [caches[rank].cached(prompt) for prompt in run]
                    for prompt, tail in zip(run, tails, strict=True):
                        caches[rank].finish_decode(prompt, tail)
                assert counts == [_floor(context - 4, page_size)] * batch, (rank, batch, context)
                extend = [len(prompt) - count for prompt, count in zip(run, counts, strict=True)]
                assert all(1 <= tokens <= page_size for tokens in extend)
                for slot, tail in enumerate(tails):
                    record_decode_run(rank, slot, context - 3, tail)

    # The generated-inside variant must have reached the case it exists for: a seed that found pages which only
    # generated tokens had completed, while every decode run above still got its planned count. Deepest first
    # that cannot happen: every later prompt of a slot is a prefix of a stored prompt and is cached up to its
    # limit by the prompts alone.
    assert (seeds_beyond_prompts > 0) == (generated_in_range and order != "descending")

    # The plan's own counts, against counts taken from the point lists.
    cached_points = [(batch, _rounds(index)) for index, (batch, _, cached) in enumerate(prefill) if cached > 0]
    zero_points = [(batch, _rounds(index)) for index, (batch, _, cached) in enumerate(prefill) if cached == 0]
    decode_rounds = [(batch, _rounds(index)) for index, (batch, _) in enumerate(decode)]
    stats = plan.stats()
    assert stats["seed_prompts"] == RANKS * sum(batch * rounds for batch, rounds in cached_points)
    assert stats["shots"] == RANKS * 2 * sum(batch * rounds for batch, rounds in cached_points)
    assert stats["zero_cached_prompts"] == RANKS * 2 * sum(batch * rounds for batch, rounds in zero_points)
    assert stats["decode_prompts"] == RANKS * 2 * sum(batch * rounds for batch, rounds in decode_rounds)
    assert stats["free_prompts"] == 0
    assert stats["slots"] == RANKS * 6  # the largest batch that uses slot sequences
    # A one-token zero-cached prompt of a text plan takes no first token. A later zero-cached prompt passes
    # over a first token that such a prompt was, and each of those prompts can cost one token that way.
    one_token = 0
    if text:
        one_token = 2 * sum(
            batch * _rounds(index) for index, (batch, new, cached) in enumerate(prefill) if (new, cached) == (1, 0)
        )
    for rank in range(RANKS):
        taken = (HIGH - LOW) - 6 - plan.remaining_zero_cached(rank)
        allocated = stats["zero_cached_prompts"] // RANKS - one_token
        assert allocated <= taken <= allocated + one_token
        assert text or taken == allocated


# ---------------------------------------------------------------------------------------------------------
# Exhaustion: the plan raises instead of repeating a first token
# ---------------------------------------------------------------------------------------------------------


def _assert_refused(plan, calls) -> None:
    """Each call raises ValueError and leaves the plan's counts as they were."""
    before = (plan.stats(), [plan.remaining_zero_cached(rank) for rank in range(RANKS)])
    for call in calls:
        with pytest.raises(ValueError, match="exhausted"):
            call()
    assert (plan.stats(), [plan.remaining_zero_cached(rank) for rank in range(RANKS)]) == before


def test_zero_cached_range_is_exhausted_without_repeating_a_first_token():
    plan = content.ContentPlan("s", LOW, SMALL_HIGH)
    cache = PageCacheModel(1)  # page size 1: one repeated first token would be one cached token
    slot_firsts = set()
    for slot in range(100):
        prefix = plan.slot_prefix(0, slot, 2)
        cache.finish_prefill(prefix)
        slot_firsts.add(prefix[0])
    assert plan.remaining_zero_cached(0) == 4096 - 100
    zero_firsts = []
    for index in range(4096 - 100):  # prefill and free prompts share one counter
        prompt = plan.free_prompt(0, 2) if index % 3 == 0 else plan.prefill_prompt(0, index % 7, 0, 2)
        assert cache.cached(prompt) == 0
        cache.finish_prefill(prompt)
        zero_firsts.append(prompt[0])
    assert len(set(zero_firsts)) == 4096 - 100
    assert not set(zero_firsts) & slot_firsts
    assert set(zero_firsts) | slot_firsts == set(range(LOW, SMALL_HIGH))  # every id is taken exactly once
    assert plan.remaining_zero_cached(0) == 0

    _assert_refused(
        plan,
        [
            lambda: plan.prefill_prompt(0, 0, 0, 1),
            lambda: plan.free_prompt(0, 3),
            # A higher slot would take the first token of a zero-cached prompt: refused through every method.
            lambda: plan.slot_prefix(0, 100, 1),
            lambda: plan.prefill_seed_prompt(0, 100, 16),
            lambda: plan.prefill_prompt(0, 100, 16, 1),
            lambda: plan.decode_prompt(0, 100, 4),
        ],
    )
    # Slots that already exist keep working, at any depth.
    assert plan.slot_prefix(0, 99, 50)[0] in slot_firsts
    assert len(plan.prefill_prompt(0, 99, 16, 2)) == 18
    assert len(plan.decode_prompt(0, 0, 9)) == 6

    # Another rank has its own range.
    assert plan.remaining_zero_cached(1) == 4096
    plan.slot_prefix(1, 4095, 1)
    assert plan.remaining_zero_cached(1) == 0
    _assert_refused(plan, [lambda: plan.free_prompt(1, 1), lambda: plan.prefill_prompt(1, 0, 0, 1)])


def test_slot_indices_are_bounded_by_the_range_and_by_issued_zero_cached_prompts():
    plan = content.ContentPlan("s", LOW, SMALL_HIGH)
    _assert_refused(plan, [lambda: plan.slot_prefix(0, 4096, 1), lambda: plan.decode_prompt(0, 5000, 4)])
    for _ in range(10):
        plan.free_prompt(0, 1)
    _assert_refused(plan, [lambda: plan.slot_prefix(0, 4086, 1)])  # 4087 slots + 10 prompts > 4096
    assert len(plan.slot_prefix(0, 4085, 3)) == 3  # 4086 slots + 10 prompts == 4096
    assert plan.remaining_zero_cached(0) == 0
    _assert_refused(plan, [lambda: plan.free_prompt(0, 1)])


def _zero_cached_firsts(plan, count: int) -> list[int]:
    """First tokens of the next ``count`` zero-cached prompts of rank 0, prefill and free prompts in turn."""
    return [(plan.free_prompt(0, 1) if index % 2 else plan.prefill_prompt(0, 0, 0, 1))[0] for index in range(count)]


def test_a_rank_without_slots_issues_exactly_one_zero_cached_prompt_per_token_id():
    # A corner of the exhaustion rule: no slot sequence on the rank (a run of k == 0 points only). The range
    # holds 4,096 ids, so exactly 4,096 zero-cached prompts fit and the next one would repeat a first token.
    plan = content.ContentPlan("s", LOW, SMALL_HIGH)
    assert sorted(_zero_cached_firsts(plan, 4096)) == list(range(LOW, SMALL_HIGH))  # every id exactly once
    assert plan.stats()["slots"] == 0
    # Slot 0 would need a first token that a prompt already has.
    _assert_refused(plan, [lambda: plan.free_prompt(0, 1), lambda: plan.slot_prefix(0, 0, 1)])


def test_shot_range_is_exhausted_without_repeating_a_first_suffix_token():
    plan = content.ContentPlan("s", LOW, SMALL_HIGH)
    cache = PageCacheModel(1)
    deeper_seed = plan.slot_prefix(0, 0, 32)  # the cache holds the slot beyond the 16 tokens of this point
    cache.finish_prefill(deeper_seed)
    own_next = deeper_seed[16]
    firsts = []
    for _ in range(4095):  # every shot the range allows, each one stored before the next arrives
        shot = plan.prefill_prompt(0, 0, 16, 2)
        assert cache.cached(shot) == 16
        cache.finish_prefill(shot)
        firsts.append(shot[16])
    assert len(set(firsts)) == 4095
    assert own_next not in firsts
    assert set(firsts) | {own_next} == set(range(LOW, SMALL_HIGH))  # every id but the slot's next token
    _assert_refused(plan, [lambda: plan.prefill_prompt(0, 0, 16, 1), lambda: plan.prefill_prompt(0, 0, 16, 9)])
    # Other prefix lengths, slots and ranks have their own ranges.
    assert len(plan.prefill_prompt(0, 0, 32, 1)) == 33
    assert len(plan.prefill_prompt(0, 1, 16, 1)) == 17
    assert len(plan.prefill_prompt(1, 0, 16, 1)) == 17


# ---------------------------------------------------------------------------------------------------------
# The known limit: a prefill shot after a decode run on the same slot
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("context", [4, 40])
def test_prefill_shot_inside_a_decode_tail_is_refused(context):
    plan = content.ContentPlan("0", LOW, HIGH)
    length = context - 3
    plan.decode_prompt(0, 2, context)
    before = plan.stats()
    for cached in range(length, length + 6):
        with pytest.raises(ValueError, match="decode run"):
            plan.prefill_prompt(0, 2, cached, 4)
    assert plan.stats() == before
    # Outside the six stored generated tokens the shot is safe: below the decode prompt the cache holds the
    # slot's own next token, and from length + 6 on the decode run stored nothing.
    assert len(plan.prefill_prompt(0, 2, length + 6, 4)) == length + 10
    if length > 1:
        assert len(plan.prefill_prompt(0, 2, length - 1, 4)) == length + 3
    # Other slots and ranks, zero-cached prompts, seeds and further decode runs are not affected.
    assert len(plan.prefill_prompt(0, 3, length, 4)) == length + 4
    assert len(plan.prefill_prompt(1, 2, length, 4)) == length + 4
    assert len(plan.prefill_prompt(0, 2, 0, 4)) == 4
    assert len(plan.prefill_seed_prompt(0, 2, length)) == length
    assert len(plan.decode_prompt(0, 2, context + 2)) == length + 2
    with pytest.raises(ValueError, match="decode run"):
        plan.prefill_prompt(0, 2, length + 6, 4)  # now inside the tail of the second decode run


# ---------------------------------------------------------------------------------------------------------
# Text: the recipe that turns dataset records into texts
# ---------------------------------------------------------------------------------------------------------

FAKE_QUESTION = "How does a prefix cache decide which tokens it can reuse?"
FAKE_ANSWER = "It compares the new prompt with stored prompts, page by page."
FAKE_TWO_TURNS = f"{FAKE_QUESTION}\n{FAKE_ANSWER}"
FAKE_KEPT_TURN = "A single turn that is long enough to be kept by the length rule on its own, with room."
FAKE_ODD_TURN = "Another single turn of fake text, also longer than sixty-four characters in total."
FAKE_NUMBER_TURN = "A turn whose value is a number is written as text, like every other value."
# The first byte of the SHA-256 of each FAKE text, worked out with hashlib outside the module. An even byte
# puts a text into the kept half.
FAKE_FIRST_BYTES = {
    FAKE_TWO_TURNS: 114,
    FAKE_KEPT_TURN: 128,
    FAKE_ODD_TURN: 11,
    f"{FAKE_NUMBER_TURN}\n7": 48,
    "x" * 64: 124,
    "y" * 64: 255,
    "v" * 63: 86,
}


def test_the_text_recipe_joins_the_turn_values_and_keeps_the_even_half_of_the_long_texts():
    for text, first_byte in FAKE_FIRST_BYTES.items():
        assert hashlib.sha256(text.encode("utf-8")).digest()[0] == first_byte
    records = [
        # Kept: the values of the turns, joined by a newline. No other key is read.
        {"id": "fake-0", "conversations": [{"from": "human", "value": FAKE_QUESTION}, {"value": FAKE_ANSWER}]},
        # Dropped: long enough, but in the odd half.
        {"conversations": [{"from": "human", "value": FAKE_ODD_TURN}]},
        {"conversations": [{"value": FAKE_KEPT_TURN}]},
        # Dropped: 63 characters, although its hash is even.
        {"conversations": [{"value": "v" * 63}]},
        # Kept: 64 characters are enough. The next one has 64 too and is in the odd half.
        {"conversations": [{"value": "x" * 64}]},
        {"conversations": [{"value": "y" * 64}]},
        # Kept, and the same text as the first record: a turn without a value adds nothing, not even a newline.
        # That is a turn without the key and a turn whose value is an empty string, None or zero.
        {
            "conversations": [
                {"from": "system"},
                {"value": FAKE_QUESTION},
                {"value": ""},
                {"value": None},
                {"value": 0},
                {"value": FAKE_ANSWER},
            ]
        },
        # Kept: a value that is not a string is written as one.
        {"conversations": [{"value": FAKE_NUMBER_TURN}, {"value": 7}]},
        # Dropped: records without a turn have no text.
        {"conversations": []},
        {"conversations": None},
        {"id": "fake-no-turns"},
        {},
        # Kept: 64 characters. The last one cannot be encoded as UTF-8 and is left out of the hashed bytes,
        # which are those of the 63-character text above; the text itself keeps it.
        {"conversations": [{"value": "v" * 63 + "\ud800"}]},
    ]
    before = repr(records)

    assert core_content.conversation_texts(records) == [
        FAKE_TWO_TURNS,
        FAKE_KEPT_TURN,
        "x" * 64,
        FAKE_TWO_TURNS,
        f"{FAKE_NUMBER_TURN}\n7",
        "v" * 63 + "\ud800",
    ]
    assert repr(records) == before  # the records are read, not changed
    # A dataset without a kept text gives an empty list; what that means is the caller's decision.
    assert core_content.conversation_texts([]) == []
    assert core_content.conversation_texts([records[1], records[3], records[5], {}]) == []
    assert (core_content.MIN_TEXT_CHARACTERS, core_content.COLLECTION_POOL) == (64, "conversation_sha256_even")


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ({"conversations": []}, "a list of records"),
        # The first bad record is the one that is named.
        ([{"conversations": []}, "text", 7], "record 1 .* must be a mapping"),
        ([{}, {"conversations": {"value": "text"}}], "record 1 .* 'conversations' must be a list"),
        ([{"conversations": [{"value": "text"}, "text"]}], "record 0 .* turn 1 must be a mapping"),
    ],
)
def test_the_text_recipe_refuses_records_it_cannot_read(records, message):
    with pytest.raises(ValueError, match=message):
        core_content.conversation_texts(records)


# ---------------------------------------------------------------------------------------------------------
# Text: the pool of tokenized conversations
# ---------------------------------------------------------------------------------------------------------


def _fake_conversations(seed: int, count: int, token_low: int, token_high: int, shortest: int = 1) -> list[list[int]]:
    """``count`` FAKE conversations of ``shortest`` to 40 random ids of the range each."""
    rng = random.Random(seed)
    return [[rng.randrange(token_low, token_high) for _ in range(rng.randint(shortest, 40))] for _ in range(count)]


def _pool_facts(pool) -> tuple:
    """Everything a pool shows of itself."""
    return (
        (pool.token_low, pool.token_high, pool.frozen),
        (pool.conversations, pool.tokens, pool.dropped_tokens, pool.dropped_conversations),
        [pool.conversation(index).tolist() for index in range(pool.conversations)],
    )


def test_a_pool_keeps_the_ids_inside_the_range_and_counts_what_it_drops():
    conversations = [
        [LOW, LOW + 1, HIGH - 1],  # both ends of the range are kept
        [LOW - 1, HIGH, 2**40, -5],  # no id inside the range: the conversation is dropped
        [],  # no id at all: dropped as well
        (LOW + 5, HIGH + 3, LOW + 6, 0),  # a tuple; the ids outside are left out, the others keep their order
        array("I", [LOW + 7, LOW + 7]),
    ]
    before = repr(conversations)
    pool = content.TextPool(conversations, LOW, HIGH)

    assert _pool_facts(pool) == (
        (LOW, HIGH, False),
        (3, 7, 6, 2),
        [[LOW, LOW + 1, HIGH - 1], [LOW + 5, LOW + 6], [LOW + 7, LOW + 7]],
    )
    assert repr(conversations) == before
    for index in range(3):
        stored = pool.conversation(index)
        assert type(stored) is array and stored.typecode == "I"
        assert pool.conversation(index) is stored  # the stored object, not a copy
    assert pool.conversation(2) is not conversations[4]

    # Further conversations follow the same rules, from any iterable.
    pool.add(ids for ids in ([HIGH, LOW + 9], [HIGH + 1]))
    assert _pool_facts(pool)[1:] == (
        (4, 8, 8, 3),
        [[LOW, LOW + 1, HIGH - 1], [LOW + 5, LOW + 6], [LOW + 7, LOW + 7], [LOW + 9]],
    )
    pool.add([])
    assert _pool_facts(pool)[1][0] == 4


@pytest.mark.parametrize(
    ("conversations", "message"),
    [
        (None, "must be an iterable"),
        ([LOW, LOW + 1], r"conversations\[0\] must be a list"),  # one flat list of ids
        ([[LOW], "text"], r"conversations\[1\] must be a list"),  # a good conversation ahead of the bad one
        ([[LOW, True]], r"conversations\[0\] .* not an int: bool"),
    ],
)
def test_a_pool_refuses_what_is_not_lists_of_plain_ints_and_changes_nothing(conversations, message):
    with pytest.raises(TypeError, match=message):
        content.TextPool(conversations, LOW, HIGH)
    pool = content.TextPool([[LOW, HIGH]], LOW, HIGH)
    before = _pool_facts(pool)
    with pytest.raises(TypeError, match=message):
        pool.add(conversations)
    # The good conversations ahead of the bad one were not added either.
    assert _pool_facts(pool) == before


def test_a_plan_built_while_conversations_are_read_refuses_the_addition():
    pool = content.TextPool(_fake_conversations(1, 20, LOW, HIGH), LOW, HIGH)
    before = _pool_facts(pool)

    def conversations():
        yield [LOW + 1, LOW + 2]
        content.ContentPlan("0", LOW, HIGH, pool)
        yield [LOW + 3]

    with pytest.raises(RuntimeError, match="a ContentPlan was built on it while the conversations were read"):
        pool.add(conversations())

    # The plan froze the pool, and nothing the iterable gave was added to it.
    assert pool.frozen is True
    assert _pool_facts(pool)[1:] == before[1:]


def test_the_first_plan_built_on_a_pool_freezes_it():
    pool = content.TextPool(_fake_conversations(1, 20, LOW, HIGH), LOW, HIGH)
    pool.add([[LOW + 1, LOW + 2]])  # a pool grows in batches before a plan exists
    assert pool.frozen is False

    plan = content.ContentPlan("0", LOW, HIGH, pool)
    assert pool.frozen is True
    before = _pool_facts(pool)
    with pytest.raises(RuntimeError, match="the text pool is frozen"):
        pool.add([[LOW + 3]])
    assert _pool_facts(pool) == before
    # A frozen pool serves further plans, and the same seed then gives the same content.
    again = content.ContentPlan("0", LOW, HIGH, pool)
    assert again.slot_prefix(0, 3, 40) == plan.slot_prefix(0, 3, 40)
    assert again.free_prompt(1, 40) == plan.free_prompt(1, 40)


def test_a_plan_refuses_a_pool_it_cannot_use():
    # A pool without a conversation can be built, also one that dropped every conversation it was given.
    for conversations in ([], [[HIGH], [LOW - 1, HIGH + 1], []]):
        empty = content.TextPool(conversations, LOW, HIGH)
        assert (empty.conversations, empty.tokens) == (0, 0)
        with pytest.raises(ValueError, match="holds no conversation"):
            content.ContentPlan("0", LOW, HIGH, empty)
        # The refused plan did not freeze it: it can still grow, and a plan then takes it.
        assert empty.frozen is False
        empty.add([[LOW + 4]])
        assert content.ContentPlan("0", LOW, HIGH, empty).slot_prefix(0, 0, 2)[1:] == [LOW + 4]

    # The range of a pool must hold the token range of the plan: a narrower pool would leave ordinary ids out
    # of the text.
    pool = content.TextPool([[LOW]], LOW, HIGH)
    for token_low, token_high in ((LOW, HIGH + 1), (LOW - 1, HIGH), (LOW + 1, HIGH + 1)):
        with pytest.raises(ValueError, match="does not hold the plan's token range"):
            content.ContentPlan("0", token_low, token_high, pool)
    assert pool.frozen is False


# ---------------------------------------------------------------------------------------------------------
# Text: chains against an independent restatement
# ---------------------------------------------------------------------------------------------------------

# A FAKE pool whose ids say which conversation they come from.
PINNED_POOL = [[11, 12, 13], [21, 22], [31, 32, 33, 34], [41], [51, 52, 53, 54, 55], [61, 62], [71, 72, 73]]


def test_pinned_vectors_identify_the_text_content_of_a_seed_and_a_pool():
    # As for the seeded ids above: a change here changes what a recorded seed means for a recorded dataset, so
    # it needs a new STREAM_DOMAIN version. The literals were computed with _reference_chain and
    # _reference_stream (not with the module) and are pinned because the module gave the same values.
    plan = content.ContentPlan("0", 0, 4096, content.TextPool(PINNED_POOL, 0, 4096))
    # The first token is allocated: it is the first token of the same slot with seeded ids (466, pinned
    # above). The 20 ids of the pool follow as whole conversations, each once.
    assert plan.slot_prefix(0, 0, 21) == [
        *(466, 71, 72, 73, 11, 12, 13, 41, 21, 22),
        *(51, 52, 53, 54, 55, 61, 62, 31, 32, 33, 34),
    ]
    # A zero-cached prompt: the allocated first token of the seeded prompt above (1987), then its own chain.
    assert plan.free_prompt(1, 12) == [1987, 21, 22, 11, 12, 13, 31, 32, 33, 34, 51, 52]
    # The first two shots of one (rank, slot, k): the slot's first four tokens, an allocated first suffix
    # token (the offset of (1, 2, 4) for shot 0 and the next id upwards for shot 1; the slot's own next token,
    # 12, is not near), then the chains of (1, 2, 4, 0) and of (1, 2, 4, 1).
    assert plan.prefill_prompt(1, 2, 4, 6) == [1990, 61, 62, 11, 4084, 31, 32, 33, 34, 51]
    assert plan.prefill_prompt(1, 2, 4, 6) == [1990, 61, 62, 11, 4085, 71, 72, 73, 51, 52]
    # A seed of two characters and three UTF-8 bytes: the length in front of the seed counts bytes.
    other = content.ContentPlan("s\u00e9", 0, 4096, content.TextPool(PINNED_POOL, 0, 4096))
    assert other.slot_prefix(0, 0, 10) == [3506, 21, 22, 71, 72, 73, 31, 32, 33, 34]


def _reference_shot_firsts(token_low: int, token_high: int, start: int, next_token: int) -> list[int]:
    """Every first suffix token of one ``(rank, slot, k)`` in shot order, restated from "Content layout".

    The token range as a circle from the offset, without one element: the slot's own next token, or, when that
    is a text id outside the range, the id of the range it falls on modulo the size of the range.
    """
    vocab_size = token_high - token_low
    circle = [token_low + (start + step) % vocab_size for step in range(vocab_size)]
    circle.remove(token_low + (next_token - token_low) % vocab_size)
    return circle


def test_a_chain_does_not_depend_on_how_it_is_consumed():
    fake = _fake_conversations(7, 50, LOW, HIGH)
    total = sum(len(ids) for ids in fake)
    assert total > 600

    def new_plan():
        return content.ContentPlan("0", LOW, HIGH, content.TextPool(fake, LOW, HIGH))

    whole = new_plan().slot_prefix(0, 5, total + 1)
    assert whole[1:] == _reference_chain("0", fake, "slot", (0, 5))
    piecewise = new_plan()
    for length in (1, 2, 3, 9, 10, 17, 64, 65, total, total + 1):
        assert piecewise.slot_prefix(0, 5, length) == whole[:length]
    backwards = new_plan()
    for length in (total + 1, 64, 1):
        assert backwards.slot_prefix(0, 5, length) == whole[:length]
    token_by_token = new_plan()
    assert [token_by_token.slot_prefix(0, 5, length)[-1] for length in range(1, 301)] == whole[:300]
    # A shot needs seq[cached]; asking for it first must not change the sequence either.
    lookahead = new_plan()
    assert lookahead.prefill_prompt(0, 5, 500, 2)[:500] == whole[:500]
    assert lookahead.slot_prefix(0, 5, total + 1) == whole


def test_a_chain_is_every_conversation_of_the_pool_once_in_an_order_of_its_own():
    # Conversation i holds ids from LOW + 100 * i on, so a chain shows which conversations it is made of.
    fake = [[LOW + 100 * index + position for position in range(1 + index % 7)] for index in range(40)]
    pool = content.TextPool(fake, LOW, HIGH)
    plan = content.ContentPlan("0", LOW, HIGH, pool)
    chains = [
        plan.slot_prefix(0, 0, pool.tokens + 1)[1:],
        plan.slot_prefix(0, 1, pool.tokens + 1)[1:],
        plan.slot_prefix(1, 0, pool.tokens + 1)[1:],
        plan.free_prompt(0, pool.tokens + 1)[1:],
        plan.prefill_prompt(0, 0, 0, pool.tokens + 1)[1:],
        plan.prefill_prompt(0, 0, 3, pool.tokens + 1)[4:],
        plan.prefill_prompt(0, 0, 3, pool.tokens + 1)[4:],
    ]
    orders = []
    for chain in chains:
        # Cut where the conversation changes: the pieces are whole conversations with nothing between them.
        pieces = [list(piece) for _, piece in itertools.groupby(chain, key=lambda token: (token - LOW) // 100)]
        assert sorted(pieces) == sorted(fake)  # every conversation, each exactly once
        orders.append(tuple((piece[0] - LOW) // 100 for piece in pieces))
    assert len(set(orders)) == len(orders)  # each key has its own order
    assert tuple(range(40)) not in orders  # and none is the order of the pool


def _plan_facts(plan) -> tuple:
    return (plan.stats(), [plan.remaining_zero_cached(rank) for rank in range(RANKS)])


def test_a_prompt_the_pool_is_too_short_for_is_refused_and_changes_nothing():
    fake = _fake_conversations(11, 12, LOW, HIGH)
    total = sum(len(ids) for ids in fake)

    def new_plan():
        plan = content.ContentPlan("0", LOW, HIGH, content.TextPool(fake, LOW, HIGH))
        plan.slot_prefix(0, 0, 5)
        plan.prefill_prompt(0, 1, 4, 3)
        plan.free_prompt(0, 3)
        plan.decode_prompt(1, 0, 9)
        return plan

    plan, twin = new_plan(), new_plan()
    before = _plan_facts(plan)
    # Each call needs one token more than a chain holds, and names the chain that is too short.
    refused = [
        (lambda: plan.slot_prefix(0, 0, total + 2), "slot:0:0"),  # a slot that exists
        (lambda: plan.slot_prefix(0, 7, total + 2), "slot:0:7"),  # a slot that would be new
        (lambda: plan.free_prompt(0, total + 2), "zero:0:1"),  # the second zero-cached prompt of rank 0
        (lambda: plan.prefill_prompt(0, 1, 4, total + 2), "shot:0:1:4:1"),  # the suffix of the second shot
    ]
    for call, key in refused:
        with pytest.raises(ValueError, match=f"text pool exhausted: the chain {key} "):
            call()
        assert _plan_facts(plan) == before

    # The refused calls took no first token, no shot number and no token of a chain: the plan goes on exactly
    # as its twin, which never made them. The last three prompts use a chain up to its last token.
    def later_calls(each):
        return [
            each.free_prompt(0, 4),
            each.prefill_prompt(0, 1, 4, 3),
            each.slot_prefix(0, 7, 6),
            each.prefill_prompt(0, 9, 4, 2),
            each.slot_prefix(0, 0, total + 1),
            each.free_prompt(0, total + 1),
            each.prefill_prompt(0, 2, total, total + 1),
        ]

    assert later_calls(plan) == later_calls(twin)
    assert _plan_facts(plan) == _plan_facts(twin)


# ---------------------------------------------------------------------------------------------------------
# Text: the invariants and the simulated runs with very repetitive text
# ---------------------------------------------------------------------------------------------------------

REPETITIVE_POOLS = ("shared-openings", "one-token", "one-conversation", "outside-the-range")
FAKE_REPEATED_TOKEN_OFFSET = 123


def _repetitive_conversations(kind: str, token_low: int, token_high: int) -> list[list[int]]:
    """FAKE conversations of very repetitive text, with ids of ``[token_low, token_high)`` or, in the last kind,
    outside it.

    ``shared-openings``: 64 conversations that all begin with the same 150 tokens, more than two pages of 64,
    and end with one to nine tokens of their own. The opening repeats five ids in a cycle.
    ``one-token``: 48 conversations of 20 to 67 tokens in which every token is the same id.
    ``one-conversation``: a single conversation of 3,000 tokens, so that every chain is the same text.
    ``outside-the-range``: 48 conversations of 40 to 87 tokens, made of three ids that lie outside the token
    range in a cycle: one below it and two at or above it, as the ids of special and added tokens do.
    """
    rng = random.Random(64)
    if kind == "shared-openings":
        opening = [token_low + 7 + position % 5 for position in range(150)]
        return [
            [*opening, *(rng.randrange(token_low, token_high) for _ in range(1 + index % 9))] for index in range(64)
        ]
    if kind == "one-token":
        return [[token_low + FAKE_REPEATED_TOKEN_OFFSET] * (20 + index) for index in range(48)]
    if kind == "outside-the-range":
        outside = (token_low - 1, token_high, token_high + 7)
        return [[outside[(index + position) % 3] for position in range(40 + index)] for index in range(48)]
    assert kind == "one-conversation"
    return [[rng.randrange(token_low, token_high) for _ in range(3000)]]


def _repetitive_plan(kind: str, seed: str = "0", token_low: int = LOW, token_high: int = HIGH):
    # The pool keeps more ids than the plan allocates from, as the launcher's pool does.
    conversations = _repetitive_conversations(kind, token_low, token_high)
    pool = content.TextPool(conversations, 0, token_high + FAKE_POOL_IDS_ABOVE)
    assert pool.dropped_tokens == 0
    return content.ContentPlan(seed, token_low, token_high, pool)


def test_i4_a_text_keeps_the_ids_its_pool_keeps_and_only_those():
    # Every third id of the FAKE text is outside the token range of the plan, as the id of a special or an added
    # token is. The pool keeps the two of them that lie inside its own range and leaves out the third.
    rng = random.Random(4)
    fake = [
        [
            rng.choice((LOW - 1, HIGH, HIGH + 7)) if position % 3 == 0 else rng.randrange(LOW, HIGH)
            for position in range(30)
        ]
        for _ in range(40)
    ]
    pool_high = HIGH + 7
    dropped = sum(ids.count(HIGH + 7) for ids in fake)
    assert 100 < dropped < 300
    pool = content.TextPool(fake, 0, pool_high)
    assert (pool.conversations, pool.tokens, pool.dropped_tokens, pool.dropped_conversations) == (
        40,
        1200 - dropped,
        dropped,
        0,
    )
    plan = content.ContentPlan("0", LOW, HIGH, pool)
    # The chain is made of what the pool kept, the ids outside the token range among them.
    chain = plan.slot_prefix(0, 6, pool.tokens + 1)[1:]
    assert {LOW - 1, HIGH} <= set(chain) and HIGH + 7 not in chain
    prompts = [
        plan.slot_prefix(1, 4095, 500),
        plan.prefill_seed_prompt(1, 0, 64),
        plan.decode_prompt(0, 9, 300),
        plan.free_prompt(0, 200),
        *(plan.prefill_prompt(0, 2, 0, 50) for _ in range(20)),
        *(plan.prefill_prompt(0, 2, 16, 50) for _ in range(20)),
    ]
    for prompt in prompts:
        # No id the pool left out reaches a prompt, and the allocated first token is inside the token range.
        assert max(prompt) < pool_high
        assert LOW <= prompt[0] < HIGH
    # So is the allocated first new token of a shot with cached tokens.
    assert all(LOW <= prompt[16] < HIGH for prompt in prompts[-20:])
    assert any(token in (LOW - 1, HIGH) for prompt in prompts for token in prompt)


@pytest.mark.parametrize("before_the_offset", [True, False])
def test_no_shot_gets_a_next_token_that_lies_just_before_or_at_the_start_offset(before_the_offset):
    # FAKE text of one id of the token range: the element the walk over the range reaches last (it lies just
    # before the start offset) or first (it is the start offset). All 4,095 shots are issued, so the walk
    # passes it either way.
    cached = 8
    start = _reference_stream("0", LOW, SMALL_HIGH, "off", (0, 0, cached), 1)[0][0] - LOW
    assert 0 < start < 4095  # so the first case lies below the offset and neither case wraps
    next_token = LOW + start - 1 if before_the_offset else LOW + start
    plan = content.ContentPlan("0", LOW, SMALL_HIGH, content.TextPool([[next_token] * 40], LOW, SMALL_HIGH))
    assert plan.slot_prefix(0, 0, cached + 1)[cached] == next_token
    # Shots of two new tokens: the one new token of a one-token shot of a text plan is the next token itself.
    firsts = [plan.prefill_prompt(0, 0, cached, 2)[cached] for _ in range(4095)]
    assert next_token not in firsts
    assert firsts == _reference_shot_firsts(LOW, SMALL_HIGH, start, next_token)
    assert sorted([*firsts, next_token]) == list(range(LOW, SMALL_HIGH))


# ---------------------------------------------------------------------------------------------------------
# One new token of a text plan is text
# ---------------------------------------------------------------------------------------------------------


def _two_id_plan(token_high: int = HIGH):
    """A plan over FAKE text that holds two ids only, 911 and 922, both below the token range."""
    pool = content.TextPool([[911, 922] * 40, [922, 911] * 40], 0, token_high)
    return content.ContentPlan("0", LOW, token_high, pool)


def test_a_one_token_zero_cached_shot_of_a_text_plan_is_a_token_of_the_text():
    plan = _two_id_plan()

    shots = [plan.prefill_prompt(0, slot, 0, 1) for slot in (0, 1, 0, 1)]

    # Every shot is one token of the text. No id of the token range was allocated for it.
    assert all(len(shot) == 1 and shot[0] in (911, 922) for shot in shots)
    assert plan.source == content.CONTENT_TEXT_CHAINS
    assert plan.stats()["zero_cached_prompts"] == 4
    assert plan.remaining_zero_cached(0) == HIGH - LOW
    # The token is the first one of a chain of its own, so it does not depend on what was issued before.
    again = _two_id_plan()
    again.prefill_prompt(0, 0, 0, 7)
    again.free_prompt(0, 9)
    assert [again.prefill_prompt(0, 0, 0, 1) for _ in range(4)] == shots
    # Another rank has chains of its own, and a free prompt of one token keeps its allocated id.
    assert len(plan.prefill_prompt(1, 0, 0, 1)) == 1
    free = plan.free_prompt(0, 1)
    assert len(free) == 1 and LOW <= free[0] < HIGH
    # A longer zero-cached prompt starts with an allocated id, and its other tokens are text.
    longer = plan.prefill_prompt(0, 0, 0, 3)
    assert LOW <= longer[0] < HIGH and set(longer[1:]) <= {911, 922}


def test_a_one_token_zero_cached_shot_of_a_seeded_plan_keeps_its_allocated_token():
    plan = content.ContentPlan("0", LOW, HIGH)

    shots = [plan.prefill_prompt(0, 0, 0, 1) for _ in range(50)]

    assert len({shot[0] for shot in shots}) == 50 and all(LOW <= shot[0] < HIGH for shot in shots)
    assert plan.remaining_zero_cached(0) == HIGH - LOW - 50


@pytest.mark.parametrize("cached", [1, 16, 64])
def test_a_one_token_cached_shot_of_a_text_plan_is_the_slots_own_next_token(cached):
    plan = _two_id_plan()
    own = plan.slot_prefix(0, 3, cached + 1)

    shots = [plan.prefill_prompt(0, 3, cached, 1) for _ in range(5)]

    # The warm shot, the measured shot and every re-stage are the same prompt: the slot one token further.
    assert shots == [own] * 5
    assert own[cached] in (911, 922)
    assert plan.stats()["shots"] == 5
    # A shot of more new tokens on the same slot and prefix still leaves the slot's path at its first new
    # token, and the shots of that kind count from their first one.
    wider = [plan.prefill_prompt(0, 3, cached, 2) for _ in range(3)]
    assert all(shot[:cached] == own[:cached] and shot[cached] != own[cached] for shot in wider)
    assert len({shot[cached] for shot in wider}) == 3
    fresh = _two_id_plan()
    assert [fresh.prefill_prompt(0, 3, cached, 2) for _ in range(3)] == wider
    # The seeded plan allocates the one new token, as before.
    seeded = content.ContentPlan("0", LOW, HIGH)
    firsts = [seeded.prefill_prompt(0, 3, cached, 1)[cached] for _ in range(5)]
    assert len(set(firsts)) == 5 and seeded.slot_prefix(0, 3, cached + 1)[cached] not in firsts


@pytest.mark.parametrize("page_size", [1, 16])
def test_one_token_shots_of_a_text_plan_get_their_planned_counts_when_they_repeat(page_size):
    # The same one-token prompt is sent again and again, on a cache that holds it: the count stays the planned
    # one, because the last token of a prompt is never reported cached.
    plan = _two_id_plan()
    cache = PageCacheModel(page_size)
    cached = 2 * page_size

    for _ in range(4):
        zero = [plan.prefill_prompt(0, slot, 0, 1) for slot in range(3)]
        assert _submit(cache, zero, one_by_one=True) == [0, 0, 0]
    assert _submit(cache, [plan.prefill_seed_prompt(0, slot, cached) for slot in range(3)], one_by_one=False)
    for _ in range(4):
        shots = [plan.prefill_prompt(0, slot, cached, 1) for slot in range(3)]
        assert _submit(cache, shots, one_by_one=True) == [cached] * 3
    # A zero-cached prompt of two tokens, issued after the one-token prompts were stored, finds nothing.
    later = [plan.prefill_prompt(0, slot, 0, 2) for slot in range(3)]
    assert _submit(cache, later, one_by_one=True) == [0, 0, 0]


def test_a_first_token_that_a_one_token_text_prompt_was_is_passed_over():
    # FAKE text of one id: the id the first zero-cached prompt of rank 0 would be given as its first token.
    rotation = _reference_stream("0", LOW, SMALL_HIGH, "rot", (0,), 1)[0][0] - LOW
    first = LOW + (rotation - 1) % 4096
    second = LOW + (rotation - 2) % 4096
    plan = content.ContentPlan("0", LOW, SMALL_HIGH, content.TextPool([[first] * 40], LOW, SMALL_HIGH))

    assert plan.prefill_prompt(0, 0, 0, 1) == [first]
    assert plan.remaining_zero_cached(0) == 4096

    # At page size 1 the cache now holds that id. The next zero-cached prompt does not start with it, so it
    # finds nothing, and the id is used up with the one the prompt took.
    cache = PageCacheModel(1)
    cache.finish_prefill([first])
    longer = plan.prefill_prompt(0, 0, 0, 2)
    assert longer[0] == second and cache.cached(longer) == 0
    assert plan.remaining_zero_cached(0) == 4094
    # Without the one-token prompt the same call gives the id, which would be one cached token.
    untouched = content.ContentPlan("0", LOW, SMALL_HIGH, content.TextPool([[first] * 40], LOW, SMALL_HIGH))
    assert untouched.prefill_prompt(0, 0, 0, 2)[0] == first and cache.cached([first, first]) == 1
    # Another rank has not stored the id, and gives its own first tokens as before.
    other = _reference_stream("0", LOW, SMALL_HIGH, "rot", (1,), 1)[0][0] - LOW
    assert plan.prefill_prompt(1, 0, 0, 2)[0] == LOW + (other - 1) % 4096


@pytest.mark.parametrize("kind", REPETITIVE_POOLS)
def test_i2_first_suffix_tokens_are_distinct_and_never_the_slots_next_token_with_repetitive_text(kind):
    plan = _repetitive_plan(kind)
    keys = [(0, 0, 1), (0, 0, 16), (0, 0, 17), (0, 1, 16), (1, 0, 16), (1, 7, 256)]
    firsts: dict[tuple[int, int, int], list[int]] = {key: [] for key in keys}
    for _ in range(200):  # interleaved: warm shots, measured shots and re-stages of several points
        for rank, slot, cached in keys:
            firsts[(rank, slot, cached)].append(plan.prefill_prompt(rank, slot, cached, 2)[cached])
    for (rank, slot, cached), tokens in firsts.items():
        own_next = plan.slot_prefix(rank, slot, cached + 1)[cached]
        assert len(set(tokens)) == 200
        assert own_next not in tokens
    if kind == "one-token":
        # Every slot goes on with the one id of the pool, so that id is the token every shot had to avoid.
        assert {plan.slot_prefix(rank, slot, cached + 1)[cached] for rank, slot, cached in keys} == {
            LOW + FAKE_REPEATED_TOKEN_OFFSET
        }


@pytest.mark.parametrize("generated_in_range", [False, True], ids=["generated-outside", "generated-inside"])
@pytest.mark.parametrize("one_by_one", [False, True], ids=["one-batch", "split-batches"])
@pytest.mark.parametrize("order", ["ascending", "descending", "shuffled"])
@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("kind", REPETITIVE_POOLS)
def test_simulated_text_run_gets_the_planned_cached_tokens(kind, page_size, order, one_by_one, generated_in_range):
    # The sweeps of the seeded run above, with every prompt made of very repetitive text: at page size 1 one
    # token that two prompts share where none was planned changes a count, and at page size 64 a whole page.
    _simulate_and_check(_repetitive_plan(kind), page_size, order, one_by_one, generated_in_range)


# ---------------------------------------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ((0, 0, 4096), TypeError),  # the seed is a string
        (("", 0, 4096), ValueError),
        (("0", 0, 4095), ValueError),  # one id short of the minimum range
        (("0", 5000, 5000), ValueError),
        (("0", 0, 2**32 + 1), ValueError),  # ids are stored in 32 bits
    ],
)
def test_plan_rejects_bad_construction_arguments(arguments, error):
    with pytest.raises(error):
        content.ContentPlan(*arguments)


# ---------------------------------------------------------------------------------------------------------
# Request ids
# ---------------------------------------------------------------------------------------------------------

_RUN_IDS = [
    "run",
    "run-1",
    "2026.11.14_cell-07",
    "-",
    "p1",
    "a-p1-seed0-r0-s0-e",  # looks like the tail of an id
    "sglb-x-p1-meas0-r0-s0-e",  # is itself an id
    "x-p2-run",
]


def test_request_id_round_trips_including_hyphenated_run_ids():
    for run_id, benchmark_id, stage, attempt, rank, slot in itertools.product(
        _RUN_IDS, (0, 1, 10, 123456), content.STAGES, (0, 1, 12), (0, 3), (0, 1, 10, 4095)
    ):
        rid = content.request_id(run_id, benchmark_id, stage, attempt, rank, slot)
        parts = content.parse_request_id(rid)
        assert parts == {
            "run_id": run_id,
            "benchmark_id": benchmark_id,
            "stage": stage,
            "attempt": attempt,
            "rank": rank,
            "slot": slot,
        }
        assert all(type(parts[key]) is int for key in ("benchmark_id", "attempt", "rank", "slot"))
        assert content.request_id(**parts) == rid


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        (("run", 1, "measure", 0, 0, 0), ValueError),  # bad stage
        (("", 1, "meas", 0, 0, 0), ValueError),  # bad run id
        (("a b", 1, "meas", 0, 0, 0), ValueError),
        (("run\n", 1, "meas", 0, 0, 0), ValueError),
        (("run", -1, "meas", 0, 0, 0), ValueError),  # bad numbers
        (("run", True, "meas", 0, 0, 0), TypeError),
        (("run", 1, "meas", 0, "0", 0), TypeError),
    ],
)
def test_request_id_rejects_bad_parts(arguments, error):
    with pytest.raises(error):
        content.request_id(*arguments)


@pytest.mark.parametrize(
    "foreign",
    [
        None,
        "HEALTH_CHECK_1",
        "0f8fad5bd9cb469fa16570867728950e",
        "sglb-x-p1-meas0-r0-s0",  # no terminator
        "sglb-x-p1-meas0-r0-s0-e\n",  # request_id never emits a newline
        "sglb-x-p01-meas0-r0-s0-e",  # leading zero
        "sglb-x-p+1-meas0-r0-s0-e",  # sign
        "sglb-x-p1-test0-r0-s0-e",  # unknown stage
        "sglb-x-p1-meas0-s0-r0-e",  # fields swapped
        "SGLB-x-p1-meas0-r0-s0-e",
    ],
)
def test_parse_request_id_returns_none_for_foreign_ids(foreign):
    assert content.parse_request_id(foreign) is None


def test_request_ids_of_a_full_run_are_unique_and_prefix_free():
    ids = [content.request_id("run-1", 0, "free", 0, rank, 0) for rank in range(RANKS)]
    for benchmark_id in range(1, 41):
        stages = ("seed", "warm", "meas") if benchmark_id <= 20 else ("seed", "run")
        for stage, attempt, rank, slot in itertools.product(stages, (0, 1), range(RANKS), range(130)):
            ids.append(content.request_id("run-1", benchmark_id, stage, attempt, rank, slot))
    assert len(set(ids)) == len(ids) == RANKS + 20 * 3 * 2 * RANKS * 130 + 20 * 2 * 2 * RANKS * 130
    assert not any(rid.startswith("HEALTH_CHECK") for rid in ids)

    def prefix_pairs(strings: list[str]) -> int:
        # In sorted order a string and the strings it is a prefix of are neighbours, so adjacent pairs suffice
        # to tell whether any pair exists.
        ordered = sorted(strings)
        return sum(1 for shorter, longer in itertools.pairwise(ordered) if longer.startswith(shorter))

    # SGLang aborts every request whose id starts with the aborted id, so no id may be a prefix of another.
    assert prefix_pairs(ids) == 0
    # Without the terminator slot 1 is a prefix of slots 10 to 19 and 100 to 129.
    assert prefix_pairs([rid.removesuffix("-e") for rid in ids]) > 0
    assert "sglb-run-1-p5-meas0-r0-s10-e".startswith("sglb-run-1-p5-meas0-r0-s1")


# ---------------------------------------------------------------------------------------------------------
# The words of a request and of a result
# ---------------------------------------------------------------------------------------------------------


def test_the_two_sources_have_the_words_of_the_request_and_the_result_both_ways():
    seeded = content.ContentPlan("0", LOW, HIGH)
    text = _two_id_plan()
    assert (seeded.source, text.source) == (content.CONTENT_SEEDED_IDS, content.CONTENT_TEXT_CHAINS)
    # The module keeps its own name of the text source, which a request and a result do not know.
    assert text.source == "dataset_text_chains"
    assert text.source not in contract.CONTENT_SOURCES
    assert content.content_word(seeded.source) == contract.CONTENT_SEEDED_TOKEN_IDS == "seeded_token_ids"
    assert content.content_word(text.source) == contract.CONTENT_DATASET_TEXT == "dataset_text"
    assert content.content_source(contract.CONTENT_SEEDED_TOKEN_IDS) == content.CONTENT_SEEDED_IDS
    assert content.content_source(contract.CONTENT_DATASET_TEXT) == content.CONTENT_TEXT_CHAINS
    # Every word a request can name is the word of one source, but the one that leaves the choice open.
    words = [word for word in contract.CONTENT_SOURCES if word != contract.AUTO]
    assert sorted(words) == sorted(content.content_word(source) for source in (seeded.source, text.source))
    for word in words:
        assert content.content_word(content.content_source(word)) == word


@pytest.mark.parametrize("value", ["dataset_text", "auto", "", "Seeded_token_ids", None, 7, ["seeded_token_ids"]])
def test_content_word_refuses_what_is_not_a_source_of_the_module(value):
    with pytest.raises(ValueError, match="is not a content source of this module"):
        content.content_word(value)


@pytest.mark.parametrize("value", ["dataset_text_chains", "auto", "", "Dataset_text", None, 7, ["dataset_text"]])
def test_content_source_refuses_what_is_not_the_word_of_a_source(value):
    with pytest.raises(ValueError, match="is not the word of a content source"):
        content.content_source(value)


# ---------------------------------------------------------------------------------------------------------
# The dataset of a text run: FAKE files, a FAKE download and FAKE folders
# ---------------------------------------------------------------------------------------------------------

FAKE_DATASET_RECORDS = [
    {"id": "fake-0", "conversations": [{"from": "human", "value": FAKE_QUESTION}, {"value": FAKE_ANSWER}]},
    {"conversations": [{"value": FAKE_ODD_TURN}]},
    {"conversations": [{"value": FAKE_KEPT_TURN}]},
]
# The texts the recipe keeps of the FAKE records: the second one is in the odd half.
FAKE_DATASET_TEXTS = [FAKE_TWO_TURNS, FAKE_KEPT_TURN]
FAKE_DATASET_BYTES = json.dumps(FAKE_DATASET_RECORDS).encode("utf-8")
FAKE_DATASET_SHA256 = hashlib.sha256(FAKE_DATASET_BYTES).hexdigest()
# Another FAKE dataset, with one kept text, for a file that is not the expected one.
FAKE_OTHER_BYTES = json.dumps(FAKE_DATASET_RECORDS[:1]).encode("utf-8")
FAKE_OTHER_SHA256 = hashlib.sha256(FAKE_OTHER_BYTES).hexdigest()
FAKE_FILE_NAME = "FAKE-conversations.json"
FAKE_URL = f"https://datasets.invalid/fake/{FAKE_FILE_NAME}"
# FAKE: an address with a query string, as a signed address has one. It is the token of nobody.
FAKE_SIGNED_URL = f"{FAKE_URL}?token=FAKE-token&expires=1"
DEFAULT_FILE_NAME = "ShareGPT_V3_unfiltered_cleaned_split.json"
RESOLVED_KEYS = ["path", "sha256", "url", "downloaded", "cache_dir"]
RECORD_KEYS = ["path", "sha256", "collection_pool", "conversations", "url", "downloaded", "cache_dir"]


class FakeFetch:
    """A FAKE download: it writes bytes of this file into the target and notes its calls. No connection is opened.

    ``body`` None writes no file. ``error`` is raised after the body was written, as a transfer that breaks
    off leaves a part behind.
    """

    def __init__(self, body: bytes | None = FAKE_DATASET_BYTES, error: BaseException | None = None) -> None:
        self.body = body
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def __call__(self, address: str, target: str) -> None:
        self.calls.append((address, target))
        if self.body is not None:
            # The target is created, never opened over another file.
            with open(target, "xb") as out:
                out.write(self.body)
        if self.error is not None:
            raise self.error


def _entries(folder) -> list[str]:
    """Every file and folder under ``folder``, for a check that nothing was made or removed."""
    return sorted(str(entry) for entry in Path(folder).rglob("*"))


@pytest.fixture
def places(tmp_path, monkeypatch):
    """FAKE folders under pytest's folder of the test, and a process environment that names other places.

    The module reads no variable. The three dataset variables Dynamo's resolver reads (AISim's run script
    exports the third for a vLLM cell), HF_HOME and TMPDIR are set here to places under ``environment``, which
    no test hands to the module. That folder must be as it was when the test ends, and no result names a place
    in it.
    """
    environment = tmp_path / "environment"
    (environment / "model-cache" / "hub").mkdir(parents=True)
    (environment / "temp").mkdir()
    (environment / "FAKE-environment-dataset.json").write_bytes(FAKE_OTHER_BYTES)
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP_DATASET", str(environment / "FAKE-environment-dataset.json"))
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP_DATASET_SHA256", "f" * 64)
    monkeypatch.setenv("DYN_BENCH_KV_WARMUP_CACHE_DIR", str(environment / "cache"))
    monkeypatch.setenv("HF_HOME", str(environment / "model-cache" / "hub"))
    monkeypatch.setenv("TMPDIR", str(environment / "temp"))
    before = _entries(environment)
    (tmp_path / "temp").mkdir()
    yield SimpleNamespace(
        root=tmp_path,
        # The FAKE model cache does not exist; the folder beside it would lie in its parent.
        hf_home=str(tmp_path / "model-cache" / "hub"),
        beside_hf_home=str(tmp_path / "model-cache" / "fpm_datasets"),
        temp=str(tmp_path / "temp"),
        given=str(tmp_path / "given" / "cache"),
        environment=str(environment),
    )
    assert _entries(environment) == before


def _keywords(places, fetch, **changes) -> dict:
    """The keyword arguments of ``resolve_dataset`` and ``load_dataset`` for the FAKE folders."""
    return {"hf_home": places.hf_home, "temp_root": places.temp, "fetch": fetch, **changes}


BLOCKED = ("parent-is-a-file", "is-a-file", "not-writable")


def _block_the_folder_beside_the_model_cache(places, monkeypatch, how: str) -> None:
    """Make the folder beside the FAKE model cache one that cannot be made or cannot be written."""
    beside = Path(places.beside_hf_home)
    if how == "parent-is-a-file":
        beside.parent.write_bytes(b"FAKE: a file where the parent folder would be")
    elif how == "is-a-file":
        beside.parent.mkdir()
        beside.write_bytes(b"FAKE: a file where the folder would be")
    elif how == "not-writable":
        beside.mkdir(parents=True)
        real_access = os.access

        # FAKE answer of the system for this one folder. A mode bit would not do: it does not hold the root
        # user back.
        def access(path, mode, **keywords):
            if os.fspath(path) == places.beside_hf_home and mode & os.W_OK:
                return False
            return real_access(path, mode, **keywords)

        monkeypatch.setattr(core_content.os, "access", access)
    else:
        raise AssertionError(how)


def _raised(call) -> core_content.DatasetError:
    with pytest.raises(core_content.DatasetError) as caught:
        call()
    error = caught.value
    # The detail is the text of the exception and has one line.
    assert error.detail == str(error)
    assert "\n" not in error.detail
    return error


# ---------------------------------------------------------------------------------------------------------
# The dataset of a text run: the reasons, the default dataset, the address and the place of the file
# ---------------------------------------------------------------------------------------------------------


def test_the_dataset_reasons_are_the_words_of_the_contract():
    assert core_content.DATASET_UNAVAILABLE == contract.REASON_DATASET_UNAVAILABLE == "dataset_unavailable"
    assert core_content.DATASET_DIGEST_MISMATCH == contract.REASON_DATASET_DIGEST_MISMATCH == "dataset_digest_mismatch"
    assert core_content.DATASET_EMPTY == contract.REASON_DATASET_EMPTY == "dataset_empty"
    for reason in (core_content.DATASET_UNAVAILABLE, core_content.DATASET_DIGEST_MISMATCH, core_content.DATASET_EMPTY):
        assert contract.RUN_REASON_EXIT_CODES[reason] == contract.EXIT_FAILED == 65
    error = core_content.DatasetError(core_content.DATASET_EMPTY, "FAKE detail")
    assert (error.reason, error.detail, str(error)) == ("dataset_empty", "FAKE detail", "FAKE detail")
    # A caller that catches the errors of a file operation does not catch this one with them.
    assert isinstance(error, Exception)
    assert not isinstance(error, (OSError, ValueError))


def test_the_default_dataset_is_the_one_of_dynamo_with_its_pinned_digest():
    assert core_content.DEFAULT_DATASET_URI == (
        "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/"
        "ShareGPT_V3_unfiltered_cleaned_split.json"
    )
    assert core_content.DEFAULT_DATASET_SHA256 == "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
    assert core_content.dataset_uri(None) == core_content.DEFAULT_DATASET_URI
    assert core_content.dataset_uri(FAKE_URL) == FAKE_URL
    assert core_content.dataset_uri("FAKE/relative.json") == "FAKE/relative.json"
    # The default dataset has its pinned digest, also when its address is spelled out. No other dataset has one.
    assert core_content.expected_dataset_sha256(None, None) == core_content.DEFAULT_DATASET_SHA256
    assert (
        core_content.expected_dataset_sha256(core_content.DEFAULT_DATASET_URI, None)
        == core_content.DEFAULT_DATASET_SHA256
    )
    assert core_content.expected_dataset_sha256(FAKE_URL, None) is None
    assert core_content.expected_dataset_sha256("/FAKE/local.json", None) is None
    # A given digest is the expected one, for the default dataset too.
    for uri in (None, core_content.DEFAULT_DATASET_URI, FAKE_URL, "/FAKE/local.json"):
        assert core_content.expected_dataset_sha256(uri, FAKE_DATASET_SHA256) == FAKE_DATASET_SHA256


@pytest.mark.parametrize(
    ("uri", "remote"),
    [
        (None, True),
        ("http://datasets.invalid/fake.json", True),
        (FAKE_SIGNED_URL, True),
        ("/FAKE/local.json", False),
        ("FAKE/relative.json", False),
        ("file:///FAKE/local.json", False),
        ("HTTPS://datasets.invalid/fake.json", False),
        ("s3://FAKE-bucket/fake.json", False),
    ],
)
def test_a_dataset_is_fetched_exactly_when_its_address_starts_with_http_or_https(uri, remote):
    assert core_content.dataset_is_remote(uri) is remote


def test_the_recorded_address_leaves_the_query_string_out():
    assert core_content.shown_dataset_uri(FAKE_SIGNED_URL) == FAKE_URL
    assert core_content.shown_dataset_uri(FAKE_URL) == FAKE_URL
    assert core_content.shown_dataset_uri(None) == core_content.DEFAULT_DATASET_URI


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        pytest.param(lambda: core_content.dataset_uri(""), ValueError, "uri must not be empty", id="uri-empty"),
        pytest.param(
            lambda: core_content.dataset_uri(7), TypeError, "uri must be a str or None, got int", id="uri-int"
        ),
        pytest.param(
            lambda: core_content.dataset_is_remote(b"https://datasets.invalid/fake.json"),
            TypeError,
            "uri must be a str or None, got bytes",
            id="uri-bytes",
        ),
        pytest.param(
            lambda: core_content.expected_dataset_sha256(None, ""),
            ValueError,
            "sha256 must not be empty",
            id="sha-empty",
        ),
        pytest.param(
            lambda: core_content.expected_dataset_sha256(None, 7),
            TypeError,
            "sha256 must be a str or None",
            id="sha-int",
        ),
        pytest.param(
            lambda: core_content.dataset_cache_candidate("", None),
            ValueError,
            "cache_dir must not be empty",
            id="dir-empty",
        ),
        pytest.param(
            lambda: core_content.dataset_cache_folder(Path("/FAKE/cache"), None, None),
            TypeError,
            "cache_dir must be a str or None",
            id="dir-path",
        ),
        pytest.param(
            lambda: core_content.dataset_file(FAKE_URL, "", None),
            ValueError,
            "cache_dir must not be empty",
            id="file-dir",
        ),
        pytest.param(
            lambda: core_content.resolve_dataset("", None, None, hf_home=None, temp_root=None, fetch=FakeFetch()),
            ValueError,
            "uri must not be empty",
            id="resolve-uri",
        ),
        pytest.param(
            lambda: core_content.load_dataset(FAKE_URL, "", None, hf_home=None, temp_root=None, fetch=FakeFetch()),
            ValueError,
            "sha256 must not be empty",
            id="load-sha",
        ),
    ],
)
def test_a_dataset_value_is_none_or_text_that_is_not_empty(call, error, message):
    # The three values come from a request, whose reader takes null or text that is not empty for each.
    with pytest.raises(error, match=message) as caught:
        call()
    assert type(caught.value) is error


def test_the_place_of_a_dataset_is_known_before_anything_is_made(places, monkeypatch):
    before = _entries(places.root)
    # A local file is the path as it was given.
    assert core_content.dataset_file("/FAKE/local.json", places.given, places.hf_home) == "/FAKE/local.json"
    assert core_content.dataset_file("FAKE/relative.json", None, None) == "FAKE/relative.json"
    # An address lies in the cache folder under the last part of its path, without the query string.
    assert (
        core_content.dataset_file(FAKE_SIGNED_URL, places.given, places.hf_home) == f"{places.given}/{FAKE_FILE_NAME}"
    )
    assert core_content.dataset_file(FAKE_URL, None, places.hf_home) == f"{places.beside_hf_home}/{FAKE_FILE_NAME}"
    assert core_content.dataset_file(None, None, places.hf_home) == f"{places.beside_hf_home}/{DEFAULT_FILE_NAME}"
    # An address whose path names no file has a fixed name.
    assert core_content.DEFAULT_DATASET_FILE_NAME == "kvwarm_dataset.json"
    address = "https://datasets.invalid/fake/?page=1"
    assert core_content.dataset_file(address, places.given, None) == f"{places.given}/kvwarm_dataset.json"
    # Without a given folder and without the folder of the model cache: the fixed folder.
    assert core_content.DEFAULT_DATASET_CACHE_DIR == "/tmp/fpm_datasets"
    for hf_home in (None, ""):
        assert core_content.dataset_file(FAKE_URL, None, hf_home) == f"/tmp/fpm_datasets/{FAKE_FILE_NAME}"
    # A relative folder is taken from the working directory.
    monkeypatch.chdir(places.root)
    relative = os.path.join(os.getcwd(), "relative", "cache")
    assert core_content.dataset_file(FAKE_URL, "relative/cache", places.hf_home) == f"{relative}/{FAKE_FILE_NAME}"
    assert _entries(places.root) == before


# ---------------------------------------------------------------------------------------------------------
# The dataset of a text run: the cache folder
# ---------------------------------------------------------------------------------------------------------


def test_the_first_choice_of_the_cache_folder_is_named_and_nothing_is_made(places):
    before = _entries(places.root)
    assert core_content.dataset_cache_candidate(places.given, places.hf_home) == places.given
    assert core_content.dataset_cache_candidate(None, places.hf_home) == places.beside_hf_home
    assert core_content.dataset_cache_candidate(None, places.hf_home + "/") == places.beside_hf_home
    assert core_content.dataset_cache_candidate(None, None) == "/tmp/fpm_datasets"
    assert core_content.dataset_cache_candidate(None, "") == "/tmp/fpm_datasets"
    assert _entries(places.root) == before


def test_a_given_cache_folder_is_the_folder_and_nothing_is_made(places, monkeypatch):
    before = _entries(places.root)
    assert core_content.dataset_cache_folder(places.given, places.hf_home, places.temp) == places.given
    assert core_content.dataset_cache_folder(places.given, None, None) == places.given
    monkeypatch.chdir(places.root)
    relative = os.path.join(os.getcwd(), "relative", "cache")
    assert core_content.dataset_cache_folder("relative/cache", places.hf_home, places.temp) == relative
    assert _entries(places.root) == before


def test_without_a_given_folder_the_folder_beside_the_model_cache_is_made_and_used(places):
    assert not os.path.exists(os.path.dirname(places.hf_home))
    assert core_content.dataset_cache_folder(None, places.hf_home, places.temp) == places.beside_hf_home
    assert os.path.isdir(places.beside_hf_home)
    # The folder of the model cache itself is not made, and nothing is made under the folder for temporary files.
    assert not os.path.exists(places.hf_home)
    assert os.listdir(places.temp) == []
    # A folder that is there is used as it is, and a trailing slash names the same model cache.
    kept = Path(places.beside_hf_home, "FAKE-kept-file")
    kept.write_bytes(b"FAKE")
    assert core_content.dataset_cache_folder(None, places.hf_home + "/", places.temp) == places.beside_hf_home
    assert kept.read_bytes() == b"FAKE"
    assert os.listdir(places.temp) == []


def test_the_folder_beside_a_linked_model_cache_lies_beside_the_link(places):
    real = places.root / "volume" / "deep" / "hub"
    real.mkdir(parents=True)
    link = places.root / "links" / "hub"
    link.parent.mkdir()
    link.symlink_to(real)
    assert core_content.dataset_cache_folder(None, str(link), places.temp) == str(
        places.root / "links" / "fpm_datasets"
    )
    assert os.listdir(real.parent) == ["hub"]


@pytest.mark.parametrize("how", BLOCKED)
def test_a_folder_beside_the_model_cache_that_cannot_be_used_gives_a_fresh_private_folder(places, monkeypatch, how):
    _block_the_folder_beside_the_model_cache(places, monkeypatch, how)
    first = core_content.dataset_cache_folder(None, places.hf_home, places.temp)
    second = core_content.dataset_cache_folder(None, places.hf_home, places.temp)
    # Every call makes a folder of its own.
    assert first != second
    for folder in (first, second):
        assert os.path.dirname(folder) == places.temp
        assert re.fullmatch(r"fpm_datasets\.\w+", os.path.basename(folder))
        assert os.path.isdir(folder)
        assert os.listdir(folder) == []
        # For this user alone.
        assert stat.S_IMODE(os.stat(folder).st_mode) == 0o700
    assert sorted(os.listdir(places.temp)) == sorted(os.path.basename(folder) for folder in (first, second))
    # A given folder is the folder all the same.
    assert core_content.dataset_cache_folder(places.given, places.hf_home, places.temp) == places.given
    assert len(os.listdir(places.temp)) == 2


@pytest.mark.parametrize("temp_root", [None, ""])
def test_without_a_folder_for_temporary_files_the_fresh_folder_lies_under_the_default_one(
    places, monkeypatch, temp_root
):
    assert core_content.DEFAULT_TEMP_ROOT == "/tmp"
    default_root = places.root / "FAKE-default-temp"
    default_root.mkdir()
    monkeypatch.setattr(core_content, "DEFAULT_TEMP_ROOT", str(default_root))
    _block_the_folder_beside_the_model_cache(places, monkeypatch, "parent-is-a-file")
    folder = core_content.dataset_cache_folder(None, places.hf_home, temp_root)
    assert os.path.dirname(folder) == str(default_root)
    assert os.listdir(default_root) == [os.path.basename(folder)]
    assert os.listdir(places.temp) == []


@pytest.mark.parametrize("hf_home", [None, ""])
def test_without_a_model_cache_the_fixed_folder_is_named_and_not_made(places, monkeypatch, hf_home):
    assert core_content.DEFAULT_DATASET_CACHE_DIR == "/tmp/fpm_datasets"
    fixed = places.root / "FAKE-fixed" / "fpm_datasets"
    monkeypatch.setattr(core_content, "DEFAULT_DATASET_CACHE_DIR", str(fixed))
    assert core_content.dataset_cache_folder(None, hf_home, places.temp) == str(fixed)
    assert not fixed.parent.exists()
    assert os.listdir(places.temp) == []


def test_a_run_that_can_make_no_cache_folder_at_all_is_unavailable(places, monkeypatch):
    _block_the_folder_beside_the_model_cache(places, monkeypatch, "parent-is-a-file")
    missing = str(places.root / "FAKE-missing-temp")
    error = _raised(lambda: core_content.dataset_cache_folder(None, places.hf_home, missing))
    assert error.reason == core_content.DATASET_UNAVAILABLE
    assert error.detail.startswith(
        f"the cache folder {places.beside_hf_home} cannot be made or written, and no folder can be made under "
        f"{missing}: FileNotFoundError: "
    )
    assert isinstance(error.__cause__, FileNotFoundError)


def _names_and_imports(module) -> tuple[list[ast.AST], set[str], set[str]]:
    """The nodes of a module's source, the names it uses and the modules it imports by name."""
    nodes = list(ast.walk(ast.parse(Path(module.__file__).read_text(encoding="utf-8"))))
    used = {node.attr for node in nodes if isinstance(node, ast.Attribute)}
    used |= {node.id for node in nodes if isinstance(node, ast.Name)}
    imported = {alias.name for node in nodes if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module for node in nodes if isinstance(node, ast.ImportFrom) and node.module}
    return nodes, used, imported


def test_the_module_reads_no_variable_of_the_process_and_imports_nothing_that_opens_a_connection():
    # None of the ways to read a variable, the folder for temporary files or the home folder of the user.
    forbidden = {"environ", "environb", "getenv", "getenvb", "gettempdir", "gettempdirb", "expanduser", "expandvars"}
    nodes, used, imported = _names_and_imports(core_content)
    assert used & forbidden == set()
    # The one temporary folder is made under a parent that is named: without one it would lie where TMPDIR says.
    calls = [
        node
        for node in nodes
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tempfile"
    ]
    assert [call.func.attr for call in calls] == ["mkdtemp"]
    assert [keyword.arg for keyword in calls[0].keywords] == ["prefix", "dir"]
    assert calls[0].args == []
    # The contract module beside it and the standard library, and of that nothing that opens a connection or
    # starts a process: the download is the caller's function.
    assert imported == {
        "__future__",
        "array",
        "collections.abc",
        "hashlib",
        "json",
        "os",
        "secrets",
        "selfbench_contract",
        "struct",
        "tempfile",
    }

    # The module of the prompts imports the shared modules beside it, the grid module of its backend and less
    # of the standard library.
    _nodes, used, imported = _names_and_imports(content)
    assert used & forbidden == set()
    assert "tempfile" not in used
    assert imported == {
        "__future__",
        "array",
        "collections.abc",
        "re",
        "selfbench_content",
        "selfbench_contract",
        "sglbench_grid",
    }


# ---------------------------------------------------------------------------------------------------------
# The dataset of a text run: the file is found, fetched and hashed
# ---------------------------------------------------------------------------------------------------------


def test_a_local_dataset_is_hashed_where_it_lies(places):
    file = places.root / "FAKE-local.json"
    file.write_bytes(FAKE_DATASET_BYTES)
    fetch = FakeFetch()
    before = _entries(places.root)
    for sha256 in (None, FAKE_DATASET_SHA256):
        record = core_content.resolve_dataset(str(file), sha256, places.given, **_keywords(places, fetch))
        assert record == {
            "path": str(file),
            "sha256": FAKE_DATASET_SHA256,
            "url": None,
            "downloaded": False,
            "cache_dir": None,
        }
        assert list(record) == RESOLVED_KEYS
    # Nothing is fetched and no folder is made: not the given one and not the one beside the model cache.
    assert fetch.calls == []
    assert _entries(places.root) == before


@pytest.mark.parametrize("kind", ["missing", "folder"])
def test_a_local_dataset_that_is_no_file_is_unavailable(places, kind):
    path = places.root / "FAKE-local.json"
    if kind == "folder":
        path.mkdir()
    fetch = FakeFetch()
    error = _raised(lambda: core_content.resolve_dataset(str(path), None, None, **_keywords(places, fetch)))
    assert (error.reason, error.detail) == (
        core_content.DATASET_UNAVAILABLE,
        f"the dataset path {path} is not an existing file",
    )
    assert fetch.calls == []


def test_a_local_dataset_with_another_digest_than_the_given_one_is_a_digest_mismatch(places):
    file = places.root / "FAKE-local.json"
    file.write_bytes(FAKE_OTHER_BYTES)
    fetch = FakeFetch()
    error = _raised(
        lambda: core_content.resolve_dataset(str(file), FAKE_DATASET_SHA256, None, **_keywords(places, fetch))
    )
    assert error.reason == core_content.DATASET_DIGEST_MISMATCH
    assert error.detail == (
        f"the dataset file {file} has the SHA-256 {FAKE_OTHER_SHA256}, expected {FAKE_DATASET_SHA256}"
    )
    assert file.read_bytes() == FAKE_OTHER_BYTES
    assert fetch.calls == []


def test_an_address_is_fetched_once_into_a_part_beside_its_place_and_then_kept(places):
    fetch = FakeFetch()
    place = os.path.join(places.given, FAKE_FILE_NAME)
    record = core_content.resolve_dataset(
        FAKE_SIGNED_URL, FAKE_DATASET_SHA256, places.given, **_keywords(places, fetch)
    )
    assert record == {
        "path": place,
        "sha256": FAKE_DATASET_SHA256,
        "url": FAKE_URL,
        "downloaded": True,
        "cache_dir": places.given,
    }
    assert list(record) == RESOLVED_KEYS
    # The download gets the whole address; the record and the name of the file leave the query string out.
    [(address, target)] = fetch.calls
    assert address == FAKE_SIGNED_URL
    assert re.fullmatch(re.escape(place) + rf"\.{os.getpid()}\.[0-9a-f]{{16}}\.part", target)
    # The part was moved into place: the folder, which the call made, holds the file and nothing else.
    assert os.listdir(places.given) == [FAKE_FILE_NAME]
    assert Path(place).read_bytes() == FAKE_DATASET_BYTES
    # A file that is there is used, with or without an expected digest, and nothing is fetched again.
    for sha256 in (FAKE_DATASET_SHA256, None):
        again = core_content.resolve_dataset(FAKE_SIGNED_URL, sha256, places.given, **_keywords(places, fetch))
        assert again == {**record, "downloaded": False}
    assert len(fetch.calls) == 1
    # No other folder was made.
    assert not os.path.exists(places.beside_hf_home)
    assert os.listdir(places.temp) == []


def test_a_dataset_of_another_address_without_a_given_digest_is_recorded_with_the_digest_it_has(places):
    fetch = FakeFetch(FAKE_OTHER_BYTES)
    record = core_content.resolve_dataset(FAKE_URL, None, places.given, **_keywords(places, fetch))
    assert (record["sha256"], record["downloaded"]) == (FAKE_OTHER_SHA256, True)


def test_a_cached_file_with_another_digest_is_a_mismatch_and_is_neither_deleted_nor_fetched_again(places):
    place = Path(places.given, FAKE_FILE_NAME)
    place.parent.mkdir(parents=True)
    place.write_bytes(FAKE_OTHER_BYTES)
    fetch = FakeFetch()
    error = _raised(
        lambda: core_content.resolve_dataset(FAKE_URL, FAKE_DATASET_SHA256, places.given, **_keywords(places, fetch))
    )
    assert error.reason == core_content.DATASET_DIGEST_MISMATCH
    assert error.detail == (
        f"the cached dataset file {place} has the SHA-256 {FAKE_OTHER_SHA256}, expected {FAKE_DATASET_SHA256}"
    )
    assert fetch.calls == []
    assert os.listdir(places.given) == [FAKE_FILE_NAME]
    assert place.read_bytes() == FAKE_OTHER_BYTES


def test_a_fetched_file_with_another_digest_is_a_mismatch_and_leaves_nothing_behind(places):
    fetch = FakeFetch(FAKE_OTHER_BYTES)
    error = _raised(
        lambda: core_content.resolve_dataset(FAKE_URL, FAKE_DATASET_SHA256, places.given, **_keywords(places, fetch))
    )
    [(_, target)] = fetch.calls
    assert error.reason == core_content.DATASET_DIGEST_MISMATCH
    assert error.detail == (
        f"the downloaded dataset file {target} has the SHA-256 {FAKE_OTHER_SHA256}, expected {FAKE_DATASET_SHA256}"
    )
    assert os.listdir(places.given) == []


@pytest.mark.parametrize("uri", [None, core_content.DEFAULT_DATASET_URI], ids=["null", "spelled-out"])
def test_the_default_dataset_must_have_its_pinned_digest_unless_another_one_is_given(places, uri):
    # FAKE download: its bytes are not the dataset, and the default address is never opened.
    fetch = FakeFetch()
    error = _raised(lambda: core_content.resolve_dataset(uri, None, places.given, **_keywords(places, fetch)))
    [(address, target)] = fetch.calls
    assert address == core_content.DEFAULT_DATASET_URI
    assert os.path.dirname(target) == places.given
    assert os.path.basename(target).startswith(f"{DEFAULT_FILE_NAME}.")
    assert error.reason == core_content.DATASET_DIGEST_MISMATCH
    assert error.detail == (
        f"the downloaded dataset file {target} has the SHA-256 {FAKE_DATASET_SHA256}, "
        f"expected {core_content.DEFAULT_DATASET_SHA256}"
    )
    assert os.listdir(places.given) == []
    # A given digest is the expected one for the default dataset too.
    record = core_content.resolve_dataset(uri, FAKE_DATASET_SHA256, places.given, **_keywords(places, fetch))
    place = os.path.join(places.given, DEFAULT_FILE_NAME)
    assert record == {
        "path": place,
        "sha256": FAKE_DATASET_SHA256,
        "url": core_content.DEFAULT_DATASET_URI,
        "downloaded": True,
        "cache_dir": places.given,
    }
    # The cached file is held to the pinned digest as the fetched one was.
    error = _raised(lambda: core_content.resolve_dataset(uri, None, places.given, **_keywords(places, fetch)))
    assert error.reason == core_content.DATASET_DIGEST_MISMATCH
    assert error.detail == (
        f"the cached dataset file {place} has the SHA-256 {FAKE_DATASET_SHA256}, "
        f"expected {core_content.DEFAULT_DATASET_SHA256}"
    )
    assert len(fetch.calls) == 2


@pytest.mark.parametrize(
    ("body", "error", "described"),
    [
        pytest.param(
            FAKE_DATASET_BYTES[:10],
            OSError("FAKE: the connection\n   was refused"),
            "OSError: FAKE: the connection was refused",
            id="os-error-after-a-part",
        ),
        pytest.param(
            None, TimeoutError("FAKE: timed out"), "TimeoutError: FAKE: timed out", id="timeout-before-a-part"
        ),
        pytest.param(b"", ValueError("FAKE: unknown url type"), "ValueError: FAKE: unknown url type", id="value-error"),
        pytest.param(
            FAKE_DATASET_BYTES,
            RuntimeError("FAKE: a failure of another kind"),
            "RuntimeError: FAKE: a failure of another kind",
            id="another-exception",
        ),
        pytest.param(
            FAKE_DATASET_BYTES,
            core_content.DatasetError(core_content.DATASET_DIGEST_MISMATCH, "FAKE: a reason of the download's own"),
            "DatasetError: FAKE: a reason of the download's own",
            id="a-reason-of-its-own",
        ),
    ],
)
def test_a_download_that_fails_is_unavailable_and_leaves_no_part(places, body, error, described):
    fetch = FakeFetch(body, error=error)
    raised = _raised(lambda: core_content.resolve_dataset(FAKE_URL, None, places.given, **_keywords(places, fetch)))
    assert (raised.reason, raised.detail) == (core_content.DATASET_UNAVAILABLE, described)
    assert raised.__cause__ is error
    # Nothing is tried a second time, and neither a part nor a file is left.
    assert len(fetch.calls) == 1
    assert os.listdir(places.given) == []


def test_a_download_that_writes_no_file_is_unavailable(places):
    fetch = FakeFetch(None)
    raised = _raised(lambda: core_content.resolve_dataset(FAKE_URL, None, places.given, **_keywords(places, fetch)))
    assert raised.reason == core_content.DATASET_UNAVAILABLE
    assert raised.detail.startswith("FileNotFoundError: ")
    assert os.listdir(places.given) == []


@pytest.mark.parametrize("stop", [KeyboardInterrupt(), SystemExit(143)], ids=["interrupt", "exit"])
def test_a_stop_during_the_download_passes_through_and_leaves_no_part(places, stop):
    fetch = FakeFetch(FAKE_DATASET_BYTES[:10], error=stop)
    with pytest.raises(type(stop)) as caught:
        core_content.resolve_dataset(FAKE_URL, None, places.given, **_keywords(places, fetch))
    assert caught.value is stop
    assert len(fetch.calls) == 1
    assert os.listdir(places.given) == []


@pytest.mark.parametrize(
    ("kind", "described"),
    [("folder-under-a-file", "NotADirectoryError: "), ("place-is-a-folder", "IsADirectoryError: ")],
)
def test_a_cache_folder_or_a_place_that_cannot_be_used_is_unavailable(places, kind, described):
    if kind == "folder-under-a-file":
        Path(places.given).parent.write_bytes(b"FAKE: a file where the parent folder would be")
    else:
        Path(places.given, FAKE_FILE_NAME).mkdir(parents=True)
    fetch = FakeFetch()
    error = _raised(lambda: core_content.resolve_dataset(FAKE_URL, None, places.given, **_keywords(places, fetch)))
    assert error.reason == core_content.DATASET_UNAVAILABLE
    assert error.detail.startswith(described)
    assert fetch.calls == []


def test_without_a_given_folder_the_dataset_is_kept_beside_the_model_cache(places):
    fetch = FakeFetch()
    record = core_content.resolve_dataset(FAKE_URL, None, None, **_keywords(places, fetch))
    place = os.path.join(places.beside_hf_home, FAKE_FILE_NAME)
    assert record == {
        "path": place,
        "sha256": FAKE_DATASET_SHA256,
        "url": FAKE_URL,
        "downloaded": True,
        "cache_dir": places.beside_hf_home,
    }
    # The place is the one that was known before anything was made.
    assert place == core_content.dataset_file(FAKE_URL, None, places.hf_home)
    assert os.listdir(places.beside_hf_home) == [FAKE_FILE_NAME]
    assert os.listdir(places.temp) == []


@pytest.mark.parametrize("how", BLOCKED)
def test_a_dataset_that_cannot_be_kept_beside_the_model_cache_lies_in_a_fresh_folder_the_record_names(
    places, monkeypatch, how
):
    _block_the_folder_beside_the_model_cache(places, monkeypatch, how)
    fetch = FakeFetch()
    record = core_content.resolve_dataset(FAKE_URL, FAKE_DATASET_SHA256, None, **_keywords(places, fetch))
    [name] = os.listdir(places.temp)
    folder = os.path.join(places.temp, name)
    assert name.startswith("fpm_datasets.")
    assert record == {
        "path": os.path.join(folder, FAKE_FILE_NAME),
        "sha256": FAKE_DATASET_SHA256,
        "url": FAKE_URL,
        "downloaded": True,
        "cache_dir": folder,
    }
    assert os.listdir(folder) == [FAKE_FILE_NAME]
    # The place that is known before anything is made is the one beside the model cache. The record is what
    # says where the file lies.
    assert core_content.dataset_file(FAKE_URL, None, places.hf_home) == os.path.join(
        places.beside_hf_home, FAKE_FILE_NAME
    )
    # A fresh folder is the cache of one call: the next call makes its own and fetches again.
    again = core_content.resolve_dataset(FAKE_URL, FAKE_DATASET_SHA256, None, **_keywords(places, fetch))
    assert again["cache_dir"] != record["cache_dir"]
    assert (again["downloaded"], len(fetch.calls), len(os.listdir(places.temp))) == (True, 2, 2)
    # A caller that chooses the folder once and hands it in keeps one folder for its calls.
    chosen = core_content.dataset_cache_folder(None, places.hf_home, places.temp)
    for downloaded in (True, False):
        record = core_content.resolve_dataset(FAKE_URL, FAKE_DATASET_SHA256, chosen, **_keywords(places, fetch))
        assert (record["cache_dir"], record["downloaded"]) == (chosen, downloaded)
    assert len(os.listdir(places.temp)) == 3


def test_without_a_given_folder_and_without_a_model_cache_the_fixed_folder_is_used(places, monkeypatch):
    fixed = places.root / "FAKE-fixed" / "fpm_datasets"
    monkeypatch.setattr(core_content, "DEFAULT_DATASET_CACHE_DIR", str(fixed))
    fetch = FakeFetch()
    record = core_content.resolve_dataset(FAKE_URL, None, None, **_keywords(places, fetch, hf_home=None))
    assert (record["path"], record["cache_dir"]) == (str(fixed / FAKE_FILE_NAME), str(fixed))
    assert os.listdir(fixed) == [FAKE_FILE_NAME]
    assert os.listdir(places.temp) == []


# ---------------------------------------------------------------------------------------------------------
# The dataset of a text run: the record and the texts
# ---------------------------------------------------------------------------------------------------------


def test_the_dataset_record_holds_the_digest_the_place_and_the_cache_folder_of_the_file_that_was_read(places):
    fetch = FakeFetch()
    place = os.path.join(places.given, FAKE_FILE_NAME)
    record, texts = core_content.load_dataset(FAKE_SIGNED_URL, None, places.given, **_keywords(places, fetch))
    assert record == {
        "path": place,
        "sha256": FAKE_DATASET_SHA256,
        "collection_pool": "conversation_sha256_even",
        "conversations": 2,
        "url": FAKE_URL,
        "downloaded": True,
        "cache_dir": places.given,
    }
    assert list(record) == RECORD_KEYS
    assert texts == FAKE_DATASET_TEXTS
    # The same file from the cache, held to its digest.
    record, texts = core_content.load_dataset(
        FAKE_SIGNED_URL, FAKE_DATASET_SHA256, places.given, **_keywords(places, fetch)
    )
    assert (record["sha256"], record["downloaded"], record["cache_dir"]) == (FAKE_DATASET_SHA256, False, places.given)
    assert texts == FAKE_DATASET_TEXTS
    # The same file as a local one: no address and no cache folder.
    record, texts = core_content.load_dataset(place, FAKE_DATASET_SHA256, None, **_keywords(places, fetch))
    assert record == {
        "path": place,
        "sha256": FAKE_DATASET_SHA256,
        "collection_pool": "conversation_sha256_even",
        "conversations": 2,
        "url": None,
        "downloaded": False,
        "cache_dir": None,
    }
    assert list(record) == RECORD_KEYS
    assert texts == FAKE_DATASET_TEXTS
    assert len(fetch.calls) == 1


def test_a_fetched_file_that_another_file_replaces_before_it_is_read_is_unavailable_and_no_mismatch(
    places, monkeypatch
):
    place = os.path.join(places.given, FAKE_FILE_NAME)
    real_replace = os.replace

    # FAKE: another launcher moves a file of its own into the same place right after this one did.
    def replace_and_then_another_file_arrives(source, target):
        real_replace(source, target)
        if target == place:
            Path(target).write_bytes(FAKE_OTHER_BYTES)

    monkeypatch.setattr(core_content.os, "replace", replace_and_then_another_file_arrives)
    fetch = FakeFetch()
    error = _raised(
        lambda: core_content.load_dataset(FAKE_URL, FAKE_DATASET_SHA256, places.given, **_keywords(places, fetch))
    )
    # The file that was found had the given digest, so this is not the mismatch of a dataset.
    assert error.reason == core_content.DATASET_UNAVAILABLE
    assert error.detail == (
        f"{place} changed while it was read: its SHA-256 was {FAKE_DATASET_SHA256} and is now {FAKE_OTHER_SHA256}"
    )


@pytest.mark.parametrize("sha256", [None, FAKE_DATASET_SHA256], ids=["no-digest-given", "digest-given"])
def test_a_local_file_that_changes_between_its_hash_and_its_read_is_unavailable(places, monkeypatch, sha256):
    file = places.root / "FAKE-local.json"
    file.write_bytes(FAKE_DATASET_BYTES)
    real_resolve = core_content.resolve_dataset

    # FAKE: the file is written over between the hash of the file and the read of its texts.
    def resolve_and_then_the_file_changes(*arguments, **keywords):
        resolved = real_resolve(*arguments, **keywords)
        Path(resolved["path"]).write_bytes(FAKE_OTHER_BYTES)
        return resolved

    monkeypatch.setattr(core_content, "resolve_dataset", resolve_and_then_the_file_changes)
    error = _raised(lambda: core_content.load_dataset(str(file), sha256, None, **_keywords(places, FakeFetch())))
    assert error.reason == core_content.DATASET_UNAVAILABLE
    assert error.detail == (
        f"{file} changed while it was read: its SHA-256 was {FAKE_DATASET_SHA256} and is now {FAKE_OTHER_SHA256}"
    )


@pytest.mark.parametrize(
    ("body", "described"),
    [
        pytest.param(b"\xff\xfe FAKE: not UTF-8", "UnicodeDecodeError: ", id="not-utf-8"),
        pytest.param(b"FAKE: not JSON", "JSONDecodeError: ", id="not-json"),
        pytest.param(json.dumps({"conversations": []}).encode("utf-8"), "ValueError: ", id="not-a-list"),
        pytest.param(json.dumps([{"conversations": "FAKE"}]).encode("utf-8"), "ValueError: ", id="bad-record"),
    ],
)
def test_a_file_that_cannot_be_parsed_is_unavailable(places, body, described):
    file = places.root / "FAKE-local.json"
    file.write_bytes(body)
    error = _raised(lambda: core_content.load_dataset(str(file), None, None, **_keywords(places, FakeFetch())))
    assert error.reason == core_content.DATASET_UNAVAILABLE
    assert error.detail.startswith(f"{file}: {described}")
    assert isinstance(error.__cause__, ValueError)


@pytest.mark.parametrize("records", [[], [FAKE_DATASET_RECORDS[1]], [{}]], ids=["no-record", "odd-half", "no-turn"])
def test_a_dataset_without_a_kept_text_is_empty(places, records):
    file = places.root / "FAKE-local.json"
    file.write_bytes(json.dumps(records).encode("utf-8"))
    error = _raised(lambda: core_content.load_dataset(str(file), None, None, **_keywords(places, FakeFetch())))
    assert (error.reason, error.detail) == (
        core_content.DATASET_EMPTY,
        f"the dataset {file} gives no text: no record has a text that the recipe keeps",
    )


def test_the_word_and_the_record_of_a_text_run_are_values_of_a_result(places):
    record, _ = core_content.load_dataset(FAKE_SIGNED_URL, None, places.given, **_keywords(places, FakeFetch()))
    source = _two_id_plan().source
    payload = rank_result()
    payload["protocol"]["content"]["source"] = content.content_word(source)
    payload["protocol"]["content"]["dataset"] = record
    contract.validate_result(payload)
    # The name the module has for the source is no word of a result.
    payload["protocol"]["content"]["source"] = source
    with pytest.raises(ValueError, match="result.protocol.content.source"):
        contract.validate_result(payload)


def test_a_digest_mismatch_keeps_its_reason_when_the_dataset_is_loaded(places):
    file = places.root / "FAKE-local.json"
    file.write_bytes(FAKE_OTHER_BYTES)
    fetch = FakeFetch(FAKE_OTHER_BYTES)
    error = _raised(lambda: core_content.load_dataset(str(file), FAKE_DATASET_SHA256, None, **_keywords(places, fetch)))
    assert error.reason == core_content.DATASET_DIGEST_MISMATCH
    error = _raised(
        lambda: core_content.load_dataset(FAKE_URL, FAKE_DATASET_SHA256, places.given, **_keywords(places, fetch))
    )
    assert error.reason == core_content.DATASET_DIGEST_MISMATCH
    assert len(fetch.calls) == 1
    assert os.listdir(places.given) == []
