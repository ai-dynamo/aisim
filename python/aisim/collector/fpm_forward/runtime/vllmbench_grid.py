# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/instrumented_scheduler.py at 77723136624bbcb3270725443f9026dcd6f45d27:
# the grid generation, the feasibility and block arithmetic and the warm-up planning of class
# ``InstrumentedScheduler``, turned into functions of recorded inputs. Requests of one length are counted and not
# listed, and the answers of the engine's split rule are recorded. See THIRD_PARTY_NOTICES.md.

"""The points of a vLLM self-benchmark, planned from recorded inputs.

This module runs in three places: in the EngineCore process, which plans the points it measures; in the
launcher, which plans them again before it lets the engine start; and on the collector host, which plans them
once more from the result file. Standard library only, no vLLM, and nothing here reads a live engine: the same
inputs give the same points, order, ids and digest everywhere.

    grid_inputs             the inputs of a plan, from the request and what the engine reported
    plan                    the points in the order of the run, and the warm-up depth of the decode points
    grid                    the same plan as the ``grid`` block of a result
    SplitRecorder           asks the engine's own split rule while a hybrid layout is planned the first time
    parse_points_manifest   a points file, with this backend's rule for uneven splits
    manifest_refusal        why a points file cannot run, as far as that is known without an engine

``blocks_per_request``, ``shadow_tail_blocks``, ``native_required_blocks``, ``balanced_split`` and
``steady_decode_tokens`` are shared with the scheduler, whose checks at run time must agree with the plan.

What a point means
------------------
The totals of a point are split over its requests as evenly as possible, longer requests first; cached prefill
tokens are split in the units in which vLLM's prefix cache hits (``cache.hash_block_tokens``). A split is held
as ``(length, number of requests)`` pairs, at most two, so a point costs the same to check at any batch size.

A decode request is admitted one token short of its context, at no less than one token, and the step after that
is the measured one. ``steady_decode_tokens`` gives the total which that step reads. Every planned decode point
carries that total, so no coordinate moves after planning.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

if __package__:
    # On the collector host this file is a module of a package, and so are the modules beside it.
    from . import selfbench_contract as contract
    from . import selfbench_grid as core_grid
else:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_contract as contract
    import selfbench_grid as core_grid

RULES_NAME = "aisim_vllmbench_grid"
RULES_VERSION = 1

INPUT_KEYS = ("workload", "limits", "cache", "graphs", "splits", "warmup")
PLANNING_KEYS = INPUT_KEYS[1:]  # what the engine reports; the workload comes from the request

# How the real cached state of a decode point is made: not at all; one chain per request slot and batch size, from
# which every point of that batch size borrows its prefix; or a prefill of exactly the contexts of each point.
STRATEGY_NONE = "none"
STRATEGY_SHARED = "shared_chains"
STRATEGY_NATIVE = "native_exact_context"
STRATEGIES = (STRATEGY_NONE, STRATEGY_SHARED, STRATEGY_NATIVE)

DEFAULT_DECODE_REPEATS = 3

# How far below the model length the deepest chain must end. A chain whose prompt reaches ``max_model_len - 1`` is
# ended by the length stop at the step that completes its prefill, because that step brings the first token.
_DEPTH_HEADROOM = {STRATEGY_SHARED: 4, STRATEGY_NATIVE: 3}
# A chain is not trimmed below this many tokens to fit the pool.
_DEPTH_FLOOR = 8
# The share of the pool that chains are planned against. The footprint is a lower bound (transient boundary blocks
# are not in it) and a stage whose chains do not all fit has no real state at all. With several ranks each one must
# build the same stages, so more is left free.
_POOL_SHARE_ONE_RANK = 0.95
_POOL_SHARE_MANY_RANKS = 0.85

REASON_EXPLICIT = "explicit"
REASON_CLAMPED = "context_clamped"

MAMBA_ALIGN = "align"
STATE_ROLE_RANDOM = "random"
STATE_ROLE_HYBRID_LIVE = "hybrid_live"
GRAPH_MODE_NONE = "NONE"
_GRAPH_MODES = (GRAPH_MODE_NONE, "PIECEWISE", "FULL")


# ---------------------------------------------------------------------------------------------------------------
# Checks of the inputs
#
# The inputs cross a report file and a result file before the host plans from them, so ``plan`` checks their form.
# ---------------------------------------------------------------------------------------------------------------

_SHOWN_CHARACTERS = 200


def _shown(value: object) -> str:
    """``repr(value)`` for a message: whole up to 200 characters, else its first 200 and its length."""
    text = repr(value)
    if len(text) <= _SHOWN_CHARACTERS:
        return text
    return f"{text[:_SHOWN_CHARACTERS]}... ({len(text)} characters)"


def _fail(path: str, problem: str) -> None:
    raise ValueError(f"{path}: {problem}")


def _record(value: object, path: str, keys: Sequence[str]) -> Mapping:
    if not isinstance(value, Mapping):
        _fail(path, f"must be an object, got {_shown(value)}")
    if set(value) != set(keys):
        missing = [key for key in keys if key not in value]
        unknown = sorted(str(key) for key in value if key not in keys)
        _fail(path, f"must have exactly the keys {list(keys)}: missing {missing}, unknown {_shown(unknown)}")
    return value


def _integer(value: object, path: str, minimum: int, *, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    # ``bool`` is an ``int`` subclass and is refused.
    if type(value) is not int or value < minimum:
        _fail(path, f"must be an integer of at least {minimum}{' or null' if nullable else ''}, got {_shown(value)}")


def _word(value: object, path: str, words: Sequence[str | None]) -> None:
    if value not in words:
        _fail(path, f"must be one of {list(words)}, got {_shown(value)}")


def _flag(value: object, path: str) -> None:
    if type(value) is not bool:
        _fail(path, f"must be true or false, got {_shown(value)}")


def _text(value: object, path: str, *, nullable: bool = False) -> None:
    if not (value is None and nullable) and (not isinstance(value, str) or not value):
        _fail(path, f"must be a text{' or null' if nullable else ''}, got {_shown(value)}")


_WORKLOAD_KEYS = (
    "phases",
    "source",
    "caps",
    "imbalanced",
    "manifest",
    "decode_context",
    "decode_repeats",
    "ranks",
)
# The smallest value of each cap. An axis that is cut evenly keeps both of its ends, so it needs two values.
_CAP_MINIMUMS = {
    "prefill_new_token_samples": 2,
    "prefill_cached_token_samples": 2,
    "prefill_batch_size_samples": 1,
    "decode_context_token_samples": 2,
    "decode_batch_size_samples": 2,
    "decode_max_batch_size": 1,
}
_MANIFEST_KEYS = ("schema_version", *contract.PHASES)
_LIMIT_MINIMUMS = {
    "max_model_len": 1,
    "max_num_scheduled_tokens": 1,
    "max_num_running_reqs": 1,
    "usable_blocks_without_watermark": 0,
    "usable_blocks_with_watermark": 0,
}
_CACHE_MINIMUMS = {
    "block_tokens": 1,
    # The unit of a prefix-cache hit: the hash block, or the scheduler block for a layout with several KV groups in
    # which vLLM finds no hit that ends inside a block.
    "hash_block_tokens": 1,
    "cache_block_tokens": 1,
    "lookahead_tokens": 0,
    "prefix_proof_tokens": 0,
    "minimum_tail_tokens": 0,
    "long_prefill_token_threshold": 0,
}
_CACHE_FLAGS = ("prefix_caching", "block_aligned_split")
_MANAGER_KEYS = (
    "type",
    "block_tokens",
    "cross_attention",
    "admission_cap",
    "ring_blocks",
    "mamba_mode",
    "checkpoint_blocks",
    "speculative_blocks",
    "state_role",
)
_GRAPH_KEYS = ("prefill_mode", "decode_mode", "prefill_sizes", "decode_sizes")


def _check_workload(workload: object) -> None:
    path = "workload"
    _record(workload, path, _WORKLOAD_KEYS)
    phases = workload["phases"]
    if not isinstance(phases, list) or not phases or phases != [p for p in contract.PHASES if p in phases]:
        _fail(f"{path}.phases", f"must name prefill, decode or both, in this order, got {_shown(phases)}")
    _word(workload["source"], f"{path}.source", contract.POINTS_SOURCES)
    caps = _record(workload["caps"], f"{path}.caps", tuple(_CAP_MINIMUMS))
    for key, minimum in _CAP_MINIMUMS.items():
        _integer(caps[key], f"{path}.caps.{key}", minimum, nullable=key == "decode_max_batch_size")
    _flag(workload["imbalanced"], f"{path}.imbalanced")
    if workload["imbalanced"]:
        _fail(f"{path}.imbalanced", "must be false: every point is measured with the balanced split of its totals")
    _word(workload["decode_context"], f"{path}.decode_context", contract.STATE_REQUESTS)
    _integer(workload["decode_repeats"], f"{path}.decode_repeats", 1)
    _integer(workload["ranks"], f"{path}.ranks", 1)
    if (workload["manifest"] is not None) != (workload["source"] == contract.POINTS_MANIFEST):
        _fail(f"{path}.manifest", "must be given for the source 'manifest' and must be null otherwise")
    if workload["manifest"] is not None:
        core_grid.checked_manifest(_record(workload["manifest"], f"{path}.manifest", _MANIFEST_KEYS))


def _check_cache(cache: object) -> None:
    _record(cache, "cache", (*_CACHE_MINIMUMS, *_CACHE_FLAGS, "managers"))
    for key, minimum in _CACHE_MINIMUMS.items():
        _integer(cache[key], f"cache.{key}", minimum)
    for key in _CACHE_FLAGS:
        _flag(cache[key], f"cache.{key}")
    if not isinstance(cache["managers"], list):
        _fail("cache.managers", f"must be a list, got {_shown(cache['managers'])}")
    for index, manager in enumerate(cache["managers"]):
        path = f"cache.managers[{index}]"
        _record(manager, path, _MANAGER_KEYS)
        _text(manager["type"], f"{path}.type")
        _flag(manager["cross_attention"], f"{path}.cross_attention")
        for key in ("block_tokens", "admission_cap", "ring_blocks"):
            _integer(manager[key], f"{path}.{key}", 1, nullable=True)
        for key in ("checkpoint_blocks", "speculative_blocks"):
            _integer(manager[key], f"{path}.{key}", 0)
        _text(manager["mamba_mode"], f"{path}.mamba_mode", nullable=True)
        _word(manager["state_role"], f"{path}.state_role", (None, STATE_ROLE_RANDOM, STATE_ROLE_HYBRID_LIVE))


def _check_graphs(graphs: object) -> None:
    _record(graphs, "graphs", _GRAPH_KEYS)
    for phase in contract.PHASES:
        mode, sizes = graphs[f"{phase}_mode"], graphs[f"{phase}_sizes"]
        path = f"graphs.{phase}_sizes"
        _word(mode, f"graphs.{phase}_mode", _GRAPH_MODES)
        if not isinstance(sizes, list):
            _fail(path, f"must be a list, got {_shown(sizes)}")
        for index, size in enumerate(sizes):
            _integer(size, f"{path}[{index}]", 1)
        if sizes != sorted(set(sizes)):
            _fail(path, f"must be ascending, each size once, got {_shown(sizes)}")
        if sizes and mode == GRAPH_MODE_NONE:
            _fail(path, f"must be empty for the mode {GRAPH_MODE_NONE}, got {_shown(sizes)}")


def _check_splits(splits: object, block_aligned: bool, *, may_be_missing: bool) -> None:
    if splits is None:
        if block_aligned and not may_be_missing:
            _fail("splits", "must hold the engine's answers, because the cache splits prefills at block boundaries")
        return
    if not block_aligned:
        _fail("splits", "must be null, because the cache does not split prefills at block boundaries")
    if not isinstance(splits, list):
        _fail("splits", f"must be a list or null, got {_shown(splits)}")
    previous = (0, -1)
    for index, entry in enumerate(splits):
        path = f"splits[{index}]"
        if not isinstance(entry, list) or len(entry) != 3:
            _fail(path, f"must be [new tokens, cached tokens, whole], got {_shown(entry)}")
        new, cached, whole = entry
        _integer(new, f"{path}[0]", 1)
        _integer(cached, f"{path}[1]", 0)
        _flag(whole, f"{path}[2]")
        if (new, cached) <= previous:
            _fail(path, "must come after the entry before it, in ascending order")
        previous = (new, cached)


def _check_warmup(warmup: object, phases: Sequence[str]) -> None:
    _record(warmup, "warmup", ("strategy", "skip_reason"))
    strategy, skip_reason = warmup["strategy"], warmup["skip_reason"]
    _word(strategy, "warmup.strategy", STRATEGIES)
    _text(skip_reason, "warmup.skip_reason", nullable=True)
    if strategy != STRATEGY_NONE and contract.PHASE_DECODE not in phases:
        _fail("warmup.strategy", f"must be {STRATEGY_NONE!r} without a decode phase, got {strategy!r}")
    if skip_reason is not None and (strategy != STRATEGY_NONE or contract.PHASE_DECODE not in phases):
        _fail("warmup.skip_reason", f"must be null with a strategy or without a decode phase, got {skip_reason!r}")


def _check_inputs(inputs: object, *, splits_may_be_missing: bool) -> None:
    _record(inputs, "grid inputs", INPUT_KEYS)
    _check_workload(inputs["workload"])
    _record(inputs["limits"], "limits", tuple(_LIMIT_MINIMUMS))
    for key, minimum in _LIMIT_MINIMUMS.items():
        _integer(inputs["limits"][key], f"limits.{key}", minimum)
    _check_cache(inputs["cache"])
    _check_graphs(inputs["graphs"])
    _check_splits(inputs["splits"], inputs["cache"]["block_aligned_split"], may_be_missing=splits_may_be_missing)
    _check_warmup(inputs["warmup"], inputs["workload"]["phases"])


# ---------------------------------------------------------------------------------------------------------------
# Splitting totals over requests
# ---------------------------------------------------------------------------------------------------------------


def balanced_split(total: int, count: int, unit: int = 1) -> list[tuple[int, int]]:
    """``total`` over ``count`` requests, as evenly as possible in steps of ``unit``, at least one step each.

    Returns ``(length, number of requests)`` pairs, the longer length first. Raises ``ValueError`` when ``total``
    is no multiple of ``unit`` or too small.
    """
    if count < 1 or unit < 1 or total < count * unit or total % unit:
        raise ValueError(f"cannot split {total} tokens over {count} requests in steps of {unit}")
    steps, longer = divmod(total // unit, count)
    pairs = [((steps + 1) * unit, longer), (steps * unit, count - longer)]
    return [pair for pair in pairs if pair[1]]


def expanded(pairs: Iterable[tuple[int, int]]) -> list[int]:
    """One length per request, in the order of the request slots."""
    return [length for length, count in pairs for _ in range(count)]


def _paired(left: Sequence[tuple[int, int]], right: Sequence[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """Two splits over the same requests as ``(left length, right length, number of requests)``, in slot order."""
    result = []
    left_iterator, right_iterator = iter(left), iter(right)
    left_length = right_length = left_rest = right_rest = 0
    while True:
        if not left_rest:
            left_length, left_rest = next(left_iterator, (0, 0))
        if not right_rest:
            right_length, right_rest = next(right_iterator, (0, 0))
        count = min(left_rest, right_rest)
        if not count:
            return result
        result.append((left_length, right_length, count))
        left_rest -= count
        right_rest -= count


def _admitted(context: int) -> int:
    """The prompt length at which a decode request of ``context`` tokens is admitted."""
    return max(1, context - 1)


def steady_decode_tokens(batch_size: int, total: int) -> int:
    """The total that the measured step of a decode point reads, which is the coordinate of the point.

    A request with a context of one token cannot be admitted shorter, so its measured step reads two. A total of
    at least ``2 * batch_size`` is its own coordinate, and every smaller one becomes ``2 * batch_size``.
    """
    return sum(_admitted(context) * count for context, count in balanced_split(total, batch_size)) + batch_size


# ---------------------------------------------------------------------------------------------------------------
# Points files
# ---------------------------------------------------------------------------------------------------------------


def _check_split(label: str, version: int, point: Mapping, coordinate: tuple[int, int, int]) -> None:
    """What this backend takes of the keys that say how the totals of a prefill point are split.

    Only the balanced split is measured. ``rows`` may restate it, which is how a file writes the even point that
    uneven ones are compared with. A split of cached tokens depends on the hash block of the engine, so rows of a
    point with cached tokens cannot be held to it here and are refused.
    """
    batch_size, new_tokens, cached_tokens = coordinate
    if 0 < cached_tokens < batch_size:
        raise ValueError(
            f"{label}: total_kv_read_tokens must be 0 or at least batch_size, because every request reads cached "
            f"tokens or none does, got {_shown(cached_tokens)} for {_shown(batch_size)}"
        )
    if point.get("partition") is not None:
        raise ValueError(f"{label}: partition is not supported: a point is measured with the balanced split")
    rows = point.get("rows")
    if rows is None:
        return
    if version < 3:
        raise ValueError(f"{label}: rows needs schema_version 3, got {version}")
    if cached_tokens:
        raise ValueError(
            f"{label}: rows are not supported for a point with cached tokens, because their split depends on the engine"
        )
    # The length is compared first: it bounds the list that is built for the comparison.
    balanced = isinstance(rows, list) and len(rows) == batch_size
    if balanced:
        expected = [[length, 0] for length in expanded(balanced_split(new_tokens, batch_size))]
        # Compared as text, so that ``true`` and ``8.0`` do not pass for 1 and 8.
        balanced = repr(rows) == repr(expected)
    if not balanced:
        raise ValueError(
            f"{label}: rows must restate the balanced split of total_prefill_tokens as [new tokens, 0], longer "
            f"requests first, got {_shown(rows)}"
        )


def parse_points_manifest(raw: str | bytes) -> dict:
    """``selfbench_grid.parse_points_manifest`` with this backend's rule for the split of a prefill point."""
    return core_grid.parse_points_manifest(raw, _check_split)


def _measured_decode_totals(entries: Sequence[Sequence[int]]) -> list[int]:
    """The coordinate that each decode point of a points file measures. Two points on one coordinate raise."""
    totals: list[int] = []
    seen: dict[tuple[int, int], int] = {}
    for index, (batch_size, total) in enumerate(entries):
        measured = steady_decode_tokens(batch_size, total)
        first = seen.setdefault((batch_size, measured), index)
        if first != index:
            raise ValueError(
                f"decode[{index}]: measures the same coordinate as decode[{first}] (batch_size {_shown(batch_size)}, "
                f"total_kv_read_tokens {_shown(measured)}): every request keeps at least one computed token"
            )
        totals.append(measured)
    return totals


def manifest_refusal(raw: str | bytes, phases: Sequence[str]) -> str | None:
    """Why a points file cannot run in ``phases``, as far as that is known without an engine, or ``None``."""
    try:
        manifest = parse_points_manifest(raw)
        for phase in phases:
            if not manifest[phase]:
                return f"{phase}: the points file holds no point for this phase"
        if contract.PHASE_DECODE in phases:
            _measured_decode_totals(manifest[contract.PHASE_DECODE])
    except ValueError as error:
        return str(error)
    return None


# ---------------------------------------------------------------------------------------------------------------
# The inputs
# ---------------------------------------------------------------------------------------------------------------


def grid_inputs(request: Mapping, planning: Mapping) -> dict:
    """``grid.inputs`` of a run: the workload from its request, the rest from what the engine reported.

    ``planning`` has exactly the keys ``PLANNING_KEYS``. Its blocks are not copied. ``planning["splits"]`` may be
    null for a layout that needs the engine's answers, because the first planning records them.
    """
    request = contract.read_request(request)
    _record(planning, "planning", PLANNING_KEYS)
    points = request["workload"]["points"]
    manifest = None
    if points["source"] == contract.POINTS_MANIFEST:
        parsed = parse_points_manifest(points["manifest"])
        manifest = {"schema_version": parsed["schema_version"]}
        manifest.update({phase: [list(entry) for entry in parsed[phase]] for phase in contract.PHASES})
    repeats = request["measurement"]["decode_repeats"]
    inputs = {
        "workload": {
            "phases": request["workload"]["phases"],
            "source": points["source"],
            "caps": points["caps"],
            "imbalanced": request["workload"]["imbalanced"],
            "manifest": manifest,
            "decode_context": request["state"]["decode_context"],
            "decode_repeats": DEFAULT_DECODE_REPEATS if repeats is None else repeats,
            "ranks": request["target"]["layout"]["dp"],
        },
        **{key: planning[key] for key in PLANNING_KEYS},
    }
    _check_inputs(inputs, splits_may_be_missing=True)
    return inputs


# ---------------------------------------------------------------------------------------------------------------
# Blocks of the KV pool
# ---------------------------------------------------------------------------------------------------------------


def _ceil_div(value: int, divisor: int) -> int:
    return -(-value // divisor)


def blocks_per_request(
    cache: Mapping, tokens: int, *, admission_cap: bool = False, resident_chain: bool = False
) -> int:
    """Blocks that one request of ``tokens`` tokens takes from the pool, which all KV-cache groups share.

    ``admission_cap``: count a sliding window or a circular table at the peak that vLLM's admission check reserves
    for it, and not at the length of the prompt. ``resident_chain``: the request is a parked warm-up chain, which
    holds one state block only until it crosses its first cache block.
    """
    needs = []
    for manager in cache["managers"]:
        if manager["cross_attention"]:
            # The requests of the benchmark have no encoder tokens, so vLLM asks this manager for no block.
            needs.append(0)
            continue
        block_tokens = manager["block_tokens"]
        if block_tokens is None:
            continue
        blocks = _ceil_div(tokens, block_tokens)
        cap = manager["ring_blocks"] if manager["admission_cap"] is None else manager["admission_cap"]
        if admission_cap and cap is not None:
            blocks = min(blocks, cap)
        if manager["mamba_mode"] == MAMBA_ALIGN:
            # The old and the new state can exist together, and a prefill checkpoint is one block more.
            if resident_chain and tokens < block_tokens:
                blocks = 1 + manager["speculative_blocks"]
            else:
                blocks = 2 + manager["speculative_blocks"] + manager["checkpoint_blocks"]
        elif manager["mamba_mode"] is not None:
            blocks += manager["speculative_blocks"]
        needs.append(blocks)
    return sum(needs) if needs else _ceil_div(tokens, cache["block_tokens"])


def _positional_tail_blocks(context: int, headroom: int, block_tokens: int) -> int:
    """Blocks from the first one that ``context`` tokens leave partly empty to the last one that is written."""
    return _ceil_div(context + 1 + headroom, block_tokens) - context // block_tokens


def shadow_tail_blocks(cache: Mapping, context: int, headroom: int) -> int:
    """Private blocks of one request that borrows a chain at ``context`` tokens and runs ``headroom`` steps more.

    It shares the full blocks of the chain and owns what it writes. A recurrent state group also owns the state in
    front of its first token, and a circular table is private as a whole.
    """
    if not cache["managers"]:
        return _positional_tail_blocks(context, headroom, cache["cache_block_tokens"])
    blocks = 0
    for manager in cache["managers"]:
        block_tokens = manager["block_tokens"] or cache["cache_block_tokens"]
        if manager["ring_blocks"] is not None:
            blocks += manager["ring_blocks"]
        elif manager["state_role"] is not None:
            blocks += _ceil_div(context + 1 + headroom, block_tokens) - max(0, (context - 1) // block_tokens)
        else:
            blocks += _positional_tail_blocks(context, headroom, block_tokens)
    return blocks


def _shadow_tail_bound(cache: Mapping, repeats: int) -> int:
    """An upper bound of ``shadow_tail_blocks`` for any context."""
    headroom = max(2, repeats)
    if not cache["managers"]:
        return 1 + _ceil_div(headroom, cache["cache_block_tokens"])
    blocks = 0
    for manager in cache["managers"]:
        role, ring = manager["state_role"], manager["ring_blocks"]
        reads_state_before = role == STATE_ROLE_RANDOM or (role == STATE_ROLE_HYBRID_LIVE and ring is None)
        block_tokens = manager["block_tokens"] or cache["cache_block_tokens"]
        blocks += 1 + _ceil_div(headroom + int(reads_state_before), block_tokens)
    return blocks


def native_required_blocks(inputs: Mapping, contexts: Sequence[tuple[int, int]]) -> int:
    """Peak blocks of one native decode point: admission and the repeated steps after it.

    ``contexts`` are ``(injected length, number of requests)`` pairs. A prefill that ends inside a Mamba block
    registers its partial tail, and the first decode then asks an aligned state group for one block more than the
    group allocates; that is counted once for each such group.
    """
    cache = inputs["cache"]
    longest = max(length for length, _ in contexts)
    repeats = min(inputs["workload"]["decode_repeats"], max(1, inputs["limits"]["max_model_len"] - 2 - longest))
    aligned_groups = sum(manager["mamba_mode"] == MAMBA_ALIGN for manager in cache["managers"])
    written = 1 + repeats + cache["lookahead_tokens"]
    return aligned_groups + sum(
        blocks_per_request(cache, length + written, admission_cap=True) * count for length, count in contexts
    )


# ---------------------------------------------------------------------------------------------------------------
# The engine's split rule
# ---------------------------------------------------------------------------------------------------------------


class SplitRecorder:
    """Asks the engine whether it runs a prefill in one step, and keeps every answer.

    vLLM cuts a prefill of a hybrid layout at cache-block boundaries, by a rule that differs between releases. The
    rule is therefore asked and not repeated here: ``ask(new, cached)`` says whether a waiting request with
    ``new`` tokens to compute behind ``cached`` cached ones runs as one step. The engine plans once with this
    object, records the answers as ``splits`` of the inputs, and plans again from the record.
    """

    def __init__(self, ask: Callable[[int, int], bool]) -> None:
        self._ask = ask
        self._answers: dict[tuple[int, int], bool] = {}

    def __call__(self, new_tokens: int, cached_tokens: int) -> bool:
        key = (new_tokens, cached_tokens)
        if key not in self._answers:
            self._answers[key] = bool(self._ask(new_tokens, cached_tokens))
        return self._answers[key]

    def record(self) -> list[list]:
        """``splits`` of the inputs: ``[new tokens, cached tokens, whole]``, ascending."""
        return [[new, cached, whole] for (new, cached), whole in sorted(self._answers.items())]


def _recorded_answers(splits: Iterable[Sequence]) -> Callable[[int, int], bool]:
    answers = {(new, cached): whole for new, cached, whole in splits}

    def runs_whole(new_tokens: int, cached_tokens: int) -> bool:
        if (new_tokens, cached_tokens) not in answers:
            _fail("splits", f"no answer is recorded for {new_tokens} new tokens behind {cached_tokens} cached ones")
        return answers[new_tokens, cached_tokens]

    return runs_whole


# ---------------------------------------------------------------------------------------------------------------
# What the engine admits
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Engine:
    """The limits and the cache of the inputs, with the split rule: which points run as planned."""

    limits: Mapping
    cache: Mapping
    runs_whole: Callable[[int, int], bool] | None  # None: the cache does not split at block boundaries

    def usable_blocks(self, batch_size: int, *, keep_watermark: bool = False) -> int:
        """Blocks a point may take. A single prefill request may use the watermark of the pool."""
        if keep_watermark or batch_size > 1:
            return self.limits["usable_blocks_with_watermark"]
        return self.limits["usable_blocks_without_watermark"]

    def _prefill_in_one_step(self, new_tokens: int, cached_tokens: int) -> bool:
        if 0 < self.cache["long_prefill_token_threshold"] < new_tokens:
            return False
        return self.runs_whole is None or self.runs_whole(new_tokens, cached_tokens)

    def prefill_fits(self, total_new: int, batch_size: int, total_cached: int) -> bool:
        """Whether the point runs as one step that computes exactly its new tokens."""
        limits, cache = self.limits, self.cache
        if not 1 <= total_new <= limits["max_num_scheduled_tokens"]:
            return False
        if not 1 <= batch_size <= limits["max_num_running_reqs"]:
            return False
        try:
            new = balanced_split(total_new, batch_size)
            cached = (
                balanced_split(total_cached, batch_size, cache["hash_block_tokens"])
                if total_cached
                else [(0, batch_size)]
            )
        except ValueError:
            return False

        requests = _paired(new, cached)
        max_model_len = limits["max_model_len"]
        for new_tokens, cached_tokens, _ in requests:
            # Tokens that prove the last cache hit are shared with the seed prompt; the measured tail is longer.
            if cached_tokens and new_tokens <= cache["minimum_tail_tokens"]:
                return False
            if new_tokens + cached_tokens + 1 > max_model_len:
                return False
        if not all(self._prefill_in_one_step(new_tokens, cached_tokens) for new_tokens, cached_tokens, _ in requests):
            return False

        blocks = sum(
            blocks_per_request(cache, new_tokens + cached_tokens + cache["lookahead_tokens"], admission_cap=True)
            * count
            for new_tokens, cached_tokens, count in requests
        )
        if total_cached:
            # The cached prefix is put into the pool first, by a prompt that is allocated without the cap.
            seeds = [(cached_tokens + cache["prefix_proof_tokens"], count) for cached_tokens, count in cached]
            if any(seed + 1 > max_model_len for seed, _ in seeds):
                return False
            blocks = max(blocks, sum(blocks_per_request(cache, seed) * count for seed, count in seeds))
        return blocks <= self.usable_blocks(batch_size)

    def decode_fits(self, batch_size: int, total_cached: int) -> bool:
        """Whether every request of the point can be admitted and run its measured step."""
        if not 1 <= batch_size <= self.limits["max_num_running_reqs"]:
            return False
        try:
            contexts = balanced_split(total_cached, batch_size)
        except ValueError:
            return False
        # The measured step writes at position ``context``, two at least, and vLLM's bookkeeping one further.
        if any(max(context, 2) + 2 > self.limits["max_model_len"] for context, _ in contexts):
            return False
        blocks = sum(blocks_per_request(self.cache, max(context, 2) + 1) * count for context, count in contexts)
        return blocks <= self.usable_blocks(batch_size, keep_watermark=True)

    def largest_decode_batch(self) -> int:
        limits = self.limits
        if limits["max_model_len"] < 3:
            return 0
        largest = min(limits["max_num_running_reqs"], limits["max_num_scheduled_tokens"])
        smallest_request = blocks_per_request(self.cache, 2)
        if smallest_request >= 1:
            largest = min(largest, limits["usable_blocks_with_watermark"] // smallest_request)
        return largest


def _largest_fitting(low: int, high: int, fits: Callable[[int], bool]) -> int | None:
    """The value at which a binary search of ``low .. high`` for the last fitting value ends, or ``None``.

    For a hybrid layout ``fits`` is not monotonic, because the split rule takes some lengths and not others. The
    result is then a fitting value and not always the largest one.
    """
    best = None
    while low <= high:
        middle = (low + high) // 2
        if fits(middle):
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    return best


# ---------------------------------------------------------------------------------------------------------------
# Candidates of the two phases
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Candidate:
    """A point before it has an id. ``source_index`` is its place in the points file, None for a generated one."""

    phase: str
    batch_size: int
    new_tokens: int
    cached_tokens: int
    reasons: tuple[str, ...]
    source_index: int | None = None


def _graph_reasons(size: int, graph_sizes: Sequence[int], limit: int) -> tuple[str, ...]:
    """Why ``size`` is on an axis that graph sizes drive and that ends at ``limit``."""
    reasons = []
    if size in graph_sizes:
        reasons.append("capture")
    if size > 1 and size - 1 in graph_sizes:
        reasons.append("post_capture")
    if not graph_sizes:
        reasons.append("cudagraph_disabled")
        if size != limit:
            reasons.append("geometric_axis")
    elif size > graph_sizes[-1]:
        reasons.append("eager_tail")
        if size != limit:
            reasons.append("geometric_tail")
    if size == limit:
        reasons.append("engine_limit")
    return tuple(reasons)


def _batched_doubling(batch_size: int, largest: int) -> list[int]:
    """The powers of two from ``batch_size`` to ``largest``, with both ends."""
    return sorted({batch_size, largest, *(value for value in core_grid.doubling(1, largest) if value >= batch_size)})


def _generated_prefill(engine: _Engine, graph_sizes: Sequence[int], caps: Mapping) -> list[_Candidate]:
    limit = engine.limits["max_num_scheduled_tokens"]
    axis = core_grid.graph_axis(graph_sizes, limit)
    if engine.cache["block_aligned_split"]:
        # A request of more than one block runs in one step only when its new tokens are whole blocks, and the axis
        # of graph sizes has few such values. The totals of whole blocks are what a long served prompt is cut into.
        block_tokens = engine.cache["cache_block_tokens"]
        axis = sorted({*axis, *range(2 * block_tokens, limit + 1, block_tokens)})
    candidates = []
    for total in core_grid.limit_graph_axis(axis, graph_sizes, caps["prefill_new_token_samples"]):
        reasons = _graph_reasons(total, graph_sizes, limit)
        for batch_size in _prefill_batch_sizes(engine, total, caps["prefill_batch_size_samples"]):
            for cached in _prefill_cached_totals(engine, total, batch_size, caps["prefill_cached_token_samples"]):
                if engine.prefill_fits(total, batch_size, cached):
                    candidates.append(_Candidate(contract.PHASE_PREFILL, batch_size, total, cached, reasons))
    # The larger points run first.
    candidates.reverse()
    return candidates


def _prefill_batch_sizes(engine: _Engine, total: int, samples: int) -> list[int]:
    """The first ``samples`` values of: the powers of two that fit, then the largest batch size that fits."""

    def fits(batch_size: int) -> bool:
        return engine.prefill_fits(total, batch_size, 0)

    upper = min(total, engine.limits["max_num_running_reqs"])
    batch_sizes = [batch_size for batch_size in core_grid.doubling(1, upper) if fits(batch_size)]
    if len(batch_sizes) < samples:
        # Searched from the top, because a batch size can fit where a smaller one does not: its requests are shorter.
        largest = next((batch_size for batch_size in range(upper, 0, -1) if fits(batch_size)), None)
        if largest is not None and largest not in batch_sizes:
            batch_sizes.append(largest)
    return batch_sizes[:samples]


def _prefill_cached_totals(engine: _Engine, total: int, batch_size: int, samples: int) -> list[int]:
    if not engine.cache["prefix_caching"]:
        return [0]
    unit = engine.cache["hash_block_tokens"]
    longest_prompt = engine.limits["max_model_len"] - 1
    high = sum(
        max(0, longest_prompt - new_tokens) // unit * count for new_tokens, count in balanced_split(total, batch_size)
    )
    largest = _largest_fitting(batch_size, high, lambda blocks: engine.prefill_fits(total, batch_size, blocks * unit))
    if largest is None:
        return [0]
    return core_grid.limit_uniform([0, *(blocks * unit for blocks in _batched_doubling(batch_size, largest))], samples)


def _generated_decode(engine: _Engine, graph_sizes: Sequence[int], caps: Mapping) -> list[_Candidate]:
    limit = engine.largest_decode_batch()
    if caps["decode_max_batch_size"] is not None:
        limit = min(limit, caps["decode_max_batch_size"])
    axis = core_grid.graph_axis(graph_sizes, limit)
    candidates = []
    for batch_size in core_grid.limit_graph_axis(axis, graph_sizes, caps["decode_batch_size_samples"]):
        reasons = _graph_reasons(batch_size, graph_sizes, limit)
        for total in _decode_totals(engine, batch_size, caps["decode_context_token_samples"]):
            if engine.decode_fits(batch_size, total):
                candidates.append(_Candidate(contract.PHASE_DECODE, batch_size, 0, total, reasons))
    return candidates


def _decode_totals(engine: _Engine, batch_size: int, samples: int) -> list[int]:
    high = batch_size * (engine.limits["max_model_len"] - 2)
    largest = _largest_fitting(batch_size, high, lambda total: engine.decode_fits(batch_size, total))
    if largest is None:
        return []
    # Several totals below ``2 * batch_size`` measure one coordinate, so the set is taken after the change. It never
    # exceeds ``largest``: contexts of one and of two tokens cost the same, so ``2 * batch_size`` fits when any does.
    measured = {steady_decode_tokens(batch_size, total) for total in _batched_doubling(batch_size, largest)}
    return core_grid.limit_uniform(sorted(measured), samples)


def _manifest_prefill(engine: _Engine, graph_sizes: Sequence[int], entries: Sequence) -> list[_Candidate]:
    limit = engine.limits["max_num_scheduled_tokens"]
    candidates = []
    for index, (batch_size, total, cached) in enumerate(entries):
        if cached and not engine.cache["prefix_caching"]:
            _fail(f"prefill[{index}]", "total_kv_read_tokens requires prefix caching")
        if not engine.prefill_fits(total, batch_size, cached):
            _refuse_infeasible(
                engine,
                f"prefill[{index}]",
                {"batch_size": batch_size, "total_prefill_tokens": total, "total_kv_read_tokens": cached},
            )
        reasons = (REASON_EXPLICIT, *_graph_reasons(total, graph_sizes, limit))
        candidates.append(_Candidate(contract.PHASE_PREFILL, batch_size, total, cached, reasons, index))
    return candidates


def _manifest_decode(engine: _Engine, graph_sizes: Sequence[int], entries: Sequence) -> list[_Candidate]:
    limit = engine.largest_decode_batch()
    candidates = []
    measured_totals = _measured_decode_totals(entries)
    for index, ((batch_size, total), measured) in enumerate(zip(entries, measured_totals, strict=True)):
        if batch_size > limit or not engine.decode_fits(batch_size, measured):
            _refuse_infeasible(engine, f"decode[{index}]", {"batch_size": batch_size, "total_kv_read_tokens": total})
        reasons = (REASON_EXPLICIT, *_graph_reasons(batch_size, graph_sizes, limit))
        if measured != total:
            reasons += (REASON_CLAMPED,)
        candidates.append(_Candidate(contract.PHASE_DECODE, batch_size, 0, measured, reasons, index))
    return candidates


def _refuse_infeasible(engine: _Engine, label: str, point: Mapping[str, int]) -> None:
    _fail(label, f"explicit benchmark point is infeasible: point={_shown(point)} limits={dict(engine.limits)}")


# ---------------------------------------------------------------------------------------------------------------
# The warm-up of decode points
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Warmup:
    """Which decode points get a real cached state, and how deep the chains for them are."""

    strategy: str
    repeats: int
    depths: dict[tuple[int, int | None], int] = field(default_factory=dict)
    fallbacks: tuple[dict, ...] = ()

    def depth(self, batch_size: int, total_cached: int) -> int:
        return self.depths.get((batch_size, total_cached if self.strategy == STRATEGY_NATIVE else None), 0)

    def covers(self, batch_size: int, total_cached: int) -> bool:
        depth = self.depth(batch_size, total_cached)
        if not depth or self.strategy == STRATEGY_NATIVE:
            return depth > 0
        longest = balanced_split(total_cached, batch_size)[0][0]
        return _admitted(longest) + 1 + self.repeats <= depth


def _plan_warmup(inputs: Mapping, engine: _Engine, points: Sequence[_Candidate]) -> _Warmup:
    strategy, repeats = inputs["warmup"]["strategy"], inputs["workload"]["decode_repeats"]
    if strategy == STRATEGY_NONE:
        return _Warmup(strategy, repeats)
    deepest = engine.limits["max_model_len"] - _DEPTH_HEADROOM[strategy]
    planner = _native_depths if strategy == STRATEGY_NATIVE else _shared_depths
    depths, fallbacks = planner(inputs, engine, points, deepest)
    return _Warmup(strategy, repeats, depths, tuple(fallbacks))


def _fallback(batch_size: int, total_cached: int | None, depth: int, required: int, usable: int) -> dict:
    return {
        "batch_size": batch_size,
        "total_kv_read_tokens": total_cached,
        "depth": depth,
        "required_blocks": required,
        "usable_blocks": usable,
    }


def _native_depths(
    inputs: Mapping, engine: _Engine, points: Sequence[_Candidate], deepest: int
) -> tuple[dict[tuple[int, int | None], int], list[dict]]:
    """Each point on its own: its requests are prefilled at their contexts, and that fleet must fit the pool."""
    depths: dict[tuple[int, int | None], int] = {}
    fallbacks = []
    for point in points:
        contexts = [
            (_admitted(context), count) for context, count in balanced_split(point.cached_tokens, point.batch_size)
        ]
        required = native_required_blocks(inputs, contexts)
        usable = engine.usable_blocks(point.batch_size, keep_watermark=True)
        depth = contexts[0][0]
        depths[point.batch_size, point.cached_tokens] = depth if required <= usable and depth <= deepest else 0
        if required > usable:
            fallbacks.append(_fallback(point.batch_size, point.cached_tokens, depth, required, usable))
    return depths, fallbacks


def _shared_depths(
    inputs: Mapping, engine: _Engine, points: Sequence[_Candidate], deepest: int
) -> tuple[dict[tuple[int, int | None], int], list[dict]]:
    """One stage for each batch size: as many parked chains as requests, deep enough for its longest point.

    The measured requests borrow the chains and take private tail blocks from the same pool while the chains stay
    in it, so a chain that does not fit together with its tail is trimmed, and a stage that still does not fit is
    not built.
    """
    cache, repeats = engine.cache, inputs["workload"]["decode_repeats"]
    contexts: dict[int, set[int]] = {}
    for point in points:
        lengths = (length for length, _ in balanced_split(point.cached_tokens, point.batch_size))
        contexts.setdefault(point.batch_size, set()).update(lengths)

    share = _POOL_SHARE_MANY_RANKS if inputs["workload"]["ranks"] > 1 else _POOL_SHARE_ONE_RANK
    tail_bound = _shadow_tail_bound(cache, repeats)
    depths: dict[tuple[int, int | None], int] = {}
    fallbacks = []
    for batch_size, lengths in contexts.items():
        tail = min(tail_bound, max(shadow_tail_blocks(cache, _admitted(length), repeats) for length in lengths))

        def required(depth: int, tail: int = tail, batch_size: int = batch_size) -> int:
            chain = blocks_per_request(cache, depth, admission_cap=True, resident_chain=True)
            return (chain + tail) * batch_size

        usable = engine.usable_blocks(batch_size, keep_watermark=True)
        depth = min(max(lengths) + 1 + repeats, deepest)
        # The deepest chain above the floor that the share of the pool holds. The need never falls with the depth.
        depth = min(depth, _DEPTH_FLOOR) + bisect_right(
            range(_DEPTH_FLOOR + 1, depth + 1), int(usable * share), key=required
        )
        if required(depth) > usable:
            fallbacks.append(_fallback(batch_size, None, depth, required(depth), usable))
            depth = 0
        # A stage holds one request slot for each chain and one for each request that borrows it.
        if 2 * batch_size <= engine.limits["max_num_running_reqs"]:
            depths[batch_size, None] = depth
    return depths, fallbacks


# ---------------------------------------------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """The points of a run in the order of the run, and what the scheduler needs to prepare them.

    ``depths`` holds the warm-up depth in tokens, 0 for a stage that is not built: by ``(batch size, None)`` with
    shared chains, by ``(batch size, total cached tokens)`` with native prefills. ``fallbacks`` are the stages that
    do not fit the pool. ``longest_prompt`` is the longest prompt of one request over all points.
    """

    inputs: dict
    points: tuple[dict, ...]
    digest: str
    source: str
    missing_phases: tuple[str, ...]
    excluded: tuple[dict, ...]
    depths: dict[tuple[int, int | None], int]
    fallbacks: tuple[dict, ...]
    longest_prompt: int

    def _warmup(self) -> _Warmup:
        return _Warmup(self.inputs["warmup"]["strategy"], self.inputs["workload"]["decode_repeats"], self.depths)

    def depth(self, batch_size: int, total_kv_read_tokens: int) -> int:
        """Warm-up depth that is planned for a decode point, 0 without one."""
        return self._warmup().depth(batch_size, total_kv_read_tokens)

    def covers(self, batch_size: int, total_kv_read_tokens: int) -> bool:
        """Whether the planned warm-up gives a decode point a real cached state."""
        return self._warmup().covers(batch_size, total_kv_read_tokens)


def plan(inputs: Mapping, splits: SplitRecorder | None = None) -> Plan:
    """Plan the points of a run from ``grid_inputs``. Pure, but for the questions that ``splits`` asks.

    ``splits`` is given for the first planning of a layout with block-aligned splits, whose inputs do not hold the
    engine's answers yet. Raises ``ValueError`` for inputs of another form and for a point of a points file that
    the engine cannot run as written.
    """
    _check_inputs(inputs, splits_may_be_missing=splits is not None)
    workload = inputs["workload"]
    runs_whole: Callable[[int, int], bool] | None = None
    if inputs["cache"]["block_aligned_split"]:
        runs_whole = splits if splits is not None else _recorded_answers(inputs["splits"])
    engine = _Engine(inputs["limits"], inputs["cache"], runs_whole)

    candidates: list[_Candidate] = []
    missing_phases = []
    excluded: list[dict] = []
    warmup = _Warmup(STRATEGY_NONE, workload["decode_repeats"])
    for phase in workload["phases"]:
        block = _phase_candidates(engine, inputs, phase)
        if phase == contract.PHASE_DECODE and inputs["warmup"]["strategy"] != STRATEGY_NONE:
            block.sort(key=lambda point: (-point.batch_size, -point.cached_tokens))
            warmup = _plan_warmup(inputs, engine, block)
            block, excluded = _warmed_first(block, warmup, workload)
        if not block:
            missing_phases.append(phase)
        candidates.extend(block)

    points = tuple(_numbered(point, benchmark_id) for benchmark_id, point in enumerate(candidates, start=1))
    return Plan(
        inputs=inputs,
        points=points,
        digest=core_grid.grid_digest(points),
        source=workload["source"],
        missing_phases=tuple(missing_phases),
        excluded=tuple(excluded),
        depths=warmup.depths,
        fallbacks=warmup.fallbacks,
        longest_prompt=max((_longest_prompt(point, inputs["cache"]) for point in candidates), default=0),
    )


def _phase_candidates(engine: _Engine, inputs: Mapping, phase: str) -> list[_Candidate]:
    workload = inputs["workload"]
    graph_sizes = inputs["graphs"][f"{phase}_sizes"]
    if phase == contract.PHASE_DECODE:
        # The configured list can hold sizes that no rank of the run can fill.
        graph_sizes = [size for size in graph_sizes if size <= inputs["limits"]["max_num_running_reqs"]]
    if workload["source"] == contract.POINTS_MANIFEST:
        from_manifest = _manifest_prefill if phase == contract.PHASE_PREFILL else _manifest_decode
        return from_manifest(engine, graph_sizes, workload["manifest"][phase])
    generated = _generated_prefill if phase == contract.PHASE_PREFILL else _generated_decode
    return generated(engine, graph_sizes, workload["caps"])


def _warmed_first(
    points: Sequence[_Candidate], warmup: _Warmup, workload: Mapping
) -> tuple[list[_Candidate], list[dict]]:
    """The points with a real state, then the others, or without them when the run must not measure those.

    A synthetic state fills the pool and evicts the blocks of the chains, so it comes last. With several ranks it
    is left out: the small pools of the ranks do not hold it in the same way, and the ranks would fall out of step.
    """
    warmed = [point for point in points if warmup.covers(point.batch_size, point.cached_tokens)]
    others = [point for point in points if not warmup.covers(point.batch_size, point.cached_tokens)]
    several_ranks = workload["ranks"] > 1
    if not others or not (several_ranks or workload["decode_context"] == contract.STATE_REAL):
        return warmed + others, []
    why = (
        "a run with several data-parallel ranks measures decode points with a real cached state alone"
        if several_ranks
        else "the request asks for a real decode context"
    )
    for point in others:
        if point.source_index is not None:
            _fail(
                f"decode[{point.source_index}]",
                f"the warm-up plan cannot cover the explicit point (batch_size {point.batch_size}, "
                f"total_kv_read_tokens {point.cached_tokens}) with the KV pool and the request slots of the engine, "
                f"and {why}; lower the batch size or the context",
            )
    axes = {
        "batch_size": [point.batch_size for point in others],
        "total_kv_read_tokens": [point.cached_tokens for point in others],
    }
    entry = {
        "phase": contract.PHASE_DECODE,
        "reason": contract.EXCLUSION_STATE_UNAVAILABLE,
        "count": len(others),
        "bounds": {axis: [min(values), max(values)] for axis, values in axes.items()},
        "detail": f"the KV pool or the request slots hold no real decode context for these points, and {why}",
    }
    return warmed, [entry]


def _numbered(point: _Candidate, benchmark_id: int) -> dict:
    return {
        "point_type": point.phase,
        "benchmark_id": benchmark_id,
        "batch_size": point.batch_size,
        "total_prefill_tokens": point.new_tokens,
        "total_kv_read_tokens": point.cached_tokens,
        "sample_reasons": list(point.reasons),
    }


def _longest_prompt(point: _Candidate, cache: Mapping) -> int:
    """The longest prompt of one request. A synthetic decode request is injected with two tokens at least."""
    if point.phase == contract.PHASE_DECODE:
        return max(2, balanced_split(point.cached_tokens, point.batch_size)[0][0])
    longest = balanced_split(point.new_tokens, point.batch_size)[0][0]
    if point.cached_tokens:
        longest += balanced_split(point.cached_tokens, point.batch_size, cache["hash_block_tokens"])[0][0]
    return longest


def grid(inputs: Mapping) -> dict:
    """The plan in the form of the contract: the ``grid`` block of a result, with the points themselves."""
    planned = plan(inputs)
    return {
        "points": list(planned.points),
        "digest": planned.digest,
        "source": planned.source,
        "rules": {"name": RULES_NAME, "version": RULES_VERSION},
        "inputs": planned.inputs,
        "expected_points": len(planned.points),
        "missing_phases": list(planned.missing_phases),
        "excluded": list(planned.excluded),
    }
