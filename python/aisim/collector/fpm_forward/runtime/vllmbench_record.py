# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/instrumented_scheduler.py at 77723136624bbcb3270725443f9026dcd6f45d27: the digest of
# the prompts, the choice of the kept passes and their upper median, the check of a measured pass against its
# point and the words for how a cached state came to exist. The step record, the GPU times and the row checks are
# new. See THIRD_PARTY_NOTICES.md.

"""The step record of AISim's vLLM self-benchmark: how the passes of a point become one row, and what a row holds.

This module runs inside the vLLM pod, where AISim is not installed, and on the collector host: standard library
only. It imports the contract module, by its bare name in the pod and as a module of this package on the host. It
imports neither vLLM nor torch and reads no file and no environment variable.

    pass_record, prompt_evidence   what the scheduler notes for one forward pass and for the prompts of a point
    step_record                    the record of one rank for one point, from its passes
    row_state                      ``state`` and ``state_method`` of a row
    point_problem                  the reason word of a point whose step is not the planned one
    RowChecker, check_rows         what a row must hold beyond the contract
    measurements_of                the rows of the rank results of a run, each with the records of all ranks

A step record has the keys of ``selfbench_contract`` and one own key, ``vllm`` (``VLLM_KEY``), with the facts per
pass that a sample of the contract has no place for.

Which passes count
    A prefill point runs one pass, and that pass is the estimate. A decode point first runs an admission pass, which
    reads one token per request less than the point asks for, and then steady passes. With one steady pass, the last
    pass is the estimate. With more, the estimate is the upper median of the steady passes that ran, taken for the
    wall time and for the GPU time on their own, so the two may come from different passes. The counters of the
    record are those of the first kept pass, which is the one at the planned coordinate.
"""

from __future__ import annotations

import json
import math
import sys
from array import array
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

if __package__:
    # On the collector host this file is a module of a package, and so are the modules beside it.
    from . import selfbench_contract as contract
else:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_contract as contract


VLLM_KEY = "vllm"
# The keys of the ``vllm`` block of a step record.
RECORD_KEYS = (
    "forward_index",
    "iteration_index",
    "elapsed_ms",
    "graphs",
    "scheduled",
    "prompts",
    "preparation",
    "planned_samples",
)
PROMPT_KEYS = ("sha256", "requests")
PREPARATION_KEYS = ("completed_points_before", "warmup_records_before")
# The counters of one pass, in the order they are written; a variance is a float, a counter an int.
PASS_COUNTERS = (
    "num_prefill_requests",
    "sum_prefill_tokens",
    "var_prefill_length",
    "sum_prefill_kv_tokens",
    "num_decode_requests",
    "sum_decode_kv_tokens",
    "var_decode_kv_tokens",
)
PASS_VARIANCES = ("var_prefill_length", "var_decode_kv_tokens")
GRAPH_NUMBERS = ("unpadded_tokens", "padded_tokens", "paddings")

# Where the host interval of a pass starts: when its step was scheduled, or when the output before it arrived.
BASIS_SCHEDULE_TO_OUTPUT = "schedule_to_output"
BASIS_INTER_OUTPUT = "inter_output"

# ``state_method`` of a row.
METHOD_REAL_PREFIX = "real_prefix"
METHOD_FAKE_PREFIX = "fake_prefix"
METHOD_REAL_KV = "real_kv"
METHOD_FAKE_FALLBACK = "fake_fallback"
METHOD_REAL_KV_RANDOM_STATE = "real_attention_kv_random_kda"
METHOD_FAKE_KV_RANDOM_STATE = "fake_attention_kv_random_kda"
# In front of the reason why no decode context of the run was computed.
METHOD_SKIP_PREFIX = "skip:"

# The reason word for each counter that is not the point's, in the order they are asked.
_COUNTER_PROBLEMS = (
    (("num_prefill_requests", "num_decode_requests"), contract.REASON_BATCH_SIZE_MISMATCH),
    (("sum_prefill_tokens",), contract.REASON_PREFILL_TOKENS_MISMATCH),
    (("sum_prefill_kv_tokens",), contract.REASON_KV_READ_MISMATCH),
    (("sum_decode_kv_tokens",), contract.REASON_DECODE_CONTEXT_MISMATCH),
)

# How far the GPU time of a pass may exceed the host interval that encloses it. The two clocks are read in two
# places, the CUDA events on the worker's stream and the host clock in the scheduler, so the bound is one of
# plausibility and not of precision.
_GPU_OVER_HOST_SLACK_SECONDS = 1e-3


# ---------------------------------------------------------------------------------------------------------------
# From the passes to the record
# ---------------------------------------------------------------------------------------------------------------


def pass_record(
    *,
    start: float,
    end: float,
    basis: str,
    forward_index: int,
    scheduled: Mapping[str, Any],
    graph: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """One forward pass of a point, as the scheduler notes it.

    ``start`` and ``end`` are CLOCK_MONOTONIC seconds, and ``basis`` says what the start is. ``scheduled`` holds
    ``PASS_COUNTERS``. ``graph`` is what vLLM reported of the pass (``mode`` and ``GRAPH_NUMBERS``), or None when it
    reported nothing.
    """
    if start is None or end is None:
        raise ValueError(f"forward pass {forward_index}: a pass of a point needs its start and its end")
    return {
        "wall_time": end - start,
        "basis": basis,
        "start": start,
        "end": end,
        "forward_index": forward_index,
        "scheduled": {key: scheduled[key] for key in PASS_COUNTERS},
        "graph": None if graph is None else {key: graph[key] for key in ("mode", *GRAPH_NUMBERS)},
    }


def prompt_evidence(prompts: Iterable[Sequence[int]]) -> dict[str, Any]:
    """The digest of the token ids that the requests of a point were admitted with, in slot order.

    Request ids and cache salts are not part of it: they isolate the cached blocks and are no input of the model.
    """
    requests = []
    for slot, tokens in enumerate(prompts):
        encoded = array("I", tokens)
        if sys.byteorder != "little":
            encoded.byteswap()
        requests.append({"slot": slot, "num_tokens": len(tokens), "sha256": contract.sha256_hex(encoded.tobytes())})
    text = json.dumps(requests, sort_keys=True, separators=(",", ":"))
    return {"sha256": contract.sha256_hex(text.encode()), "requests": len(requests)}


def _reduction(planned: int, count: int) -> tuple[str, list[int]]:
    """The estimate method of a point, and the indices of the passes it keeps of the ``count`` that ran."""
    if planned > 2 and count > 1:
        return contract.ESTIMATE_UPPER_MEDIAN, list(range(1, min(planned, count)))
    # The one pass of a prefill point, the one steady pass of a decode point, or an admission pass that nothing
    # followed. The counters of the last do not fit its point, so ``point_problem`` refuses it.
    return contract.ESTIMATE_SINGLE_SAMPLE, [count - 1]


def step_record(
    *,
    benchmark_id: int,
    dp_rank: int,
    passes: Sequence[Mapping[str, Any]],
    iterations: Sequence[tuple[int, float]] | None,
    planned_samples: int,
    prompts: Mapping[str, Any],
    preparation: Mapping[str, Any],
) -> dict[str, Any] | None:
    """The step record of one rank for one point, or None when no pass of the point ran.

    ``passes`` are what ``pass_record`` returned, in the order they ran. ``iterations`` holds the iteration index and
    the ``elapsed_ms`` of vLLM's iteration record for each of them, or is None on the host clock.
    ``planned_samples`` is how many passes the point was to run. A pass without a positive time raises ValueError.
    """
    if not passes:
        return None
    if iterations is not None and len(iterations) != len(passes):
        raise ValueError(f"benchmark_id={benchmark_id}: {len(iterations)} iteration records for {len(passes)} passes")
    times = {contract.METRIC_WALL_TIME: [entry["wall_time"] for entry in passes]}
    published = contract.METRIC_WALL_TIME
    if iterations is not None:
        published = contract.METRIC_GPU_TIME
        times[published] = [float(elapsed_ms) / 1000.0 for _index, elapsed_ms in iterations]
    for metric, values in times.items():
        for index, value in enumerate(values):
            if not _is_seconds(value):
                raise ValueError(f"benchmark_id={benchmark_id}: pass {index} has no positive {metric}: {value!r}")

    method, kept = _reduction(planned_samples, len(passes))
    estimates = {metric: contract.estimate_value(method, [values[i] for i in kept]) for metric, values in times.items()}
    counters = passes[kept[0]]["scheduled"]
    return {
        "counter_id": benchmark_id,
        "dp_rank": dp_rank,
        **estimates,
        "scheduled_requests": {key: counters[key] for key in contract.SCHEDULED_REQUEST_KEYS},
        "estimate": {
            "method": method,
            "sample_indices": kept,
            "spread": contract.estimate_spread([times[published][i] for i in kept], estimates[published]),
            "repeats": 0,
        },
        "samples": [
            {
                "index": index,
                **{metric: values[index] for metric, values in times.items()},
                "basis": entry["basis"],
                "start": entry["start"],
                "end": entry["end"],
                "graph": None if entry["graph"] is None else entry["graph"]["mode"],
            }
            for index, entry in enumerate(passes)
        ],
        VLLM_KEY: {
            "forward_index": [entry["forward_index"] for entry in passes],
            "iteration_index": None if iterations is None else [index for index, _elapsed_ms in iterations],
            "elapsed_ms": None if iterations is None else [float(elapsed_ms) for _index, elapsed_ms in iterations],
            "graphs": [
                None if entry["graph"] is None else {key: entry["graph"][key] for key in GRAPH_NUMBERS}
                for entry in passes
            ],
            "scheduled": [dict(entry["scheduled"]) for entry in passes],
            "prompts": {key: prompts[key] for key in PROMPT_KEYS},
            "preparation": {key: preparation[key] for key in PREPARATION_KEYS},
            "planned_samples": planned_samples,
        },
    }


# ---------------------------------------------------------------------------------------------------------------
# The row
# ---------------------------------------------------------------------------------------------------------------


def row_state(
    point: Mapping[str, Any], skip_reason: str | None, *, random_state: bool = False
) -> tuple[str, str | None]:
    """``state`` and ``state_method`` of the row of a point, from the stamp in its ``sample_reasons``.

    ``skip_reason`` is why the run computed no decode context at all. A decode point without a stamp needs it.
    ``random_state`` says that the recurrent state of the model was filled at random.
    """
    stamped = contract.stamped_state(point)
    if point["point_type"] == contract.PHASE_PREFILL:
        if stamped is None:
            return contract.STATE_NOT_APPLICABLE, None
        return stamped, METHOD_REAL_PREFIX if stamped == contract.STATE_REAL else METHOD_FAKE_PREFIX
    if stamped == contract.STATE_REAL:
        return stamped, METHOD_REAL_KV_RANDOM_STATE if random_state else METHOD_REAL_KV
    if stamped == contract.STATE_SYNTHETIC:
        return stamped, METHOD_FAKE_KV_RANDOM_STATE if random_state else METHOD_FAKE_FALLBACK
    if not skip_reason:
        raise ValueError(
            f"benchmark_id={point['benchmark_id']}: a decode point without a stamp needs the reason why the run "
            f"computed no decode context"
        )
    return contract.STATE_SYNTHETIC, f"{METHOD_SKIP_PREFIX}{skip_reason}"


def point_problem(point: Mapping[str, Any], record: Mapping[str, Any] | None) -> str | None:
    """Why the step of a point is not the planned one, as a reason word of the contract, or None when it is."""
    if record is None:
        return contract.REASON_NO_STEP_RECORD
    expected = contract.expected_scheduled_requests(point)
    measured = record["scheduled_requests"]
    for keys, reason in _COUNTER_PROBLEMS:
        if any(measured[key] != expected[key] for key in keys):
            return reason
    return None


# ---------------------------------------------------------------------------------------------------------------
# What a row must hold beyond the contract
# ---------------------------------------------------------------------------------------------------------------


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_seconds(value: Any) -> bool:
    """Whether the value is a measured time in the form of the contract: a finite float above zero."""
    return type(value) is float and math.isfinite(value) and value > 0


def _need(holds: bool, problem: str) -> None:
    if not holds:
        raise ValueError(problem)


def _need_keys(value: Any, keys: Sequence[str], name: str) -> None:
    _need(isinstance(value, dict) and set(value) == set(keys), f"{name} must have exactly the keys {', '.join(keys)}")


def _need_entries(value: Any, count: int, name: str) -> None:
    _need(isinstance(value, list) and len(value) == count, f"{name} must hold one entry for each of {count} samples")


def _check_block(block: Any, count: int, gpu_time: bool) -> None:
    """The form of the ``vllm`` block of a step record with ``count`` samples."""
    _need_keys(block, RECORD_KEYS, VLLM_KEY)
    for key in ("forward_index", "graphs", "scheduled"):
        _need_entries(block[key], count, f"{VLLM_KEY}.{key}")
    _need(all(map(_is_count, block["forward_index"])), f"{VLLM_KEY}.forward_index must hold counts")
    if gpu_time:
        for key in ("iteration_index", "elapsed_ms"):
            _need_entries(block[key], count, f"{VLLM_KEY}.{key}")
        _need(all(map(_is_count, block["iteration_index"])), f"{VLLM_KEY}.iteration_index must hold counts")
        _need(all(map(_is_seconds, block["elapsed_ms"])), f"{VLLM_KEY}.elapsed_ms must hold floats above zero")
    else:
        _need(
            block["iteration_index"] is None and block["elapsed_ms"] is None,
            "a run on the host clock holds no iteration record of vLLM",
        )
    for index, counters in enumerate(block["scheduled"]):
        name = f"{VLLM_KEY}.scheduled[{index}]"
        _need_keys(counters, PASS_COUNTERS, name)
        for key, value in counters.items():
            if key in PASS_VARIANCES:
                _need(type(value) is float and _is_number(value) and value >= 0, f"{name}.{key} must be a variance")
            else:
                _need(_is_count(value), f"{name}.{key} must be a count")
    for index, graph in enumerate(block["graphs"]):
        if graph is not None:
            name = f"{VLLM_KEY}.graphs[{index}]"
            _need_keys(graph, GRAPH_NUMBERS, name)
            _need(all(map(_is_count, graph.values())), f"{name} must hold counts")
    _need_keys(block["prompts"], PROMPT_KEYS, f"{VLLM_KEY}.prompts")
    digest = block["prompts"]["sha256"]
    _need(
        isinstance(digest, str) and len(digest) == 64 and set(digest) <= contract.LOWER_HEX_DIGITS,
        f"{VLLM_KEY}.prompts.sha256 must be a SHA-256",
    )
    _need_keys(block["preparation"], PREPARATION_KEYS, f"{VLLM_KEY}.preparation")
    _need(all(map(_is_count, block["preparation"].values())), f"{VLLM_KEY}.preparation must hold counts")


def _check_sample(index: int, sample: Any, block: Mapping[str, Any], gpu_time: bool) -> None:
    name = f"sample {index}"
    keys = ("wall_time", "basis", "start", "end", "graph", *(("gpu_time",) if gpu_time else ()))
    _need(isinstance(sample, dict) and all(key in sample for key in keys), f"{name} must have {', '.join(keys)}")
    basis = BASIS_SCHEDULE_TO_OUTPUT if index == 0 else BASIS_INTER_OUTPUT
    _need(sample["basis"] == basis, f"{name}: the basis must be {basis!r}, got {sample['basis']!r}")
    start, end, wall_time = sample["start"], sample["end"], sample["wall_time"]
    _need(
        _is_number(start)
        and _is_number(end)
        and _is_seconds(wall_time)
        and math.isclose(end - start, wall_time, rel_tol=0.0, abs_tol=1e-9),
        f"{name}: the wall time {wall_time!r} is not the time from {start!r} to {end!r}",
    )
    graph = block["graphs"][index]
    _need(
        (graph is None) == (sample["graph"] is None),
        f"{name}: the graph mode and the graph numbers must be there together",
    )
    if graph is not None:
        _need(
            graph["paddings"] == graph["padded_tokens"] - graph["unpadded_tokens"],
            f"{name}: the paddings are not the padded tokens less the unpadded ones: {graph}",
        )
    if not gpu_time:
        return
    seconds, elapsed_ms = sample["gpu_time"], block["elapsed_ms"][index]
    _need(
        _is_seconds(seconds) and math.isclose(elapsed_ms / 1000.0, seconds, rel_tol=1e-9, abs_tol=1e-12),
        f"{name}: the GPU time {seconds!r} s is not that of its iteration record, {elapsed_ms!r} ms",
    )
    # An interval between two outputs does not enclose its pass: the pass may have started before the first one.
    if basis == BASIS_SCHEDULE_TO_OUTPUT:
        _need(
            seconds <= wall_time + _GPU_OVER_HOST_SLACK_SECONDS,
            f"{name}: the GPU time {seconds!r} s exceeds the host interval that encloses the pass, {wall_time!r} s",
        )


def _check_decode_passes(samples: Sequence[Mapping[str, Any]], scheduled: Sequence[Mapping[str, Any]], at: int) -> None:
    """Hold every pass of a decode point to the pass at index ``at``, which ``point_problem`` holds to the point.

    The same requests run in every pass, one token further each time, and no other step runs between two passes.
    """
    counters = ("num_prefill_requests", "num_decode_requests", "sum_decode_kv_tokens")
    prefills, decodes, kv_tokens = (scheduled[at][key] for key in counters)
    for index, entry in enumerate(scheduled):
        found = tuple(entry[key] for key in counters)
        expected = (prefills, decodes, kv_tokens + (index - at) * decodes)
        _need(
            found == expected,
            f"sample {index} ran {', '.join(f'{key} {value}' for key, value in zip(counters, found, strict=True))}; "
            f"beside sample {at} it must be {', '.join(map(str, expected))}",
        )
        _need(
            index == 0 or samples[index]["start"] == samples[index - 1]["end"],
            f"sample {index} does not start where the sample before it ends",
        )


def _check_record(
    point: Mapping[str, Any], record: Any, *, position: int, gpu_time: bool, repeats: int, last: tuple[int, int]
) -> tuple[int, int]:
    """Hold the step record of one rank. ``last`` and the result are its last forward and iteration index."""
    metrics = (contract.METRIC_WALL_TIME, *((contract.METRIC_GPU_TIME,) if gpu_time else ()))
    keys = ("scheduled_requests", "estimate", "samples", VLLM_KEY, *metrics)
    _need(isinstance(record, dict) and all(key in record for key in keys), f"a step record must have {', '.join(keys)}")
    samples, block, estimate = record["samples"], record[VLLM_KEY], record["estimate"]
    _need(isinstance(samples, list) and bool(samples), "samples must hold at least one sample")
    _check_block(block, len(samples), gpu_time)

    decode = point["point_type"] == contract.PHASE_DECODE
    fewest, most = (2, 1 + repeats) if decode else (1, 1)
    planned = block["planned_samples"]
    _need(
        type(planned) is int and fewest <= planned <= most,
        f"planned_samples is {planned!r}, a {point['point_type']} point plans {fewest} to {most}",
    )
    _need(
        fewest <= len(samples) <= planned,
        f"holds {len(samples)} samples, the point planned {planned} and needs at least {fewest}",
    )

    for index, sample in enumerate(samples):
        _check_sample(index, sample, block, gpu_time)
    indices = [("forward", block["forward_index"], last[0])]
    if gpu_time:
        indices.append(("iteration", block["iteration_index"], last[1]))
    for name, values, before in indices:
        for index, value in enumerate(values):
            _need(value > before, f"sample {index}: the {name} index {value} does not rise from {before}")
            before = value

    method, kept = _reduction(planned, len(samples))
    _need(
        isinstance(estimate, dict)
        and (estimate.get("method"), estimate.get("sample_indices"), estimate.get("repeats")) == (method, kept, 0),
        f"the estimate must be the {method} of the samples {kept} without a repeat",
    )
    for metric in metrics:
        value = contract.estimate_value(method, [samples[index][metric] for index in kept])
        _need(
            record[metric] == value, f"{metric} is {record[metric]!r}, the {method} of the samples {kept} is {value!r}"
        )

    counters = {key: block["scheduled"][kept[0]][key] for key in contract.SCHEDULED_REQUEST_KEYS}
    _need(record["scheduled_requests"] == counters, f"scheduled_requests must be the counters of sample {kept[0]}")
    if decode:
        _check_decode_passes(samples, block["scheduled"], kept[0])
    requests = block["prompts"]["requests"]
    _need(
        type(requests) is int and requests == point["batch_size"],
        f"the prompts are those of {requests!r} requests, the point has {point['batch_size']}",
    )
    before = block["preparation"]["completed_points_before"]
    _need(before == position, f"completed_points_before is {before}, the row is number {position} of the run")
    return block["forward_index"][-1], block["iteration_index"][-1] if gpu_time else last[1]


class RowChecker:
    """Holds the rows of one run, one ``add`` for each in the order of the run.

    It keeps the last indices of every rank and the number of rows, so a sweep costs one check per row. A refused
    row leaves it as it was.
    """

    def __init__(self, *, ranks: int, gpu_time: bool, repeats: int) -> None:
        self._gpu_time = gpu_time
        self._repeats = repeats
        self._rows = 0
        self._last = [(-1, -1)] * ranks

    def add(self, measurement: Mapping[str, Any]) -> None:
        """Hold one row, ``{"point", "rank_fpms", ...}``. A problem raises ValueError with the point and the rank."""
        point, records = measurement["point"], measurement["rank_fpms"]
        place = f"benchmark_id={point['benchmark_id']}"
        ranks = range(len(self._last))
        if not isinstance(records, dict) or set(records) != set(ranks):
            raise ValueError(f"{place}: must hold one step record for each of the {len(ranks)} ranks")
        last = []
        for rank in ranks:
            try:
                last.append(
                    _check_record(
                        point,
                        records[rank],
                        position=self._rows,
                        gpu_time=self._gpu_time,
                        repeats=self._repeats,
                        last=self._last[rank],
                    )
                )
            except ValueError as error:
                raise ValueError(f"{place}, rank {rank}: {error}") from None
        self._last = last
        self._rows += 1


def check_rows(measurements: Iterable[Mapping[str, Any]], *, ranks: int, gpu_time: bool, repeats: int) -> None:
    """Hold all rows of a run, in its order. ``repeats`` is how many steady passes a repeated decode point plans."""
    checker = RowChecker(ranks=ranks, gpu_time=gpu_time, repeats=repeats)
    for measurement in measurements:
        checker.add(measurement)


def measurements_of(rank_results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The rows of a run from the results of all its ranks, given in rank order: each row with every rank's record."""
    rows = []
    for position, entries in enumerate(zip(*(payload["results"] for payload in rank_results), strict=True)):
        first = {key: entries[0][key] for key in ("point", "state", "state_method")}
        for rank, entry in enumerate(entries):
            if {key: entry[key] for key in first} != first:
                raise ValueError(f"results[{position}]: rank {rank} holds another point or state than rank 0")
        rows.append({**first, "rank_fpms": {rank: entry["fpms"][0] for rank, entry in enumerate(entries)}})
    return rows
