# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The status rule, the point checks, the decode sample and the merged file are re-implemented from
# ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/
# instrumented_scheduler.py, benchmark_points.py and worker_factory.py and components/src/dynamo/common/
# forward_pass_metrics.py at b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""Build and write the result files of AISim's SGLang self-benchmark.

This module runs inside the SGLang pod, where AISim is not installed: standard library only. It imports the
contract module ``selfbench_contract`` and the builder that every backend shares, ``selfbench_artifact``,
when it is loaded and SGLang's rules ``sglbench_rules`` at the first call that needs them (``sglbench_rules``
reads the two decode constants of this module when it is loaded), by their bare names in the pod and as
modules of this package on the collector host. Points, samples and results are plain dicts, lists, ints,
floats and strings.

Files
    One rank file per attention-DP rank and one merged file, each a result of the schema
    ``selfbench_contract.RESULT_SCHEMA`` at version ``selfbench_contract.RESULT_SCHEMA_VERSION``. The names
    come from ``selfbench_contract.result_paths``: rank 0 writes ``run.output_path`` of the request, rank
    ``r`` the same name with ``_dp<r>`` before the suffix, and the merged file the name of the first rank
    file with ``_merged`` before the suffix. What a result holds, key by key, is decided by
    ``selfbench_contract.validate_result`` with SGLang's rules (``sglbench_rules.RULES``): every rank result
    built here is held to it before it is returned, a rank set to ``validate_rank_set`` and a merged file to
    ``validate_merged`` before anything is written. The gate of the pod runs the same checks on the files
    (``selfbench_contract.check_results``).

    A rank file holds, for every measured point, the step record of its own rank. The merged file holds the
    step records of every rank and ``files[]``, the name, the SHA-256 and the size of each rank file as it is
    written.

Statuses
    ``complete``  every point of the grid was measured.
    ``partial``   the time budget ended the run between two points, once the grid existed. The stop reason is
                  ``timeout`` and the points measured so far are kept.
    ``failed``    the run ended on a failure: of a point, of a check, or outside any point. ``error`` holds
                  the reason word, a detail and, for a refusal by the engine, the engine's text. The stop
                  reason is ``signal`` for the reason ``stopped`` and null for every other reason. The points
                  measured before the failure are kept. A failed run has no merged file.

    The forms that are not complete are still written, because a failure is a recorded observation (which
    point, which reason) and never a silently dropped point. A failed point is named in ``error.detail``
    (``benchmark_id=<id>``) and recorded whole in a ``diagnostics[]`` entry of the kind
    ``DIAGNOSTIC_FAILED_POINT``; this producer never writes a skipped point.

    A result that failed before the engine was built has no ``engine`` block, and one that failed before the
    grid existed has no ``grid`` block. ``protocol`` is written whenever the caller hands it over.

Numbers
    - A point carries batch TOTALS: ``total_prefill_tokens`` is the new tokens summed over the requests of the
      batch; ``total_kv_read_tokens`` is the cached tokens (prefill) or the past tokens read (decode) summed
      the same way.
    - A step record holds every raw sample of the point for its rank (``samples[]``: the time, and the two
      stamps it is the difference of) and how they were reduced (``estimate``). ``wall_time`` is the value of
      the reduction: seconds on the monotonic clock of the scheduler process, one of the samples, unchanged.
      Nothing here rounds a time or does arithmetic on it apart from the sum ``run.measured_seconds``.
    - ``scheduled_requests`` is the record the caller observed for the measured batch. It must equal the
      counters the point gives (``selfbench_contract.expected_scheduled_requests``); the caller compares the
      two before it builds the step record and fails the point when they differ.

Checked against
    - AISim: ``collector/fpm_forward/runtime/selfbench_contract.py`` (``validate_result``,
      ``validate_rank_set``, ``validate_merged``, ``check_results``, ``result_paths``, ``file_entry``,
      ``expected_scheduled_requests``, ``stamped_state``) and ``collector/fpm_forward/runtime/sglbench_rules.py``
      (``RULES``, ``step_numbers``, ``step_estimate``).
    - SGLang v0.5.22 (baa9befa381511cd4d56f83980951e5a45fffc6d) and
      v0.5.23 (297e54fd105e974cdf401e5b4d20253a22c16f90) (``sgl-project/sglang``, Apache-2.0):
      ``python/sglang/srt/managers/scheduler.py``, ``Scheduler.run_batch`` (sets ``batch.launch_ts`` from
      ``time.monotonic()``, the clock and unit of ``wall_time``) and ``Scheduler.process_batch_result`` with
      ``GenerationBatchResult.copy_done`` in ``python/sglang/srt/managers/utils.py`` (the end of a timed step).
    - Dynamo's vLLM self-benchmark, in the files and at the revision the header of this file names: the three
      statuses, the point rules, the stamps of a point and the reduction of a decode point.

No upstream function or block of source is copied. What follows SGLang and Dynamo is named in the header of this
file and recorded in THIRD_PARTY_NOTICES.md. For this module that is Dynamo alone; SGLang is named in comments and
docstrings only.
"""

from __future__ import annotations

import copy
import itertools
import math
import statistics
from typing import Any

try:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_contract as contract
except ModuleNotFoundError as error:
    # On the host this file is a module of a package. Only the sibling that is not found by its bare name leads
    # here; an import that fails inside it is raised as it is.
    if not __package__ or error.name != "selfbench_contract":
        raise
    from . import selfbench_contract as contract

if __package__:
    # On the collector host this file is a module of a package, and so are the modules beside it.
    from . import selfbench_artifact as core_artifact
else:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_artifact as core_artifact

# ---------------------------------------------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------------------------------------------

STATUS_COMPLETE = contract.STATUS_COMPLETE
STATUS_PARTIAL = contract.STATUS_PARTIAL
STATUS_FAILED = contract.STATUS_FAILED
STOP_REASON_TIMEOUT = contract.STOP_REASON_TIMEOUT
STOP_REASON_SIGNAL = contract.STOP_REASON_SIGNAL

PREFILL = contract.PHASE_PREFILL
DECODE = contract.PHASE_DECODE

# A decode run asks for seven output tokens. SGLang then forms extend batches for the prompts (one, when the
# requests fit one extend batch), which yield the first token, and six decode batches (one token each). The
# engine probe recorded that sequence: benchmarks/evidence/collector/sglbench-engine-probe-20261113 (check_4),
# 20 cases of 2 and of 8 requests, each one extend batch and then six decode batches. The six decode step
# times are the raw sample; a step time is the interval from the previous batch's output to this batch's
# output on the scheduler's clock.
DECODE_RAW_STEPS = 6

# Deviation note (collector rule "measure what serving runs", layer_permissions.md "Deviations are notes").
# What differs: the decode sample is the upper median of decode steps 3 to 5 of the six (zero-based indices
#   2, 3, 4), with step 4 reading exactly the point's context. Dynamo's vLLM producer keeps the second step of
#   a decode point, the step after the one that admits the requests. With its KV warm-up on, on real-KV
#   points and on fake-injected points whose total KV is at or above a threshold, it runs up to three such
#   steps (its default count) and keeps their upper median (instrumented_scheduler.py at the revision in the
#   header of this file, _bench_step_decode and _bench_save_current_point). A serving decode step is any step.
# Why: in the engine probe decode steps 1, 2 and 6 were not steady in part of the cases; the figures follow
#   under "Direction of the error". Overlap scheduling was on in every probe run (enable_overlap in the
#   recorder headers) and no run had it off, so the probe does not show whether it is the cause. AISim's
#   existing SGLang producer measures decode step 4 and names a full overlap pipeline as its reason
#   (sglang_native_fpm.py, DECODE_LEAD).
# Direction of the error: the dropped steps are not steady in either direction, so keeping them would bias the
#   sample by an amount and a sign that depend on the model. Figures of the engine probe (check_4: SGLang
#   v0.5.22 and v0.5.23, page sizes 1 and 64, decode runs of 2 and of 8 requests at context 1024; Qwen3-8B,
#   12 cases, 4 of them at TP 2, and Qwen3-0.6B, 8 cases at TP 1; per step the median over the repeats,
#   compared with step 5, the last kept step; "the sample" is the median over the repeats of the upper
#   median of steps 3 to 5; the ends of every range are rounded outward):
#   - step 1 was 6.1 to 10.6 percent shorter in 10 of the 12 8B cases and within 0.2 percent in the other two;
#     it was 30 to 71 percent LONGER in all 8 0.6B cases;
#   - step 2 was within 0.5 percent on the 8B model and 9 to 19 percent shorter in 6 of the 8 0.6B cases;
#   - step 6 was within 0.3 percent on the 8B model and 3.0 and 24.7 percent shorter in 2 of the 8 0.6B cases.
#     In the decode runs of 384 requests on the 0.6B model (check_9: page size 64, 5 runs at each tag) the
#     last of the five recorded intervals between decode outputs was 1.8 to 2.6 ms against 17.1 to 20.2 ms
#     for the four before it.
#   The kept steps are not always steady either. On the 8B model steps 3 and 4 were within 0.5 percent of
#   step 5 and the sample within 0.3 percent. On the 0.6B model kept step 3 was 6 to 15 percent shorter in 6
#   of the 8 cases. The upper median of three absorbs one short step: in 4 of those 6 cases the sample was
#   within 0.5 percent of step 5, as it was in the 2 cases without a short step 3. In the other 2 of the 6
#   step 4 was short as well and the sample was low: 2.1 percent low in one and 6.9 percent low in the other
#   (v0.5.22, page size 64, batch 2: steps 2.015, 1.401, 1.419, 1.442, 1.549 and 1.551 ms, sample 1.442 ms).
#   In no case was the sample more than 0.3 percent high.
# Where it is recorded: ``protocol.decode`` of every result of a run with a decode phase (the six raw steps,
#   the kept indices and the reduction), and every decode step record: its ``samples[]`` are the six raw step
#   times in order, and its ``estimate`` names the kept indices and the method. build_fpm writes both from
#   the six times it is given and refuses another number of them. sglbench_rules.py reads the two constants
#   here for the numbers of a decode step (``STEP_NUMBERS``), and the contract validator holds the protocol
#   block and every step record of a result to those numbers, whatever the status of the result: in
#   build_rank_artifact, for the result it builds, and in build_merged_artifact and write_artifacts, for
#   every rank result and the merged file. atomic_write_json does not look at step records.
# How to retire: if a later SGLang release makes all six steps steady, widen the kept indices here.
DECODE_KEPT_STEP_INDICES = (2, 3, 4)

# Markers a point carries in "sample_reasons" to say how its cached state was produced. The contract knows four
# (selfbench_contract.STATE_STAMPS) and ties each to one state of a row. This producer only ever uses real
# state, so it emits the two real ones and refuses the two synthetic ones.
STAMP_PREFILL_REAL_SEED = contract.REAL_STATE_STAMPS[PREFILL]  # cached prefill: a real seed request computed it
STAMP_DECODE_REAL_KV = contract.REAL_STATE_STAMPS[DECODE]  # decode: a real seed request computed the context
REGIME_STAMPS = frozenset(contract.STATE_STAMPS)

# How the real state of a point came to exist, as ``state_method`` of its row and as the ``method`` of
# ``protocol.state``: a seed request ran before the point and the radix cache of the engine kept what it
# computed.
STATE_METHOD = "radix_cache_seed"

# What the time of one sample is the difference of, as ``basis`` of the sample and of the protocol block.
# Prefill: the one extend batch of the measured shot, from Scheduler.run_batch (batch.launch_ts) to the batch
# result being on the host. Decode: one decode step, from the output of the batch before it to its own output.
SAMPLE_BASIS = {PREFILL: "extend_batch_launch_to_output", DECODE: "decode_step_output_to_output"}

PRODUCER_NAME = "aisim_sglbench"
# The version of the producer block: it changes when what this producer writes into a result changes.
PRODUCER_VERSION = 2
# The backend's name: ``target.backend`` of a request this producer serves and ``engine.name`` of its
# result. sglbench_rules.py takes it from here; that module cannot be read while this one is loaded.
BACKEND = "sglang"
# The ``producer`` block of every result of this producer.
PRODUCER = {"name": PRODUCER_NAME, "version": PRODUCER_VERSION, "backend": BACKEND, "variant": None}

# The kind of the diagnostics[] entry that records the point a run failed on: ``{"kind", "point"}``.
DIAGNOSTIC_FAILED_POINT = "failed_point"

_FAILURE_KEYS = ("point", "reason", "detail", "engine_message")
_SAMPLE_INPUT_KEYS = ("wall_time", "start", "end")
_MEASUREMENT_KEYS = ("point", "state", "state_method", "rank_fpms")
# The keys of a step record this module owns, and one it never writes: this producer measures no GPU time,
# and the contract ties ``gpu_time`` to the timing status of a run. ``power`` is the power block of the record
# (selfbench_contract.py ``POWER_KEYS``), which ``build_fpm`` takes by its own argument: a run whose request
# asks for a power window writes one into every step record, and no other run writes any. A caller may not
# supply any of them among the evidence keys.
_FPM_CORE_KEYS = ("counter_id", "dp_rank", "wall_time", "scheduled_requests", "estimate", "samples")
_FPM_REFUSED_KEYS = ("gpu_time",)
_FPM_REFUSED_EXTRA_KEYS = (*_FPM_REFUSED_KEYS, "power")


def _rules() -> Any:
    """The module of SGLang's rules, imported at the first call (see the module docstring for why not before)."""
    try:
        import sglbench_rules
    except ModuleNotFoundError as error:
        if not __package__ or error.name != "sglbench_rules":
            raise
        from . import sglbench_rules
    return sglbench_rules


# ---------------------------------------------------------------------------------------------------------------
# Input checks. Nothing here repairs or coerces: a wrong input is a producer bug and raises.
# ---------------------------------------------------------------------------------------------------------------


def _require_int(value: Any, name: str, *, minimum: int) -> int:
    if type(value) is not int:  # rejects bool, float and numeric strings
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


_require_json = core_artifact.require_json
_require_mapping = core_artifact.require_mapping
_require_sequence = core_artifact.require_sequence
validate_point = core_artifact.validate_point


def _require_wall_time(value: Any, name: str) -> float:
    """A measured step time: a float (not int, not bool), finite and above zero."""
    if type(value) is not float:
        raise TypeError(f"{name} must be a float in seconds, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return value


def _require_stamp(value: Any, name: str) -> float | None:
    """A reading of the scheduler's clock, or None where the caller has none."""
    if value is None:
        return None
    if type(value) is not float:
        raise TypeError(f"{name} must be a float in seconds or None, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


# ---------------------------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------
# Per-point pieces
# ---------------------------------------------------------------------------------------------------------------


def scheduled_requests(point: dict[str, Any]) -> dict[str, int]:
    """The five counters one forward pass of ``point`` must show, derived from the point's own totals.

    The values of ``selfbench_contract.expected_scheduled_requests`` for a point that passed
    ``validate_point``. Whether the engine ran the planned shape is decided in the pod: the caller compares
    the counters the engine observed for the measured batch with these values, fails the point when they
    differ, and hands the observed record to ``build_fpm``, which holds it to these values once more.
    """
    validate_point(point)
    return contract.expected_scheduled_requests(point)


def point_state(point: dict[str, Any]) -> tuple[str, str | None]:
    """The state of a point's row and how that state came to exist: ``(state, state_method)``.

    - decode: ``real``, and the point must carry the stamp ``kvwarm_real_kv``;
    - prefill with cached tokens: ``real``, and the point must carry ``prefill_real_seed``;
    - prefill with no cached tokens: ``not_applicable`` with no method, and the point must carry no stamp.

    The stamps found in ``sample_reasons`` must be exactly the one that belongs to the point, out of all four
    the contract knows. A synthetic stamp, and a stamp beside the right one, is therefore refused. Other
    reasons, such as ``explicit`` for a manifest point, are free.
    """
    validate_point(point)
    found = set(point["sample_reasons"]) & REGIME_STAMPS
    if point["point_type"] == DECODE:
        state, expected = contract.STATE_REAL, {STAMP_DECODE_REAL_KV}
    elif point["total_kv_read_tokens"] > 0:
        state, expected = contract.STATE_REAL, {STAMP_PREFILL_REAL_SEED}
    else:
        state, expected = contract.STATE_NOT_APPLICABLE, set()
    if found != expected:
        raise ValueError(
            f"benchmark_id={point['benchmark_id']}: the state {state!r} needs the stamps {sorted(expected)} in "
            f"sample_reasons, found {sorted(found)}"
        )
    return state, (None if state == contract.STATE_NOT_APPLICABLE else STATE_METHOD)


def decode_wall_time(raw_step_seconds: Any) -> float:
    """Reduce the six decode step times of one run to the point's sample.

    Returns the upper median of the kept steps (see the deviation note at DECODE_KEPT_STEP_INDICES): with
    three kept values that is the middle one. The result is one of the inputs, unchanged; no arithmetic is
    done on it. It is the value ``sglbench_rules.step_estimate`` gives for the same six times, which is what
    ``build_fpm`` writes as ``wall_time`` beside the six samples.
    """
    steps = _require_sequence(raw_step_seconds, "raw_step_seconds")
    if len(steps) != DECODE_RAW_STEPS:
        raise ValueError(f"a decode run has exactly {DECODE_RAW_STEPS} decode steps, got {len(steps)}")
    for index, value in enumerate(steps):
        _require_wall_time(value, f"raw_step_seconds[{index}]")
    kept = sorted(steps[index] for index in DECODE_KEPT_STEP_INDICES)
    return kept[len(kept) // 2]


def build_fpm(
    point: dict[str, Any],
    dp_rank: int,
    samples: Any,
    *,
    scheduled_requests: dict[str, int],
    extra: dict[str, Any] | None = None,
    power: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One step record: what one rank ran for one point, every raw sample of it, and the value kept.

    samples
        The raw samples of the point on this rank in the order they were taken, each a dict with exactly the
        keys ``wall_time`` (seconds, a float above zero), ``start`` and ``end`` (the two readings of the
        scheduler's monotonic clock the time is the difference of, each a float or None). One sample for a
        prefill point: from ``batch.launch_ts`` (set in ``Scheduler.run_batch``,
        python/sglang/srt/managers/scheduler.py) to the batch result being on the host. Six for a decode
        point, one per decode step: from the output of the batch before the step to the output of the step.
        Another number of samples than the phase records raises ValueError
        (``sglbench_rules.step_estimate``).
    scheduled_requests
        The counters the caller observed for the measured batch (prefill: the measured extend batch; decode:
        the middle kept batch). They must equal the counters the point gives.
    extra
        Evidence keys, for example ``worker_id``. It may not replace a key built here, may not be ``gpu_time``
        or ``power``, and must be JSON data without NaN or infinity, with a str for every dict key at every
        depth: a value that cannot be written, or a key that json would have to turn into text, raises here,
        at the point that produced it. A tuple is accepted and is written as a list.
    power
        The power block of the record (``power_window`` or ``unavailable_power``), for a run whose request
        asks for a power window; None for every other run. The contract validator holds its keys when the
        result is built.

    The record holds ``samples[]`` (index, time, basis, start, end; ``graph`` is null: the recorder does not
    say which captured graph ran a batch) and ``estimate``: the method, the indices of the kept samples, their
    spread and ``repeats`` 0, because a point is never measured again for a spread. ``wall_time`` is the
    value of the estimate, one of the samples, unchanged. AISim multiplies by 1000 itself when it publishes,
    so no time is scaled or rounded here.
    """
    validate_point(point)
    _require_int(dp_rank, "dp_rank", minimum=0)
    label = f"benchmark_id={point['benchmark_id']} rank={dp_rank}"
    phase = point["point_type"]
    records = []
    for index, sample in enumerate(_require_sequence(samples, f"{label}: samples")):
        name = f"{label}: samples[{index}]"
        if set(_require_mapping(sample, name)) != set(_SAMPLE_INPUT_KEYS):
            raise ValueError(f"{name} must have exactly the keys {list(_SAMPLE_INPUT_KEYS)}, got {sorted(sample)}")
        wall_time = _require_wall_time(sample["wall_time"], f"{name}['wall_time']")
        start = _require_stamp(sample["start"], f"{name}['start']")
        end = _require_stamp(sample["end"], f"{name}['end']")
        if start is not None and end is not None and end < start:
            raise ValueError(f"{name}: the end {end!r} is before the start {start!r}")
        records.append(
            {
                "index": index,
                "wall_time": wall_time,
                "basis": SAMPLE_BASIS[phase],
                "start": start,
                "end": end,
                "graph": None,
            }
        )
    try:
        estimate = _rules().step_estimate(phase, [record["wall_time"] for record in records])
    except ValueError as error:
        raise ValueError(f"{label}: {error}") from error
    expected = contract.expected_scheduled_requests(point)
    observed = _require_mapping(scheduled_requests, f"{label}: scheduled_requests")
    if observed != expected or any(type(value) is not int for value in observed.values()):
        raise ValueError(f"{label}: scheduled_requests do not match the point: {observed!r}, expected {expected!r}")
    fpm: dict[str, Any] = {
        "counter_id": point["benchmark_id"],  # the validator requires counter_id == benchmark_id
        "dp_rank": dp_rank,
        "wall_time": estimate["value"],
        "scheduled_requests": dict(expected),
        "estimate": {
            "method": estimate["method"],
            "sample_indices": list(estimate["sample_indices"]),
            "spread": estimate["spread"],
            "repeats": 0,
        },
        "samples": records,
    }
    if extra is not None:
        refused = [key for key in _require_mapping(extra, "extra") if key in fpm or key in _FPM_REFUSED_EXTRA_KEYS]
        if refused:
            raise ValueError(f"extra may not contain the fpm keys {refused}")
        _require_json(extra, "extra")
        fpm.update(copy.deepcopy(extra))
    if power is not None:
        _require_json(_require_mapping(power, "power"), "power")
        fpm["power"] = copy.deepcopy(power)
    return fpm


# What a window must hold of the decode steps before its latency is compared, and how far the median of the
# last steps may lie from the median of the first ones: the numbers of the host's gate on the same steps
# (collector/fpm_forward/native_artifact.py ``_decode_latency_gate``, with the constants of
# ``aisim.fpm_contract``, which the pod cannot import).
POWER_GATE_MIN_STEPS = 10
POWER_GATE_EDGE_STEPS = 5
POWER_GATE_MAX_DRIFT = 0.1
# The scheduler processes of a run that measures power: two, one for each of the two GPUs
# (sglbench_rules.py, the note on power).
POWER_SCHEDULER_PROCESSES = 2


def unavailable_power(reason: str) -> dict[str, Any]:
    """The power block of a point whose window was not measured, with the word for the cause."""
    return {
        "status": contract.POWER_UNAVAILABLE,
        "unavailable_reason": reason,
        "gpu_energy": [],
        "window_s": None,
        "window_iterations": None,
        "kv_drift_tokens": None,
        "step_wall_times_s": None,
    }


def _window_steps(lines: list[dict], first: int, last: int) -> list[dict]:
    return [line for line in lines if first <= line["forward_iter"] <= last]


def _counter_values(event: dict) -> dict[str, Any]:
    """The energy counter of every GPU of a boundary line, by GPU; empty when a GPU is named twice."""
    gpus = event.get("gpus", [])
    values = {entry["gpu_uuid"]: entry["energy_mj"] for entry in gpus}
    return values if len(values) == len(gpus) else {}


def power_window(
    point: dict[str, Any],
    events: list[dict],
    headers: dict[str, dict],
    batches: dict[str, list[dict]],
    leader: str,
    run: str,
    *,
    minimum_seconds: float,
    decode_outputs: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The power block of one point from the two boundary lines of its window, and what was seen beside it.

    ``events`` are the power lines of the leader log (sglbench_recorder.py: an ``open`` and a ``close`` line,
    each with the energy counter of every GPU and the readings of the leader's clock before and after the
    counters were read), ``headers`` and ``batches`` the header and the batch lines of every scheduler process
    by log name, ``leader`` the name of the leader log and ``run`` the tag every request id of the window
    starts with. ``minimum_seconds`` is the length the request asks for: the time from the end of the opening
    read to the start of the closing read must be at least that long. ``decode_outputs`` is the number of
    output tokens of the one call of a decode window.

    The two boundaries are held against the batch log of every scheduler process, and only differences of
    readings of one process's clock are used. The window counts when every process ran the same steps on the
    requests of the window alone, each step is the step of the point (the same batch, for a prefill point the
    same new tokens and no cached token), every step was copied to the host, and for a decode point the
    latency holds on every process by the gate the host applies to the leader's steps. Anything else gives a
    block that says unavailable with a word for the cause; the point keeps its latency.

    Returns the block and a mapping of diagnostics, empty for an unavailable block: the time of the window
    in which no batch ran on the leader (``idle_s``, and as a share of the window), the run tag and the step
    times of every scheduler process.
    """
    events = [event for event in events if event.get("run") == run]
    if any(event.get("error") for event in events):
        return unavailable_power("nvml_error"), {}
    if [event.get("event") for event in events] != ["open", "close"]:
        return unavailable_power("window_short"), {}
    opened, closed = events
    first, last = opened["forward_iter"], closed["forward_iter"]
    window = closed["t0"] - opened["t0"]
    boundaries = (opened["t0"], opened["t1"], closed["t0"], closed["t1"])
    if not all(math.isfinite(stamp) for stamp in boundaries) or tuple(sorted(boundaries)) != boundaries:
        return unavailable_power("latency_evidence_invalid"), {}
    if closed["t0"] - opened["t1"] < minimum_seconds or first >= last:
        return unavailable_power("window_short"), {}
    processes = list(range(POWER_SCHEDULER_PROCESSES))
    if sorted(header["ranks"]["attn_tp_rank"] for header in headers.values()) != processes:
        return unavailable_power("rank_steps_mismatch"), {}
    uuids = [header.get("gpu_uuid") for header in headers.values()]
    before, after = _counter_values(opened), _counter_values(closed)
    if (
        len(uuids) != POWER_SCHEDULER_PROCESSES
        or any(not isinstance(uuid, str) or not uuid for uuid in uuids)
        or len(set(uuids)) != len(uuids)
        or before.keys() != after.keys()
        or before.keys() != set(uuids)
    ):
        return unavailable_power("gpu_mapping_unavailable"), {}
    energy = []
    for uuid, start in before.items():
        end = after[uuid]
        if type(start) is not int or type(end) is not int or start < 0 or end == start:
            return unavailable_power("nvml_error"), {}
        if end < start:
            return unavailable_power("counter_reset"), {}
        energy.append({"gpu_uuid": uuid, "energy_wms": end - start})

    decode = point["point_type"] == contract.PHASE_DECODE
    lead = _window_steps(batches[leader], first, last)
    if [line["forward_iter"] for line in lead] != list(range(first, last + 1)):
        return unavailable_power("rank_steps_mismatch"), {}
    if opened["t0"] < lead[0]["out_ts"] or closed["t0"] < lead[-1]["out_ts"]:
        return unavailable_power("latency_evidence_invalid"), {}
    batch_size = point["batch_size"]
    expected_ids = [line["rids"] for line in lead]
    expected_mode = "DECODE" if decode else "EXTEND"
    if decode:
        # The engine call was held to its output length and to no retraction. One call gives the context
        # at which the consecutive steps of the window start.
        decodes = [line for line in batches[leader] if line["mode"] == "DECODE"]
        indices = {line["forward_iter"]: index for index, line in enumerate(decodes)}
        if (
            decode_outputs is None
            or len(decodes) != decode_outputs - 1
            or first not in indices
            or abs(indices[first] - 3) > 8
            or any(ids != expected_ids[0] for ids in expected_ids)
        ):
            return unavailable_power("shape_changed"), {}

    rank_times = {}
    for name in headers:
        lines = _window_steps(batches[name], first, last)
        if [(line["forward_iter"], line["rids"]) for line in lines] != list(
            zip(range(first, last + 1), expected_ids, strict=True)
        ):
            return unavailable_power("rank_steps_mismatch"), {}
        if any(
            line["mode"] != expected_mode
            or len(line["rids"]) != batch_size
            or len(set(line["rids"])) != batch_size
            or not all(rid.startswith(run + "-") for rid in line["rids"])
            for line in lines
        ):
            return unavailable_power("shape_changed"), {}
        if not decode:
            fresh = point["total_prefill_tokens"]
            if any(line["prefix_lens"] != [0] * batch_size for line in lines):
                return unavailable_power("prefill_cache_mismatch"), {}
            if any(
                line["extend_num_tokens"] != fresh or line["extend_lens"] != [fresh // batch_size] * batch_size
                for line in lines
            ):
                return unavailable_power("shape_changed"), {}
        times = [new["out_ts"] - old["out_ts"] for old, new in itertools.pairwise(lines)]
        if not all(line["copy_done"] for line in lines) or any(not math.isfinite(time) or time <= 0 for time in times):
            return unavailable_power("latency_evidence_invalid"), {}
        if decode:
            # The host applies this gate to the steps of the block, which are the leader's. It is applied
            # here to every process, whose clocks the block cannot hold.
            if len(times) < POWER_GATE_MIN_STEPS:
                return unavailable_power("latency_evidence_insufficient"), {}
            initial = statistics.median(times[:POWER_GATE_EDGE_STEPS])
            final = statistics.median(times[-POWER_GATE_EDGE_STEPS:])
            drift, bound = abs(final - initial), POWER_GATE_MAX_DRIFT * initial
            if drift > bound and not math.isclose(drift, bound, rel_tol=1e-9):
                return unavailable_power("latency_drift"), {}
        rank_times[name] = times

    idle = sum(
        max(0, min(new["launch_ts"], closed["t0"]) - max(old["out_ts"], opened["t0"]))
        for old, new in itertools.pairwise(lead)
    )
    block = {
        "status": contract.POWER_MEASURED,
        "unavailable_reason": None,
        "gpu_energy": energy,
        "window_s": window,
        "window_iterations": last - first,
        "kv_drift_tokens": batch_size * (last - first) if decode else 0,
        "step_wall_times_s": rank_times[leader],
    }
    return block, {
        "idle_s": idle,
        "idle_fraction": idle / window,
        "run": run,
        "step_wall_times_by_scheduler": rank_times,
    }


def _check_fpm(point: dict[str, Any], dp_rank: int, fpm: Any) -> None:
    """Raise unless ``fpm`` is a step record of ``point`` on ``dp_rank``.

    The identity of the record is held here, so that a refusal names the point and the rank. Its samples and
    its estimate are held by the contract validator when the result is built (``build_rank_artifact``).
    """
    label = f"benchmark_id={point['benchmark_id']} rank={dp_rank}"
    if not isinstance(fpm, dict):
        raise TypeError(f"{label}: fpm must be a dict, got {type(fpm).__name__}")
    missing = [key for key in _FPM_CORE_KEYS if key not in fpm]
    if missing:
        raise ValueError(f"{label}: fpm lacks {missing}")
    if type(fpm["counter_id"]) is not int or fpm["counter_id"] != point["benchmark_id"]:
        raise ValueError(f"{label}: fpm counter_id is {fpm['counter_id']!r}")
    if type(fpm["dp_rank"]) is not int or fpm["dp_rank"] != dp_rank:
        raise ValueError(f"{label}: fpm dp_rank is {fpm['dp_rank']!r}")
    _require_wall_time(fpm["wall_time"], f"{label}: fpm wall_time")
    if fpm["scheduled_requests"] != contract.expected_scheduled_requests(point):
        raise ValueError(f"{label}: fpm scheduled_requests do not match the point: {fpm['scheduled_requests']!r}")
    refused = [key for key in _FPM_REFUSED_KEYS if key in fpm]
    if refused:
        raise ValueError(f"{label}: fpm may not contain {refused}")


def build_measurement(point: dict[str, Any], rank_fpms: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """One completed point: the point, its state, and one step record per attention-DP rank (``{rank: fpm}``)."""
    state, method = point_state(point)  # validates the point as well
    if not isinstance(rank_fpms, dict):
        raise TypeError(f"rank_fpms must be a dict of rank to fpm, got {type(rank_fpms).__name__}")
    if not rank_fpms:
        raise ValueError(f"benchmark_id={point['benchmark_id']}: rank_fpms is empty")
    for rank, fpm in rank_fpms.items():
        _require_int(rank, "rank_fpms key", minimum=0)
        _check_fpm(point, rank, fpm)
    return {
        "point": copy.deepcopy(point),
        "state": state,
        "state_method": method,
        "rank_fpms": {rank: copy.deepcopy(rank_fpms[rank]) for rank in sorted(rank_fpms)},
    }


def _check_measurement(measurement: Any, *, position: int, ranks: int) -> None:
    """Re-check one measurement at the build of a result: the dicts are plain data and may have been hand-made."""
    label = f"measurements[{position}]"
    if not isinstance(measurement, dict):
        raise TypeError(f"{label} must be a dict from build_measurement, got {type(measurement).__name__}")
    missing = [key for key in _MEASUREMENT_KEYS if key not in measurement]
    if missing:
        raise ValueError(f"{label} lacks {missing}")
    point = measurement["point"]
    state, method = point_state(point)
    if (measurement["state"], measurement["state_method"]) != (state, method):
        raise ValueError(
            f"{label}: state and state_method are {measurement['state']!r} and {measurement['state_method']!r}, "
            f"the point says {state!r} and {method!r}"
        )
    # Execution order is id order, and ids start at 1: a run never leaves a point out before the one it is at.
    if point["benchmark_id"] != position + 1:
        raise ValueError(f"{label}: benchmark_id is {point['benchmark_id']}, expected {position + 1}")
    rank_fpms = measurement["rank_fpms"]
    if not isinstance(rank_fpms, dict):
        raise TypeError(f"{label}: rank_fpms must be a dict, got {type(rank_fpms).__name__}")
    for rank in rank_fpms:
        _require_int(rank, f"{label}: rank_fpms key", minimum=0)
    # One step record per rank of the run, no more and no fewer: the merged file holds every rank's record.
    if set(rank_fpms) != set(range(ranks)):
        raise ValueError(f"{label}: rank_fpms has ranks {sorted(rank_fpms)}, expected {list(range(ranks))}")
    for rank, fpm in rank_fpms.items():
        _check_fpm(point, rank, fpm)


# ---------------------------------------------------------------------------------------------------------------
# Rank result
# ---------------------------------------------------------------------------------------------------------------


def _check_failure(failure: Any, *, completed: int) -> None:
    """Hold the point a run failed on to this producer's order: the stamps of the point, and its id.

    The shape of ``failure`` is held by the shared builder (selfbench_artifact.py); a failure of another
    shape is left to it.
    """
    if not isinstance(failure, dict) or set(failure) != set(_FAILURE_KEYS):
        return
    core_artifact.require_text(failure["reason"], "failure reason")
    for key in ("detail", "engine_message"):
        if failure[key] is not None:
            core_artifact.require_text(failure[key], f"failure {key}")
    point = failure["point"]
    if point is not None:
        point_state(point)  # validates the point and its stamps
        # Points run in id order and the run stops at the first failure, so the failed point is the next id.
        if point["benchmark_id"] != completed + 1:
            raise ValueError(
                f"the failed point has benchmark_id={point['benchmark_id']}, but {completed} points completed before it"
            )


def check_rows(measured: Any, ranks: int, failed: Any) -> None:
    """Hold the rows of a result and the point a run failed on to this producer's own rules.

    The shared builder calls it at every build of a result (``selfbench_artifact.build_rank_result``), for
    a result of the launcher's run (sglbench_launcher.py ``SglangAdapter.check_rows``) and for one of
    ``build_rank_artifact``. ``measured`` are the completed points in execution order, ``ranks`` the number
    of attention-DP ranks and ``failed`` the failure of the run or None. ``TypeError`` or ``ValueError`` for
    what the rules refuse (``_check_measurement``, ``_check_failure``).
    """
    for position, measurement in enumerate(measured):
        _check_measurement(measurement, position=position, ranks=ranks)
    if failed is not None:
        _check_failure(failed, completed=len(measured))


def build_rank_artifact(
    *,
    dp_rank: int,
    request: dict[str, Any],
    request_sha256: str,
    run_id: str,
    started_at: str,
    completed_at: str,
    elapsed_seconds: float,
    environment: dict[str, Any],
    checks: Any = (),
    engine: dict[str, Any] | None = None,
    protocol: dict[str, Any] | None = None,
    grid: dict[str, Any] | None = None,
    measurements: Any = (),
    diagnostics: Any = (),
    stop_reason: str | None = None,
    failure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the result of one attention-DP rank: the shared builder with SGLang's rules, producer and rows.

    The arguments, the status rule and what is raised are those of
    ``selfbench_artifact.build_rank_result``, which this calls with ``sglbench_rules.RULES`` and the
    ``producer`` block of this producer. What this producer holds beyond it, before the rows are built
    (``check_rows``):

    measurements
        The completed points in execution order, from ``build_measurement``. Their ids must be exactly
        ``1..len(measurements)``, each must have one step record for every rank, and its state must be the
        one its stamps give (``point_state``).
    failure
        A failed point must be the next one in id order and carry the stamps of its state.

    This producer ends a run at the first point that fails and never skips one, so a result has no skipped
    point.
    """
    return core_artifact.build_rank_result(
        rules=_rules().RULES,
        producer=PRODUCER,
        dp_rank=dp_rank,
        request=request,
        request_sha256=request_sha256,
        run_id=run_id,
        started_at=started_at,
        completed_at=completed_at,
        elapsed_seconds=elapsed_seconds,
        environment=environment,
        checks=checks,
        engine=engine,
        protocol=protocol,
        grid=grid,
        measurements=measurements,
        diagnostics=diagnostics,
        stop_reason=stop_reason,
        failure=failure,
        check_rows=check_rows,
    )


# ---------------------------------------------------------------------------------------------------------------
# Merged file
# ---------------------------------------------------------------------------------------------------------------


def build_merged_artifact(rank_payloads: Any) -> dict[str, Any]:
    """Build the merged file of one run: the first rank's result plus every rank's step record per row.

    ``rank_payloads`` are the rank results of ranks ``0..dp-1`` in rank order. The merged file is the first
    rank's result with ``artifact_type`` ``merged``, with the step record of every rank in every row, and
    with ``files[]``: for each rank file its name without a folder (``selfbench_contract.result_paths`` on
    ``run.output_path`` of the echoed request), and the SHA-256 and the size of the text ``write_artifacts``
    writes for that rank result.

    The rank results must belong together (``selfbench_contract.validate_rank_set``) and the merged file must
    be theirs (``validate_merged``); a refusal is raised as it is (ValueError). A ``failed`` run has no merged
    file: ``validate_merged`` refuses failed rank results. A ``partial`` run has one.
    """
    return core_artifact.build_merged_result(rank_payloads, _rules().RULES)


# ---------------------------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------------------------


def write_artifacts(output_path: str, rank_payloads: Any) -> dict[str, Any]:
    """Write the rank files of one run, then the merged file.

    ``rank_payloads`` is the list for ranks ``0..dp-1`` (every rank of the run is written here, so all ranks
    are on one node), with the result of rank ``i`` at index ``i``; it goes to
    ``selfbench_artifact.rank_output_path(output_path, i)``. ``output_path`` is ``run.output_path`` of the
    request the results echo; the gate refuses a result file that stands under another name
    (``selfbench_contract.check_results``).

    Everything is checked and serialised before the first file is written, so an error leaves the disk
    untouched. "Checked" means ``selfbench_contract.validate_rank_set`` with SGLang's rules for the rank
    results, whatever their status, and ``validate_merged`` for the merged file of a run that did not fail.
    A result that was edited after ``build_rank_artifact`` so that the contract refuses it raises ValueError
    here, naming the rank result and the key.

    Order on disk: rank files in DESCENDING rank order (rank 0 last), then the merged file. The gate reports
    "pending" while rank 0's file is missing and fails the pod at the first rank file that is not complete; with
    rank 0 last, every rank file of a partial or failed run is on disk before the gate can react. For a complete
    run the gate treats "rank files valid, merged missing" as still finalizing. A ``failed`` run writes no
    merged file.

    Returns ``{"rank_files": [...], "merged_output_path": str | None}``.
    """
    return core_artifact.write_results(output_path, rank_payloads, _rules().RULES)
