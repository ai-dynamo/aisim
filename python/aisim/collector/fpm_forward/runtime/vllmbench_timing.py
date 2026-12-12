# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# The record fields, the delivery rules of the iteration records and the conditions of the timing gate follow
# vLLM v0.35.0. See THIRD_PARTY_NOTICES.md.
# Source: https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914

"""GPU iteration timing of AISim's vLLM self-benchmark: which clock a run uses, and which record times which step.

vLLM 0.35.0 and later can time every engine iteration with two CUDA events on the output worker's stream, one
before ``Worker.execute_model`` and one after ``Worker.sample_tokens`` returns. The time leaves the worker as a
record (``SchedulerIterationDetails``, field ``elapsed_ms``), with the step's own reply or with a later one. This
module decides whether a run uses that time, pairs every record with the scheduler step it timed, tells the
benchmark when a measurement point has all its records, and builds the ``gpu_timing`` pieces of the result file.

It runs inside the vLLM pod, in the EngineCore process (tracker) and in the launcher (decision), where AISim is not
installed. It imports the standard library only: no vLLM and no torch, neither at module level nor in a function.
Records, iteration details and stats objects are read by attribute name. It imports no other ``vllmbench_*``
module. It reads one environment variable, ``VLLM_ENABLE_V1_MULTIPROCESSING``, and only to name a failed gate
condition (``gate_facts``). Nothing here is thread-safe: one tracker belongs to one scheduler, and vLLM calls a
scheduler from the EngineCore thread alone.

Public names
------------
Decision: ``TIMING_SOURCES``, ``normalize_timing_source``, ``parse_version``, ``supports_gpu_timing``,
``gate_facts``, ``decide_timing_source``, ``TimingDecision``, ``give_up_gpu_timing``, ``timing_failure``.
Tracking: ``IterationTracker`` (``issue``, ``complete``, ``ingest``, ``remember_stats``, ``poll``, ``settled``,
``pending``, ``elapsed_ms``, ``iteration_index``, ``sample_gpu_timing``, ``invalidate``, ``valid``,
``invalid_reason``, ``counters``, ``delivery_lags``), ``StatsHarvest``, ``FlushBudget`` (``check``) with the verdicts
``FLUSH_SETTLED``, ``FLUSH_KEEP_FLUSHING`` and ``FLUSH_GIVE_UP``.
Result file: ``gpu_timing_block``, ``gpu_time_seconds`` and ``IterationTracker.sample_gpu_timing``.

What vLLM does (v0.35.0)
------------------------
* ``v1/worker/iteration_timing.py``: ``IterationTimer.start`` runs before ``execute_model`` and times the step only
  when ``scheduler_output.iteration_details`` is set. ``finish`` runs after ``sample_tokens`` returned and gives the
  iteration the next value of a worker-side counter, ``iteration_index``, which starts at 0 and also counts the
  dummy batches of attention DP. A step that schedules no token never reaches ``sample_tokens`` and takes no index.
  A CUDA error drops a record and keeps its index. ``take_ready`` hands out, oldest first, the iterations whose end
  event has completed; it runs each time ``sample_tokens`` returns, right after ``finish``, and after every dummy
  batch. A step's record is in the step's own output when its end event has completed by then, and otherwise in
  a later reply.
* ``v1/core/sched/scheduler.py``, ``Scheduler.update_from_output``: the records a step's reply carries are
  ``model_runner_output.iteration_records``; they describe that step, earlier steps, or both. The same list is
  then set on the stats object that ``make_stats()`` returned.
* ``v1/engine/core.py``, ``EngineCoreProc.execute_dummy_batch``: the records a dummy batch returns are set on the
  object that ``scheduler.make_stats()`` just returned, after it returned. ``update_from_output`` never sees them.
  ``DPEngineCoreProc`` runs such a dummy batch in every pass of its loop that executed no step, unless this rank
  has no unfinished request and no other rank is running.
* A record echoes the ``IterationDetails`` of its step (``num_ctx_requests``, ``num_ctx_tokens``,
  ``num_generation_requests``, ``num_generation_tokens``, ``num_encoder_inputs``, ``num_encoder_output_tokens``,
  ``scheduled_workload``) and adds ``iteration_index``, ``is_dummy`` and ``elapsed_ms``. It names no request and
  holds no timestamp.
* ``config/vllm.py``, ``VllmConfig.gpu_iteration_timing``: the worker times only when seven conditions hold
  (``gate_facts`` names them). ``Scheduler.schedule`` creates iteration details when the scheduler collects stats
  and ``enable_logging_iteration_details`` is on.

The timing-source decision
--------------------------
``decide_timing_source(requested, vllm_version, gpu_iteration_timing=..., collect_stats=..., gate_detail=...)``
returns a ``TimingDecision`` with ``requested`` (``auto``, ``cuda-event`` or ``host``), ``enabled``, ``status``
(``available`` or ``unavailable``) and ``reason``. The reasons, in the order they are tested::

    disabled_by_flag              requested is "host"
    vllm_version_unparsed         the version text is not a version
    vllm_version_below_0.35.0     the release is older, or it is a pre-release of 0.35.0 itself
    gate:<condition>              VllmConfig.gpu_iteration_timing is false; <condition> is what gate_facts found
    gate:collect_stats            the scheduler does not collect stats

The two facts may be left out (``None``) while the engine config does not exist yet: the launcher calls the
function first with the version alone, and ``enabled`` then says whether to ask the engine for iteration details
(``enable_logging_iteration_details``, and stats collection). Once a config exists, the launcher and the scheduler
call it again with ``collect_stats`` and ``**gate_facts(vllm_config)``. ``timing_failure(decision, invalid_reason)``
is the text a run that requires GPU timing (``cuda-event``) fails with, or ``None``.

The ranks of an attention-DP group run on one clock. A rank whose decision is ``enabled`` and whose group holds a
rank without GPU timing takes ``give_up_gpu_timing(decision, reason)`` before its first step: the same request,
not enabled, with a reason that names the rank without GPU timing (``rank N: gpu_timing_unavailable``). It drops
its tracker with that and ends like a rank that never timed on the GPU.

An engine that runs without GPU timing must also run without ``enable_logging_iteration_details``. With the option
on, stats collected and the gate closed, ``EngineCore._untimed_iteration_details`` asserts that every non-empty
step has iteration details and reports untimed records of its own, numbered by another counter.

The tracker
-----------
The pairing rule: the k-th record that is not a dummy, in ``iteration_index`` order, belongs to the k-th non-empty
step the scheduler issued. ``IterationTracker`` numbers the issued steps from 0 (the step's ordinal) and checks
every record before it pairs one:

* indices arrive without a gap, from 0. A lower index than the next one is a record that was already seen on the
  other path and is skipped. A higher one means a record is missing, or arrived out of order;
* a dummy record takes its index and is paired with nothing. With ``allow_dummy=False`` it is a violation, so the
  index of a step's record then equals the step's ordinal exactly. With dummies allowed it equals the ordinal plus
  the number of dummy records before it. Both follow from the first rule and need no comparison of their own;
* the record's six counts and its ``scheduled_workload`` equal those of the issued step's details;
* ``elapsed_ms`` is a finite number above zero.

Any violation makes the tracker invalid for the rest of the run. The first reason is kept and later ones are
ignored; an invalid tracker pairs nothing and answers every lookup with ``None``. The reasons::

    step_without_iteration_details:ordinal=K          issue() was given None
    output_without_issued_step                        complete() was called more often than issue()
    pending_steps_exceeded:N                          N issued steps wait for a record
    record_without_iteration_index                    a record has no usable index
    iteration_index_gap:expected=I,got=J              a record is missing or came out of order
    unexpected_dummy_record:index=I                   a dummy record although allow_dummy is False
    record_without_issued_step:index=I                a real record and no issued step waits for one
    echo_mismatch:ordinal=K,index=I,<field>=<issued>!=<record>
    elapsed_ms_invalid:ordinal=K,index=I,elapsed_ms=<value>
    flush_steps_exhausted:ordinal=K,flush_steps=N     FlushBudget gave up after N flush steps
    flush_time_limit:ordinal=K,limit_s=T              FlushBudget gave up after T seconds

Pass ``allow_dummy=True`` whenever the engine can run dummy batches (``data_parallel_size > 1``); a ``True`` that
was not needed changes nothing. Records that reach the scheduler in another order than the worker sent them make
the tracker invalid. By the source, that takes a dummy batch that runs while the reply of an earlier step is still
in the engine's batch queue, which needs attention DP and a queue deeper than two (``async_scheduling_depth > 2``).

Wiring a scheduler
------------------
The scheduler creates one tracker when the decision is ``enabled`` and calls it at four places::

    import vllmbench_timing as timing

    decision = timing.decide_timing_source(
        requested, vllm_version, collect_stats=self.collect_stats, **timing.gate_facts(self.vllm_config)
    )
    self._gpu = timing.IterationTracker(allow_dummy=data_parallel_size > 1) if decision.enabled else None

    def schedule(self, *args, **kwargs):
        output = ...  # built by the parent or by hand, with iteration_details
        if self._gpu is not None and output.total_num_scheduled_tokens > 0:
            ordinal = self._gpu.issue(output.iteration_details)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if self._gpu is not None and scheduler_output.total_num_scheduled_tokens > 0:
            ordinal = self._gpu.complete(model_runner_output.iteration_records)
        return outputs

    def make_stats(self, *args, **kwargs):
        stats = super().make_stats(*args, **kwargs)
        if self._gpu is not None:
            self._gpu.remember_stats(stats)
        return stats

``issue`` and ``complete`` must see every non-empty step from the engine's first one on: warm-up, staging, the
recorded steps and the flush steps. ``complete`` returns the ordinal of the step whose output it was given, because
vLLM hands outputs back in the order the steps were issued; a sample keeps that ordinal to find its time later.
``remember_stats`` is what catches the records of a dummy batch: it keeps the stats object, and the next ``issue``,
``complete``, ``remember_stats``, ``poll`` or ``FlushBudget.check`` reads its ``iteration_records``. The lookups
read nothing.

Saving a point
--------------
A point is saved only when the records of all its recorded steps have arrived. After the last recorded step of a
point was issued, the state machine creates ``FlushBudget(tracker, ordinals)`` with the ordinals of the recorded
steps and asks ``check()`` whenever it decides what to do next::

    FLUSH_SETTLED         every ordinal has its time: save the point with GPU times
    FLUSH_KEEP_FLUSHING   not yet: issue one more non-empty step (a flush step), or wait for a dummy batch
    FLUSH_GIVE_UP         the tracker is invalid, here or earlier: GPU timing is over for this run

Every non-empty step issued after the budget was created counts as one of its flush steps; they go through
``issue`` and ``complete`` like any step and are never recorded as samples. The budget gives up when the outputs
of ``max_steps`` flush steps were seen, or ``time_limit_s`` passed, and the point is still not settled; it then
invalidates the tracker with the reason. ``flush_steps_in_flight`` lets a state machine wait for the output of the
flush step it already issued instead of issuing a second one.

Result file
-----------
``gpu_timing_block(decision, invalid_reason=tracker.invalid_reason)`` is the top-level ``gpu_timing`` object:
``unavailable`` with the decision's reason when GPU timing was not enabled, ``invalid`` with the tracker's reason,
else ``complete``. ``tracker.sample_gpu_timing(ordinal)`` is the ``benchmark_sample.gpu_timing`` object of one
recorded step, ``{"iteration_index": ..., "elapsed_ms": ...}``, and ``gpu_time_seconds(elapsed_ms)`` its
``gpu_time``. A sample carries the two exactly when the block says ``complete``: a writer drops them from the
samples it already holds when the tracker became invalid later. ``tracker.counters()`` is a dict of whole numbers
for a diagnostic entry; the block itself holds seven keys and no other: ``requested``, ``status``, ``reason``,
``source``, ``timing_scope``, ``clock`` and ``span``.

Checked against
---------------
vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914) of ``vllm-project/vllm`` (Apache-2.0), files under
``vllm``: ``v1/worker/iteration_timing.py`` (``IterationTimer``, ``finish_iteration_timing``, ``time_dummy_batch``,
``make_iteration_timer``); ``v1/metrics/stats.py`` (``SchedulerIterationDetails``, ``SchedulerStats``);
``v1/core/sched/output.py`` (``IterationDetails``); ``v1/metrics/iteration_workload.py`` (``ScheduledWorkload``);
``v1/engine/core.py`` (``EngineCore.step``, ``step_with_batch_queue``, ``_untimed_iteration_details``,
``EngineCoreProc.execute_dummy_batch``, the loop of ``DPEngineCoreProc``); ``v1/core/sched/scheduler.py``
(``Scheduler.schedule``, ``update_from_output``, ``make_stats``); ``config/vllm.py``
(``VllmConfig.gpu_iteration_timing``); ``envs.py`` (``VLLM_ENABLE_V1_MULTIPROCESSING``).

No upstream function or block of source is copied. What follows vLLM is named in the header of this file: the
attribute names it reads, the delivery rules above and the seven conditions of ``gate_facts``.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import os
import re
import time
from collections.abc import Callable, Iterable

# The first vLLM release whose worker times iterations and whose records carry the scheduled workload.
MIN_GPU_TIMING_VERSION = (0, 35, 0)

TIMING_SOURCE_AUTO = "auto"
TIMING_SOURCE_CUDA_EVENT = "cuda-event"
TIMING_SOURCE_HOST = "host"
TIMING_SOURCES = (TIMING_SOURCE_AUTO, TIMING_SOURCE_CUDA_EVENT, TIMING_SOURCE_HOST)

# ``gpu_timing.status`` of the result file.
STATUS_COMPLETE = "complete"
STATUS_UNAVAILABLE = "unavailable"
STATUS_INVALID = "invalid"

# ``TimingDecision.status``.
DECISION_AVAILABLE = "available"
DECISION_UNAVAILABLE = "unavailable"

REASON_DISABLED_BY_FLAG = "disabled_by_flag"
REASON_VERSION_UNPARSED = "vllm_version_unparsed"
REASON_VERSION_BELOW = "vllm_version_below_0.35.0"
REASON_GATE_PREFIX = "gate:"
GATE_COLLECT_STATS = "collect_stats"
# The gate is false and none of the seven known conditions explains it.
GATE_UNEXPLAINED = "gpu_iteration_timing"
# The config has no such attribute at all.
GATE_MISSING = "gpu_iteration_timing_missing"

# The constant fields of the ``gpu_timing`` object.
GPU_TIMING_SOURCE = "vllm_iteration_record"
GPU_TIMING_SCOPE = "model_step_cuda"
GPU_TIMING_CLOCK = "cuda_event"
GPU_TIMING_SPAN = "execute_model_start_to_sample_tokens_return"

FLUSH_SETTLED = "settled"
FLUSH_KEEP_FLUSHING = "keep_flushing"
FLUSH_GIVE_UP = "give_up"

DEFAULT_MAX_FLUSH_STEPS = 6
DEFAULT_FLUSH_TIME_LIMIT_S = 4.0

_MISSING = object()

# The six counts a record echoes, by the name a record has. ``IterationDetails`` has the same names as aliases of
# its own (the second name), which stand in when an alias is gone.
_COUNT_FIELDS = (
    ("num_ctx_requests", "num_prefill_requests"),
    ("num_ctx_tokens", "num_prefill_tokens"),
    ("num_generation_requests", "num_decode_requests"),
    ("num_generation_tokens", "num_decode_tokens"),
    ("num_encoder_inputs", None),
    ("num_encoder_output_tokens", None),
)
_WORKLOAD_FIELDS = ("sum_prefill_kv_tokens", "var_prefill_length", "sum_decode_kv_tokens", "var_decode_kv_tokens")
_ECHO_NAMES = (*(name for name, _alias in _COUNT_FIELDS), "scheduled_workload")


# ---------------------------------------------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------------------------------------------

_RELEASE = re.compile(r"^v?(\d+(?:\.\d+)*)(.*)$")
_MARKER = re.compile(r"[.\-_]?(alpha|beta|preview|pre|post|rev|dev|rc|a|b|c|r)[.\-_]?\d*")
_LOCAL = re.compile(r"^[a-z0-9]+(?:[.\-_][a-z0-9]+)*$")
_AFTER_RELEASE = ("post", "rev", "r")


def _parse_version(text: object) -> tuple[tuple[int, ...], bool] | None:
    """The release numbers of a version text and whether it is a pre-release of that release."""
    if not isinstance(text, str):
        return None
    match = _RELEASE.match(text.strip().lower())
    if match is None:
        return None
    release = tuple(int(part) for part in match.group(1).split("."))
    release += (0,) * (len(MIN_GPU_TIMING_VERSION) - len(release))
    suffix, plus, local = match.group(2).partition("+")
    if plus and _LOCAL.match(local) is None:
        return None
    before_release = False
    while suffix:
        marker = _MARKER.match(suffix)
        if marker is None:
            return None
        before_release = before_release or marker.group(1) not in _AFTER_RELEASE
        suffix = suffix[marker.end() :]
    return release, before_release


def parse_version(text: object) -> tuple[int, ...] | None:
    """The release numbers of a version text, at least three of them, or ``None`` when it is not a version.

    ``"0.35.0"``, ``"v0.35.0"``, ``"0.35.0rc1"``, ``"0.35.1.dev7+g1a2b3c4"`` and ``"0.35.0+cu130"`` are versions;
    the suffix is checked and left out of the result.
    """
    parsed = _parse_version(text)
    return None if parsed is None else parsed[0]


def supports_gpu_timing(vllm_version: object) -> bool:
    """Whether a vLLM version is 0.35.0 or later, in the order of Python version numbers.

    A pre-release or development build of 0.35.0 itself is older than 0.35.0; one of a later release is not.
    """
    parsed = _parse_version(vllm_version)
    if parsed is None:
        return False
    release, before_release = parsed
    minimum = MIN_GPU_TIMING_VERSION + (0,) * (len(release) - len(MIN_GPU_TIMING_VERSION))
    return release > minimum or (release == minimum and not before_release)


# ---------------------------------------------------------------------------------------------------------------
# The timing-source decision
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TimingDecision:
    """Whether a run uses GPU iteration timing, and why not when it does not."""

    requested: str
    enabled: bool
    reason: str | None = None

    @property
    def status(self) -> str:
        return DECISION_AVAILABLE if self.enabled else DECISION_UNAVAILABLE


def normalize_timing_source(value: object) -> str:
    """One of ``TIMING_SOURCES`` for the text of the flag; ``None`` and the empty text are ``auto``."""
    if value is None:
        return TIMING_SOURCE_AUTO
    if not isinstance(value, str):
        raise ValueError(f"timing source must be one of {', '.join(TIMING_SOURCES)}; got {value!r}")
    text = value.strip().lower()
    if not text:
        return TIMING_SOURCE_AUTO
    if text not in TIMING_SOURCES:
        raise ValueError(f"timing source must be one of {', '.join(TIMING_SOURCES)}; got {value!r}")
    return text


def _v1_multiprocessing_enabled() -> bool:
    return bool(int(os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1")))


# The conditions of ``VllmConfig.gpu_iteration_timing``: a name for the reason text and a function that says
# whether the condition holds for a config. They stand in the order the property tests them, except its first,
# ``enable_logging_iteration_details``, which stands last: once another condition has closed the gate the
# launcher switches that option off on the config it hands to EngineCore (vllmbench_launcher.py ``_prepare``),
# and the scheduler, which decides again on that config, then names the condition the launcher named.
_GATE_CONDITIONS: tuple[tuple[str, Callable[[object], bool]], ...] = (
    ("api_process_count", lambda c: c.parallel_config._api_process_count == 1),
    ("runner_type", lambda c: c.model_config is not None and c.model_config.runner_type == "generate"),
    ("mm_encoder_only", lambda c: not c.is_mm_encoder_only),
    ("distributed_executor_backend", lambda c: c.parallel_config.distributed_executor_backend in ("uni", "mp")),
    ("v1_multiprocessing", lambda _c: _v1_multiprocessing_enabled()),
    ("device_type", lambda c: c.device_config.device_type == "cuda"),
    ("enable_logging_iteration_details", lambda c: bool(c.observability_config.enable_logging_iteration_details)),
)


def gate_facts(vllm_config: object) -> dict:
    """What a built ``VllmConfig`` says about its timing gate, as keyword arguments of ``decide_timing_source``.

    ``gpu_iteration_timing`` is the value of the property. When it is false, ``gate_detail`` names the first of
    its seven conditions that does not hold, in the order of ``_GATE_CONDITIONS``: ``api_process_count``,
    ``runner_type``, ``mm_encoder_only``, ``distributed_executor_backend``, ``v1_multiprocessing``,
    ``device_type`` or ``enable_logging_iteration_details``. A condition that cannot be read counts as holding.
    ``gpu_iteration_timing`` stands in when none explains the value, and ``gpu_iteration_timing_missing`` when
    the config has no such property or the property cannot be read.
    """
    try:
        value = getattr(vllm_config, "gpu_iteration_timing", _MISSING)
    except Exception:
        value = _MISSING
    if value is _MISSING:
        return {"gpu_iteration_timing": False, "gate_detail": GATE_MISSING}
    if value:
        return {"gpu_iteration_timing": True, "gate_detail": None}
    for name, holds in _GATE_CONDITIONS:
        try:
            if not holds(vllm_config):
                return {"gpu_iteration_timing": False, "gate_detail": name}
        except Exception:
            continue
    return {"gpu_iteration_timing": False, "gate_detail": GATE_UNEXPLAINED}


def decide_timing_source(
    requested: object,
    vllm_version: object,
    *,
    gpu_iteration_timing: bool | None = None,
    collect_stats: bool | None = None,
    gate_detail: str | None = None,
) -> TimingDecision:
    """Decide whether a run uses GPU iteration timing.

    ``gpu_iteration_timing`` and ``collect_stats`` are facts of a built engine config and of its scheduler;
    ``None`` means the fact is not known yet and does not stand in the way. ``gate_detail`` is the name
    ``gate_facts`` found for a false gate.
    """
    source = normalize_timing_source(requested)
    reason: str | None = None
    if source == TIMING_SOURCE_HOST:
        reason = REASON_DISABLED_BY_FLAG
    elif _parse_version(vllm_version) is None:
        reason = REASON_VERSION_UNPARSED
    elif not supports_gpu_timing(vllm_version):
        reason = REASON_VERSION_BELOW
    elif gpu_iteration_timing is not None and not gpu_iteration_timing:
        reason = REASON_GATE_PREFIX + (gate_detail or GATE_UNEXPLAINED)
    elif collect_stats is not None and not collect_stats:
        reason = REASON_GATE_PREFIX + GATE_COLLECT_STATS
    return TimingDecision(requested=source, enabled=reason is None, reason=reason)


def give_up_gpu_timing(decision: TimingDecision, reason: str) -> TimingDecision:
    """The decision of a run that drops GPU timing before it issued a step: the same request, not enabled.

    For an attention-DP rank whose group holds a rank without GPU timing; ``reason`` names that rank. The run
    is then one that never timed on the GPU: it keeps no tracker, ``gpu_timing_block`` says ``unavailable``
    with ``reason``, and ``timing_failure`` fails it when it requires GPU timing.
    """
    return dataclasses.replace(decision, enabled=False, reason=reason)


def timing_failure(decision: TimingDecision, invalid_reason: str | None = None) -> str | None:
    """Why a run that requires GPU timing must fail, or ``None`` when it may go on.

    Only ``cuda-event`` requires it. The text is ``gpu_timing_unavailable:<reason>`` when the decision did not
    enable GPU timing and ``gpu_timing_invalid:<reason>`` when the tracker became invalid.
    """
    if decision.requested != TIMING_SOURCE_CUDA_EVENT:
        return None
    if not decision.enabled:
        return f"gpu_timing_unavailable:{decision.reason}"
    if invalid_reason is not None:
        return f"gpu_timing_invalid:{invalid_reason}"
    return None


# ---------------------------------------------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------------------------------------------


def _workload(owner: object) -> object:
    """The scheduled workload of a record or of iteration details as plain values, ``None`` when it has none."""
    workload = getattr(owner, "scheduled_workload", None)
    if workload is None:
        return None
    values = tuple(getattr(workload, name, _MISSING) for name in _WORKLOAD_FIELDS)
    # An object of another shape is compared as it is.
    return workload if _MISSING in values else values


def _echo(owner: object) -> tuple:
    """The values a record echoes from its step's iteration details, in the order of ``_ECHO_NAMES``."""
    counts = []
    for name, alias in _COUNT_FIELDS:
        value = getattr(owner, name, _MISSING)
        if value is _MISSING and alias is not None:
            value = getattr(owner, alias, _MISSING)
        counts.append(None if value is _MISSING else value)
    return (*counts, _workload(owner))


def _first_difference(issued: tuple, record: tuple) -> str | None:
    for name, expected, got in zip(_ECHO_NAMES, issued, record, strict=True):
        if expected != got:
            return f"{name}={expected!r}!={got!r}"
    return None


def _is_index(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_elapsed(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value > 0


class StatsHarvest:
    """Reads iteration records that vLLM sets on a stats object after ``make_stats()`` returned it.

    It holds the last ``capacity`` stats objects. ``collect`` returns the record list of every held object whose
    list it has not returned before, so an object is read again only when vLLM gave it another list.
    """

    def __init__(self, capacity: int = 4) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        # [stats object, the record list last read from it]
        self._held: collections.deque[list] = collections.deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._held)

    def remember(self, stats: object) -> None:
        """Hold a stats object; ``None`` (a scheduler that collects no stats) is ignored."""
        if stats is not None:
            self._held.append([stats, None])

    def collect(self) -> list:
        """The record lists that appeared on the held objects since the last call, oldest object first."""
        found = []
        for entry in self._held:
            records = getattr(entry[0], "iteration_records", None)
            if records and records is not entry[1]:
                entry[1] = records
                found.append(records)
        return found


class IterationTracker:
    """Pairs the non-empty steps a scheduler issues with vLLM's iteration records and verifies every pairing.

    ``allow_dummy`` says whether the engine can run dummy batches. ``keep_last`` is how many paired steps stay
    available to the lookups, ``max_pending`` how many issued steps may wait for a record before the tracker
    gives up, and ``stats_capacity`` how many stats objects ``remember_stats`` holds.
    """

    def __init__(
        self, *, allow_dummy: bool, keep_last: int = 4096, max_pending: int = 1024, stats_capacity: int = 4
    ) -> None:
        if keep_last < 1 or max_pending < 1:
            raise ValueError("keep_last and max_pending must be at least 1")
        self._allow_dummy = bool(allow_dummy)
        self._keep_last = keep_last
        self._max_pending = max_pending
        self._harvest = StatsHarvest(stats_capacity)
        # (ordinal, echo of the issued details) of the steps that wait for their record, oldest first.
        self._pending: collections.deque[tuple[int, tuple]] = collections.deque()
        # ordinal -> (iteration_index, elapsed_ms)
        self._paired: dict[int, tuple[int, float]] = {}
        self._issued = 0
        self._completed = 0
        self._paired_count = 0
        self._next_index = 0
        self._records_seen = 0
        self._dummy_records = 0
        self._duplicate_records = 0
        self._max_delivery_lag = 0
        # delivery lag in steps -> how many records arrived that late
        self._delivery_lags: dict[int, int] = {}
        self._invalid_reason: str | None = None

    # -- state ------------------------------------------------------------------------------------------------

    @property
    def valid(self) -> bool:
        return self._invalid_reason is None

    @property
    def invalid_reason(self) -> str | None:
        return self._invalid_reason

    @property
    def issued_steps(self) -> int:
        """How many non-empty steps were issued; also the ordinal the next one gets."""
        return self._issued

    @property
    def completed_steps(self) -> int:
        """How many non-empty steps handed their output back."""
        return self._completed

    def invalidate(self, reason: str) -> None:
        """Make GPU timing invalid for the rest of the run. The first reason stays."""
        if self._invalid_reason is None:
            self._invalid_reason = str(reason)
            self._pending.clear()
            self._paired.clear()

    # -- the scheduler's calls ----------------------------------------------------------------------------------

    def issue(self, details: object) -> int:
        """Note a non-empty step that ``schedule()`` returns and keep what its record must echo.

        ``details`` is the step's ``iteration_details``. Returns the step's ordinal.
        """
        ordinal = self._issued
        self._issued += 1
        if self._invalid_reason is None:
            self.poll()
        if self._invalid_reason is None:
            if details is None:
                # vLLM leaves such a step untimed and gives it no index, so every later record would shift.
                self.invalidate(f"step_without_iteration_details:ordinal={ordinal}")
            elif len(self._pending) >= self._max_pending:
                self.invalidate(f"pending_steps_exceeded:{self._max_pending}")
            else:
                self._pending.append((ordinal, _echo(details)))
        return ordinal

    def complete(self, records: Iterable | None) -> int:
        """Note that a non-empty step handed its output back, and take the records that came with it.

        ``records`` is ``model_runner_output.iteration_records``. Returns the ordinal of the step.
        """
        ordinal = self._completed
        self._completed += 1
        if self._invalid_reason is None and self._completed > self._issued:
            self.invalidate("output_without_issued_step")
        self.ingest(records)
        self.poll()
        return ordinal

    def remember_stats(self, stats: object) -> object:
        """Hold the object ``make_stats()`` is about to return, to read its records later. Returns it."""
        # The objects held so far have their records by now; read them before the oldest one falls out.
        self.poll()
        self._harvest.remember(stats)
        return stats

    def poll(self) -> int:
        """Take the records that vLLM set on remembered stats objects. Returns how many were new."""
        accepted = 0
        for records in self._harvest.collect():
            accepted += self.ingest(records)
        return accepted

    def ingest(self, records: Iterable | None) -> int:
        """Take iteration records from any path. Returns how many were new: dummies count, repeats do not."""
        if not records or self._invalid_reason is not None:
            return 0
        accepted = 0
        for record in records:
            index = getattr(record, "iteration_index", None)
            if not _is_index(index):
                self.invalidate("record_without_iteration_index")
                break
            if index < self._next_index:
                # Every lower index was seen, so this one came a second time, by the other path.
                self._duplicate_records += 1
                continue
            if index > self._next_index:
                self.invalidate(f"iteration_index_gap:expected={self._next_index},got={index}")
                break
            self._next_index += 1
            self._records_seen += 1
            if getattr(record, "is_dummy", False):
                self._dummy_records += 1
                if not self._allow_dummy:
                    self.invalidate(f"unexpected_dummy_record:index={index}")
                    break
            elif not self._pair(record, index):
                break
            accepted += 1
        return accepted

    def _pair(self, record: object, index: int) -> bool:
        if not self._pending:
            self.invalidate(f"record_without_issued_step:index={index}")
            return False
        # Indices have no gap and start at 0, and every real record takes the oldest waiting step. So this index
        # is the step's ordinal plus the dummy records before it, and the ordinal itself when there are none.
        ordinal, issued = self._pending.popleft()
        difference = _first_difference(issued, _echo(record))
        if difference is not None:
            self.invalidate(f"echo_mismatch:ordinal={ordinal},index={index},{difference}")
            return False
        elapsed_ms = getattr(record, "elapsed_ms", None)
        if not _is_elapsed(elapsed_ms):
            self.invalidate(f"elapsed_ms_invalid:ordinal={ordinal},index={index},elapsed_ms={elapsed_ms!r}")
            return False
        self._paired[ordinal] = (index, float(elapsed_ms))
        self._paired.pop(ordinal - self._keep_last, None)
        self._paired_count = ordinal + 1
        # Outputs of later steps that were handed back before this record arrived.
        lag = self._completed - 1 - ordinal
        self._max_delivery_lag = max(self._max_delivery_lag, lag)
        self._delivery_lags[lag] = self._delivery_lags.get(lag, 0) + 1
        return True

    # -- lookups ------------------------------------------------------------------------------------------------

    def settled(self, ordinals: Iterable[int]) -> bool:
        """Whether every one of these steps has its record. Never true for an invalid tracker."""
        return self._invalid_reason is None and all(0 <= ordinal < self._paired_count for ordinal in ordinals)

    def pending(self) -> int:
        """How many issued steps wait for their record."""
        return len(self._pending)

    def elapsed_ms(self, ordinal: int) -> float | None:
        """The GPU time of a step in milliseconds; ``None`` while it waits, and always when invalid."""
        paired = self._paired.get(ordinal)
        return None if paired is None else paired[1]

    def iteration_index(self, ordinal: int) -> int | None:
        """The worker-side index of a step's record; ``None`` while it waits, and always when invalid."""
        paired = self._paired.get(ordinal)
        return None if paired is None else paired[0]

    def sample_gpu_timing(self, ordinal: int) -> dict | None:
        """The ``benchmark_sample.gpu_timing`` object of a recorded step, ``None`` when it has no GPU time."""
        paired = self._paired.get(ordinal)
        return None if paired is None else {"iteration_index": paired[0], "elapsed_ms": paired[1]}

    def counters(self) -> dict:
        """Whole numbers that describe the run so far, for a diagnostic entry of the result file.

        ``records_seen`` counts every record once, dummy records included; ``duplicate_records`` counts the times
        a record came again. ``max_delivery_lag_steps`` is the largest number of later steps whose output was
        handed back before a step's own record arrived: 0 when every record rode its own step's output.
        """
        return {
            "issued_steps": self._issued,
            "completed_steps": self._completed,
            "paired_steps": self._paired_count,
            "pending_steps": len(self._pending),
            "records_seen": self._records_seen,
            "dummy_records": self._dummy_records,
            "duplicate_records": self._duplicate_records,
            "max_delivery_lag_steps": self._max_delivery_lag,
        }

    def delivery_lags(self) -> dict[int, int]:
        """How late the records of the paired steps arrived: lag in steps -> number of records.

        The lag of a record is the number of later steps whose output was handed back before it arrived, as in
        ``max_delivery_lag_steps``. It is below zero for a record that arrived before the output of its own
        step, which only a dummy batch can deliver.
        """
        return dict(sorted(self._delivery_lags.items()))


class FlushBudget:
    """Bounds how long one measurement point waits for the records of its recorded steps.

    Create it after the last recorded step of the point was issued. ``ordinals`` are the ordinals of the recorded
    steps. Every non-empty step issued from then on counts as a flush step of this point.
    """

    def __init__(
        self,
        tracker: IterationTracker,
        ordinals: Iterable[int],
        *,
        max_steps: int = DEFAULT_MAX_FLUSH_STEPS,
        time_limit_s: float = DEFAULT_FLUSH_TIME_LIMIT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_steps < 0 or time_limit_s < 0:
            raise ValueError("max_steps and time_limit_s must not be negative")
        self._tracker = tracker
        self._ordinals = tuple(sorted(ordinals))
        if any(not 0 <= ordinal < tracker.issued_steps for ordinal in self._ordinals):
            raise ValueError("ordinals must name steps that were issued")
        self._max_steps = max_steps
        self._time_limit_s = time_limit_s
        self._clock = clock
        self._started = clock()
        self._first_flush_ordinal = tracker.issued_steps

    @property
    def flush_steps_issued(self) -> int:
        return self._tracker.issued_steps - self._first_flush_ordinal

    @property
    def flush_steps_completed(self) -> int:
        """Flush steps whose output was handed back."""
        return max(0, self._tracker.completed_steps - self._first_flush_ordinal)

    @property
    def flush_steps_in_flight(self) -> int:
        return self.flush_steps_issued - self.flush_steps_completed

    def check(self) -> str:
        """``FLUSH_SETTLED``, ``FLUSH_KEEP_FLUSHING`` or ``FLUSH_GIVE_UP`` for the point, as of now."""
        tracker = self._tracker
        tracker.poll()
        if not tracker.valid:
            return FLUSH_GIVE_UP
        if tracker.settled(self._ordinals):
            return FLUSH_SETTLED
        waiting = next(ordinal for ordinal in self._ordinals if not tracker.settled((ordinal,)))
        if self.flush_steps_completed >= self._max_steps:
            tracker.invalidate(f"flush_steps_exhausted:ordinal={waiting},flush_steps={self.flush_steps_completed}")
            return FLUSH_GIVE_UP
        if self._clock() - self._started > self._time_limit_s:
            tracker.invalidate(f"flush_time_limit:ordinal={waiting},limit_s={self._time_limit_s:g}")
            return FLUSH_GIVE_UP
        return FLUSH_KEEP_FLUSHING


# ---------------------------------------------------------------------------------------------------------------
# Result file
# ---------------------------------------------------------------------------------------------------------------


def gpu_time_seconds(elapsed_ms: float) -> float:
    """``gpu_time`` of a recorded sample: the record's ``elapsed_ms`` in seconds, the unit of ``wall_time``."""
    return float(elapsed_ms) / 1000.0


def gpu_timing_block(decision: TimingDecision, *, invalid_reason: str | None = None) -> dict:
    """The top-level ``gpu_timing`` object of a result file.

    ``invalid_reason`` is ``IterationTracker.invalid_reason`` at the end of the run. A caller that passes
    ``None`` for an enabled decision states that every recorded sample of every measured point has a GPU time.
    """
    if not decision.enabled:
        status, reason = STATUS_UNAVAILABLE, decision.reason
    elif invalid_reason is not None:
        status, reason = STATUS_INVALID, str(invalid_reason)
    else:
        status, reason = STATUS_COMPLETE, None
    return {
        "requested": decision.requested,
        "status": status,
        "reason": reason,
        "source": GPU_TIMING_SOURCE,
        "timing_scope": GPU_TIMING_SCOPE,
        "clock": GPU_TIMING_CLOCK,
        "span": GPU_TIMING_SPAN,
    }
