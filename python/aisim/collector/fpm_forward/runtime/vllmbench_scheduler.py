# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/instrumented_scheduler.py at 77723136624bbcb3270725443f9026dcd6f45d27:
# class ``InstrumentedScheduler``, renamed ``VllmBenchScheduler``. The serving FPM publisher, its heartbeat and
# worker id, the power window, the planning of the points and the result file are removed. The class check at the
# top of ``_kvwarm_circular_table_manager`` is from the same file at 3f68b98bb74964b7ba3bbb7e70ccc38532e916ff (the
# head of ai-dynamo/dynamo pull request 20187), and the call of ``get_benchmark_config`` is from it at
# 53aada6332a98ca895dee588ca115710dc834f0e. GPU iteration timing, the hold and the reports are added. See
# THIRD_PARTY_NOTICES.md.

"""
VllmBenchScheduler -- vLLM AsyncScheduler subclass that runs AISim's vLLM self-benchmark at engine start-up.

This module runs inside the vLLM pod, in the EngineCore process, where AISim is not installed: standard library,
the sibling ``selfbench_*`` and ``vllmbench_*`` modules by flat name, and what a stock vLLM image has.

The benchmark is a start-up state machine (HOLD -> WARMUP -> PREFILL_SWEEP -> DECODE_SWEEP -> DONE). It is active
only when ``vllm_config.additional_config`` carries a benchmark config. While it is active ``has_requests()``
returns True, ``schedule()`` drives the state machine and ``update_from_output()`` notes every pass of the point
that is measured. When the engine finishes every request while the benchmark is active
(``finish_requests(None, ...)``, an engine shutdown), the benchmark ends at once. Without a benchmark config, and
once the benchmark has finished, every override defers to ``AsyncScheduler``.

What a run is and how it is told
--------------------------------
Everything the run asks for comes in the benchmark config (``vllmbench_types.BenchmarkConfig``); no environment
variable is read. Everything the run finds goes out as reports (``vllmbench_reports``), and the launcher writes
the result files from them:

* ``facts`` at the end of the construction: what this engine is. A construction that fails says ``refused``.
* ``plan`` in the first pass: the ranks agree on their capacity, ``vllmbench_grid`` plans the points from it, and
  the texts of the prompts are proven to be there. Then the engine holds: passes stay empty until the launcher has
  checked facts and plan and releases it (``go.json``). ``schedule()`` never blocks in the hold, or the engine
  could not see a shutdown.
* ``measured`` for every point, from rank 0, ``budget`` when the time is over, and ``end``.
* ``failed`` at the first failure, or ``aborted`` when the engine is shut down. A point that cannot be measured as
  planned ends the run; only a failed eager warm-up replica is discarded.

Scheduling modes
----------------
vLLM's EngineCore has two execution modes selected at startup:

* **Sync** (``batch_queue`` is None, uses ``EngineCore.step``):
  ``schedule() -> execute_model() [blocking] -> update_from_output()``
  One schedule per forward pass, CPU blocks while GPU runs.

* **Async** (``batch_queue_size=2``, uses ``step_with_batch_queue``):
  The engine overlaps scheduling with GPU execution to hide CPU overhead.
  ``schedule(N)`` is called and the batch is submitted, then the engine
  returns early.  On the next loop iteration ``schedule(N+1)`` runs
  (while the GPU is still processing batch N), then the engine blocks
  until batch N completes and calls ``update_from_output(N)``.
  This means ``schedule()`` is called **twice** before the first
  ``update_from_output()``.

  ``AsyncScheduler`` handles this by adding *output placeholders* in
  ``_update_after_schedule()``: ``num_output_placeholders += 1`` keeps
  ``num_new_tokens == 1`` for every running request, so the next
  ``schedule()`` can schedule all requests again without waiting for
  the sampled token from ``update_from_output()``.

Why the base class is AsyncScheduler (not Scheduler)
----------------------------------------------------
vLLM's ``--scheduler-cls`` only accepts a single class; it does not
auto-select between ``Scheduler`` and ``AsyncScheduler`` based on the
engine mode.  The class extends ``AsyncScheduler`` because:

1. A ``Scheduler`` subclass (without placeholders) would see
   ``num_new_tokens == 0`` in the second ``schedule()`` call of async mode
   for all requests already advanced by ``_update_after_schedule``,
   producing partial batches (e.g. 22/28 split of 50 requests) with
   incorrect per-batch ``sum_decode_kv_tokens`` and other metrics.

2. ``AsyncScheduler`` is a thin wrapper (adds placeholders in
   ``_update_after_schedule`` and decrements them in
   ``_update_request_with_output``).  The placeholder logic is
   harmless in sync mode: placeholders are added and immediately
   consumed within the same step (``0 -> 1 -> 0`` per iteration).

3. A single subclass that works correctly in both sync and async
   engine modes avoids the need for mode detection or two classes.

How samples are measured
------------------------
* **Recording point**: ``update_from_output()``, called once per
  completed GPU forward pass (after the engine pops the batch result).
  Empty batches (``total_num_scheduled_tokens == 0``) are skipped.
* **scheduled_requests**: extracted from the ``SchedulerOutput``
  parameter passed to ``update_from_output`` (the EngineCore always
  passes the correct output for the batch being processed, even in
  async mode where multiple batches are in flight).
* **wall_time**: host clock (``time.monotonic``) of the EngineCore
  process. A prefill point is timed from the stamp taken when
  ``schedule()`` returned its step (after the attention-DP barrier) to
  the arrival of its output, paired through a FIFO queue. The steady
  step of a decode point is timed as the interval between the arrival of
  the previous output and the arrival of its own. That interval is the
  step because every worker runs in a process of its own (the launcher
  builds no engine with another executor): the engine thread only waits
  for the reply.
* **gpu_time**: with GPU iteration timing (vLLM 0.35.0 and later, timing
  source ``auto`` or ``cuda-event``) every recorded step also gets the time
  of vLLM's iteration record, taken by two CUDA events on the output worker
  around the step. ``vllmbench_timing`` decides whether a run uses it and
  pairs the records with the steps. Every non-empty step carries iteration
  details for that, the hand-built ones included
  (``_bench_attach_iteration_details``). A record arrives with its step's
  own output or with a later one, so a point is saved only once the records
  of its recorded steps are there, and runs one-token flush steps for those
  still missing (``_bench_gpu_begin_wait``). A flush step is not a step of
  the sweep: it takes no forward index, enters no warm-up record and is
  never a sample. ``wall_time`` and its meaning are unchanged.
  When the pairing fails, GPU timing is invalid and the run fails, whatever
  clock was asked for: rows that were handed over carry a GPU time, and a
  run has one clock. An attention-DP rank gives GPU timing up
  before its first step, when the capacity exchange finds a rank of its
  group without it (``_bench_gpu_follow_group``): it then runs like that
  rank, as one that never timed on the GPU, and names the rank as the
  reason.

Inject via:
    --scheduler-cls "vllmbench_scheduler.VllmBenchScheduler"
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import multiprocessing
import os
import random
import time
from array import array
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import msgspec.structs
import selfbench_content as content
import selfbench_contract as contract
import vllm
import vllmbench_engine as bench_engine
import vllmbench_grid as bench_grid
import vllmbench_record as bench_record
import vllmbench_rules as rules
import vllmbench_timing as bench_timing
import zmq
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import CrossAttentionManager

try:
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
except ImportError:  # vLLM without ring-buffer KV cache groups
    CircularBufferManager = None

try:
    from vllm.v1.core.sched.output import IterationDetails
    from vllm.v1.metrics.iteration_workload import ScheduledWorkload
except ImportError:  # vLLM before 0.35.0: no iteration records, so a hand-built step carries no details
    IterationDetails = ScheduledWorkload = None

from vllm.v1.request import Request, RequestStatus
from vllmbench_fpm import ScheduledRequestMetrics, WelfordAccumulator
from vllmbench_kv_groups import kv_group_is_state as _kv_group_is_state
from vllmbench_kv_groups import kv_group_specs as _kv_group_specs
from vllmbench_kv_groups import kv_spec_is_state as _kv_spec_is_state
from vllmbench_points import (
    GLOBAL_WARMUP_PROMPT_TOKENS,
    RANDOM_KDA_REQUEST_PREFIX,
    RANDOM_KDA_WORKER,
    get_benchmark_config,
)
from vllmbench_reports import ReportWriter, read_go
from vllmbench_sync import _BenchmarkSynchronizer
from vllmbench_types import (
    EAGER_WARMUP_REASON,
    PREFILL_FAKE_PREFIX_REASON,
    PREFILL_REAL_SEED_REASON,
    BenchmarkConfig,
    BenchmarkPoint,
    _bench_observed_cudagraph,
    _BenchmarkCapacityEnvelope,
    _BenchmarkGroupResult,
    _BenchmarkWarmupEvidence,
    _BenchPhase,
    _kv_group_policy,
    _kv_manager_checkpoint_blocks,
    _kv_manager_group,
    _kv_manager_mamba_cache_mode,
    _kv_manager_specs,
    benchmark_content_point_key,
    recurrent_shadow_range,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.structured_output import StructuredOutputManager

# A child of vLLM's logger, the only tree vLLM configures.
logger = logging.getLogger(f"vllm.{__name__}")


# vLLM 0.33 (CPU, XPU and enterprise images) requires Model Runner V1's
# resume fields; remove once they ship 0.34.
_HAS_V1_RESUME_FIELDS = "resumed_req_ids" in inspect.signature(CachedRequestData).parameters
_V1_RESUME_FIELDS = ("resumed_req_ids", "all_token_ids")

# The keyword arguments with which this module builds vLLM's step objects by hand, by class: what every
# construction site passes (the empty step of ``schedule``, ``_bench_inject_fake_decode``,
# ``_kvwarm_inject_borrowed`` and ``_bench_steady_step_output``). A vLLM whose class has a field without a
# default that is not listed here cannot be given a hand-built step. The rows of ``VLLM_SEAM_NAMES`` hand the
# lists to vllmbench_preflight.py, which refuses such a vLLM before the model is loaded. A keyword that only
# some of the sites pass is not listed: that file holds it in a row of its own, as a field with a default.
HAND_BUILT_FIELDS = {
    "SchedulerOutput": (
        "scheduled_new_reqs",
        "scheduled_cached_reqs",
        "num_scheduled_tokens",
        "total_num_scheduled_tokens",
        "scheduled_spec_decode_tokens",
        "scheduled_encoder_inputs",
        "finished_req_ids",
        "free_encoder_mm_hashes",
    ),
    "NewRequestData": (
        "req_id",
        "prompt_token_ids",
        "mm_features",
        "sampling_params",
        "pooling_params",
        "block_ids",
        "num_computed_tokens",
        "lora_request",
        "prefill_token_ids",
    ),
    "CachedRequestData": (
        "req_ids",
        "new_token_ids",
        "new_block_ids",
        "num_computed_tokens",
        "num_output_tokens",
        # Passed only to a vLLM whose class has them.
        *(_V1_RESUME_FIELDS if _HAS_V1_RESUME_FIELDS else ()),
    ),
}
# For vllmbench_preflight.py: (module, name, kind), with the kinds of that file.
VLLM_SEAM_NAMES = tuple(
    ("vllm.v1.core.sched.output", f"{owner}({', '.join(fields)})", "hand_built")
    for owner, fields in HAND_BUILT_FIELDS.items()
)

# Request ids of flush steps: one-token requests that run after a point's measured steps so that the worker
# hands out the iteration records of those steps.
_GPU_FLUSH_REQUEST_PREFIX = "__bench_flush_"
# How long one point waits for its iteration records: flush steps whose output came back, and seconds. The
# wait starts after the point's measured steps, so it takes nothing from the point deadline.
_GPU_FLUSH_MAX_STEPS = 4
_GPU_FLUSH_TIME_LIMIT_S = 4.0
# Under attention DP the ranks must leave a wait in the same scheduler pass, so what ends a wait whose flush step
# does not come back is a number of passes, which every rank counts alike, and no clock of one rank.
_GPU_FLUSH_MAX_WAIT_PASSES = 64
# The prompt of a flush request: one token of the vocabulary. A flush step is never measured, so the token is
# the same for every flush request and goes through none of the content modes of the measured prompts.
_GPU_FLUSH_TOKEN_ID = 1

# The content salts of computed prefill prefixes start with this. Only these texts are asked for again, each time
# as far as the point at hand reads.
_REAL_SEED_SALT = "__bench_rsc_bp"
# At how many places a text may start to differ from the earlier ones. A dataset in which every conversation opens
# with the same words needs as many as it has prompts for one prefix. After that the check of the hit decides.
_REAL_SEED_TAIL_STARTS = 1000


class _BenchmarkFailure(RuntimeError):
    """The benchmark cannot go on. ``reason`` is the reason word of the failed run, ``detail`` says what happened."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def _no_fetch(address: str, target: str) -> None:
    """The ``fetch`` of ``selfbench_content.load_dataset``: the launcher fetches the dataset, never the engine."""
    raise OSError(f"the engine does not fetch {address}")


@dataclass
class _GpuRecordWait:
    """One point's wait for the iteration records of its measured steps."""

    budget: bench_timing.FlushBudget
    started: float
    flush_request_ids: list[str] = field(default_factory=list)
    # Scheduler passes the wait has seen (``_bench_gpu_wait_step`` calls).
    passes: int = 0


class VllmBenchScheduler(AsyncScheduler):
    running: list[Request]

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        **kwargs,
    ) -> None:
        """Initialize scheduling and the start-up benchmark."""
        super().__init__(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            structured_output_manager=structured_output_manager,
            block_size=block_size,
            hash_block_size=hash_block_size,
            **kwargs,
        )
        self._bench_hash_block_size = block_size if hash_block_size is None else hash_block_size

        dp_rank = self._resolve_dp_rank(vllm_config.parallel_config)
        self._fpm_dp_rank = dp_rank

        self._schedule_times: deque[float] = deque()
        self._last_update_time: float = 0.0
        self._prompt_len_per_req: dict[str, int] = {}
        self._bench_active: bool = False
        self._bench_phase: _BenchPhase = _BenchPhase.IDLE
        self._bench_synchronizer: _BenchmarkSynchronizer | None = None

        self._bench_init(vllm_config)

    @staticmethod
    def _resolve_dp_rank(parallel_config) -> int:
        # ``data_parallel_index`` always holds the true global DP rank of the
        # engine process. For dense (non-MoE) models in external DP mode,
        # vLLM resets ``data_parallel_rank`` to 0 in every child process but
        # preserves ``data_parallel_index`` (see ``vllm/v1/engine/core.py``:
        # ``parallel_config.data_parallel_index = dp_rank`` then
        # ``parallel_config.data_parallel_rank = 0``). Reading the rank field
        # would make every DP child report rank 0, and all but one would find
        # its report file taken.
        dp_rank = getattr(parallel_config, "data_parallel_index", None)
        if dp_rank is None:
            dp_rank = getattr(parallel_config, "data_parallel_rank", 0) or 0
        return dp_rank

    # ------------------------------------------------------------------
    # Overrides
    # ------------------------------------------------------------------

    def has_requests(self) -> bool:
        if self._bench_active:
            return True
        return super().has_requests()

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self._bench_active and self._bench_phase != _BenchPhase.IDLE:
            try:
                output = self._bench_step()
            except Exception as error:
                point = self._bench_current_point
                logger.exception(
                    "Benchmark step failed, cleaning up (benchmark_id=%s)",
                    point.benchmark_id if point is not None else None,
                )
                self._bench_abort(error)
                raise
            if output is not None:
                self._bench_attach_iteration_details(output)
                self.kv_cache_manager.new_step_starts()
                if self.defer_block_free and output.total_num_scheduled_tokens > 0:
                    # Mirror the parent's schedule(): the fence that guards
                    # deferred block frees and CoW retentions advances once
                    # per non-empty step, and update_from_output processes
                    # this output like any other.
                    self.sched_step_seq += 1
                self._update_after_schedule(output)
                try:
                    self._bench_synchronize_output(output)
                except Exception as error:
                    point = self._bench_current_point
                    logger.exception(
                        "Benchmark synchronization failed (benchmark_id=%s)",
                        point.benchmark_id if point is not None else None,
                    )
                    self._bench_abort(error)
                    raise
                # A non-empty hand-built benchmark step leaves schedule() here.
                self._bench_gpu_issue(output)
                self._schedule_times.append(time.monotonic())
                return output

            if self._bench_phase == _BenchPhase.DECODE_SWEEP and self._bench_active_req_ids:
                empty = SchedulerOutput(
                    scheduled_new_reqs=[],
                    scheduled_cached_reqs=CachedRequestData.make_empty(),
                    num_scheduled_tokens={},
                    total_num_scheduled_tokens=0,
                    scheduled_spec_decode_tokens={},
                    scheduled_encoder_inputs={},
                    finished_req_ids=self.finished_req_ids,
                    free_encoder_mm_hashes=[],
                )
                # See _bench_inject_fake_decode for the rationale; the
                # parent scheduler attaches connector metadata to every
                # SchedulerOutput when a connector is configured, so
                # benchmark-built outputs must do the same or the worker
                # asserts on bind_connector_metadata. Use direct
                # attribute access (not getattr-with-default) so a
                # future vLLM bump that drops these attributes from the
                # parent fails loudly instead of being silently masked.
                if self.connector is not None:
                    empty.kv_connector_metadata = self.connector.build_connector_meta(empty)
                if self.ec_connector is not None:
                    empty.ec_connector_metadata = self.ec_connector.build_connector_meta(empty)
                self._update_after_schedule(empty)
                return empty

        return self._schedule_and_record_time(throttle_prefills)

    def _schedule_and_record_time(self, throttle_prefills: bool = False) -> SchedulerOutput:
        """Run the parent's schedule(); during the benchmark, release and stamp a non-empty step."""
        output = super().schedule(throttle_prefills)
        if self._bench_active and output.total_num_scheduled_tokens > 0:
            try:
                self._bench_synchronize_output(output)
            except Exception as error:
                point = self._bench_current_point
                logger.exception(
                    "Benchmark synchronization failed (benchmark_id=%s)",
                    point.benchmark_id if point is not None else None,
                )
                self._bench_abort(error)
                raise
            # A non-empty parent-built step of the benchmark leaves schedule() here.
            self._bench_gpu_issue(output)
            if not self._bench_gpu_is_flush_step(output):
                # A flush step is not timed on the host clock: it takes no stamp here and none at its output.
                self._schedule_times.append(time.monotonic())
        return output

    def make_stats(self, *args, **kwargs):
        """The parent's stats object; during a GPU-timed benchmark it is also kept for a later look.

        vLLM sets the iteration records a dummy batch returned on the object this method has just handed out
        (``EngineCoreProc.execute_dummy_batch``), where ``update_from_output`` never sees them.
        """
        stats = super().make_stats(*args, **kwargs)
        tracker = self._bench_gpu
        if tracker is not None and self._bench_active:
            tracker.remember_stats(stats)
        return stats

    def finish_requests(self, request_ids, finished_status):
        """The parent's ``finish_requests``; when the engine finishes every request, the benchmark ends first.

        vLLM passes ``None`` for "every request" when EngineCore shuts down in abort mode, when it is paused
        with ``abort`` and when its fault recovery empties the scheduler (v1/engine/core.py
        ``EngineCoreProc._handle_shutdown`` and ``pause_scheduler``, v1/fault_tolerance/engine_core_sentinel.py).
        After a shutdown the engine keeps stepping for as long as ``has_requests()`` is true, which the active
        benchmark makes it, so the sweep would run on after the stop. Here the benchmark aborts instead: it
        reports that and hands ``has_requests()`` back to the parent. The benchmark's own calls name their
        requests and never pass ``None``.
        """
        if request_ids is None and self._bench_active:
            try:
                self._bench_abort(
                    RuntimeError("engine_shutdown: the engine finished every request during the benchmark"),
                    shutdown=True,
                )
            except Exception:
                logger.exception("Benchmark abort at engine shutdown failed")
                # Whatever the abort left undone, the engine must be able to leave its loop.
                self._bench_active = False
        return super().finish_requests(request_ids, finished_status)

    def shutdown(self) -> None:
        if self._bench_active and (self._bench_active_req_ids or self._bench_gpu_wait is not None):
            logger.warning(
                "Benchmark interrupted, cleaning up %d requests",
                len(self._bench_active_req_ids),
            )
            self._bench_cleanup_requests()
        if self._bench_synchronizer is not None:
            self._bench_synchronizer.close()
            self._bench_synchronizer = None
        super().shutdown()

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ):
        if not self._bench_active:
            return super().update_from_output(scheduler_output, model_runner_output)
        try:
            return self._update_from_output(scheduler_output, model_runner_output)
        except Exception as error:
            point = self._bench_current_point
            logger.exception(
                "Benchmark output update failed, cleaning up (benchmark_id=%s)",
                point.benchmark_id if point is not None else None,
            )
            self._bench_abort(error)
            raise

    def _update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ):
        """Process a step's output; a pass of the point that is measured is noted with its host interval."""
        model_output_arrival = time.monotonic() if scheduler_output.total_num_scheduled_tokens > 0 else 0.0
        result = super().update_from_output(scheduler_output, model_runner_output)

        if scheduler_output.total_num_scheduled_tokens > 0:
            # Every non-empty step of the benchmark is processed here.
            gpu_ordinal = self._bench_gpu_complete(model_runner_output)
            # A flush step is not a step of the sweep. How many of them a point needs depends on when the
            # worker hands out iteration records, so a flush step took no schedule stamp, takes no forward
            # index, enters no warm-up record and is never a sample, whenever its output arrives.
            if not self._bench_gpu_is_flush_step(scheduler_output):
                t_sched = self._schedule_times.popleft() if self._schedule_times else None
                scheduled = self._extract_scheduled(scheduler_output)
                forward_index = self._bench_forward_index
                self._bench_forward_index += 1
                self._bench_observe_warmup(scheduled)
                if self._bench_should_record_scheduled(scheduled):
                    # Steady-state sample of a decode point. Under async
                    # scheduling its schedule() ran while the admission step was
                    # still on the GPU, so the narrow schedule->output span would
                    # also count that wait. The inter-update period is the step
                    # (module docstring, "wall_time").
                    steady = self._bench_steady_pass_expected()
                    # Older vLLM versions may not expose this optional output
                    # field. Absence is unknown, never evidence of eager mode.
                    stats = getattr(model_runner_output, "cudagraph_stats", None)
                    record = bench_record.pass_record(
                        start=self._last_update_time if steady else t_sched,
                        end=model_output_arrival,
                        basis=bench_record.BASIS_INTER_OUTPUT if steady else bench_record.BASIS_SCHEDULE_TO_OUTPUT,
                        forward_index=forward_index,
                        scheduled=msgspec.structs.asdict(scheduled),
                        graph=_bench_observed_cudagraph(stats),
                    )
                    self._bench_current_passes.append((record, gpu_ordinal))
            self._last_update_time = model_output_arrival
        else:
            self._last_update_time = 0.0

        self._cleanup_finished(scheduler_output)
        return result

    # ------------------------------------------------------------------
    # Metric extraction (single-pass with WelfordAccumulator, no lists)
    # ------------------------------------------------------------------

    def _extract_scheduled(self, output: SchedulerOutput) -> ScheduledRequestMetrics:
        new_reqs: list[NewRequestData] = output.scheduled_new_reqs
        cached: CachedRequestData = output.scheduled_cached_reqs
        num_scheduled = output.num_scheduled_tokens

        num_prefill = 0
        sum_prefill_tokens = 0
        prefill_lengths = WelfordAccumulator()
        sum_prefill_kv_tokens = 0
        decode_kv = WelfordAccumulator()

        for req in new_reqs:
            if self._bench_new_request_counts_as_decode(req.req_id):
                decode_kv.add(req.num_computed_tokens)
                continue
            num_prefill += 1
            sum_prefill_tokens += num_scheduled.get(req.req_id, 0)
            prompt_len = len(req.prompt_token_ids) if req.prompt_token_ids else 0
            prefill_lengths.add(prompt_len)
            sum_prefill_kv_tokens += req.num_computed_tokens
            self._prompt_len_per_req[req.req_id] = prompt_len

        for i, req_id in enumerate(cached.req_ids):
            if cached.is_context_phase(req_id):
                num_prefill += 1
                sum_prefill_tokens += num_scheduled.get(req_id, 0)
                prefill_lengths.add(self._prompt_len_per_req.get(req_id, 0))
                sum_prefill_kv_tokens += cached.num_computed_tokens[i]
            else:
                decode_kv.add(cached.num_computed_tokens[i])

        return ScheduledRequestMetrics(
            num_prefill_requests=num_prefill,
            sum_prefill_tokens=sum_prefill_tokens,
            var_prefill_length=prefill_lengths.variance(),
            sum_prefill_kv_tokens=sum_prefill_kv_tokens,
            num_decode_requests=decode_kv.n,
            sum_decode_kv_tokens=decode_kv.s,
            var_decode_kv_tokens=decode_kv.variance(),
        )

    def _bench_new_request_counts_as_decode(self, req_id: str) -> bool:
        """Synthetic decode benchmark requests register as new requests."""
        return (
            self._bench_active
            and self._bench_phase == _BenchPhase.DECODE_SWEEP
            and req_id in self._bench_active_req_ids
        )

    def _bench_steady_pass_expected(self) -> bool:
        """True when the pass about to be recorded is a steady-state sample.

        The admission pass of a decode point is already in
        ``_bench_current_passes``, so the update being processed belongs to
        the steady step. ``_last_update_time`` is the admission step's
        arrival: the steady step is dispatched by the first ``schedule()``
        call after the admission step, so the two updates are adjacent in
        the engine's FIFO and the empty-step zeroing of
        ``_last_update_time`` (empty outputs DO flow through
        ``update_from_output``) can only happen after the steady update.
        Should that adjacency ever break, the ``> 0`` guard fails closed
        to the narrow window instead of recording a garbage timestamp; the
        launcher refuses such a pass by its basis.
        """
        point = self._bench_current_point
        return (
            point is not None
            and point.point_type == contract.PHASE_DECODE
            and self._bench_expected_passes > 1
            and len(self._bench_current_passes) >= 1
            and self._last_update_time > 0
        )

    def _bench_should_record_scheduled(self, scheduled: ScheduledRequestMetrics) -> bool:
        point = self._bench_current_point
        if point is None or self._bench_gpu_wait is not None:
            # No point is open, or its measured steps are over and it waits for their iteration records:
            # what runs now is a flush step, or the late output of a step past the point deadline.
            return False
        if point.point_type == "prefill":
            return scheduled.num_prefill_requests > 0
        return scheduled.num_decode_requests > 0

    # ------------------------------------------------------------------
    # State cleanup
    # ------------------------------------------------------------------

    def _cleanup_finished(self, output: SchedulerOutput) -> None:
        for req_id in output.finished_req_ids:
            self._prompt_len_per_req.pop(req_id, None)

    # ------------------------------------------------------------------
    # GPU iteration timing (vllmbench_timing)
    # ------------------------------------------------------------------

    def _bench_gpu_decide(self, vllm_config: VllmConfig) -> None:
        """Decide the timing source of the run, as the launcher did before it built the engine.

        Also notes whether the parent's ``schedule()`` gives its steps iteration details, so that the
        hand-built steps get them under the same conditions (v1/core/sched/scheduler.py ``Scheduler.schedule``).
        A run that requires GPU timing which vLLM does not offer is refused.
        """
        config = self._bench_config
        collect_stats = bool(getattr(self, "collect_stats", False))
        decision = bench_timing.decide_timing_source(
            config.clock,
            getattr(vllm, "__version__", None),
            collect_stats=collect_stats,
            **bench_timing.gate_facts(vllm_config),
        )
        if decision.reason == bench_timing.REASON_DISABLED_BY_FLAG and config.clock_reason is not None:
            # The launcher took the host clock itself, and it knows why.
            decision = replace(decision, reason=config.clock_reason)
        self._bench_gpu_decision = decision
        observability = getattr(vllm_config, "observability_config", None)
        self._bench_details_workload = bool(getattr(observability, "enable_logging_iteration_details", False))
        profiler = getattr(getattr(vllm_config, "profiler_config", None), "profiler", None)
        self._bench_details_on = IterationDetails is not None and (
            (collect_stats and self._bench_details_workload) or profiler is not None
        )
        self._bench_gpu_require_available()

    def _bench_gpu_require_available(self) -> None:
        """Fail a run that requires GPU timing (``cuda-event``) on a rank that takes none."""
        decision = self._bench_gpu_decision
        if bench_timing.timing_failure(decision) is not None:
            raise _BenchmarkFailure(rules.REASON_GPU_TIMING_UNAVAILABLE, str(decision.reason))

    def _bench_attach_iteration_details(self, output: SchedulerOutput) -> None:
        """Give a hand-built step the iteration details the parent's ``schedule()`` gives its own steps.

        With details, vLLM's output worker times the step with CUDA events and returns a record that echoes
        them. Without details on one step of a GPU-timed run the worker leaves that step untimed, and the
        record of every later step would be paired with the wrong step. The counts and the workload are those
        of ``_extract_scheduled`` for this output, the classification of the step's record: the requests a
        decode point admits as new are decode requests.
        """
        if not self._bench_details_on or output.total_num_scheduled_tokens <= 0:
            return
        if getattr(output, "iteration_details", None) is not None:
            return
        scheduled = self._extract_scheduled(output)
        details = IterationDetails(
            num_prefill_requests=scheduled.num_prefill_requests,
            num_prefill_tokens=scheduled.sum_prefill_tokens,
            num_decode_requests=scheduled.num_decode_requests,
            num_decode_tokens=output.total_num_scheduled_tokens - scheduled.sum_prefill_tokens,
        )
        if self._bench_details_workload:
            details.scheduled_workload = ScheduledWorkload(
                sum_prefill_kv_tokens=scheduled.sum_prefill_kv_tokens,
                var_prefill_length=scheduled.var_prefill_length,
                sum_decode_kv_tokens=scheduled.sum_decode_kv_tokens,
                var_decode_kv_tokens=scheduled.var_decode_kv_tokens,
            )
        output.iteration_details = details

    def _bench_gpu_issue(self, output: SchedulerOutput) -> None:
        """Tell the tracker that a non-empty step of the benchmark leaves ``schedule()``."""
        tracker = self._bench_gpu
        if tracker is not None and output.total_num_scheduled_tokens > 0:
            tracker.issue(getattr(output, "iteration_details", None))

    def _bench_gpu_complete(self, model_runner_output: ModelRunnerOutput) -> int | None:
        """Hand the tracker the records that came with a non-empty step's output; the step's ordinal."""
        tracker = self._bench_gpu
        if tracker is None:
            return None
        return tracker.complete(getattr(model_runner_output, "iteration_records", None))

    def _bench_gpu_is_flush_step(self, output: SchedulerOutput) -> bool:
        """Whether a step runs a flush request. A flush request has one token and is scheduled once, as new."""
        if self._bench_gpu is None:
            return False
        return any(request.req_id.startswith(_GPU_FLUSH_REQUEST_PREFIX) for request in output.scheduled_new_reqs)

    def _bench_gpu_invalid_reason(self) -> str | None:
        tracker = self._bench_gpu
        return None if tracker is None else tracker.invalid_reason

    def _bench_gpu_check(self) -> None:
        """Fail the run once GPU timing became invalid.

        The rows that were handed over carry a GPU time and the run has one clock, so it cannot go on without
        one, whatever clock was asked for.
        """
        reason = self._bench_gpu_invalid_reason()
        if reason is not None:
            raise _BenchmarkFailure(rules.REASON_GPU_TIMING_INVALID, reason)

    def _bench_gpu_peer_invalid(self, reason: str | None) -> None:
        """Take the group's view of GPU timing: when it is invalid on any rank, it is invalid on this one."""
        tracker = self._bench_gpu
        if reason is not None and tracker is not None and tracker.valid:
            self._bench_peer_failed = True
            tracker.invalidate(reason)
        self._bench_gpu_check()

    def _bench_gpu_follow_group(self, common_capacity: _BenchmarkCapacityEnvelope) -> None:
        """Give GPU timing up when the capacity exchange found a rank of the group without it.

        Called once, right after the exchange and before the first step. A rank that times on the GPU takes
        flush steps that a rank on the host clock does not take, so the group can share one clock only. No
        step was issued yet, so this rank becomes what its peer is, a rank that never timed on the GPU: its
        decision says that GPU timing is unavailable, with a reason that names the peer, and its tracker goes.
        From here on it takes no flush step and records no GPU time. GPU timing that fails during the run is
        another case: the run then ends (``_bench_gpu_check``). A run that requires GPU timing (``cuda-event``)
        fails here.
        """
        if self._bench_gpu is None or common_capacity.gpu_timing_enabled:
            return
        self._bench_gpu_decision = bench_timing.give_up_gpu_timing(
            self._bench_gpu_decision, f"rank {common_capacity.gpu_timing_off_rank}: gpu_timing_unavailable"
        )
        self._bench_gpu = None
        self._bench_gpu_require_available()
        logger.warning(
            "GPU iteration timing is given up for this run (%s); the benchmark runs on the host clock",
            self._bench_gpu_decision.reason,
        )

    def _bench_gpu_begin_wait(self) -> bool:
        """Start the wait of the current point for the iteration records of its measured steps.

        Called when the outputs of the point's measured steps are in, or its deadline has passed. vLLM's
        worker hands out the record of a step with the first reply it builds after the step's end event has
        completed: the step's own reply or a later one. The last measured step of a point may therefore have
        no record yet. The point's requests are retired, and one-token requests run through the parent's
        ``schedule()`` until the records have arrived (``_bench_gpu_wait_step``). One mechanism serves
        prefill and decode points: a flush step costs the same for every point, needs no KV headroom and no
        room below ``max_model_len``, and works on every KV layout.

        Returns False when there is nothing to wait for: no GPU timing, a warm-up replica whose result is
        discarded, and for a single rank a point without a recorded sample or records that are all there.
        Under attention DP every rank must take the same steps in the same scheduler pass, because a forward
        pass is a collective of all ranks. What a rank does there depends on nothing of its own: it waits
        although its records are there, and although it recorded no sample before the point deadline.
        """
        tracker = self._bench_gpu
        if tracker is None:
            return False
        point = self._bench_current_point
        if point is None or EAGER_WARMUP_REASON in point.sample_reasons:
            return False
        ordinals = [ordinal for _, ordinal in self._bench_current_passes]
        tracker.poll()
        self._bench_gpu_check()
        single_rank = self._bench_dp_size == 1
        if single_rank and tracker.settled(ordinals):
            return False
        self._bench_cleanup_requests()
        self._bench_gpu_wait = _GpuRecordWait(
            budget=bench_timing.FlushBudget(
                tracker,
                ordinals,
                # Under attention DP every rank issues exactly one flush step and decides when it is over.
                max_steps=_GPU_FLUSH_MAX_STEPS if single_rank else 1,
                time_limit_s=_GPU_FLUSH_TIME_LIMIT_S,
            ),
            started=time.monotonic(),
        )
        self._bench_gpu_inject_flush()
        return True

    def _bench_gpu_inject_flush(self) -> None:
        """Enqueue one flush request: one prompt token, one output token, scheduled by the parent.

        The prompt is one fixed token and not a synthetic prompt of the content mode: with dataset text
        every new salt costs a tokenizer pass or a cached chain, and the wait's time limit is already running.
        """
        wait = self._bench_gpu_wait
        assert wait is not None
        req_id = f"{_GPU_FLUSH_REQUEST_PREFIX}{self._bench_gpu_flush_seq}"
        self._bench_gpu_flush_seq += 1
        self.add_request(
            Request(
                request_id=req_id,
                prompt_token_ids=[_GPU_FLUSH_TOKEN_ID],
                sampling_params=SamplingParams(max_tokens=1),
                pooling_params=None,
                block_hasher=self._bench_block_hasher,
                cache_salt=req_id,
            )
        )
        wait.flush_request_ids.append(req_id)

    def _bench_gpu_retire_flush(self) -> None:
        """End the wait of the current point and retire a flush request that is still alive."""
        wait = self._bench_gpu_wait
        if wait is None:
            return
        self._bench_gpu_wait = None
        self._bench_finish_requests([req_id for req_id in wait.flush_request_ids if req_id in self.requests])
        steps = len(wait.flush_request_ids)
        self._bench_gpu_flush_steps[steps] = self._bench_gpu_flush_steps.get(steps, 0) + 1
        self._bench_gpu_wait_seconds += time.monotonic() - wait.started

    def _bench_gpu_wait_step(self) -> None:
        """One scheduler pass of a point that waits for its iteration records.

        While a flush request is alive the pass is left to the parent's ``schedule()``, which runs it. When
        it is over, a single rank issues the next flush step until the records are there or the bound of
        ``FlushBudget`` is reached; its wait then ends once every step it issued has handed its output back,
        so that no late output lands in the next point. Under attention DP every rank waits for its one flush
        step, whatever its own records and its own clock say, and the state after that step decides: the
        time limit of ``FlushBudget`` makes a rank's GPU timing invalid there and never moves the pass in
        which the rank leaves. Then the point is saved with its GPU times. A wait that ends without the
        records makes GPU timing invalid and fails the run.
        """
        wait = self._bench_gpu_wait
        tracker = self._bench_gpu
        assert wait is not None and tracker is not None
        wait.passes += 1
        verdict = wait.budget.check()
        alive = any(req_id in self.requests for req_id in wait.flush_request_ids)
        if self._bench_dp_size == 1:
            if verdict == bench_timing.FLUSH_KEEP_FLUSHING:
                if not alive:
                    self._bench_gpu_inject_flush()
                return
            if tracker.issued_steps > tracker.completed_steps:
                # The records are there while a step that was issued is still in flight, or GPU timing is over.
                # A flush request that the parent never scheduled is retired below without a wait.
                self._bench_gpu_check()
                return
        elif alive and wait.passes <= _GPU_FLUSH_MAX_WAIT_PASSES:
            return
        elif verdict == bench_timing.FLUSH_KEEP_FLUSHING:
            tracker.invalidate("flush_step_without_output")
        self._bench_gpu_retire_flush()
        self._bench_gpu_check()
        self._bench_save_current_point()
        self._bench_cleanup_requests()
        if self._bench_transition_to_timeout_done():
            return
        self._bench_drain_pending = True

    def _bench_gpu_end(self) -> dict[str, Any]:
        """``timing`` of the ``end`` payload: how GPU timing ended on this rank, and how its records arrived."""
        tracker = self._bench_gpu
        if tracker is None:
            return {
                "status": bench_timing.STATUS_UNAVAILABLE,
                "reason": self._bench_gpu_decision.reason,
                "counters": None,
                "delivery_lag_steps": None,
                "flush": None,
            }
        flush_steps = self._bench_gpu_flush_steps
        return {
            "status": bench_timing.STATUS_COMPLETE if tracker.valid else bench_timing.STATUS_INVALID,
            "reason": tracker.invalid_reason,
            "counters": tracker.counters(),
            "delivery_lag_steps": {str(lag): count for lag, count in tracker.delivery_lags().items()},
            "flush": {
                "points": sum(flush_steps.values()),
                "steps": sum(steps * count for steps, count in flush_steps.items()),
                "steps_per_point": {str(steps): count for steps, count in sorted(flush_steps.items())},
                "seconds": round(self._bench_gpu_wait_seconds, 6),
            },
        }

    def _bench_gpu_iterations(self, point: BenchmarkPoint, ordinals: Sequence[int]) -> list[tuple[int, float]] | None:
        """Index and time (ms) of vLLM's iteration record of each measured step, or None on the host clock."""
        tracker = self._bench_gpu
        if tracker is None:
            return None
        if not tracker.settled(ordinals):
            # A guard: the wait of the point ends with its records or fails the run.
            tracker.invalidate(f"point_without_gpu_time:benchmark_id={point.benchmark_id}")
        self._bench_gpu_check()
        return [(tracker.iteration_index(ordinal), tracker.elapsed_ms(ordinal)) for ordinal in ordinals]

    # ------------------------------------------------------------------
    # Benchmark mode
    # ------------------------------------------------------------------

    # The benchmark config, and the writer of this rank's reports while the benchmark is active.
    _bench_config: BenchmarkConfig
    _bench_reports: ReportWriter | None = None
    # The process that started this engine, None for an engine that runs in the launcher itself.
    _bench_launcher_pid: int | None = None

    # GPU iteration timing (``vllmbench_timing``). The decision is made in ``_bench_start``; an attention-DP rank
    # replaces it once, before its first step, when it gives GPU timing up for its group
    # (``_bench_gpu_follow_group``). The tracker exists exactly when the decision enables GPU timing; it sees
    # every non-empty step of the benchmark.
    _bench_gpu_decision: bench_timing.TimingDecision
    _bench_gpu: bench_timing.IterationTracker | None = None
    # Whether a hand-built step gets iteration details, and whether they carry the scheduled workload: the
    # conditions under which the parent's schedule() gives its own steps the two.
    _bench_details_on: bool = False
    _bench_details_workload: bool = False
    # The wait of the current point for the iteration records of its measured steps, or None.
    _bench_gpu_wait: _GpuRecordWait | None = None
    _bench_gpu_flush_seq: int = 0
    # Diagnostics: flush steps a waiting point issued -> number of points, and the seconds all waits took.
    _bench_gpu_flush_steps: dict[int, int]
    _bench_gpu_wait_seconds: float = 0.0

    # What the run is, settled when the engine starts: how decode contexts are warmed (a strategy of
    # ``vllmbench_grid``) or why they are not, whether a cached prefill prefix is computed, where the token ids of
    # the prompts come from, and how recurrent states of decode requests come to exist.
    _bench_strategy: str = bench_grid.STRATEGY_NONE
    _bench_skip_reason: str | None = None
    _bench_real_prefix: bool = False
    _bench_content_source: str = contract.CONTENT_SEEDED_TOKEN_IDS
    _bench_content_seed: str = "0"
    _bench_random_kda: bool = False
    _bench_hybrid_live_state: bool = False

    # The plan of the run, None until the first pass, and three of its inputs that every step reads.
    _bench_plan: bench_grid.Plan | None = None
    _bench_cache: Mapping[str, Any]
    _bench_max_model_len: int
    _bench_repeats: int = bench_grid.DEFAULT_DECODE_REPEATS

    # The point that was taken from the queue and is neither saved nor discarded: what a failure is about.
    _bench_open_point: BenchmarkPoint | None = None
    _bench_current_point: BenchmarkPoint | None = None
    # Set when the failure of this rank came from its peers.
    _bench_peer_failed: bool = False
    _bench_prompt_evidence: dict | None = None
    _bench_forward_index: int = 0
    _bench_completed_points: int = 0
    _bench_warmup_evidence: list[_BenchmarkWarmupEvidence]
    _bench_active_warmup: _BenchmarkWarmupEvidence | None = None
    _bench_eager_warmup: _BenchmarkWarmupEvidence | None = None

    def _bench_init(self, vllm_config: VllmConfig) -> None:
        """Start the benchmark this engine was built for, if any, and report what the engine is.

        Any error ends the engine start. Its text stays in the log of this process, so the launcher gets it as
        a report.
        """
        benchmark = get_benchmark_config(vllm_config.additional_config)
        if not benchmark:
            return
        self._bench_config = BenchmarkConfig.from_dict(benchmark)
        reports = ReportWriter(self._bench_config.reports, self._bench_config.run_id, self._fpm_dp_rank)
        try:
            reports.write("facts", self._bench_start(vllm_config))
        except Exception as error:
            reason, text = contract.REASON_ENGINE_REFUSED, f"{type(error).__name__}: {error}"
            if isinstance(error, _BenchmarkFailure):
                reason, text = error.reason, error.detail
            try:
                reports.write("refused", {"reason": reason, "text": text})
                reports.close()
            except Exception:
                # The error below ends the engine start and is what the log must show last.
                logger.exception("Failed to report why the benchmark does not start")
            raise
        self._bench_reports = reports
        # Not ``os.getppid()``: when the launcher was killed while the engine was built, that is another process by now.
        launcher = multiprocessing.parent_process()
        self._bench_launcher_pid = None if launcher is None else launcher.pid
        self._bench_active = True

    def _bench_start(self, vllm_config: VllmConfig) -> dict[str, Any]:
        """Settle what the run is and initialise the state machine; the payload of the ``facts`` report."""
        request = self._bench_config.request
        options = request["engine"]["options"].get(rules.BACKEND) or {}
        self._bench_phases: list[str] = request["workload"]["phases"]
        self._bench_content_seed = request["content"]["seed"]
        threshold = options.get("repeat_threshold_tokens")
        self._bench_repeat_threshold = rules.DEFAULT_REPEAT_THRESHOLD_TOKENS if threshold is None else threshold
        recurrent_state = options.get("recurrent_state") or rules.STATE_NATIVE
        self._bench_random_kda = recurrent_state == rules.STATE_RANDOM
        self._bench_hybrid_live_state = recurrent_state == rules.STATE_HYBRID_LIVE
        parallel_config = vllm_config.parallel_config
        if self._bench_random_kda and parallel_config.worker_cls != RANDOM_KDA_WORKER:
            raise ValueError("Random KDA benchmarking requires BenchmarkWorker on every rank")

        if contract.PHASE_DECODE in self._bench_phases:
            if vllm_config.speculative_config is not None:
                raise ValueError(
                    "decode self-benchmarking does not yet support speculative "
                    "decoding because its CUDA graph key also depends on the "
                    "decode query length"
                )
            if parallel_config.pipeline_parallel_size > 1:
                raise ValueError(
                    "decode self-benchmarking does not yet support pipeline "
                    "parallelism: the steady-state step neither returns sampled "
                    "tokens through new_token_ids (required by non-last PP "
                    "stages) nor honors the pp_size decode cadence"
                )

        self._bench_gpu_decide(vllm_config)

        self._bench_reset_state()
        self._bench_phase = _BenchPhase.HOLD
        self._bench_dp_size = parallel_config.data_parallel_size
        self._bench_gpu = (
            # Only an engine with data-parallel ranks runs dummy batches, whose records carry no step.
            bench_timing.IterationTracker(allow_dummy=self._bench_dp_size > 1)
            if self._bench_gpu_decision.enabled
            else None
        )

        # Build block_hasher so benchmark requests work with prefix caching.
        if self.cache_config.enable_prefix_caching:
            caching_hash_fn = get_hash_fn_by_name(self.cache_config.prefix_caching_hash_algo)
            init_none_hash(caching_hash_fn)
            # vLLM 0.33 and later hash the drafter's lookahead tokens too.
            hash_lookahead = getattr(vllm_config, "num_hash_lookahead_tokens", 0)
            self._bench_block_hasher = get_request_block_hasher(
                self._bench_hash_block_size,
                caching_hash_fn,
                **({"num_hash_lookahead_tokens": hash_lookahead} if hash_lookahead else {}),
            )
        else:
            self._bench_block_hasher = None

        try:
            facts = self._bench_read_facts(vllm_config)
        except Exception as error:
            raise _BenchmarkFailure(rules.REASON_ENGINE_FACTS_UNREADABLE, f"{type(error).__name__}: {error}") from error
        logger.info(
            "Benchmark enabled: phases=%s strategy=%s skip_reason=%s content=%s graph=%s",
            self._bench_phases,
            self._bench_strategy,
            self._bench_skip_reason,
            self._bench_content_source,
            self._bench_graph,
        )
        if self._bench_gpu is not None:
            logger.info("Benchmark timing source: vLLM's GPU iteration records; the host clock is recorded beside it")
        else:
            logger.info("Benchmark timing source: the host clock (%s)", self._bench_gpu_decision.reason)

        if self._bench_dp_size > 1:
            self._bench_synchronizer = _BenchmarkSynchronizer(
                dp_rank=self._fpm_dp_rank,
                dp_size=self._bench_dp_size,
                timeout=_BenchmarkSynchronizer.MAX_SYNC_TIMEOUT_SECONDS,
                endpoint=self._bench_config.sync_endpoint,
                run_id=self._bench_config.run_id,
            )
            logger.info(
                "Attention-DP benchmark synchronization enabled: rank=%d size=%d endpoint=%s",
                self._fpm_dp_rank,
                self._bench_dp_size,
                self._bench_config.sync_endpoint,
            )

        # Started last so an error above never leaves the
        # engine-core process with automatic gen2 collection disabled.
        import vllmbench_worker as _fpm_gc_policy

        gc_config = self._bench_config.gc
        _fpm_gc_policy.start_gc_policy(gc_config["policy"], gc_config["freeze_interval_seconds"])
        return facts

    def _bench_reset_state(self) -> None:
        """The state machine before the first pass: nothing is planned, injected or measured."""
        self._bench_grid: deque[BenchmarkPoint] = deque()
        self._bench_expected_points = 0
        self._bench_current_passes: list[tuple[dict, int | None]] = []
        self._bench_warmup_evidence = []
        self._bench_active_req_ids: set[str] = set()
        self._bench_seq = 0
        self._bench_drain_pending = False
        self._bench_prefix_cache_cleared = False
        # When the launcher released the run; the start of ``elapsed_seconds``.
        self._bench_go_monotonic: float | None = None
        self._bench_sync_pending = False
        self._bench_stop_requested = False
        self._bench_point_deadline = 0.0
        # Steady-state decode measurement (see _bench_make_steady_step):
        # how many extra production-shaped steps remain to dispatch for the
        # current point, and how many passes the point must collect before it
        # is saved (decode: admission + steady = 2; prefill: 1).
        self._bench_extra_steps_left = 0
        self._bench_expected_passes = 1
        self._bench_admission_kv_tokens = 0
        self._bench_point_result_timeout_seconds = float(_BenchmarkSynchronizer.MAX_SYNC_TIMEOUT_SECONDS) * 0.8

        self._kvwarm_plan = {}
        self._kvwarm_meta: dict[str, Any] = {
            "stages": [],
            "points_real_kv": 0,
            "points_fake_fallback": 0,
            "points_gate_skipped": 0,
        }
        self._kvwarm_chain_ids: list = []
        self._kvwarm_chain_prompts: dict = {}
        self._kvwarm_borrowed_ids: set = set()
        self._kvwarm_stage_batch = None
        self._kvwarm_building = False
        self._kvwarm_seq = 0
        self._kvwarm_token_cache = {}
        self._bench_gpu_flush_steps = {}

    def _bench_read_facts(self, vllm_config: VllmConfig) -> dict[str, Any]:
        """Read what this engine is, settle what depends on it, and return the payload of the ``facts`` report."""
        request = self._bench_config.request
        model_config = vllm_config.model_config
        self._bench_graph = bench_engine.graph_block(vllm_config.compilation_config)
        # Vocabulary bound of the synthetic token ids (see _bench_synthetic_token_ids).
        self._bench_vocab_size = int(model_config.get_vocab_size())
        if self._bench_vocab_size < 2:
            raise ValueError(f"the model has a vocabulary of {self._bench_vocab_size} tokens")
        has_expert_layers = rules.has_expert_layers(model_config.hf_config, model_config.hf_text_config)
        has_state_layers = bool(self._kvwarm_state_layer_groups())
        self._bench_strategy, self._bench_skip_reason = self._kvwarm_settle_strategy(has_expert_layers)
        self._kvwarm_native = self._bench_strategy == bench_grid.STRATEGY_NATIVE
        if self._bench_hybrid_live_state and self._bench_strategy != bench_grid.STRATEGY_SHARED:
            # Only a request that borrows a chain copies its live state.
            logger.info(
                "KVWARM: the option recurrent_state = hybrid_live is unused (strategy %s)", self._bench_strategy
            )
            self._bench_hybrid_live_state = False
        self._bench_real_prefix = (
            rules.prefill_prefix(request, has_state_layers=has_state_layers) == contract.STATE_REAL
        )
        self._bench_content_source = rules.content_source(
            request, has_expert_layers=has_expert_layers, strategy=self._bench_strategy
        )
        recurrent_state = (
            rules.STATE_RANDOM
            if self._bench_random_kda
            else rules.STATE_HYBRID_LIVE
            if self._bench_hybrid_live_state
            else rules.STATE_NATIVE
        )
        return {
            "limits": {
                "max_model_len": int(self.max_model_len),
                "max_num_scheduled_tokens": int(self.max_num_scheduled_tokens),
                "max_num_running_reqs": int(self.max_num_running_reqs),
                "num_gpu_blocks": int(self.cache_config.num_gpu_blocks),
            },
            "block_tokens": int(self.block_size),
            "vocab_size": self._bench_vocab_size,
            "engine": bench_engine.snapshot(
                vllm_config,
                self.kv_cache_manager.kv_cache_config,
                graph=self._bench_graph,
                recurrent_state=bench_engine.recurrent_state_block(recurrent_state),
                has_expert_layers=has_expert_layers,
                has_state_layers=has_state_layers,
            ),
            "timing": self._bench_timing_report(),
        }

    def _bench_timing_report(self) -> dict[str, Any]:
        return {"enabled": self._bench_gpu_decision.enabled, "reason": self._bench_gpu_decision.reason}

    def _bench_report(self, kind: str, payload: dict[str, Any]) -> None:
        assert self._bench_reports is not None
        self._bench_reports.write(kind, payload)

    @contextlib.contextmanager
    def _bench_peer_exchange(self) -> Iterator[None]:
        """Around every call of the synchronizer: what it raises is about the group and not about this rank."""
        try:
            yield
        except Exception:
            self._bench_peer_failed = True
            raise

    # -- The plan and the hold -------------------------------------------

    def _bench_hit_unit(self) -> int:
        """The unit of a hit in vLLM's prefix cache, in tokens, as vLLM's coordinator settled it.

        It is the hash block for a layout with one KV group, and where vLLM also finds hits that end inside a block
        of a group. Any other layout with several groups (DeepSeek-V4) hits whole scheduler blocks only, and its
        hash block is much smaller.
        """
        managers = self.kv_cache_manager.coordinator.single_type_managers
        return int(managers[0].cache_hit_alignment_tokens if managers else self.block_size)

    def _bench_planning_blocks(self) -> dict[str, Any]:
        """What this engine gives to the planning of the points (``vllmbench_grid.PLANNING_KEYS``)."""
        available_blocks = self._bench_available_blocks()
        proof_tokens = self._bench_prefix_proof_tokens()
        graph = self._bench_graph
        return {
            "limits": {
                "max_model_len": int(self.max_model_len),
                "max_num_scheduled_tokens": int(self.max_num_scheduled_tokens),
                "max_num_running_reqs": int(self.max_num_running_reqs),
                "usable_blocks_without_watermark": available_blocks,
                "usable_blocks_with_watermark": max(0, available_blocks - self.kv_cache_manager.watermark_blocks),
            },
            "cache": {
                "block_tokens": int(self.block_size),
                "hash_block_tokens": self._bench_hit_unit(),
                "cache_block_tokens": int(self.cache_config.block_size),
                "prefix_caching": bool(self.cache_config.enable_prefix_caching),
                "lookahead_tokens": int(self.num_lookahead_tokens),
                "prefix_proof_tokens": proof_tokens,
                # Cached single-token admissions are padded even without EAGLE hashes.
                "minimum_tail_tokens": max(proof_tokens, 1 if self.num_spec_tokens > 0 else 0),
                "long_prefill_token_threshold": int(self.scheduler_config.long_prefill_token_threshold),
                "block_aligned_split": bool(self.need_mamba_block_aligned_split),
                "managers": [
                    self._bench_manager_block(manager)
                    for manager in self.kv_cache_manager.coordinator.single_type_managers
                ],
            },
            "graphs": {
                "prefill_mode": graph["prefill_mode"],
                "decode_mode": graph["decode_mode"],
                "prefill_sizes": list(graph["prefill_capture_sizes"]),
                "decode_sizes": list(graph["decode_capture_sizes"]),
            },
            "splits": None,
            "warmup": {"strategy": self._bench_strategy, "skip_reason": self._bench_skip_reason},
        }

    def _bench_manager_block(self, manager: Any) -> dict[str, Any]:
        """What the block arithmetic of the grid needs of one KV-cache manager."""
        block_size = getattr(manager, "block_size", None)
        speculative_blocks = getattr(manager, "num_speculative_blocks", 0)
        state_role = None
        if self._kvwarm_random_state_manager(manager):
            state_role = bench_grid.STATE_ROLE_RANDOM
        elif self._kvwarm_live_state_manager(manager):
            state_role = bench_grid.STATE_ROLE_HYBRID_LIVE
        return {
            "type": type(manager).__name__,
            "block_tokens": block_size if isinstance(block_size, int) and block_size > 0 else None,
            "cross_attention": isinstance(manager, CrossAttentionManager),
            "admission_cap": self._kvwarm_admission_cap(manager),
            "ring_blocks": (
                self._kvwarm_ring_blocks(manager) if self._kvwarm_circular_table_manager(manager) else None
            ),
            "mamba_mode": _kv_manager_mamba_cache_mode(manager),
            "checkpoint_blocks": _kv_manager_checkpoint_blocks(manager),
            "speculative_blocks": speculative_blocks if isinstance(speculative_blocks, int) else 0,
            "state_role": state_role,
        }

    def _bench_make_local_capacity(self, planning: Mapping[str, Any]) -> _BenchmarkCapacityEnvelope:
        """The limits of this rank, and a digest of everything else its plan is made from."""
        inputs = bench_grid.grid_inputs(self._bench_config.request, planning)
        invariants = {key: inputs[key] for key in ("cache", "graphs", "warmup", "workload")}
        encoded = json.dumps(invariants, sort_keys=True, separators=(",", ":")).encode()
        return _BenchmarkCapacityEnvelope(
            **planning["limits"],
            grid_invariants_digest=hashlib.sha256(encoded).hexdigest(),
            # What this rank's vLLM and engine config made of the requested clock. A group whose ranks differ in
            # it runs on the host clock, or fails when the run requires GPU timing (``_bench_gpu_follow_group``).
            gpu_timing_enabled=self._bench_gpu_decision.enabled,
        )

    def _bench_runs_whole(self, new_tokens: int, cached_tokens: int) -> bool:
        """Whether vLLM runs a waiting request of a hybrid layout in one step, by its own split rule.

        A copied block-only rule misses finer KDA prefix checkpoints (e.g. a 192-token prompt with a 128-token
        prefix-match unit runs 128+64), so the installed engine is asked. Only lengths are read there: no prompt
        is made for every candidate, including million-token contexts.
        """
        tokens = new_tokens + cached_tokens
        request = cast(
            Request,
            SimpleNamespace(
                num_computed_tokens=0, num_prompt_tokens=tokens, num_tokens=tokens, shared_prefix_boundary=0
            ),
        )
        scheduled = self._mamba_block_aligned_split(request, new_tokens, num_new_local_computed_tokens=cached_tokens)
        return scheduled == new_tokens

    def _bench_plan_points(self, planning: dict[str, Any]) -> bench_grid.Plan:
        """Plan the points from the limits of the group. For a hybrid layout ``splits`` is filled in first."""
        request = self._bench_config.request
        if planning["cache"]["block_aligned_split"]:
            recorder = bench_grid.SplitRecorder(self._bench_runs_whole)
            bench_grid.plan(bench_grid.grid_inputs(request, planning), splits=recorder)
            planning["splits"] = recorder.record()
        return bench_grid.plan(bench_grid.grid_inputs(request, planning))

    def _bench_build_grid(self) -> None:
        """Agree on the capacity, plan the points, prove the texts of the prompts and report the plan."""
        planning = self._bench_planning_blocks()
        try:
            local_capacity = self._bench_make_local_capacity(planning)
        except ValueError as error:
            raise _BenchmarkFailure(contract.REASON_REJECTED, str(error)) from error
        common_capacity = local_capacity
        if self._bench_synchronizer is not None:
            with self._bench_peer_exchange():
                common_capacity = self._bench_synchronizer.negotiate_capacity(local_capacity)
        self._bench_gpu_follow_group(common_capacity)
        logger.info(
            "Benchmark capacity: rank=%d local=%s common=%s",
            self._fpm_dp_rank,
            asdict(local_capacity),
            asdict(common_capacity),
        )
        planning["limits"] = {name: getattr(common_capacity, name) for name in planning["limits"]}
        try:
            plan = self._bench_plan_points(planning)
        except ValueError as error:
            raise _BenchmarkFailure(contract.REASON_REJECTED, str(error)) from error
        for fallback in plan.fallbacks:
            logger.warning("KVWARM: a stage does not fit the pool, its points get no real KV: %s", fallback)
        for excluded in plan.excluded:
            logger.warning("Benchmark points left out: %s", excluded)
        for phase in plan.missing_phases:
            logger.warning("Benchmark %s phase has no points", phase)
        self._bench_take_plan(plan)
        dataset = self._bench_prove_content(plan)
        self._bench_report(
            "plan",
            {
                "planning": planning,
                "digest": plan.digest,
                "expected_points": len(plan.points),
                "dataset": dataset,
                "timing": self._bench_timing_report(),
            },
        )
        logger.info("Benchmark grid: %d points, digest %s; waiting for the launcher", len(plan.points), plan.digest)

    def _bench_take_plan(self, plan: bench_grid.Plan) -> None:
        """Set the queue of executions and the warm-up depth of each from a plan."""
        self._bench_plan = plan
        self._bench_cache = plan.inputs["cache"]
        self._bench_max_model_len = plan.inputs["limits"]["max_model_len"]
        self._bench_repeats = plan.inputs["workload"]["decode_repeats"]
        self._bench_expected_points = len(plan.points)
        points = [BenchmarkPoint.from_dict(planned) for planned in plan.points]
        prefill = [point for point in points if point.point_type == contract.PHASE_PREFILL]
        decode = [point for point in points if point.point_type == contract.PHASE_DECODE]
        replicas = self._bench_eager_warmup_points(prefill, decode)
        if replicas:
            logger.info(
                "Benchmark grid: prepending %d eager-shape warmup point(s); their results are discarded",
                len(replicas),
            )

        def covered(point: BenchmarkPoint) -> bool:
            return plan.covers(point.batch_size, point.total_kv_read_tokens)

        # _bench_pop_next() treats a type mismatch at the queue front as
        # "phase complete", so the replicas of a phase stay with its points.
        self._bench_grid = deque([point for point in replicas if point.point_type == contract.PHASE_PREFILL] + prefill)
        # The warmed decode points come first in the plan: fake injection fills the whole pool and evicts the
        # chains' cached blocks. The replicas keep to that.
        decode_replicas = [point for point in replicas if point.point_type == contract.PHASE_DECODE]
        for real in (True, False):
            self._bench_grid.extend(point for point in decode_replicas if covered(point) is real)
            self._bench_grid.extend(point for point in decode if covered(point) is real)
        # A copy: a stage that fails sets its depth to 0. A native stage serves one execution, so its key holds
        # the id of the point; the replicas have ids of their own.
        self._kvwarm_plan = {}
        if self._bench_strategy != bench_grid.STRATEGY_NONE:
            self._kvwarm_plan = {
                self._kvwarm_plan_key(point): plan.depth(point.batch_size, point.total_kv_read_tokens)
                for point in self._bench_grid
                if point.point_type == contract.PHASE_DECODE
            }

    def _bench_eager_warmup_points(
        self, prefill: Sequence[BenchmarkPoint], decode: Sequence[BenchmarkPoint]
    ) -> list[BenchmarkPoint]:
        """One discarded replica per eager shape, executed before the sweep.

        Captured shapes are executed during cudagraph capture at startup, so
        their one-time per-shape costs (first kernel launch and selection,
        allocator pool growth) are paid before any measurement. Eager shapes
        (no capture available) get no such implicit warmup: their first
        execution pays a ~1s one-off (measured 1126ms vs 147ms warm on
        decode batch 513) and a single-sample sweep books that cost as the
        point's latency. Prepending one replica per eager shape - deduped by
        the shape driver: token count for prefill, batch size for decode -
        puts eager and captured points on the same footing. Replicas run
        through the normal injection/lockstep/validation path on every rank
        and are dropped at save time. They are no part of the plan: their ids
        follow those of the points, which are 1..N in the order of the run.
        """
        graph = rules.cut_decode_sizes(self._bench_graph, self._bench_plan.inputs["limits"]["max_num_running_reqs"])
        if self._bench_strategy != bench_grid.STRATEGY_NONE:
            # The plan runs the largest points first. The replicas go the other way, from the smallest context.
            decode = sorted(decode, key=lambda point: (point.batch_size, point.total_kv_read_tokens))
        seen: set[tuple[str, int]] = set()
        replicas: list[BenchmarkPoint] = []
        for point in (*prefill, *decode):
            if rules.expected_graph(asdict(point), graph)["expected_capture_size"] is not None:
                continue
            key = (
                point.point_type,
                point.total_prefill_tokens if point.point_type == contract.PHASE_PREFILL else point.batch_size,
            )
            if key in seen:
                continue
            seen.add(key)
            benchmark_id = self._bench_expected_points + len(replicas) + 1
            replicas.append(replace(point, benchmark_id=benchmark_id, sample_reasons=[EAGER_WARMUP_REASON]))
        return replicas

    def _bench_prove_content(self, plan: bench_grid.Plan) -> dict[str, Any] | None:
        """Prove that every prompt of the run can be built; the record of the dataset, or None without one.

        Loads the texts from the file the launcher resolved, builds the tokenizer, then counts tokens until the
        pool is shown to hold the longest prompt and the deepest chain any stage may ask for. A chain draws each
        conversation at most once (``_kvwarm_chain_token_ids``), so the pool must hold that many tokens. The count
        stops as soon as the bound is reached. Texts and tokenizer stay cached for the prompts
        (``_kvwarm_release_heavy_state`` drops them afterwards).
        """
        if self._bench_content_source != contract.CONTENT_DATASET_TEXT:
            return None
        config = self._bench_config
        if config.dataset is None:
            problem = config.dataset_problem or {
                "reason": contract.REASON_DATASET_UNAVAILABLE,
                "text": "the prompts are built from dataset text, and the launcher resolved no dataset",
            }
            raise _BenchmarkFailure(problem["reason"], problem["text"])
        t0 = time.monotonic()
        loaded, texts = content.load_dataset(
            config.dataset["path"], config.dataset["sha256"], None, hf_home=None, temp_root=None, fetch=_no_fetch
        )
        self._kvwarm_texts = texts
        try:
            tokenizer = self._kvwarm_tokenizer()
        except Exception as error:
            raise _BenchmarkFailure(
                contract.REASON_TOKENIZER_UNAVAILABLE, f"{type(error).__name__}: {error}"
            ) from error
        need = max(
            GLOBAL_WARMUP_PROMPT_TOKENS if config.request["measurement"]["warmup_iterations"] else 0,
            plan.longest_prompt + self._bench_cache["prefix_proof_tokens"],
            # No chain is deeper than the model length.
            self._bench_max_model_len if self._bench_strategy != bench_grid.STRATEGY_NONE else 0,
        )
        have = 0
        probed = 0
        for text in texts:
            if have >= need:
                break
            have += len(tokenizer.encode(text, add_special_tokens=False))
            probed += 1
        if have < need:
            raise _BenchmarkFailure(
                contract.REASON_CONTENT_TOO_SHALLOW,
                f"the {len(texts)} conversations of {loaded['path']} hold {have} tokens, one prompt needs {need}",
            )
        logger.info(
            "Benchmark content: %d conversations; the first %d hold %d of %d needed tokens (%.1fs)",
            len(texts),
            probed,
            have,
            need,
            time.monotonic() - t0,
        )
        # The launcher knows where the file came from; the engine read a local one.
        return {**loaded, **config.dataset}

    def _bench_step_hold(self) -> bool:
        """Plan in the first pass, then wait for the launcher. True once the run is released."""
        if self._bench_plan is None:
            self._bench_build_grid()
        plan = self._bench_plan
        if not read_go(self._bench_config.reports, self._bench_config.run_id, plan.digest):
            return False
        if self._bench_synchronizer is not None:
            # The ranks see the release at different times; this round is also their common start.
            with self._bench_peer_exchange():
                self._bench_synchronizer.synchronize_grid(
                    grid_digest=plan.digest,
                    expected_points=len(plan.points),
                    missing_phases=plan.missing_phases,
                )
        self._bench_go_monotonic = time.monotonic()
        self._bench_phase = _BenchPhase.WARMUP
        logger.info("Benchmark released by the launcher")
        return True

    # -- KV pool and prefix cache ----------------------------------------

    def _bench_available_blocks(self) -> int:
        # The live count already excludes the null block and permanent
        # manager reservations such as sink-attention blocks.
        return self.kv_cache_manager.block_pool.get_num_free_blocks()

    def _bench_eagle_cache_drop_tokens(self) -> int:
        kv_cache_manager = self.kv_cache_manager
        if self._bench_uses_per_group_cache_lookup():
            return 0
        if not getattr(kv_cache_manager, "use_eagle", False):
            return 0
        if getattr(kv_cache_manager.coordinator, "enable_partial_hash_hits", False):
            # Hybrid align-mode cache lookup drops one fine-grained hash unit.
            return self._bench_hash_block_size
        return self.block_size

    def _bench_realseed_chain(self, batch_size: int) -> dict:
        """Per-batch seeding registry: one fixed cache salt per request slot
        (the salt fixes the prefix content, so any two lengths drawn for it
        are strict prefixes of each other) and the depth already computed per
        slot. Deeper points of the same batch only compute the increment;
        the blocks themselves live in vLLM's prefix cache, so a hit is always
        re-validated at injection."""
        if self._bench_rsc is None:
            self._bench_rsc = {}
        chain = self._bench_rsc.get(batch_size)
        if chain is None:
            chain = {
                "salts": [f"{_REAL_SEED_SALT}{batch_size}_slot{i}" for i in range(batch_size)],
                "depth": [0] * batch_size,
                # How the tails behind these prefixes start (``_bench_realseed_tail``).
                "tail_heads": set(),
            }
            self._bench_rsc[batch_size] = chain
        return chain

    def _bench_seed_prompt_len(self, kv_read_tokens: int) -> int:
        return kv_read_tokens + self._bench_prefix_proof_tokens()

    def _bench_prefix_proof_tokens(self) -> int:
        # 0.33 replaces EAGLE's trailing block drop with lookahead hashes
        # where supported; KV connectors retain the legacy drop regime.
        return self._bench_eagle_cache_drop_tokens() + self.num_hash_lookahead_tokens

    def _bench_uses_per_group_cache_lookup(self) -> bool:
        return (
            self.connector is not None
            and self.has_mamba_layers
            and hasattr(self.kv_cache_manager.coordinator, "find_longest_cache_hit_per_group")
        )

    def _bench_cached_kv_read_tokens(self, req: Request) -> int:
        coordinator = self.kv_cache_manager.coordinator
        if self._bench_uses_per_group_cache_lookup():
            _, per_group_hits = coordinator.find_longest_cache_hit_per_group(
                req.block_hashes,
                req.num_tokens - 1,
            )
            return max(per_group_hits, default=0)
        _, cached_tokens, _ = coordinator.find_longest_cache_hit(
            req.block_hashes,
            req.num_tokens - 1,
        )
        return cached_tokens

    # -- Request injection / cleanup ------------------------------------

    def _bench_point_content_key(self, point: BenchmarkPoint) -> str:
        return benchmark_content_point_key(asdict(point))

    def _bench_synthetic_token_ids(self, salt: str, length: int, *, keep: bool = False) -> list[int]:
        """Deterministic token ids for synthetic benchmark prompts.

        Constant prompts are not measurement-neutral: an MoE router collapses
        constant input onto a few experts, which skews expert-parallel load
        balance and biases measured latency in both phases.

        Determinism contract: the content seed, data-parallel rank, and stable
        content salt select the token stream. With seeded token ids,
        ``random.Random(seed)`` seeds from a stable hash of that combination,
        and ``choices`` consumes the stream one draw per element, so the same
        inputs yield the same sequence across processes and a shorter draw is
        a strict prefix of a longer one. The fake
        prefix-cache pairing depends on that prefix property: the seed
        request (length = prefix_tokens) and the measuring request
        (length = full prompt) share a salt, so their first prefix_tokens
        ids -- and therefore their block hashes -- are identical.

        ``keep`` leaves the dataset text of the salt in the cache: the caller
        reads on in it, and its last draw does without ``keep``.
        """
        # Mix the attention-DP rank into the seed: stable content salts are
        # otherwise identical across ranks, so
        # without this every rank would inject byte-identical token streams
        # and expert routing would be correlated across the whole DP group --
        # a milder cousin of the constant-input collapse this method removes.
        seed = f"content-v1:{self._bench_content_seed}:dp{self._fpm_dp_rank}:{salt}"
        if self._bench_content_source == contract.CONTENT_DATASET_TEXT:
            # Route through the KV-warmup chain tokenizer so benchmark
            # prompts are built exactly like ground-truth serving prompts
            # (same dataset, same concatenation). The offset keeps these
            # derived chain indices clear of the grid's own chain range.
            idx = 20_000_000 + (int.from_bytes(hashlib.sha256(seed.encode()).digest()[:4], "big") % 1_000_000)
            tokens = self._kvwarm_chain_token_ids(idx, length)
            if not keep and not salt.startswith(_REAL_SEED_SALT):
                # A sweep makes tens of thousands of these prompts and uses each once. Kept, they fill the memory of
                # the pod, and the garbage collection that walks them stops the engine for longer than a point has.
                self._kvwarm_token_cache.pop(idx, None)
            return tokens
        rng = random.Random(seed)
        return rng.choices(range(1, self._bench_vocab_size), k=length)

    def _bench_cache_fake_prefixes(
        self,
        prefix_lengths: Sequence[int],
        cache_salts: Sequence[str],
        content_salts: Sequence[str] | None = None,
    ) -> bool:
        """Register block-aligned synthetic prefixes without running a model."""
        if len(prefix_lengths) != len(cache_salts):
            raise ValueError("cache_salts must match prefix_lengths")
        if content_salts is not None and len(content_salts) != len(prefix_lengths):
            raise ValueError("content_salts must match prefix_lengths")

        seed_requests: list[Request] = []

        def rollback() -> None:
            free_error: Exception | None = None
            for allocated_req in reversed(seed_requests):
                try:
                    self.kv_cache_manager.free(allocated_req)
                except Exception as error:
                    if free_error is None:
                        free_error = error
            cache_reset = self.kv_cache_manager.reset_prefix_cache()
            if free_error is not None:
                raise RuntimeError("failed to free partial fake prefix-cache allocation") from free_error
            if not cache_reset:
                raise RuntimeError("failed to roll back partial fake prefix-cache allocation")

        allocation_failed = False
        try:
            for index, (prefix_tokens, cache_salt) in enumerate(zip(prefix_lengths, cache_salts, strict=True)):
                req = Request(
                    request_id=f"__bench_fake_prefix_{self._bench_seq + index}",
                    # Content salt matches the measuring request; cache_salt
                    # still isolates this allocation from other points.
                    prompt_token_ids=self._bench_synthetic_token_ids(
                        content_salts[index] if content_salts is not None else cache_salt,
                        prefix_tokens,
                    ),
                    sampling_params=SamplingParams(max_tokens=1),
                    pooling_params=None,
                    block_hasher=self._bench_block_hasher,
                    cache_salt=cache_salt,
                )
                seed_requests.append(req)
                new_blocks = self.kv_cache_manager.allocate_slots(
                    req,
                    prefix_tokens,
                    full_sequence_must_fit=True,
                    has_scheduled_reqs=len(seed_requests) > 1,
                )
                if new_blocks is None:
                    allocation_failed = True
                    break
        except Exception:
            rollback()
            raise
        if allocation_failed:
            rollback()
            return False

        try:
            for req in seed_requests:
                # Blocks remain hash-cached with refcount zero. The measured request
                # immediately reacquires them before allocating its new-token slots.
                self.kv_cache_manager.free(req)
        except Exception:
            rollback()
            raise
        self._bench_seq += len(prefix_lengths)
        return True

    def _bench_inject_prefill(
        self,
        prompt_lens: Sequence[int],
        max_tokens: int,
        cache_salts: Sequence[str] | None = None,
        expected_kv_read_tokens: Sequence[int] | None = None,
        prompt_token_ids_list: Sequence[Sequence[int]] | None = None,
        content_salts: Sequence[str] | None = None,
    ) -> int:
        """Build and atomically enqueue a possibly heterogeneous prefill batch.

        ``prompt_token_ids_list`` overrides the salt-derived prompt per
        request (real-seed shots pair a seeded prefix with a fresh tail); the
        salt still names the prefix-cache entry.
        """
        built = self._bench_build_prefill_requests(
            prompt_lens,
            max_tokens,
            cache_salts=cache_salts,
            expected_kv_read_tokens=expected_kv_read_tokens,
            prompt_token_ids_list=prompt_token_ids_list,
            content_salts=content_salts,
        )
        if built is None:
            return 0
        requests, prompts = built
        self._bench_prompt_evidence = bench_record.prompt_evidence(prompts)
        self._bench_admit_requests(requests)
        return len(requests)

    def _bench_admit_requests(self, requests: Sequence[Request]) -> None:
        self._bench_seq += len(requests)
        for req in requests:
            self.add_request(req)
            self._bench_active_req_ids.add(req.request_id)

    def _bench_build_prefill_requests(
        self,
        prompt_lens: Sequence[int],
        max_tokens: int,
        cache_salts: Sequence[str] | None = None,
        expected_kv_read_tokens: Sequence[int] | None = None,
        prompt_token_ids_list: Sequence[Sequence[int]] | None = None,
        content_salts: Sequence[str] | None = None,
    ) -> tuple[list[Request], list[list[int]]] | None:
        """Requests of ``_bench_inject_prefill`` without enqueueing them; None
        when a request's prefix-cache hit differs from its expected length."""
        batch_size = len(prompt_lens)
        if cache_salts is not None and len(cache_salts) != batch_size:
            raise ValueError("cache_salts must match prompt_lens")
        if content_salts is not None and len(content_salts) != batch_size:
            raise ValueError("content_salts must match prompt_lens")
        if prompt_token_ids_list is not None:
            if len(prompt_token_ids_list) != batch_size:
                raise ValueError("prompt_token_ids_list must match prompt_lens")
            for ids, prompt_len in zip(prompt_token_ids_list, prompt_lens, strict=True):
                if len(ids) != prompt_len:
                    raise ValueError(f"prompt_token_ids_list entry length {len(ids)} != prompt_len {prompt_len}")
        if expected_kv_read_tokens is not None and len(expected_kv_read_tokens) != batch_size:
            raise ValueError("expected_kv_read_tokens must match prompt_lens")

        requests: list[Request] = []
        prompts: list[list[int]] = []
        shape = json.dumps(list(prompt_lens), separators=(",", ":"))
        # Digest the O(B) shape once per batch: interpolating it into every
        # slot's salt made seeding a batch of B requests O(B^2).
        shape_digest = hashlib.sha256(shape.encode()).hexdigest()
        for index, prompt_len in enumerate(prompt_lens):
            req_id = f"__bench_{self._bench_seq + index}"
            salt = cache_salts[index] if cache_salts is not None else req_id
            content_salt = (
                content_salts[index]
                if content_salts is not None
                else cache_salts[index]
                if cache_salts is not None
                else f"prefill:{shape_digest}:slot{index}"
            )
            prompt = (
                list(prompt_token_ids_list[index])
                if prompt_token_ids_list is not None
                else self._bench_synthetic_token_ids(content_salt, prompt_len)
            )
            req = Request(
                request_id=req_id,
                prompt_token_ids=prompt,
                sampling_params=SamplingParams(max_tokens=max_tokens),
                pooling_params=None,
                block_hasher=self._bench_block_hasher,
                cache_salt=salt,
            )

            if expected_kv_read_tokens is not None:
                expected_tokens = expected_kv_read_tokens[index]
                actual_kv_read_tokens = self._bench_cached_kv_read_tokens(req)
                if actual_kv_read_tokens != expected_tokens:
                    logger.warning(
                        "Benchmark seed cache validation failed: expected_kv_read_tokens=%d actual_kv_read_tokens=%d",
                        expected_tokens,
                        actual_kv_read_tokens,
                    )
                    self._bench_wrong_hit = (expected_tokens, actual_kv_read_tokens)
                    return None

            requests.append(req)
            prompts.append(prompt)
        return requests, prompts

    def _bench_inject_fake_decode(self, context_lengths: Sequence[int]) -> SchedulerOutput:
        """Create fake decode requests with pre-allocated KV and return
        a custom SchedulerOutput that registers them with the model runner.

        Each synthetic prompt is padded to ``ctx_len + 1`` tokens (rather than
        ``ctx_len``) so the input slot at position ``ctx_len`` -- the one
        the decode iteration reads from -- is part of the request's prompt
        and therefore guaranteed to be a valid in-vocab token id. Without this
        padding the worker's async-scheduler bookkeeping writes a ``-1``
        placeholder into ``token_ids_cpu[req_idx, ctx_len]`` after
        sampling (gpu_model_runner._update_states_after_model_execute, see
        ``sampled_ids = [-1]`` for async scheduling). When the same input
        batch slot gets reused by a later benchmark batch, that ``-1``
        is read as the input token and the embedding lookup OOBs. Padding
        by one keeps the placeholder write at position ``ctx_len + 1``
        (out of the read range) and leaves position ``ctx_len`` untouched.
        Also allocate ``ctx_len + 1`` KV slots so block-table indexing for
        position ``ctx_len`` (block ``ctx_len // block_size`` -- which is
        a NEW block when ``ctx_len % block_size == 0``) stays in range.

        Under the two-step measurement the STEADY step reads the input slot
        at ``ctx_len + 1`` -- exactly where the async placeholder lands. That
        read is safe through production mechanisms, not through padding:
        under async scheduling ``_prepare_input_ids`` takes the
        common-request fast path and scatters the admission step's sampled
        token from ``prev_sampled_token_ids`` on the GPU (the CPU ``-1`` is
        never uploaded); under synchronous scheduling the runner writes the
        real sampled token into that slot. The padding above remains
        load-bearing only for the admission read at ``ctx_len``.
        """
        new_reqs_data: list[NewRequestData] = []
        num_scheduled_tokens: dict[str, int] = {}

        shape = json.dumps(list(context_lengths), separators=(",", ":"))
        # One digest per batch, as in _bench_inject_prefill: a per-slot copy
        # of the O(B) shape made seeding the batch O(B^2).
        shape_digest = hashlib.sha256(shape.encode()).hexdigest()
        for index, ctx_len in enumerate(context_lengths):
            req_id = f"{RANDOM_KDA_REQUEST_PREFIX if self._bench_random_kda else '__bench_'}{self._bench_seq}"
            padded_len = ctx_len + 1
            prompt = self._bench_synthetic_token_ids(f"decode:{shape_digest}:slot{index}", padded_len)
            req = Request(
                request_id=req_id,
                prompt_token_ids=prompt,
                # ignore_eos: a sampled EOS would end the request between its
                # steps; the forward pass is the same either way.
                sampling_params=SamplingParams(max_tokens=100_000, ignore_eos=True),
                pooling_params=None,
                block_hasher=self._bench_block_hasher,
                cache_salt=req_id,
            )

            new_blocks = self.kv_cache_manager.allocate_slots(req, padded_len, delay_cache_blocks=True)
            if new_blocks is None:
                logger.warning(
                    "KV exhausted at ctx_len=%d after %d requests, truncating batch",
                    ctx_len,
                    len(new_reqs_data),
                )
                break

            req.num_computed_tokens = ctx_len
            req.status = RequestStatus.RUNNING
            # Register the request's full blocks in the prefix cache now, in
            # the untimed injection window. allocate_slots() above deferred
            # it, and the async scheduler would otherwise do it inside the
            # admission step's update_from_output, whose Python per-block
            # loop would then be booked into the steady step's inter-update
            # wall time as if it were GPU time.
            self.kv_cache_manager.cache_blocks(req, ctx_len)

            self.requests[req_id] = req
            self.running.append(req)  # type: ignore[has-type]
            self._bench_active_req_ids.add(req_id)
            self._bench_seq += 1

            block_ids = new_blocks.get_block_ids()
            new_reqs_data.append(
                NewRequestData(
                    req_id=req_id,
                    prompt_token_ids=prompt,
                    mm_features=[],
                    sampling_params=req.sampling_params,
                    pooling_params=None,
                    block_ids=block_ids,
                    num_computed_tokens=ctx_len,
                    lora_request=None,
                    # vLLM's v2 GPU model runner requires `prefill_token_ids`
                    # (asserted non-None in gpu/model_runner.add_requests, used as the
                    # request's `all_token_ids`). vLLM's own scheduler passes
                    # `req._all_token_ids` for new requests; mirror that here for the
                    # synthetic decode requests built directly here.
                    prefill_token_ids=req._all_token_ids,
                )
            )
            num_scheduled_tokens[req_id] = 1

        new_block_ids_to_zero = (
            (self.kv_cache_manager.take_new_block_ids() or None) if self.needs_kv_cache_zeroing else None
        )

        self._bench_prompt_evidence = bench_record.prompt_evidence(
            request.prompt_token_ids for request in new_reqs_data
        )
        output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=len(new_reqs_data),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=[],
            new_block_ids_to_zero=new_block_ids_to_zero,
        )

        # Mirror the parent scheduler's connector-metadata population (see
        # vllm/v1/core/sched/scheduler.py:912-923). Without this, the
        # gpu_model_runner asserts ``scheduler_output.kv_connector_metadata
        # is not None`` whenever a KV connector is configured (e.g. the
        # NixlConnector used by disagg workers), and EngineCore dies the
        # instant the decode sweep tries to run a synthetic batch.
        # The fake decode reqs have their KV pre-allocated via
        # ``allocate_slots`` above, so ``build_connector_meta`` produces a
        # no-op metadata -- no transfers planned, just a non-None object
        # the worker-side ``bind_connector_metadata`` can consume.
        if self.connector is not None:
            output.kv_connector_metadata = self.connector.build_connector_meta(output)
        if self.ec_connector is not None:
            output.ec_connector_metadata = self.ec_connector.build_connector_meta(output)

        return output

    def _bench_frees_pending(self) -> bool:
        """Whether blocks the benchmark released still wait behind the
        scheduler's deferred-free fence: a step that may write them is in
        flight, and their return to the pool follows its output (the parent
        drains ``deferred_frees`` in ``update_from_output``)."""
        return bool(self.deferred_frees)

    def _bench_finish_requests(self, req_ids: Sequence[str]) -> None:
        """Retire benchmark-owned requests through the scheduler's own abort
        path instead of editing its bookkeeping by hand.

        ``finish_requests`` removes them from every queue (waiting, skipped
        and running -- a parked chain that is already out of ``running`` is
        left alone) and runs ``_free_request``: the KV-connector and
        encoder-cache callbacks, ``finished_req_ids`` for the worker, the
        deferred-free fence for blocks a step may still write, and the
        ``self.requests`` removal. Requests that vLLM already finished on its
        own are skipped there, so a stale id is harmless.
        """
        if not req_ids:
            return
        self.finish_requests(list(req_ids), RequestStatus.FINISHED_ABORTED)

    def _bench_cleanup_requests(self) -> None:
        """Free all resources held by active benchmark requests."""
        # Shadows are registered with the managers like any request: freeing
        # them drops their shared-prefix references (the chain keeps its own)
        # and returns only the shadow-owned tail.
        self._kvwarm_borrowed_ids.difference_update(self._bench_active_req_ids)
        self._bench_finish_requests([rid for rid in self._bench_active_req_ids if rid in self.requests])
        self._bench_active_req_ids.clear()
        self._bench_gpu_retire_flush()
        self._kvwarm_native_active = False
        self._kvwarm_native_resume_ids = set()
        self._schedule_times.clear()
        self._bench_extra_steps_left = 0

    def _bench_clear_prefix_cache(self, *, allow_pending: bool = False) -> bool:
        """Remove all synthetic prefix entries once the benchmark ends.

        Returns True once the cache is cleared and False while blocks the
        benchmark released still wait behind the deferred-free fence: the
        DONE step then idles and calls again next step. An abort
        (``allow_pending``) has no later benchmark step, so it attempts the
        reset regardless; when fenced blocks make that attempt fail it warns
        and returns False rather than raising -- the abort re-raises its own
        error into the engine core, which treats it as fatal, so no retry
        would ever run, and the entries carry benchmark-only salts, so an
        engine that does live on merely evicts them by LRU. A failed reset
        with nothing fenced is a leak and raises.
        """
        if self._bench_prefix_cache_cleared:
            return True
        if self._kvwarm_chain_ids:
            # KVWARM parked chains still pin blocks (timeout/exception paths skip
            # the busy chain release); return them to the pool first.
            self._kvwarm_shed_chains()
        pending = self._bench_frees_pending()
        if pending and not allow_pending:
            return False
        if self.kv_cache_manager.reset_prefix_cache():
            self._bench_prefix_cache_cleared = True
            logger.info("Benchmark synthetic prefix cache cleared")
            return True
        if pending:
            logger.warning(
                "Synthetic prefix-cache reset skipped: released blocks are still "
                "fenced by an in-flight step; the entries carry benchmark-only "
                "salts and stay until evicted"
            )
            return False
        raise RuntimeError("failed to clear synthetic prefix cache after self-benchmark")

    def _bench_synchronize_output(self, output: SchedulerOutput) -> None:
        """Release one measured point only after every ADP rank is ready."""
        if output.total_num_scheduled_tokens <= 0 or not self._bench_sync_pending:
            return
        point = self._bench_current_point
        if point is None:
            raise RuntimeError("benchmark synchronization has no current point")

        scheduled = self._extract_scheduled(output)
        output_summary = {
            "total_num_scheduled_tokens": output.total_num_scheduled_tokens,
            "num_prefill_requests": scheduled.num_prefill_requests,
            "sum_prefill_tokens": scheduled.sum_prefill_tokens,
            "sum_prefill_kv_tokens": scheduled.sum_prefill_kv_tokens,
            "num_decode_requests": scheduled.num_decode_requests,
            "sum_decode_kv_tokens": scheduled.sum_decode_kv_tokens,
        }
        validation_error = self._bench_output_validation_error(point, output_summary)
        if self._bench_synchronizer is not None:
            # A rank whose own step is wrong still tells the others in the exchange, and fails for its own reason.
            with contextlib.nullcontext() if validation_error is not None else self._bench_peer_exchange():
                self._bench_synchronizer.synchronize(asdict(point), output_summary, validation_error)
        elif validation_error is not None:
            raise RuntimeError(validation_error)
        self._bench_sync_pending = False
        self._bench_point_deadline = time.monotonic() + self._bench_point_result_timeout_seconds

    def _bench_output_validation_error(self, point: BenchmarkPoint, summary: dict) -> str | None:
        if point.point_type == "prefill":
            expected = {
                "total_num_scheduled_tokens": point.total_prefill_tokens,
                "num_prefill_requests": point.batch_size,
                "sum_prefill_tokens": point.total_prefill_tokens,
                "sum_prefill_kv_tokens": point.total_kv_read_tokens,
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
            }
        else:
            # The synchronized output is the ADMISSION step, which runs one
            # token short of the point's coordinate (the steady step measured
            # afterwards reads the full context).
            expected = {
                "total_num_scheduled_tokens": point.batch_size,
                "num_prefill_requests": 0,
                "sum_prefill_tokens": 0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": point.batch_size,
                "sum_decode_kv_tokens": self._bench_admission_kv_tokens,
            }
        if summary == expected:
            return None
        return (
            f"benchmark_id={point.benchmark_id} SchedulerOutput does not match "
            f"the point: expected={expected} actual={summary}"
        )

    def _bench_deactivate(self) -> None:
        if self._bench_synchronizer is not None:
            self._bench_synchronizer.close()
            self._bench_synchronizer = None
        self._bench_active = False
        self._bench_phase = _BenchPhase.IDLE
        self._bench_sync_pending = False
        self._bench_extra_steps_left = 0
        self._bench_expected_passes = 1
        self._schedule_times.clear()
        self._last_update_time = 0.0
        if self._bench_reports is not None:
            self._bench_reports.close()
            self._bench_reports = None
        self._kvwarm_release_heavy_state()
        # Benchmark over: re-enable automatic gen2 collections and reclaim
        # the frozen heap.
        import vllmbench_worker as _fpm_gc_policy

        _fpm_gc_policy.stop_gc_policy()

    def _bench_failure_report(self, error: Exception) -> dict[str, Any]:
        """The payload of the ``failed`` report, without its ``end``."""
        if isinstance(error, (_BenchmarkFailure, content.DatasetError)):
            reason, detail = error.reason, error.detail
        else:
            reason, detail = rules.REASON_BENCHMARK_ABORTED, f"{type(error).__name__}: {error}"
        benchmark_id = None
        point = self._bench_open_point
        if point is not None and EAGER_WARMUP_REASON in point.sample_reasons:
            # A replica is no point of the plan, so its shape is said in words.
            detail = (
                f"eager warm-up replica ({point.point_type}, batch_size {point.batch_size}, total_prefill_tokens "
                f"{point.total_prefill_tokens}, total_kv_read_tokens {point.total_kv_read_tokens}): {detail}"
            )
        elif point is not None:
            benchmark_id = point.benchmark_id
        return {
            "benchmark_id": benchmark_id,
            "reason": reason,
            "detail": detail,
            "origin": "peer" if self._bench_peer_failed else "own",
        }

    def _bench_end_payload(self) -> dict[str, Any]:
        """What this rank says of the whole run: ``ranks[].end`` of the result."""
        assert self._bench_go_monotonic is not None
        return {
            "timing": self._bench_gpu_end(),
            "warmup_records": [record.as_dict() for record in self._bench_warmup_evidence],
            "kvwarm": self._kvwarm_meta,
            "elapsed_seconds": max(0.0, time.monotonic() - self._bench_go_monotonic),
        }

    def _bench_report_abort(self, error: Exception, *, shutdown: bool) -> None:
        end = None
        if self._bench_go_monotonic is not None:
            try:
                end = self._bench_end_payload()
            except Exception:
                # The cause of the failure must reach the launcher all the same.
                logger.exception("The record of the failed benchmark cannot be built")
        if shutdown:
            self._bench_report("aborted", {"text": str(error), "end": end})
        else:
            self._bench_report("failed", {**self._bench_failure_report(error), "end": end})

    def _bench_abort(self, error: Exception, *, shutdown: bool = False) -> None:
        """End the benchmark at once and report why. ``shutdown``: the engine ends it, not a fault of the run."""
        self._bench_finish_warmup(str(error))
        if self._bench_eager_warmup is not None:
            self._bench_eager_warmup.status = "failed"
            self._bench_eager_warmup.forward_index_end = self._bench_forward_index
            self._bench_eager_warmup.validation["reason"] = str(error)
            self._bench_eager_warmup = None
        if self._bench_synchronizer is not None:
            try:
                self._bench_synchronizer.abort(str(error))
            except zmq.ZMQError:
                logger.warning(
                    "Failed to notify attention-DP benchmark peers",
                    exc_info=True,
                )
        self._bench_cleanup_requests()
        cleanup_error: Exception | None = None
        try:
            self._bench_clear_prefix_cache(allow_pending=True)
        except Exception as prefix_error:
            logger.exception("Prefix-cache cleanup failed")
            cleanup_error = prefix_error
        try:
            self._bench_report_abort(error, shutdown=shutdown)
        except Exception:
            # The caller raises the error itself, so the engine ends and its log holds both.
            logger.exception("Failed to report the end of the benchmark")
        self._bench_deactivate()
        if cleanup_error is not None:
            raise RuntimeError("self-benchmark aborted and synthetic prefix-cache cleanup failed") from cleanup_error

    # -- State machine --------------------------------------------------

    def _bench_begin_warmup(self, kind: str, requested_shape: dict, *, eager: bool = False) -> _BenchmarkWarmupEvidence:
        record = _BenchmarkWarmupEvidence(
            kind=kind,
            requested_shape=requested_shape,
            forward_index_start=self._bench_forward_index,
            completed_points_before=self._bench_completed_points,
        )
        self._bench_warmup_evidence.append(record)
        if eager:
            self._bench_eager_warmup = record
        else:
            self._bench_active_warmup = record
        return record

    def _bench_observe_warmup(self, scheduled: ScheduledRequestMetrics) -> None:
        # Keep at most two shapes per attempt, even when a seed is chunked or
        # the global warmup generates many decode steps. No token/GPU copies.
        for record in (self._bench_active_warmup, self._bench_eager_warmup):
            if record is None:
                continue
            record.observed_forward_count += 1
            if record.first_scheduled_requests is None:
                record.first_scheduled_requests = scheduled
            record.last_scheduled_requests = scheduled

    def _bench_finish_warmup(self, reason: str | None = None) -> None:
        record = self._bench_active_warmup
        if record is None:
            return
        record.status = "failed" if reason is not None else "completed"
        record.forward_index_end = self._bench_forward_index
        record.validation["reason"] = reason
        self._bench_active_warmup = None

    def _bench_finish_eager_warmup(
        self,
        point: BenchmarkPoint,
        *,
        reason: str | None,
        validated: bool,
        failed_dp_rank: int | None = None,
    ) -> None:
        record = self._bench_eager_warmup
        if record is None:
            # Failure before an observed attempt must not manufacture history.
            record = self._bench_begin_warmup("eager_shape", asdict(point), eager=True)
            record.forward_index_start = None
        record.status = "failed" if reason is not None else "completed"
        record.forward_index_end = self._bench_forward_index
        record.validation = {
            "status": ("failed" if reason is not None else "passed") if validated else "not_performed",
            "reason": reason,
        }
        if validated:
            record.validation["scope"] = "attention_dp_group"
            record.validation["failed_dp_rank"] = failed_dp_rank
        self._bench_eager_warmup = None

    def _bench_soft_timeout_elapsed(self) -> bool:
        return time.monotonic() >= self._bench_config.deadline

    def _bench_request_timeout_stop(self) -> None:
        """Stop the sweep because the time budget is over: the one place that decides and reports it.

        It is asked after a point, after a discarded replica and before the next execution, so there may be no
        measured point yet.
        """
        if self._bench_stop_requested:
            return
        self._bench_stop_requested = True
        logger.warning(
            "Self-benchmark reached the end of its time budget; stopping with %d/%d measured points",
            self._bench_completed_points,
            self._bench_expected_points,
        )
        if self._fpm_dp_rank == 0:
            self._bench_report(
                "budget",
                {
                    # The points run in the order of their ids.
                    "next_benchmark_id": self._bench_completed_points + 1,
                    "completed_points": self._bench_completed_points,
                },
            )

    def _bench_transition_to_timeout_done(self) -> bool:
        if not self._bench_stop_requested:
            return False
        self._bench_drain_pending = False
        self._bench_phase = _BenchPhase.DONE
        return True

    def _bench_stop_at_timeout_boundary(self, point_type: str) -> bool:
        """Coordinate the soft-timeout decision before starting another point."""
        if self._bench_stop_requested:
            return self._bench_transition_to_timeout_done()
        if self._bench_completed_points == self._bench_expected_points:
            return False
        if not self._bench_grid or self._bench_grid[0].point_type != point_type:
            return False

        stop_requested = self._bench_soft_timeout_elapsed()
        if self._bench_synchronizer is not None:
            with self._bench_peer_exchange():
                stop_requested = self._bench_synchronizer.synchronize_boundary(
                    self._bench_grid[0].benchmark_id,
                    stop_requested,
                    stop_deadline_monotonic=self._bench_config.deadline,
                )
        if not stop_requested:
            return False

        self._bench_request_timeout_stop()
        return self._bench_transition_to_timeout_done()

    def _bench_step(self) -> SchedulerOutput | None:
        """Advance the benchmark state machine.

        Returns a custom ``SchedulerOutput`` for fake-decode points, or
        ``None`` when normal scheduling should handle the current step
        (hold / prefill / warmup / cleanup cycles).
        """
        if self._bench_launcher_pid not in (None, os.getppid()):
            # vLLM does not notice that the launcher was killed. The engine would hold, or measure for nobody, and
            # keep the memory of the GPU.
            raise RuntimeError("the launcher of the run has ended")
        if self._bench_phase == _BenchPhase.HOLD and not self._bench_step_hold():
            return None
        self._bench_gpu_check()

        if self._bench_gpu_wait is not None:
            # The measured steps of the current point are over; it waits for their iteration records.
            self._bench_gpu_wait_step()
            return None
        if self._bench_phase == _BenchPhase.DECODE_SWEEP and self._kvwarm_step_busy():
            return None  # chain fleet under construction: defer to real chunked prefill
        if self._bench_phase == _BenchPhase.WARMUP:
            return self._bench_step_warmup()
        if self._bench_phase == _BenchPhase.PREFILL_SWEEP:
            return self._bench_step_prefill()
        if self._bench_phase == _BenchPhase.DECODE_SWEEP:
            return self._bench_step_decode()
        if self._bench_phase == _BenchPhase.DONE:
            if not self._bench_clear_prefix_cache():
                return None  # released blocks still fenced: idle, retry next step
            if self._bench_synchronizer is not None:
                with self._bench_peer_exchange():
                    group_invalid = self._bench_synchronizer.synchronize_cleanup(self._bench_gpu_invalid_reason())
                self._bench_gpu_peer_invalid(group_invalid)
            self._bench_report("end", self._bench_end_payload())
            self._bench_deactivate()
            logger.info("Benchmark complete")
        return None

    def _bench_step_warmup(self) -> SchedulerOutput | None:
        if not self._bench_active_req_ids:
            iters = self._bench_config.request["measurement"]["warmup_iterations"]
            if iters > 0:
                prompt_lens = [GLOBAL_WARMUP_PROMPT_TOKENS]
                self._bench_begin_warmup("global", {"prompt_lengths": prompt_lens, "max_tokens": iters})
                injected = self._bench_inject_prefill(prompt_lens=prompt_lens, max_tokens=iters)
                if injected != 1:
                    self._bench_finish_warmup("warmup_injection_failed")
                logger.info("Benchmark warmup: 1 prefill + %d decode steps", iters)
            else:
                self._bench_transition_after_warmup()
            return None

        still_alive = any(rid in self.requests for rid in self._bench_active_req_ids)
        if not still_alive:
            self._bench_transition_after_warmup()
        return None

    def _bench_transition_after_warmup(self) -> None:
        self._bench_finish_warmup()
        self._bench_cleanup_requests()
        self._bench_current_passes.clear()
        if contract.PHASE_PREFILL in self._bench_phases:
            self._bench_phase = _BenchPhase.PREFILL_SWEEP
            logger.info("Benchmark: entering PREFILL_SWEEP")
        else:
            self._bench_phase = _BenchPhase.DECODE_SWEEP
            logger.info("Benchmark: entering DECODE_SWEEP")

    def _bench_drain_if_pending(self) -> bool:
        """If a drain cycle is pending, discard stale passes and return True."""
        if not self._bench_drain_pending:
            return False
        self._bench_drain_pending = False
        self._bench_current_passes.clear()
        self._schedule_times.clear()
        return True

    def _bench_realseed_stage_point(
        self,
        point: BenchmarkPoint,
        kv_read_lengths: Sequence[int],
        new_token_lengths: Sequence[int],
    ) -> None:
        """Real-seed shot 1 (staging): make sure every slot's chain holds real
        KV at least as deep as this point reads, by running each such prefix
        as an ordinary, unbooked prefill. Only slots whose recorded depth is
        short of the need are injected; when no slot needs seeding no
        staging request is injected at all. The point is parked in
        ``_bench_realseed_ready``; the next scheduler pass continues with the
        warm and measured shots.

        The provenance stamp is applied here.
        """
        if PREFILL_REAL_SEED_REASON not in point.sample_reasons:
            point.sample_reasons.append(PREFILL_REAL_SEED_REASON)
        chain = self._bench_realseed_chain(point.batch_size)
        needs = [self._bench_seed_prompt_len(kv) for kv in kv_read_lengths]
        slots = [slot for slot, (need, depth) in enumerate(zip(needs, chain["depth"], strict=True)) if need > depth]
        if slots:
            self._bench_current_point = None
            self._bench_current_passes = []
            self._bench_begin_warmup(
                "real_prefix_seed",
                {
                    "point": asdict(point),
                    "prompt_lengths": [needs[slot] for slot in slots],
                },
            )
            injected = self._bench_inject_prefill(
                prompt_lens=[needs[slot] for slot in slots],
                max_tokens=1,
                cache_salts=[chain["salts"][slot] for slot in slots],
            )
            if injected != len(slots):
                self._bench_finish_warmup("real_seed_injection_failed")
                self._bench_point_failed(
                    point,
                    contract.REASON_CACHED_STATE_UNAVAILABLE,
                    f"{injected} of {len(slots)} requests that compute its prefixes were injected",
                )
                return
            logger.info(
                "Benchmark prefill REAL-SEED staging: kv=%d batch_size=%d slots=%d chain_depths=%s -> %s",
                point.total_kv_read_tokens,
                point.batch_size,
                len(slots),
                chain["depth"],
                needs,
            )
        self._bench_realseed_ready = (
            point,
            list(kv_read_lengths),
            list(new_token_lengths),
        )
        self._bench_realseed_stage = "warm"

    def _bench_realseed_tail(
        self, chain: dict, salt: str, slot: int, seed_len: int, length: int, following: Sequence[int]
    ) -> list[int]:
        """The ``length`` tokens of a prompt behind the computed prefix of its slot, unlike all that follows it so far.

        Every prompt of a slot has the cache salt of its chain, so only its tokens keep a prompt from hitting more
        than the prefix: blocks of an earlier tail, or of the chain itself, whose text goes on with ``following``
        and may be computed deeper than this prefix. Texts of a dataset are alike now and then. The later one then
        starts a token further on, until its first cache unit is a new one. A tail that no hit can reach may be
        like another: vLLM computes the last token of a prompt again, or as many as it hashes ahead.
        """
        unit = self._bench_cache["hash_block_tokens"]
        can_hit = length >= unit if self.num_hash_lookahead_tokens else length > unit
        taken = chain["tail_heads"]
        taken.add((slot, seed_len, array("I", following).tobytes()))
        for skipped in range(_REAL_SEED_TAIL_STARTS):
            start = self._bench_synthetic_token_ids(salt, skipped + min(unit, length), keep=True)[skipped:]
            head = (slot, seed_len, array("I", start).tobytes())
            if not can_hit or head not in taken:
                break
        taken.add(head)
        return self._bench_synthetic_token_ids(salt, skipped + length)[skipped:]

    def _bench_realseed_pending_step(self) -> bool:
        """Real-seed shots 2 and 3 for the parked point, one per scheduler
        pass once the previous shot's requests have drained.

        Shot 2 (warm): the same shape -- seeded prefix plus a throwaway tail
        -- unbooked, so the timed shot does not pay the first-execution cost
        of a new shape. (The collection image measured that cost at +23% on
        DeepSeek-V4-Flash for kv=0 points timed right after a shape change;
        kv=0 points are not covered by this path.)

        Shot 3 (measured): seeded prefix plus a fresh tail; the expected
        prefix-cache hit is validated before the requests are admitted. On a
        hit that is too short the point is re-staged once (the depth registry
        lives in scheduler memory while the blocks live in vLLM's LRU prefix
        cache, so an evicted chain is healed by recomputing it) and fails only
        on a second one. Attention-DP ranks that lost the same blocks re-stage
        in step. A hit that is too long comes from the texts, which another
        stage would not change, so the point fails at once. Returns True when
        a shot was issued (or a replica was discarded) and the caller must not
        start a new point.
        """
        if self._bench_realseed_ready is None:
            return False
        point, kv_read_lengths, new_token_lengths = self._bench_realseed_ready
        # The caller waits for the previous preparation requests to drain.
        # Completion alone does not prove a cache hit or exact shape warming.
        self._bench_finish_warmup()
        chain = self._bench_realseed_chain(point.batch_size)
        # Reproduce the proof tokens after the cached prefix too: either the
        # legacy EAGLE block or the tokens covered by lookahead hashes. Only
        # the remaining tail differs between the warm and measured shots.
        seed_lens = [self._bench_seed_prompt_len(kv) for kv in kv_read_lengths]
        for slot, seed_len in enumerate(seed_lens):
            if chain["depth"][slot] < seed_len:
                chain["depth"][slot] = seed_len
        prompt_lens = [
            new_tokens + kv_read_tokens
            for new_tokens, kv_read_tokens in zip(new_token_lengths, kv_read_lengths, strict=True)
        ]

        point_key = self._bench_point_content_key(point)
        unit = self._bench_cache["hash_block_tokens"]

        def prompts(tail_tag: str) -> list[list[int]]:
            # Eager warmup must not leave the measured tail in the prefix
            # cache: only the intentionally shared seed prefix may hit.
            if EAGER_WARMUP_REASON in point.sample_reasons:
                tail_tag = f"{tail_tag}_eager_warmup"
            out: list[list[int]] = []
            for slot, (prompt_len, seed_len) in enumerate(zip(prompt_lens, seed_lens, strict=True)):
                # The prefix, and the cache unit with which the text of its chain goes on.
                seed = self._bench_synthetic_token_ids(chain["salts"][slot], min(prompt_len, seed_len + unit))
                salt = f"point:{point_key}:{tail_tag}:slot{slot}"
                tail = self._bench_realseed_tail(
                    chain, salt, slot, seed_len, prompt_len - seed_len, following=seed[seed_len:]
                )
                out.append(seed[:seed_len] + tail)
            return out

        if self._bench_realseed_stage == "warm":
            self._bench_current_point = None
            self._bench_current_passes = []
            self._bench_begin_warmup(
                "real_prefix_shape",
                {"point": asdict(point), "prompt_lengths": prompt_lens},
            )
            injected = self._bench_inject_prefill(
                prompt_lens=prompt_lens,
                max_tokens=1,
                cache_salts=chain["salts"],
                prompt_token_ids_list=prompts("rswarm"),
            )
            if injected != point.batch_size:
                self._bench_finish_warmup("real_seed_warm_injection_failed")
                self._bench_realseed_ready = None
                self._bench_realseed_retried = False
                self._bench_point_failed(
                    point,
                    contract.REASON_CACHED_STATE_UNAVAILABLE,
                    f"{injected} of {point.batch_size} requests that warm its shape were injected",
                )
                return True
            self._bench_realseed_stage = "measure"
            return True
        self._bench_realseed_ready = None
        self._bench_realseed_stage = "warm"
        self._bench_current_passes = []
        self._bench_current_point = point
        self._bench_expected_passes = 1
        self._bench_extra_steps_left = 0
        # No new_step_starts() here: the seeded blocks were produced by the
        # staging/warm requests, whose forward passes completed before this
        # pass, so vLLM's same-step hit guard does not apply (the fake-prefix
        # path needs it because its blocks have no producer).
        injected = self._bench_inject_prefill(
            prompt_lens=prompt_lens,
            max_tokens=1,
            cache_salts=chain["salts"],
            expected_kv_read_tokens=list(kv_read_lengths),
            prompt_token_ids_list=prompts("rsm"),
        )
        if injected != point.batch_size:
            self._bench_current_point = None
            planned, hit = self._bench_wrong_hit
            if hit < planned and not self._bench_realseed_retried:
                # The chain the registry believed in is gone (evicted, or a
                # stale depth after a shed): forget it and re-stage once.
                logger.warning(
                    "Benchmark prefill REAL-SEED hit validation missed; re-staging the chain once: %s",
                    point,
                )
                self._bench_realseed_retried = True
                chain["depth"] = [0] * point.batch_size
                self._bench_realseed_stage_point(point, kv_read_lengths, new_token_lengths)
                return True
            self._bench_realseed_retried = False
            problem = "missed the prefix cache twice" if hit < planned else "hit more in the prefix cache than planned"
            self._bench_point_failed(
                point,
                contract.REASON_CACHED_STATE_INVALID,
                f"its computed prefixes {problem}: a request read {hit} cached tokens, planned {planned}",
            )
            return True
        self._bench_realseed_retried = False
        self._bench_sync_pending = True
        logger.info(
            "Benchmark prefill REAL-SEED measured: total_tokens=%d total_kv_reads=%d batch_size=%d",
            point.total_prefill_tokens,
            point.total_kv_read_tokens,
            point.batch_size,
        )
        return True

    def _bench_step_prefill(self) -> SchedulerOutput | None:
        if self._bench_drain_if_pending():
            pass  # fall through to inject next point

        elif self._bench_active_req_ids:
            still_alive = any(rid in self.requests for rid in self._bench_active_req_ids)
            if (
                self._bench_realseed_ready is not None
                and self._bench_synchronizer is None
                and self._bench_soft_timeout_elapsed()
            ):
                # These requests only prepare the parked point, which the boundary below drops. Attention-DP ranks read
                # the clock on their own, so they finish the shot and decide together after it.
                self._bench_finish_warmup("time_budget")
                still_alive = False
            if (
                self._bench_current_point is not None
                and not self._bench_current_passes
                and self._bench_point_result_timed_out()
            ):
                if self._bench_gpu_begin_wait():
                    # Attention DP with GPU timing: the ranks that recorded their sample take a flush step
                    # now, and this rank takes it with them before the result exchange.
                    return None
                self._bench_save_current_point()
            if still_alive:
                return None
            if self._bench_gpu_begin_wait():
                return None
            self._bench_save_current_point()
            self._bench_cleanup_requests()
            if self._bench_transition_to_timeout_done():
                return None
            self._bench_drain_pending = True
            return None

        if self._bench_realseed_ready is not None:
            # No pass of a parked point is measured yet, so between its shots it is the next point of the queue.
            point = self._bench_realseed_ready[0]
            self._bench_grid.appendleft(point)
            if self._bench_stop_at_timeout_boundary("prefill"):
                self._bench_realseed_ready = None
                self._bench_finish_warmup()
                if EAGER_WARMUP_REASON in point.sample_reasons:
                    self._bench_finish_eager_warmup(point, reason="time_budget", validated=False)
                self._bench_close_point()
                return None
            self._bench_grid.popleft()
        if self._bench_realseed_pending_step():
            return None
        if self._bench_stop_at_timeout_boundary("prefill"):
            return None

        next_point = self._bench_pop_next("prefill")
        if next_point is None:
            if contract.PHASE_DECODE in self._bench_phases:
                self._bench_phase = _BenchPhase.DECODE_SWEEP
                logger.info("Benchmark: entering DECODE_SWEEP")
            else:
                self._bench_phase = _BenchPhase.DONE
            return None
        point = next_point

        self._bench_current_passes = []
        self._bench_prompt_evidence = None
        new_token_lengths = bench_grid.expanded(bench_grid.balanced_split(point.total_prefill_tokens, point.batch_size))
        kv_read_lengths = [0] * point.batch_size
        if point.total_kv_read_tokens > 0:
            unit = self._bench_cache["hash_block_tokens"]
            kv_read_lengths = bench_grid.expanded(
                bench_grid.balanced_split(point.total_kv_read_tokens, point.batch_size, unit)
            )
        if point.total_kv_read_tokens > 0 and self._bench_real_prefix:
            self._bench_realseed_retried = False
            self._bench_realseed_stage_point(point, kv_read_lengths, new_token_lengths)
            return None
        if point.total_kv_read_tokens > 0:
            point.sample_reasons.append(PREFILL_FAKE_PREFIX_REASON)
            cache_salts = [f"__bench_kv_seed_{self._bench_seq}_{index}" for index in range(point.batch_size)]
            point_key = self._bench_point_content_key(point)
            content_salts = [f"point:{point_key}:fake_prefix:slot{index}" for index in range(point.batch_size)]
            if not self._bench_cache_fake_prefixes(
                prefix_lengths=[self._bench_seed_prompt_len(kv_read_tokens) for kv_read_tokens in kv_read_lengths],
                cache_salts=cache_salts,
                content_salts=content_salts,
            ):
                self._bench_point_failed(
                    point,
                    contract.REASON_CACHED_STATE_UNAVAILABLE,
                    f"the KV pool cannot hold its synthetic prefixes, cached tokens per request {kv_read_lengths}",
                )
                return None

            # vLLM blocks same-step prefix hits until the producer's forward
            # pass completes. Synthetic blocks have no producer, so advance
            # only the cache manager's step guard before validating the hit.
            self.kv_cache_manager.new_step_starts()

            self._bench_current_point = point
            self._bench_expected_passes = 1
            self._bench_extra_steps_left = 0
            injected = self._bench_inject_prefill(
                prompt_lens=[
                    new_tokens + kv_read_tokens
                    for new_tokens, kv_read_tokens in zip(new_token_lengths, kv_read_lengths, strict=True)
                ],
                max_tokens=1,
                cache_salts=cache_salts,
                expected_kv_read_tokens=kv_read_lengths,
                content_salts=content_salts,
            )
            if injected != point.batch_size:
                self._bench_point_failed(
                    point,
                    contract.REASON_CACHED_STATE_INVALID,
                    f"its synthetic prefixes missed the prefix cache, expected hits {kv_read_lengths}",
                )
                return None
            self._bench_sync_pending = True
            logger.info(
                "Benchmark prefill: total_tokens=%d total_kv_reads=%d batch_size=%d",
                point.total_prefill_tokens,
                point.total_kv_read_tokens,
                point.batch_size,
            )
            return None

        self._bench_current_point = point
        self._bench_expected_passes = 1
        self._bench_extra_steps_left = 0
        injected = self._bench_inject_prefill(
            prompt_lens=new_token_lengths,
            max_tokens=1,
        )
        if injected != point.batch_size:
            self._bench_point_failed(
                point,
                rules.REASON_INJECTION_FAILED,
                f"{injected} of {point.batch_size} prefill requests were injected",
            )
            return None
        self._bench_sync_pending = True
        logger.info(
            "Benchmark prefill: total_tokens=%d total_kv_reads=0 batch_size=%d",
            point.total_prefill_tokens,
            point.batch_size,
        )
        return None

    # ------------------------------------------------------------------
    # KVWARM -- real-content KV warmup
    # Mechanism: one fleet of mutually distinct real-text chains per decode
    # batch rung (ShareGPT even-half pool, built through chunked prefill and
    # then parked resident); each measurement point (B, kv) injects shadow
    # requests that share the full prefix blocks of the chains
    # (reference-counted, never written) and own private tail blocks for the
    # positions they write (_kvwarm_register_shadow), and runs the two-step
    # measurement. Chains live in a registry of their own (_kvwarm_chain_ids).
    # ------------------------------------------------------------------

    _kvwarm_native: bool = False
    # Only the current fleet resumed from a ready native stage has this guarantee.
    _kvwarm_native_active: bool = False
    _kvwarm_stage_point: BenchmarkPoint | None = None
    _kvwarm_native_resume_ids: set[str] | None = None
    _kvwarm_stage_t0: float
    _kvwarm_stage_batch: int | None
    # Stage depth by ``_kvwarm_plan_key``: a batch rung, or one native execution.
    _kvwarm_plan: dict
    # The texts of the dataset, the tokenizer and the tokens each chain has drawn, while the run builds prompts.
    _kvwarm_texts: list[str] | None = None
    _kvwarm_tok: Any = None
    _kvwarm_token_cache: dict[int, tuple[list[int], int, array]]
    # Local outcome ``(batch, ok, detail)`` of the active stage once this
    # rank's build has closed, held until the group's round says every rank
    # is done (``_kvwarm_stage_round``).
    _kvwarm_stage_local: tuple[int | None, bool, dict] | None = None
    # Rounds this rank has run; carried in every round so a rank that fell
    # out of lockstep is detected instead of waited for.
    _kvwarm_round_seq: int = 0
    # Real-KV prefill seeding state: per-batch-size seed chains, the parked
    # point with its per-request KV and new-token lengths, which shot
    # ("warm" | "measure") comes next, and whether the point was staged again.
    _bench_rsc: dict[int, dict] | None = None
    _bench_realseed_ready: tuple[BenchmarkPoint, list[int], list[int]] | None = None
    _bench_realseed_stage: str = "warm"
    _bench_realseed_retried: bool = False
    # Planned and found cached tokens of the request that last failed the check of its prefix-cache hit.
    _bench_wrong_hit: tuple[int, int] = (0, 0)

    def _kvwarm_state_layer_groups(self) -> list[str]:
        """Recurrent groups, whose exact state no shared chain can provide.

        Native exact-context warm-up admits them: each point computes its own
        state. The shared-chain path still needs random-state mode (private
        synthetic slots) or live-state mode (the chain's deeper live state).
        """
        names = []
        for group in self.kv_cache_manager.kv_cache_config.kv_cache_groups:
            if _kv_group_is_state(group):
                names.append(next(type(spec).__name__ for spec in _kv_group_specs(group) if _kv_spec_is_state(spec)))
        return names

    def _kvwarm_native_layout(self) -> bool:
        """Layouts whose decode state must come from each point's own prefill.

        A deep parked chain may have evicted the history a shallower point
        needs (finite windows, including Inkling's convolution cache), and a
        recurrent state cannot be borrowed from a chain at another depth.
        Native allocation and forward execution build both exactly. Necessary,
        not sufficient: the gate also requires experts or state layers.
        """
        policies = [_kv_group_policy(group) for group in self.kv_cache_manager.kv_cache_config.kv_cache_groups]
        return (
            not self._bench_random_kda
            and any(p in ("window", "state") for p in policies)
            and all(p in ("full", "window", "state") for p in policies)
        )

    def _kvwarm_settle_strategy(self, has_expert_layers: bool) -> tuple[str, str | None]:
        """How the decode contexts of the run are warmed, or why they are not: ``(strategy, skip reason)``.

        Random-state mode also admits hybrid MoE without EP: its attention
        prefixes are real, while recurrent states remain private and synthetic.
        Native warm-up instead prefills and continues each point's own requests
        for models with experts or recurrent-state layers whose layout
        qualifies (``_kvwarm_native_layout``); this needs neither expert
        parallelism nor prefix caching. The words are those of ``vllmbench_grid`` and ``vllmbench_rules``.
        """
        none, request = bench_grid.STRATEGY_NONE, self._bench_config.request
        if contract.PHASE_DECODE not in request["workload"]["phases"]:
            return none, None
        if request["state"]["decode_context"] == contract.STATE_SYNTHETIC:
            return none, rules.SKIP_FLAG_OFF
        state_groups = self._kvwarm_state_layer_groups()
        # Native for MoE with or without EP, or recurrent-state layers; dense
        # attention-only stays synthetic. TP-only MoE with a qualifying layout
        # stays native, not balanced by construction: Inkling's convolution cache
        # is a SlidingWindowSpec that the layout cannot tell apart from other
        # finite windows, and must stay exact.
        if self._kvwarm_native_layout() and (has_expert_layers or state_groups):
            return bench_grid.STRATEGY_NATIVE, None
        if not has_expert_layers:
            return none, rules.SKIP_DENSE_MODEL_CONTENT_INSENSITIVE
        if not self.cache_config.enable_prefix_caching:
            # The batch rungs rely on prefix-cache generational extension
            # to deepen incrementally; with prefix cache off a full chain
            # rebuild is prohibitively expensive -- prefer skipping.
            return none, rules.SKIP_PREFIX_CACHING_DISABLED
        if state_groups and not self._bench_random_kda and not self._bench_hybrid_live_state:
            return none, rules.SKIP_HYBRID_STATE_LAYERS_UNSUPPORTED
        if self._bench_random_kda and not self._kvwarm_random_state_resolved():
            return none, rules.SKIP_RANDOM_STATE_MANAGER_UNRESOLVED
        # TP balances each expert across ranks, but activation and
        # routing still depend on content. Pure-TP MoE needs the same
        # real-KV preparation as EP before timing decode forwards.
        return bench_grid.STRATEGY_SHARED, None

    def _kvwarm_release_heavy_state(self) -> None:
        """Drop benchmark-only host state before the scheduler resumes serving.

        The seeding texts, tokenizer and per-chain token caches can hold
        hundreds of MB; none of it is needed once the sweep is over (success
        or abort).
        """
        if self._kvwarm_chain_ids:
            self._kvwarm_shed_chains()
        self._kvwarm_texts = None
        self._kvwarm_tok = None
        self._kvwarm_token_cache = {}

    # ------- Dataset text: lazy tokenize -------

    def _kvwarm_tokenizer(self):
        """Lazily construct and cache the seeding-text tokenizer."""
        if self._kvwarm_tok is None:
            from transformers import AutoTokenizer

            model = self.vllm_config.model_config
            self._kvwarm_tok = AutoTokenizer.from_pretrained(
                model.tokenizer,
                trust_remote_code=bool(getattr(model, "trust_remote_code", False)),
            )
        return self._kvwarm_tok

    def _kvwarm_chain_token_ids(self, chain_index: int, depth: int) -> list:
        """Deterministic chain assembly: seed = (content seed, dp_rank, chain);
        conversation-level shuffle and packing. Per-chain caches grow
        monotonically -- across generations a chain only extends, never
        recomputes (prefix-cache hits also require the chain prefix to be
        byte-stable)."""
        texts = self._kvwarm_texts
        if texts is None:
            raise RuntimeError("KVWARM: no dataset text was loaded for this run")
        tokens, cursor, order = self._kvwarm_token_cache.get(chain_index, ([], 0, None))
        if order is None:
            rng = random.Random(f"content-v1:{self._bench_content_seed}:{self._fpm_dp_rank}:{chain_index}")
            # An array: a list of every conversation costs eight times the memory in each chain that stays, and the
            # garbage collection walks it.
            order = array("I", range(len(texts)))
            rng.shuffle(order)
        if len(tokens) < depth:
            tok = self._kvwarm_tokenizer()
            while len(tokens) < depth and cursor < len(order):
                tokens.extend(tok.encode(texts[order[cursor]], add_special_tokens=False))
                cursor += 1
            if len(tokens) < depth:
                raise _BenchmarkFailure(
                    contract.REASON_CONTENT_TOO_SHALLOW,
                    f"one chain of the dataset holds {len(tokens)} tokens, a prompt needs {depth}",
                )
        self._kvwarm_token_cache[chain_index] = (tokens, cursor, order)
        return tokens[:depth]

    # ------- Warmup state machine (intercepts before phase dispatch) -------

    @staticmethod
    def _kvwarm_admission_cap(manager) -> int | None:
        cap = getattr(manager, "max_admission_blocks_per_request", None)
        return cap if isinstance(cap, int) and cap > 0 else None

    def _kvwarm_circular_table_manager(self, manager) -> bool:
        """True for groups whose block table is a fixed-length circular buffer rather
        than a position-indexed table (GLM5-Next's k-pool tail: one block per request,
        excluded from prefix caching). Sliding-window / chunked-local groups are
        admission-capped too, but keep positional tables with null placeholders for
        expired positions, so they take the positional path.

        vLLM's ``CircularBufferManager`` is recognized by class first: it carries a
        spec but no admission cap, so the cap-based check below would miss it.
        """
        if CircularBufferManager is not None and isinstance(manager, CircularBufferManager):
            return True
        spec = getattr(manager, "kv_cache_spec", None)
        if spec is None:
            # Newer vLLM: the group's manager class is the allocation policy. Its
            # CircularBufferManager has no admission cap, and a bounded-replay
            # window is also left out of prefix caching but stays positional.
            group = _kv_manager_group(manager, self.kv_cache_manager.kv_cache_config)
            manager_cls = getattr(group, "manager_cls", None)
            return (
                CircularBufferManager is not None
                and isinstance(manager_cls, type)
                and issubclass(manager_cls, CircularBufferManager)
            )
        if self._kvwarm_admission_cap(manager) is None:
            return False
        return getattr(spec, "participates_in_prefix_caching", True) is False

    def _kvwarm_ring_blocks(self, manager) -> int:
        """Blocks a circular table holds per request: its admission cap, or the one
        block that newer vLLM's CircularBufferManager claims."""
        return self._kvwarm_admission_cap(manager) or 1

    def _kvwarm_live_state_manager(self, manager) -> bool:
        """Recurrent-state groups served by live-state borrowing (hybrid live-state mode,
        random mode off).
        """
        # Keyed on the KV-cache spec like the eligibility gate ("Mamba" in the spec
        # name) and the random-state path (``kv_spec_is_state``), not on
        # manager class names, so a vLLM rename or subclass cannot silently route a
        # recurrent group to the positional path. The k-pool tail is not a recurrent
        # state table; it is served by the circular-table predicate.
        specs = self._kvwarm_manager_specs(manager)
        return (
            self._bench_hybrid_live_state
            and not self._bench_random_kda
            and any(_kv_spec_is_state(spec) for spec in specs)
        )

    def _kvwarm_random_state_manager(self, manager) -> bool:
        """Recurrent-state managers served by private random-state blocks. The
        manager's specs resolve through the same group binding (and predicate) that
        ``_kv_group_is_state`` uses, on either vLLM KV API."""
        return self._bench_random_kda and any(_kv_spec_is_state(spec) for spec in self._kvwarm_manager_specs(manager))

    def _kvwarm_random_state_resolved(self) -> bool:
        """Every recurrent-state group maps to a manager the random-state path
        recognizes. Otherwise registration would share chain blocks positionally
        for an unmatched state manager, which random mode exists to prevent."""
        managers = self.kv_cache_manager.coordinator.single_type_managers
        matched = sum(1 for m in managers if self._kvwarm_random_state_manager(m))
        return matched >= len(self._kvwarm_state_layer_groups())

    def _kvwarm_manager_specs(self, manager) -> list:
        return _kv_manager_specs(manager, self.kv_cache_manager.kv_cache_config)

    def _kvwarm_plan_key(self, point) -> int | tuple[int, int, int]:
        if self._kvwarm_native:
            return (point.benchmark_id, point.batch_size, point.total_kv_read_tokens)
        return point.batch_size

    def _kvwarm_native_pool_shortfall(self) -> int:
        """Check the remaining native allocation headroom before ranks agree."""
        manager = self.kv_cache_manager
        contexts = [len(self._kvwarm_chain_prompts[req_id]) for req_id in self._kvwarm_chain_ids]
        resident = sum(
            not block.is_null
            for group in manager.coordinator.single_type_managers
            for req_id in self._kvwarm_chain_ids
            for block in group.req_to_blocks[req_id]
        )
        required = bench_grid.native_required_blocks(self._bench_plan.inputs, [(length, 1) for length in contexts])
        return max(0, required - resident - manager.block_pool.get_num_free_blocks())

    def _bench_injected_lengths(self, point: BenchmarkPoint) -> list[int]:
        """The prompt length each request of a decode point is admitted with, one token short of its context."""
        contexts = bench_grid.balanced_split(point.total_kv_read_tokens, point.batch_size)
        return [max(1, context - 1) for context in bench_grid.expanded(contexts)]

    def _kvwarm_plan_covers(self, point) -> bool:
        """Plan-level coverage decision (independent of live chains): the shared
        source of truth for chain building and injection dispatch. A stage that failed covers nothing."""
        if not self._kvwarm_plan.get(self._kvwarm_plan_key(point)):
            return False
        return self._bench_plan.covers(point.batch_size, point.total_kv_read_tokens)

    def _kvwarm_step_busy(self) -> bool:
        """DECODE_SWEEP phase: chain-fleet build/park/turnover. True = hand this
        step back to the real scheduler.

        Under attention-DP every idle step runs one stage round
        (``_kvwarm_stage_round``): each rank reports whether it is still
        building, and the group settles the rung in the same step on every
        rank, so the rung's first point is injected on the same step
        everywhere and no rank ever blocks in the point's READY barrier while
        a peer still runs a collective.

        Chains shed while their last step is still in flight leave their
        blocks behind the deferred-free fence; every shed branch then yields
        the step (an idle pass for the real scheduler) until the in-flight
        output has drained them, so nothing draws from a pool that is still
        owed those blocks.

        The ranks share the deadline and read the clock on their own, so two ranks can
        evaluate the same step on opposite sides of the deadline: one starts
        the next build while the other heads for the timeout boundary and
        waits there for a peer that is building, and the group aborts on the
        protocol timeout. The window is the ranks' skew on that one step;
        closing it takes a group decision before every build, which this
        code does not make."""
        if not self._kvwarm_plan:
            return False
        if self._bench_active_req_ids or self._bench_current_point is not None:
            return False
        if self._kvwarm_building:
            if self._bench_soft_timeout_elapsed() or self._bench_stop_requested:
                # Soft timeout mid-build: never finish this fleet. Close the
                # stage as failed so the group leaves the rung the same way.
                closed = self._kvwarm_stage_outcome(False, {"soft_timeout": True})
            else:
                closed = self._kvwarm_monitor_build()
            if self._bench_synchronizer is None:
                # dp=1: the build's steps, and the step that closes it, are
                # idle steps for the real scheduler.
                return closed
        if self._bench_synchronizer is not None and self._kvwarm_stage_round():
            return True
        grid = self._bench_grid
        nxt = grid[0] if grid and grid[0].point_type == "decode" else None
        if nxt is None:
            self._kvwarm_shed_chains()
            return self._bench_frees_pending()
        if self._bench_soft_timeout_elapsed() or self._bench_stop_requested:
            # Soft timeout: never build another fleet. Release the chains and
            # let the decode step reach the coordinated timeout boundary.
            if self._kvwarm_chain_ids:
                self._kvwarm_shed_chains()
            return self._bench_frees_pending()
        if not self._kvwarm_plan_covers(nxt):
            # Fake-fallback points need the whole pool: release the chains back
            # to the pool first, then let fake injection proceed.
            if self._kvwarm_chain_ids:
                self._kvwarm_shed_chains()
            return self._bench_frees_pending()
        new_native_point = self._kvwarm_native and (
            not self._kvwarm_chain_ids
            or self._kvwarm_stage_point is None
            or self._kvwarm_plan_key(self._kvwarm_stage_point) != self._kvwarm_plan_key(nxt)
        )
        if self._kvwarm_stage_batch != nxt.batch_size or new_native_point:
            self._kvwarm_shed_chains()
            if self._bench_frees_pending():
                return True  # the next fleet would draw from blocks still fenced
            if self._kvwarm_native:
                self._kvwarm_start_stage(
                    nxt.batch_size,
                    self._kvwarm_plan[self._kvwarm_plan_key(nxt)],
                    point=nxt,
                )
            else:
                self._kvwarm_start_stage(nxt.batch_size, self._kvwarm_plan[nxt.batch_size])
            return True
        return False

    def _kvwarm_start_stage(self, batch: int, depth: int, *, point: BenchmarkPoint | None = None) -> None:
        """Launch real prefills, at each admission context for finite windows."""
        depths = [depth] * batch
        if self._kvwarm_native:
            if point is None:
                raise ValueError("native KV warm-up requires an exact benchmark point")
            depths = self._bench_injected_lengths(point)
        self._kvwarm_stage_point = point
        t0 = time.monotonic()
        for i, request_depth in enumerate(depths):
            tokens = self._kvwarm_chain_token_ids(i, request_depth)
            req_id = f"__kvwarm_chain_{self._kvwarm_seq}"
            self._kvwarm_seq += 1
            req = Request(
                request_id=req_id,
                prompt_token_ids=tokens,
                sampling_params=SamplingParams(max_tokens=100_000, ignore_eos=True),
                pooling_params=None,
                block_hasher=self._bench_block_hasher,
                # Only shared-prefix stages reuse salts across generations.
                # Native points own all writable blocks, including partial tails.
                cache_salt=(
                    f"__kvwarm_native_{self._fpm_dp_rank}_{req_id}"
                    if self._kvwarm_native
                    else f"__kvwarm_{self._fpm_dp_rank}_{i}"
                ),
            )
            self.add_request(req)
            self._kvwarm_chain_ids.append(req_id)
            self._kvwarm_chain_prompts[req_id] = tokens
        self._kvwarm_stage_batch = batch
        self._kvwarm_building = True
        self._kvwarm_stage_t0 = t0
        logger.info("KVWARM: stage build batch=%d depth=%d", batch, depth)

    def _kvwarm_monitor_build(self) -> bool:
        """Track chain prefills for the active stage; True while building."""
        pending = False
        vanished = []
        for req_id in self._kvwarm_chain_ids:
            req = self.requests.get(req_id)
            if req is None:
                # Length-stop / exception reclaim: drop the chain and degrade
                # (points that lose coverage fall back to fake) -- not fatal.
                logger.warning("KVWARM: chain %s vanished during build; degrading", req_id)
                vanished.append(req_id)
                continue
            target = len(self._kvwarm_chain_prompts[req_id])
            if self._kvwarm_native and req.num_computed_tokens > target:
                return self._kvwarm_stage_outcome(False, {"context_overshoot": req_id})
            if req.num_computed_tokens >= target:
                running = self.running  # type: ignore[has-type]
                if any(r.request_id == req_id for r in running):
                    # Park: leave the scheduler's view; blocks and requests
                    # stay resident.
                    self.running = [r for r in running if r.request_id != req_id]
                if getattr(req, "num_output_placeholders", 0) > 0:
                    # Async scheduling advances num_computed_tokens when a step is
                    # scheduled, not when its output lands. Parking stops new steps;
                    # the stage is ready only once every parked chain's in-flight
                    # tokens drained, so no shadow reads KV still being written.
                    pending = True
            else:
                pending = True
        if vanished:
            # A partially built fleet cannot serve its stage: surviving chains
            # would only pin KV that the next stage or fake injection needs. Fail
            # the whole stage and release the survivors. The points the stage
            # served lose real-KV coverage: every point of the batch rung for
            # shared chains, the one point for native prefills. Outside
            # attention-DP they take the fake-injection fallback; under
            # attention-DP they fail the run, because fake injection is not
            # rank-consistent.
            logger.warning(
                "KVWARM: %d chain(s) of stage batch=%s vanished during the "
                "build; failing the stage, its points fall back to fake injection "
                "(fatal under attention-DP)",
                len(vanished),
                self._kvwarm_stage_batch,
            )
            return self._kvwarm_stage_outcome(False, {"vanished": len(vanished)})
        if pending:
            return True
        if self._kvwarm_native:
            shortfall = self._kvwarm_native_pool_shortfall()
            if shortfall:
                return self._kvwarm_stage_outcome(False, {"pool_shortfall": shortfall})
        elif self._bench_synchronizer is not None:
            # Under attention-DP the rung's verdict is shared, so the pool
            # check injection repeats per point runs here for the whole rung
            # first: a rank failing one point on its own would fork the
            # group. The per-point check stays as the last line of defence.
            shortfall = self._kvwarm_stage_shadow_shortfall(self._kvwarm_stage_batch)
            if shortfall:
                logger.warning(
                    "KVWARM: pool short of %d block(s) for the shadows of stage "
                    "batch=%s; failing the stage for the group",
                    shortfall,
                    self._kvwarm_stage_batch,
                )
                return self._kvwarm_stage_outcome(False, {"pool_shortfall": shortfall})
        secs = time.monotonic() - self._kvwarm_stage_t0
        return self._kvwarm_stage_outcome(
            True,
            {
                "depth": max(
                    (len(v) for v in self._kvwarm_chain_prompts.values()),
                    default=0,
                ),
                "build_seconds": round(secs, 3),
            },
        )

    def _kvwarm_stage_outcome(self, ok: bool, detail: dict) -> bool:
        """Close the build of the active stage with its local outcome.

        A failed build releases its chains at once (a partial or unusable
        fleet only pins KV). Without a synchronizer the outcome is final and
        settles here; under attention-DP it waits in ``_kvwarm_stage_local``
        for the round in which every rank reports done
        (``_kvwarm_stage_round``). True either way: the step is idle.
        """
        batch = self._kvwarm_stage_batch
        if self._kvwarm_native and self._kvwarm_stage_point is not None:
            detail = {
                "benchmark_id": self._kvwarm_stage_point.benchmark_id,
                "total_kv_read_tokens": self._kvwarm_stage_point.total_kv_read_tokens,
                **detail,
            }
        self._kvwarm_building = False
        if not ok:
            self._kvwarm_shed_chains()
        if self._bench_synchronizer is None:
            self._kvwarm_stage_settle(batch, ok, detail)
            return True
        self._kvwarm_stage_local = (batch, ok, detail)
        return True

    def _kvwarm_stage_round(self) -> bool:
        """One stage round per idle step: exchange this rank's stage status
        with the group and apply the group's view.

        True when the stage machinery owns this step (a build chunk for the
        real scheduler, or an idle step while peers finish or the rung is
        settled); False when nothing is pending and the shared-state decisions
        of ``_kvwarm_step_busy`` may run. Every rank runs the round at the
        same point of the same step and blocks in it, so the group view
        arrives in the same step everywhere and the rung's first point is
        injected on the same step by every rank; no rank waits here while a
        peer is inside a forward pass. Attention-DP only: without a
        synchronizer the local outcome settled in ``_kvwarm_stage_outcome``."""
        local = self._kvwarm_stage_local
        synchronizer = self._bench_synchronizer
        if synchronizer is None:
            raise RuntimeError("attention-DP warm-up round without a synchronizer")
        if local is not None:
            batch, ok, _ = local
            phase = "done"
        else:
            batch = self._kvwarm_stage_batch
            ok = None
            phase = "building" if self._kvwarm_building else "none"
        self._kvwarm_round_seq += 1
        with self._bench_peer_exchange():
            view = synchronizer.stage_round(self._kvwarm_round_seq, batch, phase, ok)
        if not view.all_done:
            return phase != "none"
        if local is None:
            raise RuntimeError("attention-DP warm-up round settled a stage this rank never closed")
        verdict = view.ok
        if not isinstance(verdict, bool):
            raise RuntimeError("attention-DP warm-up round settled a stage without a verdict")
        batch, _, detail = local
        self._kvwarm_stage_local = None
        logger.info(
            "KVWARM: stage batch=%s settled by the group (ok=%s) at round %d",
            batch,
            verdict,
            self._kvwarm_round_seq,
        )
        if not verdict:
            detail = {**detail, "group_fallback": True}
            self._kvwarm_shed_chains()
        self._kvwarm_stage_settle(batch, verdict, detail)
        return True

    def _kvwarm_stage_settle(self, batch: int | None, ok: bool, detail: dict) -> None:
        """Record the final outcome of a stage. A failed stage has its plan
        depth zeroed, so the points it served lose coverage
        (``_kvwarm_plan_covers`` reads the plan): the whole batch rung for
        shared chains, the one point for native prefills. Outside attention-DP
        they take the fake-injection fallback; under attention-DP, and when the
        request asks for real contexts, they fail the run."""
        stages = self._kvwarm_meta["stages"]
        if ok:
            stages.append({"batch": batch, **detail})
            logger.info(
                "KVWARM: stage ready batch=%s (%.1fs)",
                batch,
                detail.get("build_seconds", 0.0),
            )
            return
        if self._kvwarm_native and self._kvwarm_stage_point is not None:
            self._kvwarm_plan[self._kvwarm_plan_key(self._kvwarm_stage_point)] = 0
        elif batch is not None:
            self._kvwarm_plan[batch] = 0
        stages.append({"batch": batch, "failed": True, **detail})
        logger.warning(
            "KVWARM: stage batch=%s failed (%s); its points fall back to fake injection (fatal under attention-DP)",
            batch,
            detail,
        )

    def _kvwarm_stage_shadow_shortfall(self, batch: int | None) -> int:
        """Free blocks the pool lacks for the shadows of the most demanding
        point this stage will serve, with its chains parked (0 when every
        point fits). Same per-point arithmetic as ``_kvwarm_inject_borrowed``
        (``_kvwarm_shadow_pool_shortfall``), with the full repeat count as
        headroom, so it bounds what injection will ask for."""
        headroom = self._bench_repeats
        worst = 0
        for point in self._bench_grid:
            if point.point_type != "decode" or point.batch_size != batch or not self._kvwarm_plan_covers(point):
                continue
            worst = max(worst, self._kvwarm_shadow_pool_shortfall(self._bench_injected_lengths(point), headroom))
        return worst

    def _kvwarm_shed_chains(self) -> None:
        """Retire every chain, parked or still building, and return its blocks.

        A parked chain is still RUNNING (only removed from ``self.running``);
        a building one sits in the waiting or running queue mid chunked
        prefill. The scheduler's abort path handles both, and blocks a step
        may still write stay behind the deferred-free fence (callers wait on
        ``_bench_frees_pending`` before drawing from the pool).
        """
        self._bench_finish_requests(list(self._kvwarm_chain_ids))
        self._kvwarm_chain_ids = []
        self._kvwarm_chain_prompts = {}
        self._kvwarm_stage_batch = None
        self._kvwarm_building = False
        # Preserve the exact point until its local/group outcome settles:
        # failed native stages retire only that point's plan entry.

    # ------- Shadow injection: borrow chain blocks, original two-step flow -------

    def _kvwarm_point_need(self) -> int:
        """Chain depth a real-KV decode point needs beyond its injected
        context: the admission write at ``injected`` plus one steady write per
        repeated step, i.e. ``1 + repeats``. Every real-KV point runs the
        repeat count of steady steps whatever its size
        (``_bench_step_decode``), and ``_kvwarm_register_shadow`` checks the
        chain blocks against the same ``injected + 1 + headroom`` span, so
        this is the single figure both the plan margin and coverage use."""
        return 1 + self._bench_repeats

    def _kvwarm_covers(self, point, injected_lengths) -> bool:
        """Whether the parked chains can serve every request of ``point``."""
        if not self._kvwarm_plan:
            return False
        if self._kvwarm_building or self._kvwarm_stage_batch is None:
            return False
        chains = self._kvwarm_chain_ids
        if len(chains) < point.batch_size:
            return False
        if self._kvwarm_native:
            return (
                self._kvwarm_stage_point is not None
                and self._kvwarm_plan_key(self._kvwarm_stage_point) == self._kvwarm_plan_key(point)
                and all(
                    (request := self.requests.get(chains[i])) is not None
                    and request.num_computed_tokens == injected
                    and request.num_output_placeholders == 0
                    and len(self._kvwarm_chain_prompts[chains[i]]) == injected
                    for i, injected in enumerate(injected_lengths)
                )
            )
        need = self._kvwarm_point_need()
        return all(
            injected + need <= len(self._kvwarm_chain_prompts[chains[i]]) for i, injected in enumerate(injected_lengths)
        )

    def _kvwarm_register_shadow(
        self, req_id: str, chain_id: str, ctx_len: int, headroom: int
    ) -> tuple[tuple[list[int], ...], list[int]]:
        """Register a measurement shadow with the KV-cache managers.

        The shadow shares the chain's full prefix blocks (reference-counted,
        never written) and owns private tail blocks for every position it
        writes (the admission token plus ``headroom`` steady steps). The tail
        is a copy-on-write fork of the chain's blocks when the manager offers
        CoW; otherwise it is zero-filled (the few sub-block slots below
        ``ctx_len`` then read zeros -- measurement-local, timing-neutral).
        With random KDA enabled, recurrent groups use private sparse state
        tables instead of chain blocks. The GPU worker initializes those slots
        after zeroing, before executing admission.
        Returns the shadow's block table per group and the block ids to zero.

        Registration is all-or-nothing across KV-cache groups. Every group's
        geometry is checked and its private tail taken from the pool before
        any chain block is referenced or any table written, so a chain too
        shallow for a later group or a pool that cannot supply its tail
        unwinds to a shadow that holds nothing: the tails already taken go
        back to the pool (``free_blocks`` drops the single reference
        ``get_new_blocks`` gave them) and no group is left with a
        half-registered shadow or an over-referenced chain prefix.

        Everything here runs in the untimed admission window; the measured
        steady steps allocate nothing.
        """
        manager = self.kv_cache_manager
        block_pool = manager.block_pool
        managers = manager.coordinator.single_type_managers
        staged: list[tuple[Any, int, list, list, list]] = []
        try:
            for mgr in managers:
                bs = int(getattr(mgr, "block_size", getattr(self.cache_config, "block_size", 16)))
                if self._kvwarm_random_state_manager(mgr):
                    # Recurrent state at a deep chain position cannot be
                    # truncated to this point's context. Allocate private
                    # states instead; the worker initializes their values.
                    # TODO: Support real KDA by checkpointing recurrent and
                    # conv state at each admission prefix (measured context
                    # minus one), then copying into private slots after native
                    # zeroing and outside timed steps. Advance warmup contexts
                    # in ascending order and bound snapshot residency; validate
                    # against normal prefill/decode and preserve source state.
                    first, end = recurrent_shadow_range(ctx_len, headroom, bs)
                    fresh = block_pool.get_new_blocks(end - first)
                    staged.append((mgr, first, [block_pool.null_block] * first, [], fresh))
                    continue
                n_shared = ctx_len // bs
                n_total = -(-(ctx_len + 1 + headroom) // bs)
                chain_blocks = list(mgr.req_to_blocks[chain_id])
                is_circular = self._kvwarm_circular_table_manager(mgr) and len(
                    chain_blocks
                ) <= self._kvwarm_ring_blocks(mgr)
                # A circular table (k-pool tail) is a fixed ring, never a positional
                # state table: it keeps its own geometry even when live-state mode is on
                # (the manager matches both predicates).
                is_live_state = not is_circular and self._kvwarm_live_state_manager(mgr) and bool(chain_blocks)
                if is_live_state:
                    # Recurrent state is read at ceil(ctx/bs)-1 and written at the
                    # admission and steady positions (``recurrent_shadow_range``); at an
                    # exact block boundary the read slot is the last SHARED entry, which
                    # may be a pruned/null checkpoint. Fork the whole read/write span
                    # privately.
                    n_shared, n_total = recurrent_shadow_range(ctx_len, headroom, bs)
                if is_circular:
                    # Circular fixed-length table (k-pool tail): the chain holds ``cap``
                    # blocks whatever its depth and the runner's table for the group has
                    # ``cap`` columns, so the shadow shares nothing and forks the
                    # chain's block(s) instead of walking positional indices.
                    n_shared = 0
                    n_total = len(chain_blocks)
                    tail_src = list(chain_blocks)
                else:
                    if n_total > len(chain_blocks):
                        raise RuntimeError(
                            f"KVWARM: chain {chain_id} too shallow for shadow {req_id}: "
                            f"needs {n_total} blocks, has {len(chain_blocks)}"
                        )
                    tail_src = chain_blocks[n_shared:n_total]
                if is_live_state:
                    # Live-state mode for recurrent groups: the state has no
                    # per-position history and the only valid state a chain holds is in
                    # its LIVE (last) block. Entries below it are align-mode retention
                    # checkpoints that may already be evicted and recycled; a shadow at
                    # ctx << chain depth forked from chain_blocks[ctx // bs] copies a
                    # stale block, its hidden state degenerates and MoE routing
                    # collapses (2-3x too-fast decode steps measured on GLM-5.3-Flash).
                    # Fork the private span from the live block instead: a valid,
                    # deeper-context state.
                    tail_src = [chain_blocks[-1]] * len(tail_src)
                fresh = block_pool.get_new_blocks(len(tail_src))
                staged.append((mgr, n_shared, chain_blocks[:n_shared], tail_src, fresh))
        except Exception:
            for _, _, _, _, fresh in staged:
                block_pool.free_blocks(fresh)
            raise
        table: list[list[int]] = []
        zero_ids: list[int] = []
        for mgr, n_shared, shared, tail_src, fresh in staged:
            random_state = self._kvwarm_random_state_manager(mgr)
            if not random_state:
                block_pool.touch(shared)
            apply_cow = getattr(mgr, "_apply_cow", None)
            if not random_state and callable(apply_cow):
                # Production redirects a *prefix-cache hit* to a CoW block, so
                # the source carries the request's hit-ref and the retained
                # release after the copy consumes exactly that ref. Give the
                # chain's tail blocks the same hit-ref here, otherwise the
                # release drops the chain's own reference (1 -> 0) and the
                # chain keeps pointing at a recycled block.
                block_pool.touch(tail_src)
                mgr.req_to_blocks[req_id] = shared + tail_src
                for offset, (src, dst) in enumerate(zip(tail_src, fresh, strict=False)):
                    apply_cow(req_id, n_shared + offset, src, dst)
            else:
                mgr.req_to_blocks[req_id] = shared + fresh
                zero_ids.extend(b.block_id for b in fresh)
            cached = getattr(mgr, "num_cached_block", None)
            if isinstance(cached, dict):
                # The shared prefix is already hashed by the chain; only the
                # shadow-owned (salted) tail may be cached under its own hash.
                cached[req_id] = n_shared
            table.append([b.block_id for b in mgr.req_to_blocks[req_id]])
        return tuple(table), zero_ids

    def _kvwarm_shadow_pool_shortfall(self, context_lengths, headroom: int) -> int:
        """Free blocks the pool lacks for the private tails of these shadows
        (0 when they fit). Uses the per-context reserve of the grid
        (``shadow_tail_blocks``) so planning, this check and the
        allocation in ``_kvwarm_register_shadow`` agree."""
        need = sum(bench_grid.shadow_tail_blocks(self._bench_cache, ctx_len, headroom) for ctx_len in context_lengths)
        return max(0, need - self._bench_available_blocks())

    def _kvwarm_take_cow_copies(self) -> list:
        """Drain the copy-on-write forks queued by shadow registration and
        release their retention references at once; returns the copies.

        vLLM retains both endpoints of a pending copy until the step that
        runs it has been processed, so a same-step free cannot recycle them.
        A shadow's endpoints are held for longer than that anyway: the source
        is a chain block the parked chain owns until the point's cleanup
        sheds it, and the destination sits in the shadow's own block table
        until the shadow is finished, both in the untimed window after the
        steady steps. Releasing the retentions here, instead of through the
        parent's deferred-free fence, keeps that release out of the admission
        step's ``update_from_output``, which under ``defer_block_free`` falls
        inside the steady step's measured inter-update window. Managers
        without copy-on-write have nothing to drain.
        """
        take_copies = getattr(self.kv_cache_manager, "take_kv_cache_block_copies", None)
        if not callable(take_copies):
            return []
        copies, retained = take_copies()
        if retained:
            self.kv_cache_manager.block_pool.free_blocks(retained)
        return copies

    def _kvwarm_inject_borrowed(self, context_lengths) -> SchedulerOutput:
        """Real-content counterpart of _bench_inject_fake_decode: the prompt is
        the chain's real token prefix; the block table shares the chain's
        prefix blocks and owns a private tail for the write positions (see
        ``_kvwarm_register_shadow``). Registration happens here, in the
        untimed admission window."""
        new_reqs_data: list = []
        num_scheduled_tokens: dict = {}
        zero_ids: list[int] = []
        # Steady steps this point will run (the repeat count, clipped only at
        # the model length): the shadow writes positions ctx .. ctx+headroom,
        # which is exactly what ``_kvwarm_point_need`` (1 + repeats) and the
        # plan margin reserve.
        headroom = max(1, self._bench_extra_steps_left)
        shortfall = self._kvwarm_shadow_pool_shortfall(context_lengths, headroom)
        if shortfall > 0:
            # Not enough free blocks for the private tails: register nothing
            # and hand back an empty step; the caller's injection-shortfall
            # path fails the point.
            # Under attention-DP the stage check (``_kvwarm_monitor_build``)
            # has already covered the rung, so this is the last line of
            # defence rather than the decision point.
            logger.warning(
                "KVWARM: pool short of %d block(s) for %d shadow tail(s); "
                "injecting nothing instead of over-referencing the chains",
                shortfall,
                len(context_lengths),
            )
            context_lengths = []
        try:
            for index, ctx_len in enumerate(context_lengths):
                chain_id = self._kvwarm_chain_ids[index]
                chain_req = self.requests[chain_id]
                chain_tokens = self._kvwarm_chain_prompts[chain_id]
                req_id = f"{RANDOM_KDA_REQUEST_PREFIX if self._bench_random_kda else '__bench_'}{self._bench_seq}"
                self._bench_seq += 1
                block_ids, req_zero_ids = self._kvwarm_register_shadow(req_id, chain_id, ctx_len, headroom)
                zero_ids.extend(req_zero_ids)
                prompt = list(chain_tokens[: ctx_len + 1])
                req = Request(
                    request_id=req_id,
                    prompt_token_ids=prompt,
                    # ignore_eos: a sampled EOS would route the shadow through the
                    # normal stop path, freeing chain blocks it never owned.
                    sampling_params=SamplingParams(max_tokens=100_000, ignore_eos=True),
                    pooling_params=None,
                    block_hasher=self._bench_block_hasher,
                    cache_salt=req_id,
                )
                req.num_computed_tokens = ctx_len
                req.status = RequestStatus.RUNNING
                self.requests[req_id] = req
                self.running.append(req)  # type: ignore[has-type]
                self._bench_active_req_ids.add(req_id)
                self._kvwarm_borrowed_ids.add(req_id)
                new_reqs_data.append(
                    NewRequestData(
                        req_id=req_id,
                        prompt_token_ids=prompt,
                        mm_features=[],
                        sampling_params=req.sampling_params,
                        pooling_params=None,
                        block_ids=block_ids,
                        num_computed_tokens=ctx_len,
                        lora_request=None,
                        prefill_token_ids=req._all_token_ids,
                    )
                )
                num_scheduled_tokens[req_id] = 1
                del chain_req  # blocks only; never mutate the chain request itself
        except Exception:
            # Shadows registered before the failure queued forks that will
            # never reach the worker; drop them now so their retentions do
            # not outlive the shadows the abort path is about to finish (a
            # block left referenced fails the prefix-cache reset).
            self._kvwarm_take_cow_copies()
            raise
        self._bench_prompt_evidence = bench_record.prompt_evidence(
            request.prompt_token_ids for request in new_reqs_data
        )
        output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=len(new_reqs_data),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=[],
            new_block_ids_to_zero=zero_ids or None,
        )
        copies = self._kvwarm_take_cow_copies()
        if copies:
            # The forks of the chain tails run with this admission step.
            output.kv_cache_block_copies = copies
        if self.connector is not None:
            output.kv_connector_metadata = self.connector.build_connector_meta(output)
        if self.ec_connector is not None:
            output.ec_connector_metadata = self.ec_connector.build_connector_meta(output)
        return output

    def _kvwarm_resume_native(self) -> SchedulerOutput | None:
        """Continue the prefills themselves; their private window state is exact."""
        req_ids = self._kvwarm_chain_ids
        # The stage prompts are this point's injected input. The admission
        # token is a sampled continuation, which prompt evidence never covers.
        self._bench_prompt_evidence = bench_record.prompt_evidence(
            self._kvwarm_chain_prompts[req_id] for req_id in req_ids
        )
        self._kvwarm_native_active = True
        self._kvwarm_native_resume_ids = set(req_ids)
        self._bench_active_req_ids.update(req_ids)
        self.running.extend(self.requests[req_id] for req_id in req_ids)
        self._kvwarm_chain_ids = []
        self._kvwarm_chain_prompts = {}
        return self._bench_make_steady_step()

    def _bench_make_steady_step(self) -> SchedulerOutput | None:
        """One production-shaped decode step for the injected requests.

        A decode point's first step admits its requests as brand-new
        (``scheduled_new_reqs``: full prompt arrays, first-touch bookkeeping)
        -- a shape that production decode traffic never has after its prefill.
        The step built here goes out through ``scheduled_cached_reqs`` exactly
        like a real decode iteration: a per-request delta instead of the full
        token arrays. The passes of these steps are what a decode point keeps.

        Mirrors the parent scheduler's running-request branch
        (vllm/v1/core/sched/scheduler.py); ``delay_cache_blocks=True`` matches
        the admission injection and skips the allocation-time prefix-cache
        commit (the async scheduler still caches blocks on output updates --
        isolation is guaranteed by the per-request cache salts and the
        post-benchmark ``reset_prefix_cache``).
        """
        allocation = self._bench_allocate_steady_step()
        if allocation is None:
            return None
        return self._bench_steady_step_output(*allocation)

    def _bench_allocate_steady_step(self) -> tuple[list[Request], dict[str, Any]] | None:
        """Slots for one steady decode step, or None when they do not fit."""
        reqs = [
            request
            for request in self.running
            if request.request_id in self._bench_active_req_ids and not request.is_finished()
        ]
        if not reqs:
            return None
        new_blocks: dict[str, Any] = {}
        try:
            for request in reqs:
                if request.request_id in self._kvwarm_borrowed_ids:
                    # KVWARM shadow: blocks borrowed from a parked chain; depth headroom
                    # already covers the steady write -- zero allocation.
                    new_blocks[request.request_id] = None
                    continue
                blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    1,
                    num_lookahead_tokens=self.num_lookahead_tokens,
                    delay_cache_blocks=True,
                )
                if blocks is None:
                    if self._kvwarm_native_active:
                        # The stage already proved fleet headroom on every rank.
                        # A partial allocation cannot be retried safely or skipped
                        # on one rank while peers execute a collective.
                        raise RuntimeError("native KV warm-up allocation failed after stage readiness")
                    if self._kvwarm_native:
                        self._kvwarm_take_cow_copies()
                    return None
                new_blocks[request.request_id] = blocks
        except Exception:
            if self._kvwarm_native:
                self._kvwarm_take_cow_copies()
            raise
        return reqs, new_blocks

    def _bench_steady_step_output(self, reqs: list[Request], new_blocks: dict[str, Any]) -> SchedulerOutput:
        native_resumes = self._kvwarm_native_resume_ids or set()
        resumed: set[str] = set()
        v1_resume_fields: dict[str, Any] = {}
        if _HAS_V1_RESUME_FIELDS:
            # V1 dropped parked requests from its persistent batch. Restore their
            # full native tables and sampled token history. V2 retains the table
            # until finish and only accepts appended block deltas.
            if native_resumes and not self.use_v2_model_runner:
                resumed = native_resumes
            v1_resume_fields = {
                "resumed_req_ids": resumed,
                "all_token_ids": {
                    request.request_id: request.all_token_ids.copy()
                    for request in reqs
                    if request.request_id in native_resumes
                },
            }
        cached = CachedRequestData(
            req_ids=[request.request_id for request in reqs],
            new_token_ids=[],
            new_block_ids=[
                (
                    self.kv_cache_manager.get_block_ids(request.request_id)
                    if request.request_id in resumed
                    else new_blocks[request.request_id].get_block_ids(allow_none=True)
                    if new_blocks[request.request_id] is not None
                    else None
                )
                for request in reqs
            ],
            num_computed_tokens=[request.num_computed_tokens for request in reqs],
            num_output_tokens=[max(1, request.num_output_tokens + request.num_output_placeholders) for request in reqs],
            **v1_resume_fields,
        )
        output = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=cached,
            num_scheduled_tokens={request.request_id: 1 for request in reqs},
            total_num_scheduled_tokens=len(reqs),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=[],
            new_block_ids_to_zero=(
                (self.kv_cache_manager.take_new_block_ids() or None) if self.needs_kv_cache_zeroing else None
            ),
        )
        if self._kvwarm_native:
            copies, retained = self.kv_cache_manager.take_kv_cache_block_copies()
            if copies:
                self._free_cow_retained_blocks(retained, self.sched_step_seq + 1)
                output.kv_cache_block_copies = copies
        self._kvwarm_native_resume_ids = set()
        if self.connector is not None:
            output.kv_connector_metadata = self.connector.build_connector_meta(output)
        if self.ec_connector is not None:
            output.ec_connector_metadata = self.ec_connector.build_connector_meta(output)
        return output

    def _bench_step_decode(self) -> SchedulerOutput | None:
        if self._bench_drain_if_pending():
            pass  # fall through to inject next point

        elif self._bench_active_req_ids:
            if self._bench_extra_steps_left > 0 and not self._bench_point_result_timed_out():
                # The steady step deliberately does NOT re-arm the READY/GO
                # barrier: production decode steps have no per-step barrier
                # either (ranks stay aligned through the collectives), and a
                # ZMQ round between the admission and steady updates would be
                # counted into the steady step's inter-update wall_time under
                # synchronous scheduling. Group agreement on the point is
                # still enforced at collect_result.
                steady = self._bench_make_steady_step()
                if steady is not None:
                    self._bench_extra_steps_left -= 1
                    return steady
                # Defensive: feasibility reserved ctx+1 slots per request, so
                # this should be unreachable. Wait out the point deadline; the
                # admission-only pass then fails shape validation
                # through the normal group-synchronized save path.
                return None
            if (
                len(self._bench_current_passes) < self._bench_expected_passes
                and not self._bench_point_result_timed_out()
            ):
                return None
            if self._bench_gpu_begin_wait():
                return None
            self._bench_save_current_point()
            self._bench_cleanup_requests()
            if self._bench_transition_to_timeout_done():
                return None
            self._bench_drain_pending = True
            return None

        if self._bench_frees_pending():
            # The previous point's blocks are still fenced by an in-flight
            # step; injecting now would find the pool short of them.
            return None
        if self._bench_stop_at_timeout_boundary("decode"):
            return None

        point = self._bench_pop_next("decode")
        if point is None:
            self._bench_phase = _BenchPhase.DONE
            return None

        # Steady-state measurement: admit the requests one token short so the
        # SECOND step -- a production-shaped decode step -- reads the point's
        # context. A request must keep at least one computed token; the plan
        # already names the coordinate the steady step then measures.
        injected_lengths = self._bench_injected_lengths(point)
        self._bench_admission_kv_tokens = sum(injected_lengths)
        kvwarm_real = self._kvwarm_covers(point, injected_lengths)
        warmed = self._bench_strategy != bench_grid.STRATEGY_NONE
        real_only = (
            self._bench_dp_size > 1 or self._bench_config.request["state"]["decode_context"] == contract.STATE_REAL
        )
        if warmed and real_only and not kvwarm_real:
            # The plan of such a run holds covered points alone; a point reaches here without coverage only when
            # its stage failed afterwards (group verdict, so every rank sees the same point). Fake injection is
            # not rank-consistent, and it is not what a request for real contexts asked for.
            stages = self._kvwarm_meta["stages"]
            detail = f"its warm-up stage failed: {stages[-1]}" if stages else "no warm-up stage was built for it"
            self._bench_point_failed(point, contract.REASON_CACHED_STATE_UNAVAILABLE, detail)
            return None
        if kvwarm_real:
            self._kvwarm_meta["points_real_kv"] += 1
            point.sample_reasons.append(contract.REAL_STATE_STAMPS[contract.PHASE_DECODE])
        elif warmed:
            self._kvwarm_meta["points_fake_fallback"] += 1
            point.sample_reasons.append(contract.SYNTHETIC_STATE_STAMPS[contract.PHASE_DECODE])
        else:
            # No context of the run is warmed, so every point uses synthetic KV and none fell back: the row says
            # ``skip:<reason>``, for example dense_model_content_insensitive (synthetic KV is correct by
            # construction).
            self._kvwarm_meta["points_gate_skipped"] += 1
        self._bench_current_point = point
        self._bench_current_passes = []
        self._bench_prompt_evidence = None
        self._bench_extra_steps_left = 1
        self._bench_expected_passes = 2
        repeated = kvwarm_real or point.total_kv_read_tokens >= self._bench_repeat_threshold
        if repeated and self._bench_skip_reason != rules.SKIP_FLAG_OFF:
            # Repeat the steady step and take the median, which removes
            # sporadic timer outliers. Warmed points allocate nothing at steady
            # state, so the extra steps are nearly free; synthetic points get
            # them from the repeat threshold on. A synthetic point that
            # cannot fit the extra steps at the pool boundary runs one steady
            # step.
            # Model-length cap: after step k, total = ctx+k <= max_model_len,
            # and runner bookkeeping writes through +1 (points at the cap
            # run one steady step).
            # Use the negotiated limit so every DP rank executes the same steps.
            max_ctx = max(injected_lengths) + 1
            repeats = min(self._bench_repeats, max(1, self._bench_max_model_len - 1 - max_ctx))
            if not kvwarm_real:
                multi = sum(
                    bench_grid.blocks_per_request(self._bench_cache, max(c, 2) + repeats, admission_cap=True)
                    for c in injected_lengths
                )
                if multi > max(0, self._bench_available_blocks() - self.kv_cache_manager.watermark_blocks):
                    repeats = 1
            self._bench_extra_steps_left = repeats
            self._bench_expected_passes = repeats + 1
        logger.info(
            "Benchmark decode: total_kv_reads=%d batch_size=%d",
            point.total_kv_read_tokens,
            point.batch_size,
        )
        output = (
            self._kvwarm_resume_native()
            if kvwarm_real and self._kvwarm_native
            else self._kvwarm_inject_borrowed(injected_lengths)
            if kvwarm_real
            else self._bench_inject_fake_decode(injected_lengths)
        )
        injected = output.total_num_scheduled_tokens if output is not None else 0
        if injected != point.batch_size:
            self._bench_cleanup_requests()
            self._bench_point_failed(
                point, rules.REASON_INJECTION_FAILED, f"{injected} of {point.batch_size} decode requests fit the pool"
            )
            return None
        self._bench_sync_pending = True
        return output

    def _bench_pop_next(self, point_type: str) -> BenchmarkPoint | None:
        if not self._bench_grid or self._bench_grid[0].point_type != point_type:
            return None
        point = self._bench_grid.popleft()
        self._bench_open_point = point
        if EAGER_WARMUP_REASON in point.sample_reasons:
            self._bench_begin_warmup("eager_shape", asdict(point), eager=True)
        return point

    def _bench_point_result_timed_out(self) -> bool:
        return self._bench_point_deadline > 0 and time.monotonic() >= self._bench_point_deadline

    def _bench_step_record(self, point: BenchmarkPoint) -> dict[str, Any] | None:
        """This rank's step record of the current point, or None when no pass of it ran before the deadline."""
        passes = [record for record, _ in self._bench_current_passes]
        # The result of a replica is discarded, so a replica does not wait for its iteration records.
        iterations = None
        if EAGER_WARMUP_REASON not in point.sample_reasons:
            iterations = self._bench_gpu_iterations(point, [ordinal for _, ordinal in self._bench_current_passes])
        return bench_record.step_record(
            benchmark_id=point.benchmark_id,
            dp_rank=self._fpm_dp_rank,
            passes=passes,
            iterations=iterations,
            planned_samples=self._bench_expected_passes,
            prompts=self._bench_prompt_evidence,
            preparation={
                "completed_points_before": self._bench_completed_points,
                "warmup_records_before": len(self._bench_warmup_evidence),
            },
        )

    def _bench_save_current_point(self) -> None:
        """Exchange the records of the current point, hold them against the plan and report the point.

        A rank that reached the deadline with the admission pass alone, or without any, sends what it has: every
        rank sees the same records and fails the point with the same reason, so no rank bypasses the exchange.
        """
        point = self._bench_current_point
        if point is None:
            return
        planned = asdict(point)
        record = self._bench_step_record(point)
        local_records = [] if record is None else [record]
        if self._bench_synchronizer is not None:
            with self._bench_peer_exchange():
                group_result = self._bench_synchronizer.collect_result(
                    planned,
                    local_records,
                    stop_deadline_monotonic=self._bench_config.deadline,
                    gpu_timing_invalid=self._bench_gpu_invalid_reason(),
                )
            # One clock for all ranks: GPU timing that is invalid on one rank is invalid on every rank.
            self._bench_gpu_peer_invalid(group_result.gpu_timing_invalid)
        else:
            group_result = _BenchmarkGroupResult(
                rank_results=[{"dp_rank": self._fpm_dp_rank, "fpms": local_records}],
                stop_requested=self._bench_soft_timeout_elapsed(),
            )

        rank_records = self._bench_rank_records(point, group_result.rank_results)
        problem: tuple[int, str] | None = None
        for rank, rank_record in rank_records.items():
            reason = bench_record.point_problem(planned, rank_record)
            if reason is not None:
                problem = (rank, reason)
                break

        if EAGER_WARMUP_REASON in point.sample_reasons:
            self._bench_finish_eager_warmup(
                point,
                reason=problem[1] if problem else None,
                validated=True,
                failed_dp_rank=problem[0] if problem else None,
            )
            # Warmup replicas are best-effort scaffolding: a mismatch says
            # nothing about the real point of the shape, which is held to its
            # own passes.
            if problem is not None:
                logger.warning(
                    "Discarding eager-shape warmup result with mismatched shape on ADP rank %d: point=%s reason=%s",
                    problem[0],
                    point,
                    problem[1],
                )
            else:
                logger.debug("Discarding eager-shape warmup result: %s", point)
        elif problem is not None:
            rank, reason = problem
            measured = rank_records[rank]
            shown = "no pass" if measured is None else measured["scheduled_requests"]
            raise _BenchmarkFailure(reason, f"rank {rank} measured {shown} for {planned}")
        else:
            if self._fpm_dp_rank == 0:
                state, state_method = bench_record.row_state(
                    planned, self._bench_skip_reason, random_state=self._bench_random_kda
                )
                self._bench_report(
                    "measured",
                    {"point": planned, "state": state, "state_method": state_method, "rank_fpms": rank_records},
                )
            self._bench_completed_points += 1
        self._bench_close_point()
        if group_result.stop_requested and self._bench_completed_points < self._bench_expected_points:
            self._bench_request_timeout_stop()

    def _bench_rank_records(self, point: BenchmarkPoint, rank_results: Sequence[dict]) -> dict[int, dict | None]:
        """The step record of every rank for a point, None where a rank has none. Anything else is a fault."""
        expected_ranks = list(range(self._bench_dp_size))
        actual_ranks = [result.get("dp_rank") for result in rank_results]
        if actual_ranks != expected_ranks:
            raise RuntimeError(
                f"attention-DP benchmark result ranks do not match: expected={expected_ranks} actual={actual_ranks}"
            )
        records: dict[int, dict | None] = {}
        for result in rank_results:
            dp_rank, fpms = result["dp_rank"], result["fpms"]
            if not fpms:
                # The point deadline elapsed before this rank recorded a
                # single pass (the first pass at a fresh giant shape can
                # outlast the deadline where a kernel JIT-compiles or the
                # backend is simply slower than the validation platform).
                records[dp_rank] = None
                continue
            identities = [(fpm.get("counter_id"), fpm.get("dp_rank")) for fpm in fpms]
            if identities != [(point.benchmark_id, dp_rank)]:
                raise RuntimeError(
                    "each rank must send exactly one step record of the point: "
                    f"benchmark_id={point.benchmark_id} rank={dp_rank} got (counter_id, dp_rank)={identities}"
                )
            records[dp_rank] = fpms[0]
        return records

    def _bench_close_point(self) -> None:
        """Forget the point that was measured or discarded."""
        self._bench_open_point = None
        self._bench_current_point = None
        self._bench_current_passes = []
        self._bench_extra_steps_left = 0
        self._bench_point_deadline = 0.0

    def _bench_point_failed(self, point: BenchmarkPoint, reason: str, detail: str) -> None:
        """End the run at a point that cannot be measured as planned.

        Warmup replicas are best-effort scaffolding on every failure path:
        one that cannot be prepared or injected is discarded, and the sweep
        goes on.
        """
        if EAGER_WARMUP_REASON not in point.sample_reasons:
            raise _BenchmarkFailure(reason, detail)
        self._bench_finish_eager_warmup(point, reason=reason, validated=False)
        logger.warning("Discarding failed eager-shape warmup replica: reason=%s (%s) point=%s", reason, detail, point)
        self._bench_close_point()
