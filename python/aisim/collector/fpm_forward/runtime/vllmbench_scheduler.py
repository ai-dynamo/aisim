# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/instrumented_scheduler.py at 77723136624bbcb3270725443f9026dcd6f45d27:
# class ``InstrumentedScheduler``, renamed ``VllmBenchScheduler``. The serving FPM publisher, its heartbeat and
# worker id, and the power window are removed. The class check at the top of
# ``_kvwarm_circular_table_manager`` is from the same file at 3f68b98bb74964b7ba3bbb7e70ccc38532e916ff (the head of
# ai-dynamo/dynamo pull request 20187), and the call of ``get_benchmark_config`` is from it at
# 53aada6332a98ca895dee588ca115710dc834f0e. GPU iteration timing is added. See THIRD_PARTY_NOTICES.md.

"""
VllmBenchScheduler -- vLLM AsyncScheduler subclass that runs AISim's vLLM self-benchmark at engine start-up.

This module runs inside the vLLM pod, in the EngineCore process, where AISim is not installed: standard library,
the sibling ``vllmbench_*`` modules by flat name, and what a stock vLLM image has.

The benchmark is a start-up state machine (WARMUP -> PREFILL_SWEEP -> DECODE_SWEEP -> DONE). It is active only
when ``vllm_config.additional_config`` carries a benchmark config. While it is active ``has_requests()`` returns
True, ``schedule()`` drives the state machine and ``update_from_output()`` records one ForwardPassMetrics sample
per measured step. Each attention-DP rank writes one result file. When the engine finishes every request while the
benchmark is active (``finish_requests(None, ...)``, an engine shutdown), the benchmark ends at once with a
failed result file. Without a benchmark config, and once the benchmark has finished, every override defers to
``AsyncScheduler``.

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
* **queued_requests**: computed from vLLM's waiting queues at that time.
* **wall_time**: host clock (``time.monotonic``) of the EngineCore
  process. A prefill point is timed from the stamp taken when
  ``schedule()`` returned its step (after the attention-DP barrier) to
  the arrival of its output, paired through a FIFO queue. The steady
  step of a decode point is timed as the interval between the arrival of
  the previous output and the arrival of its own. That interval is the
  step when the worker runs in a process of its own (``MultiprocExecutor``:
  the engine thread only waits for the reply), and when the GPU sets the
  pace of the step. With the in-process executor (``UniProcExecutor``: one
  worker and no ``--distributed-executor-backend mp``) the engine thread
  submits a step itself, before it reads the previous output, so the
  submission of a step falls into the interval of the step before it. The
  last step of a point, the one a two-step decode point keeps, has no step
  after it: where the host sets the pace, its interval reads short by up
  to the time its own submission took.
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
  When the pairing fails, GPU timing is invalid for the run: under ``auto``
  the run ends on the host clock and keeps no GPU field, under
  ``cuda-event`` it fails. An attention-DP rank also gives GPU timing up,
  before its first step, when the capacity exchange finds a rank of its
  group without it (``_bench_gpu_follow_group``): it then ends like that
  rank, as a run that never timed on the GPU, and names the rank as the
  reason.

Inject via:
    --scheduler-cls "vllmbench_scheduler.VllmBenchScheduler"
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import random
import shutil
import sys
import time
import uuid
from array import array
from collections import deque
from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from itertools import chain
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import msgspec.structs
import vllm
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
from vllmbench_fpm import (
    ForwardPassMetrics,
    QueuedRequestMetrics,
    ScheduledRequestMetrics,
    WelfordAccumulator,
)
from vllmbench_kv_groups import kv_group_is_state as _kv_group_is_state
from vllmbench_kv_groups import kv_group_specs as _kv_group_specs
from vllmbench_kv_groups import kv_spec_is_state as _kv_spec_is_state
from vllmbench_points import (
    BENCHMARK_MODES,
    BENCHMARK_TIMING_SOURCES,
    RANDOM_KDA_BOUND,
    RANDOM_KDA_POLICY,
    RANDOM_KDA_REQUEST_PREFIX,
    RANDOM_KDA_WORKER,
    BenchmarkMode,
    BenchmarkPoints,
    DecodePointCandidate,
    PrefillPointCandidate,
    get_benchmark_config,
)
from vllmbench_sync import _BenchmarkSynchronizer
from vllmbench_types import (
    BENCHMARK_RESULT_SCHEMA_VERSION,
    DEFAULT_FPM_PORT,
    EAGER_WARMUP_REASON,
    ENV_BENCH_CONTENT_SEED,
    ENV_FPM_BENCH_COLLECT_IMBALANCED,
    ENV_FPM_BENCHMARK_OUTPUT_PATH,
    ENV_FPM_PORT,
    PREFILL_FAKE_PREFIX_REASON,
    PREFILL_REAL_SEED_REASON,
    BenchmarkConfig,
    BenchmarkPoint,
    BenchmarkPointResult,
    SkippedBenchmarkPoint,
    _balanced_partition,
    _bench_capture_engine,
    _bench_observed_cudagraph,
    _bench_origin_reason,
    _bench_point_is_imbalanced,
    _BenchmarkCapacityEnvelope,
    _BenchmarkGroupResult,
    _BenchmarkWarmupEvidence,
    _BenchPhase,
    _cudagraph_axis_points,
    _imbalanced_partition,
    _kv_group_policy,
    _kv_manager_checkpoint_blocks,
    _kv_manager_group,
    _kv_manager_mamba_cache_mode,
    _kv_manager_specs,
    _limit_cudagraph_axis,
    _powers_of_two_up_to,
    _uniformly_limit_axis,
    _utc_now_rfc3339,
    _warn_if_sync_port_ephemeral,
    bench_producer_block,
    benchmark_content_point_key,
    recurrent_shadow_range,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.structured_output import StructuredOutputManager

# A child of vLLM's logger; see ``vllmbench_types``.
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

# GPU iteration timing. A recorded sample keeps the ordinal of its step under this key until its point is saved;
# the key never reaches a result file.
_GPU_ORDINAL_KEY = "_gpu_step_ordinal"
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
        # would make every DP child report rank 0, so the ranks would share one
        # result file.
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
        benchmark makes it, so the sweep would run on after the stop and write a result file. Here the
        benchmark aborts instead: it writes its failed result file and hands ``has_requests()`` back to the
        parent. The benchmark's own calls name their requests and never pass ``None``.
        """
        if request_ids is None and self._bench_active:
            try:
                self._bench_abort(
                    RuntimeError("engine_shutdown: the engine finished every request during the benchmark")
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
        """Process a step's output; a non-empty step is timed and its metrics extracted."""
        model_output_arrival = time.monotonic() if scheduler_output.total_num_scheduled_tokens > 0 else 0.0
        result = super().update_from_output(scheduler_output, model_runner_output)

        if scheduler_output.total_num_scheduled_tokens > 0:
            # Every non-empty step of the benchmark is processed here.
            gpu_ordinal = self._bench_gpu_complete(model_runner_output)
            # A flush step is not a step of the sweep. How many of them a point needs depends on when the
            # worker hands out iteration records, so a flush step took no schedule stamp, takes no forward
            # index, enters no warm-up record and is never a sample, whenever its output arrives.
            is_flush_step = self._bench_gpu_is_flush_step(scheduler_output)
            t_sched = self._schedule_times.popleft() if self._schedule_times and not is_flush_step else 0.0
            scheduled = self._extract_scheduled(scheduler_output)
            is_benchmark_point = (
                self._bench_active and not is_flush_step and self._bench_should_record_scheduled(scheduled)
            )
            if is_benchmark_point and self._bench_steady_fpm_expected():
                # Steady-state sample of a two-step decode point. Under async
                # scheduling its schedule() ran while the admission step was
                # still on the GPU, so the narrow schedule->output span would
                # also count that wait. The inter-update period is the step
                # when the worker runs in a process of its own or the GPU sets
                # the pace; the module docstring ("wall_time") says what it
                # holds with the in-process executor.
                wall_time = model_output_arrival - self._last_update_time
                timing_basis = "inter_output"
                timing_start: float | None = self._last_update_time
            else:
                wall_time = self._iteration_wall_time(
                    model_output_arrival,
                    t_sched,
                    is_benchmark_point=is_benchmark_point,
                )
                use_previous_output = not is_benchmark_point and self._last_update_time > 0
                timing_basis = "inter_output" if use_previous_output else "schedule_to_output"
                timing_start = self._last_update_time if use_previous_output else t_sched if t_sched > 0 else None
            self._last_update_time = model_output_arrival

            queued = self._compute_queued()
            metrics = self._extract_metrics(
                scheduler_output,
                queued,
                wall_time,
                scheduled=scheduled,
            )
            benchmark_sample = None
            if self._bench_active and not is_flush_step:
                forward_index = self._bench_forward_index
                self._bench_forward_index += 1
                self._bench_observe_warmup(scheduled)
                if is_benchmark_point:
                    # Older vLLM versions may not expose this optional output
                    # field. Absence is unknown, never evidence of eager mode.
                    stats = getattr(model_runner_output, "cudagraph_stats", None)
                    benchmark_sample = {
                        "forward_index": forward_index,
                        "timing": {
                            "basis": timing_basis,
                            "start_monotonic": timing_start,
                            "end_monotonic": model_output_arrival,
                        },
                        "cudagraph": _bench_observed_cudagraph(stats),
                        # The scheduler decision is not proof of the runner's
                        # executed drafts (V1 and DP may handle it differently).
                        "scheduler_skip_drafts": getattr(scheduler_output, "skip_drafts", None),
                    }
            if not is_flush_step:
                self._bench_record_metrics(metrics, benchmark_sample, gpu_ordinal)
        else:
            self._last_update_time = 0.0

        self._cleanup_finished(scheduler_output)
        return result

    def _bench_record_metrics(
        self, metrics: ForwardPassMetrics, benchmark_sample: dict | None = None, gpu_ordinal: int | None = None
    ) -> None:
        """Keep the FPM of a measured step of the current point; it stays in this process.

        ``gpu_ordinal`` is the ordinal the GPU iteration tracker gave the step. The sample keeps it until the
        point is saved, where its iteration record is looked up.
        """
        if not self._bench_should_record_fpm(metrics):
            return

        point = self._bench_current_point
        assert point is not None
        benchmark_metrics = msgspec.structs.replace(
            metrics,
            counter_id=point.benchmark_id,
        )
        fpm = json.loads(msgspec.json.encode(benchmark_metrics))
        if benchmark_sample is not None:
            fpm["benchmark_sample"] = {
                "sample_index": len(self._bench_current_fpms),
                **benchmark_sample,
            }
        if gpu_ordinal is not None:
            fpm[_GPU_ORDINAL_KEY] = gpu_ordinal
        self._bench_current_fpms.append(fpm)

    # ------------------------------------------------------------------
    # Metric extraction (single-pass with WelfordAccumulator, no lists)
    # ------------------------------------------------------------------

    def _extract_metrics(
        self,
        output: SchedulerOutput,
        queued: QueuedRequestMetrics | None,
        wall_time: float,
        scheduled: ScheduledRequestMetrics | None = None,
    ) -> ForwardPassMetrics:
        return ForwardPassMetrics(
            dp_rank=self._fpm_dp_rank,
            wall_time=wall_time,
            scheduled_requests=(scheduled if scheduled is not None else self._extract_scheduled(output)),
            queued_requests=queued or QueuedRequestMetrics(),
        )

    def _iteration_wall_time(
        self,
        now: float,
        t_sched: float,
        *,
        is_benchmark_point: bool,
    ) -> float:
        if is_benchmark_point:
            return now - t_sched if t_sched > 0 else 0.0
        if self._last_update_time > 0:
            return now - self._last_update_time
        return now - t_sched if t_sched > 0 else 0.0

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
            getattr(self, "_bench_active", False)
            and getattr(self, "_bench_phase", _BenchPhase.IDLE) == _BenchPhase.DECODE_SWEEP
            and req_id in getattr(self, "_bench_active_req_ids", set())
        )

    def _bench_should_record_fpm(self, metrics: ForwardPassMetrics) -> bool:
        """Keep only the forward-pass type represented by the current point."""
        return self._bench_should_record_scheduled(metrics.scheduled_requests)

    def _bench_steady_fpm_expected(self) -> bool:
        """True when the FPM about to be recorded is a steady-state sample.

        The admission FPM of a two-step decode point is already in
        ``_bench_current_fpms``, so the update being processed belongs to
        the steady step. ``_last_update_time`` is the admission step's
        arrival: the steady step is dispatched by the first ``schedule()``
        call after the admission step, so the two updates are adjacent in
        the engine's FIFO and the empty-step zeroing of
        ``_last_update_time`` (empty outputs DO flow through
        ``update_from_output``) can only happen after the steady update.
        Should that adjacency ever break, the ``> 0`` guard fails closed
        to the narrow window instead of recording a garbage timestamp.
        """
        point = getattr(self, "_bench_current_point", None)
        return (
            point is not None
            and point.point_type == "decode"
            and getattr(self, "_bench_expected_fpms", 1) > 1
            and len(getattr(self, "_bench_current_fpms", [])) >= 1
            and self._last_update_time > 0
        )

    def _bench_should_record_scheduled(self, scheduled: ScheduledRequestMetrics) -> bool:
        point = getattr(self, "_bench_current_point", None)
        if point is None or self._bench_gpu_wait is not None:
            # No point is open, or its measured steps are over and it waits for their iteration records:
            # what runs now is a flush step, or the late output of a step past the point deadline.
            return False
        if point.point_type == "prefill":
            return scheduled.num_prefill_requests > 0
        return scheduled.num_decode_requests > 0

    def _compute_queued(self) -> QueuedRequestMetrics:
        """Classify requests across vLLM's waiting queues by their next work."""
        prefill = WelfordAccumulator()
        decode_kv = WelfordAccumulator()
        waiting_queues: tuple[Iterable[Request], ...] = (
            self.waiting,
            self.kv_holding_waiting,
        )
        # vLLM 0.33 (CPU, XPU and enterprise images) has no async_kv_waiting
        # queue; remove the check once they ship 0.34.
        if hasattr(self, "async_kv_waiting"):
            waiting_queues += (self.async_kv_waiting,)
        for request in chain.from_iterable(waiting_queues):
            if request.status in (
                RequestStatus.PREEMPTED,
                RequestStatus.WAITING_FOR_REMOTE_KVS,
            ):
                decode_kv.add(request.num_computed_tokens)
            else:
                prefill.add(request.num_tokens)

        return QueuedRequestMetrics(
            num_prefill_requests=prefill.n,
            sum_prefill_tokens=prefill.s,
            var_prefill_length=prefill.variance(),
            num_decode_requests=decode_kv.n,
            sum_decode_kv_tokens=decode_kv.s,
            var_decode_kv_tokens=decode_kv.variance(),
        )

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
        A run that requires GPU timing which vLLM does not offer is failed by ``_bench_init``, once the state
        of a failed result file exists (``_bench_gpu_refuse_unavailable``).
        """
        collect_stats = bool(getattr(self, "collect_stats", False))
        self._bench_gpu_decision = bench_timing.decide_timing_source(
            self._bench_config.timing_source,
            getattr(vllm, "__version__", None),
            collect_stats=collect_stats,
            **bench_timing.gate_facts(vllm_config),
        )
        observability = getattr(vllm_config, "observability_config", None)
        self._bench_details_workload = bool(getattr(observability, "enable_logging_iteration_details", False))
        profiler = getattr(getattr(vllm_config, "profiler_config", None), "profiler", None)
        self._bench_details_on = IterationDetails is not None and (
            (collect_stats and self._bench_details_workload) or profiler is not None
        )

    def _bench_gpu_refuse_unavailable(self) -> None:
        """Fail a run that requires GPU timing (``cuda-event``) on a rank whose vLLM does not offer it.

        The exception ends the engine start, and its text stays in the engine's log. So the rank leaves its
        failed result file first, as an abort does later in the run: the launcher finds the reason there.
        """
        failure = bench_timing.timing_failure(self._bench_gpu_decision)
        if failure is None:
            return
        self._bench_grid_error = failure
        try:
            self._bench_write_results()
        except Exception:
            logger.exception("Failed to write benchmark failure results")
        self._bench_active = False
        self._bench_phase = _BenchPhase.IDLE
        raise ValueError(failure)

    def _bench_attach_iteration_details(self, output: SchedulerOutput) -> None:
        """Give a hand-built step the iteration details the parent's ``schedule()`` gives its own steps.

        With details, vLLM's output worker times the step with CUDA events and returns a record that echoes
        them. Without details on one step of a GPU-timed run the worker leaves that step untimed, and the
        record of every later step would be paired with the wrong step. The counts and the workload are those
        of ``_extract_scheduled`` for this output, the classification the step's FPM uses: the requests a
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

    def _bench_gpu_own_invalid_reason(self) -> str | None:
        """What this rank tells the group: its own reason, not one it took over from the group."""
        return None if self._bench_gpu_invalid_from_group else self._bench_gpu_invalid_reason()

    def _bench_gpu_check(self) -> None:
        """Note once that GPU timing became invalid. A run that requires GPU timing fails here.

        Under ``auto`` the benchmark goes on: the points saved from now on carry the host clock only, and the
        GPU fields of the points saved so far are dropped when the result file is written.
        """
        reason = self._bench_gpu_invalid_reason()
        if reason is None or self._bench_gpu_invalid_noted:
            return
        self._bench_gpu_invalid_noted = True
        failure = bench_timing.timing_failure(self._bench_gpu_decision, reason)
        if failure is not None:
            raise RuntimeError(failure)
        logger.warning(
            "GPU iteration timing is invalid for this run (%s); the benchmark continues on the host clock",
            reason,
        )

    def _bench_gpu_peer_invalid(self, reason: str | None) -> None:
        """Take the group's view of GPU timing: when it is invalid on any rank, it is invalid on this one."""
        tracker = self._bench_gpu
        if reason is None or tracker is None:
            return
        # A rank that was invalid before keeps its own, earlier reason.
        if tracker.valid:
            self._bench_gpu_invalid_from_group = True
            tracker.invalidate(reason)
        self._bench_gpu_group_invalid = True
        self._bench_gpu_check()

    def _bench_gpu_follow_group(self, common_capacity: _BenchmarkCapacityEnvelope) -> None:
        """Give GPU timing up when the capacity exchange found a rank of the group without it.

        Called once, right after the exchange and before the first step. A rank that times on the GPU takes
        flush steps that a rank on the host clock does not take, so the group can share one clock only. No
        step was issued yet, so this rank becomes what its peer is, a rank that never timed on the GPU: its
        decision says that GPU timing is unavailable, with a reason that names the peer, and its tracker goes.
        From here on it takes no flush step, puts no GPU field into a sample, has no invalid state to report
        to the group, and writes the status ``unavailable`` like its peer, so that the rank files of the group
        agree. GPU timing that fails during the run is another case: every rank then ends ``invalid``
        (``_bench_gpu_peer_invalid``). A group that requires GPU timing (``cuda-event``) is refused in the
        exchange itself and does not get here with such an envelope; the decision taken here fails it as well.
        """
        if self._bench_gpu is None or common_capacity.gpu_timing_enabled is not False:
            return
        rank = common_capacity.gpu_timing_off_rank
        peer = "a peer rank" if rank is None else f"rank {rank}"
        self._bench_gpu_decision = bench_timing.give_up_gpu_timing(
            self._bench_gpu_decision, f"{peer}: gpu_timing_unavailable"
        )
        self._bench_gpu = None
        failure = bench_timing.timing_failure(self._bench_gpu_decision)
        if failure is not None:
            raise RuntimeError(failure)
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

        Returns False when there is nothing to wait for: no GPU timing, GPU timing that is invalid, a warm-up
        replica whose result is discarded, and for a single rank a point without a recorded sample or
        records that are all there. Under attention DP every rank must take the same steps in the same
        scheduler pass, because a forward pass is a collective of all ranks. What a rank does there depends
        on nothing of its own: it waits although its records are there, although it recorded no sample
        before the point deadline, and although its own tracker is invalid, until the group has learned of
        the invalid state through the result exchange.
        """
        tracker = self._bench_gpu
        if tracker is None:
            return False
        point = self._bench_current_point
        if point is None or EAGER_WARMUP_REASON in point.sample_reasons:
            return False
        single_rank = getattr(self, "_bench_dp_size", 1) == 1
        known_invalid = not tracker.valid if single_rank else self._bench_gpu_group_invalid
        if known_invalid:
            return False
        ordinals = [fpm.get(_GPU_ORDINAL_KEY) for fpm in self._bench_current_fpms]
        if single_rank:
            if not ordinals or any(ordinal is None for ordinal in ordinals):
                return False
            tracker.poll()
            if tracker.settled(ordinals):
                return False
        else:
            ordinals = [ordinal for ordinal in ordinals if ordinal is not None]
            tracker.poll()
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

        The prompt is one fixed token and not a synthetic prompt of the content mode: under a dataset mode
        every new salt costs a tokenizer pass or a cached chain, and the wait's time limit is already running.
        """
        wait = self._bench_gpu_wait
        assert wait is not None
        req_id = f"{_GPU_FLUSH_REQUEST_PREFIX}{self._bench_gpu_flush_seq}"
        self._bench_gpu_flush_seq += 1
        self.add_request(
            Request(
                request_id=req_id,
                # Token 0 where the vocabulary size is not known, as for the synthetic prompts.
                prompt_token_ids=[_GPU_FLUSH_TOKEN_ID if getattr(self, "_bench_vocab_size", 0) > 1 else 0],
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
        if self._bench_gpu_flush_steps is not None:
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
        which the rank leaves. Then the point is saved, with GPU times when its records arrived. A wait that
        ends without them makes GPU timing invalid for the run.
        """
        wait = self._bench_gpu_wait
        tracker = self._bench_gpu
        assert wait is not None and tracker is not None
        wait.passes += 1
        verdict = wait.budget.check()
        alive = any(req_id in self.requests for req_id in wait.flush_request_ids)
        if getattr(self, "_bench_dp_size", 1) == 1:
            if verdict == bench_timing.FLUSH_KEEP_FLUSHING:
                if not alive:
                    self._bench_gpu_inject_flush()
                return
            if tracker.issued_steps > tracker.completed_steps:
                # The records are there, or GPU timing is over, while a step that was issued is still in
                # flight. A flush request that the parent never scheduled is retired below without a wait.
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

    def _bench_gpu_finish(self, iteration_groups: list[dict]) -> dict:
        """The GPU-timing entries of the result file, after the fields of an incomplete run were dropped.

        ``top_level`` holds the ``gpu_timing`` block and, for a run that tracked iteration records, the
        diagnostic entry ``gpu_timing_diagnostics``; ``timing`` holds ``measured_gpu_iteration_seconds`` for a
        complete run. A run whose GPU timing is not complete keeps no ``gpu_time`` anywhere.
        """
        decision = self._bench_gpu_decision
        if decision is None:
            return {}
        tracker = self._bench_gpu
        if tracker is not None and tracker.valid and any("gpu_time" not in group for group in iteration_groups):
            tracker.invalidate("iteration_group_without_gpu_time")
        block = bench_timing.gpu_timing_block(decision, invalid_reason=self._bench_gpu_invalid_reason())
        entries: dict[str, dict] = {"top_level": {"gpu_timing": block}}
        if block["status"] == bench_timing.STATUS_COMPLETE:
            entries["timing"] = {
                "measured_gpu_iteration_seconds": sum(float(group["gpu_time"]) for group in iteration_groups)
            }
        else:
            for group in iteration_groups:
                group.pop("gpu_time", None)
                self._bench_gpu_strip(fpm for result in group.get("rank_results", []) for fpm in result["fpms"])
            self._bench_gpu_strip(fpm for result in self._bench_results for fpm in result.fpms)
        if tracker is not None:
            flush_steps = self._bench_gpu_flush_steps or {}
            entries["top_level"]["gpu_timing_diagnostics"] = {
                "counters": tracker.counters(),
                "delivery_lag_steps": {str(lag): count for lag, count in tracker.delivery_lags().items()},
                "flush": {
                    "request": "one_token_prefill",
                    "points": sum(flush_steps.values()),
                    "steps": sum(steps * count for steps, count in flush_steps.items()),
                    "steps_per_point": {str(steps): count for steps, count in sorted(flush_steps.items())},
                    "seconds": round(self._bench_gpu_wait_seconds, 6),
                },
            }
        return entries

    def _bench_gpu_take_sample_times(self, fpms: list[dict]) -> list[float] | None:
        """Move the GPU times of a point's recorded samples into them; the times in sample order, or None.

        Every sample loses the ordinal it carried. With a valid tracker and a record for every sample, each
        sample gets ``gpu_time`` (seconds, the unit of ``wall_time``) and ``benchmark_sample.gpu_timing``;
        otherwise none of them gets either.
        """
        ordinals = [fpm.pop(_GPU_ORDINAL_KEY, None) for fpm in fpms]
        tracker = self._bench_gpu
        if tracker is None or not tracker.valid or not fpms or any(ordinal is None for ordinal in ordinals):
            return None
        if not tracker.settled(ordinals):
            return None
        gpu_times = []
        for fpm, ordinal in zip(fpms, ordinals, strict=True):
            record = tracker.sample_gpu_timing(ordinal)
            if record is None:
                return None
            gpu_times.append(bench_timing.gpu_time_seconds(record["elapsed_ms"]))
        for fpm, ordinal, gpu_time in zip(fpms, ordinals, gpu_times, strict=True):
            fpm["gpu_time"] = gpu_time
            sample = fpm.get("benchmark_sample")
            if isinstance(sample, dict):
                sample["gpu_timing"] = tracker.sample_gpu_timing(ordinal)
        return gpu_times

    @staticmethod
    def _bench_gpu_strip(fpms: Iterable[dict]) -> None:
        """Drop the GPU-timing fields of retained FPMs and of their raw samples."""
        for fpm in fpms:
            fpm.pop("gpu_time", None)
            measurement = fpm.get("benchmark_measurement")
            raw_fpms = measurement.get("raw_fpms") if isinstance(measurement, dict) else None
            for raw in raw_fpms or []:
                raw.pop("gpu_time", None)
                sample = raw.get("benchmark_sample")
                if isinstance(sample, dict):
                    sample.pop("gpu_timing", None)

    # ------------------------------------------------------------------
    # Benchmark mode
    # ------------------------------------------------------------------

    # GPU iteration timing (``vllmbench_timing``). The decision is made in ``_bench_init``; an attention-DP rank
    # replaces it once, before its first step, when it gives GPU timing up for its group
    # (``_bench_gpu_follow_group``). The tracker exists exactly when the decision enables GPU timing; it sees
    # every non-empty step of the benchmark.
    _bench_gpu_decision: bench_timing.TimingDecision | None = None
    _bench_gpu: bench_timing.IterationTracker | None = None
    # Whether a hand-built step gets iteration details, and whether they carry the scheduled workload: the
    # conditions under which the parent's schedule() gives its own steps the two.
    _bench_details_on: bool = False
    _bench_details_workload: bool = False
    # Set once the invalid state of the tracker was noted (logged, or raised for a run that requires GPU timing).
    _bench_gpu_invalid_noted: bool = False
    # Set once every attention-DP rank knows that GPU timing is invalid on some rank. Until then a rank whose
    # own tracker is invalid keeps taking the steps of the others, the flush steps included.
    _bench_gpu_group_invalid: bool = False
    # Set when this rank's tracker became invalid only because the group said so.
    _bench_gpu_invalid_from_group: bool = False
    # The wait of the current point for the iteration records of its measured steps, or None.
    _bench_gpu_wait: _GpuRecordWait | None = None
    _bench_gpu_flush_seq: int = 0
    # Diagnostics: flush steps a waiting point issued -> number of points, and the seconds all waits took.
    _bench_gpu_flush_steps: dict[int, int] | None = None
    _bench_gpu_wait_seconds: float = 0.0

    _bench_random_kda: bool = False
    _bench_hybrid_live_state: bool = False
    _bench_content_seed: str = "0"
    # Read from the model config late in ``_bench_init``; a result file written before that says zero.
    _bench_vocab_size: int = 0
    _bench_prompt_evidence: dict | None = None
    _bench_forward_index: int = 0
    _bench_warmup_evidence: list[_BenchmarkWarmupEvidence] | None = None
    _bench_active_warmup: _BenchmarkWarmupEvidence | None = None
    _bench_eager_warmup: _BenchmarkWarmupEvidence | None = None

    def _bench_init(self, vllm_config: VllmConfig) -> None:
        """Parse benchmark config and initialise state machine."""
        bench_cfg = get_benchmark_config(vllm_config.additional_config)
        if not bench_cfg:
            self._bench_active = False
            return

        cfg = bench_cfg if isinstance(bench_cfg, dict) else {}
        raw_mode = cfg.get("mode", "agg")
        if not isinstance(raw_mode, str) or raw_mode not in BENCHMARK_MODES:
            raise ValueError("benchmark mode must be one of prefill, decode, or agg")
        mode = cast(BenchmarkMode, raw_mode)
        raw_points = cfg.get("points")
        self._bench_explicit_points = BenchmarkPoints.model_validate(raw_points) if raw_points is not None else None

        # additional_config values arrive as strings from JSON; coerce to
        # the types that BenchmarkConfig expects.
        int_fields = {
            "warmup_iterations",
            "timeout",
            "prefill_max_new_token_samples",
            "prefill_max_kv_read_token_samples",
            "decode_max_kv_read_token_samples",
            "decode_max_batch_size_samples",
            "prefix_max_batch_size_samples",
        }
        for k in int_fields:
            if k in cfg and not isinstance(cfg[k], int):
                cfg[k] = int(cfg[k])
        if cfg.get("max_batch_size") is not None and not isinstance(cfg["max_batch_size"], int):
            cfg["max_batch_size"] = int(cfg["max_batch_size"])
        # A bool that arrives as JSON text: "false" is a non-empty string and
        # would otherwise turn the collection on.
        if "collect_imbalanced" in cfg and isinstance(cfg["collect_imbalanced"], str):
            cfg["collect_imbalanced"] = cfg["collect_imbalanced"].strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
        known = {f.name for f in BenchmarkConfig.__dataclass_fields__.values()}
        config_values = {k: v for k, v in cfg.items() if k in known}
        config_values["mode"] = mode
        self._bench_config = BenchmarkConfig(**config_values)
        if self._bench_config.timing_source not in BENCHMARK_TIMING_SOURCES:
            raise ValueError("benchmark timing_source must be one of auto, cuda-event, or host")
        self._bench_content_seed = os.environ.get(ENV_BENCH_CONTENT_SEED, "0")
        if not isinstance(self._bench_config.randomize_kda_state, bool):
            raise ValueError("benchmark randomize_kda_state must be a boolean")
        self._bench_random_kda = self._bench_config.randomize_kda_state
        if not isinstance(self._bench_config.hybrid_live_state, bool):
            raise ValueError("benchmark hybrid_live_state must be a boolean")
        self._bench_hybrid_live_state = self._bench_config.hybrid_live_state
        if self._bench_hybrid_live_state and self._bench_random_kda:
            raise ValueError("benchmark hybrid_live_state and randomize_kda_state are mutually exclusive")
        if self._bench_random_kda and vllm_config.parallel_config.worker_cls != RANDOM_KDA_WORKER:
            raise ValueError("Random KDA benchmarking requires BenchmarkWorker on every rank")
        if self._bench_config.timeout <= 0:
            raise ValueError("benchmark timeout must be positive")
        if self._bench_config.max_batch_size is not None and self._bench_config.max_batch_size < 1:
            raise ValueError("benchmark max_batch_size must be positive")
        uniform_sample_limits = {
            "prefill_max_new_token_samples": (self._bench_config.prefill_max_new_token_samples),
            "prefill_max_kv_read_token_samples": (self._bench_config.prefill_max_kv_read_token_samples),
            "decode_max_kv_read_token_samples": (self._bench_config.decode_max_kv_read_token_samples),
            "decode_max_batch_size_samples": (self._bench_config.decode_max_batch_size_samples),
        }
        for name, value in uniform_sample_limits.items():
            if value < 2:
                raise ValueError(f"benchmark {name} must be at least 2")
        if self._bench_config.prefix_max_batch_size_samples < 1:
            raise ValueError("benchmark prefix_max_batch_size_samples must be positive")
        self._bench_config.output_path = os.environ.get(
            ENV_FPM_BENCHMARK_OUTPUT_PATH,
            self._bench_config.output_path,
        )
        imbalanced_override = os.environ.get(ENV_FPM_BENCH_COLLECT_IMBALANCED)
        if imbalanced_override is not None:
            flag = imbalanced_override.strip().lower()
            truthy, falsy = {"1", "true", "yes", "on"}, {"0", "false", "no", "off"}
            if flag not in truthy | falsy:
                # Silently reading a typo as "off" would turn a deliberately
                # enabled run back into an ordinary sweep, and the results file
                # looks the same either way.
                raise ValueError(f"{ENV_FPM_BENCH_COLLECT_IMBALANCED}={imbalanced_override!r} is not a boolean")
            self._bench_config.collect_imbalanced = flag in truthy

        if (
            self._bench_config.mode in {"decode", "agg"}
            and getattr(vllm_config, "speculative_config", None) is not None
        ):
            raise ValueError(
                "decode self-benchmarking does not yet support speculative "
                "decoding because its CUDA graph key also depends on the "
                "decode query length"
            )

        if (
            self._bench_config.mode in {"decode", "agg"}
            and getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1) > 1
        ):
            raise ValueError(
                "decode self-benchmarking does not yet support pipeline "
                "parallelism: the steady-state step neither returns sampled "
                "tokens through new_token_ids (required by non-last PP "
                "stages) nor honors the pp_size decode cadence"
            )

        self._bench_gpu_decide(vllm_config)

        compilation_config = getattr(vllm_config, "compilation_config", None)
        cudagraph_mode = getattr(compilation_config, "cudagraph_mode", None)
        self._bench_cudagraph_mode = getattr(cudagraph_mode, "name", None) or "NONE"
        self._bench_cudagraph_capture_sizes = sorted(
            {
                int(size)
                for size in (getattr(compilation_config, "cudagraph_capture_sizes", None) or [])
                if int(size) > 0
            }
        )
        self._bench_max_cudagraph_capture_size = int(
            getattr(compilation_config, "max_cudagraph_capture_size", None)
            or (self._bench_cudagraph_capture_sizes[-1] if self._bench_cudagraph_capture_sizes else 0)
        )

        mixed_mode = (
            cudagraph_mode.mixed_mode()
            if cudagraph_mode is not None and callable(getattr(cudagraph_mode, "mixed_mode", None))
            else cudagraph_mode
        )
        decode_mode = (
            cudagraph_mode.decode_mode()
            if cudagraph_mode is not None and callable(getattr(cudagraph_mode, "decode_mode", None))
            else cudagraph_mode
        )
        self._bench_prefill_cudagraph_mode = getattr(mixed_mode, "name", None) or "NONE"
        self._bench_decode_cudagraph_mode = getattr(decode_mode, "name", None) or "NONE"
        self._bench_prefill_capture_sizes = (
            list(self._bench_cudagraph_capture_sizes) if self._bench_prefill_cudagraph_mode != "NONE" else []
        )
        self._bench_decode_capture_sizes = (
            [size for size in self._bench_cudagraph_capture_sizes if size <= self.max_num_running_reqs]
            if self._bench_decode_cudagraph_mode != "NONE"
            else []
        )

        dp_rank = self._fpm_dp_rank
        if dp_rank > 0:
            base, ext = os.path.splitext(self._bench_config.output_path)
            self._bench_config.output_path = f"{base}_dp{dp_rank}{ext}"

        try:
            os.unlink(self._bench_config.output_path)
        except FileNotFoundError:
            pass

        self._bench_active = True
        self._bench_phase = _BenchPhase.WARMUP
        self._bench_grid: deque[BenchmarkPoint] = deque()
        self._bench_current_point: BenchmarkPoint | None = None
        self._bench_results: list[BenchmarkPointResult] = []
        self._bench_iteration_groups: list[dict] = []
        self._bench_skipped_points: list[SkippedBenchmarkPoint] = []
        self._bench_missing_phases: list[str] = []
        self._bench_current_fpms: list[dict] = []
        self._bench_forward_index = 0
        self._bench_warmup_evidence = []
        self._bench_active_warmup = None
        self._bench_eager_warmup = None
        self._bench_active_req_ids: set[str] = set()
        self._bench_seq = 0
        self._bench_grid_built = False
        self._bench_expected_points = 0
        self._bench_drain_pending = False
        self._bench_prefix_cache_cleared = False
        self._bench_grid_error: str | None = None
        self._bench_grid_digest: str | None = None
        self._bench_local_capacity: _BenchmarkCapacityEnvelope | None = None
        self._bench_negotiated_capacity: _BenchmarkCapacityEnvelope | None = None
        self._bench_started_at: str | None = None
        self._bench_completed_at: str | None = None
        self._bench_start_monotonic: float | None = None
        self._bench_deadline_monotonic: float | None = None
        self._bench_elapsed_seconds: float | None = None
        self._bench_feasible_max_decode_batch_size = 0
        self._bench_sync_pending = False
        self._bench_stop_requested = False
        self._bench_stop_reason: str | None = None
        self._bench_point_deadline = 0.0
        # Steady-state decode measurement (see _bench_make_steady_step):
        # how many extra production-shaped steps remain to dispatch for the
        # current point, and how many FPMs the point must collect before it
        # is saved (decode: admission + steady = 2; prefill: 1).
        self._bench_extra_steps_left = 0
        self._bench_expected_fpms = 1
        self._bench_admission_kv_tokens = 0
        self._bench_point_result_timeout_seconds = float(_BenchmarkSynchronizer.MAX_SYNC_TIMEOUT_SECONDS) * 0.8

        parallel_config = vllm_config.parallel_config
        self._bench_dp_size = parallel_config.data_parallel_size
        self._bench_run_id = uuid.uuid4().hex
        self._bench_gpu = (
            # Only an engine with data-parallel ranks runs dummy batches, whose records carry no step.
            bench_timing.IterationTracker(allow_dummy=self._bench_dp_size > 1)
            if self._bench_gpu_decision.enabled
            else None
        )
        self._bench_gpu_invalid_noted = False
        self._bench_gpu_group_invalid = False
        self._bench_gpu_invalid_from_group = False
        self._bench_gpu_wait = None
        self._bench_gpu_flush_seq = 0
        self._bench_gpu_flush_steps = {}
        self._bench_gpu_wait_seconds = 0.0
        # Before the synchronizer exists: a rank that fails here has opened no socket.
        self._bench_gpu_refuse_unavailable()
        if self._bench_dp_size > 1:
            sync_port = int(os.environ.get(ENV_FPM_PORT, str(DEFAULT_FPM_PORT))) + self._bench_dp_size
            if dp_rank == 0:
                # Only rank 0 binds the port; the other ranks connect to it.
                _warn_if_sync_port_ephemeral(sync_port)
            self._bench_synchronizer = _BenchmarkSynchronizer(
                dp_rank=dp_rank,
                dp_size=self._bench_dp_size,
                master_ip=parallel_config.data_parallel_master_ip,
                port=sync_port,
                timeout=_BenchmarkSynchronizer.MAX_SYNC_TIMEOUT_SECONDS,
            )
            if self._bench_synchronizer.run_id is not None:
                self._bench_run_id = self._bench_synchronizer.run_id
            logger.info(
                "Attention-DP benchmark synchronization enabled: rank=%d size=%d port=%d",
                dp_rank,
                self._bench_dp_size,
                sync_port,
            )

        # Build block_hasher so benchmark requests work with prefix caching.
        if self.cache_config.enable_prefix_caching:
            caching_hash_fn = get_hash_fn_by_name(self.cache_config.prefix_caching_hash_algo)
            init_none_hash(caching_hash_fn)
            # vLLM 0.33 hashes the drafter's lookahead tokens too. Earlier
            # runtimes expose neither the config property nor the argument.
            hash_lookahead = getattr(vllm_config, "num_hash_lookahead_tokens", 0)
            self._bench_block_hasher = get_request_block_hasher(
                self._bench_hash_block_size,
                caching_hash_fn,
                **({"num_hash_lookahead_tokens": hash_lookahead} if hash_lookahead else {}),
            )
        else:
            self._bench_block_hasher = None

        # Vocabulary bound for synthetic token randomization (see
        # _bench_synthetic_token_ids). Zero disables randomization and falls
        # back to all-zero prompts.
        self._bench_vocab_size = 0
        model_config = getattr(vllm_config, "model_config", None)
        get_vocab_size = getattr(model_config, "get_vocab_size", None)
        if callable(get_vocab_size):
            try:
                self._bench_vocab_size = int(get_vocab_size())
            except Exception:
                logger.warning(
                    "Could not determine vocab size; synthetic benchmark prompts fall back to all-zero tokens",
                    exc_info=True,
                )
        if self._bench_vocab_size <= 1:
            logger.warning(
                "Synthetic benchmark prompts use all-zero tokens "
                "(vocab_size=%d): MoE routing collapses on constant input and "
                "biases measured latency",
                self._bench_vocab_size,
            )

        # Engine provenance: one snapshot of what this engine was configured
        # with. Worker-resolved facts are recorded later, out of process, by
        # the launcher's one-shot worker probe in a sidecar next to the merged
        # artifact; this block keeps its placeholders.
        self._bench_engine = _bench_capture_engine(
            vllm_config,
            getattr(self, "kv_cache_config", None),
            cudagraph_mode=self._bench_cudagraph_mode,
            cudagraph_capture_sizes=self._bench_cudagraph_capture_sizes,
            dp_rank=self._fpm_dp_rank,
        )

        logger.info(
            "Benchmark mode enabled: %s (cudagraph_mode=%s, capture_sizes=%s)",
            self._bench_config,
            self._bench_cudagraph_mode,
            self._bench_cudagraph_capture_sizes,
        )
        if self._bench_gpu is not None:
            logger.info("Benchmark timing source: vLLM's GPU iteration records; the host clock is recorded beside it")
        else:
            logger.info("Benchmark timing source: the host clock (%s)", self._bench_gpu_decision.reason)

        # Started last so a config validation error above never leaves the
        # engine-core process with automatic gen2 collection disabled.
        import vllmbench_worker as _fpm_gc_policy

        _fpm_gc_policy.start_gc_policy()

    # -- Grid generation ------------------------------------------------

    def _bench_grid_invariants_digest(self) -> str:
        coordinator = getattr(getattr(self, "kv_cache_manager", None), "coordinator", None)
        managers = getattr(coordinator, "single_type_managers", ())
        manager_layout = []
        for manager in managers:
            manager_layout.append(
                {
                    "type": (f"{type(manager).__module__}.{type(manager).__qualname__}"),
                    "block_size": getattr(manager, "block_size", None),
                    "admission_cap": self._kvwarm_admission_cap(manager),
                    "mamba_cache_mode": _kv_manager_mamba_cache_mode(manager),
                    "num_prefill_checkpoint_blocks": _kv_manager_checkpoint_blocks(manager),
                    "num_speculative_blocks": getattr(manager, "num_speculative_blocks", 0),
                    "cross_attention": isinstance(manager, CrossAttentionManager),
                }
            )
        benchmark_config = {
            name: getattr(self._bench_config, name)
            for name in self._bench_config.__dataclass_fields__
            if name != "output_path"
        }
        scheduler_config = getattr(self, "scheduler_config", None)
        payload = {
            "benchmark_config": benchmark_config,
            "measurement_protocol": self._bench_measurement_protocol(),
            "block_size": self.block_size,
            "hash_block_size": self._bench_hash_block_size,
            "num_hash_lookahead_tokens": getattr(self, "num_hash_lookahead_tokens", 0),
            "cache_block_size": getattr(self.cache_config, "block_size", None),
            "enable_prefix_caching": getattr(self.cache_config, "enable_prefix_caching", True),
            "num_lookahead_tokens": getattr(self, "num_lookahead_tokens", 0),
            "long_prefill_token_threshold": getattr(scheduler_config, "long_prefill_token_threshold", 0),
            "need_mamba_block_aligned_split": getattr(self, "need_mamba_block_aligned_split", False),
            "prefill_real_seed": self._bench_realseed_on(),
            "use_eagle": getattr(getattr(self, "kv_cache_manager", None), "use_eagle", False),
            "uses_per_group_cache_lookup": self._bench_uses_per_group_cache_lookup(),
            "manager_layout": manager_layout,
            "prefill_cudagraph_mode": self._bench_prefill_cudagraph_mode,
            "decode_cudagraph_mode": self._bench_decode_cudagraph_mode,
            "prefill_capture_sizes": self._bench_prefill_capture_sizes,
            # ``_bench_decode_capture_sizes`` is filtered by
            # ``max_num_running_reqs`` — a negotiable capacity value that may
            # legitimately differ across ranks — so hash the unfiltered
            # configuration and re-filter after negotiation.
            "decode_capture_sizes": (
                list(self._bench_cudagraph_capture_sizes) if self._bench_decode_cudagraph_mode != "NONE" else []
            ),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _bench_make_local_capacity(self) -> _BenchmarkCapacityEnvelope:
        available_blocks = self._bench_available_blocks()
        watermark_blocks = max(
            0,
            int(getattr(getattr(self, "kv_cache_manager", None), "watermark_blocks", 0)),
        )
        return _BenchmarkCapacityEnvelope(
            max_model_len=int(self.max_model_len),
            max_num_scheduled_tokens=int(self.max_num_scheduled_tokens),
            max_num_running_reqs=int(self.max_num_running_reqs),
            usable_blocks_without_watermark=available_blocks,
            usable_blocks_with_watermark=max(0, available_blocks - watermark_blocks),
            grid_invariants_digest=self._bench_grid_invariants_digest(),
            # Resolve eligibility (and the seeding dataset) here, before the
            # grid digest is negotiated, so a host-local failure demotes the
            # whole group instead of forking one rank onto a different plan.
            # The probe's cost is why the capacity phase waits on its own
            # budget (``_BenchmarkSynchronizer.CAPACITY_TIMEOUT_SECONDS``).
            kvwarm_eligible=(self._bench_config.mode in ("decode", "agg") and self._kvwarm_warm_eligible()),
            # The requested timing source is part of the digest above; what this rank's vLLM and engine config
            # made of it is not. A group whose ranks differ in it runs on the host clock
            # (``_bench_gpu_follow_group``), or is refused by name when it requires GPU timing.
            gpu_timing_enabled=bool(getattr(self._bench_gpu_decision, "enabled", False)),
        )

    def _bench_capacity_limit(self, name: str) -> int:
        capacity = getattr(self, "_bench_negotiated_capacity", None)
        if capacity is not None:
            return int(getattr(capacity, name))
        return int(getattr(self, name))

    def _bench_grid_usable_blocks(self, batch_size: int, *, reserve_watermark: bool = False) -> int:
        capacity = getattr(self, "_bench_negotiated_capacity", None)
        if capacity is None:
            return self._bench_usable_blocks(batch_size, reserve_watermark=reserve_watermark)
        if reserve_watermark or batch_size > 1:
            return capacity.usable_blocks_with_watermark
        return capacity.usable_blocks_without_watermark

    def _bench_eager_warmup_points(self) -> list[BenchmarkPoint]:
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
        (grids stay identical by construction) and are dropped at save time.
        """
        seen: set[tuple[str, int]] = set()
        replicas: list[BenchmarkPoint] = []
        for point in self._bench_grid:
            if point.expected_capture_size is not None:
                continue
            key = (
                point.point_type,
                point.total_prefill_tokens if point.point_type == "prefill" else point.batch_size,
            )
            if key in seen:
                continue
            seen.add(key)
            replicas.append(replace(point, sample_reasons=[EAGER_WARMUP_REASON]))
        return replicas

    def _bench_build_grid(self) -> None:
        """Generate the sweep grid once scheduler limits are known."""
        if self._bench_grid_built:
            return

        local_capacity = self._bench_make_local_capacity()
        self._bench_local_capacity = local_capacity
        synchronizer = getattr(self, "_bench_synchronizer", None)
        if synchronizer is not None:
            common_capacity = synchronizer.negotiate_capacity(
                local_capacity,
                require_gpu_timing=(
                    getattr(self._bench_gpu_decision, "requested", None) == bench_timing.TIMING_SOURCE_CUDA_EVENT
                ),
            )
        else:
            common_capacity = local_capacity
        self._bench_negotiated_capacity = common_capacity
        self._bench_gpu_follow_group(common_capacity)
        logger.info(
            "Benchmark capacity: rank=%d local=%s common=%s",
            getattr(self, "_fpm_dp_rank", 0),
            asdict(local_capacity),
            asdict(common_capacity),
        )
        # The activation-time filter used the local request limit; re-filter
        # with the negotiated one so every rank builds the decode grid from
        # the same capture list.
        self._bench_decode_capture_sizes = [
            size for size in self._bench_decode_capture_sizes if size <= common_capacity.max_num_running_reqs
        ]

        self._bench_grid_built = True
        mode = self._bench_config.mode
        explicit_points = self._bench_explicit_points
        if explicit_points is not None:
            self._bench_build_explicit_grid(explicit_points)
        else:
            if mode in ("prefill", "agg"):
                points_before = len(self._bench_grid)
                self._bench_generate_prefill_grid()
                if len(self._bench_grid) == points_before:
                    self._bench_missing_phases.append("prefill")
                    logger.warning("Benchmark prefill phase generated no points")
            if mode in ("decode", "agg"):
                points_before = len(self._bench_grid)
                self._bench_generate_decode_grid()
                if len(self._bench_grid) == points_before:
                    self._bench_missing_phases.append("decode")
                    logger.warning("Benchmark decode phase generated no points")
        warmup_points = self._bench_eager_warmup_points()
        if warmup_points:
            # _bench_pop_next() treats a type mismatch at the queue front as
            # "phase complete", so each warmup block must stay contiguous
            # with its phase's real block; mixed-type warmups prepended as a
            # single run would end PREFILL_SWEEP at the first decode warmup
            # and DECODE_SWEEP at the first real prefill point.
            warmup = {
                point_type: [point for point in warmup_points if point.point_type == point_type]
                for point_type in ("prefill", "decode")
            }
            real = {
                point_type: [point for point in self._bench_grid if point.point_type == point_type]
                for point_type in ("prefill", "decode")
            }
            self._bench_grid = deque(warmup["prefill"] + real["prefill"] + warmup["decode"] + real["decode"])
            logger.info(
                "Benchmark grid: prepending %d eager-shape warmup point(s); their results are discarded",
                len(warmup_points),
            )
        self._bench_expected_points = len(self._bench_grid) - len(warmup_points)
        # Native plans need a distinct key for every execution, including eager
        # replicas and duplicate coordinates. These temporary IDs are translated
        # to the public IDs after warm-up planning finalizes execution order.
        for execution_id, point in enumerate(self._bench_grid, start=1):
            point.benchmark_id = execution_id
        # Finalize execution order BEFORE public numbering: IDs follow execution
        # order, so a soft-timeout artifact holds the contiguous prefix 1..k
        # the native-artifact contract requires, and the grid digest covers
        # the order every rank will actually run.
        self._kvwarm_prepare(mode)
        # Published results must carry contiguous benchmark IDs starting at 1
        # (the native-artifact contract), so real points are numbered first;
        # discarded warmup replicas take IDs after the real range. counter_id
        # stamping uses point.benchmark_id directly, so execution order and
        # ID order are independent.
        real_id = 0
        warmup_id = self._bench_expected_points
        public_ids = {}
        for point in self._bench_grid:
            execution_id = point.benchmark_id
            if EAGER_WARMUP_REASON in point.sample_reasons:
                warmup_id += 1
                point.benchmark_id = warmup_id
            else:
                real_id += 1
                point.benchmark_id = real_id
            public_ids[execution_id] = point.benchmark_id
        if self._kvwarm_native and getattr(self, "_kvwarm_plan", None):
            # Rebase from the old dictionary in one pass: updating it in place
            # could overwrite another execution's key during the permutation.
            # Attention-DP removes uncovered points from the grid
            # (``_kvwarm_prepare``): drop their plan entries and keep their
            # capacity fallbacks without a public ID.
            self._kvwarm_plan = {
                (public_ids[execution_id], batch, kv_tokens): depth
                for (execution_id, batch, kv_tokens), depth in self._kvwarm_plan.items()
                if execution_id in public_ids
            }
            for fallback in self._kvwarm_meta.get("capacity_fallbacks", []):
                fallback["benchmark_id"] = public_ids.get(fallback["benchmark_id"])
        grid_payload = json.dumps(
            [asdict(point) for point in self._bench_grid],
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        self._bench_grid_digest = hashlib.sha256(grid_payload).hexdigest()
        if synchronizer is not None:
            synchronizer.synchronize_grid(
                grid_digest=self._bench_grid_digest,
                expected_points=self._bench_expected_points,
                missing_phases=self._bench_missing_phases,
            )
        logger.info("Benchmark grid: %d points (%s mode)", len(self._bench_grid), mode)

    def _bench_build_explicit_grid(self, points: BenchmarkPoints, *, generated: bool = False) -> None:
        """Materialize a manifest into grid points.

        ``generated`` marks a manifest this class planned itself rather than one
        the operator wrote. The distinction is not cosmetic: an explicit point
        is a request, so an infeasible one is an error and a failure at run time
        aborts, whereas a planned point is this code's own guess at what the
        scheduler will accept. The planner does not model every scheduler limit,
        so it can emit a point this scheduler rejects -- and with no user
        manifest that would stop engine startup on a run the ordinary generated
        grid would have completed by skipping the same point.
        """
        mode = self._bench_config.mode
        if mode in ("prefill", "agg"):
            prefill_points = list(enumerate(points.prefill))
            if not self._bench_config.collect_imbalanced:
                kept = [
                    (index, candidate)
                    for index, candidate in prefill_points
                    if not _bench_point_is_imbalanced(candidate)
                ]
                skipped = len(prefill_points) - len(kept)
                if skipped:
                    # Say what was dropped. A manifest that silently measures
                    # half its points reads as a complete run in the results
                    # file, and the missing coordinates only surface much later
                    # as unexplained holes in the fit.
                    logger.info(
                        "benchmark: skipping %d/%d imbalanced prefill points "
                        "(enable with --benchmark-collect-imbalanced or %s=1)",
                        skipped,
                        len(prefill_points),
                        ENV_FPM_BENCH_COLLECT_IMBALANCED,
                    )
                prefill_points = kept
            materialized = [
                self._bench_materialize_prefill_candidate(candidate, f"prefill[{index}]", generated=generated)
                for index, candidate in prefill_points
            ]
            dropped = sum(1 for point in materialized if point is None)
            if dropped:
                # Only reachable on a planned manifest; an explicit one raises.
                logger.warning(
                    "benchmark: %d/%d planned prefill points are infeasible for this scheduler and were skipped",
                    dropped,
                    len(materialized),
                )
            self._bench_grid.extend(point for point in materialized if point is not None)
        if mode in ("decode", "agg"):
            self._bench_feasible_max_decode_batch_size = self._bench_decode_feasible_max_batch_size()
            decode_points = [
                self._bench_materialize_decode_candidate(candidate, f"decode[{index}]", generated=generated)
                for index, candidate in enumerate(points.decode)
            ]
            self._bench_grid.extend(point for point in decode_points if point is not None)

    def _bench_materialize_prefill_candidate(
        self, candidate: PrefillPointCandidate, path: str, *, generated: bool = False
    ) -> BenchmarkPoint | None:
        if candidate.total_kv_read_tokens > 0 and not self.cache_config.enable_prefix_caching:
            raise ValueError(f"{path}: total_kv_read_tokens requires prefix caching")
        if not self._bench_prefill_point_feasible(
            candidate.total_prefill_tokens,
            candidate.batch_size,
            candidate.total_kv_read_tokens,
            candidate.partition.model_dump() if candidate.partition is not None else None,
            candidate.rows,
        ):
            if generated:
                return None
            self._bench_raise_explicit_infeasible(path, candidate)

        capture_size, padding_tokens, reasons = self._bench_cudagraph_metadata(
            candidate.total_prefill_tokens,
            self._bench_prefill_capture_sizes,
            self._bench_capacity_limit("max_num_scheduled_tokens"),
        )
        return BenchmarkPoint(
            point_type="prefill",
            total_prefill_tokens=candidate.total_prefill_tokens,
            total_kv_read_tokens=candidate.total_kv_read_tokens,
            batch_size=candidate.batch_size,
            expected_cudagraph_mode=(self._bench_prefill_cudagraph_mode if capture_size is not None else "NONE"),
            expected_capture_size=capture_size,
            padding_tokens=padding_tokens,
            partition=(candidate.partition.model_dump() if candidate.partition is not None else None),
            rows=candidate.rows,
            sample_reasons=[_bench_origin_reason(generated), *reasons],
        )

    def _bench_materialize_decode_candidate(
        self, candidate: DecodePointCandidate, path: str, *, generated: bool = False
    ) -> BenchmarkPoint | None:
        if candidate.batch_size > self._bench_feasible_max_decode_batch_size or not self._bench_decode_point_feasible(
            candidate.batch_size, candidate.total_kv_read_tokens
        ):
            if generated:
                return None
            self._bench_raise_explicit_infeasible(path, candidate)

        capture_size, padding_tokens, reasons = self._bench_cudagraph_metadata(
            candidate.batch_size,
            self._bench_decode_capture_sizes,
            self._bench_feasible_max_decode_batch_size,
        )
        return BenchmarkPoint(
            point_type="decode",
            total_kv_read_tokens=candidate.total_kv_read_tokens,
            batch_size=candidate.batch_size,
            expected_cudagraph_mode=(self._bench_decode_cudagraph_mode if capture_size is not None else "NONE"),
            expected_capture_size=capture_size,
            padding_tokens=padding_tokens,
            sample_reasons=[_bench_origin_reason(generated), *reasons],
        )

    def _bench_raise_explicit_infeasible(
        self,
        path: str,
        candidate: PrefillPointCandidate | DecodePointCandidate,
    ) -> None:
        limits = {
            "max_num_scheduled_tokens": self.max_num_scheduled_tokens,
            "max_num_running_reqs": self.max_num_running_reqs,
            "max_model_len": self.max_model_len,
            "available_kv_blocks": self._bench_available_blocks(),
        }
        raise ValueError(
            f"{path}: explicit benchmark point is infeasible: point={candidate.model_dump()} limits={limits}"
        )

    def _bench_generate_prefill_grid(self) -> None:
        max_tokens = self._bench_capacity_limit("max_num_scheduled_tokens")
        if max_tokens < 1:
            logger.warning(
                "max_num_scheduled_tokens=%d too small, skipping prefill grid",
                max_tokens,
            )
            return

        new_token_candidates = _cudagraph_axis_points(
            self._bench_prefill_capture_sizes,
            max_tokens,
        )
        if getattr(self, "need_mamba_block_aligned_split", False):
            # Hybrid align mode splits any chunk that crosses a cache-block boundary at
            # that boundary, so a point whose per-request new-token count is above one
            # block and not block-aligned can never run as planned and fails the
            # feasibility check below. The cudagraph axis (powers of two) has no such
            # values, which leaves small-batch prefill with more than one block of new
            # tokens uncollected -- exactly the steps a served long prompt produces
            # (block-multiple chunks). Add block-multiple totals so those shapes are
            # candidates; the configured sample limit applies to the combined axis.
            new_token_candidates = self._bench_block_aligned_prefill_axis(new_token_candidates, max_tokens)
        total_prefill_tokens = _limit_cudagraph_axis(
            new_token_candidates,
            self._bench_prefill_capture_sizes,
            self._bench_config.prefill_max_new_token_samples,
        )
        prefill_points: list[BenchmarkPoint] = []
        for total_tokens in total_prefill_tokens:
            for batch_size in self._bench_prefill_batch_sizes(total_tokens):
                for total_kv_read_tokens in self._bench_prefill_kv_read_points(total_tokens, batch_size):
                    if not self._bench_prefill_point_feasible(total_tokens, batch_size, total_kv_read_tokens):
                        continue
                    (
                        capture_size,
                        padding_tokens,
                        sample_reasons,
                    ) = self._bench_cudagraph_metadata(
                        total_tokens,
                        self._bench_prefill_capture_sizes,
                        max_tokens,
                    )
                    prefill_points.append(
                        BenchmarkPoint(
                            point_type="prefill",
                            total_prefill_tokens=total_tokens,
                            total_kv_read_tokens=total_kv_read_tokens,
                            batch_size=batch_size,
                            expected_cudagraph_mode=(
                                self._bench_prefill_cudagraph_mode if capture_size is not None else "NONE"
                            ),
                            expected_capture_size=capture_size,
                            padding_tokens=padding_tokens,
                            sample_reasons=sample_reasons,
                        )
                    )

        # Generate axes in their natural ascending order, then reverse only the
        # prefill phase so larger workload coordinates run first.  Keep
        # decode ordering and the aggregate prefill-before-decode boundary intact.
        self._bench_grid.extend(reversed(prefill_points))

    def _bench_block_aligned_prefill_axis(self, axis: Sequence[int], max_tokens: int) -> list[int]:
        """Union of ``axis`` with the whole-block totals ``k * block_size`` (k >= 2)
        that fit ``max_tokens``: per-request chunks of whole cache blocks are the only
        multi-block chunks a hybrid align-mode scheduler runs unsplit, and every
        small-batch multiple of the block size is itself such a total.
        """
        block_size = int(getattr(getattr(self, "cache_config", None), "block_size", 0) or self.block_size or 0)
        if block_size <= 0:
            return list(axis)
        totals = set(int(t) for t in axis)
        totals.update(range(2 * block_size, int(max_tokens) + 1, block_size))
        return sorted(totals)

    def _bench_prefill_batch_sizes(self, total_tokens: int) -> list[int]:
        """Return the smallest configured presets from the legal batch axis."""
        upper_bound = min(
            total_tokens,
            self._bench_capacity_limit("max_num_running_reqs"),
            self._bench_capacity_limit("max_num_scheduled_tokens"),
        )
        legal_batches = [
            batch_size
            for batch_size in range(1, upper_bound + 1)
            if self._bench_prefill_point_feasible(total_tokens, batch_size, 0)
        ]
        if not legal_batches:
            return []

        legal_set = set(legal_batches)
        max_batch = legal_batches[-1]
        presets = [value for value in _powers_of_two_up_to(max_batch) if value in legal_set]
        presets.append(max_batch)
        return sorted(set(presets))[: self._bench_config.prefix_max_batch_size_samples]

    @staticmethod
    def _bench_cudagraph_metadata(
        num_tokens: int,
        capture_sizes: Sequence[int],
        axis_limit: int,
    ) -> tuple[int | None, int | None, list[str]]:
        captures = sorted({int(size) for size in capture_sizes if int(size) > 0})
        capture_size = next((size for size in captures if size >= num_tokens), None)
        reasons: list[str] = []
        if num_tokens in captures:
            reasons.append("capture")
        if num_tokens > 1 and num_tokens - 1 in captures:
            reasons.append("post_capture")
        if not captures:
            reasons.append("cudagraph_disabled")
            if num_tokens != axis_limit:
                reasons.append("geometric_axis")
        elif num_tokens > captures[-1]:
            reasons.append("eager_tail")
            if num_tokens != axis_limit:
                reasons.append("geometric_tail")
        if num_tokens == axis_limit:
            reasons.append("engine_limit")
        padding_tokens = capture_size - num_tokens if capture_size is not None else None
        return capture_size, padding_tokens, reasons

    def _bench_prefill_scheduled_tokens_per_req(self, isl: int, kv_read_tokens: int) -> int:
        uncached_tokens = max(1, isl - kv_read_tokens)
        threshold = getattr(
            getattr(self, "scheduler_config", None),
            "long_prefill_token_threshold",
            0,
        )
        if 0 < threshold < uncached_tokens:
            scheduled_tokens = threshold
        else:
            scheduled_tokens = uncached_tokens

        if getattr(self, "need_mamba_block_aligned_split", False):
            # Use the installed engine's waiting-request split rule. A copied
            # block-only rule misses finer KDA prefix checkpoints (e.g. a
            # 192-token prompt with a 128-token prefix-match unit runs 128+64).
            # Only lengths are read here: avoid allocating/tokenizing a prompt
            # for every candidate, including million-token contexts.
            request = cast(
                Request,
                SimpleNamespace(
                    num_computed_tokens=0,
                    num_prompt_tokens=isl,
                    num_tokens=isl,
                    shared_prefix_boundary=0,
                ),
            )
            scheduled_tokens = self._mamba_block_aligned_split(
                request,
                scheduled_tokens,
                num_new_local_computed_tokens=kv_read_tokens,
            )

        return scheduled_tokens

    @staticmethod
    def _bench_prefill_new_token_lengths(
        total_prefill_tokens: int,
        batch_size: int,
        partition: dict | None = None,
        rows: list[list[int]] | None = None,
    ) -> list[int]:
        if rows is not None:
            return [int(new_tokens) for new_tokens, _ in rows]
        if partition is not None and partition.get("axis") in ("new", "both"):
            return _imbalanced_partition(
                total_prefill_tokens,
                batch_size,
                minimum_units=1,
                high_count=int(partition["high_count"]),
                fraction=float(partition["fraction"]),
            )
        return _balanced_partition(
            total_prefill_tokens,
            batch_size,
            minimum_units=1,
        )

    def _bench_prefill_kv_read_lengths(
        self,
        total_kv_read_tokens: int,
        batch_size: int,
        partition: dict | None = None,
        rows: list[list[int]] | None = None,
    ) -> list[int]:
        unit = max(1, self._bench_hash_block_size)
        if rows is not None:
            kv_read_lengths = [int(kv_read) for _, kv_read in rows]
            # Prefix cache hits are looked up per block, so a request whose KV
            # read is not a whole number of blocks would be served a different
            # length than the manifest asked for, and the label would be a
            # measurement of some other batch.
            ragged = [n for n in kv_read_lengths if n % unit]
            if ragged:
                raise ValueError(f"explicit kv read lengths {ragged} are not multiples of the hash block size {unit}")
            return kv_read_lengths
        if total_kv_read_tokens == 0:
            return [0] * batch_size
        if partition is not None and partition.get("axis") in ("kv", "both"):
            return _imbalanced_partition(
                total_kv_read_tokens,
                batch_size,
                unit=unit,
                minimum_units=1,
                high_count=int(partition["high_count"]),
                fraction=float(partition["fraction"]),
            )
        return _balanced_partition(
            total_kv_read_tokens,
            batch_size,
            unit=unit,
            minimum_units=1,
        )

    def _bench_prefill_point_feasible(
        self,
        total_prefill_tokens: int,
        batch_size: int,
        total_kv_read_tokens: int,
        partition: dict | None = None,
        rows: list[list[int]] | None = None,
    ) -> bool:
        if (
            total_prefill_tokens < 1
            or total_prefill_tokens > self._bench_capacity_limit("max_num_scheduled_tokens")
            or batch_size < 1
            or batch_size > self._bench_capacity_limit("max_num_running_reqs")
        ):
            return False
        try:
            new_token_lengths = self._bench_prefill_new_token_lengths(total_prefill_tokens, batch_size, partition, rows)
            kv_read_lengths = self._bench_prefill_kv_read_lengths(total_kv_read_tokens, batch_size, partition, rows)
        except ValueError:
            return False

        proof_tokens = self._bench_prefix_proof_tokens()
        if self.num_spec_tokens > 0:
            # Cached single-token admissions are padded even without EAGLE hashes.
            proof_tokens = max(proof_tokens, 1)
        if proof_tokens and any(
            kv_read_tokens > 0 and new_tokens <= proof_tokens
            for new_tokens, kv_read_tokens in zip(new_token_lengths, kv_read_lengths, strict=True)
        ):
            # Keep an independent measured tail after the shared tokens that
            # prove the last cache hit, for both EAGLE hashing regimes.
            return False

        prompt_lengths = [
            new_tokens + kv_read_tokens
            for new_tokens, kv_read_tokens in zip(new_token_lengths, kv_read_lengths, strict=True)
        ]
        max_model_len = self._bench_capacity_limit("max_model_len")
        if any(prompt_len + 1 > max_model_len for prompt_len in prompt_lengths):
            return False
        if any(
            self._bench_prefill_scheduled_tokens_per_req(prompt_len, kv_read_tokens) != new_tokens
            for prompt_len, kv_read_tokens, new_tokens in zip(
                prompt_lengths, kv_read_lengths, new_token_lengths, strict=True
            )
        ):
            return False

        required_blocks = sum(
            self._bench_prefill_blocks_per_req(prompt_len, kv_read_tokens)
            for prompt_len, kv_read_tokens in zip(prompt_lengths, kv_read_lengths, strict=True)
        )
        if total_kv_read_tokens > 0:
            seed_prompt_lengths = [self._bench_seed_prompt_len(kv_read_tokens) for kv_read_tokens in kv_read_lengths]
            if any(prompt_len + 1 > max_model_len for prompt_len in seed_prompt_lengths):
                return False
            seed_required_blocks = sum(
                self._bench_blocks_per_req(
                    prompt_len,
                    has_cache_hit=False,
                    apply_admission_cap=False,
                )
                for prompt_len in seed_prompt_lengths
            )
            required_blocks = max(required_blocks, seed_required_blocks)
        return required_blocks <= self._bench_grid_usable_blocks(batch_size)

    def _bench_prefill_blocks_per_req(self, isl: int, kv_read_tokens: int) -> int:
        tokens_with_lookahead = isl + getattr(self, "num_lookahead_tokens", 0)
        return self._bench_blocks_per_req(
            tokens_with_lookahead,
            has_cache_hit=kv_read_tokens > 0,
            apply_admission_cap=True,
        )

    def _bench_blocks_per_req(
        self,
        num_tokens: int,
        *,
        has_cache_hit: bool = False,
        apply_admission_cap: bool = False,
        resident_chain: bool = False,
    ) -> int:
        """Predict the shared-pool block footprint of one request.

        ``resident_chain``: a prefilled kvwarm chain that stays resident and keeps
        growing across stages holds TWO Mamba 'align' state blocks per group (current +
        previous aligned boundary; vLLM MambaSpec sizes align mode as page_size * (2 +
        num_speculative_blocks)). A freshly injected decode request holds one (+1 when
        it pins a prefix-cache hit). Under-counting the chain footprint let the stage
        plan admit more chains than the pool holds (stage-build deadlock at the pool
        edge)."""
        coordinator = getattr(getattr(self, "kv_cache_manager", None), "coordinator", None)
        managers = getattr(coordinator, "single_type_managers", ())
        manager_blocks: list[int] = []
        for manager in managers:
            if isinstance(manager, CrossAttentionManager):
                # Synthetic decoder-only requests have no encoder tokens, and
                # the coordinator therefore asks this manager for zero blocks.
                manager_blocks.append(0)
                continue
            block_size = getattr(manager, "block_size", None)
            if not isinstance(block_size, int) or block_size < 1:
                continue

            blocks = math.ceil(num_tokens / block_size)
            admission_cap = self._kvwarm_admission_cap(manager)
            if admission_cap is None and self._kvwarm_circular_table_manager(manager):
                # Newer vLLM's ring has no admission cap and holds one block.
                admission_cap = self._kvwarm_ring_blocks(manager)
            if apply_admission_cap and isinstance(admission_cap, int) and admission_cap > 0:
                # Sliding-window and chunked-local managers recycle old blocks
                # and expose their peak per-request reservation through this
                # same cap used by vLLM's full-sequence admission check.
                blocks = min(blocks, admission_cap)

            mamba_cache_mode = _kv_manager_mamba_cache_mode(manager)
            speculative_blocks = getattr(manager, "num_speculative_blocks", 0)
            if not isinstance(speculative_blocks, int):
                speculative_blocks = 0
            if mamba_cache_mode == "align":
                # Bound the full state transition, not just the steady state:
                # old/new states can coexist, and FlashKDA reserves an extra
                # prefill checkpoint even without speculative decoding.
                checkpoint_blocks = _kv_manager_checkpoint_blocks(manager)
                blocks = 2 + speculative_blocks + checkpoint_blocks
                if resident_chain and num_tokens < block_size:
                    # A parked kvwarm chain below one cache block has not crossed a
                    # block boundary yet and holds only its live state block; past the
                    # first boundary the allocator bound above applies.
                    blocks = 1 + speculative_blocks
            elif mamba_cache_mode is not None:
                blocks += speculative_blocks

            manager_blocks.append(blocks)

        if manager_blocks:
            # Hybrid layouts allocate independently from one shared physical
            # block pool for every KV-cache group.
            return sum(manager_blocks)
        return math.ceil(num_tokens / self.block_size)

    def _bench_available_blocks(self) -> int:
        kv_cache_manager = getattr(self, "kv_cache_manager", None)
        block_pool = getattr(kv_cache_manager, "block_pool", None)
        get_num_free_blocks = getattr(block_pool, "get_num_free_blocks", None)
        if callable(get_num_free_blocks):
            # The live count already excludes the null block and permanent
            # manager reservations such as sink-attention blocks.
            return max(0, int(get_num_free_blocks()))
        return max(0, int(self.cache_config.num_gpu_blocks) - 1)

    def _bench_usable_blocks(self, batch_size: int, *, reserve_watermark: bool = False) -> int:
        available_blocks = self._bench_available_blocks()
        if reserve_watermark or batch_size > 1:
            watermark_blocks = getattr(getattr(self, "kv_cache_manager", None), "watermark_blocks", 0)
            available_blocks -= max(0, int(watermark_blocks))
        return max(0, available_blocks)

    def _bench_prefill_kv_read_points(self, total_prefill_tokens: int, batch_size: int) -> list[int]:
        if not getattr(self.cache_config, "enable_prefix_caching", True):
            return [0]

        max_kv_read_tokens = self._bench_max_prefill_kv_read_tokens(total_prefill_tokens, batch_size)
        hash_block_size = max(1, self._bench_hash_block_size)
        max_blocks = max_kv_read_tokens // hash_block_size
        if max_blocks < batch_size:
            return [0]

        block_presets = [0, batch_size]
        block_presets.extend(value for value in _powers_of_two_up_to(max_blocks) if value >= batch_size)
        block_presets.append(max_blocks)
        points = [blocks * hash_block_size for blocks in sorted(set(block_presets))]
        return _uniformly_limit_axis(
            points,
            self._bench_config.prefill_max_kv_read_token_samples,
        )

    def _bench_max_prefill_kv_read_tokens(self, total_prefill_tokens: int, batch_size: int) -> int:
        try:
            new_token_lengths = self._bench_prefill_new_token_lengths(total_prefill_tokens, batch_size)
        except ValueError:
            return 0

        hash_block_size = max(1, self._bench_hash_block_size)
        max_blocks = sum(
            max(
                0,
                self._bench_capacity_limit("max_model_len") - new_tokens - 1,
            )
            // hash_block_size
            for new_tokens in new_token_lengths
        )
        if max_blocks < batch_size:
            return 0

        low = batch_size
        high = max_blocks
        best = 0
        while low <= high:
            mid = (low + high) // 2
            total_kv_read_tokens = mid * hash_block_size
            if self._bench_prefill_point_feasible(total_prefill_tokens, batch_size, total_kv_read_tokens):
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        return best * hash_block_size

    def _bench_eagle_cache_drop_tokens(self) -> int:
        kv_cache_manager = getattr(self, "kv_cache_manager", None)
        if self._bench_uses_per_group_cache_lookup():
            return 0
        if not getattr(kv_cache_manager, "use_eagle", False):
            return 0
        coordinator = getattr(kv_cache_manager, "coordinator", None)
        if getattr(coordinator, "enable_partial_hash_hits", False):
            # Hybrid align-mode cache lookup drops one fine-grained hash unit.
            return self._bench_hash_block_size
        return self.block_size

    def _bench_realseed_on(self) -> bool:
        """Real-KV seeding for prefill points (``DYN_BENCH_PREFILL_REAL_SEED``,
        default auto).

        Auto: on when the KV-cache layout has a recurrent-state (Mamba/GDN/KDA)
        group and there is a single attention-DP rank, off otherwise.
        Synthetic prefix blocks carry no recurrent state, so a hybrid layout in
        Mamba "align" mode never reports a hit on them: every past-KV prefill
        point would be skipped and the run rejected. Auto stays off under
        attention-DP because real-seed retries are not coordinated across
        ranks: a rank that misses re-stages while a rank that hits waits at
        the measured barrier.

        Off: a point that reads past KV gets synthetic prefix blocks that are
        registered in the prefix cache but never computed (see
        ``_bench_cache_fake_prefixes``); the measured request then attends
        over whatever those blocks hold. Dense attention does the same work
        regardless of the values, but sparse attention (DeepSeek Sparse
        Attention: score, pick top-k, gather) and hybrid-KV models do
        different work on uncomputed values (paired collections: GLM-5.2
        +19..21% at >=256k tokens per request; DeepSeek-V4-Flash +20..70% at
        chunk-aligned prefixes).

        On: the prefix is computed by a real prefill pass first (staging),
        then an untimed same-shape warm shot absorbs first-execution costs,
        and only then does the timed request hit the real KV in the prefix
        cache. Every timed injection validates the expected hit length and
        skips the point on a miss, so an evicted prefix can never be measured
        silently as a fake one.
        """
        value = os.environ.get("DYN_BENCH_PREFILL_REAL_SEED", "auto").lower()
        if value in ("on", "1", "true"):
            return True
        if value == "auto":
            if getattr(self, "_bench_dp_size", 1) > 1:
                return False
            config = getattr(getattr(self, "kv_cache_manager", None), "kv_cache_config", None)
            return any(_kv_group_is_state(group) for group in getattr(config, "kv_cache_groups", None) or [])
        return False

    def _bench_realseed_chain(self, batch_size: int) -> dict:
        """Per-batch seeding registry: one fixed cache salt per request slot
        (the salt fixes the prefix content, so any two lengths drawn for it
        are strict prefixes of each other) and the depth already computed per
        slot. Deeper points of the same batch only compute the increment;
        the blocks themselves live in vLLM's prefix cache, so a hit is always
        re-validated at injection."""
        chains = getattr(self, "_bench_rsc", None)
        if chains is None:
            chains = {}
            self._bench_rsc = chains
        chain = chains.get(batch_size)
        if chain is None:
            chain = {
                "salts": [f"__bench_rsc_bp{batch_size}_slot{i}" for i in range(batch_size)],
                "depth": [0] * batch_size,
            }
            chains[batch_size] = chain
        return chain

    def _bench_seed_prompt_len(self, kv_read_tokens: int) -> int:
        if kv_read_tokens == 0:
            return 0
        return kv_read_tokens + self._bench_prefix_proof_tokens()

    def _bench_prefix_proof_tokens(self) -> int:
        # 0.33 replaces EAGLE's trailing block drop with lookahead hashes
        # where supported; KV connectors retain the legacy drop regime.
        return self._bench_eagle_cache_drop_tokens() + getattr(self, "num_hash_lookahead_tokens", 0)

    def _bench_uses_per_group_cache_lookup(self) -> bool:
        kv_cache_manager = getattr(self, "kv_cache_manager", None)
        coordinator = getattr(kv_cache_manager, "coordinator", None)
        return (
            getattr(self, "connector", None) is not None
            and getattr(self, "has_mamba_layers", False)
            and hasattr(coordinator, "find_longest_cache_hit_per_group")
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

    def _bench_generate_decode_grid(self) -> None:
        max_model_len = self._bench_capacity_limit("max_model_len")
        if max_model_len < 3:
            logger.warning("max_model_len too small for decode grid, skipping")
            return

        feasible_max_batch = self._bench_decode_feasible_max_batch_size()
        if self._bench_config.max_batch_size is not None:
            feasible_max_batch = min(feasible_max_batch, self._bench_config.max_batch_size)
        self._bench_feasible_max_decode_batch_size = feasible_max_batch
        if feasible_max_batch < 1:
            logger.warning("KV cache too small for decode grid, skipping")
            return

        batch_sizes = _limit_cudagraph_axis(
            _cudagraph_axis_points(
                self._bench_decode_capture_sizes,
                feasible_max_batch,
            ),
            self._bench_decode_capture_sizes,
            self._bench_config.decode_max_batch_size_samples,
        )
        for batch_size in batch_sizes:
            (
                capture_size,
                padding_tokens,
                sample_reasons,
            ) = self._bench_cudagraph_metadata(
                batch_size,
                self._bench_decode_capture_sizes,
                feasible_max_batch,
            )
            kv_read_points = _uniformly_limit_axis(
                self._bench_decode_kv_read_points(batch_size),
                self._bench_config.decode_max_kv_read_token_samples,
            )
            for total_kv_read_tokens in kv_read_points:
                if not self._bench_decode_point_feasible(batch_size, total_kv_read_tokens):
                    continue
                self._bench_grid.append(
                    BenchmarkPoint(
                        point_type="decode",
                        total_kv_read_tokens=total_kv_read_tokens,
                        batch_size=batch_size,
                        expected_cudagraph_mode=(
                            self._bench_decode_cudagraph_mode if capture_size is not None else "NONE"
                        ),
                        expected_capture_size=capture_size,
                        padding_tokens=padding_tokens,
                        sample_reasons=sample_reasons,
                    )
                )

    def _bench_decode_feasible_max_batch_size(self) -> int:
        max_model_len = self._bench_capacity_limit("max_model_len")
        max_num_running_reqs = self._bench_capacity_limit("max_num_running_reqs")
        max_num_scheduled_tokens = self._bench_capacity_limit("max_num_scheduled_tokens")
        if max_model_len < 3:
            return 0
        min_blocks_per_request = self._bench_blocks_per_req(2)
        if min_blocks_per_request < 1:
            feasible_max_batch = max_num_running_reqs
        else:
            feasible_max_batch = (
                self._bench_grid_usable_blocks(max_num_running_reqs, reserve_watermark=True) // min_blocks_per_request
            )
        return max(
            0,
            min(
                max_num_running_reqs,
                max_num_scheduled_tokens,
                feasible_max_batch,
            ),
        )

    @staticmethod
    def _bench_decode_context_lengths(total_kv_read_tokens: int, batch_size: int) -> list[int]:
        return _balanced_partition(
            total_kv_read_tokens,
            batch_size,
            minimum_units=1,
        )

    @classmethod
    def _bench_decode_steady_kv_tokens(cls, batch_size: int, total_kv_read_tokens: int) -> int:
        """Coordinate the steady step actually measures for this point.

        Mirrors the admission clamp in ``_bench_step_decode``: every request
        is admitted at ``max(1, ctx - 1)`` tokens, so ctx=1 entries run one
        token deeper than their nominal coordinate. Idempotent: coordinates
        at or above ``2 * batch_size`` map to themselves.
        """
        context_lengths = cls._bench_decode_context_lengths(total_kv_read_tokens, batch_size)
        return sum(max(1, ctx - 1) for ctx in context_lengths) + batch_size

    def _bench_decode_point_feasible(self, batch_size: int, total_kv_read_tokens: int) -> bool:
        if batch_size < 1 or batch_size > self._bench_capacity_limit("max_num_running_reqs"):
            return False
        try:
            context_lengths = self._bench_decode_context_lengths(total_kv_read_tokens, batch_size)
        except ValueError:
            return False
        # A decode point admits at max(1, ctx-1) and measures its steady step
        # one position later, so a request occupies max(ctx, 2) + 1 slots and
        # the runner's post-step bookkeeping writes through slot
        # max(ctx, 2) + 2, which must stay within the negotiated
        # max_model_len (ctx + 2 for the ordinary ctx >= 2 case; one extra
        # slot for clamped ctx = 1 entries, which run one token deeper than
        # their nominal coordinate).
        max_model_len = self._bench_capacity_limit("max_model_len")
        if any(max(context_len, 2) + 2 > max_model_len for context_len in context_lengths):
            return False
        required_blocks = sum(self._bench_blocks_per_req(max(context_len, 2) + 1) for context_len in context_lengths)
        return required_blocks <= self._bench_grid_usable_blocks(batch_size, reserve_watermark=True)

    def _bench_max_decode_kv_read_tokens(self, batch_size: int) -> int:
        low = batch_size
        high = batch_size * (self._bench_capacity_limit("max_model_len") - 2)
        best = 0
        while low <= high:
            mid = (low + high) // 2
            if self._bench_decode_point_feasible(batch_size, mid):
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        return best

    def _bench_decode_kv_read_points(self, batch_size: int) -> list[int]:
        max_kv_read_tokens = self._bench_max_decode_kv_read_tokens(batch_size)
        if max_kv_read_tokens < batch_size:
            return []
        presets = [batch_size]
        presets.extend(value for value in _powers_of_two_up_to(max_kv_read_tokens) if value >= batch_size)
        presets.append(max_kv_read_tokens)
        # Normalize every preset to the coordinate its steady step actually
        # measures before IDs and the grid digest are assigned. All presets
        # below 2 * batch_size land on 2 * batch_size (their partitions only
        # contain ctx 1 and 2 entries, which the admission clamp makes
        # indistinguishable), so without deduplication the grid would carry
        # duplicate rows at that coordinate and overweight it in the fit.
        # Normalization never exceeds max_kv_read_tokens: a non-empty ladder
        # always has max_kv_read_tokens >= 2 * batch_size because
        # _bench_decode_point_feasible prices ctx=1 and ctx=2 identically
        # (the max(ctx, 2) floor), so feasibility at batch_size implies
        # feasibility at 2 * batch_size.
        return sorted({self._bench_decode_steady_kv_tokens(batch_size, value) for value in presets})

    # -- Request injection / cleanup ------------------------------------

    @staticmethod
    def _bench_point_content_key(point: BenchmarkPoint) -> str:
        return benchmark_content_point_key(asdict(point))

    def _bench_measurement_protocol(self) -> dict:
        """Shared benchmark policy; input hashes never establish cache equality."""
        content_mode = os.environ.get("DYN_BENCH_PREFILL_CONTENT", "")
        if content_mode not in ("sharegpt", "sharegpt_chain"):
            content_mode = "random"
        return {
            "schema_version": 1,
            "content_identity": "coordinate_rank_slot_v1",
            "content_seed": self._bench_content_seed,
            "synthetic_content": content_mode if self._bench_vocab_size > 1 else "zeros",
            "synthetic_pool_tag": os.environ.get("DYN_BENCH_POOL_TAG", ""),
            "prompt_hash_encoding": "uint32_le",
            "independent_repetitions": 1,
            "timing_metric": "scheduler_wall_time",
            "execution_evidence": {
                "schema_version": 1,
                "sample_field": "benchmark_sample",
                "warmup_field": "warmup_evidence",
                "forward_index_scope": "rank_process",
                "timing_clock": "process_local_monotonic",
                "cudagraph_source": "ModelRunnerOutput.cudagraph_stats",
                "warmup_scope": "request_completion_and_existing_shape_validation",
            },
            "input_evidence_scope": "injected_prompt_token_ids",
            # Async decode may consume GPU-side prev_sampled_token_ids while
            # the CPU request still contains -1 placeholders. Reading those
            # placeholders is not an observation of the model's actual input;
            # synchronizing to copy the device tokens would alter timing.
            "unobserved": [
                "sampled_continuation_token_ids",
                "kv_cache_tensors",
                "recurrent_state_tensors",
                "execution_history_equivalence",
                "warmup_graph_kernel_and_cache_equivalence",
                "decode_real_kv_chain_warmup_history",
            ],
            "preparation": {
                "warmup_iterations": self._bench_config.warmup_iterations,
                "prefill_real_seed": self._bench_realseed_on(),
                "decode_real_kv_warmup": self._kvwarm_flag_on(),
                "giant_kv_threshold": self._kvwarm_giant_threshold(),
                "giant_kv_repeats": self._kvwarm_giant_repeats(),
            },
        }

    def _bench_record_prompt_evidence(self, prompts: Sequence[Sequence[int]]) -> None:
        """Hash actual admission prompts outside forward-pass timing.

        Request IDs/cache salts isolate allocations and are deliberately not
        part of input identity. No output placeholders or sampled continuations
        are hashed, and no worker synchronization is added.
        """
        requests = []
        for slot, tokens in enumerate(prompts):
            encoded = array("I", tokens)
            if sys.byteorder != "little":
                encoded.byteswap()
            requests.append(
                {
                    "slot": slot,
                    "num_tokens": len(tokens),
                    "sha256": hashlib.sha256(encoded.tobytes()).hexdigest(),
                }
            )
        self._bench_prompt_evidence = {
            "status": "recorded",
            "requests": requests,
            "sha256": hashlib.sha256(json.dumps(requests, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        }

    def _bench_synthetic_token_ids(self, salt: str, length: int) -> list[int]:
        """Deterministic token ids for synthetic benchmark prompts.

        All-zero prompts are not measurement-neutral: an MoE router collapses
        constant input onto a few experts, which skews expert-parallel load
        balance and biases measured latency in both phases.

        Determinism contract: the content seed, data-parallel rank, and stable
        content salt select the token stream. In random mode,
        ``random.Random(seed)`` seeds from a stable hash of that combination,
        and ``choices`` consumes the stream one draw per element, so the same
        inputs yield the same sequence across processes and a shorter draw is
        a strict prefix of a longer one. The fake
        prefix-cache pairing depends on that prefix property: the seed
        request (length = prefix_tokens) and the measuring request
        (length = full prompt) share a salt, so their first prefix_tokens
        ids -- and therefore their block hashes -- are identical.
        """
        vocab_size = getattr(self, "_bench_vocab_size", 0)
        if vocab_size <= 1:
            return [0] * length
        # Mix the attention-DP rank into the seed: stable content salts are
        # otherwise identical across ranks, so
        # without this every rank would inject byte-identical token streams
        # and expert routing would be correlated across the whole DP group --
        # a milder cousin of the constant-input collapse this method removes.
        dp_rank = getattr(self, "_fpm_dp_rank", 0)
        seed = f"content-v1:{self._bench_content_seed}:dp{dp_rank}:{salt}"
        mode = os.environ.get("DYN_BENCH_PREFILL_CONTENT", "")
        if mode == "sharegpt":
            return self._bench_content_pool_ids(seed, length)
        if mode == "sharegpt_chain":
            # Route through the KV-warmup chain tokenizer so benchmark
            # prompts are built exactly like ground-truth serving prompts
            # (same dataset, same concatenation). The offset keeps these
            # derived chain indices clear of the grid's own chain range.
            idx = 20_000_000 + (int.from_bytes(hashlib.sha256(seed.encode()).digest()[:4], "big") % 1_000_000)
            return self._kvwarm_chain_token_ids(idx, length)
        rng = random.Random(seed)
        return rng.choices(range(1, vocab_size), k=length)

    def _bench_content_pool_ids(self, seed: str, length: int) -> list[int]:
        """Deterministic window over a flat pool of real-text token ids.

        Fully random token ids fix the constant-input collapse (see
        ``_bench_synthetic_token_ids``) but still route MoE experts unlike
        real text: uniform ids draw an unnaturally flat expert distribution
        that does not model real-text routing on deep-KV decode.
        ``DYN_BENCH_PREFILL_CONTENT=sharegpt`` feeds prompts from real
        conversations instead.

        Invariants mirrored from the random path:
        - the window START depends only on ``seed`` (never on ``length``),
          wrapping around the pool end, so for one seed any two lengths are
          strict prefixes of each other -- the property the fake prefix-cache
          pairing depends on;
        - the pool order is seeded once per process, so the mapping is
          deterministic across ranks and boots.

        ``DYN_BENCH_POOL_TAG`` re-draws every window (same invariants) so
        repeated boots can vote over content draws as well as boot state.
        """
        pool = getattr(self, "_bench_prefill_pool", None)
        if pool is None:
            texts = self._kvwarm_load_texts()
            tokenizer = self._kvwarm_tokenizer()
            need = 2_400_000
            order = list(range(len(texts)))
            random.Random("bench-prefill-pool").shuffle(order)
            pool = []
            for i in order:
                pool.extend(tokenizer.encode(texts[i], add_special_tokens=False))
                if len(pool) >= need:
                    break
            if len(pool) < 4096:
                raise RuntimeError(
                    f"DYN_BENCH_PREFILL_CONTENT=sharegpt: dataset pool too small ({len(pool)} tokens; need >= 4096)"
                )
            self._bench_prefill_pool = pool
        n = len(pool)
        tag = os.environ.get("DYN_BENCH_POOL_TAG", "")
        start = random.Random(f"{tag}:{seed}").randrange(0, n)
        if start + length <= n:
            return pool[start : start + length]
        out = pool[start:]
        while len(out) < length:
            out = out + pool
        return out[:length]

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
                # A request that reads no cached prefix has nothing to seed, and
                # seeding it would mean handing vLLM an empty prompt, which it
                # rejects outright. The balanced split never produces a zero
                # while the point's total is positive, so this only arises for a
                # mixed calibration batch, where the short rows carry the whole
                # spread by holding no prefix at all. Its salt stays unused, so
                # the measured request finds no hit and reads the zero it asked
                # for.
                if prefix_tokens <= 0:
                    continue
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
        # Advance by the full batch, not by the number seeded: the request
        # ids above are derived from the enumerate index, so skipping one
        # must not let the next point reuse an id.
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
        self._bench_record_prompt_evidence(prompts)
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
                        "Skipping benchmark point after seed cache validation "
                        "failed: expected_kv_read_tokens=%d "
                        "actual_kv_read_tokens=%d",
                        expected_tokens,
                        actual_kv_read_tokens,
                    )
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
            (self.kv_cache_manager.take_new_block_ids() or None)
            if getattr(self, "needs_kv_cache_zeroing", False)
            else None
        )

        self._bench_record_prompt_evidence([request.prompt_token_ids for request in new_reqs_data])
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
        kvwarm_borrowed: set[str] = getattr(self, "_kvwarm_borrowed_ids", set())
        # Shadows are registered with the managers like any request: freeing
        # them drops their shared-prefix references (the chain keeps its own)
        # and returns only the shadow-owned tail.
        kvwarm_borrowed.difference_update(self._bench_active_req_ids)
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
        if getattr(self, "_kvwarm_chain_ids", None):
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
            self._bench_run_id = self._bench_synchronizer.synchronize(
                point,
                output_summary,
                validation_error,
            )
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
        self._bench_expected_fpms = 1
        self._schedule_times.clear()
        self._last_update_time = 0.0
        self._kvwarm_release_heavy_state()
        # Benchmark over: re-enable automatic gen2 collections and reclaim
        # the frozen heap.
        import vllmbench_worker as _fpm_gc_policy

        _fpm_gc_policy.stop_gc_policy()

    def _bench_abort(self, error: Exception) -> None:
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
        self._bench_grid_error = str(error)
        cleanup_error: Exception | None = None
        try:
            self._bench_clear_prefix_cache(allow_pending=True)
        except Exception as prefix_error:
            cleanup_error = prefix_error
            self._bench_grid_error = f"{self._bench_grid_error}; prefix-cache cleanup failed: {prefix_error}"
        try:
            self._bench_write_results()
        except Exception:
            logger.exception("Failed to write benchmark failure results")
        self._bench_deactivate()
        if cleanup_error is not None:
            raise RuntimeError("self-benchmark aborted and synthetic prefix-cache cleanup failed") from cleanup_error

    # -- State machine --------------------------------------------------

    def _bench_begin_warmup(self, kind: str, requested_shape: dict, *, eager: bool = False) -> _BenchmarkWarmupEvidence:
        if self._bench_warmup_evidence is None:
            self._bench_warmup_evidence = []
        record = _BenchmarkWarmupEvidence(
            kind=kind,
            requested_shape=requested_shape,
            forward_index_start=self._bench_forward_index,
            completed_points_before=len(self._bench_results),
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

    def _bench_start_timing(self) -> None:
        if getattr(self, "_bench_start_monotonic", None) is not None:
            return
        self._bench_started_at = _utc_now_rfc3339()
        self._bench_start_monotonic = time.monotonic()
        self._bench_deadline_monotonic = self._bench_start_monotonic + self._bench_config.timeout

    def _bench_soft_timeout_elapsed(self) -> bool:
        deadline = getattr(self, "_bench_deadline_monotonic", None)
        return deadline is not None and time.monotonic() >= deadline

    def _bench_request_timeout_stop(self, point: BenchmarkPoint) -> None:
        if getattr(self, "_bench_stop_requested", False):
            return
        self._bench_stop_requested = True
        self._bench_stop_reason = "timeout"
        start = getattr(self, "_bench_start_monotonic", None)
        elapsed = 0.0 if start is None else max(0.0, time.monotonic() - start)
        logger.warning(
            "Self-benchmark reached the %ds soft timeout after %.2fs; "
            "benchmark_id=%d is complete, stopping with %d/%d measured points "
            "and continuing engine startup",
            self._bench_config.timeout,
            elapsed,
            point.benchmark_id,
            len(self._bench_results),
            self._bench_expected_points,
        )

    def _bench_transition_to_timeout_done(self) -> bool:
        if not getattr(self, "_bench_stop_requested", False):
            return False
        self._bench_drain_pending = False
        self._bench_phase = _BenchPhase.DONE
        return True

    def _bench_stop_at_timeout_boundary(self, point_type: str) -> bool:
        """Coordinate the soft-timeout decision before starting another point."""
        if getattr(self, "_bench_stop_requested", False):
            return self._bench_transition_to_timeout_done()
        results = getattr(self, "_bench_results", [])
        skipped_points = getattr(self, "_bench_skipped_points", [])
        if not results and not skipped_points:
            return False
        if len(results) == self._bench_expected_points:
            return False
        if not self._bench_grid or self._bench_grid[0].point_type != point_type:
            return False

        next_benchmark_id = self._bench_grid[0].benchmark_id
        stop_requested = self._bench_soft_timeout_elapsed()
        if self._bench_synchronizer is not None:
            stop_requested = self._bench_synchronizer.synchronize_boundary(
                next_benchmark_id,
                stop_requested,
                stop_deadline_monotonic=self._bench_deadline_monotonic,
            )
        if not stop_requested:
            return False

        if results:
            last_point = results[-1].point
        else:
            last_point = skipped_points[-1].point
        self._bench_request_timeout_stop(last_point)
        return self._bench_transition_to_timeout_done()

    def _bench_finish_timing(self) -> None:
        if getattr(self, "_bench_elapsed_seconds", None) is not None:
            return
        self._bench_start_timing()
        start = self._bench_start_monotonic
        assert start is not None
        self._bench_elapsed_seconds = max(0.0, time.monotonic() - start)
        self._bench_completed_at = _utc_now_rfc3339()

    def _bench_step(self) -> SchedulerOutput | None:
        """Advance the benchmark state machine.

        Returns a custom ``SchedulerOutput`` for fake-decode points, or
        ``None`` when normal scheduling should handle the current step
        (prefill / warmup / cleanup cycles).
        """
        self._bench_start_timing()
        self._bench_build_grid()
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
                self._bench_gpu_peer_invalid(
                    self._bench_synchronizer.synchronize_cleanup(self._bench_gpu_own_invalid_reason())
                )
            self._bench_finish_timing()
            self._bench_deactivate()
            self._bench_write_results()
            logger.info("Benchmark complete")
        return None

    def _bench_step_warmup(self) -> SchedulerOutput | None:
        if not self._bench_active_req_ids:
            iters = self._bench_config.warmup_iterations
            if iters > 0:
                self._bench_begin_warmup("global", {"prompt_lengths": [256], "max_tokens": iters})
                injected = self._bench_inject_prefill(prompt_lens=[256], max_tokens=iters)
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
        self._bench_current_fpms.clear()
        mode = self._bench_config.mode
        if mode in ("prefill", "agg"):
            self._bench_phase = _BenchPhase.PREFILL_SWEEP
            logger.info("Benchmark: entering PREFILL_SWEEP")
        else:
            self._bench_phase = _BenchPhase.DECODE_SWEEP
            logger.info("Benchmark: entering DECODE_SWEEP")

    def _bench_drain_if_pending(self) -> bool:
        """If a drain cycle is pending, discard stale FPMs and return True."""
        if not self._bench_drain_pending:
            return False
        self._bench_drain_pending = False
        self._bench_current_fpms.clear()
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
        short of the need are injected (a slot with no past KV is never
        seeded: vLLM rejects an empty prompt); when no slot needs seeding no
        staging request is injected at all. The point is parked in
        ``_bench_realseed_ready``; the next scheduler pass continues with the
        warm and measured shots.

        The provenance stamp is applied here, before the first possible skip,
        so every row of this point -- measured or skipped for any reason --
        reports ``real_prefix``.
        """
        if PREFILL_REAL_SEED_REASON not in point.sample_reasons:
            point = replace(
                point,
                sample_reasons=[*point.sample_reasons, PREFILL_REAL_SEED_REASON],
            )
        chain = self._bench_realseed_chain(point.batch_size)
        needs = [self._bench_seed_prompt_len(kv) if kv > 0 else 0 for kv in kv_read_lengths]
        slots = [
            slot
            for slot, (need, depth) in enumerate(zip(needs, chain["depth"], strict=True))
            if need > 0 and need > depth
        ]
        self._bench_realseed_staged = bool(slots)
        if slots:
            self._bench_current_point = None
            self._bench_current_fpms = []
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
                self._bench_skip_point(point, "real_seed_injection_failed")
                logger.warning(
                    "Skipping benchmark prefill point after real-seed staging injection failed: %s",
                    point,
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
        miss the point is re-staged once (the depth registry lives in
        scheduler memory while the blocks live in vLLM's LRU prefix cache,
        so an evicted chain is healed by recomputing it) and skipped only on
        a second miss. Returns True when a shot was issued (or the point was
        skipped) and the caller must not start a new point.
        """
        pending = getattr(self, "_bench_realseed_ready", None)
        if pending is None:
            return False
        point, kv_read_lengths, new_token_lengths = pending
        # The caller waits for the previous preparation requests to drain.
        # Completion alone does not prove a cache hit or exact shape warming.
        self._bench_finish_warmup()
        chain = self._bench_realseed_chain(point.batch_size)
        # Reproduce the proof tokens after the cached prefix too: either the
        # legacy EAGLE block or the tokens covered by lookahead hashes. Only
        # the remaining tail differs between the warm and measured shots.
        seed_lens = [self._bench_seed_prompt_len(kv) if kv > 0 else 0 for kv in kv_read_lengths]
        for slot, seed_len in enumerate(seed_lens):
            if chain["depth"][slot] < seed_len:
                chain["depth"][slot] = seed_len
        prompt_lens = [
            new_tokens + kv_read_tokens
            for new_tokens, kv_read_tokens in zip(new_token_lengths, kv_read_lengths, strict=True)
        ]

        point_key = self._bench_point_content_key(point)

        def prompts(tail_tag: str) -> list[list[int]]:
            # Eager warmup must not leave the measured tail in the prefix
            # cache: only the intentionally shared seed prefix may hit.
            if EAGER_WARMUP_REASON in point.sample_reasons:
                tail_tag = f"{tail_tag}_eager_warmup"
            out: list[list[int]] = []
            for slot, (prompt_len, seed_len) in enumerate(zip(prompt_lens, seed_lens, strict=True)):
                prefix = list(self._bench_synthetic_token_ids(chain["salts"][slot], seed_len)) if seed_len > 0 else []
                tail = list(
                    self._bench_synthetic_token_ids(
                        f"point:{point_key}:{tail_tag}:slot{slot}",
                        prompt_len - len(prefix),
                    )
                )
                out.append(prefix + tail)
            return out

        # Stable prompt content must not turn a zero-KV slot into a prefix
        # hit when aligned points repeat or content is all zeros. Isolate each
        # warm/measured request; only positive-KV slots reuse the seeded chain.
        cache_salts = [
            chain["salts"][slot] if kv > 0 else f"__bench_{self._bench_seq + slot}"
            for slot, kv in enumerate(kv_read_lengths)
        ]
        if getattr(self, "_bench_realseed_stage", "warm") == "warm":
            self._bench_current_point = None
            self._bench_current_fpms = []
            self._bench_begin_warmup(
                "real_prefix_shape",
                {"point": asdict(point), "prompt_lengths": prompt_lens},
            )
            injected = self._bench_inject_prefill(
                prompt_lens=prompt_lens,
                max_tokens=1,
                cache_salts=cache_salts,
                prompt_token_ids_list=prompts("rswarm"),
            )
            if injected != point.batch_size:
                self._bench_finish_warmup("real_seed_warm_injection_failed")
                self._bench_realseed_ready = None
                self._bench_realseed_retried = False
                self._bench_skip_point(point, "real_seed_warm_injection_failed")
                logger.warning(
                    "Skipping benchmark prefill point after real-seed warm injection failed: %s",
                    point,
                )
                return True
            self._bench_realseed_stage = "measure"
            return True
        self._bench_realseed_ready = None
        self._bench_realseed_stage = "warm"
        self._bench_current_fpms = []
        self._bench_current_point = point
        self._bench_expected_fpms = 1
        self._bench_extra_steps_left = 0
        # No new_step_starts() here: the seeded blocks were produced by the
        # staging/warm requests, whose forward passes completed before this
        # pass, so vLLM's same-step hit guard does not apply (the fake-prefix
        # path needs it because its blocks have no producer).
        injected = self._bench_inject_prefill(
            prompt_lens=prompt_lens,
            max_tokens=1,
            cache_salts=cache_salts,
            expected_kv_read_tokens=list(kv_read_lengths),
            prompt_token_ids_list=prompts("rsm"),
        )
        if injected != point.batch_size:
            self._bench_current_point = None
            if not getattr(self, "_bench_realseed_retried", False):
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
            self._bench_skip_point(point, "real_seed_cache_validation_failed")
            logger.warning(
                "Skipping benchmark prefill point after real-seed cache validation failed twice: %s",
                point,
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
                self._bench_current_point is not None
                and not self._bench_current_fpms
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

        # A parked real-seed point finishes its remaining shots before any
        # stop decision: it is already half measured and must land as a
        # result or a skipped row, never vanish.
        if self._bench_realseed_pending_step():
            return None
        if self._bench_stop_at_timeout_boundary("prefill"):
            return None

        next_point = self._bench_pop_next("prefill")
        if next_point is None:
            if self._bench_config.mode == "agg":
                self._bench_phase = _BenchPhase.DECODE_SWEEP
                logger.info("Benchmark: entering DECODE_SWEEP")
            else:
                self._bench_phase = _BenchPhase.DONE
            return None
        point = next_point

        self._bench_current_fpms = []
        self._bench_prompt_evidence = None
        new_token_lengths = self._bench_prefill_new_token_lengths(
            point.total_prefill_tokens, point.batch_size, point.partition, point.rows
        )
        kv_read_lengths = self._bench_prefill_kv_read_lengths(
            point.total_kv_read_tokens, point.batch_size, point.partition, point.rows
        )
        if point.total_kv_read_tokens > 0 and self._bench_realseed_on():
            self._bench_realseed_retried = False
            self._bench_realseed_stage_point(point, kv_read_lengths, new_token_lengths)
            return None
        if point.total_kv_read_tokens > 0:
            point = replace(
                point,
                sample_reasons=[*point.sample_reasons, PREFILL_FAKE_PREFIX_REASON],
            )
            cache_salts = [f"__bench_kv_seed_{self._bench_seq}_{index}" for index in range(point.batch_size)]
            point_key = self._bench_point_content_key(point)
            content_salts = [f"point:{point_key}:fake_prefix:slot{index}" for index in range(point.batch_size)]
            if not self._bench_cache_fake_prefixes(
                prefix_lengths=[self._bench_seed_prompt_len(kv_read_tokens) for kv_read_tokens in kv_read_lengths],
                cache_salts=cache_salts,
                content_salts=content_salts,
            ):
                self._bench_skip_point(point, "fake_prefix_cache_allocation_failed")
                logger.warning(
                    "Skipping benchmark prefill point after fake prefix-cache allocation failed: %s",
                    point,
                )
                return None

            # vLLM blocks same-step prefix hits until the producer's forward
            # pass completes. Synthetic blocks have no producer, so advance
            # only the cache manager's step guard before validating the hit.
            self.kv_cache_manager.new_step_starts()

            self._bench_current_point = point
            self._bench_expected_fpms = 1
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
                self._bench_current_point = None
                self._bench_skip_point(point, "fake_prefix_cache_validation_failed")
                logger.warning(
                    "Skipping benchmark prefill point after fake prefix-cache validation failed: %s",
                    point,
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
        self._bench_expected_fpms = 1
        self._bench_extra_steps_left = 0
        injected = self._bench_inject_prefill(
            prompt_lens=new_token_lengths,
            max_tokens=1,
        )
        if injected != point.batch_size:
            self._bench_current_point = None
            self._bench_skip_point(point, "prefill_injection_failed")
            return None
        self._bench_sync_pending = True
        logger.info(
            "Benchmark prefill: total_tokens=%d total_kv_reads=0 batch_size=%d",
            point.total_prefill_tokens,
            point.batch_size,
        )
        return None

    # ------------------------------------------------------------------
    # KVWARM -- real-content KV warmup (design: FIX_DESIGN_DECODE_SWEEP.md #4.5)
    # Mechanism: one fleet of mutually distinct real-text chains per decode
    # batch rung (ShareGPT even-half pool, built through chunked prefill and
    # then parked resident); each measurement point (B, kv) injects shadow
    # requests that borrow the chains' block tables 1:1 (read-only, zero
    # allocation, no manager registration) and runs the original two-step
    # measurement. Chains live in their own registry (_kvwarm_chain_ids),
    # with zero interference with existing benchmark bookkeeping.
    # ------------------------------------------------------------------

    _KVWARM_DEFAULT_DATASET_URL = (
        "https://huggingface.co/datasets/anon8231489123/"
        "ShareGPT_Vicuna_unfiltered/resolve/main/"
        "ShareGPT_V3_unfiltered_cleaned_split.json"
    )
    # Pinned digest of the default dataset. A custom DYN_BENCH_KV_WARMUP_DATASET
    # supplies its own expectation via DYN_BENCH_KV_WARMUP_SHA256.
    _KVWARM_DEFAULT_DATASET_SHA256 = "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4"
    # Socket-level timeout: a stalled endpoint must fail the download (and
    # with it the warm-up) instead of blocking the scheduler indefinitely.
    _KVWARM_DOWNLOAD_TIMEOUT_S = 60
    _kvwarm_native: bool = False
    # Only the current fleet resumed from a ready native stage has this guarantee.
    _kvwarm_native_active: bool = False
    _kvwarm_stage_point: BenchmarkPoint | None = None
    _kvwarm_native_resume_ids: set[str] | None = None
    _kvwarm_stage_t0: float | None
    _kvwarm_stage_batch: int | None
    # Stage depth by ``_kvwarm_plan_key``: a batch rung, or one native execution.
    _kvwarm_plan: dict
    # Local outcome ``(batch, ok, detail)`` of the active stage once this
    # rank's build has closed, held until the group's round says every rank
    # is done (``_kvwarm_stage_round``).
    _kvwarm_stage_local: tuple[int | None, bool, dict] | None = None
    # Rounds this rank has run; carried in every round so a rank that fell
    # out of lockstep is detected instead of waited for.
    _kvwarm_round_seq: int = 0
    # Real-KV prefill seeding state: per-batch-size seed chains, the parked
    # point with its per-request KV and new-token lengths, which shot
    # ("warm" | "measure") comes next, and whether this point staged.
    _bench_rsc: dict[int, dict] | None = None
    _bench_realseed_ready: tuple[BenchmarkPoint, list[int], list[int]] | None = None
    _bench_realseed_stage: str = "warm"
    _bench_realseed_staged: bool = False
    _bench_realseed_retried: bool = False

    def _kvwarm_flag_on(self) -> bool:
        """KV warm-up master switch (``DYN_BENCH_KV_WARMUP``, default on)."""
        return os.environ.get("DYN_BENCH_KV_WARMUP", "on").lower() not in (
            "off",
            "0",
            "false",
        )

    def _kvwarm_giant_threshold(self) -> int:
        """Total-KV threshold above which a fake-injected point is measured with
        repeated steady steps; real-KV points always repeat."""
        return int(os.environ.get("DYN_BENCH_GIANT_KV_THRESHOLD", "1000000"))

    def _kvwarm_giant_repeats(self) -> int:
        """Steady-step repeat count for median protection: every real-KV
        decode point and every fake-injected point above the giant threshold."""
        return max(1, int(os.environ.get("DYN_BENCH_GIANT_KV_REPEATS", "3")))

    def _kvwarm_meta_init(self) -> dict:
        """Create (once) and return the KVWARM metadata block for results."""
        meta = getattr(self, "_kvwarm_meta", None)
        if meta is None:
            meta = {
                "enabled": self._kvwarm_flag_on(),
                "warm_eligible": None,
                "skip_reason": None,
                "dataset": None,
                "stages": [],
                "points_real_kv": 0,
                "points_fake_fallback": 0,
                "points_gate_skipped": 0,
                "giant_kv_threshold": self._kvwarm_giant_threshold(),
                "giant_kv_repeats": self._kvwarm_giant_repeats(),
            }
            self._kvwarm_meta = meta
        return meta

    def _kvwarm_state_layer_groups(self) -> list[str]:
        """Recurrent groups, whose exact state no shared chain can provide.

        Native exact-context warm-up admits them: each point computes its own
        state. The shared-chain path still needs random-state mode (private
        synthetic slots) or live-state mode (the chain's deeper live state).
        """
        manager = getattr(self, "kv_cache_manager", None)
        config = getattr(manager, "kv_cache_config", None)
        groups = getattr(config, "kv_cache_groups", None) or []
        names = []
        for group in groups:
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

    def _kvwarm_seed_regime(self, point) -> str:
        """Row-level KV seed provenance for artifact consumers.

        ``real_kv`` / ``fake_fallback`` come from the injection stamp;
        ``legacy`` means the warm-up was switched off; ``skip:<reason>`` means
        the gate rejected the configuration; ``unstamped`` is a decode point
        that never reached injection (e.g. skipped before it). Prefill points
        that read past KV are ``real_prefix`` (real-seed, see
        ``_bench_realseed_on``) or ``fake_prefix`` (synthetic, never-computed
        prefix blocks); prefill points without past KV, or skipped before the
        path was chosen, are ``not_applicable``.
        """
        reasons = list(getattr(point, "sample_reasons", None) or [])
        if getattr(point, "point_type", None) != "decode":
            if PREFILL_REAL_SEED_REASON in reasons:
                return "real_prefix"
            if PREFILL_FAKE_PREFIX_REASON in reasons:
                return "fake_prefix"
            return "not_applicable"
        if "kvwarm_real_kv" in reasons:
            return "real_attention_kv_random_kda" if self._bench_random_kda else "real_kv"
        if "kvwarm_fake_fallback" in reasons:
            return "fake_attention_kv_random_kda" if self._bench_random_kda else "fake_fallback"
        if not self._kvwarm_flag_on():
            return "legacy"
        meta = getattr(self, "_kvwarm_meta", None) or {}
        if meta.get("warm_eligible") is False:
            return f"skip:{meta.get('skip_reason')}"
        return "unstamped"

    def _kvwarm_release_heavy_state(self) -> None:
        """Drop benchmark-only host state before the scheduler resumes serving.

        The seeding texts, tokenizer, per-chain token caches and the real-text
        prompt pool can hold hundreds of MB; none of it is needed once the
        sweep is over (success or abort).
        """
        if getattr(self, "_kvwarm_chain_ids", None):
            self._kvwarm_shed_chains()
        for attr in (
            "_kvwarm_texts",
            "_kvwarm_tok",
            "_kvwarm_token_cache",
            "_kvwarm_chain_prompts",
            "_bench_prefill_pool",
        ):
            if hasattr(self, attr):
                setattr(self, attr, None)

    def _kvwarm_warm_eligible(self) -> bool:
        """Select native exact-context or shared-prefix attention-KV warm-up.

        Random-state mode also admits hybrid MoE without EP: its attention
        prefixes are real, while recurrent states remain private and synthetic.
        Native warm-up instead prefills and continues each point's own requests
        for models with experts or recurrent-state layers whose layout
        qualifies (``_kvwarm_native_layout``); this needs neither expert
        parallelism nor prefix caching.

        The verdict travels in the capacity envelope (see
        ``_bench_make_local_capacity``), so every host-local input the stage
        builds depend on -- dataset, tokenizer, content depth -- is proven
        here, before negotiation, rather than discovered mid-sweep on one
        rank."""
        cached = getattr(self, "_kvwarm_eligible_cache", None)
        if cached is not None:
            return cached
        meta = self._kvwarm_meta_init()
        eligible = False
        reason = None
        if not self._kvwarm_flag_on():
            reason = "flag_off"
        else:
            # Lightweight test schedulers may not carry vllm_config at all;
            # treat that as "cannot prove eligibility" rather than crashing.
            vllm_config = getattr(self, "vllm_config", None)
            model = getattr(vllm_config, "model_config", None)
            hf = getattr(model, "hf_config", None)
            hf_text = getattr(model, "hf_text_config", hf)
            has_experts = any(
                bool(getattr(cfg, key, 0))
                for cfg in (hf, hf_text)
                if cfg is not None
                for key in (
                    "num_local_experts",
                    "num_experts",
                    "n_routed_experts",
                    "moe_num_experts",
                )
            )
            prefix_on = bool(
                getattr(
                    getattr(self, "cache_config", None),
                    "enable_prefix_caching",
                    False,
                )
            )
            # Native for MoE with or without EP, or recurrent-state layers; dense
            # attention-only stays synthetic. TP-only MoE with a qualifying layout
            # stays native, not balanced by construction: Inkling's convolution cache
            # is a SlidingWindowSpec that the layout cannot tell apart from other
            # finite windows, and must stay exact.
            self._kvwarm_native = self._kvwarm_native_layout() and (
                has_experts or bool(self._kvwarm_state_layer_groups())
            )
            if self._kvwarm_native:
                if self._bench_hybrid_live_state:
                    logger.info(
                        "KVWARM: native exact-context warm-up computes the "
                        "recurrent state; --benchmark-hybrid-live-state is unused"
                    )
                reason = self._kvwarm_probe_content()
                eligible = reason is None
                meta["initialization_strategy"] = "native_exact_context"
            elif not has_experts:
                reason = "dense_model_content_insensitive"
            elif not prefix_on:
                # The batch rungs rely on prefix-cache generational extension
                # to deepen incrementally; with prefix cache off a full chain
                # rebuild is prohibitively expensive -- prefer skipping.
                reason = "prefix_caching_disabled"
            elif self._kvwarm_state_layer_groups() and not self._bench_random_kda and not self._bench_hybrid_live_state:
                reason = "hybrid_state_layers_unsupported"
            elif self._bench_random_kda and not self._kvwarm_random_state_resolved():
                reason = "random_state_manager_unresolved"
            else:
                # TP balances each expert across ranks, but activation and
                # routing still depend on content. Pure-TP MoE needs the same
                # real-KV preparation as EP before timing decode forwards.
                reason = self._kvwarm_probe_content()
                eligible = reason is None
        meta["warm_eligible"] = eligible
        meta["skip_reason"] = reason
        self._kvwarm_eligible_cache = eligible
        if not eligible:
            logger.info("KVWARM: warm-up skipped (%s)", reason)
        return eligible

    def _kvwarm_probe_content(self) -> str | None:
        """Prove the host-local inputs of the warm-up; return the skip reason
        or None when every stage can be built.

        Resolves (downloading and verifying on first use) and parses the
        seeding dataset, builds the tokenizer, then counts tokens until the
        pool is shown to hold one chain at the depth cap. A chain draws each
        conversation at most once (``_kvwarm_chain_token_ids``), so the pool
        must hold at least the deepest chain any stage may ask for; the
        count stops as soon as that bound is reached, so the probe costs at
        most one chain's worth of tokenization. The texts and tokenizer stay
        cached for the stage builds (``_kvwarm_release_heavy_state`` drops
        them afterwards).
        """
        t0 = time.monotonic()
        try:
            texts = self._kvwarm_load_texts()
        except Exception as exc:
            return f"dataset_unavailable: {exc}"
        if not texts:
            return "dataset_empty"
        try:
            tokenizer = self._kvwarm_tokenizer()
        except Exception as exc:
            return f"tokenizer_unavailable: {exc}"
        need = self._kvwarm_depth_cap()
        have = 0
        probed = 0
        for text in texts:
            if have >= need:
                break
            have += len(tokenizer.encode(text, add_special_tokens=False))
            probed += 1
        if have < need:
            return f"content_too_shallow: {have} tokens < {need}"
        logger.info(
            "KVWARM: content probe ok: %d conversations; the first %d hold %d "
            "tokens against a %d-token chain cap (%.1fs)",
            len(texts),
            probed,
            have,
            need,
            time.monotonic() - t0,
        )
        return None

    def _kvwarm_depth_cap(self) -> int:
        """Deepest chain any stage may build. A chain whose prompt reaches
        ``max_model_len - 1`` is reclaimed by the length stop right at its
        prefill completion step (that step already carries the first sampled
        token), so the cap keeps drift headroom below the model length. The
        negotiated length applies once it exists; before negotiation the
        local length stands in, an upper bound of the group's."""
        return self._bench_capacity_limit("max_model_len") - (3 if self._kvwarm_native else 4)

    # ------- Dataset: three-tier resolution + even-half pool + lazy tokenize -------

    def _kvwarm_resolve_dataset(self) -> str:
        """Return a local dataset path, downloading and verifying on first use."""
        spec = os.environ.get("DYN_BENCH_KV_WARMUP_DATASET", self._KVWARM_DEFAULT_DATASET_URL)
        if not spec.startswith(("http://", "https://")):
            if not os.path.exists(spec):
                raise RuntimeError(f"KVWARM dataset path does not exist: {spec}")
            return spec
        cache_root = os.environ.get("DYN_BENCH_KV_WARMUP_CACHE_DIR") or (
            os.path.join(os.environ["HF_HOME"], os.pardir, "fpm_datasets")
            if os.environ.get("HF_HOME")
            else "/tmp/fpm_datasets"
        )
        cache_root = os.path.abspath(cache_root)
        os.makedirs(cache_root, exist_ok=True)
        name = os.path.basename(spec.split("?")[0]) or "kvwarm_dataset.json"
        cached = os.path.join(cache_root, name)
        expected_sha = os.environ.get("DYN_BENCH_KV_WARMUP_SHA256") or (
            self._KVWARM_DEFAULT_DATASET_SHA256 if spec == self._KVWARM_DEFAULT_DATASET_URL else None
        )
        if os.path.exists(cached):
            digest = self._kvwarm_sha256(cached)
            if expected_sha and digest != expected_sha:
                raise RuntimeError(f"KVWARM dataset cache sha mismatch: {digest} != {expected_sha}")
            return cached
        import urllib.request

        logger.info("KVWARM: downloading dataset %s -> %s", spec, cached)
        # Per-process temp name: same-host ranks may download concurrently;
        # the final os.replace is atomic and both produce identical bytes.
        tmp = f"{cached}.{os.getpid()}.part"
        with urllib.request.urlopen(spec, timeout=self._KVWARM_DOWNLOAD_TIMEOUT_S) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out)
        digest = self._kvwarm_sha256(tmp)
        if expected_sha and digest != expected_sha:
            os.unlink(tmp)
            raise RuntimeError(f"KVWARM dataset download sha mismatch: {digest} != {expected_sha}")
        os.replace(tmp, cached)
        logger.info("KVWARM: dataset cached (sha256=%s)", digest)
        return cached

    @staticmethod
    def _kvwarm_sha256(path: str) -> str:
        """Stream-hash ``path`` (sha256 hex digest)."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def _kvwarm_load_texts(self) -> list:
        """ShareGPT conversations -> texts; the even hash half feeds collection
        (the odd half is reserved for held-out evaluation). An empty result
        is a verdict for the gate (``dataset_empty``), not an error."""
        texts = getattr(self, "_kvwarm_texts", None)
        if texts is not None:
            return texts
        path = self._kvwarm_resolve_dataset()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        texts = []
        for item in data:
            convs = item.get("conversations") or []
            body = "\n".join(str(turn.get("value", "")) for turn in convs if turn.get("value"))
            if len(body) < 64:
                continue
            digest = hashlib.sha256(body.encode("utf-8", "ignore")).digest()
            if digest[0] % 2 == 0:  # even pool = collection; odd pool = eval
                texts.append(body)
        meta = self._kvwarm_meta_init()
        meta["dataset"] = {
            "path": path,
            "sha256": self._kvwarm_sha256(path),
            "collection_pool": "conversation_sha256_even",
            "conversations": len(texts),
        }
        self._kvwarm_texts = texts
        return texts

    def _kvwarm_tokenizer(self):
        """Lazily construct and cache the seeding-text tokenizer."""
        tok = getattr(self, "_kvwarm_tok", None)
        if tok is None:
            from transformers import AutoTokenizer

            model = self.vllm_config.model_config
            tok = AutoTokenizer.from_pretrained(
                model.tokenizer,
                trust_remote_code=bool(getattr(model, "trust_remote_code", False)),
            )
            self._kvwarm_tok = tok
        return tok

    def _kvwarm_chain_token_ids(self, chain_index: int, depth: int) -> list:
        """Deterministic chain assembly: seed = (content seed, dp_rank, chain);
        conversation-level shuffle and packing. Per-chain caches grow
        monotonically -- across generations a chain only extends, never
        recomputes (prefix-cache hits also require the chain prefix to be
        byte-stable)."""
        cache = getattr(self, "_kvwarm_token_cache", None)
        if cache is None:
            cache = {}
            self._kvwarm_token_cache = cache
        tokens, cursor, order = cache.get(chain_index, ([], 0, None))
        if order is None:
            texts = self._kvwarm_load_texts()
            seed = f"content-v1:{self._bench_content_seed}:{self._fpm_dp_rank}:{chain_index}"
            rng = random.Random(seed)
            order = list(range(len(texts)))
            rng.shuffle(order)
        if len(tokens) < depth:
            texts = self._kvwarm_load_texts()
            tok = self._kvwarm_tokenizer()
            while len(tokens) < depth and cursor < len(order):
                tokens.extend(tok.encode(texts[order[cursor]], add_special_tokens=False))
                cursor += 1
            if len(tokens) < depth:
                raise RuntimeError(f"KVWARM: dataset too small for chain depth {depth} (got {len(tokens)} tokens)")
        cache[chain_index] = (tokens, cursor, order)
        return tokens[:depth]

    # ------- Ladder plan: derived entirely from the grid + the pool -------

    @staticmethod
    def _kvwarm_order_decode_points(decode_pts: list) -> list:
        """Depth-descending reorder that leaves warmup replicas at the head.

        Warmup replicas (e.g. eager-shape warmups tagged ``eager_warmup`` by
        the grid builder) must execute before the first real point of their
        shape, so they are exempt from the reorder and keep their original
        relative order at the head of the decode segment.
        """
        pinned = [p for p in decode_pts if EAGER_WARMUP_REASON in (p.sample_reasons or [])]
        sortable = [p for p in decode_pts if EAGER_WARMUP_REASON not in (p.sample_reasons or [])]
        sortable.sort(key=lambda p: (-p.batch_size, -p.total_kv_read_tokens))
        return pinned + sortable

    def _kvwarm_prepare(self, mode: str) -> None:
        """Plan warm-up stages and reorder the decode grid for chain reuse."""
        if mode not in ("decode", "agg"):
            return
        if not self._kvwarm_flag_on():
            return
        meta = self._kvwarm_meta_init()
        if not self._kvwarm_warm_eligible():
            return
        negotiated = getattr(self, "_bench_negotiated_capacity", None)
        if negotiated is not None and not getattr(negotiated, "kvwarm_eligible", True):
            # A peer rank could not warm up (dataset, layout); the group
            # follows the least capable rank so every rank runs one plan.
            meta["warm_eligible"] = False
            meta["skip_reason"] = "peer_ineligible"
            self._kvwarm_eligible_cache = False
            logger.info("KVWARM: warm-up skipped (peer_ineligible)")
            return
        # Point reordering: the decode segment runs in (batch desc, kv desc)
        # order. Execution order is contractually decoupled from benchmark_id
        # order (see the grid-numbering comment), so reordering is legal.
        points = list(self._bench_grid)
        decode_pts = [p for p in points if p.point_type == "decode"]
        other_pts = [p for p in points if p.point_type != "decode"]
        decode_pts = self._kvwarm_order_decode_points(decode_pts)
        self._bench_grid = deque(other_pts + decode_pts)
        # Warmup depth per batch rung = max(ctx) of its deepest warmable point
        # + 1 + steady-write headroom, capped by pool feasibility. Every
        # real-KV point runs the repeat count of steady steps (see
        # ``_bench_step_decode``), so the headroom is the repeat count for
        # every point, giant or not: it must reserve the same span as
        # ``_kvwarm_point_need`` and the block check in
        # ``_kvwarm_register_shadow``, otherwise a covered point's shadow can
        # need one block more than its chain holds.
        if self._kvwarm_native:
            plan: dict = {}
            for point in decode_pts:
                contexts = self._bench_decode_context_lengths(point.total_kv_read_tokens, point.batch_size)
                injected = [max(1, context - 1) for context in contexts]
                required = self._kvwarm_native_required_blocks(injected)
                usable = self._bench_grid_usable_blocks(point.batch_size, reserve_watermark=True)
                depth = max(injected)
                plan[self._kvwarm_plan_key(point)] = (
                    depth if required <= usable and depth <= self._kvwarm_depth_cap() else 0
                )
                if required > usable:
                    meta.setdefault("capacity_fallbacks", []).append(
                        {
                            "benchmark_id": point.benchmark_id,
                            "batch": point.batch_size,
                            "total_kv_read_tokens": point.total_kv_read_tokens,
                            "depth": depth,
                            "required_blocks": required,
                            "usable_blocks": usable,
                        }
                    )
                    logger.warning(
                        "KVWARM: native point batch=%d kv=%d needs %d blocks, pool has %d; using fake-KV fallback",
                        point.batch_size,
                        point.total_kv_read_tokens,
                        required,
                        usable,
                    )
        else:
            repeats = self._kvwarm_giant_repeats()
            margin = 1 + repeats
            plan = {}
            rung_ctxs: dict = {}
            for p in decode_pts:
                ctxs = self._bench_decode_context_lengths(p.total_kv_read_tokens, p.batch_size)
                want = min(max(ctxs) + margin, self._kvwarm_depth_cap())
                plan[p.batch_size] = max(plan.get(p.batch_size, 0), want)
                rung_ctxs.setdefault(p.batch_size, set()).update(int(c) for c in ctxs)
            # Shadows own private tail blocks (the admission write plus the steady
            # headroom) on top of the shared chain prefix, drawn from the same pool
            # while the chains are parked. Reserve them per request and per KV
            # group; otherwise a rung whose chains fill the pool dies at injection
            # ("Cannot get N free blocks from the pool").
            # The pool figure is the group's negotiated one (the smallest rank's;
            # local before negotiation), like the depth cap: the plan decides
            # which rung every rank builds and which points it warms, and the
            # stage round (``_kvwarm_stage_round``) relies on every rank
            # agreeing on both.
            worst_case_tail = self._kvwarm_shadow_tail_blocks(repeats)
            for batch, depth in list(plan.items()):
                # Reserve the tails the rung's OWN points take (exact per-group arithmetic
                # at each measured context), bounded by the worst case; the worst case alone
                # (two blocks per group) over-reserves on hybrids.
                shadow_tail_blocks = min(
                    worst_case_tail,
                    max(
                        (
                            # the shadow is admitted at ctx - 1 with ``repeats`` steady
                            # steps (``_bench_step_decode`` / ``_kvwarm_inject_borrowed``);
                            # the recurrent read slot can cross a block boundary between
                            # ctx and ctx - 1, so reserve at the admission geometry
                            self._kvwarm_shadow_tail_blocks_for(max(1, ctx - 1), max(1, repeats))
                            for ctx in rung_ctxs.get(batch, ())
                        ),
                        default=worst_case_tail,
                    ),
                )
                usable = self._bench_grid_usable_blocks(batch, reserve_watermark=True)
                # Plan against a margin of the pool: the per-request footprint estimate is a
                # lower bound (block-boundary rounding, transient Mamba boundary blocks),
                # and a stage whose chains do not ALL fit loses its real coverage, so a
                # small margin buys full stages. Under attention-DP every rank must build
                # the same stages: leave more headroom (a per-rank stall would desynchronize
                # the ranks) -- 15% for DP>1, 5% otherwise.
                pool_margin = 0.85 if getattr(self, "_bench_dp_size", 1) > 1 else 0.95
                pool = int(usable * pool_margin)
                while depth > 8 and (
                    (
                        self._bench_blocks_per_req(depth, apply_admission_cap=True, resident_chain=True)
                        + shadow_tail_blocks
                    )
                    * batch
                    > pool
                ):
                    depth -= 1
                required = (
                    self._bench_blocks_per_req(depth, apply_admission_cap=True, resident_chain=True)
                    + shadow_tail_blocks
                ) * batch
                # The margin only steers the depth trim above; whether a stage is built at
                # all is decided against the full pool, as upstream does (a rung already at
                # the depth floor is not demoted by the margin).
                if required > usable:
                    # Reaching the depth floor does not prove the fleet fits.
                    # This also covers an initially short chain below the floor.
                    # Preserve the points with explicit fake-KV provenance, but
                    # do not build a stage that violates the warmup pool budget.
                    meta.setdefault("capacity_fallbacks", []).append(
                        {
                            "batch": batch,
                            "depth": depth,
                            "required_blocks": required,
                            "usable_blocks": usable,
                        }
                    )
                    logger.warning(
                        "KVWARM: batch=%d depth=%d needs %d blocks including "
                        "shadow reserves, pool has %d; using fake-KV fallback",
                        batch,
                        depth,
                        required,
                        usable,
                    )
                    depth = 0
                plan[batch] = depth
            # Slot budget: a stage parks ``batch`` chains on the worker and measures each of
            # its points by injecting ``batch`` shadow requests on top, so ``2 * batch``
            # request slots must exist (worker asserts "No free indices" otherwise). Rungs
            # above that fall back to fake injection (measured after the chains are
            # released). On models whose max_num_seqs is memory-capped (Mamba/KDA state
            # blocks) this bites at batch > max_num_seqs / 2.
            try:
                slots = int(self._bench_capacity_limit("max_num_running_reqs"))
            except (AttributeError, TypeError, ValueError):
                # capacity unknown (e.g. partially constructed scheduler): leave the plan alone
                slots = 0
            if slots > 0:
                for batch in [b for b in plan if 2 * b > slots]:
                    plan.pop(batch)
        self._kvwarm_plan = plan
        # Second reordering: all warmed points first, fake fallbacks last --
        # fake injection fills the whole pool and evicts the chains' cached
        # blocks; interleaved between generations it demotes incremental
        # deepening back to full rebuilds.
        warmed_pts = [p for p in decode_pts if self._kvwarm_plan_covers(p)]
        fake_pts = [p for p in decode_pts if not self._kvwarm_plan_covers(p)]
        if getattr(self, "_bench_dp_size", 1) > 1 and fake_pts:
            # Attention-DP: fake injection is not rank-consistent on the small per-rank
            # pools (TP1): points truncate or OOM on some ranks, get skipped, and the
            # group_prepare barrier times out (observed dep4: dozens of
            # measured_decode_context_mismatch skips then "timed out waiting for
            # attention-DP benchmark group_prepare"). Keep the grid real-KV only under
            # DP; renumber so published ids stay contiguous and 1-based. Explicit
            # manifest points carry the contract "measured or rejected with an error":
            # never drop them silently.
            explicit = [pt for pt in fake_pts if "explicit" in pt.sample_reasons]
            if explicit:
                coords = ", ".join(
                    f"(batch={pt.batch_size}, total_kv_read_tokens={pt.total_kv_read_tokens})" for pt in explicit
                )
                raise RuntimeError(
                    "KVWARM: attention-DP runs measure real-KV points only, and the "
                    f"warm-up plan cannot cover explicit decode point(s) {coords} "
                    "(rung depth trimmed by the per-rank pool / slot budget, or a "
                    "native point's footprint exceeds the per-rank pool); lower "
                    "the requested batch or context, or run without attention-DP"
                )
            logger.warning(
                "KVWARM: attention-DP (dp_size=%d): dropping %d fake-fallback decode points; grid is real-KV only",
                self._bench_dp_size,
                len(fake_pts),
            )
            fake_pts = []
            # Eager warm-up replicas are executed but their results are discarded
            # (``_bench_save_current_point``): count only real points, as
            # ``_bench_build_grid`` does; it assigns the final IDs afterwards.
            self._bench_expected_points = sum(
                EAGER_WARMUP_REASON not in pt.sample_reasons for pt in other_pts + warmed_pts
            )
            if not warmed_pts:
                # The filter emptied the decode phase (e.g. a per-rank slot budget
                # below two requests): the phase was generated, so
                # ``_bench_build_grid`` did not record it as missing. Record it here
                # so the artifact cannot report a complete, usable run with no decode
                # measurements.
                missing = getattr(self, "_bench_missing_phases", None)
                if missing is None:
                    missing = self._bench_missing_phases = []
                if "decode" not in missing:
                    missing.append("decode")
                logger.warning(
                    "KVWARM: attention-DP warm-up plan covers no decode point; decode phase recorded as missing"
                )
        self._bench_grid = deque(other_pts + warmed_pts + fake_pts)
        self._kvwarm_chain_ids: list = []
        self._kvwarm_chain_prompts: dict = {}
        self._kvwarm_borrowed_ids: set = set()
        self._kvwarm_stage_batch = None
        self._kvwarm_stage_point = None
        self._kvwarm_native_resume_ids = set()
        self._kvwarm_building = False
        self._kvwarm_stage_local = None
        self._kvwarm_round_seq = 0
        self._kvwarm_seq = 0
        logger.info(
            "KVWARM: prepared %d stage plans over %d decode points",
            len(plan),
            len(decode_pts),
        )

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
            config = getattr(getattr(self, "kv_cache_manager", None), "kv_cache_config", None)
            group = _kv_manager_group(manager, config)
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
        managers = getattr(
            getattr(getattr(self, "kv_cache_manager", None), "coordinator", None),
            "single_type_managers",
            (),
        )
        matched = sum(1 for m in managers if self._kvwarm_random_state_manager(m))
        return matched >= len(self._kvwarm_state_layer_groups())

    def _kvwarm_manager_specs(self, manager) -> list:
        config = getattr(getattr(self, "kv_cache_manager", None), "kv_cache_config", None)
        return _kv_manager_specs(manager, config)

    def _kvwarm_shadow_tail_blocks_for(self, ctx_len: int, headroom: int) -> int:
        """Private tail blocks one shadow at ``ctx_len`` takes across the KV-cache groups
        (the exact arithmetic of ``_kvwarm_register_shadow`` /
        ``_kvwarm_shadow_pool_shortfall``): the write positions ctx .. ctx+headroom
        minus the shared full prefix blocks; random-state groups their state-table span;
        admission-capped groups their whole (capped) table. The worst case
        (``_kvwarm_shadow_tail_blocks``) charges two blocks per group for any context;
        on a hybrid with many small groups that alone pushes the large rungs over the
        pool.
        """
        coordinator = getattr(getattr(self, "kv_cache_manager", None), "coordinator", None)
        managers = getattr(coordinator, "single_type_managers", ())
        if not managers:
            block_size = int(getattr(self.cache_config, "block_size", 16) or 16)
            return -(-(ctx_len + 1 + headroom) // block_size) - ctx_len // block_size
        need = 0
        for manager in managers:
            bs = int(getattr(manager, "block_size", getattr(self.cache_config, "block_size", 16)))
            if self._kvwarm_circular_table_manager(manager):
                # Fixed ring, whatever the mode.
                need += self._kvwarm_ring_blocks(manager)
                continue
            if self._kvwarm_random_state_manager(manager) or self._kvwarm_live_state_manager(manager):
                first, end = recurrent_shadow_range(ctx_len, headroom, bs)
                need += end - first
                continue
            need += -(-(ctx_len + 1 + headroom) // bs) - ctx_len // bs
        return need

    def _kvwarm_shadow_tail_blocks(self, repeats: int) -> int:
        """Bound private attention tails and recurrent-state write positions."""
        coordinator = getattr(getattr(self, "kv_cache_manager", None), "coordinator", None)
        managers = getattr(coordinator, "single_type_managers", ())
        headroom = max(2, int(repeats))
        if not managers:
            block_size = int(getattr(self.cache_config, "block_size", 16) or 16)
            return 1 + -(-headroom // block_size)
        return sum(
            1
            + -(
                -(
                    headroom
                    + int(
                        self._kvwarm_random_state_manager(manager)
                        or (
                            self._kvwarm_live_state_manager(manager)
                            and not self._kvwarm_circular_table_manager(manager)
                        )
                    )
                )
                // manager.block_size
            )
            for manager in managers
        )

    def _kvwarm_plan_key(self, point) -> int | tuple[int, int, int]:
        if self._kvwarm_native:
            return (
                point.benchmark_id,
                point.batch_size,
                self._bench_decode_steady_kv_tokens(point.batch_size, point.total_kv_read_tokens),
            )
        return point.batch_size

    def _kvwarm_native_required_blocks(self, context_lengths: list[int]) -> int:
        """Native fleet peak, including admission and repeated steady writes.

        Each align-mode state group adds one block per stage: a prefill that
        ends on a hash boundary inside a Mamba block registers its own partial
        tail in that group's manager, and the first decode's admission check
        then asks the group for one block more than it allocates. The
        coordinator sums the asks over groups.
        """
        repeats = min(
            self._kvwarm_giant_repeats(),
            max(
                1,
                self._bench_capacity_limit("max_model_len") - 2 - max(context_lengths),
            ),
        )
        align_headroom = sum(
            _kv_manager_mamba_cache_mode(manager) == "align"
            for manager in self.kv_cache_manager.coordinator.single_type_managers
        )
        return align_headroom + sum(
            self._bench_blocks_per_req(
                context + 1 + repeats + self.num_lookahead_tokens,
                apply_admission_cap=True,
            )
            for context in context_lengths
        )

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
        required = self._kvwarm_native_required_blocks(contexts)
        return max(0, required - resident - manager.block_pool.get_num_free_blocks())

    def _kvwarm_plan_covers(self, point) -> bool:
        """Plan-level coverage decision (independent of live chains): the shared
        source of truth for chain building and injection dispatch."""
        plan = getattr(self, "_kvwarm_plan", None)
        if not plan:
            return False
        depth = plan.get(self._kvwarm_plan_key(point), 0)
        if not depth:
            return False
        if self._kvwarm_native:
            return True
        ctxs = self._bench_decode_context_lengths(point.total_kv_read_tokens, point.batch_size)
        need = self._kvwarm_point_need()
        return max(max(1, c - 1) for c in ctxs) + need <= depth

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

        The soft timeout is read from the local clock, so two ranks can
        evaluate the same step on opposite sides of the deadline: one starts
        the next build while the other heads for the timeout boundary and
        waits there for a peer that is building, and the group aborts on the
        protocol timeout. The window is the ranks' skew on that one step;
        closing it takes a group decision before every build, which this
        code does not make."""
        if not getattr(self, "_kvwarm_plan", None):
            return False
        if self._bench_active_req_ids or self._bench_current_point is not None:
            return False
        if self._kvwarm_building:
            if self._bench_soft_timeout_elapsed() or getattr(self, "_bench_stop_requested", False):
                # Soft timeout mid-build: never finish this fleet. Close the
                # stage as failed so the group leaves the rung the same way.
                closed = self._kvwarm_stage_outcome(False, {"soft_timeout": True})
            else:
                closed = self._kvwarm_monitor_build()
            if self._bench_synchronizer is None:
                # dp=1: the build's steps, and the step that closes it, stay
                # idle steps for the real scheduler, as before.
                return closed
        if self._bench_synchronizer is not None and self._kvwarm_stage_round():
            return True
        grid = self._bench_grid
        nxt = grid[0] if grid and grid[0].point_type == "decode" else None
        if nxt is None:
            self._kvwarm_shed_chains()
            return self._bench_frees_pending()
        if self._bench_soft_timeout_elapsed() or getattr(self, "_bench_stop_requested", False):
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
            depths = [
                max(1, context - 1) for context in self._bench_decode_context_lengths(point.total_kv_read_tokens, batch)
            ]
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
            # attention-DP they are skipped, because fake injection is not
            # rank-consistent.
            logger.warning(
                "KVWARM: %d chain(s) of stage batch=%s vanished during the "
                "build; failing the stage, its points fall back to fake injection "
                "(skipped under attention-DP)",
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
            # first: a rank skipping one point on its own would fork the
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
        secs = time.monotonic() - getattr(self, "_kvwarm_stage_t0", time.monotonic())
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
        they take the fake-injection fallback; under attention-DP they are
        skipped, because fake injection is not rank-consistent."""
        meta = self._kvwarm_meta_init()
        if ok:
            meta["stages"].append({"batch": batch, **detail})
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
        meta["stages"].append({"batch": batch, "failed": True, **detail})
        logger.warning(
            "KVWARM: stage batch=%s failed (%s); its points fall back to fake injection (skipped under attention-DP)",
            batch,
            detail,
        )

    def _kvwarm_stage_shadow_shortfall(self, batch: int | None) -> int:
        """Free blocks the pool lacks for the shadows of the most demanding
        point this stage will serve, with its chains parked (0 when every
        point fits). Same per-point arithmetic as ``_kvwarm_inject_borrowed``
        (``_kvwarm_shadow_pool_shortfall``), with the full repeat count as
        headroom, so it bounds what injection will ask for."""
        headroom = self._kvwarm_giant_repeats()
        worst = 0
        for point in self._bench_grid:
            if point.point_type != "decode" or point.batch_size != batch or not self._kvwarm_plan_covers(point):
                continue
            ctxs = self._bench_decode_context_lengths(point.total_kv_read_tokens, point.batch_size)
            injected = [max(1, ctx - 1) for ctx in ctxs]
            worst = max(worst, self._kvwarm_shadow_pool_shortfall(injected, headroom))
        return worst

    def _kvwarm_shed_chains(self) -> None:
        """Retire every chain, parked or still building, and return its blocks.

        A parked chain is still RUNNING (only removed from ``self.running``);
        a building one sits in the waiting or running queue mid chunked
        prefill. The scheduler's abort path handles both, and blocks a step
        may still write stay behind the deferred-free fence (callers wait on
        ``_bench_frees_pending`` before drawing from the pool).
        """
        self._bench_finish_requests(list(getattr(self, "_kvwarm_chain_ids", [])))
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
        return 1 + self._kvwarm_giant_repeats()

    def _kvwarm_covers(self, point, injected_lengths) -> bool:
        """Whether the parked chains can serve every request of ``point``."""
        if not getattr(self, "_kvwarm_plan", None):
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
        (0 when they fit). Uses the per-context reserve of
        ``_kvwarm_shadow_tail_blocks_for`` so planning, this check and the
        allocation in ``_kvwarm_register_shadow`` agree."""
        manager = self.kv_cache_manager
        free_fn = getattr(manager.block_pool, "get_num_free_blocks", None)
        if not callable(free_fn):
            return 0
        need = sum(self._kvwarm_shadow_tail_blocks_for(ctx_len, headroom) for ctx_len in context_lengths)
        return max(0, need - int(free_fn()))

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
        headroom = max(1, int(getattr(self, "_bench_extra_steps_left", 1)))
        shortfall = self._kvwarm_shadow_pool_shortfall(context_lengths, headroom)
        if shortfall > 0:
            # Not enough free blocks for the private tails: register nothing
            # and hand back an empty step; the caller's injection-shortfall
            # path skips the point (explicit points still fail loudly there).
            # Under attention-DP the stage check (``_kvwarm_monitor_build``)
            # has already covered the rung, so this is the last line of
            # defence rather than the decision point.
            logger.warning(
                "KVWARM: pool short of %d block(s) for %d shadow tail(s); "
                "skipping point instead of over-referencing the chains",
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
        self._bench_record_prompt_evidence([request.prompt_token_ids for request in new_reqs_data])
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
        self._bench_record_prompt_evidence([self._kvwarm_chain_prompts[req_id] for req_id in req_ids])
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
        token arrays. Only this step's FPM is recorded.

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
        kvwarm_borrowed: set[str] = getattr(self, "_kvwarm_borrowed_ids", set())
        new_blocks: dict[str, Any] = {}
        try:
            for request in reqs:
                if request.request_id in kvwarm_borrowed:
                    # KVWARM shadow: blocks borrowed from a parked chain; depth headroom
                    # already covers the steady write -- zero allocation.
                    new_blocks[request.request_id] = None
                    continue
                blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    1,
                    num_lookahead_tokens=getattr(self, "num_lookahead_tokens", 0),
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
                (self.kv_cache_manager.take_new_block_ids() or None)
                if getattr(self, "needs_kv_cache_zeroing", False)
                else None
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
            if getattr(self, "_bench_extra_steps_left", 0) > 0 and not self._bench_point_result_timed_out():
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
                # admission-only FPM then fails shape validation and the point
                # is skipped through the normal group-synchronized save path.
                return None
            if (
                len(self._bench_current_fpms) < getattr(self, "_bench_expected_fpms", 1)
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

        context_lengths = self._bench_decode_context_lengths(point.total_kv_read_tokens, point.batch_size)
        # Steady-state measurement: admit the requests one token short so the
        # SECOND step -- a production-shaped decode step -- reads the point's
        # context. A request must keep at least one computed token, so ctx=1
        # entries are clamped; the point is then recorded at the coordinate
        # the steady step actually measures.
        injected_lengths = [max(1, ctx - 1) for ctx in context_lengths]
        self._bench_admission_kv_tokens = sum(injected_lengths)
        steady_kv_tokens = self._bench_admission_kv_tokens + point.batch_size
        if steady_kv_tokens != point.total_kv_read_tokens:
            point = replace(
                point,
                total_kv_read_tokens=steady_kv_tokens,
                sample_reasons=[*point.sample_reasons, "context_clamped"],
            )
        kvwarm_real = self._kvwarm_covers(point, injected_lengths)
        if (
            not kvwarm_real
            and self._kvwarm_flag_on()
            and getattr(self, "_bench_dp_size", 1) > 1
            and self._kvwarm_warm_eligible()
        ):
            # Attention-DP grids are real-KV only (``_kvwarm_prepare``); a point reaches
            # here without coverage only when its rung's stage failed afterwards (group
            # verdict, so every rank sees the same point). Fake injection is not
            # rank-consistent, so record a skip instead -- explicit points raise in the
            # skip path.
            logger.warning(
                "KVWARM: attention-DP point without real-KV coverage (stage failed): skipping %s",
                point,
            )
            self._bench_skip_point(point, "stage_failed_under_attention_dp")
            self._bench_current_point = None
            self._bench_extra_steps_left = 0
            return None
        if self._kvwarm_flag_on():
            meta = self._kvwarm_meta_init()
            stamp: str | None
            if kvwarm_real:
                meta["points_real_kv"] += 1
                stamp = "kvwarm_real_kv"
            elif meta.get("warm_eligible") is False:
                # The gate rejected the whole configuration, so every point uses
                # synthetic KV and none fell back: no real-KV attempt existed. The
                # row regime reads skip:<reason> (``_kvwarm_seed_regime``); the
                # reason says why, for example dense_model_content_insensitive
                # (synthetic KV is correct by construction) or dataset_empty.
                meta["points_gate_skipped"] += 1
                stamp = None
            else:
                meta["points_fake_fallback"] += 1
                stamp = "kvwarm_fake_fallback"
            if stamp is not None:
                point = replace(point, sample_reasons=[*point.sample_reasons, stamp])
        self._bench_current_point = point
        self._bench_current_fpms = []
        self._bench_prompt_evidence = None
        self._bench_extra_steps_left = 1
        self._bench_expected_fpms = 2
        if self._kvwarm_flag_on() and (kvwarm_real or point.total_kv_read_tokens >= self._kvwarm_giant_threshold()):
            # Warmed points allocate nothing at steady state, so extra steps
            # are nearly free: median protection covers all of them,
            # eliminating sporadic timer migration; fake points keep median
            # protection for giants only.
            # Giant-KV timing guard (HANDOVER #6.1): repeat the steady step
            # and take the median. A fake-injected giant that cannot fit the
            # extra steps at the pool boundary degrades to the legacy
            # two-step flow (warmed shadows allocate nothing, unaffected).
            repeats = self._kvwarm_giant_repeats()
            # Model-length cap: after step k, total = ctx+k <= max_model_len,
            # and runner bookkeeping writes through +1 (points at the cap
            # fall back to the legacy single steady step automatically).
            # Use the negotiated limit so every DP rank executes the same steps.
            max_ctx = max(injected_lengths) + 1
            repeats = min(
                repeats,
                max(1, self._bench_capacity_limit("max_model_len") - 1 - max_ctx),
            )
            if not kvwarm_real:
                multi = sum(
                    self._bench_blocks_per_req(max(c, 2) + repeats, apply_admission_cap=True) for c in injected_lengths
                )
                if multi > self._bench_usable_blocks(point.batch_size, reserve_watermark=True):
                    repeats = 1
            self._bench_extra_steps_left = repeats
            self._bench_expected_fpms = repeats + 1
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
        if output is None or output.total_num_scheduled_tokens != point.batch_size:
            logger.warning(
                "Skipping benchmark decode point after request injection produced %d of %d requests: %s",
                output.total_num_scheduled_tokens if output is not None else 0,
                point.batch_size,
                point,
            )
            self._bench_cleanup_requests()
            self._bench_skip_point(point, "decode_injection_failed")
            self._bench_current_point = None
            self._bench_extra_steps_left = 0
            return None
        self._bench_sync_pending = True
        return output

    def _bench_pop_next(self, point_type: str) -> BenchmarkPoint | None:
        while self._bench_grid:
            pt = self._bench_grid[0]
            if pt.point_type == point_type:
                point = self._bench_grid.popleft()
                if EAGER_WARMUP_REASON in point.sample_reasons:
                    self._bench_begin_warmup("eager_shape", asdict(point), eager=True)
                return point
            break
        return None

    def _bench_point_result_timed_out(self) -> bool:
        return self._bench_point_deadline > 0 and time.monotonic() >= self._bench_point_deadline

    def _bench_save_current_point(self) -> None:
        if self._bench_current_point is not None:
            point = self._bench_current_point
            local_fpms = list(self._bench_current_fpms)
            # The GPU times of the recorded samples, in sample order, when every one of them has its record.
            gpu_times = self._bench_gpu_take_sample_times(local_fpms)
            raw_fpms = deepcopy(local_fpms)
            reduction = "single_step"
            sample_indices = list(range(len(local_fpms)))
            expected_fpms = getattr(self, "_bench_expected_fpms", 1)
            if expected_fpms > 2 and len(local_fpms) >= 2:
                # Giant-KV median: several adjacent steady steps, counting however
                # many actually ran (later steady steps at pool-boundary
                # points may fail allocation and stop early; median_of
                # records what happened); coordinates come from the first
                # steady step; with only admission left, fall back to the
                # original path and let shape validation skip the point.
                steadies = local_fpms[1:expected_fpms]
                walls = sorted(float(f.get("wall_time", 0.0)) for f in steadies)
                chosen = dict(steadies[0])
                chosen["wall_time"] = walls[len(walls) // 2]
                if gpu_times is not None:
                    # The same reduction, applied to the GPU times of the same steady steps on their own:
                    # the two medians may come from different steps.
                    steady_gpu_times = sorted(gpu_times[1:expected_fpms])
                    chosen["gpu_time"] = steady_gpu_times[len(steady_gpu_times) // 2]
                chosen["kvwarm_giant_median_of"] = len(steadies)
                chosen["kvwarm_steady_sample"] = True
                local_fpms = [chosen]
                reduction = "adjacent_upper_median"
                sample_indices = list(range(1, 1 + len(steadies)))
            elif expected_fpms > 1 and len(local_fpms) >= expected_fpms:
                # Keep only the steady-state sample; the admission step is
                # scaffolding. A rank that reached the deadline with the
                # admission FPM alone sends it through collect_result
                # unchanged: the shape validator rejects it
                # (sum_decode_kv_tokens mismatch) and every rank skips the
                # point together -- no rank ever bypasses the barrier. Both
                # save paths mark the sample they keep as a recorded steady
                # step, which the giant off-by-batch correction requires.
                chosen = dict(local_fpms[-1])
                chosen["kvwarm_steady_sample"] = True
                local_fpms = [chosen]
                reduction = "last_step"
                sample_indices = [len(raw_fpms) - 1]
            if len(local_fpms) == 1:
                # A median combines several raw samples; its copied shape is
                # not the execution that supplied its wall time. Observations
                # stay attached only to their raw sample identities.
                local_fpms[0].pop("benchmark_sample", None)
                local_fpms[0]["benchmark_measurement"] = {
                    "schema_version": 1,
                    "point_key": self._bench_point_content_key(point),
                    "dp_rank": self._fpm_dp_rank,
                    "prompts": self._bench_prompt_evidence or {"status": "unavailable", "sha256": None, "requests": []},
                    "preparation": {
                        "grid_digest": self._bench_grid_digest,
                        "completed_points_before": len(self._bench_results),
                        "kv_seed_regime": self._kvwarm_seed_regime(point),
                        "warmup_records_before": len(self._bench_warmup_evidence)
                        if self._bench_warmup_evidence is not None
                        else None,
                    },
                    "expected_internal_samples": expected_fpms,
                    "raw_fpms": raw_fpms,
                    "estimate": {
                        "method": reduction,
                        "raw_sample_indices": sample_indices,
                    },
                }
            if self._bench_synchronizer is not None:
                group_result = self._bench_synchronizer.collect_result(
                    point,
                    local_fpms,
                    stop_deadline_monotonic=self._bench_deadline_monotonic,
                    gpu_timing_invalid=self._bench_gpu_own_invalid_reason(),
                )
                # One clock for all ranks: GPU timing that is invalid on one rank is invalid on every rank.
                self._bench_gpu_peer_invalid(getattr(group_result, "gpu_timing_invalid", None))
            else:
                group_result = _BenchmarkGroupResult(
                    rank_results=[{"dp_rank": self._fpm_dp_rank, "fpms": local_fpms}],
                    stop_requested=self._bench_soft_timeout_elapsed(),
                )
            rank_results = group_result.rank_results

            expected_ranks = list(range(self._bench_dp_size))
            actual_ranks = [result.get("dp_rank") for result in rank_results]
            if actual_ranks != expected_ranks:
                raise RuntimeError(
                    f"attention-DP benchmark result ranks do not match: expected={expected_ranks} actual={actual_ranks}"
                )

            wall_times: list[float] = []
            rank_gpu_times: list[float] = []
            validation_failure: tuple[int, str] | None = None
            measured_decode_totals: dict[int, int] = {}
            for result in rank_results:
                dp_rank = result["dp_rank"]
                fpms = result.get("fpms")
                if isinstance(fpms, list) and not fpms:
                    # The point deadline elapsed before this rank recorded a
                    # single FPM (the first pass at a fresh giant shape can
                    # outlast the deadline where a kernel JIT-compiles or the
                    # backend is simply slower than the validation platform).
                    # The deadline contract is a group-synchronized skip --
                    # the same funnel an admission-only shape mismatch takes
                    # -- not a sweep abort.
                    if validation_failure is None:
                        validation_failure = (dp_rank, "no_fpm_before_deadline")
                    continue
                if not isinstance(fpms, list) or len(fpms) != 1:
                    raise RuntimeError(
                        "each self-benchmark point must produce exactly one FPM: "
                        f"benchmark_id={point.benchmark_id} rank={dp_rank} "
                        f"count={len(fpms) if isinstance(fpms, list) else 'invalid'}"
                    )
                fpm = fpms[0]
                if fpm.get("counter_id") != point.benchmark_id:
                    raise RuntimeError(
                        "self-benchmark FPM counter mismatch: "
                        f"rank={dp_rank} benchmark_id={point.benchmark_id} "
                        f"counter_id={fpm.get('counter_id')}"
                    )
                if fpm.get("dp_rank") != dp_rank:
                    raise RuntimeError(
                        f"self-benchmark FPM rank mismatch: result_rank={dp_rank} fpm_rank={fpm.get('dp_rank')}"
                    )
                wall_times.append(float(fpm.get("wall_time", 0.0)))
                if fpm.get("gpu_time") is not None:
                    rank_gpu_times.append(float(fpm["gpu_time"]))
                reason = self._bench_fpm_validation_failure(point, fpm)
                if reason is not None and validation_failure is None:
                    validation_failure = (dp_rank, reason)
                if point.point_type == "decode":
                    measured_decode_totals[dp_rank] = int(
                        fpm.get("scheduled_requests", {}).get("sum_decode_kv_tokens", -1)
                    )
            if (
                point.point_type == "decode"
                and validation_failure is None
                and len(set(measured_decode_totals.values())) > 1
            ):
                # Giant fake-KV points may run one batch short of the plan; the
                # normalization below must move every rank to the SAME coordinate,
                # otherwise the rank artifacts disagree and the merge rejects them.
                odd = next(
                    r
                    for r, m in measured_decode_totals.items()
                    if m != measured_decode_totals[rank_results[0]["dp_rank"]]
                )
                validation_failure = (odd, "giant_measured_coordinate_mismatch")

            if EAGER_WARMUP_REASON in point.sample_reasons:
                self._bench_finish_eager_warmup(
                    point,
                    reason=validation_failure[1] if validation_failure else None,
                    validated=True,
                    failed_dp_rank=validation_failure[0] if validation_failure else None,
                )
                # Warmup replicas are best-effort scaffolding and must be
                # discarded BEFORE the shape-validation skip: recording one
                # as a skipped point would flip the published artifact to
                # unusable/invalid (both gates require skipped_points == 0)
                # even though every real measurement succeeded.
                if validation_failure is not None:
                    logger.warning(
                        "Discarding eager-shape warmup result with mismatched shape on ADP rank %d: point=%s reason=%s",
                        validation_failure[0],
                        point,
                        validation_failure[1],
                    )
                else:
                    logger.debug("Discarding eager-shape warmup result: %s", point)
                self._bench_current_point = None
                self._bench_current_fpms = []
                self._bench_point_deadline = 0.0
                if group_result.stop_requested:
                    self._bench_request_timeout_stop(point)
                return

            if validation_failure is not None:
                dp_rank, reason = validation_failure
                logger.warning(
                    "Skipping benchmark point after measured shape mismatch on ADP rank %d: point=%s reason=%s",
                    dp_rank,
                    point,
                    reason,
                )
                self._bench_skip_point(point, reason)
                self._bench_current_point = None
                self._bench_current_fpms = []
                self._bench_point_deadline = 0.0
                if group_result.stop_requested:
                    self._bench_request_timeout_stop(point)
                return

            if point.point_type == "decode":
                # Benign giant-KV fake off-by-batch (accepted by
                # _bench_fpm_validation_failure): the steady step measured one token per
                # request short of the declared coordinate. Record the point AT THE
                # MEASURED coordinate so the artifact stays self-consistent -- the
                # collector re-checks scheduled.sum_decode_kv_tokens ==
                # point.total_kv_read_tokens exactly and fails the whole cell otherwise.
                measured = set(measured_decode_totals.values())
                if len(measured) == 1:
                    m = measured.pop()
                    if m > 0 and m != point.total_kv_read_tokens:
                        point = replace(
                            point,
                            total_kv_read_tokens=m,
                            sample_reasons=[
                                *point.sample_reasons,
                                "giant_fake_off_by_batch",
                            ],
                        )
                        # Every rank keyed its measurement evidence at the
                        # declared coordinate before the exchange; the merge
                        # requires point_key to name the recorded point.
                        point_key = self._bench_point_content_key(point)
                        for fpm in local_fpms + [fpm for result in rank_results for fpm in result["fpms"]]:
                            measurement = fpm.get("benchmark_measurement")
                            if isinstance(measurement, dict):
                                measurement["point_key"] = point_key
            self._bench_results.append(
                BenchmarkPointResult(
                    point=point,
                    fpms=local_fpms,
                )
            )
            group = {
                "benchmark_id": point.benchmark_id,
                "point": asdict(point),
                "expected_dp_ranks": expected_ranks,
                "complete": True,
                "wall_time": max(wall_times, default=0.0),
                "rank_results": rank_results,
            }
            if rank_gpu_times and len(rank_gpu_times) == len(rank_results):
                # The slowest rank, as for the wall time.
                group["gpu_time"] = max(rank_gpu_times)
            elif self._bench_gpu is not None and self._bench_gpu.valid:
                # A measured point without a GPU time on every rank: the run cannot end as GPU-timed.
                self._bench_gpu.invalidate(f"point_without_gpu_time:benchmark_id={point.benchmark_id}")
            self._bench_iteration_groups.append(group)
            if group_result.stop_requested and len(self._bench_results) < self._bench_expected_points:
                self._bench_request_timeout_stop(point)
        self._bench_current_point = None
        self._bench_current_fpms = []
        self._bench_point_deadline = 0.0

    def _bench_fpm_validation_failure(self, point: BenchmarkPoint, fpm: dict) -> str | None:
        scheduled = fpm.get("scheduled_requests", {})
        batch_size_key = "num_prefill_requests" if point.point_type == "prefill" else "num_decode_requests"
        if scheduled.get(batch_size_key) != point.batch_size:
            return "measured_batch_size_mismatch"
        if point.point_type == "prefill":
            if scheduled.get("sum_prefill_tokens") != point.total_prefill_tokens:
                return "measured_prefill_tokens_mismatch"
            if scheduled.get("sum_prefill_kv_tokens") != point.total_kv_read_tokens:
                return "measured_kv_read_mismatch"
        elif scheduled.get("sum_decode_kv_tokens") != point.total_kv_read_tokens:
            # Giant-KV fake points: the repeated-steady-step fake path measures exactly
            # one token per request short of the declared coordinate (measured ==
            # declared - batch, all requests admitted). That is a <0.1% context shift on
            # a giant point; ``_bench_save_current_point`` records it at the MEASURED
            # coordinate instead of skipping the point and failing the strict
            # all-or-nothing publish gate. The admission step has the same total, so
            # the correction requires a recorded steady sample (``kvwarm_steady_sample``,
            # set by both save paths): a point that hit its deadline with the admission
            # FPM alone stays a validation skip. Fake means any warm-up point without
            # real KV: gate-skipped points take the same path but carry no stamp.
            measured = scheduled.get("sum_decode_kv_tokens")
            if (
                self._kvwarm_flag_on()
                and "kvwarm_real_kv" not in (point.sample_reasons or ())
                and point.total_kv_read_tokens >= self._kvwarm_giant_threshold()
                and measured == point.total_kv_read_tokens - point.batch_size
                and bool(fpm.get("kvwarm_steady_sample"))
            ):
                return None
            return "measured_decode_context_mismatch"
        return None

    def _bench_skip_point(self, point: BenchmarkPoint, reason: str) -> None:
        if "explicit" in point.sample_reasons:
            raise RuntimeError(f"benchmark_id={point.benchmark_id}: explicit benchmark point failed: {reason}")
        if EAGER_WARMUP_REASON in point.sample_reasons:
            self._bench_finish_eager_warmup(point, reason=reason, validated=False)
            # Warmup replicas are best-effort scaffolding on EVERY failure
            # path, not just shape validation: fake-prefix allocation,
            # injection shortfall, and validation failures all land here,
            # and a single skipped-point entry flips the published artifact
            # to unusable/invalid (both gates require skipped_points == 0).
            logger.warning(
                "Discarding failed eager-shape warmup replica instead of recording a skipped point: reason=%s point=%s",
                reason,
                point,
            )
            return
        self._bench_skipped_points.append(SkippedBenchmarkPoint(point=point, reason=reason))

    # -- Results output -------------------------------------------------

    def _bench_write_results(self) -> None:
        self._bench_finish_timing()
        completed_points = len(self._bench_results)
        skipped_points = len(self._bench_skipped_points)
        missing_phases = list(getattr(self, "_bench_missing_phases", []))
        error = getattr(self, "_bench_grid_error", None)
        dp_size = getattr(self, "_bench_dp_size", 1)
        iteration_groups = list(getattr(self, "_bench_iteration_groups", []))
        measured_iteration_seconds = sum(float(group.get("wall_time", 0.0)) for group in iteration_groups)
        gpu_timing = self._bench_gpu_finish(iteration_groups)
        elapsed_seconds = float(self._bench_elapsed_seconds or 0.0)
        timing_valid = (
            bool(self._bench_started_at)
            and bool(self._bench_completed_at)
            and measured_iteration_seconds <= elapsed_seconds + 1e-12
        )
        coverage_complete = completed_points == self._bench_expected_points
        stop_reason = getattr(self, "_bench_stop_reason", None)
        status = (
            "failed"
            if error is not None
            else "partial"
            if stop_reason is not None and not coverage_complete
            else "complete"
        )
        usable = (
            error is None
            and completed_points > 0
            and len(iteration_groups) == completed_points
            and all(group.get("complete") for group in iteration_groups)
            and skipped_points == 0
            and not missing_phases
            and timing_valid
        )
        output = {
            "schema_version": BENCHMARK_RESULT_SCHEMA_VERSION,
            **({"kvwarm": self._kvwarm_meta} if getattr(self, "_kvwarm_meta", None) is not None else {}),
            "artifact_type": "rank",
            "producer": bench_producer_block(),
            "status": status,
            "valid": coverage_complete
            and len(iteration_groups) == completed_points
            and all(group.get("complete") for group in iteration_groups)
            and skipped_points == 0
            and not missing_phases
            and error is None
            and timing_valid,
            "usable": usable,
            "stop_reason": stop_reason if status == "partial" else None,
            "timing_valid": timing_valid,
            "run_id": getattr(self, "_bench_run_id", None),
            "grid_digest": getattr(self, "_bench_grid_digest", None),
            "timing": {
                "started_at": self._bench_started_at,
                "completed_at": self._bench_completed_at,
                "benchmark_elapsed_seconds": elapsed_seconds,
                "measured_iteration_seconds": measured_iteration_seconds,
                **gpu_timing.get("timing", {}),
            },
            **gpu_timing.get("top_level", {}),
            "dp": {
                "rank": getattr(self, "_fpm_dp_rank", 0),
                "size": dp_size,
            },
            "synchronization": {
                "enabled": dp_size > 1,
                "coordinator_rank": 0,
                "port": (int(os.environ.get(ENV_FPM_PORT, str(DEFAULT_FPM_PORT))) + dp_size if dp_size > 1 else None),
            },
            "coverage": {
                "expected_points": self._bench_expected_points,
                "completed_points": completed_points,
                "skipped_points": skipped_points,
            },
            "config": asdict(self._bench_config),
            "limits": {
                "max_num_scheduled_tokens": self.max_num_scheduled_tokens,
                "max_num_running_reqs": self.max_num_running_reqs,
                "max_model_len": self.max_model_len,
                "block_size": self.block_size,
                "num_gpu_blocks": self.cache_config.num_gpu_blocks,
                "configured_max_batch_size": self.max_num_running_reqs,
                "feasible_max_batch_size": getattr(self, "_bench_feasible_max_decode_batch_size", 0),
            },
            "recurrent_state": {
                "initialization": "random" if self._bench_random_kda else "unchanged",
                "policy": RANDOM_KDA_POLICY if self._bench_random_kda else None,
                "uniform_bound": RANDOM_KDA_BOUND if self._bench_random_kda else None,
            },
            "measurement_protocol": self._bench_measurement_protocol(),
            "warmup_evidence": {
                "status": "recorded" if self._bench_warmup_evidence is not None else "unavailable",
                "records": [msgspec.to_builtins(asdict(record)) for record in self._bench_warmup_evidence or []],
            },
            "measurement_policy": {
                "decode": "steady_state_second_step",
                "prefill": "single_step",
            },
            # Provenance for the synthetic prompt content: a vocab-size
            # lookup failure silently reverts prompts to all-zeros, whose
            # MoE bias this schema exists to rule out -- consumers must be
            # able to tell the two artifact populations apart.
            "synthetic_prompts": {
                "mode": ("salted_random" if getattr(self, "_bench_vocab_size", 0) > 1 else "zeros"),
                "vocab_size": getattr(self, "_bench_vocab_size", 0),
            },
            "capacity": {
                "common": (
                    asdict(negotiated_capacity)
                    if (negotiated_capacity := getattr(self, "_bench_negotiated_capacity", None)) is not None
                    else None
                ),
            },
            "cudagraph": {
                "mode": getattr(self, "_bench_cudagraph_mode", "NONE"),
                "prefill_mode": getattr(self, "_bench_prefill_cudagraph_mode", "NONE"),
                "decode_mode": getattr(self, "_bench_decode_cudagraph_mode", "NONE"),
                "max_capture_size": getattr(self, "_bench_max_cudagraph_capture_size", 0),
                "capture_sizes": getattr(self, "_bench_cudagraph_capture_sizes", []),
                "prefill_capture_sizes": getattr(self, "_bench_prefill_capture_sizes", []),
                "decode_capture_sizes": getattr(self, "_bench_decode_capture_sizes", []),
            },
            **({"engine": self._bench_engine} if getattr(self, "_bench_engine", None) is not None else {}),
            "results": [
                {
                    "point": asdict(r.point),
                    "kv_seed_regime": self._kvwarm_seed_regime(r.point),
                    "fpms": r.fpms,
                }
                for r in self._bench_results
            ],
            "iteration_groups": iteration_groups,
            "skipped_points": [
                {
                    "point": asdict(skipped.point),
                    "kv_seed_regime": self._kvwarm_seed_regime(skipped.point),
                    "reason": skipped.reason,
                }
                for skipped in self._bench_skipped_points
            ],
            "missing_phases": missing_phases,
            "error": error,
        }
        dest = self._bench_config.output_path
        tmp = dest + ".tmp"
        with open(tmp, "w") as f:
            json.dump(output, f, indent=2)
        os.replace(tmp, dest)
        logger.info(
            "Benchmark results written to %s (%d points)",
            dest,
            len(self._bench_results),
        )
