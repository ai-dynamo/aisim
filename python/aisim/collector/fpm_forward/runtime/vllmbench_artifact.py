# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/
# worker_factory.py (the benchmark result paths, rank-file validation, merge, worker-probe sidecar and the wait
# for the rank files), dp_topology.py (the DP range of one launcher) and instrumented_scheduler.py
# (``benchmark_content_point_key``) at 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.

"""Result files of AISim's vLLM self-benchmark on the launcher's side: wait, validate, merge, probe, fail.

This module runs inside the vLLM pod, in the launcher's process, where AISim is not installed: standard library
only, and no import of vLLM or of another ``vllmbench_*`` module. The engine config and the engine client are
read by attribute name. Rank artifacts, FPMs and the merged file are plain dicts.

Who writes what
    The scheduler writes one rank artifact per data-parallel rank from inside EngineCore, at the end of its
    sweep: ``<stem>.json`` for rank 0 and ``<stem>_dp<N>.json`` for rank N. The launcher waits for the files of
    the ranks it owns (``wait_and_load_benchmark``), validates each (``validate_benchmark_rank_payload``),
    checks them against each other and merges them (``merge_benchmark_rank_results``). It then adds its
    ``launcher`` entry, what it knows about the run, to every rank file it accepted, and writes
    ``<stem>_merged.json`` with the same entry. A rank file is written back as it was read with that one
    entry more, and the rank files of a run that validation or the merge refuses are left as the scheduler
    wrote them. A run that is cut short while the launcher writes these files (an I/O error, a stop) can
    leave rank files that already carry the entry and no merged file; such a file differs from the
    scheduler's by that entry alone. The launcher then asks every model worker what it resolved and writes
    the answers to the worker-probe sidecar ``<stem>_merged_worker_probe.json`` (``attach_engine_resolved``);
    the rank and merged files are not rewritten for that. For a run that failed and left no rank file the
    launcher writes a failed rank artifact of its own (``build_failed_rank_artifact``,
    ``write_failed_rank_artifacts``), with what it knows in the ``producer`` block.

The envelope
    ``schema_version`` 2, the envelope Dynamo's vLLM self-benchmark writes without a power window, which
    AISim's collector already reads. Validation and merge are Dynamo's, with these additions:

    - an envelope that names another version, and an FPM with a ``power`` block, are refused: this producer
      measures no power;
    - the GPU-timing keys below are validated;
    - an accepted rank file and the merged file may carry a ``launcher`` entry with what the launcher knows
      about the run, the executor backend the engine was built with among it.

Host clock
    ``wall_time`` is the scheduler's host-clock interval of a step, in seconds. Every raw sample names its
    interval (``benchmark_sample.timing``: ``basis``, ``start_monotonic``, ``end_monotonic``), and
    ``_validate_execution_measurement`` requires ``end - start == wall_time`` wherever a start is recorded.
    The retained ``wall_time`` of a rank-point is the upper median of the samples its estimate names.

GPU timing (additive keys)
    A rank artifact may carry a top-level ``gpu_timing`` block: ``requested`` (``auto``, ``cuda-event`` or
    ``host``), ``status`` (``complete``, ``unavailable`` or ``invalid``), ``reason``, and for a complete block
    the labels of ``GPU_TIMING_IDENTITY``. The rules (``gpu_timing_status``, ``_gpu_time``,
    ``_validate_gpu_measurement`` and the merge):

    - every rank file of one merge (the ranks one launcher owns) carries the block or none does, and the
      statuses agree. The scheduler sees to it that the ranks of an attention-DP group end with one status: a
      rank whose group holds a rank without GPU timing gives its own up before its first step and writes
      ``unavailable`` as that rank does, and timing that turns invalid on one rank during the run is
      ``invalid`` on every rank. The reasons may differ between the rank files; the merged file keeps the
      block of the first rank of the merge;
    - with status ``complete`` every FPM, retained or raw, has a finite ``gpu_time`` above zero, in seconds;
      every raw sample has ``benchmark_sample.gpu_timing`` (``iteration_index``, ``elapsed_ms``) with
      ``elapsed_ms / 1000 == gpu_time`` and an iteration index above the one of the rank's sample before
      it; the retained ``gpu_time`` is the upper median of the samples the estimate names, the reduction of
      the wall time applied to the GPU times of the same samples;
    - with any other status, and without the block, no FPM and no iteration group has ``gpu_time``;
    - ``iteration_groups[].gpu_time`` is the largest ``gpu_time`` of the group's ranks, and
      ``timing.measured_gpu_iteration_seconds`` their sum over the groups, beside ``wall_time`` and
      ``measured_iteration_seconds``;
    - a block that says ``cuda-event`` was requested must be complete, and one that says ``host`` was
      requested must not be.

    An artifact without the block validates with the host-clock rules alone. A rank file of a run that tracked
    iteration records also carries ``gpu_timing_diagnostics`` (counters, delivery lags, flush steps); the merged
    file holds them for every rank as ``rank_gpu_timing_diagnostics``.

Names
    The functions and their messages keep the names they have in Dynamo's ``worker_factory.py``, without the
    leading underscore where the launcher calls them.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import math
import os
import time as _time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# The active point has an 8s FPM deadline. ADP schedule/result, decision/commit,
# boundary, and final cleanup phases each have a 10s bound. Their worst-case
# healthy stop path is about 70s, with the remainder reserved for JSON writing
# and scheduler-loop slack before failing closed.
BENCHMARK_SOFT_TIMEOUT_GRACE_SECONDS = 90

# Bound for the post-benchmark engine provenance probe. It reads attributes
# off already-built layers, so a healthy worker answers immediately; a longer
# wait means the engine is gone and provenance must not hold up teardown.
ENGINE_PROBE_TIMEOUT_SECONDS = 30.0

# Schema name of the sidecar the post-benchmark probe writes next to the
# merged artifact; the rank and merged artifacts keep their startup engine block.
# The name is the one Dynamo's producer writes: the sidecar has the same layout, and
# the gate and the host reader of AISim's collector accept this name only
# (fpm_exec.sh ``check_result_files``; native_artifact.py ``_rank_artifacts``).
WORKER_PROBE_SIDECAR_SCHEMA = "dynamo.fpm.benchmark_worker_probe"

# Replaces --benchmark-output-path when set, in the scheduler and here.
ENV_FPM_BENCHMARK_OUTPUT_PATH = "DYN_FPM_BENCHMARK_OUTPUT_PATH"

# The envelope version of a rank artifact without a power block. This producer
# measures no power, so it is the only version the merge accepts.
SCHEMA_VERSION = 2

STATUS_COMPLETE = "complete"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"

# Identity of this producer in the ``producer`` block of every rank artifact. The scheduler and the launcher
# take the three from here.
PRODUCER_NAME = "aisim_vllmbench"
ARTIFACT_FORMAT = 1
# vLLM releases the benchmark was run on with a real engine: 0.34.0 on the host clock, which is the only clock
# of that release, and 0.35.0 with GPU iteration timing. Another release is recorded as untested and run with a
# warning; the oldest release the launcher admits, 0.33, is one of those.
TESTED_VERSIONS = ("0.34.0", "0.35.0")
# The entry of the merged file and of every rank file the launcher accepted that holds what the launcher knows
# about the run.
LAUNCHER_KEY = "launcher"

# GPU timing: the keys this producer adds to the schema-version-2 envelope. An
# artifact without the top-level block is a host-clock artifact and is validated
# with the host-clock rules alone.
GPU_TIMING_KEY = "gpu_timing"
# A rank's diagnostic entry of a run that tracked iteration records: counters, delivery lags and flush steps.
# It is evidence for a reader, and nothing in a rank file is validated against it.
GPU_TIMING_DIAGNOSTICS_KEY = "gpu_timing_diagnostics"
GPU_TIME_KEY = "gpu_time"
MEASURED_GPU_SECONDS_KEY = "measured_gpu_iteration_seconds"
GPU_TIMING_AUTO = "auto"
GPU_TIMING_CUDA_EVENT = "cuda-event"
GPU_TIMING_HOST = "host"
GPU_TIMING_REQUESTS = (GPU_TIMING_AUTO, GPU_TIMING_CUDA_EVENT, GPU_TIMING_HOST)
GPU_TIMING_COMPLETE = "complete"
GPU_TIMING_UNAVAILABLE = "unavailable"
GPU_TIMING_INVALID = "invalid"
GPU_TIMING_STATUSES = (GPU_TIMING_COMPLETE, GPU_TIMING_UNAVAILABLE, GPU_TIMING_INVALID)
# What a complete block says about the time in ``gpu_time``: vLLM's iteration
# record, CUDA events, from the start of execute_model to the return of
# sample_tokens in the output worker.
GPU_TIMING_IDENTITY = {
    "source": "vllm_iteration_record",
    "timing_scope": "model_step_cuda",
    "clock": "cuda_event",
    "span": "execute_model_start_to_sample_tokens_return",
}


def benchmark_content_point_key(point: dict) -> str:
    """Content coordinates, independent of grid numbering and provenance labels."""
    payload = {
        "point_type": point["point_type"],
        "batch_size": point["batch_size"],
        "total_prefill_tokens": point.get("total_prefill_tokens", 0),
        "total_kv_read_tokens": point.get("total_kv_read_tokens", 0),
        "partition": point.get("partition"),
        "rows": point.get("rows"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def get_dp_range_for_worker(vllm_config: Any) -> tuple[int, int]:
    """Return the global DP start rank and number of ranks managed by this launcher."""
    parallel_config = vllm_config.parallel_config
    if parallel_config.data_parallel_external_lb:
        return (parallel_config.data_parallel_rank, 1)
    if parallel_config.data_parallel_hybrid_lb:
        return (
            parallel_config.data_parallel_rank,
            parallel_config.data_parallel_size_local,
        )
    return (
        parallel_config.data_parallel_rank,
        parallel_config.data_parallel_size,
    )


def benchmark_rank_path(base_path: Path, dp_rank: int) -> Path:
    if dp_rank == 0:
        return base_path
    stem, ext = os.path.splitext(str(base_path))
    return Path(f"{stem}_dp{dp_rank}{ext}")


def benchmark_merged_path(base_path: Path, dp_start: int) -> Path:
    stem, ext = os.path.splitext(str(base_path))
    rank_suffix = "" if dp_start == 0 else f"_dp{dp_start}"
    return Path(f"{stem}{rank_suffix}_merged{ext}")


def benchmark_worker_probe_path(merged_path: Path) -> Path:
    """Sidecar next to the merged artifact that holds the post-run worker probe."""
    stem, ext = os.path.splitext(str(merged_path))
    return Path(f"{stem}_worker_probe{ext}")


def validate_benchmark_rank_payload(data: dict, path: Path) -> str:
    """Validate status/coverage invariants before accepting a rank artifact."""
    status = data.get("status", "complete" if data.get("valid") is True else "failed")

    def invalid(reason: str) -> RuntimeError:
        skipped_entries = data.get("skipped_points")
        if isinstance(skipped_entries, list) and any(
            isinstance(entry, dict) and entry.get("reason") == "fake_prefix_cache_validation_failed"
            for entry in skipped_entries
        ):
            reason += (
                " (synthetic prefix blocks never hit the prefix cache on this "
                "KV-cache layout; set DYN_BENCH_PREFILL_REAL_SEED=on)"
            )
        # The scheduler's own account of a failed run, so that the launcher's reason names it.
        error = f" error={data.get('error')!r}" if data.get("error") is not None else ""
        return RuntimeError(
            f"Self-benchmark produced incomplete results at {path}: {reason}; "
            f"coverage={data.get('coverage')} "
            f"skipped_points={data.get('skipped_points')} "
            f"missing_phases={data.get('missing_phases')}{error}"
        )

    if status not in {"complete", "partial"}:
        raise invalid(f"status={status!r}")

    coverage = data.get("coverage")
    if not isinstance(coverage, dict):
        raise invalid("missing coverage")
    expected = coverage.get("expected_points")
    completed = coverage.get("completed_points")
    skipped = coverage.get("skipped_points")
    if (
        not isinstance(expected, int)
        or not isinstance(completed, int)
        or not isinstance(skipped, int)
        or min(expected, completed, skipped) < 0
        or completed + skipped > expected
    ):
        raise invalid("invalid coverage arithmetic")

    skipped_points = data.get("skipped_points", [])
    missing_phases = data.get("missing_phases", [])
    results = data.get("results")
    iteration_groups = data.get("iteration_groups")
    if not isinstance(skipped_points, list) or len(skipped_points) != skipped:
        raise invalid("skipped point count mismatch")
    if not isinstance(missing_phases, list):
        raise invalid("invalid missing phases")
    if not isinstance(results, list) or len(results) != completed:
        raise invalid("result count does not match completed coverage")
    if not isinstance(iteration_groups, list) or len(iteration_groups) != completed:
        raise invalid("iteration group count does not match completed coverage")

    if status == "complete":
        if (
            data.get("valid") is not True
            or ("usable" in data and data.get("usable") is not True)
            or data.get("stop_reason") is not None
            or completed != expected
            or skipped != 0
            or missing_phases
            or data.get("error") is not None
        ):
            raise invalid("inconsistent complete status")
    elif (
        data.get("valid") is not False
        or data.get("usable") is not True
        or data.get("stop_reason") != "timeout"
        or completed >= expected
        or skipped != 0
        or missing_phases
        or data.get("error") is not None
    ):
        raise invalid("inconsistent partial status")
    return status


def _benchmark_engine_identity(data: dict) -> dict | None:
    """The part of a rank artifact's ``engine`` block that every DP rank of a
    run must agree on.

    ``parallel.data_parallel_rank`` legitimately differs per rank, and
    Worker observations are written after collection, so they do not
    participate in the startup identity comparison.
    """
    engine = data.get("engine")
    if not isinstance(engine, dict):
        return None
    identity = copy.deepcopy(engine)
    identity.pop("resolved", None)
    identity.pop("resolution", None)
    identity.pop("resolved_scope", None)
    identity.pop("worker_probe", None)
    attention = identity.get("attention")
    if isinstance(attention, dict):
        for field in ("backend_resolved", "mla_prefill_backend_resolved", "resolution"):
            attention.pop(field, None)
    parallel = identity.get("parallel")
    if isinstance(parallel, dict):
        parallel.pop("data_parallel_rank", None)
    return identity


def _engine_degraded(engine_block: Any) -> bool:
    """True when a rank's ``engine`` block cannot be trusted for an identity
    comparison: no block at all, or the capture itself failed partway
    through (``_bench_capture_engine`` still emits whatever sub-blocks it
    built before the exception, alongside ``capture_error``).
    """
    return not isinstance(engine_block, dict) or "capture_error" in engine_block


def _validate_execution_measurement(fpm: dict, measurement: dict, previous_forward_index: int) -> int:
    """Check raw observations against their declared point/rank and timing."""
    rank = measurement["dp_rank"]
    benchmark_id = fpm["counter_id"]

    def invalid(reason: str) -> RuntimeError:
        return RuntimeError(
            f"Self-benchmark execution evidence is invalid: rank={rank} benchmark_id={benchmark_id}: {reason}"
        )

    raw = measurement.get("raw_fpms")
    expected = measurement.get("expected_internal_samples")
    if (
        not isinstance(raw, list)
        or not raw
        or type(expected) is not int
        or expected < len(raw)
        or "benchmark_sample" in fpm
    ):
        raise invalid("missing raw samples or contradictory retained observation")
    for index, sample_fpm in enumerate(raw):
        if not isinstance(sample_fpm, dict) or (
            type(sample_fpm.get("counter_id")) is not int
            or sample_fpm["counter_id"] != benchmark_id
            or type(sample_fpm.get("dp_rank")) is not int
            or sample_fpm["dp_rank"] != rank
            or sample_fpm.get("worker_id") != fpm.get("worker_id")
        ):
            raise invalid(f"raw sample {index} has a different point/rank identity")
        sample = sample_fpm.get("benchmark_sample")
        if (
            not isinstance(sample, dict)
            or type(sample.get("sample_index")) is not int
            or sample["sample_index"] != index
            or type(sample.get("forward_index")) is not int
            or sample["forward_index"] <= previous_forward_index
        ):
            raise invalid(f"raw sample {index} has an invalid sample/forward index")
        previous_forward_index = sample["forward_index"]
        timing = sample.get("timing")
        if not isinstance(timing, dict) or timing.get("basis") not in {
            "schedule_to_output",
            "inter_output",
        }:
            raise invalid(f"raw sample {index} has no timing interval")
        start, end = timing.get("start_monotonic"), timing.get("end_monotonic")
        wall = sample_fpm.get("wall_time")
        if (
            end is None
            or type(end) not in (int, float)
            or not math.isfinite(end)
            or wall is None
            or type(wall) not in (int, float)
            or not math.isfinite(wall)
            or wall < 0
            or (
                start is not None
                and (
                    type(start) not in (int, float)
                    or not math.isfinite(start)
                    or start > end
                    or not math.isclose(end - start, wall, rel_tol=1e-9, abs_tol=1e-9)
                )
            )
        ):
            raise invalid(f"raw sample {index} contradicts its timing interval")
        graph = sample.get("cudagraph")
        if not isinstance(graph, dict):
            raise invalid(f"raw sample {index} has no graph observation status")
        mode = graph.get("runtime_mode")
        unpadded, padded = (
            graph.get("num_unpadded_tokens"),
            graph.get("num_padded_tokens"),
        )
        paddings = graph.get("num_paddings")
        if graph.get("status") == "observed":
            if (
                not isinstance(mode, str)
                or not mode
                or type(unpadded) is not int
                or type(padded) is not int
                or unpadded < 0
                or padded < unpadded
                or type(paddings) is not int
                or paddings != padded - unpadded
            ):
                raise invalid(f"raw sample {index} has invalid observed graph data")
        elif graph.get("status") != "unavailable" or any(
            value is not None for value in (mode, unpadded, padded, paddings)
        ):
            raise invalid(f"raw sample {index} contradicts its graph observation status")
    estimate = measurement.get("estimate")
    if not isinstance(estimate, dict):
        raise invalid("missing reduction inputs")
    indices = estimate.get("raw_sample_indices")
    if (
        not isinstance(indices, list)
        or not indices
        or any(type(index) is not int or not 0 <= index < len(raw) for index in indices)
        or indices != sorted(set(indices))
    ):
        raise invalid("invalid reduction sample indices")
    method = estimate.get("method")
    if (
        (method == "single_step" and (len(raw) != 1 or indices != [0]))
        or (method == "last_step" and indices != [len(raw) - 1])
        or (method == "adjacent_upper_median" and indices != list(range(1, len(raw))))
        or method not in {"single_step", "last_step", "adjacent_upper_median"}
    ):
        raise invalid("reduction inputs contradict the reduction method")
    walls = sorted(raw[index]["wall_time"] for index in indices)
    if not math.isclose(fpm["wall_time"], walls[len(walls) // 2], rel_tol=1e-9, abs_tol=1e-12):
        raise invalid("retained wall time contradicts the raw reduction inputs")
    return previous_forward_index


def gpu_timing_status(data: dict, path: object) -> str | None:
    """Validate the ``gpu_timing`` block of one rank artifact and return its status.

    None for an artifact without the block: a host-clock artifact as Dynamo's
    producer writes it, or the failed rank artifact of this launcher. The
    scheduler of this producer always writes the block; a run that could not
    time on the GPU says so with status ``unavailable`` and a reason. AISim's
    collector refuses rank files without the block for a plan of this producer.
    """
    if GPU_TIMING_KEY not in data:
        return None
    block = data[GPU_TIMING_KEY]

    def invalid(reason: str) -> RuntimeError:
        return RuntimeError(f"Self-benchmark GPU timing block is invalid at {path}: {reason}")

    if not isinstance(block, dict):
        raise invalid("not an object")
    requested, status, reason = block.get("requested"), block.get("status"), block.get("reason")
    if requested not in GPU_TIMING_REQUESTS:
        raise invalid(f"requested={requested!r}")
    if status not in GPU_TIMING_STATUSES:
        raise invalid(f"status={status!r}")
    if status == GPU_TIMING_COMPLETE:
        if reason is not None:
            raise invalid(f"status complete with reason={reason!r}")
        for field, expected in GPU_TIMING_IDENTITY.items():
            if block.get(field) != expected:
                raise invalid(f"{field}={block.get(field)!r}, expected {expected!r}")
        if requested == GPU_TIMING_HOST:
            raise invalid("status complete although the host clock was requested")
    else:
        if not isinstance(reason, str) or not reason:
            raise invalid(f"status {status} without a reason")
        if requested == GPU_TIMING_CUDA_EVENT:
            # The run was asked to fail without GPU timing, so it cannot have
            # ended as complete or partial.
            raise invalid(f"status {status} ({reason}) although CUDA-event timing was required")
    return status


def _gpu_time(fpm: dict, gpu_complete: bool, where: str) -> float | None:
    """The ``gpu_time`` of one FPM: a finite number above zero exactly when GPU timing is complete."""
    if not gpu_complete:
        if GPU_TIME_KEY in fpm:
            raise RuntimeError(f"Self-benchmark FPM carries gpu_time without complete GPU timing: {where}")
        return None
    value = fpm.get(GPU_TIME_KEY)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise RuntimeError(f"Self-benchmark FPM has no valid gpu_time: {where}: gpu_time={value!r}")
    return float(value)


def _validate_gpu_measurement(fpm: dict, measurement: dict, previous_iteration_index: int) -> int:
    """Check the GPU time of every raw sample of one rank-point against its iteration record.

    Called after ``_validate_execution_measurement`` has accepted the same
    measurement, and only with complete GPU timing. Returns the iteration index
    of the last sample: the records of one rank are numbered by its output
    worker, so the samples of a rank carry rising indices over the whole run.
    """
    rank = measurement["dp_rank"]
    benchmark_id = fpm["counter_id"]

    def invalid(reason: str) -> RuntimeError:
        return RuntimeError(
            f"Self-benchmark GPU timing evidence is invalid: rank={rank} benchmark_id={benchmark_id}: {reason}"
        )

    raw = measurement["raw_fpms"]
    gpu_times = []
    for index, sample_fpm in enumerate(raw):
        gpu_time = _gpu_time(sample_fpm, True, f"rank={rank} benchmark_id={benchmark_id} raw sample {index}")
        record = sample_fpm["benchmark_sample"].get(GPU_TIMING_KEY)
        if (
            not isinstance(record, dict)
            or type(record.get("iteration_index")) is not int
            or record["iteration_index"] <= previous_iteration_index
        ):
            raise invalid(f"raw sample {index} has no iteration record or an iteration index out of order")
        previous_iteration_index = record["iteration_index"]
        elapsed_ms = record.get("elapsed_ms")
        if (
            type(elapsed_ms) not in (int, float)
            or not math.isfinite(elapsed_ms)
            or elapsed_ms <= 0
            or not math.isclose(elapsed_ms / 1000.0, gpu_time, rel_tol=1e-9, abs_tol=1e-12)
        ):
            raise invalid(f"raw sample {index} contradicts its iteration record")
        gpu_times.append(gpu_time)
    # The reduction of the host-clock samples, applied to the GPU times of the same samples.
    reduced = sorted(gpu_times[index] for index in measurement["estimate"]["raw_sample_indices"])
    if not math.isclose(fpm[GPU_TIME_KEY], reduced[len(reduced) // 2], rel_tol=1e-9, abs_tol=1e-12):
        raise invalid("retained gpu time contradicts the raw reduction inputs")
    return previous_iteration_index


def _validate_warmup_evidence(data: dict, rank: int) -> dict:
    """Require a ledger status; an unavailable history must remain unknown."""
    ledger = data.get("warmup_evidence")
    if (
        not isinstance(ledger, dict)
        or ledger.get("status") not in {"recorded", "unavailable"}
        or not isinstance(ledger.get("records"), list)
        or (ledger["status"] == "unavailable" and ledger["records"])
    ):
        raise RuntimeError(f"Self-benchmark warmup evidence is invalid: rank={rank}")
    for record in ledger["records"]:
        if (
            not isinstance(record, dict)
            or record.get("status") not in {"running", "completed", "failed"}
            or not isinstance(record.get("validation"), dict)
            or record["validation"].get("status") not in {"passed", "failed", "not_performed"}
            or (record["validation"]["status"] == "passed" and record["status"] != "completed")
            or (record["validation"]["status"] == "failed" and record["status"] != "failed")
        ):
            raise RuntimeError(f"Self-benchmark warmup evidence is invalid: rank={rank}")
        start, end = record.get("forward_index_start"), record.get("forward_index_end")
        if (
            (start is not None and (type(start) is not int or start < 0))
            or (end is not None and (type(end) is not int or end < 0))
            or (start is not None and end is not None and end < start)
            or (record["status"] == "completed" and end is None)
        ):
            raise RuntimeError(f"Self-benchmark warmup forward range is invalid: rank={rank}")
        count = record.get("observed_forward_count")
        if count is not None and (
            type(count) is not int or count < 0 or (start is not None and end is not None and count != end - start)
        ):
            raise RuntimeError(f"Self-benchmark warmup forward count is invalid: rank={rank}")
    return ledger


def merge_benchmark_rank_results(
    rank_data: list[tuple[int, Path, dict]],
    merged_path: Path,
) -> dict:
    """Validate and flatten globally synchronized benchmark iterations."""
    if not rank_data:
        raise RuntimeError("No self-benchmark rank results were loaded")

    source_ranks = [rank for rank, _, _ in rank_data]
    # Row-level KV seed provenance travels from each rank artifact into the
    # merged artifact unchanged (per rank, per benchmark id).
    regimes: dict[tuple[int, int], object] = {}
    reference_rank, reference_path, reference = rank_data[0]
    run_id = reference.get("run_id")
    grid_digest = reference.get("grid_digest")
    if not isinstance(run_id, str) or not run_id:
        raise RuntimeError("Self-benchmark rank results are missing run_id")
    if not isinstance(grid_digest, str) or not grid_digest:
        raise RuntimeError("Self-benchmark rank results are missing grid_digest")
    for _, path, data in rank_data:
        # An artifact that names no version is taken as it is, as in Dynamo's merge.
        if "schema_version" in data and data["schema_version"] != SCHEMA_VERSION:
            raise RuntimeError(
                f"Self-benchmark result envelope at {path} has schema_version="
                f"{data.get('schema_version')!r}, expected {SCHEMA_VERSION}"
            )
    reference_gpu_status = gpu_timing_status(reference, reference_path)
    for _, path, data in rank_data:
        data_gpu_status = gpu_timing_status(data, path)
        if (GPU_TIMING_KEY in data) != (GPU_TIMING_KEY in reference) or data_gpu_status != reference_gpu_status:
            raise RuntimeError(
                f"Self-benchmark GPU timing status mismatch at {path}: "
                f"expected={reference_gpu_status} actual={data_gpu_status}"
            )
    gpu_complete = reference_gpu_status == GPU_TIMING_COMPLETE
    has_measurement_protocol = "measurement_protocol" in reference
    measurement_protocol = reference.get("measurement_protocol")
    if has_measurement_protocol and (
        not isinstance(measurement_protocol, dict) or measurement_protocol.get("schema_version") != 1
    ):
        raise RuntimeError("Self-benchmark results have invalid measurement protocol")
    for _, path, data in rank_data:
        if ("measurement_protocol" in data) != has_measurement_protocol or data.get(
            "measurement_protocol"
        ) != measurement_protocol:
            raise RuntimeError(
                f"Self-benchmark measurement protocol mismatch at {path}: "
                "every contributing rank must record the same protocol"
            )
    execution_evidence = (
        measurement_protocol.get("execution_evidence") if isinstance(measurement_protocol, dict) else None
    )
    has_execution_evidence = isinstance(measurement_protocol, dict) and "execution_evidence" in measurement_protocol
    if has_execution_evidence and (
        not isinstance(execution_evidence, dict)
        or execution_evidence.get("schema_version") != 1
        or execution_evidence.get("sample_field") != "benchmark_sample"
        or execution_evidence.get("warmup_field") != "warmup_evidence"
    ):
        raise RuntimeError("Self-benchmark results have invalid execution evidence contract")
    warmup_ledgers = {}
    for rank, _, data in rank_data:
        if has_execution_evidence:
            warmup_ledgers[rank] = _validate_warmup_evidence(data, rank)
        elif "warmup_evidence" in data:
            raise RuntimeError("Self-benchmark execution evidence has no declared contract")
    # A rank is "degraded" when its engine capture failed or is missing while
    # at least one other rank has one: it cannot be trusted for an identity
    # comparison, so it is excluded below and carried into the merged
    # document's engine.capture_errors instead. A run where NO rank ever
    # captured an engine block (e.g. a pre-Task-1 artifact) is not degraded
    # -- it simply carries no engine provenance, so the merge stays
    # byte-for-byte backward compatible (no engine key, no warning).
    any_engine_present = any(isinstance(d.get("engine"), dict) for _, _, d in rank_data)
    engine_capture_errors: dict[str, str] = {}
    reference_engine: dict | None = None
    reference_engine_block: dict | None = None
    reference_engine_rank: int | None = None
    if any_engine_present:
        for rank, _, data in rank_data:
            engine_block = data.get("engine")
            if _engine_degraded(engine_block):
                engine_capture_errors[str(rank)] = (
                    str(engine_block["capture_error"]) if isinstance(engine_block, dict) else "missing engine block"
                )
            elif reference_engine is None:
                # The first rank whose capture succeeded is the identity
                # reference; a rank that comes first in rank_data but was
                # itself degraded is not eligible to be the reference.
                reference_engine = _benchmark_engine_identity(data)
                reference_engine_block = engine_block
                reference_engine_rank = rank

    reference_status = validate_benchmark_rank_payload(reference, reference_path)

    reference_coverage = reference.get("coverage")
    if not isinstance(reference_coverage, dict):
        raise RuntimeError("Self-benchmark rank results are missing coverage")
    expected_points_per_rank = reference_coverage.get("expected_points")
    completed_points_per_rank = reference_coverage.get("completed_points")
    skipped_points_per_rank = reference_coverage.get("skipped_points")
    if (
        not isinstance(expected_points_per_rank, int)
        or not isinstance(completed_points_per_rank, int)
        or not isinstance(skipped_points_per_rank, int)
        or expected_points_per_rank < completed_points_per_rank
        or min(completed_points_per_rank, skipped_points_per_rank) < 0
    ):
        raise RuntimeError("Self-benchmark rank results have invalid coverage")

    global_size = reference.get("dp", {}).get("size")
    if not isinstance(global_size, int) or global_size < 1:
        raise RuntimeError("Self-benchmark results have invalid global DP size")
    global_ranks = list(range(global_size))

    reference_groups = reference.get("iteration_groups")
    if not isinstance(reference_groups, list) or not reference_groups:
        raise RuntimeError("Self-benchmark rank results are missing synchronized iteration groups")

    groups_by_id: dict[int, dict] = {}
    previous_forward_indices: dict[int, int] = {}
    previous_iteration_indices: dict[int, int] = {}
    for group in reference_groups:
        benchmark_id = group.get("benchmark_id")
        if not isinstance(benchmark_id, int) or benchmark_id < 1:
            raise RuntimeError(f"Self-benchmark rank {reference_rank} has invalid benchmark_id {benchmark_id}")
        if benchmark_id in groups_by_id:
            raise RuntimeError(f"Self-benchmark rank {reference_rank} has duplicate benchmark_id={benchmark_id}")
        if group.get("point", {}).get("benchmark_id") != benchmark_id:
            raise RuntimeError(f"Self-benchmark iteration group point id mismatch for benchmark_id={benchmark_id}")
        if group.get("expected_dp_ranks") != global_ranks or not group.get("complete"):
            raise RuntimeError(
                "Self-benchmark iteration group is incomplete for "
                f"benchmark_id={benchmark_id}: "
                f"expected={global_ranks} "
                f"actual={group.get('expected_dp_ranks')}"
            )

        rank_results = group.get("rank_results")
        if not isinstance(rank_results, list):
            raise RuntimeError(f"Self-benchmark iteration group {benchmark_id} has no rank results")
        actual_ranks = [result.get("dp_rank") for result in rank_results]
        if actual_ranks != global_ranks:
            raise RuntimeError(
                "Self-benchmark iteration group rank mismatch for "
                f"benchmark_id={benchmark_id}: "
                f"expected={global_ranks} actual={actual_ranks}"
            )

        wall_times: list[float] = []
        gpu_times: list[float] = []
        measurement_point_key = benchmark_content_point_key(group["point"]) if has_measurement_protocol else None
        for rank_result in rank_results:
            dp_rank = rank_result["dp_rank"]
            fpms = rank_result.get("fpms")
            if not isinstance(fpms, list) or len(fpms) != 1:
                raise RuntimeError(
                    "Each self-benchmark rank-point must contain exactly one FPM: "
                    f"rank={dp_rank} benchmark_id={benchmark_id}"
                )
            fpm = fpms[0]
            if fpm.get("counter_id") != benchmark_id:
                raise RuntimeError(
                    "Self-benchmark FPM counter mismatch: "
                    f"rank={dp_rank} benchmark_id={benchmark_id} "
                    f"counter_id={fpm.get('counter_id')}"
                )
            if fpm.get("dp_rank") != dp_rank:
                raise RuntimeError(
                    f"Self-benchmark FPM rank mismatch: result_rank={dp_rank} fpm_rank={fpm.get('dp_rank')}"
                )
            if "power" in fpm:
                raise RuntimeError(
                    "Self-benchmark FPM carries a power block, which this producer does not write: "
                    f"rank={dp_rank} benchmark_id={benchmark_id}"
                )
            gpu_time = _gpu_time(fpm, gpu_complete, f"rank={dp_rank} benchmark_id={benchmark_id}")
            if gpu_time is not None:
                gpu_times.append(gpu_time)
            measurement = fpm.get("benchmark_measurement")
            if has_measurement_protocol:
                if (
                    not isinstance(measurement, dict)
                    or measurement.get("schema_version") != 1
                    or measurement.get("dp_rank") != dp_rank
                ):
                    raise RuntimeError(
                        "Self-benchmark measurement evidence missing or invalid: "
                        f"rank={dp_rank} benchmark_id={benchmark_id}"
                    )
                point_key = measurement.get("point_key")
                preparation = measurement.get("preparation")
                if (
                    not isinstance(point_key, str)
                    or not point_key
                    or not isinstance(preparation, dict)
                    or preparation.get("grid_digest") != grid_digest
                    or point_key != measurement_point_key
                ):
                    raise RuntimeError(
                        f"Self-benchmark measurement identity mismatch: rank={dp_rank} benchmark_id={benchmark_id}"
                    )
                if has_execution_evidence:
                    previous_forward_indices[dp_rank] = _validate_execution_measurement(
                        fpm, measurement, previous_forward_indices.get(dp_rank, -1)
                    )
                    if gpu_complete:
                        previous_iteration_indices[dp_rank] = _validate_gpu_measurement(
                            fpm, measurement, previous_iteration_indices.get(dp_rank, -1)
                        )
                    else:
                        for index, sample_fpm in enumerate(measurement["raw_fpms"]):
                            _gpu_time(
                                sample_fpm, False, f"rank={dp_rank} benchmark_id={benchmark_id} raw sample {index}"
                            )
                    warmups_before = preparation.get("warmup_records_before")
                    ledger = warmup_ledgers.get(dp_rank)
                    if (
                        (warmups_before is not None and (type(warmups_before) is not int or warmups_before < 0))
                        or (
                            ledger is not None
                            and ledger["status"] == "recorded"
                            and (warmups_before is None or warmups_before > len(ledger["records"]))
                        )
                        or (ledger is not None and ledger["status"] == "unavailable" and warmups_before is not None)
                    ):
                        raise RuntimeError(
                            f"Self-benchmark warmup reference is invalid: rank={dp_rank} benchmark_id={benchmark_id}"
                        )
                    if ledger is not None and ledger["status"] == "recorded":
                        first_forward = measurement["raw_fpms"][0]["benchmark_sample"]["forward_index"]
                        if any(
                            record["status"] == "running"
                            or (
                                record.get("forward_index_end") is not None
                                and record["forward_index_end"] > first_forward
                            )
                            for record in ledger["records"][:warmups_before]
                        ):
                            raise RuntimeError(
                                "Self-benchmark warmup reference overlaps measurement: "
                                f"rank={dp_rank} benchmark_id={benchmark_id}"
                            )
                elif any("benchmark_sample" in raw for raw in measurement.get("raw_fpms", [])):
                    raise RuntimeError("Self-benchmark execution evidence has no declared contract")
            elif "benchmark_measurement" in fpm:
                raise RuntimeError(
                    "Self-benchmark measurement evidence has no shared protocol: "
                    f"rank={dp_rank} benchmark_id={benchmark_id}"
                )
            wall_times.append(float(fpm.get("wall_time", 0.0)))
        expected_wall_time = max(wall_times, default=0.0)
        if group.get("wall_time") != expected_wall_time:
            raise RuntimeError(
                "Self-benchmark iteration wall time mismatch for "
                f"benchmark_id={benchmark_id}: "
                f"expected={expected_wall_time} actual={group.get('wall_time')}"
            )
        if gpu_complete:
            # The slowest rank, as for the wall time: max() returns one of the floats unchanged.
            expected_gpu_time = max(gpu_times)
            if group.get(GPU_TIME_KEY) != expected_gpu_time:
                raise RuntimeError(
                    "Self-benchmark iteration gpu time mismatch for "
                    f"benchmark_id={benchmark_id}: "
                    f"expected={expected_gpu_time} actual={group.get(GPU_TIME_KEY)}"
                )
        elif GPU_TIME_KEY in group:
            raise RuntimeError(
                "Self-benchmark iteration group carries gpu_time without complete GPU timing: "
                f"benchmark_id={benchmark_id}"
            )
        groups_by_id[benchmark_id] = group

    expected_ids = sorted(groups_by_id)
    if expected_ids != list(range(1, len(expected_ids) + 1)):
        raise RuntimeError(f"Self-benchmark ids are not a contiguous 1-based sequence: {expected_ids}")
    if completed_points_per_rank != len(expected_ids):
        raise RuntimeError(
            "Self-benchmark completed coverage does not match iteration groups: "
            f"coverage={completed_points_per_rank} groups={len(expected_ids)}"
        )

    measured_iteration_seconds = sum(float(group.get("wall_time", 0.0)) for group in reference_groups)
    measured_gpu_iteration_seconds = (
        sum(float(group[GPU_TIME_KEY]) for group in reference_groups) if gpu_complete else None
    )
    rank_timings: list[tuple[int, dict]] = []

    for dp_rank, path, data in rank_data:
        data_status = validate_benchmark_rank_payload(data, path)
        if data_status != reference_status:
            raise RuntimeError(
                f"Self-benchmark status mismatch at {path}: expected={reference_status} actual={data_status}"
            )
        if data.get("coverage") != reference_coverage:
            raise RuntimeError(
                f"Self-benchmark coverage mismatch at {path}: "
                f"expected={reference_coverage} actual={data.get('coverage')}"
            )
        if data.get("stop_reason") != reference.get("stop_reason"):
            raise RuntimeError(f"Self-benchmark stop reason mismatch at {path}")
        if data.get("run_id") != run_id:
            raise RuntimeError(
                f"Self-benchmark run_id mismatch at {path}: expected={run_id} actual={data.get('run_id')}"
            )
        if data.get("grid_digest") != grid_digest:
            raise RuntimeError(
                f"Self-benchmark grid mismatch at {path}: expected={grid_digest} actual={data.get('grid_digest')}"
            )
        if reference_engine is not None and not _engine_degraded(data.get("engine")):
            data_engine_identity = _benchmark_engine_identity(data) or {}
            if data_engine_identity != reference_engine:
                mismatched = sorted(
                    key
                    for key in set(data_engine_identity) | set(reference_engine)
                    if data_engine_identity.get(key) != reference_engine.get(key)
                )
                # The two dicts can differ (`!=`) even when every key's
                # .get() agrees, e.g. a top-level key present-with-None on
                # one rank and absent on the other: .get() returns None
                # either way, so no single key explains it. Name the whole
                # block instead of indexing into a possibly empty list.
                field = mismatched[0] if mismatched else "<top-level key set>"
                raise RuntimeError(
                    f"Self-benchmark engine provenance mismatch at {path}: "
                    f"field={field} "
                    f"reference_rank={reference_engine_rank}: the ranks of "
                    "one run must share an engine configuration"
                )
        recorded_rank = data.get("dp", {}).get("rank")
        if recorded_rank != dp_rank:
            raise RuntimeError(
                f"Self-benchmark rank metadata mismatch at {path}: expected={dp_rank} actual={recorded_rank}"
            )
        if data.get("dp", {}).get("size") != global_size:
            raise RuntimeError(
                f"Self-benchmark global DP size mismatch at {path}: "
                f"expected={global_size} actual={data.get('dp', {}).get('size')}"
            )
        if data.get("iteration_groups") != reference_groups:
            raise RuntimeError(f"Self-benchmark synchronized iteration groups differ at {path}")

        timing = data.get("timing")
        if not isinstance(timing, dict):
            raise RuntimeError(f"Self-benchmark rank {dp_rank} is missing timing")
        started_at = timing.get("started_at")
        completed_at = timing.get("completed_at")
        elapsed_seconds = timing.get("benchmark_elapsed_seconds")
        measured_seconds = timing.get("measured_iteration_seconds")
        if not isinstance(started_at, str) or not isinstance(completed_at, str):
            raise RuntimeError(f"Self-benchmark rank {dp_rank} has invalid timing timestamps")
        if not isinstance(elapsed_seconds, (int, float)) or not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise RuntimeError(f"Self-benchmark rank {dp_rank} has invalid elapsed timing")
        if (
            not isinstance(measured_seconds, (int, float))
            or not math.isfinite(measured_seconds)
            or not math.isclose(
                measured_seconds,
                measured_iteration_seconds,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
        ):
            raise RuntimeError(
                f"Self-benchmark rank {dp_rank} measured timing does not match the synchronized iteration groups"
            )
        if measured_seconds > elapsed_seconds + 1e-12:
            raise RuntimeError(f"Self-benchmark rank {dp_rank} measured timing exceeds elapsed timing")
        measured_gpu_seconds = timing.get(MEASURED_GPU_SECONDS_KEY)
        if measured_gpu_iteration_seconds is None:
            if measured_gpu_seconds is not None:
                raise RuntimeError(
                    f"Self-benchmark rank {dp_rank} records measured GPU timing without complete GPU timing"
                )
        else:
            if (
                type(measured_gpu_seconds) not in (int, float)
                or not math.isfinite(measured_gpu_seconds)
                or not math.isclose(
                    measured_gpu_seconds,
                    measured_gpu_iteration_seconds,
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                )
            ):
                raise RuntimeError(
                    f"Self-benchmark rank {dp_rank} measured GPU timing does not match "
                    "the synchronized iteration groups"
                )
            if measured_gpu_seconds > elapsed_seconds + 1e-12:
                raise RuntimeError(f"Self-benchmark rank {dp_rank} measured GPU timing exceeds elapsed timing")
        rank_timings.append((dp_rank, timing))

        results_by_id: dict[int, dict] = {}
        for result in data.get("results", []):
            point = result.get("point", {})
            benchmark_id = point.get("benchmark_id")
            if "kv_seed_regime" in result:
                regimes[(dp_rank, benchmark_id)] = result["kv_seed_regime"]
            if benchmark_id in results_by_id:
                raise RuntimeError(f"Self-benchmark rank {dp_rank} has duplicate benchmark_id={benchmark_id}")
            results_by_id[benchmark_id] = result
        if sorted(results_by_id) != expected_ids:
            raise RuntimeError(
                f"Self-benchmark rank {dp_rank} has a different id set: "
                f"expected={expected_ids} actual={sorted(results_by_id)}"
            )

        for benchmark_id in expected_ids:
            result = results_by_id[benchmark_id]
            group = groups_by_id[benchmark_id]
            if result.get("point") != group.get("point"):
                raise RuntimeError(f"Self-benchmark point mismatch for benchmark_id={benchmark_id} on rank {dp_rank}")
            fpms = result.get("fpms") or []
            if len(fpms) != 1:
                raise RuntimeError(
                    f"Self-benchmark rank {dp_rank} must have exactly one FPM for benchmark_id={benchmark_id}"
                )
            fpm = fpms[0]
            if fpm.get("counter_id") != benchmark_id:
                raise RuntimeError(
                    "Self-benchmark FPM counter mismatch: "
                    f"rank={dp_rank} benchmark_id={benchmark_id} "
                    f"counter_id={fpm.get('counter_id')}"
                )
            if fpm.get("dp_rank") != dp_rank:
                raise RuntimeError(
                    f"Self-benchmark FPM rank mismatch: file_rank={dp_rank} fpm_rank={fpm.get('dp_rank')}"
                )
            group_fpms = group["rank_results"][dp_rank]["fpms"]
            if fpms != group_fpms:
                raise RuntimeError(
                    "Self-benchmark local result differs from synchronized group: "
                    f"rank={dp_rank} benchmark_id={benchmark_id}"
                )

    flattened_results: list[dict] = []
    for benchmark_id in expected_ids:
        group = groups_by_id[benchmark_id]
        canonical_point = group["point"]
        for rank_result in group["rank_results"]:
            dp_rank = rank_result["dp_rank"]
            fpms = copy.deepcopy(rank_result["fpms"])
            point = copy.deepcopy(canonical_point)
            point["dp_rank"] = dp_rank
            entry: dict = {"point": point, "fpms": fpms}
            if (dp_rank, benchmark_id) in regimes:
                entry["kv_seed_regime"] = regimes[(dp_rank, benchmark_id)]
            flattened_results.append(entry)

    merged = copy.deepcopy(reference)
    if any_engine_present:
        if _engine_degraded(reference.get("engine")) and reference_engine_block is not None:
            # The reference rank's own capture failed or was absent, but
            # another rank's did not: reseed the merged block from that rank
            # instead of losing the provenance the run did capture.
            merged["engine"] = copy.deepcopy(reference_engine_block)
        merged_engine = merged.get("engine")
        if isinstance(merged_engine, dict) and isinstance(merged_engine.get("parallel"), dict):
            # The merged document describes every rank, so a single rank's
            # own DP rank would be a lie here.
            merged_engine["parallel"]["data_parallel_rank"] = None
        if engine_capture_errors:
            logger.warning(
                "Self-benchmark engine provenance capture failed or was "
                "absent on rank(s) %s; the merged artifact's engine "
                "provenance is unverified across ranks",
                ", ".join(sorted(engine_capture_errors, key=int)),
            )
            if not isinstance(merged_engine, dict):
                merged_engine = {}
                merged["engine"] = merged_engine
            merged_engine["capture_errors"] = engine_capture_errors
    merged["artifact_type"] = "merged"
    merged["dp"] = {
        "ranks": global_ranks,
        "source_ranks": source_ranks,
        "managed_size": len(source_ranks),
        "global_size": global_size,
    }
    merged["rank_files"] = [str(path) for _, path, _ in rank_data]
    merged["merged_output_path"] = str(merged_path)
    if isinstance(merged.get("engine"), dict):
        # The post-run worker probe (attach_engine_resolved) writes its replies
        # to a sidecar instead of rewriting the artifacts. Its path sits next to
        # merged_output_path, outside the engine block, which stays free of
        # per-run paths.
        merged["worker_probe_path"] = str(benchmark_worker_probe_path(merged_path))
    merged["results"] = flattened_results
    merged["iteration_groups"] = copy.deepcopy(reference_groups)
    if has_execution_evidence:
        merged.pop("warmup_evidence", None)
        merged["rank_warmup_evidence"] = {
            str(rank): copy.deepcopy(
                warmup_ledgers.get(
                    rank,
                    {
                        "status": "unavailable",
                        "records": [],
                        "reason": "rank_artifact_not_loaded",
                    },
                )
            )
            for rank in global_ranks
        }
    if any(GPU_TIMING_DIAGNOSTICS_KEY in data for _, _, data in rank_data):
        # Counters of one rank's iteration tracker and flush steps: kept per rank, like the warm-up ledgers.
        merged.pop(GPU_TIMING_DIAGNOSTICS_KEY, None)
        merged[f"rank_{GPU_TIMING_DIAGNOSTICS_KEY}"] = {
            str(rank): copy.deepcopy(data.get(GPU_TIMING_DIAGNOSTICS_KEY)) for rank, _, data in rank_data
        }
    _, slowest_timing = max(
        rank_timings,
        key=lambda item: float(item[1]["benchmark_elapsed_seconds"]),
    )
    merged["timing"] = copy.deepcopy(slowest_timing)
    merged["timing"]["benchmark_elapsed_seconds"] = max(
        float(timing["benchmark_elapsed_seconds"]) for _, timing in rank_timings
    )
    merged["timing"]["measured_iteration_seconds"] = measured_iteration_seconds
    if measured_gpu_iteration_seconds is not None:
        merged["timing"][MEASURED_GPU_SECONDS_KEY] = measured_gpu_iteration_seconds
    merged["timing"]["rank_benchmark_elapsed_seconds"] = {
        str(rank): float(timing["benchmark_elapsed_seconds"]) for rank, timing in rank_timings
    }
    merged["coverage"] = {
        "expected_points": expected_points_per_rank * global_size,
        "completed_points": completed_points_per_rank * global_size,
        "skipped_points": skipped_points_per_rank * global_size,
    }
    merged["skipped_points"] = copy.deepcopy(reference.get("skipped_points", []))
    return merged


def write_json_atomic(path: Path, data: dict) -> None:
    tmp_path = Path(f"{path}.tmp")
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, path)


def _worker_probe_responses(results: Any) -> list[dict]:
    """Keep every reply, including malformed or duplicate worker evidence."""
    responses = []
    identities: dict[tuple[int, int], list[int]] = {}
    # A malformed top-level result is itself evidence; it is not an empty RPC.
    for index, result in enumerate(results if isinstance(results, list) else [results]):
        issues = []
        try:
            response = json.loads(json.dumps(result, allow_nan=False))
        except (TypeError, ValueError) as error:
            response = {
                "unserializable_type": type(result).__name__,
                "repr": repr(result),
            }
            issues.append(f"non-JSON response: {type(error).__name__}")
        if not isinstance(result, dict):
            issues.append("response is not an object")
        else:
            for field in ("dp_rank", "worker_rank", "tp_rank"):
                if type(result.get(field)) is not int or result[field] < 0:
                    issues.append(f"missing or invalid {field}")
            for field in ("pp_rank", "pcp_rank"):
                local_rank = result.get(field)
                if local_rank is not None and (type(local_rank) is not int or local_rank < 0):
                    issues.append(f"invalid {field}")
            backends = result.get("attention_backends")
            if not isinstance(backends, dict) or any(
                not isinstance(layer, str) or not isinstance(name, str) or not name for layer, name in backends.items()
            ):
                issues.append("invalid attention_backends")
            for field in ("mla_prefill_backend", "cudagraph_mode_resolved"):
                if result.get(field) is not None and not isinstance(result[field], str):
                    issues.append(f"invalid {field}")
            sizes = result.get("cudagraph_capture_sizes_resolved")
            if not isinstance(sizes, list) or any(type(size) is not int or size < 1 for size in sizes):
                issues.append("invalid cudagraph_capture_sizes_resolved")
            if not issues:
                identity = (result["dp_rank"], result["worker_rank"])
                identities.setdefault(identity, []).append(index)
        responses.append({"rpc_index": index, "response": response, "issues": issues})
    for indices in identities.values():
        if len(indices) > 1:
            for index in indices:
                responses[index]["issues"].append("duplicate (dp_rank, worker_rank)")
    return responses


def _apply_engine_resolved(document: dict, responses: list[dict], failure: str | None) -> None:
    """Attach labelled post-run evidence without extending the RPC's scope."""
    engine = document.get("engine")
    if not isinstance(engine, dict):
        return
    parallel = engine.get("parallel") or {}
    dp = document.get("dp") or {}
    rank = dp.get("rank", parallel.get("data_parallel_rank"))
    expected_ranks = [rank] if type(rank) is int else dp.get("ranks")
    if not isinstance(expected_ranks, list):
        expected_ranks = None
    tp_size = parallel.get("tensor_parallel_size")
    pp_size = parallel.get("pipeline_parallel_size")
    pcp_size = parallel.get("prefill_context_parallel_size")
    topology: tuple[int, int, int] | None = None
    if (
        type(tp_size) is int
        and tp_size > 0
        and type(pp_size) is int
        and pp_size > 0
        and type(pcp_size) is int
        and pcp_size > 0
    ):
        topology = (tp_size, pcp_size, pp_size)
    expected_workers_per_dp = math.prod(topology) if topology is not None else None
    scoped_responses = copy.deepcopy(responses)
    workers = []
    slots: dict[tuple[int, int, int, int], list[dict]] = {}
    for entry in scoped_responses:
        response = entry["response"]
        if entry["issues"]:
            continue
        if expected_ranks is not None and response["dp_rank"] not in expected_ranks:
            continue
        if topology is not None:
            tp_size, pcp_size, pp_size = topology
            worker_rank = response["worker_rank"]
            expected_tp = worker_rank % tp_size
            expected_pcp = (worker_rank // tp_size) % pcp_size
            expected_pp = (worker_rank // (tp_size * pcp_size)) % pp_size
            if (
                response["tp_rank"] != expected_tp
                or response.get("pp_rank") != expected_pp
                or response.get("pcp_rank") != expected_pcp
            ):
                entry["issues"].append("worker ranks disagree with TP/PCP/PP topology")
                continue
            slot = (response["dp_rank"], expected_tp, expected_pcp, expected_pp)
            slots.setdefault(slot, []).append(entry)
        workers.append(entry)
    for entries in slots.values():
        if len(entries) > 1:
            for entry in entries:
                entry["issues"].append("duplicate (dp_rank, tp_rank, pcp_rank, pp_rank)")
    workers = [entry for entry in workers if not entry["issues"]]
    observed = [entry["response"] for entry in workers]
    observed_ranks = sorted({response["dp_rank"] for response in observed})
    complete = (
        expected_ranks is not None
        and expected_workers_per_dp is not None
        and len(observed) == len(expected_ranks) * expected_workers_per_dp
        and not any(entry["issues"] for entry in scoped_responses)
        and not any(response.get("capture_errors") for response in observed)
    )
    disagreements = []
    # PP stages own different layers. Only compare backend choices for a
    # layer that more than one worker actually observed.
    layer_backends: dict[str, set[str]] = {}
    for response in observed:
        for layer, name in response["attention_backends"].items():
            layer_backends.setdefault(layer, set()).add(name)
    if any(len(names) > 1 for names in layer_backends.values()):
        disagreements.append("attention_backends")
    for field in (
        "mla_prefill_backend",
        "cudagraph_mode_resolved",
        "cudagraph_capture_sizes_resolved",
    ):
        values = [response[field] for response in observed if response.get(field) is not None]
        if values and any(value != values[0] for value in values[1:]):
            disagreements.append(field)
    if failure:
        resolution = failure
    elif not observed:
        resolution = "worker_probe_unobserved"
    elif disagreements:
        resolution = "worker_probe_mixed"
    else:
        resolution = "worker_probe" if complete else "worker_probe_partial"
    engine["worker_probe"] = {
        "schema_version": 1,
        "scope": "post_collection_collective_rpc",
        "responses": scoped_responses,
        "coverage": {
            "scope": "artifact_workers",
            "expected_dp_ranks": expected_ranks,
            "expected_workers_per_dp": expected_workers_per_dp,
            "observed_workers": [
                {
                    key: response.get(key)
                    for key in (
                        "dp_rank",
                        "worker_rank",
                        "tp_rank",
                        "pp_rank",
                        "pcp_rank",
                    )
                }
                for response in observed
            ],
            "missing_dp_ranks": (
                sorted(set(expected_ranks) - set(observed_ranks)) if expected_ranks is not None else None
            ),
            "complete": complete,
        },
        "disagreements": disagreements,
        "error": failure,
    }
    # Keep the legacy field as a representative, explicitly labelled with
    # its actual worker identity. It never substitutes for an unobserved DP rank.
    engine["resolved"] = copy.deepcopy(observed[0]) if observed else None
    engine["resolved_scope"] = "representative_worker" if observed else None
    engine["resolution"] = resolution
    attention = engine.get("attention")
    if not isinstance(attention, dict):
        return
    names = sorted({name for response in observed for name in response["attention_backends"].values()})
    attention["backend_resolved"] = names[0] if len(names) == 1 else None
    prefill_names = {response.get("mla_prefill_backend") for response in observed}
    attention["mla_prefill_backend_resolved"] = next(iter(prefill_names)) if len(prefill_names) == 1 else None
    attention["resolution"] = "worker_probe_mixed" if len(names) > 1 else resolution


def _engine_probe_view(engine: dict) -> dict:
    """The fields ``_apply_engine_resolved`` sets on one ``engine`` block."""
    view = {field: engine.get(field) for field in ("resolved", "resolved_scope", "resolution", "worker_probe")}
    attention = engine.get("attention")
    if isinstance(attention, dict):
        view["attention"] = {
            field: attention.get(field)
            for field in (
                "backend_resolved",
                "mla_prefill_backend_resolved",
                "resolution",
            )
        }
    return view


def _worker_probe_sidecar(merged: dict, responses: list[dict], failure: str | None) -> dict:
    """Probe evidence for the merged artifact and for each contributing rank.

    A rank's view is what ``_apply_engine_resolved`` would record for that
    rank, built without reading its artifact. The merge verified that the
    non-degraded ranks' startup ``engine`` blocks match except for the DP
    rank, so the merged block with that rank's DP rank stands in for each of
    them. A rank listed in ``engine.capture_errors`` uses the merged block's
    TP/PP/PCP sizes, which every DP rank of one launcher shares; the
    per-reply topology check rejects replies that contradict them. A rank's
    view never claims another DP rank's observation.
    """
    engine = merged["engine"]
    parallel = engine.get("parallel")
    source_ranks = (merged.get("dp") or {}).get("source_ranks") or []
    ranks: dict[str, dict] = {}
    for dp_rank, rank_file in zip(source_ranks, merged.get("rank_files") or [], strict=False):
        rank_engine: dict = {
            "parallel": {
                **(parallel if isinstance(parallel, dict) else {}),
                "data_parallel_rank": dp_rank,
            }
        }
        if isinstance(engine.get("attention"), dict):
            rank_engine["attention"] = {}
        # "ranks" keeps the DP filter on this rank even if dp_rank is not an int.
        _apply_engine_resolved(
            {"engine": rank_engine, "dp": {"rank": dp_rank, "ranks": [dp_rank]}},
            responses,
            failure,
        )
        ranks[str(dp_rank)] = {
            "rank_file": rank_file,
            **_engine_probe_view(rank_engine),
        }
    return {
        "schema": WORKER_PROBE_SIDECAR_SCHEMA,
        "schema_version": 1,
        "run_id": merged.get("run_id"),
        "merged_output_path": merged.get("merged_output_path"),
        "rank_files": list(merged.get("rank_files") or []),
        "merged": _engine_probe_view(engine),
        "ranks": ranks,
    }


def _warn_provenance_write_failed(path: object) -> None:
    logger.warning("Could not record engine provenance in %s", path, exc_info=True)


async def attach_engine_resolved(
    merged: dict,
    engine_client: Any,
    *,
    worker_extension_installed: bool = True,
    user_worker_extension_cls: str | None = None,
) -> None:
    """Keep all answers to one bounded, post-collection worker probe.

    The probe is ``FpmBenchmarkWorkerExtension.fpm_engine_probe``, called by
    name in every model worker through ``engine_client.collective_rpc``. The
    workers have it only when they load one of the benchmark's extension
    classes (``worker_extension_installed``): under a user's own
    ``--worker-extension-cls`` the RPC is not sent and the skip is recorded
    instead. The RPC may cover only one DP engine. Missing workers are
    unobserved, never inferred from another worker's configuration. The
    answers update the in-memory merged document and are written to one
    sidecar next to the merged artifact; the rank and merged artifacts on disk
    are neither read nor rewritten. Probe, sidecar, and recording errors are
    logged, never raised: they must not discard the valid measurements already
    on disk or keep the launcher from shutting the engine down.
    """
    if not isinstance(merged.get("engine"), dict):
        return

    def record(responses: list[dict], failure: str | None) -> None:
        _apply_engine_resolved(merged, responses, failure)
        merged_output_path = merged.get("merged_output_path")
        if not merged_output_path:
            return
        sidecar_path: Path | None = None
        try:
            sidecar_path = benchmark_worker_probe_path(Path(merged_output_path))
            write_json_atomic(sidecar_path, _worker_probe_sidecar(merged, responses, failure))
        except Exception:
            # Name the sidecar once its path is known, else the value that broke it.
            _warn_provenance_write_failed(sidecar_path or merged_output_path)

    try:
        if not worker_extension_installed:
            # The call would fail in every worker, and vLLM logs each failure at ERROR.
            logger.warning(
                "Skipping the engine provenance probe of the model workers after "
                "the self-benchmark: --worker-extension-cls is %s, not a worker "
                "extension of the self-benchmark; the worker probe sidecar records "
                "no resolved worker configuration",
                user_worker_extension_cls,
            )
            record(
                [],
                f"probe_skipped: worker extension not installed ({user_worker_extension_cls})",
            )
            return
        # Bounded here too: collective_rpc's timeout only covers the engine core's
        # wait for the workers, not ours for the engine core.
        results = await asyncio.wait_for(
            engine_client.collective_rpc("fpm_engine_probe", timeout=ENGINE_PROBE_TIMEOUT_SECONDS),
            timeout=ENGINE_PROBE_TIMEOUT_SECONDS,
        )
        responses = _worker_probe_responses(results)
        failure = None
        if not responses or all(entry["issues"] for entry in responses):
            failure = "probe_failed: no valid worker probe responses"
        record(responses, failure)
    except Exception as error:
        # Not re-raised: provenance is best effort and must not block the
        # shutdown. The catch is broad because vLLM raises a bare Exception when
        # a worker call fails.
        # A bare TimeoutError's str() is empty, and it is the single most
        # likely production failure (a dead or wedged engine) -- the
        # exception type name keeps the recorded reason from being useless.
        resolution = f"probe_failed: {type(error).__name__}: {error}"
        logger.warning("Engine provenance probe failed: %s", resolution, exc_info=True)
        try:
            record([], resolution)
        except Exception:
            # Best effort: the launcher must still get to shut the engine down.
            logger.warning("Could not record the engine provenance probe failure", exc_info=True)


class BenchmarkEngineError(RuntimeError):
    """The engine ended while the launcher was waiting for the rank files."""


def benchmark_output_paths(bench_cfg: dict, vllm_config: Any) -> tuple[list[int], list[Path], Path]:
    """The DP ranks this launcher owns, their rank files and its merged file."""
    base_path = Path(os.environ.get(ENV_FPM_BENCHMARK_OUTPUT_PATH, bench_cfg["output_path"]))
    dp_start, dp_size = get_dp_range_for_worker(vllm_config)
    dp_ranks = list(range(dp_start, dp_start + dp_size))
    rank_paths = [benchmark_rank_path(base_path, dp_rank) for dp_rank in dp_ranks]
    return dp_ranks, rank_paths, benchmark_merged_path(base_path, dp_start)


def remove_stale_outputs(bench_cfg: dict, vllm_config: Any) -> list[Path]:
    """Delete the result files an earlier run left at this launcher's own paths, and nothing else.

    Call it before the engine is built. The wait below takes a rank file that
    exists for the result of this run, and the scheduler writes its file only
    at the end, so a file left by an earlier run would be read in its place.
    Returns the paths that were deleted.
    """
    _, rank_paths, merged_path = benchmark_output_paths(bench_cfg, vllm_config)
    removed = []
    for stale_path in (*rank_paths, merged_path, benchmark_worker_probe_path(merged_path)):
        try:
            stale_path.unlink()
        except FileNotFoundError:
            continue
        removed.append(stale_path)
    return removed


def failed_rank_file_errors(paths: list[Path]) -> list[str]:
    """``<file name>: <error>`` for every one of these rank files that records a failed run."""
    found = []
    for path in paths:
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("status") == "failed" and data.get("error"):
            found.append(f"{path.name}: {data['error']}")
    return found


# What the validation and the merge raise for a file that is JSON and does not have the form of a rank artifact.
# ``OverflowError`` is what a JSON integer beyond the range of a float raises where a number is checked.
_MALFORMED_ERRORS = (AttributeError, IndexError, KeyError, OverflowError, TypeError)


class BenchmarkMalformedError(RuntimeError):
    """The rank files are JSON and do not have the form of a rank artifact.

    The validation and the merge raise the same exception types for a mistake of their own, so the cause is
    kept as ``__cause__``: its traceback tells the two apart.
    """


def _malformed(error: BaseException, rank_paths: list[Path]) -> BenchmarkMalformedError:
    """The failure of a run whose rank files do not have the form of a rank artifact, with where it was found."""
    frames = traceback.extract_tb(error.__traceback__)
    where = f" ({frames[-1].name}, line {frames[-1].lineno})" if frames else ""
    return BenchmarkMalformedError(
        f"Self-benchmark results at {[str(path) for path in rank_paths]} do not have the form of a rank artifact: "
        f"{type(error).__name__}: {error}{where}"
    )


async def wait_and_load_benchmark(
    bench_cfg: dict,
    vllm_config: Any,
    *,
    engine_failure: Callable[[], str | None] | None = None,
    require_gpu_timing: bool = False,
    launcher_facts: dict | None = None,
) -> dict:
    """Wait for benchmark result files and aggregate across DP ranks.

    ``engine_failure`` is asked in every poll while a rank file is missing. It
    returns None while the engine lives and a description once it has ended;
    the wait then raises ``BenchmarkEngineError`` instead of waiting for files
    that nothing can write any more.

    ``require_gpu_timing`` is for a run that must not end on the host clock:
    every rank file must then carry a complete ``gpu_timing`` block, and no
    merged file is written otherwise. ``launcher_facts`` is written as the
    ``launcher`` entry into every rank file that was accepted and then into
    the merged file. The rank files of a run that validation or the merge
    refuses stay as the scheduler wrote them. An error or a stop while the
    entry and the merged file are being written can leave rank files that
    already carry the entry, and no merged file.

    An engine that ended with a rank file missing raises
    ``BenchmarkEngineError``; its text names the error of every rank file
    that is there and records a failed run. Rank files that are JSON and do
    not have the form of a rank artifact raise ``BenchmarkMalformedError``,
    a ``RuntimeError`` as a file that does not validate raises.
    """
    timeout = int(bench_cfg.get("timeout", 900))

    dp_ranks, rank_paths, merged_path = benchmark_output_paths(bench_cfg, vllm_config)
    # The merged artifact written below names the probe sidecar's path, so a
    # sidecar left by an earlier run must not survive to pass for this run's.
    for stale_path in (merged_path, benchmark_worker_probe_path(merged_path)):
        try:
            stale_path.unlink()
        except FileNotFoundError:
            pass

    logger.info(
        "Waiting for benchmark to complete (files: %s, timeout: %ds)...",
        rank_paths,
        timeout,
    )

    deadline = _time.monotonic() + timeout
    hard_deadline = deadline + BENCHMARK_SOFT_TIMEOUT_GRACE_SECONDS
    timeout_warning_emitted = False
    while True:
        missing_paths = [path for path in rank_paths if not path.exists()]
        if not missing_paths:
            break
        now = _time.monotonic()
        if now > deadline:
            if not timeout_warning_emitted:
                logger.warning(
                    "Self-benchmark exceeded the %ds soft timeout; waiting up to "
                    "%ds for the current profiling iteration, rank cleanup, and "
                    "partial result write. Missing: %s",
                    timeout,
                    BENCHMARK_SOFT_TIMEOUT_GRACE_SECONDS,
                    missing_paths,
                )
                timeout_warning_emitted = True
            if now > hard_deadline:
                raise TimeoutError(
                    "Self-benchmark did not publish results within the soft "
                    f"timeout plus {BENCHMARK_SOFT_TIMEOUT_GRACE_SECONDS}s cleanup "
                    f"grace. Missing: {missing_paths}"
                )
        failure = engine_failure() if engine_failure is not None else None
        if failure is not None:
            # The scheduler writes its file before its process ends, so the
            # files are looked for once more before the run is given up.
            missing_paths = [path for path in rank_paths if not path.exists()]
            if not missing_paths:
                break
            # A rank that failed wrote its own file before its process ended; its reason is the cause.
            failed = failed_rank_file_errors([path for path in rank_paths if path.exists()])
            detail = f". Failed rank files: {'; '.join(failed)}" if failed else ""
            raise BenchmarkEngineError(
                f"The engine ended before the self-benchmark published its results: {failure}. "
                f"Missing: {missing_paths}{detail}"
            )
        await asyncio.sleep(0.1)

    rank_data: list[tuple[int, Path, dict]] = []
    try:
        for dp_rank, p in zip(dp_ranks, rank_paths, strict=True):
            with open(p) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise RuntimeError(f"Self-benchmark results at {p} are not a JSON object but {type(data).__name__}")
            validate_benchmark_rank_payload(data, p)
            if require_gpu_timing and gpu_timing_status(data, p) != GPU_TIMING_COMPLETE:
                block = data.get(GPU_TIMING_KEY)
                raise RuntimeError(
                    f"Self-benchmark results at {p} carry no complete GPU timing although "
                    f"CUDA-event timing was required: {GPU_TIMING_KEY}={block!r}"
                )
            rank_data.append((dp_rank, p, data))
        merged = merge_benchmark_rank_results(rank_data, merged_path)
    except _MALFORMED_ERRORS as error:
        # A file that is JSON and no rank artifact is a failed run, like a file that does not validate.
        raise _malformed(error, rank_paths) from error

    if launcher_facts is not None:
        # The rank files first, so that a reader who finds the merged file finds the entry in every file of
        # the run. Nothing else changes in a rank file: it is written back as it was read.
        for _, p, data in rank_data:
            data[LAUNCHER_KEY] = copy.deepcopy(launcher_facts)
            write_json_atomic(p, data)
        merged[LAUNCHER_KEY] = copy.deepcopy(launcher_facts)
    write_json_atomic(merged_path, merged)

    if merged.get("status") == "partial":
        logger.warning(
            "Self-benchmark soft timeout returned partial results: coverage=%s.",
            merged.get("coverage"),
        )

    logger.info(
        "Benchmark complete, %d rank-points across %d rank(s); merged results: %s",
        len(merged.get("results", [])),
        len(rank_paths),
        merged_path,
    )
    return merged


def build_failed_rank_artifact(
    *,
    mode: str,
    run_id: str,
    dp_rank: int,
    dp_size: int,
    reason: str,
    started_at: str,
    completed_at: str,
    elapsed_seconds: float,
    config: dict | None = None,
    producer: dict | None = None,
) -> dict:
    """The rank artifact the launcher writes for a run that failed without one from the scheduler.

    It has the envelope keys of a scheduler-written rank artifact that readers
    look at before they accept one (status, validity, run identity, mode,
    coverage, timing), with no point and no measurement, and ``error`` and
    ``errors`` carry the launcher's reason. ``producer`` holds what the
    launcher knows about the run and says that the launcher wrote the file.
    """
    producer_block: dict = {"name": PRODUCER_NAME, "artifact_format": ARTIFACT_FORMAT, "written_by": "launcher"}
    if producer:
        producer_block.update({key: value for key, value in producer.items() if key not in producer_block})
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "rank",
        "status": STATUS_FAILED,
        "valid": False,
        "usable": False,
        "stop_reason": None,
        "timing_valid": False,
        "run_id": run_id,
        "grid_digest": None,
        "timing": {
            "started_at": started_at,
            "completed_at": completed_at,
            "benchmark_elapsed_seconds": elapsed_seconds,
            "measured_iteration_seconds": 0.0,
        },
        "dp": {"rank": dp_rank, "size": dp_size},
        "coverage": {"expected_points": 0, "completed_points": 0, "skipped_points": 0},
        "config": {"mode": mode, **{key: value for key, value in (config or {}).items() if key != "mode"}},
        "results": [],
        "iteration_groups": [],
        "skipped_points": [],
        "missing_phases": [],
        "error": reason,
        "errors": [reason],
        "producer": producer_block,
    }


def write_failed_rank_artifacts(payloads: list[tuple[Path, dict]]) -> tuple[list[Path], list[Path]]:
    """Write each failed rank artifact unless a file is at its path already.

    A file that is there is the scheduler's own account of the run (or, before
    the launcher has cleared its paths, the result of an earlier run), and it
    is never replaced. Returns ``(written, kept)``.
    """
    written, kept = [], []
    for path, payload in payloads:
        if path.exists() or path.is_symlink():
            kept.append(path)
            continue
        write_json_atomic(path, payload)
        written.append(path)
    return written, kept
