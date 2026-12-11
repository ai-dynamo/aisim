# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host reader and publication of the rank artifacts of AISim's vLLM self-benchmark.

The artifacts are typed in, never written by an engine. They start from the rank artifacts that the tests of
Dynamo's producer build (test_fpm_forward.py), with the measurement records of test_fpm_measurement_evidence.py,
and then take what AISim's producer writes differently: a producer block with a name, no Dynamo version, and the
GPU-timing keys.

Order of the tests: artifacts without the new keys, which must read and publish as before; artifacts with them,
whose GPU time is published; then every refusal.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import json
import logging
import math
import re
import shutil
from pathlib import Path

import pytest

# The reader and the publication are AISim's. An interpreter that holds vLLM and no AISim package, as the one the
# scheduler tests of the launcher run in, skips this module.
pytest.importorskip("aisim_core")

from collector.fpm_forward import native_artifact, runner
from collector.fpm_forward.config import POINT_SOURCE_AISIM_VLLM
from collector.fpm_forward.database import (
    POWER_WINDOW_MEASUREMENT_POLICY,
    SINGLE_SAMPLE_MEASUREMENT_POLICY,
    VLLM_PREFIX_SEED_MEDIAN_POLICY,
    VLLM_SELFBENCH_CUDA_POLICY,
    aggregate_cell,
    validate_formal_database_commit,
    write_formal_database,
)
from collector.fpm_forward.measurement_evidence import (
    GLM_PRODUCER_PROTOCOL,
    compare_measurements,
    extract_measurement_evidence,
)
from collector.fpm_forward.native_artifact import (
    GLM_TIMING_BOUNDARY,
    VLLMBENCH_PRODUCER_NAME,
    validate_native_collection,
)
from collector.fpm_forward.runtime import vllmbench_artifact, vllmbench_timing

import aisim_core
from aisim_core.data.fpm_library import NATIVE_CUDA_POLICIES, FpmLibraryMetadataV7, check_effective_measurement_policy
from aisim_core.sdk.engine import EngineHandle
from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS
from aisim_core.sdk.operations.fpm_forward import _CELL_MATCH_COLUMNS
from aisim_core.sdk.perf_database import PerfDatabase

from .test_fpm_dense_synthetic_kv import _dense_cell, _gate_skipped
from .test_fpm_forward import _synthetic_decode_cell, _synthetic_plan_and_cell
from .test_fpm_measurement_evidence import _add_measurement_protocol

pytestmark = pytest.mark.unit

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

_WARM = {"enabled": True, "warm_eligible": True, "skip_reason": None}
# The columns of a host-clock row of a cell without an execution identity and without power, as published before
# the GPU-timing keys existed. A GPU-timed row adds _CUDA_COLUMNS.
_HOST_CLOCK_COLUMNS = {
    "cell_id",
    "model_path",
    "system",
    "backend",
    "backend_version",
    "runtime_backend_version",
    "weight_quantization",
    "gemm_quant_mode",
    "moe_quant_mode",
    "fmha_quant_mode",
    "fmha_resolution",
    "comm_quant_mode",
    "kv_cache_dtype",
    "parallel_strategy",
    "tp",
    "pp",
    "dp",
    "moe_tp",
    "moe_ep",
    "cp",
    "moe_backend",
    "attention_backend",
    "enable_wideep",
    "enable_eplb",
    *EXECUTION_COLUMNS,
    "workload_kind",
    "batch_size",
    "total_prefill_tokens",
    "total_kv_read_tokens",
    "partition_policy",
    "kv_seed_regime",
    "latency_ms",
    "global_warmup_iterations",
    "warmup_repeats",
    "measurement_repeats",
    "measurement_policy",
    "model_support_level",
    "model_template_id",
    "model_template_version",
    "aic_database_version",
    "source_plan_sha256",
    "collector_attempt_id",
    "runtime_run_id",
    "runtime_grid_digest",
    "input_text_sha256",
    "input_token_ids_sha256",
    "input_tokenizer_revision",
}
_CUDA_COLUMNS = {"timing_scope", "measurement_reduction", "source_sample_count"}


# ---------------------------------------------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------------------------------------------


def _edit(cell_dir, action, *, rank=None):
    """Apply ``action`` to the rank artifacts of a cell, or to the one of ``rank``."""
    for path in sorted((cell_dir / "raw").glob("pod-*/benchmark*.json")):
        payload = json.loads(path.read_text())
        if rank is None or payload["dp"]["rank"] == rank:
            action(payload)
            path.write_text(json.dumps(payload))


def _retained(payload):
    """Every copy of a retained FPM in a rank artifact: its own rows, then each rank of each group."""
    for row in payload["results"]:
        yield row["point"], row["fpms"][0]
    for group in payload["iteration_groups"]:
        for result in group["rank_results"]:
            yield group["point"], result["fpms"][0]


def _sum_groups(payload, key, total_key):
    """Write the maximum over the ranks into every group and the sum of the groups into the run timing."""
    total = 0.0
    for group in payload["iteration_groups"]:
        group[key] = max(result["fpms"][0][key] for result in group["rank_results"])
        total += group[key]
    payload["timing"][total_key] = total


def _add_records(payload):
    """Give a plain rank artifact the measurement records and the engine block that Dynamo's producer writes."""
    regimes = {"kvwarm_real_kv": "real_kv", "kvwarm_fake_fallback": "fake_fallback"}
    for row in payload["results"]:
        stamps = [regimes[reason] for reason in row["point"]["sample_reasons"] if reason in regimes]
        row.setdefault("kv_seed_regime", stamps[0] if stamps else "not_applicable")
    payload["engine"] = {
        "scheduler": {"async_scheduling": False},
        "versions": {"vllm": "0.24.0", "vllm_build_commit": None, "dynamo": "1.8.0", "python": "3.12.11"},
    }
    payload["limits"] = {"block_size": 16, "max_model_len": 4096}
    payload["cudagraph"] = {"mode": "FULL_AND_PIECEWISE", "capture_sizes": [4, 272]}
    payload["recurrent_state"] = {"initialization": "unchanged", "policy": None, "uniform_bound": None}
    _add_measurement_protocol(payload)


def _set_steps(payload, benchmark_id, walls, *, expected=None):
    """Give one decode point the raw steps of a multi-step estimate: an admission step, then steady steps.

    ``expected`` is the number of steps the point asked for, the number of ``walls`` unless given. Two steps are
    reduced to the last one, more to the upper median of the steady steps that ran.
    """
    expected = expected or len(walls)
    method = "last_step" if expected == 2 else "adjacent_upper_median"
    indices = [len(walls) - 1] if expected == 2 else list(range(1, len(walls)))
    for point, fpm in _retained(payload):
        if point["benchmark_id"] != benchmark_id:
            continue
        measurement = fpm["benchmark_measurement"]
        first = measurement["raw_fpms"][0]
        raw = []
        for index, wall in enumerate(walls):
            sample = copy.deepcopy(first)
            sample["wall_time"] = wall
            record = sample["benchmark_sample"]
            start = record["timing"]["start_monotonic"] + index
            record["sample_index"] = index
            record["forward_index"] += index
            record["timing"] = {
                "basis": "schedule_to_output" if index == 0 else "inter_output",
                "start_monotonic": start,
                "end_monotonic": start + wall,
            }
            raw.append(sample)
        measurement["raw_fpms"] = raw
        measurement["expected_internal_samples"] = expected
        measurement["estimate"] = {"method": method, "raw_sample_indices": indices}
        fpm["wall_time"] = sorted(walls[index] for index in indices)[len(indices) // 2]
    _sum_groups(payload, "wall_time", "measured_iteration_seconds")


def _gpu_block(status="complete", *, requested="auto", reason=None):
    return {
        "requested": requested,
        "status": status,
        "reason": reason,
        "source": "vllm_iteration_record",
        "timing_scope": "model_step_cuda",
        "clock": "cuda_event",
        "span": "execute_model_start_to_sample_tokens_return",
    }


def _as_vllmbench(payload, *, status="complete", requested="auto", reason=None, gpu=None, ratio=0.5):
    """Apply what AISim's producer writes differently from Dynamo's to a rank artifact with measurement records.

    With ``complete`` every raw sample gets a GPU time, ``ratio`` times its wall time or the values of
    ``gpu[(benchmark_id, rank)]``, and the iteration record it came from; the retained FPM gets the estimate, the
    groups the maximum over the ranks, and the run the sum of the groups.
    """
    # The block of runtime/vllmbench_types.py, bench_producer_block, on the vLLM of the test provenance.
    payload["producer"] = {
        "name": VLLMBENCH_PRODUCER_NAME,
        "artifact_format": 1,
        "written_by": "scheduler",
        "scheduler": "vllmbench_scheduler.VllmBenchScheduler",
        "vllm_version": "0.24.0",
        "tested_versions": ["0.34.0", "0.35.0"],
        "vllm_version_tested": False,
    }
    payload["engine"]["versions"].pop("dynamo")
    payload["gpu_timing"] = _gpu_block(status, requested=requested, reason=reason)
    if status != "complete":
        return
    position = {row["point"]["benchmark_id"]: index for index, row in enumerate(payload["results"])}
    for point, fpm in _retained(payload):
        measurement = fpm["benchmark_measurement"]
        seconds = (gpu or {}).get((point["benchmark_id"], measurement["dp_rank"]))
        times = []
        for index, raw in enumerate(measurement["raw_fpms"]):
            gpu_time = seconds[index] if seconds else raw["wall_time"] * ratio
            raw["gpu_time"] = gpu_time
            raw["benchmark_sample"]["gpu_timing"] = {
                "iteration_index": 16 * position[point["benchmark_id"]] + index,
                "elapsed_ms": gpu_time * 1000.0,
            }
            times.append(gpu_time)
        indices = measurement["estimate"]["raw_sample_indices"]
        fpm["gpu_time"] = sorted(times[index] for index in indices)[len(indices) // 2]
    _sum_groups(payload, "gpu_time", "measured_gpu_iteration_seconds")


def _aisim_cell(plan, cell):
    """The cell as a plan of AISim's vLLM producer holds it.

    The reader holds the producer of a rank artifact against the point source of its cell, so the artifact of
    AISim's producer reads only for a cell that was planned for it.
    """
    cell = dataclasses.replace(cell, point_source=POINT_SOURCE_AISIM_VLLM)
    plan.cells = (cell,)
    return cell


def _prefill_cell(tmp_path, **vllmbench):
    """The two-rank prefill cell of the Dynamo tests with measurement records, as AISim's producer writes it."""
    plan, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    _edit(cell_dir, _add_records)
    _edit(cell_dir, lambda payload: _as_vllmbench(payload, **vllmbench))
    return plan, _aisim_cell(plan, cell), cell_dir


def _decode_cell(tmp_path, *, markers=("kvwarm_real_kv",), steps=None, **vllmbench):
    """The one-rank decode cell of the Dynamo tests with measurement records, as AISim's producer writes it.

    ``steps`` is ``(walls, expected)`` for the raw steps of the last point.
    """
    plan, cell, cell_dir = _synthetic_decode_cell(tmp_path, kvwarm=_WARM, markers=markers)
    _edit(cell_dir, _add_records)
    if steps is not None:
        _edit(cell_dir, lambda payload: _set_steps(payload, len(markers), steps[0], expected=steps[1]))
    _edit(cell_dir, lambda payload: _as_vllmbench(payload, **vllmbench))
    return plan, _aisim_cell(plan, cell), cell_dir


def _own(payload, position=0):
    """The retained FPM of a rank's own result row."""
    return payload["results"][position]["fpms"][0]


def _raw(payload, position=0, sample=0):
    return _own(payload, position)["benchmark_measurement"]["raw_fpms"][sample]


def _publish(tmp_path, plan, rows):
    return write_formal_database(plan, rows, systems_root=tmp_path / "systems")


def _clocked(plan, timing_source):
    """The stand-in plan as a plan of AISim's vLLM producer that freezes ``timing_source`` as its clock."""
    plan.options.timing_source = timing_source
    return plan


def _summary(plan, cell, cell_dir):
    """The record the runner keeps of a collected cell, from the files of the cell."""
    return runner._runtime_collection_summary(cell, cell_dir / "raw", plan=plan)


# ---------------------------------------------------------------------------------------------------------------
# Artifacts without the new keys read and publish as before
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("records", [False, True], ids=["plain", "with-measurement-records"])
def test_dynamo_artifact_without_the_new_keys_reads_and_publishes_as_before(tmp_path, records):
    plan, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    if records:
        _edit(cell_dir, _add_records)

    collection = validate_native_collection(cell, cell_dir / "raw")

    assert collection.gpu_timing is None
    assert collection.gpu_timed is False
    (measurement,) = collection.points
    assert measurement.rank_wall_times == ((0, 0.004), (1, 0.006))
    assert measurement.rank_gpu_times is None
    assert measurement.rank_gpu_sample_counts is None

    (row,) = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    assert set(row) == _HOST_CLOCK_COLUMNS
    assert row["latency_ms"] == pytest.approx(6.0)
    assert (row["measurement_policy"], row["warmup_repeats"], row["measurement_repeats"]) == (
        SINGLE_SAMPLE_MEASUREMENT_POLICY,
        0,
        1,
    )

    parquet, metadata, skipped = _publish(tmp_path, plan, [row])
    sidecar = json.loads(metadata.read_text())
    assert skipped == ()
    assert (sidecar["schema_version"], sidecar["measurement_policy"]) == (7, SINGLE_SAMPLE_MEASUREMENT_POLICY)
    assert "timing_scope" not in sidecar
    assert set(pq.read_table(parquet).column_names) == _HOST_CLOCK_COLUMNS
    assert validate_formal_database_commit(parquet, metadata, plan)["row_count"] == 1


def test_dynamo_evidence_without_the_new_keys_is_unchanged(tmp_path):
    _plan, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    _edit(cell_dir, _add_records)
    collection = validate_native_collection(cell, cell_dir / "raw")

    evidence = extract_measurement_evidence(cell_dir / "raw", collection)

    assert evidence["status"] == "recorded"
    assert "gpu_timing" not in evidence
    assert "gpu_execution_time" in evidence["unobserved"]
    (point,) = evidence["points"].values()
    assert point["wall_time_seconds"] == 0.006
    assert "gpu_time_seconds" not in point
    other = copy.deepcopy(evidence)
    other["runtime_run_id"] = "another-run"
    comparison = compare_measurements(evidence, other, point_key=next(iter(evidence["points"])))
    assert comparison["status"] == "comparable"
    assert comparison["reasons"] == []


@pytest.mark.parametrize("records", [False, True], ids=["plain", "with-measurement-records"])
def test_the_collection_summary_of_a_dynamo_artifact_keeps_its_keys(tmp_path, records, caplog):
    plan, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    if records:
        _edit(cell_dir, _add_records)
    caplog.set_level(logging.WARNING, logger="collector.fpm_forward.runner")

    assert validate_native_collection(cell, cell_dir / "raw").producer_vllm_version_tested is None
    # No producer block, so nothing says whether the release was a tested one: the summary has the keys it had.
    assert _summary(plan, cell, cell_dir) == {
        "measured_point_count": 1,
        "measured_batch_size_axis_count": 1,
        "measured_kv_read_axis_count": 1,
        "native_kv_seed_regime_counts": {"not_applicable" if records else "unreported": 1},
        "measured_new_token_axis_count": 1,
    }
    assert caplog.messages == []


def test_a_producer_block_without_a_name_is_not_read_for_a_plain_vllm_cell(tmp_path):
    # The GLM-5.3-Flash adapter of Dynamo's producer writes such a block; only the rule of its own cells reads it.
    plan, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    _edit(cell_dir, lambda payload: payload.update(producer={"vllm_package_version": "0.24.0"}))

    (row,) = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")

    assert row["measurement_policy"] == SINGLE_SAMPLE_MEASUREMENT_POLICY
    assert row["latency_ms"] == pytest.approx(6.0)


# ---------------------------------------------------------------------------------------------------------------
# Artifacts with the new keys: the GPU time is published
# ---------------------------------------------------------------------------------------------------------------


def test_gpu_timed_cell_reads_the_gpu_time_beside_the_wall_time(tmp_path):
    _plan, cell, cell_dir = _prefill_cell(tmp_path, gpu={(1, 0): [0.003], (1, 1): [0.0025]})

    collection = validate_native_collection(cell, cell_dir / "raw")

    assert collection.gpu_timed is True
    assert collection.gpu_timing == _gpu_block()
    assert collection.artifact_schema_version == 2
    (measurement,) = collection.points
    # The host clock of the same estimate is kept: rank 1 is the slowest on it, rank 0 on the GPU.
    assert measurement.rank_wall_times == ((0, 0.004), (1, 0.006))
    assert measurement.rank_gpu_times == ((0, 0.003), (1, 0.0025))
    assert measurement.rank_gpu_sample_counts == ((0, 1), (1, 1))
    assert collection.rank_timings == ((0, 1.0, 0.006), (1, 2.0, 0.006))


def test_gpu_timed_cell_publishes_the_gpu_time_under_the_selfbench_policy(tmp_path):
    plan, cell, cell_dir = _prefill_cell(tmp_path, gpu={(1, 0): [0.003], (1, 1): [0.0025]})

    (row,) = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")

    assert set(row) == _HOST_CLOCK_COLUMNS | _CUDA_COLUMNS
    # The maximum over the ranks of the GPU time, not of the wall time (6.0 ms).
    assert row["latency_ms"] == pytest.approx(3.0)
    assert row["measurement_policy"] == VLLM_SELFBENCH_CUDA_POLICY == "vllm_selfbench_ar_model_step_cuda_v1"
    assert row["timing_scope"] == "model_step_cuda"
    assert (row["measurement_reduction"], row["source_sample_count"]) == ("single_sample", 1)
    assert type(row["source_sample_count"]) is int
    assert (row["warmup_repeats"], row["measurement_repeats"], row["global_warmup_iterations"]) == (0, 1, 0)
    assert row["kv_seed_regime"] == "n/a"


def test_gpu_timed_pair_has_the_sidecar_and_row_form_of_the_native_cuda_policies(tmp_path):
    plan, cell, cell_dir = _prefill_cell(tmp_path)
    rows = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")

    parquet, metadata, skipped = _publish(tmp_path, plan, rows)

    assert skipped == ()
    sidecar = json.loads(metadata.read_text())
    assert (sidecar["schema_version"], sidecar["backend"]) == (7, "vllm")
    assert (sidecar["measurement_policy"], sidecar["timing_scope"]) == (VLLM_SELFBENCH_CUDA_POLICY, "model_step_cuda")
    assert (sidecar["warmup_repeats"], sidecar["measurement_repeats"]) == (0, 1)
    # The sidecar model and the policy check of the table library, which the loader's admission mirrors.
    FpmLibraryMetadataV7.model_validate(sidecar)
    check_effective_measurement_policy(sidecar, system=plan.system, backend="vllm", backend_version="0.24.0")
    schema = pq.read_table(parquet).schema
    for name in ("measurement_policy", "timing_scope", "measurement_reduction"):
        assert pa.types.is_string(schema.field(name).type)
    assert pa.types.is_int64(schema.field("source_sample_count").type)
    assert pa.types.is_float64(schema.field("latency_ms").type)
    committed = validate_formal_database_commit(parquet, metadata, plan)
    assert committed["row_count"] == 1
    # Publishing the same rows again leaves the pair as it is.
    sealed = parquet.read_bytes()
    _publish(tmp_path, plan, rows)
    assert parquet.read_bytes() == sealed


@pytest.mark.parametrize(
    ("walls", "expected", "gpu", "latency_ms", "reduction", "count", "wall_time"),
    [
        # Admission step, then the steady step that is kept.
        ([0.05, 0.02], 2, [0.04, 0.012], 12.0, "single_sample", 1, 0.02),
        # Upper median of three steady steps. On the GPU the median step is the last one, on the host clock the
        # one before it: the reduction is applied to each clock by itself.
        ([0.05, 0.020, 0.021, 0.022], 4, [0.04, 0.013, 0.011, 0.012], 12.0, "actual_upper_median", 3, 0.021),
        ([0.05, 0.020, 0.022], 4, [0.04, 0.011, 0.013], 13.0, "actual_upper_median", 2, 0.022),
        # A point that asked for three steady steps and ran one: the median of one step is that step.
        ([0.05, 0.02], 4, [0.04, 0.012], 12.0, "single_sample", 1, 0.02),
    ],
    ids=["last-step", "median-of-three", "median-of-two", "median-of-one"],
)
def test_decode_estimate_applies_the_reduction_to_the_gpu_time(
    tmp_path, walls, expected, gpu, latency_ms, reduction, count, wall_time
):
    plan, cell, cell_dir = _decode_cell(tmp_path, steps=(walls, expected), gpu={(1, 0): gpu})

    collection = validate_native_collection(cell, cell_dir / "raw")
    (measurement,) = collection.points
    assert measurement.rank_wall_times == ((0, wall_time),)
    assert measurement.rank_gpu_sample_counts == ((0, count),)

    (row,) = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    assert row["latency_ms"] == pytest.approx(latency_ms)
    assert (row["measurement_reduction"], row["source_sample_count"]) == (reduction, count)
    assert row["kv_seed_regime"] == "real_kv"
    # The evidence reader accepts the same artifact, with its host-clock intervals.
    evidence = extract_measurement_evidence(cell_dir / "raw", collection)
    (point,) = evidence["points"].values()
    assert point["gpu_time_seconds"] == pytest.approx(latency_ms / 1000.0)
    assert point["wall_time_seconds"] == wall_time


def test_gpu_timed_decode_rows_keep_every_kv_seed_regime(tmp_path):
    # The policy admits the regimes of the self-benchmark, so a point the warm-up chain did not reach is published
    # with its marker, as it is on the host clock.
    plan, cell, cell_dir = _decode_cell(tmp_path, markers=("kvwarm_real_kv", "kvwarm_fake_fallback"))

    rows = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")

    by_kv = sorted(rows, key=lambda row: row["total_kv_read_tokens"])
    assert [row["kv_seed_regime"] for row in by_kv] == ["real_kv", "fake_fallback"]
    assert [row["latency_ms"] for row in by_kv] == pytest.approx([5.0, 10.0])
    assert {row["measurement_policy"] for row in rows} == {VLLM_SELFBENCH_CUDA_POLICY}
    parquet, metadata, _skipped = _publish(tmp_path, plan, rows)
    validate_formal_database_commit(parquet, metadata, plan, required_cells=(cell,))


@pytest.mark.parametrize(
    ("status", "requested", "reason"),
    [
        ("unavailable", "auto", "vllm_version_below_0.35.0"),
        ("unavailable", "auto", "gate:collect_stats"),
        ("unavailable", "host", "disabled_by_flag"),
        ("invalid", "auto", "iteration_index_gap:expected=12,got=14"),
    ],
    ids=["old-vllm", "gate", "host-flag", "invalid"],
)
def test_host_clock_run_of_the_aisim_producer_publishes_as_the_dynamo_artifact(tmp_path, status, requested, reason):
    dynamo_plan, dynamo_cell, dynamo_dir = _synthetic_plan_and_cell(tmp_path / "dynamo")
    dynamo_rows = aggregate_cell(dynamo_plan, dynamo_cell, dynamo_dir, expected_attempt_id="attempt")
    plan, cell, cell_dir = _prefill_cell(tmp_path / "aisim", status=status, requested=requested, reason=reason)

    collection = validate_native_collection(cell, cell_dir / "raw")
    rows = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")

    assert collection.gpu_timed is False
    assert collection.gpu_timing == _gpu_block(status, requested=requested, reason=reason)
    assert collection.points[0].rank_gpu_times is None
    # Row for row what the Dynamo artifact of the same measurement publishes: wall time, single-sample policy.
    assert rows == dynamo_rows
    assert rows[0]["latency_ms"] == pytest.approx(6.0)


def _rank_blocks(blocks):
    """Give the rank file of each rank its own ``gpu_timing`` block.

    ``blocks[rank]`` holds the arguments of ``_gpu_block``, or None for a rank file without the block.
    """

    def edit(payload):
        block = blocks[payload["dp"]["rank"]]
        payload.pop("gpu_timing", None)
        if block is not None:
            payload["gpu_timing"] = _gpu_block(**block)

    return edit


# The reasons, by rank, of a two-rank attention-DP group under ``auto`` in which one rank had no GPU timing when
# the ranks exchanged their capacity, before the first step. That rank gives its own reason. Its peer gave GPU
# timing up for the group and names the rank (runtime/vllmbench_scheduler.py). Both end as ranks that never timed
# on the GPU. In the last group neither rank had GPU timing, each for a reason of its own. No group gives the
# reason of an older vLLM on one rank alone: ``_unavailable_group`` writes the reason text and nothing else, and
# rank files that name two releases are refused whatever their blocks say.
_GROUPS_WITHOUT_GPU_TIMING = {
    "rank-0-gate": {0: "gate:collect_stats", 1: "rank 0: gpu_timing_unavailable"},
    "rank-1-gate": {0: "rank 1: gpu_timing_unavailable", 1: "gate:collect_stats"},
    "rank-1-details-gate": {0: "rank 1: gpu_timing_unavailable", 1: "gate:enable_logging_iteration_details"},
    "both-ranks": {0: "gate:enable_logging_iteration_details", 1: "gate:collect_stats"},
}


def _unavailable_group(reasons):
    return _rank_blocks({rank: {"status": "unavailable", "reason": reason} for rank, reason in reasons.items()})


@pytest.mark.parametrize("reasons", list(_GROUPS_WITHOUT_GPU_TIMING.values()), ids=list(_GROUPS_WITHOUT_GPU_TIMING))
def test_ranks_that_never_timed_on_the_gpu_publish_the_wall_time_whatever_reason_each_gives(tmp_path, reasons):
    dynamo_plan, dynamo_cell, dynamo_dir = _synthetic_plan_and_cell(tmp_path / "dynamo")
    dynamo_rows = aggregate_cell(dynamo_plan, dynamo_cell, dynamo_dir, expected_attempt_id="attempt")
    plan, cell, cell_dir = _prefill_cell(tmp_path / "aisim", status="unavailable", reason="disabled_by_flag")

    # The rank files without the block first: nothing names a request or a status, and the wall time is read.
    _edit(cell_dir, _rank_blocks({0: None, 1: None}))
    assert validate_native_collection(cell, cell_dir / "raw").gpu_timing is None
    assert aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt") == dynamo_rows

    # Then the block of each rank: one request and one status, and a reason of its own.
    _edit(cell_dir, _unavailable_group(reasons))
    collection = validate_native_collection(cell, cell_dir / "raw")

    assert collection.gpu_timed is False
    # The lowest rank answers for the collection, with its own reason.
    assert collection.gpu_timing == _gpu_block("unavailable", reason=reasons[0])
    (measurement,) = collection.points
    assert measurement.rank_wall_times == ((0, 0.004), (1, 0.006))
    assert measurement.rank_gpu_times is None
    assert measurement.rank_gpu_sample_counts is None
    # Row for row what the Dynamo artifact of the same measurement publishes: the maximum over the ranks of the
    # wall time, whichever rank had no GPU timing of its own, under the single-sample policy.
    rows = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    assert rows == dynamo_rows
    (row,) = rows
    assert set(row) == _HOST_CLOCK_COLUMNS
    assert row["latency_ms"] == pytest.approx(6.0)
    assert row["measurement_policy"] == SINGLE_SAMPLE_MEASUREMENT_POLICY == "dynamo_native_single_sample_v1"
    evidence = extract_measurement_evidence(cell_dir / "raw", collection)
    assert evidence["gpu_timing"] == collection.gpu_timing
    assert "gpu_execution_time" in evidence["unobserved"]
    (point,) = evidence["points"].values()
    assert point["wall_time_seconds"] == 0.006
    assert "gpu_time_seconds" not in point

    # A plan that freezes ``auto`` takes the cell as it takes any cell that ended on the host clock, when the
    # cell is collected and when it is published.
    _clocked(plan, "auto")
    assert _summary(plan, cell, cell_dir)["measured_point_count"] == 1
    assert aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt") == rows
    parquet, metadata, skipped = _publish(tmp_path, plan, rows)
    sidecar = json.loads(metadata.read_text())
    assert skipped == ()
    assert (sidecar["schema_version"], sidecar["measurement_policy"]) == (7, SINGLE_SAMPLE_MEASUREMENT_POLICY)
    assert "timing_scope" not in sidecar
    assert set(pq.read_table(parquet).column_names) == _HOST_CLOCK_COLUMNS
    assert validate_formal_database_commit(parquet, metadata, plan, required_cells=(cell,))["row_count"] == 1


@pytest.mark.parametrize("planned", ["cuda-event", "host"])
def test_ranks_that_never_timed_on_the_gpu_are_refused_by_a_plan_that_freezes_another_clock(tmp_path, planned):
    # The launcher of such a plan is started with that clock: under ``cuda-event`` the group fails in its pod, and
    # under ``host`` no rank asks for GPU timing. Rank files that name ``auto`` are not those of the plan.
    plan, cell, cell_dir = _prefill_cell(tmp_path, status="unavailable", reason="disabled_by_flag")
    _edit(cell_dir, _unavailable_group(_GROUPS_WITHOUT_GPU_TIMING["rank-1-gate"]))
    validate_native_collection(cell, cell_dir / "raw")
    _clocked(plan, planned)
    message = (
        "^fpm-test does not match the clock of its plan: its rank files were collected with the timing source "
        f"'auto', and the plan freezes {planned!r} \\(--fpm-timing-source\\); collect the cell again from the plan$"
    )

    with pytest.raises(ValueError, match=message):
        _summary(plan, cell, cell_dir)
    with pytest.raises(ValueError, match=message):
        aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")


@pytest.mark.parametrize("pod_provenance", ["one-release", "release-of-each-pod"])
@pytest.mark.parametrize("old_rank", [0, 1])
def test_rank_files_of_two_vllm_releases_are_refused_with_the_reasons_such_ranks_give(
    tmp_path, old_rank, pod_provenance
):
    # A rank on a vLLM without GPU timing names the release as its reason, and a peer on 0.35.0 gives GPU timing up
    # for it, so the blocks of the two agree. They are not the rank files of one cell: its ranks run one release,
    # the one of the Collector provenance. ``old_rank`` stays on the release of the test provenance.
    new_rank = 1 - old_rank
    reasons = {old_rank: "vllm_version_below_0.35.0", new_rank: f"rank {old_rank}: gpu_timing_unavailable"}
    # The groups that publish hold the reason of the release on every rank or on none.
    for group in _GROUPS_WITHOUT_GPU_TIMING.values():
        assert len({reason == reasons[old_rank] for reason in group.values()}) == 1
    plan, cell, cell_dir = _prefill_cell(tmp_path, status="unavailable", reason="disabled_by_flag")
    _edit(cell_dir, _unavailable_group(reasons))
    _edit(cell_dir, _another_vllm, rank=new_rank)
    if pod_provenance == "one-release":
        message = (
            "^native producer.vllm_version of producer 'aisim_vllmbench' differs from the Collector provenance "
            f"runtime: expected '0.24.0', found '0.35.0': .*/pod-{new_rank}/benchmark[^/]*$"
        )
    else:
        # The provenance of each pod names the release installed in it.
        path = cell_dir / "raw" / f"pod-{new_rank}" / "collector-provenance.json"
        provenance = json.loads(path.read_text())
        provenance["runtime"]["backend_version"] = "0.35.0"
        path.write_text(json.dumps(provenance))
        message = "^Collector provenance differs across pods: .*/pod-1/collector-provenance.json$"

    with pytest.raises(ValueError, match=message):
        validate_native_collection(cell, cell_dir / "raw")
    with pytest.raises(ValueError, match=message):
        aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")


@pytest.mark.parametrize(
    ("requested", "enabled", "reason", "invalid_reason", "status"),
    [
        ("auto", True, None, None, "complete"),
        ("cuda-event", True, None, None, "complete"),
        ("auto", False, "vllm_version_below_0.35.0", None, "unavailable"),
        ("host", False, "disabled_by_flag", None, "unavailable"),
        ("auto", True, None, "iteration_index_gap:expected=3,got=5", "invalid"),
    ],
    ids=["complete", "required", "old-vllm", "host-flag", "invalid"],
)
def test_reader_accepts_the_gpu_timing_block_the_runtime_builds(
    tmp_path, requested, enabled, reason, invalid_reason, status
):
    # The runtime modules are staged into the pod and the reader does not import them: this holds the two together.
    assert VLLMBENCH_PRODUCER_NAME == vllmbench_artifact.PRODUCER_NAME
    assert dict(native_artifact._GPU_TIMING_IDENTITY) == vllmbench_artifact.GPU_TIMING_IDENTITY
    assert set(vllmbench_artifact.GPU_TIMING_STATUSES) == native_artifact._GPU_TIMING_STATUSES
    assert set(vllmbench_artifact.GPU_TIMING_REQUESTS) == native_artifact._GPU_TIMING_REQUESTS
    decision = vllmbench_timing.TimingDecision(requested=requested, enabled=enabled, reason=reason)
    block = vllmbench_timing.gpu_timing_block(decision, invalid_reason=invalid_reason)
    _plan, cell, cell_dir = _prefill_cell(tmp_path, status=status, requested=requested, reason=block["reason"])
    _edit(cell_dir, lambda payload: payload.update(gpu_timing=block))

    collection = validate_native_collection(cell, cell_dir / "raw")

    assert collection.gpu_timing == block
    assert collection.gpu_timed is (status == "complete")
    assert vllmbench_timing.gpu_time_seconds(3.0) == 0.003


def _function(path, name):
    """The syntax tree of the one function or method ``name`` in the source file ``path``."""
    (found,) = [
        node
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == name
    ]
    return found


def _strings(node):
    return {item.value for item in ast.walk(node) if isinstance(item, ast.Constant) and isinstance(item.value, str)}


def _assigned(path, function, variable):
    """Every string literal that ``function`` of the source file ``path`` assigns to ``variable``."""
    return {
        name
        for node in ast.walk(_function(path, function))
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == variable for target in node.targets)
        for name in _strings(node.value)
    }


def _compared(path, function, subject):
    """Every string literal that ``function`` of the source file ``path`` compares the expression ``subject`` with."""
    subject = ast.dump(ast.parse(subject, mode="eval").body)
    return {
        name
        for node in ast.walk(_function(path, function))
        if isinstance(node, ast.Compare) and ast.dump(node.left) == subject
        for comparator in node.comparators
        for name in _strings(comparator)
    }


def test_the_pod_merge_and_the_reader_know_the_reductions_and_the_bases_that_the_scheduler_writes():
    # The names of ``estimate.method`` and of ``timing.basis`` are typed in three files: the scheduler writes
    # them, the merge of the pod and the reader check them. The scheduler imports vLLM, so its names are read from
    # its source, and so are the names that the two checks compare with.
    merge = Path(vllmbench_artifact.__file__)
    scheduler = merge.with_name("vllmbench_scheduler.py")
    reader = Path(native_artifact.__file__)
    reductions = _assigned(scheduler, "_bench_save_current_point", "reduction")
    bases = _assigned(scheduler, "_update_from_output", "timing_basis")

    assert reductions == {"single_step", "last_step", "adjacent_upper_median"}
    assert bases == {"schedule_to_output", "inter_output"}
    assert _compared(merge, "_validate_execution_measurement", "method") == reductions
    assert _compared(merge, "_validate_execution_measurement", 'timing.get("basis")') == bases
    assert _compared(reader, "_estimate_sample_indices", "method") == reductions
    assert _compared(reader, "_forward_interval", 'timing.get("basis")') == bases
    assert _compared(reader, "_enclosing_host_interval", 'timing.get("basis")') == {"schedule_to_output"}
    # The reader reduces under each of the names and reads an interval of either basis, and of no other name.
    shapes = [(expected, raw) for expected in range(1, 5) for raw in range(1, expected + 1)]
    for method in sorted(reductions):
        assert any(native_artifact._estimate_sample_indices(method, *shape) is not None for shape in shapes), method
    assert all(native_artifact._estimate_sample_indices("upper_median", *shape) is None for shape in shapes)
    interval = {"start_monotonic": 1.0, "end_monotonic": 1.5}
    for basis in sorted(bases):
        assert native_artifact._forward_interval({"basis": basis, **interval}, 0.5) == (1.0, 1.5)
    with pytest.raises(ValueError, match="^benchmark_sample has invalid timing basis$"):
        native_artifact._forward_interval({"basis": "output_to_output", **interval}, 0.5)


def test_evidence_of_a_gpu_timed_cell_reports_the_gpu_time(tmp_path):
    _plan, cell, cell_dir = _prefill_cell(tmp_path)
    collection = validate_native_collection(cell, cell_dir / "raw")

    evidence = extract_measurement_evidence(cell_dir / "raw", collection)

    assert evidence["status"] == "recorded"
    assert evidence["gpu_timing"] == _gpu_block()
    assert "gpu_execution_time" not in evidence["unobserved"]
    assert evidence["measurement_protocol"]["timing_metric"] == "scheduler_wall_time"
    (point,) = evidence["points"].values()
    assert point["wall_time_seconds"] == 0.006
    assert point["gpu_time_seconds"] == 0.003
    sample = point["ranks"]["1"]["raw_fpms"][0]
    assert sample["gpu_time"] == 0.003
    assert sample["benchmark_sample"]["gpu_timing"] == {"iteration_index": 0, "elapsed_ms": pytest.approx(3.0)}
    # The first version of the evidence never listed GPU execution as unobserved and still does not.
    assert (
        "gpu_execution_time"
        not in extract_measurement_evidence(cell_dir / "raw", collection, evidence_version=1)["unobserved"]
    )


def test_evidence_of_a_host_clock_run_keeps_gpu_execution_unobserved(tmp_path):
    _plan, cell, cell_dir = _prefill_cell(tmp_path, status="unavailable", reason="vllm_version_below_0.35.0")
    collection = validate_native_collection(cell, cell_dir / "raw")

    evidence = extract_measurement_evidence(cell_dir / "raw", collection)

    assert evidence["gpu_timing"]["status"] == "unavailable"
    assert "gpu_execution_time" in evidence["unobserved"]
    assert "gpu_time_seconds" not in next(iter(evidence["points"].values()))


def _break_timing_metric(payload):
    payload["measurement_protocol"]["timing_metric"] = "model_step_cuda"


def _break_interval(payload):
    for _point, fpm in _retained(payload):
        fpm["benchmark_measurement"]["raw_fpms"][0]["benchmark_sample"]["timing"]["end_monotonic"] += 0.001


def _break_basis(payload):
    for _point, fpm in _retained(payload):
        fpm["benchmark_measurement"]["raw_fpms"][0]["benchmark_sample"]["timing"]["basis"] = "cuda_event"


def _interval_of_the_gpu_time(payload):
    # A producer that wrote the GPU time into the host interval: the interval must stay that of wall_time.
    for _point, fpm in _retained(payload):
        raw = fpm["benchmark_measurement"]["raw_fpms"][0]
        timing = raw["benchmark_sample"]["timing"]
        timing["end_monotonic"] = timing["start_monotonic"] + raw["gpu_time"]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_break_timing_metric, "unsupported identity, timing, or repetition semantics"),
        (_break_interval, "contradicts its local timing interval"),
        (_break_basis, "invalid timing basis"),
        (_interval_of_the_gpu_time, "contradicts its local timing interval"),
    ],
    ids=["timing-metric", "interval", "basis", "interval-of-the-gpu-time"],
)
def test_host_clock_rules_keep_applying_to_the_wall_time_of_a_gpu_timed_cell(tmp_path, damage, message):
    _plan, cell, cell_dir = _prefill_cell(tmp_path)
    _edit(cell_dir, damage)
    # Publication does not read these records for a plain vLLM cell, with or without a GPU time.
    collection = validate_native_collection(cell, cell_dir / "raw")

    with pytest.raises(ValueError, match=message):
        extract_measurement_evidence(cell_dir / "raw", collection)


def test_comparison_refuses_runs_timed_on_different_clocks(tmp_path):
    _plan, cell, gpu_dir = _prefill_cell(tmp_path / "gpu")
    _plan, _cell, host_dir = _prefill_cell(tmp_path / "host", status="invalid", reason="record 3 arrived late")
    evidence = []
    for cell_dir, run in ((gpu_dir, "run-a"), (host_dir, "run-b"), (gpu_dir, "run-c")):
        found = extract_measurement_evidence(cell_dir / "raw", validate_native_collection(cell, cell_dir / "raw"))
        evidence.append({**found, "runtime_run_id": run})
    key = next(iter(evidence[0]["points"]))

    mixed = compare_measurements(evidence[0], evidence[1], point_key=key)
    same = compare_measurements(evidence[0], evidence[2], point_key=key)

    assert mixed["status"] == "mismatch"
    assert "gpu_timing status differs" in mixed["reasons"]
    assert same["status"] == "comparable"


@pytest.mark.parametrize("tested", [False, True, None], ids=["untested", "tested", "not-said"])
def test_the_collection_summary_says_whether_the_vllm_release_was_a_tested_one(tmp_path, tested, caplog):
    plan, cell, cell_dir = _prefill_cell(tmp_path)

    def says(payload):
        if tested is None:
            del payload["producer"]["vllm_version_tested"]
        else:
            payload["producer"]["vllm_version_tested"] = tested

    _edit(cell_dir, says)
    caplog.set_level(logging.WARNING, logger="collector.fpm_forward.runner")

    assert validate_native_collection(cell, cell_dir / "raw").producer_vllm_version_tested is tested
    summary = _summary(plan, cell, cell_dir)

    # The pod only prints that it goes on with an untested release; the record of the cell keeps the fact.
    assert summary.get("producer_vllm_version_tested") is tested
    assert ("producer_vllm_version_tested" in summary) is (tested is not None)
    if tested is False:
        assert caplog.messages == [
            "FPM fpm-test: vLLM 0.24.0 is not a release AISim's vLLM launcher was tested with "
            "(producer.vllm_version_tested is false in its rank files); the rows carry that release"
        ]
    else:
        assert caplog.messages == []


def test_one_rank_on_an_untested_release_makes_the_collection_untested(tmp_path):
    _plan, cell, cell_dir = _prefill_cell(tmp_path)
    _edit(cell_dir, lambda payload: payload["producer"].update(vllm_version_tested=True))
    _edit(cell_dir, lambda payload: payload["producer"].update(vllm_version_tested=False), rank=1)

    assert validate_native_collection(cell, cell_dir / "raw").producer_vllm_version_tested is False

    _edit(cell_dir, lambda payload: payload["producer"].update(vllm_version_tested="yes"), rank=1)
    with pytest.raises(ValueError, match="must give producer.vllm_version_tested as a boolean: found 'yes'"):
        validate_native_collection(cell, cell_dir / "raw")


@pytest.mark.parametrize(
    ("planned", "block", "policy"),
    [
        # A stand-in plan that names no clock, and with it every plan of another producer: read as before.
        (None, {"requested": "auto"}, VLLM_SELFBENCH_CUDA_POLICY),
        (None, {"requested": "host", "status": "unavailable", "reason": "disabled_by_flag"}, None),
        ("cuda-event", {"requested": "cuda-event"}, VLLM_SELFBENCH_CUDA_POLICY),
        ("host", {"requested": "host", "status": "unavailable", "reason": "disabled_by_flag"}, None),
        # auto may end on either clock.
        ("auto", {"requested": "auto"}, VLLM_SELFBENCH_CUDA_POLICY),
        ("auto", {"requested": "auto", "status": "unavailable", "reason": "gate:collect_stats"}, None),
        ("auto", {"requested": "auto", "status": "invalid", "reason": "record 3 arrived late"}, None),
    ],
    ids=["no-clock-gpu", "no-clock-host", "cuda-event", "host", "auto-complete", "auto-unavailable", "auto-invalid"],
)
def test_a_cell_collected_on_the_clock_of_its_plan_is_published(tmp_path, planned, block, policy):
    plan, cell, cell_dir = _prefill_cell(tmp_path, **block)
    if planned is not None:
        _clocked(plan, planned)

    (row,) = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")

    assert row["measurement_policy"] == (policy or SINGLE_SAMPLE_MEASUREMENT_POLICY)
    assert _summary(plan, cell, cell_dir)["measured_point_count"] == 1
    parquet, metadata, _skipped = _publish(tmp_path, plan, [row])
    assert validate_formal_database_commit(parquet, metadata, plan)["row_count"] == 1


# The reader's own form of a two-rank prefill point that the loader can be asked for: 256 new tokens for 4
# requests. The synthetic point of the Dynamo tests holds 257, which no query per request reaches.
def _even_prefill(payload):
    def walk(node):
        if isinstance(node, dict):
            for key, uneven, even in (
                ("total_prefill_tokens", 257, 256),
                ("sum_prefill_tokens", 257, 256),
                ("padding_tokens", 15, 16),
            ):
                if node.get(key) == uneven:
                    node[key] = even
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(payload)


def _loader(tmp_path, plan, rows):
    """Publish ``rows`` and open the pair with the Rust FPM loader, as tests/unit/sdk/test_fpm_forward.py opens one."""
    systems = tmp_path / "systems"
    parquet, metadata, skipped = write_formal_database(plan, rows, systems_root=systems / "data")
    assert skipped == ()
    validate_formal_database_commit(parquet, metadata, plan)
    shutil.copy(Path(aisim_core.__file__).parent / "systems" / f"{plan.system}.yaml", systems)
    database = PerfDatabase(plan.system, plan.backend, "0.24.0", systems_root=str(systems))
    return json.loads(metadata.read_text()), EngineHandle.for_database(database, systems_path=str(systems))


def _priced_ms(handle, row, interpolation="direct"):
    """What the loader answers for the coordinates of one published row, in milliseconds."""
    spec = {
        "FpmForward": {
            "name": f"fpm_forward_{row['workload_kind']}",
            "phase": row["workload_kind"],
            "model_path": row["model_path"],
            "match_identity": ["" if row[name] is None else str(row[name]) for name in _CELL_MATCH_COLUMNS],
            "dcp_size": None,
            "original_fmha_quant_mode": None,
            "weight_bytes": 0,
            "verify_width": 1,
            "interpolation": interpolation,
            "sol_ops": [],
        }
    }
    batch = row["batch_size"]
    assert row["total_prefill_tokens"] % batch == 0 and row["total_kv_read_tokens"] % batch == 0
    prefill = row["workload_kind"] == "prefill"
    answer = handle.evaluate_ops_json(
        json.dumps([spec]),
        is_context=prefill,
        batch_size=batch,
        s=(row["total_prefill_tokens"] if prefill else row["total_kv_read_tokens"]) // batch,
        prefix=row["total_kv_read_tokens"] // batch if prefill else 0,
    )
    return answer[0][1]


def _even_prefill_cell(tmp_path, **vllmbench):
    plan, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    _edit(cell_dir, _even_prefill)
    _edit(cell_dir, _add_records)
    _edit(cell_dir, lambda payload: _as_vllmbench(payload, **vllmbench))
    return plan, _aisim_cell(plan, cell), cell_dir


def test_the_rust_loader_prices_a_published_gpu_timed_pair_with_the_gpu_time(tmp_path):
    # A two-rank cached prefill point, and a decode cell with one step, a point the warm-up chain did not reach
    # and the upper median of three steady steps.
    plan, prefill, prefill_dir = _even_prefill_cell(tmp_path / "prefill", gpu={(1, 0): [0.003], (1, 1): [0.0025]})
    _plan, decode, decode_dir = _decode_cell(
        tmp_path / "decode",
        markers=("kvwarm_real_kv", "kvwarm_fake_fallback", "kvwarm_real_kv"),
        steps=([0.05, 0.020, 0.021, 0.022], 4),
        gpu={(1, 0): [0.005], (2, 0): [0.018], (3, 0): [0.04, 0.013, 0.011, 0.012]},
    )
    plan.cells = (prefill, decode)
    (prefill_row,) = aggregate_cell(plan, prefill, prefill_dir, expected_attempt_id="attempt")
    decode_rows = sorted(
        aggregate_cell(plan, decode, decode_dir, expected_attempt_id="attempt"),
        key=lambda row: row["total_kv_read_tokens"],
    )
    assert [
        (row["kv_seed_regime"], row["measurement_reduction"], row["source_sample_count"]) for row in decode_rows
    ] == [
        ("real_kv", "single_sample", 1),
        ("fake_fallback", "single_sample", 1),
        ("real_kv", "actual_upper_median", 3),
    ]

    sidecar, handle = _loader(tmp_path, plan, [prefill_row, *decode_rows])

    assert (sidecar["measurement_policy"], sidecar["timing_scope"]) == (VLLM_SELFBENCH_CUDA_POLICY, "model_step_cuda")
    for interpolation in ("direct", "sol"):
        # The maximum over the two ranks of the GPU time, not the 6 ms of the host clock.
        assert prefill_row["latency_ms"] == pytest.approx(3.0)
        assert _priced_ms(handle, prefill_row, interpolation) == pytest.approx(3.0)
        # gpu_time x 1000 of the one step, and of the upper median of the three steady steps.
        assert _priced_ms(handle, decode_rows[0], interpolation) == pytest.approx(0.005 * 1000)
        assert _priced_ms(handle, decode_rows[2], interpolation) == pytest.approx(0.012 * 1000)
    # The row of the point the warm-up chain did not reach is published with its 18 ms. The measured curve of
    # the loader leaves it out and answers from the two real-KV rows beside it.
    assert decode_rows[1]["latency_ms"] == pytest.approx(18.0)
    assert 5.0 < _priced_ms(handle, decode_rows[1], "direct") < 12.0


def test_the_rust_loader_prices_a_dense_gpu_timed_cell_and_a_host_clock_cell(tmp_path):
    # A dense decode cell, whose rows carry the dense-model regime of the self-benchmark.
    plan, cell, cell_dir, _path = _gate_skipped(_dense_cell(tmp_path / "dense"))

    def records(payload):
        engine = payload["engine"]
        _add_records(payload)
        added = payload["engine"]
        payload["engine"] = {**engine, **added, "versions": {**added["versions"], **engine["versions"]}}

    _edit(cell_dir, records)
    _edit(cell_dir, lambda payload: _as_vllmbench(payload, gpu={(1, 0): [0.004], (2, 0): [0.009]}))
    rows = sorted(
        aggregate_cell(plan, _aisim_cell(plan, cell), cell_dir, expected_attempt_id="attempt"),
        key=lambda row: row["total_kv_read_tokens"],
    )
    assert {row["kv_seed_regime"] for row in rows} == {"skip:dense_model_content_insensitive"}
    sidecar, handle = _loader(tmp_path / "dense", plan, rows)
    assert sidecar["measurement_policy"] == VLLM_SELFBENCH_CUDA_POLICY
    assert [_priced_ms(handle, row) for row in rows] == pytest.approx([4.0, 9.0])

    # The same producer on the host clock: the wall time, under the single-sample policy.
    host_plan, host_cell, host_dir = _decode_cell(
        tmp_path / "host",
        markers=("kvwarm_real_kv", "kvwarm_real_kv"),
        status="unavailable",
        requested="host",
        reason="disabled_by_flag",
    )
    host_rows = sorted(
        aggregate_cell(host_plan, host_cell, host_dir, expected_attempt_id="attempt"),
        key=lambda row: row["total_kv_read_tokens"],
    )
    host_sidecar, host_handle = _loader(tmp_path / "host", host_plan, host_rows)
    assert host_sidecar["measurement_policy"] == SINGLE_SAMPLE_MEASUREMENT_POLICY
    assert [_priced_ms(host_handle, row) for row in host_rows] == pytest.approx([10.0, 20.0])


def _evidence(cell, cell_dir, run):
    collection = validate_native_collection(cell, cell_dir / "raw")
    return {**extract_measurement_evidence(cell_dir / "raw", collection), "runtime_run_id": run}


def test_two_runs_that_differ_in_their_flush_steps_alone_are_comparable(tmp_path):
    # A flush step is an extra step that only brings the pending iteration records in. It takes a worker
    # iteration index and no forward index, and how many a run needs depends on when its records arrive.
    markers = ("kvwarm_real_kv", "kvwarm_real_kv", "kvwarm_real_kv")
    _plan, cell, first_dir = _decode_cell(tmp_path / "first", markers=markers)
    _plan, _cell, second_dir = _decode_cell(tmp_path / "second", markers=markers)

    def flushed(steps_per_point):
        def edit(payload):
            payload["gpu_timing_diagnostics"] = {
                "counters": {"issued_steps": 3 + sum(steps_per_point.values())},
                "flush": {
                    "points": len(steps_per_point),
                    "steps": sum(steps_per_point.values()),
                    "steps_per_point": steps_per_point,
                },
            }
            # The worker counts the flush steps of the points before a sample; the scheduler's forward index
            # does not.
            before = 0
            position = {row["point"]["benchmark_id"]: index for index, row in enumerate(payload["results"])}
            for benchmark_id in sorted(position):
                for point, fpm in _retained(payload):
                    if point["benchmark_id"] == benchmark_id:
                        for raw in fpm["benchmark_measurement"]["raw_fpms"]:
                            record = raw["benchmark_sample"]
                            record["gpu_timing"]["iteration_index"] = record["forward_index"] + before
                before += steps_per_point.get(str(benchmark_id), 0)

        return edit

    _edit(first_dir, flushed({"1": 1, "2": 1, "3": 1}))
    _edit(second_dir, flushed({"1": 1, "3": 1}))
    first, second = _evidence(cell, first_dir, "run-a"), _evidence(cell, second_dir, "run-b")

    def recorded(evidence):
        return [
            (sample["benchmark_sample"]["forward_index"], sample["benchmark_sample"]["gpu_timing"]["iteration_index"])
            for point in evidence["points"].values()
            for sample in point["ranks"]["0"]["raw_fpms"]
        ]

    # The two runs issued their recorded steps at the same forward indices and at other worker iterations.
    assert [forward for forward, _iteration in recorded(first)] == [forward for forward, _it in recorded(second)]
    assert recorded(first) != recorded(second)
    assert first["points"].keys() == second["points"].keys() and len(first["points"]) == 3
    for key in first["points"]:
        comparison = compare_measurements(first, second, point_key=key, same_context=True)
        assert (comparison["status"], comparison["reasons"]) == ("comparable", []), key

    # What the comparison does hold: a run whose recorded steps stand at other forward indices, as they would
    # if a flush step took one, is another sample order.
    _plan, _cell, shifted_dir = _decode_cell(tmp_path / "shifted", markers=markers)

    def shift(payload):
        for point, fpm in _retained(payload):
            if point["benchmark_id"] > 1:
                for raw in fpm["benchmark_measurement"]["raw_fpms"]:
                    raw["benchmark_sample"]["forward_index"] += 1

    _edit(shifted_dir, flushed({"1": 1, "2": 1, "3": 1}))
    _edit(shifted_dir, shift)
    shifted = _evidence(cell, shifted_dir, "run-c")
    statuses = [
        compare_measurements(first, shifted, point_key=key, same_context=True)["status"] for key in first["points"]
    ]
    assert sorted(statuses) == ["comparable", "mismatch", "mismatch"]


# ---------------------------------------------------------------------------------------------------------------
# Refusals of the reader
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("planned", "block", "found"),
    [
        ("host", {"requested": "auto"}, "were collected with the timing source 'auto'"),
        ("host", {"requested": "cuda-event"}, "were collected with the timing source 'cuda-event'"),
        ("cuda-event", {"requested": "auto"}, "were collected with the timing source 'auto'"),
        (
            "cuda-event",
            {"requested": "auto", "status": "invalid", "reason": "record 3 arrived late"},
            "were collected with the timing source 'auto'",
        ),
        (
            "cuda-event",
            {"requested": "auto", "status": "unavailable", "reason": "gate:collect_stats"},
            "were collected with the timing source 'auto'",
        ),
        (
            "cuda-event",
            {"requested": "host", "status": "unavailable", "reason": "disabled_by_flag"},
            "were collected with the timing source 'host'",
        ),
        ("auto", {"requested": "cuda-event"}, "were collected with the timing source 'cuda-event'"),
        (
            "auto",
            {"requested": "host", "status": "unavailable", "reason": "disabled_by_flag"},
            "were collected with the timing source 'host'",
        ),
        ("cuda-event", None, "carry no gpu_timing block"),
        ("host", None, "carry no gpu_timing block"),
        ("auto", None, "carry no gpu_timing block"),
    ],
    ids=[
        "host-plan-auto-run",
        "host-plan-gpu-run",
        "gpu-plan-auto-complete",
        "gpu-plan-auto-invalid",
        "gpu-plan-auto-unavailable",
        "gpu-plan-host-run",
        "auto-plan-gpu-run",
        "auto-plan-host-run",
        "gpu-plan-no-block",
        "host-plan-no-block",
        "auto-plan-no-block",
    ],
)
def test_a_cell_collected_on_another_clock_than_its_plan_freezes_is_refused(tmp_path, planned, block, found):
    if block is None:
        plan, cell, cell_dir = _prefill_cell(tmp_path, status="unavailable", reason="disabled_by_flag")
        _edit(cell_dir, lambda payload: payload.pop("gpu_timing"))
    else:
        plan, cell, cell_dir = _prefill_cell(tmp_path, **block)
    # The rank files are those of a complete run and read by themselves.
    validate_native_collection(cell, cell_dir / "raw")
    _clocked(plan, planned)
    message = (
        f"^fpm-test does not match the clock of its plan: its rank files {found}, and the plan freezes {planned!r} "
        "\\(--fpm-timing-source\\); collect the cell again from the plan$"
    )

    # When the campaign is published, and already when the cell is collected.
    with pytest.raises(ValueError, match=message):
        aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    with pytest.raises(ValueError, match=message):
        _summary(plan, cell, cell_dir)


@pytest.mark.parametrize(
    ("published", "planned", "refused"),
    [
        ("gpu-timed", "host", True),
        ("host-clock", "cuda-event", True),
        ("gpu-timed", "cuda-event", False),
        ("host-clock", "host", False),
        ("gpu-timed", "auto", False),
        ("host-clock", "auto", False),
        ("gpu-timed", None, False),
        ("host-clock", None, False),
    ],
)
def test_a_committed_pair_is_held_against_the_clock_of_the_plan(tmp_path, published, planned, refused):
    block = {} if published == "gpu-timed" else {"status": "unavailable", "reason": "gate:collect_stats"}
    plan, cell, cell_dir = _prefill_cell(tmp_path, **block)
    parquet, metadata, _skipped = _publish(
        tmp_path, plan, aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    )
    if planned is not None:
        _clocked(plan, planned)

    if refused:
        policy = VLLM_SELFBENCH_CUDA_POLICY if published == "gpu-timed" else SINGLE_SAMPLE_MEASUREMENT_POLICY
        with pytest.raises(
            ValueError,
            match=f"^committed FPM measurement_policy {policy!r} differs from the clock of the plan, which freezes "
            f"{planned!r} \\(--fpm-timing-source\\)$",
        ):
            validate_formal_database_commit(parquet, metadata, plan)
    else:
        assert validate_formal_database_commit(parquet, metadata, plan)["row_count"] == 1


def _steady_step(payload, *, wall, gpu):
    """Give the steady step of the two-step point the wall time and the GPU time of a step."""
    for point, fpm in _retained(payload):
        raw = fpm["benchmark_measurement"]["raw_fpms"]
        if len(raw) != 2:
            continue
        timing = raw[1]["benchmark_sample"]["timing"]
        timing["end_monotonic"] = timing["start_monotonic"] + wall
        raw[1]["wall_time"] = fpm["wall_time"] = wall
        raw[1]["gpu_time"] = fpm["gpu_time"] = gpu
        raw[1]["benchmark_sample"]["gpu_timing"]["elapsed_ms"] = gpu * 1000.0
        del point
    _sum_groups(payload, "wall_time", "measured_iteration_seconds")
    _sum_groups(payload, "gpu_time", "measured_gpu_iteration_seconds")


def test_the_gpu_time_of_a_step_is_bounded_by_a_host_interval_that_encloses_it(tmp_path):
    slack = native_artifact._GPU_OVER_HOST_SLACK_SECONDS
    # The admission step of the point is timed on the host from schedule() to its output (0.05 s), which
    # encloses both CUDA events of the step. The last two cases hold the slack itself to 1 ms.
    for gpu, refused in ((0.05 + slack / 2, False), (0.05 + 2 * slack, True), (0.0509, False), (0.0511, True)):
        _plan, cell, cell_dir = _decode_cell(tmp_path / str(gpu), steps=([0.05, 0.02], 2), gpu={(1, 0): [gpu, 0.012]})
        if refused:
            with pytest.raises(
                ValueError,
                match="raw sample 0 gpu_time exceeds the host interval that encloses its step: "
                f"gpu_time={gpu!r} s, schedule_to_output interval=",
            ):
                validate_native_collection(cell, cell_dir / "raw")
        else:
            assert validate_native_collection(cell, cell_dir / "raw").gpu_timed is True


def test_the_gpu_time_of_a_steady_step_may_exceed_its_inter_output_interval(tmp_path):
    # An inter-output interval does not enclose the submission of its own step: under vLLM's in-process executor
    # the last step of a point is shorter on the host than on the GPU.
    plan, cell, cell_dir = _decode_cell(tmp_path, steps=([0.05, 0.02], 2), gpu={(1, 0): [0.04, 0.012]})
    _edit(cell_dir, lambda payload: _steady_step(payload, wall=0.0005, gpu=0.016))

    collection = validate_native_collection(cell, cell_dir / "raw")

    (measurement,) = collection.points
    assert measurement.rank_wall_times == ((0, 0.0005),)
    assert measurement.rank_gpu_times == ((0, 0.016),)
    (row,) = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    assert row["latency_ms"] == pytest.approx(16.0)


def test_a_sample_without_a_recorded_start_has_no_enclosing_interval(tmp_path):
    assert native_artifact._enclosing_host_interval({"timing": {"basis": "inter_output"}}) is None
    assert native_artifact._enclosing_host_interval(None) is None
    start = {"basis": "schedule_to_output", "start_monotonic": None, "end_monotonic": 12.5}
    assert native_artifact._enclosing_host_interval({"timing": start}) is None
    assert native_artifact._enclosing_host_interval({"timing": {**start, "start_monotonic": 12.0}}) == 0.5
    assert native_artifact._enclosing_host_interval({"timing": {**start, "start_monotonic": True}}) is None


def _name_another_producer(payload):
    payload["producer"]["name"] = "aisim_sglbench"


def _power_schema(payload):
    payload["schema_version"] = 3


def _power_block(payload):
    for _point, fpm in _retained(payload):
        fpm["power"] = {"status": "unavailable"}


def _dynamo_version(payload):
    payload["engine"]["versions"]["dynamo"] = "1.8.0"


def _another_vllm(payload):
    payload["producer"]["vllm_version"] = "0.35.0"


def _no_vllm_version(payload):
    del payload["producer"]["vllm_version"]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_name_another_producer, "names a producer that no rule of this reader covers"),
        (_power_schema, "must use the latency-only schema 2"),
        (_power_block, "carries power in a schema-2 artifact"),
        (_dynamo_version, "must not name a Dynamo package in engine.versions"),
        (_another_vllm, "differs from the Collector provenance runtime: expected '0.24.0', found '0.35.0'"),
        (_no_vllm_version, "has no producer.vllm_version"),
    ],
    ids=["another-name", "power-schema", "power-block", "dynamo-version", "another-vllm", "no-vllm-version"],
)
def test_reader_holds_the_aisim_producer_to_its_envelope(tmp_path, damage, message):
    plan, cell, cell_dir = _prefill_cell(tmp_path)
    _edit(cell_dir, damage)

    with pytest.raises(ValueError, match=message):
        aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")


def _add_block(payload):
    payload["gpu_timing"] = _gpu_block()


def _add_retained_gpu_time(payload):
    _own(payload)["gpu_time"] = 0.003


def _add_raw_gpu_time(payload):
    _raw(payload)["gpu_time"] = 0.003


def _add_sample_record(payload):
    _raw(payload)["benchmark_sample"]["gpu_timing"] = {"iteration_index": 0, "elapsed_ms": 3.0}


def _add_group_gpu_time(payload):
    payload["iteration_groups"][0]["gpu_time"] = 0.003


def _add_run_gpu_time(payload):
    payload["timing"]["measured_gpu_iteration_seconds"] = 0.003


_GPU_KEYS = [
    (_add_retained_gpu_time, "carries gpu_time in its retained FPM"),
    (_add_raw_gpu_time, "carries gpu_time in raw sample 0"),
    (_add_sample_record, "carries benchmark_sample.gpu_timing in raw sample 0"),
    (_add_group_gpu_time, "iteration group carries gpu_time without complete GPU timing"),
    (_add_run_gpu_time, "reports timing.measured_gpu_iteration_seconds without complete GPU timing"),
]
_GPU_KEY_IDS = ["retained-fpm", "raw-sample", "sample-record", "group", "run"]


@pytest.mark.parametrize(
    ("damage", "message"),
    [(_add_block, "carries gpu_timing, which only producer 'aisim_vllmbench' of backend vllm writes"), *_GPU_KEYS],
    ids=["block", *_GPU_KEY_IDS],
)
def test_reader_refuses_the_gpu_keys_in_a_dynamo_artifact(tmp_path, damage, message):
    _plan, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    _edit(cell_dir, _add_records)
    _edit(cell_dir, damage)

    with pytest.raises(ValueError, match=message):
        validate_native_collection(cell, cell_dir / "raw")


@pytest.mark.parametrize(("damage", "message"), _GPU_KEYS, ids=_GPU_KEY_IDS)
def test_reader_refuses_gpu_times_of_a_run_without_complete_gpu_timing(tmp_path, damage, message):
    _plan, cell, cell_dir = _prefill_cell(tmp_path, status="unavailable", reason="vllm_version_below_0.35.0")
    _edit(cell_dir, damage)

    with pytest.raises(ValueError, match=message):
        validate_native_collection(cell, cell_dir / "raw")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_add_retained_gpu_time, "carries gpu_time in its retained FPM of a run with gpu_timing.status 'invalid'"),
        (_add_raw_gpu_time, "carries gpu_time in raw sample 0 of a run with gpu_timing.status 'invalid'"),
        # The producer drops the records of the samples it holds when a later record fails its pairing.
        (_add_sample_record, "carries benchmark_sample.gpu_timing in raw sample 0 of a run with gpu_timing.status"),
        (_add_group_gpu_time, "iteration group carries gpu_time without complete GPU timing"),
    ],
    ids=["retained-fpm", "raw-sample", "sample-record", "group"],
)
def test_reader_refuses_gpu_times_of_a_run_whose_gpu_timing_is_invalid(tmp_path, damage, message):
    _plan, cell, cell_dir = _prefill_cell(tmp_path, status="invalid", reason="record 12 does not match step 12")
    _edit(cell_dir, damage)

    with pytest.raises(ValueError, match=message):
        validate_native_collection(cell, cell_dir / "raw")


def test_a_null_run_gpu_time_of_a_host_clock_run_is_read_as_absent(tmp_path):
    # The launcher's merge of the same files reads the run-level key that way (runtime/vllmbench_artifact.py).
    plan, cell, cell_dir = _prefill_cell(tmp_path, status="unavailable", reason="vllm_version_below_0.35.0")
    _edit(cell_dir, lambda payload: payload["timing"].update(measured_gpu_iteration_seconds=None))

    (row,) = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")

    assert row["measurement_policy"] == SINGLE_SAMPLE_MEASUREMENT_POLICY


def test_aisim_artifact_without_a_gpu_timing_block_publishes_the_wall_time(tmp_path):
    dynamo_plan, dynamo_cell, dynamo_dir = _synthetic_plan_and_cell(tmp_path / "dynamo")
    plan, cell, cell_dir = _prefill_cell(tmp_path / "aisim", status="unavailable", reason="disabled_by_flag")
    _edit(cell_dir, lambda payload: payload.pop("gpu_timing"))

    collection = validate_native_collection(cell, cell_dir / "raw")

    assert collection.gpu_timing is None
    assert aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt") == aggregate_cell(
        dynamo_plan, dynamo_cell, dynamo_dir, expected_attempt_id="attempt"
    )


def test_reader_refuses_the_gpu_keys_for_another_backend(tmp_path):
    _plan, cell, cell_dir = _prefill_cell(tmp_path)
    for path in (cell_dir / "raw").glob("pod-*/collector-provenance.json"):
        provenance = json.loads(path.read_text())
        provenance["runtime"]["backend"] = "sglang"
        path.write_text(json.dumps(provenance))

    with pytest.raises(ValueError, match="carries gpu_timing, which only producer 'aisim_vllmbench' of backend vllm"):
        validate_native_collection(cell, cell_dir / "raw", expected_backend="sglang")


def _block(**changes):
    def damage(payload):
        payload["gpu_timing"].update(changes)

    return damage


def _drop_block_key(payload):
    del payload["gpu_timing"]["span"]


def _block_as_list(payload):
    payload["gpu_timing"] = ["complete"]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_drop_block_key, "must have exactly the keys"),
        (_block(records=12), "must have exactly the keys"),
        (_block_as_list, "must have exactly the keys"),
        (_block(status="partial"), "unknown request or status"),
        (_block(status=None), "unknown request or status"),
        (_block(status=["complete"]), "unknown request or status"),
        (_block(requested="gpu"), "unknown request or status"),
        (_block(requested={"auto": True}), "unknown request or status"),
        (_block(source="torch_cuda_event"), "names another timing source or span"),
        (_block(timing_scope="scheduler_wall_time"), "names another timing source or span"),
        (_block(clock="process_local_monotonic"), "names another timing source or span"),
        (_block(span="execute_model"), "names another timing source or span"),
        (_block(reason="fell back"), "is complete and gives a reason"),
        (_block(requested="host"), "contradicts its request: requested='host' with status='complete'"),
    ],
    ids=[
        "missing-key",
        "extra-key",
        "not-a-mapping",
        "status",
        "null-status",
        "status-not-a-string",
        "requested",
        "requested-not-a-string",
        "source",
        "scope",
        "clock",
        "span",
        "reason-when-complete",
        "host-and-complete",
    ],
)
def test_reader_refuses_a_malformed_gpu_timing_block(tmp_path, damage, message):
    _plan, cell, cell_dir = _prefill_cell(tmp_path)
    _edit(cell_dir, damage)

    with pytest.raises(ValueError, match=message):
        validate_native_collection(cell, cell_dir / "raw")


@pytest.mark.parametrize(
    ("status", "requested", "reason", "message"),
    [
        ("unavailable", "auto", None, "with status 'unavailable' must give a reason string"),
        ("invalid", "auto", None, "with status 'invalid' must give a reason string"),
        ("invalid", "auto", "  ", "with status 'invalid' must give a reason string"),
        ("unavailable", "auto", 7, "with status 'unavailable' must give a reason string"),
        # A run that requires GPU timing fails without it, so no complete artifact holds this pair.
        ("unavailable", "cuda-event", "gate:cudagraph_metrics", "contradicts its request: requested='cuda-event'"),
        ("invalid", "cuda-event", "record 3 arrived late", "contradicts its request: requested='cuda-event'"),
        ("invalid", "host", "record 3 arrived late", "contradicts its request: requested='host'"),
    ],
    ids=[
        "unavailable-no-reason",
        "invalid-no-reason",
        "blank-reason",
        "reason-not-a-string",
        "required-and-unavailable",
        "required-and-invalid",
        "host-and-invalid",
    ],
)
def test_reader_refuses_a_host_clock_block_without_a_reason_or_against_its_request(
    tmp_path, status, requested, reason, message
):
    _plan, cell, cell_dir = _prefill_cell(tmp_path, status=status, requested=requested, reason=reason)

    with pytest.raises(ValueError, match=message):
        validate_native_collection(cell, cell_dir / "raw")


def _retained_gpu_time(value):
    def damage(payload):
        _own(payload)["gpu_time"] = value

    return damage


def _raw_gpu_time(value):
    def damage(payload):
        _raw(payload)["gpu_time"] = value

    return damage


def _sample_record(**changes):
    def damage(payload):
        _raw(payload)["benchmark_sample"]["gpu_timing"].update(changes)

    return damage


def _drop(path_to):
    def damage(payload):
        holder, key = path_to(payload)
        del holder[key]

    return damage


def _wrong_estimate_indices(payload):
    _own(payload)["benchmark_measurement"]["estimate"]["raw_sample_indices"] = [1]


def _unknown_estimate_method(payload):
    _own(payload)["benchmark_measurement"]["estimate"]["method"] = "mean"


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_drop(lambda payload: (_own(payload), "gpu_time")), "native FPM has invalid gpu_time=None"),
        (_retained_gpu_time(0.0), "native FPM has invalid gpu_time=0.0"),
        (_retained_gpu_time(-0.003), "native FPM has invalid gpu_time=-0.003"),
        (_retained_gpu_time(True), "native FPM has invalid gpu_time=True"),
        (_retained_gpu_time("0.003"), "native FPM has invalid gpu_time='0.003'"),
        (_retained_gpu_time(float("nan")), "native FPM has invalid gpu_time=nan"),
        (_retained_gpu_time(float("inf")), "native FPM has invalid gpu_time=inf"),
        (_retained_gpu_time(0.004), "gpu_time is not the single_step estimate of its raw samples"),
        (_drop(lambda payload: (_raw(payload), "gpu_time")), "raw sample 0 has invalid gpu_time=None"),
        (_raw_gpu_time(0), "raw sample 0 has invalid gpu_time=0"),
        (_raw_gpu_time(float("inf")), "raw sample 0 has invalid gpu_time=inf"),
        (
            _drop(lambda payload: (_raw(payload)["benchmark_sample"], "gpu_timing")),
            "raw sample 0 must record benchmark_sample.gpu_timing with exactly the keys",
        ),
        (_sample_record(is_dummy=False), "raw sample 0 must record benchmark_sample.gpu_timing with exactly the keys"),
        (_drop(lambda payload: (_raw(payload), "benchmark_sample")), "must record benchmark_sample.gpu_timing"),
        # The record of another step, and a record written in seconds.
        (_sample_record(elapsed_ms=4.0), "raw sample 0 gpu_time differs from its iteration record"),
        (_sample_record(elapsed_ms=0.002), "raw sample 0 gpu_time differs from its iteration record"),
        (_sample_record(elapsed_ms=None), "raw sample 0 gpu_time differs from its iteration record"),
        (_sample_record(iteration_index=-1), "iteration_index that does not follow the recorded step before it"),
        (_sample_record(iteration_index=1.0), "iteration_index that does not follow the recorded step before it"),
        (_sample_record(iteration_index=True), "iteration_index that does not follow the recorded step before it"),
        (
            _drop(lambda payload: (_own(payload), "benchmark_measurement")),
            "needs a benchmark_measurement with its raw samples and estimate",
        ),
        (_wrong_estimate_indices, "inconsistent benchmark_measurement estimate"),
        (_unknown_estimate_method, "inconsistent benchmark_measurement estimate"),
    ],
    ids=[
        "retained-missing",
        "retained-zero",
        "retained-negative",
        "retained-bool",
        "retained-string",
        "retained-nan",
        "retained-infinite",
        "retained-not-the-estimate",
        "raw-missing",
        "raw-zero",
        "raw-infinite",
        "record-missing",
        "record-extra-key",
        "sample-missing",
        "record-of-another-step",
        "record-in-seconds",
        "record-without-elapsed",
        "index-negative",
        "index-float",
        "index-bool",
        "no-measurement",
        "estimate-indices",
        "estimate-method",
    ],
)
def test_reader_refuses_a_complete_run_with_a_bad_sample(tmp_path, damage, message):
    _plan, cell, cell_dir = _prefill_cell(tmp_path)
    # Rank 0 is read first, and its own result row before the groups.
    _edit(cell_dir, damage, rank=0)

    with pytest.raises(ValueError, match=message):
        validate_native_collection(cell, cell_dir / "raw")


@pytest.mark.parametrize("first_index", [0, 5], ids=["repeated", "earlier"])
def test_reader_refuses_iteration_records_that_do_not_grow_from_point_to_point(tmp_path, first_index):
    _plan, cell, cell_dir = _decode_cell(tmp_path, markers=("kvwarm_real_kv", "kvwarm_real_kv"))

    def damage(payload):
        # The record of the second point names the first worker iteration.
        _raw(payload, 0)["benchmark_sample"]["gpu_timing"]["iteration_index"] = first_index
        _raw(payload, 1)["benchmark_sample"]["gpu_timing"]["iteration_index"] = 0

    _edit(cell_dir, damage)

    with pytest.raises(ValueError, match="iteration_index that does not follow the recorded step before it"):
        validate_native_collection(cell, cell_dir / "raw")


def test_reader_refuses_a_median_whose_gpu_time_is_the_step_of_the_wall_time_median(tmp_path):
    walls, gpu = [0.05, 0.020, 0.021, 0.022], [0.04, 0.013, 0.011, 0.012]
    _plan, cell, cell_dir = _decode_cell(tmp_path, steps=(walls, 4), gpu={(1, 0): gpu})

    def copy_from_the_wall_median(payload):
        # The steady step with the median wall time took 11 ms on the GPU; the median GPU time is 12 ms.
        for _point, fpm in _retained(payload):
            fpm["gpu_time"] = 0.011
        _sum_groups(payload, "gpu_time", "measured_gpu_iteration_seconds")

    validate_native_collection(cell, cell_dir / "raw")
    _edit(cell_dir, copy_from_the_wall_median)
    with pytest.raises(ValueError, match="gpu_time is not the adjacent_upper_median estimate of its raw samples"):
        validate_native_collection(cell, cell_dir / "raw")


def _group_gpu_time(value):
    def damage(payload):
        payload["iteration_groups"][0]["gpu_time"] = value

    return damage


def _run_gpu_time(value):
    def damage(payload):
        payload["timing"]["measured_gpu_iteration_seconds"] = value

    return damage


@pytest.mark.parametrize(
    ("damage", "rank", "message"),
    [
        (_drop(lambda payload: (payload["iteration_groups"][0], "gpu_time")), None, "iteration gpu_time mismatch"),
        # The group holds the maximum over the ranks (3.0 ms), not the minimum and not the wall time.
        (_group_gpu_time(0.002), None, "iteration gpu_time mismatch for benchmark_id=1"),
        (_group_gpu_time(0.006), None, "iteration gpu_time mismatch for benchmark_id=1"),
        (_group_gpu_time(None), None, "iteration gpu_time mismatch for benchmark_id=1"),
        (
            _drop(lambda payload: (payload["timing"], "measured_gpu_iteration_seconds")),
            1,
            "native measured GPU timing mismatch for rank=1",
        ),
        (_run_gpu_time(0.006), 0, "native measured GPU timing mismatch for rank=0"),
        (_run_gpu_time(0.0), 1, "native measured GPU timing mismatch for rank=1"),
        (_run_gpu_time(None), 0, "native measured GPU timing mismatch for rank=0"),
    ],
    ids=[
        "group-missing",
        "group-minimum",
        "group-wall-time",
        "group-null",
        "run-missing",
        "run-wall-time",
        "run-zero",
        "run-null",
    ],
)
def test_reader_refuses_a_group_or_run_gpu_time_that_is_not_derived_from_the_ranks(tmp_path, damage, rank, message):
    _plan, cell, cell_dir = _prefill_cell(tmp_path)
    _edit(cell_dir, damage, rank=rank)

    with pytest.raises(ValueError, match=message):
        validate_native_collection(cell, cell_dir / "raw")


def test_reader_refuses_a_measured_gpu_time_above_the_elapsed_time_of_the_run(tmp_path):
    # A run of 6.1 ms: above its measured wall time of 6 ms, as the rule of the wall time requires, and below a
    # measured GPU time of 6.3 ms.
    _plan, cell, cell_dir = _prefill_cell(tmp_path, ratio=1.05)
    _edit(cell_dir, lambda payload: payload["timing"].update(benchmark_elapsed_seconds=0.0061))

    with pytest.raises(ValueError, match="invalid GPU timing for rank=0: the measured GPU time"):
        validate_native_collection(cell, cell_dir / "raw")


def _to_invalid(payload):
    payload["gpu_timing"].update(status="invalid", reason="record 3 arrived late")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_to_invalid, "native DP ranks disagree on GPU timing"),
        (_drop(lambda payload: (payload, "gpu_timing")), "native DP ranks disagree on GPU timing"),
        (_block(requested="cuda-event"), "native DP ranks disagree on GPU timing"),
        # Every rank is held against the producer the cell was planned for, so a rank of the other producer is
        # refused by that rule before the ranks are compared with each other.
        (_drop(lambda payload: (payload, "producer")), "names no producer, as the artifact of Dynamo's vLLM worker"),
    ],
    ids=["status", "block-on-one-rank", "requested", "producer"],
)
def test_reader_refuses_ranks_that_disagree_on_the_producer_or_the_gpu_timing(tmp_path, damage, message):
    _plan, cell, cell_dir = _prefill_cell(tmp_path)
    _edit(cell_dir, damage, rank=1)

    with pytest.raises(ValueError, match=message):
        validate_native_collection(cell, cell_dir / "raw")


def test_ranks_may_give_different_reasons_for_the_same_host_clock_status(tmp_path):
    plan, cell, cell_dir = _prefill_cell(tmp_path, status="invalid", reason="record 12 does not match step 12")
    _edit(cell_dir, lambda payload: payload["gpu_timing"].update(reason="invalid on rank 0"), rank=1)

    collection = validate_native_collection(cell, cell_dir / "raw")

    assert collection.gpu_timing["reason"] == "record 12 does not match step 12"
    assert aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")[0]["latency_ms"] == pytest.approx(6.0)


_OFF_RANK = {"status": "unavailable", "reason": "gate:collect_stats"}
_HOST_FLAG = {"status": "unavailable", "requested": "host", "reason": "disabled_by_flag"}


def _follows(rank, status="unavailable"):
    """The block of a rank that gave GPU timing up because ``rank`` had none."""
    return {"status": status, "reason": f"rank {rank}: gpu_timing_unavailable"}


@pytest.mark.parametrize(
    ("blocks", "expected", "found"),
    [
        # A rank whose GPU timing ends during the run says ``invalid``, and every rank of its group with it.
        ({0: _follows(1, "invalid"), 1: _OFF_RANK}, ("auto", "invalid"), ("auto", "unavailable")),
        ({0: _OFF_RANK, 1: _follows(0, "invalid")}, ("auto", "unavailable"), ("auto", "invalid")),
        # One launcher hands one request to all of its ranks.
        ({0: _follows(1), 1: _HOST_FLAG}, ("auto", "unavailable"), ("host", "unavailable")),
        ({0: _HOST_FLAG, 1: _follows(0)}, ("host", "unavailable"), ("auto", "unavailable")),
        # A rank file without the block names neither.
        ({0: _OFF_RANK, 1: None}, ("auto", "unavailable"), None),
        ({0: None, 1: _OFF_RANK}, None, ("auto", "unavailable")),
    ],
    ids=[
        "invalid-beside-unavailable",
        "unavailable-beside-invalid",
        "auto-beside-host",
        "host-beside-auto",
        "block-on-rank-0-alone",
        "block-on-rank-1-alone",
    ],
)
def test_reader_refuses_host_clock_ranks_that_differ_in_status_or_request(tmp_path, blocks, expected, found):
    # No file of these pairs holds a GPU time, so the agreement of the ranks is the one rule that refuses them.
    plan, cell, cell_dir = _prefill_cell(tmp_path, status="unavailable", reason="disabled_by_flag")
    _edit(cell_dir, _rank_blocks(blocks))
    message = "^" + re.escape(
        f"native DP ranks disagree on GPU timing (gpu_timing.requested/status): expected {expected!r}, "
        f"found {found!r}: "
    )

    with pytest.raises(ValueError, match=message):
        validate_native_collection(cell, cell_dir / "raw")
    with pytest.raises(ValueError, match=message):
        aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    with pytest.raises(ValueError, match=message):
        aggregate_cell(_clocked(plan, "auto"), cell, cell_dir, expected_attempt_id="attempt")


def _to_unavailable(payload):
    payload["gpu_timing"].update(status="unavailable", reason="vllm_version_below_0.35.0")
    payload["timing"].pop("measured_gpu_iteration_seconds")
    for group in payload["iteration_groups"]:
        group.pop("gpu_time")
    for _point, fpm in _retained(payload):
        fpm.pop("gpu_time")
        for raw in fpm["benchmark_measurement"]["raw_fpms"]:
            raw.pop("gpu_time")
            raw["benchmark_sample"].pop("gpu_timing")


def _other_gpu_time(payload):
    for _point, fpm in _retained(payload):
        raw = fpm["benchmark_measurement"]["raw_fpms"][0]
        fpm["gpu_time"] = raw["gpu_time"] = 0.001
        raw["benchmark_sample"]["gpu_timing"]["elapsed_ms"] = 1.0


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (_to_unavailable, "measurement evidence differs from validated native GPU timing"),
        (_other_gpu_time, "measurement evidence differs from validated native sample"),
    ],
    ids=["status", "gpu-time"],
)
def test_evidence_refuses_artifacts_that_differ_from_the_validated_collection(tmp_path, damage, message):
    _plan, cell, cell_dir = _prefill_cell(tmp_path)
    collection = validate_native_collection(cell, cell_dir / "raw")
    _edit(cell_dir, damage)

    with pytest.raises(ValueError, match=message):
        extract_measurement_evidence(cell_dir / "raw", collection)


# ---------------------------------------------------------------------------------------------------------------
# Refusals of publication
# ---------------------------------------------------------------------------------------------------------------


# The two ways to publish a refused collection beside the published pair, as every refusal words them.
_KEEP_BOTH = (
    "To keep both tables, publish this collection into another tree (--resume with --fpm-database-root publishes "
    "the collected cells as they are) or collect it again under a data label of its own (--fpm-backend-version "
    "makes a new plan, which collects every cell again)"
)


def _decode_rows(tmp_path, name, **vllmbench):
    """The rows of a decode cell that shares the plan identity and the version of the prefill cell."""
    plan, cell, cell_dir = _decode_cell(tmp_path / name, **vllmbench)
    return aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")


@pytest.mark.parametrize("published", ["host-clock", "gpu-timed"])
def test_publication_refuses_a_cell_on_the_other_clock_and_names_both_policies(tmp_path, published):
    host = {"status": "unavailable", "reason": "vllm_version_below_0.35.0"}
    first, second = (host, {}) if published == "host-clock" else ({}, host)
    plan, cell, cell_dir = _prefill_cell(tmp_path / "prefill", **first)
    parquet, metadata, _skipped = _publish(
        tmp_path, plan, aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    )
    sealed = parquet.read_bytes(), metadata.read_bytes()
    incoming = _decode_rows(tmp_path, "decode", **second)

    with pytest.raises(ValueError, match="cannot mix GPU-timed and host-clock FPM rows") as refusal:
        _publish(tmp_path, plan, incoming)

    existing_policy, incoming_policy = (
        (SINGLE_SAMPLE_MEASUREMENT_POLICY, VLLM_SELFBENCH_CUDA_POLICY)
        if published == "host-clock"
        else (VLLM_SELFBENCH_CUDA_POLICY, SINGLE_SAMPLE_MEASUREMENT_POLICY)
    )
    assert f"The published pair holds {existing_policy!r}; the incoming rows carry {incoming_policy!r}" in str(
        refusal.value
    )
    # A plan of this producer can add to the pair by collecting on the clock of the pair.
    clock = "host" if published == "host-clock" else "cuda-event"
    assert f"To add to the published pair, collect on its clock (--fpm-timing-source {clock})." in str(refusal.value)
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed


def test_a_plan_of_dynamos_worker_is_not_told_to_collect_on_another_clock(tmp_path):
    # Dynamo's vLLM worker has one clock, so the refusal of its host-clock rows names no clock to collect on.
    plan, cell, cell_dir = _prefill_cell(tmp_path / "prefill")
    _publish(tmp_path, plan, aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt"))
    dynamo_plan, dynamo_cell, dynamo_dir = _synthetic_decode_cell(tmp_path / "decode", kvwarm=_WARM)
    dynamo_plan.cells = (dynamo_cell,)
    incoming = aggregate_cell(dynamo_plan, dynamo_cell, dynamo_dir, expected_attempt_id="attempt")

    with pytest.raises(ValueError, match="cannot mix GPU-timed and host-clock FPM rows") as refusal:
        _publish(tmp_path, dynamo_plan, incoming)

    assert f"The published pair was collected on the other clock. {_KEEP_BOTH}. To replace" in str(refusal.value)
    assert "--fpm-timing-source" not in str(refusal.value)


def _sibling_pair(tmp_path, sibling):
    """A published pair of another model-step CUDA policy, with the columns of a collector publication."""
    plan, cell, cell_dir = _decode_cell(tmp_path / "published")
    parquet, metadata, _skipped = _publish(
        tmp_path, plan, aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    )
    _rewrite_pair(
        parquet,
        metadata,
        rows=_each(measurement_policy=sibling),
        sidecar=lambda payload: payload.update(measurement_policy=sibling),
    )
    assert json.loads(metadata.read_text())["timing_scope"] == "model_step_cuda"
    return parquet, metadata


@pytest.mark.parametrize("sibling", sorted(NATIVE_CUDA_POLICIES - {VLLM_SELFBENCH_CUDA_POLICY}))
@pytest.mark.parametrize("incoming", ["gpu-timed", "host-clock"])
def test_a_pair_of_another_model_step_policy_takes_no_row_of_either_clock(tmp_path, sibling, incoming):
    # The rule of one pair, one clock is a rule of the timing scope: the sidecar of the published pair names the
    # scope of a model step, so the pair is no host-clock pair, whatever the name of its policy.
    parquet, metadata = _sibling_pair(tmp_path, sibling)
    sealed = parquet.read_bytes(), metadata.read_bytes()
    block = {} if incoming == "gpu-timed" else {"status": "unavailable", "reason": "gate:collect_stats"}
    plan, cell, cell_dir = _prefill_cell(tmp_path / "incoming", **block)
    rows = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    policy = VLLM_SELFBENCH_CUDA_POLICY if incoming == "gpu-timed" else SINGLE_SAMPLE_MEASUREMENT_POLICY

    with pytest.raises(ValueError) as refusal:
        _publish(tmp_path, plan, rows)

    assert str(refusal.value) == (
        "cannot add these FPM rows to a published pair of another measurement policy: the sidecar holds one "
        f"measurement_policy, which binds every row of the pair. The published pair holds {sibling!r}; the "
        f"incoming rows carry {policy!r}. {_KEEP_BOTH}. To replace the published pair, move it away first. "
        f"Nothing was written: {parquet}"
    )
    # Neither a clock to collect on nor the name of a clock the pair was not collected on.
    assert "--fpm-timing-source" not in str(refusal.value) and "host-clock" not in str(refusal.value)
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed


@pytest.mark.parametrize("sidecar_policy", [["policy"], {"name": "policy"}], ids=["list", "object"])
@pytest.mark.parametrize("producer", ["aisim", "dynamo"])
def test_a_model_step_pair_whose_sidecar_policy_is_no_string_takes_no_host_clock_row(
    tmp_path, producer, sidecar_policy
):
    # A JSON list or object in the place of the sidecar policy is the policy of no row. The pair names the scope
    # of a model step, so it is refused as a pair of another policy, under the policy that its rows name.
    sibling = min(NATIVE_CUDA_POLICIES - {VLLM_SELFBENCH_CUDA_POLICY})
    parquet, metadata = _sibling_pair(tmp_path, sibling)
    _rewrite_pair(parquet, metadata, sidecar=lambda payload: payload.update(measurement_policy=sidecar_policy))
    sealed = parquet.read_bytes(), metadata.read_bytes()
    if producer == "aisim":
        plan, cell, cell_dir = _prefill_cell(tmp_path / "incoming", status="unavailable", reason="gate:collect_stats")
    else:
        plan, cell, cell_dir = _synthetic_plan_and_cell(tmp_path / "incoming")
    rows = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    assert {row["measurement_policy"] for row in rows} == {SINGLE_SAMPLE_MEASUREMENT_POLICY}

    with pytest.raises(ValueError) as refusal:
        _publish(tmp_path, plan, rows)

    assert str(refusal.value) == (
        "cannot add these FPM rows to a published pair of another measurement policy: the sidecar holds one "
        f"measurement_policy, which binds every row of the pair. The published pair holds {sibling!r}; the "
        f"incoming rows carry {SINGLE_SAMPLE_MEASUREMENT_POLICY!r}. {_KEEP_BOTH}. To replace the published pair, "
        f"move it away first. Nothing was written: {parquet}"
    )
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed


def _power_window_pair(tmp_path):
    """A published pair of the power window of Dynamo's worker (schema 8)."""
    plan, cell, cell_dir = _synthetic_decode_cell(tmp_path / "power", kvwarm=_WARM)
    plan.options.measure_power = True
    powered = [
        {**row, "measurement_policy": POWER_WINDOW_MEASUREMENT_POLICY, "power_w": 300.0}
        for row in aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    ]
    parquet, metadata, _skipped = _publish(tmp_path, plan, powered)
    assert json.loads(metadata.read_text())["schema_version"] == 8
    return parquet, metadata


def _median_pair(tmp_path):
    """A published host-clock pair of Dynamo's worker, sealed again as a pair of the vLLM median policy."""
    plan, cell, cell_dir = _synthetic_decode_cell(tmp_path / "median", kvwarm=_WARM)
    parquet, metadata, _skipped = _publish(
        tmp_path, plan, aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    )
    repeats = {key: GLM_PRODUCER_PROTOCOL[key] for key in ("warmup_repeats", "measurement_repeats")}
    _rewrite_pair(
        parquet,
        metadata,
        rows=_each(
            measurement_policy=VLLM_PREFIX_SEED_MEDIAN_POLICY,
            state_protocol=GLM_PRODUCER_PROTOCOL["state_protocol"],
            timing_boundary=GLM_TIMING_BOUNDARY,
            global_warmup_iterations=0,
            kv_seed_regime="real_seed",
            **repeats,
        ),
        sidecar=lambda payload: payload.update(measurement_policy=VLLM_PREFIX_SEED_MEDIAN_POLICY, **repeats),
    )
    return parquet, metadata


# The GPU clock, and the two ways a cell of AISim's producer ends on the host clock: the option of the plan, and a
# vLLM without GPU iteration timing. Each with the clock that the plan freezes, None for a plan that names none.
_INCOMING_CLOCKS = {
    "gpu-timed": ({}, None, VLLM_SELFBENCH_CUDA_POLICY),
    "host-clock-by-option": (
        {"requested": "host", "status": "unavailable", "reason": "disabled_by_flag"},
        "host",
        SINGLE_SAMPLE_MEASUREMENT_POLICY,
    ),
    "host-clock-of-an-older-vllm": (
        {"status": "unavailable", "reason": "vllm_version_below_0.35.0"},
        None,
        SINGLE_SAMPLE_MEASUREMENT_POLICY,
    ),
}


@pytest.mark.parametrize(
    ("pair", "held"),
    [(_power_window_pair, POWER_WINDOW_MEASUREMENT_POLICY), (_median_pair, VLLM_PREFIX_SEED_MEDIAN_POLICY)],
    ids=["power-window", "median"],
)
@pytest.mark.parametrize("incoming", sorted(_INCOMING_CLOCKS))
def test_a_power_window_or_median_pair_takes_no_row_of_this_producer_on_either_clock(tmp_path, pair, held, incoming):
    # AISim's producer collects under neither policy on any clock, and it refuses the power option when its plan
    # is made. So the refusal names both policies and the two ways out, and neither a clock nor the power option.
    parquet, metadata = pair(tmp_path)
    sealed = parquet.read_bytes(), metadata.read_bytes()
    block, clock, policy = _INCOMING_CLOCKS[incoming]
    plan, cell, cell_dir = _prefill_cell(tmp_path / "incoming", **block)
    if clock is not None:
        _clocked(plan, clock)
    rows = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    assert {row["measurement_policy"] for row in rows} == {policy}

    with pytest.raises(ValueError) as refusal:
        _publish(tmp_path, plan, rows)

    assert str(refusal.value) == (
        "cannot add these FPM rows to a published pair of another measurement policy: the sidecar holds one "
        f"measurement_policy, which binds every row of the pair. The published pair holds {held!r}; the "
        f"incoming rows carry {policy!r}. {_KEEP_BOTH}. To replace the published pair, move it away first. "
        f"Nothing was written: {parquet}"
    )
    assert "--fpm-timing-source" not in str(refusal.value) and "--fpm-measure-power" not in str(refusal.value)
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed


def test_publication_refuses_one_plan_whose_cells_were_timed_on_both_clocks(tmp_path):
    plan, cell, cell_dir = _prefill_cell(tmp_path / "prefill")
    rows = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    rows += _decode_rows(tmp_path, "decode", status="invalid", reason="record 3 arrived late")

    with pytest.raises(ValueError, match="cannot mix GPU-timed and host-clock FPM rows") as refusal:
        _publish(tmp_path, plan, rows)

    assert (
        f"The published pair holds no rows; the incoming rows carry {SINGLE_SAMPLE_MEASUREMENT_POLICY!r}, "
        f"{VLLM_SELFBENCH_CUDA_POLICY!r}"
    ) in str(refusal.value)
    assert not (tmp_path / "systems" / plan.system / "vllm" / "0.24.0" / "fpm_forward_perf.parquet").exists()


@pytest.mark.parametrize("published", ["host-clock", "gpu-timed"])
def test_republishing_a_cell_on_the_other_clock_is_refused_and_not_skipped(tmp_path, published):
    # The cell of a later attempt has the same cell ID. Without the refusal, first-publisher-wins would drop its
    # rows with a warning and report the publication as done.
    host = {"status": "invalid", "reason": "record 3 arrived late"}
    first, second = (host, {}) if published == "host-clock" else ({}, host)
    plan, cell, first_dir = _prefill_cell(tmp_path / "first", **first)
    parquet, _metadata, _skipped = _publish(
        tmp_path, plan, aggregate_cell(plan, cell, first_dir, expected_attempt_id="attempt")
    )
    sealed = parquet.read_bytes()
    _plan, _cell, second_dir = _prefill_cell(tmp_path / "second", **second)
    rerun = [
        {**row, "collector_attempt_id": "second-attempt", "runtime_run_id": "second-run"}
        for row in aggregate_cell(plan, cell, second_dir, expected_attempt_id="attempt")
    ]

    with pytest.raises(ValueError, match="cannot mix GPU-timed and host-clock FPM rows") as refusal:
        _publish(tmp_path, plan, rerun)

    # The pair holds the cell, so collecting it on the clock of the pair would add nothing: its rows would be
    # skipped. No clock is advised.
    assert "--fpm-timing-source" not in str(refusal.value) and "To add to the published pair" not in str(refusal.value)
    assert f"{_KEEP_BOTH}. To replace the published pair, move it away first" in str(refusal.value)
    assert parquet.read_bytes() == sealed

    # A collection that also brings a cell that the pair does not hold is told the clock that adds that cell.
    clock = "host" if published == "host-clock" else "cuda-event"
    another = [{**row, "cell_id": "fpm-another-cell"} for row in rerun]
    with pytest.raises(ValueError, match="cannot mix GPU-timed and host-clock FPM rows") as refusal:
        _publish(tmp_path, plan, [*rerun, *another])

    assert f"To add to the published pair, collect on its clock (--fpm-timing-source {clock})." in str(refusal.value)
    assert parquet.read_bytes() == sealed


def test_publication_keeps_rows_of_a_pair_that_predates_the_row_policy_column_on_the_host_clock(tmp_path):
    plan, cell, cell_dir = _synthetic_plan_and_cell(tmp_path / "old")
    (row,) = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    old = {key: value for key, value in row.items() if key not in {"measurement_policy", "measurement_repeats"}}
    _publish(tmp_path, plan, [old])

    with pytest.raises(ValueError, match="cannot mix GPU-timed and host-clock FPM rows") as refusal:
        _publish(tmp_path, plan, _decode_rows(tmp_path, "decode"))

    assert f"The published pair holds {SINGLE_SAMPLE_MEASUREMENT_POLICY!r};" in str(refusal.value)


def _rewrite_pair(parquet, metadata, *, rows=None, sidecar=None):
    """Tamper with a published pair and seal it again, so that only the contract of its policy can refuse it."""
    table_rows = pq.read_table(parquet).to_pylist()
    payload = json.loads(metadata.read_text())
    if rows is not None:
        rows(table_rows)
        pq.write_table(pa.Table.from_pylist(table_rows), parquet)
    if sidecar is not None:
        sidecar(payload)
    payload["parquet_sha256"] = hashlib.sha256(parquet.read_bytes()).hexdigest()
    metadata.write_text(json.dumps(payload))


def _each(**changes):
    def edit(rows):
        for row in rows:
            row.update(changes)

    return edit


def _without(*columns):
    def edit(rows):
        for row in rows:
            for column in columns:
                del row[column]

    return edit


@pytest.mark.parametrize(
    ("rows", "sidecar", "message"),
    [
        (None, lambda payload: payload.pop("timing_scope"), "requires schema 7, vllm and timing_scope"),
        (
            None,
            lambda payload: payload.update(timing_scope="scheduler_wall_time"),
            "requires schema 7, vllm and timing",
        ),
        (
            None,
            lambda payload: payload.update(measurement_policy=SINGLE_SAMPLE_MEASUREMENT_POLICY),
            "GPU-timed rows must match the sidecar measurement_policy",
        ),
        (_each(timing_scope="scheduler_wall_time"), None, "must match the sidecar measurement_policy and timing_scope"),
        (_each(measurement_policy=SINGLE_SAMPLE_MEASUREMENT_POLICY), None, "must match the sidecar measurement_policy"),
        (_each(source_sample_count=3), None, "disagree: found 'single_sample' with 3"),
        (_each(source_sample_count=0), None, "disagree: found 'single_sample' with 0"),
        (_each(measurement_reduction="actual_upper_median"), None, "disagree: found 'actual_upper_median' with 1"),
        (_each(measurement_reduction="mean", source_sample_count=3), None, "disagree: found 'mean' with 3"),
        (_each(execution_profile="decoder_replay"), None, "require the full text execution identity"),
        (
            _without("source_sample_count", "measurement_reduction"),
            None,
            "is missing schema-v7 columns|does not satisfy the attempt-bound schema-v7/v8 row-key contract",
        ),
    ],
    ids=[
        "sidecar-without-scope",
        "sidecar-host-scope",
        "sidecar-host-policy",
        "row-host-scope",
        "row-host-policy",
        "single-sample-of-three",
        "zero-samples",
        "median-of-one",
        "unknown-reduction",
        "config-bound-execution",
        "columns-missing",
    ],
)
def test_a_gpu_timed_pair_that_breaks_the_policy_is_refused_at_commit_validation_and_at_the_next_merge(
    tmp_path, rows, sidecar, message
):
    plan, cell, cell_dir = _prefill_cell(tmp_path / "prefill")
    published = aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")
    parquet, metadata, _skipped = _publish(tmp_path, plan, published)
    _rewrite_pair(parquet, metadata, rows=rows, sidecar=sidecar)

    with pytest.raises(ValueError, match=message):
        validate_formal_database_commit(parquet, metadata, plan)
    with pytest.raises(ValueError, match=message):
        _publish(tmp_path, plan, _decode_rows(tmp_path, "decode"))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"source_sample_count": 2}, "disagree: found 'single_sample' with 2"),
        ({"source_sample_count": True}, "disagree: found 'single_sample' with True"),
        ({"timing_scope": None}, "must match the sidecar measurement_policy and timing_scope"),
        ({"model_config_sha256": "0" * 64}, "require the full text execution identity"),
    ],
    ids=["count", "bool-count", "no-scope", "config-bound-execution"],
)
def test_publication_refuses_incoming_gpu_timed_rows_that_break_the_policy(tmp_path, changes, message):
    plan, cell, cell_dir = _prefill_cell(tmp_path)
    rows = [{**row, **changes} for row in aggregate_cell(plan, cell, cell_dir, expected_attempt_id="attempt")]

    with pytest.raises(ValueError, match=message):
        _publish(tmp_path, plan, rows)

    assert not list((tmp_path / "systems").rglob("fpm_forward_perf.parquet"))


def test_group_gpu_time_is_checked_with_the_tolerance_of_the_wall_time(tmp_path):
    # The producer may form the group value from another expression of the same floats.
    _plan, cell, cell_dir = _prefill_cell(tmp_path)
    _edit(cell_dir, lambda payload: payload["iteration_groups"][0].update(gpu_time=math.nextafter(0.003, 1.0)))
    _edit(cell_dir, lambda payload: payload["timing"].update(measured_gpu_iteration_seconds=math.nextafter(0.003, 0)))

    assert validate_native_collection(cell, cell_dir / "raw").gpu_timed is True
