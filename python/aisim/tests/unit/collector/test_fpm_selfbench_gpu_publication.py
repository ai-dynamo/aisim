# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The publication of a cell of the self-benchmark contract whose backend publishes the GPU time.

A STUB backend is registered under ``vllm`` and says what AISim's vLLM backend says of its rows: the GPU time under
the self-benchmark CUDA policy, or the wall time under the policy of single samples. Its cells are result files of
the contract that are typed in here, so the whole path of a publication runs on them: the validation of the cell
(selfbench_host.py ``validate_collection``), the rows (database.py ``aggregate_cell``), the pair of files
(``write_formal_database``), its validation, and the loader of crates/core.

Every time here is FAKE. The wall time of a sample is twice its GPU time and more, so a row of the other clock shows.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import types
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from collector.fpm_forward import database, selfbench_host
from collector.fpm_forward.config import POINT_SOURCE_AISIM_VLLM, with_kv_warmup_defaults
from collector.fpm_forward.database import (
    GPU_TIMING_SCOPE,
    POWER_WINDOW_MEASUREMENT_POLICY,
    SINGLE_SAMPLE_MEASUREMENT_POLICY,
    TGP_MEASUREMENT_POLICY,
    VLLM_PREFIX_SEED_MEDIAN_POLICY,
    VLLM_SELFBENCH_CUDA_POLICY,
    aggregate_cell,
    validate_formal_database_commit,
    write_formal_database,
)
from collector.fpm_forward.measurement_evidence import GLM_PRODUCER_PROTOCOL
from collector.fpm_forward.native_artifact import (
    COLLECTOR_PROVENANCE_FILENAME,
    GLM_TIMING_BOUNDARY,
    validate_native_collection,
)
from collector.fpm_forward.planner import _canonical_hash
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime_memory import saved_plan_identity
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME, Launch, PublishedMeasurement
from collector.fpm_forward.selfbench_registry import BACKENDS

from aisim_core.data.fpm_library import NATIVE_CUDA_POLICIES, FpmLibraryMetadataV7, check_effective_measurement_policy
from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS

from .test_fpm_dense_synthetic_kv import _FULL_035
from .test_fpm_selfbench_contract import merged_result, rank_result, request_document
from .test_fpm_selfbench_routing import AISIM_PRODUCER, DYNAMO_PRODUCER, VLLM_VERSION, _build, _options, _Stub

pytestmark = pytest.mark.unit

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

FAKE_ATTEMPT_ID = "attempt-0001"
DENSE_SKIP = "skip:dense_model_content_insensitive"
DENSE_MODEL = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "vocab_size": 32000,
    "max_position_embeddings": 40960,
    "torch_dtype": "bfloat16",
}
CUDA_COLUMNS = {"timing_scope", "measurement_reduction", "source_sample_count"}
LIMITS = {"default_mw": 700_000, "min_mw": 350_000, "max_mw": 700_000, "increment_mw": 1_000}
# How every refusal words the two ways to keep the refused collection.
KEEP_BOTH = database._KEEP_BOTH_TABLES


# ---------------------------------------------------------------------------------------------------------------
# The stub backend and the plans
# ---------------------------------------------------------------------------------------------------------------


class _Rules(contract.BackendRules):
    """The rules of the stub: the grid is the list of points that its inputs hold."""

    backend = "vllm"
    name = "stub-grid"
    version = 1

    def capabilities(self, backend_version=None):
        return {"backend": "vllm", "fields": {}}

    def fact_checks(self, request, engine):
        return []

    def grid(self, inputs):
        points = copy.deepcopy(inputs["points"])
        return {
            "points": points,
            "digest": hashlib.sha256(json.dumps(points, sort_keys=True).encode()).hexdigest(),
            "source": "generated",
            "rules": {"name": self.name, "version": self.version},
            "inputs": inputs,
            "expected_points": len(points),
            "missing_phases": [],
            "excluded": [],
        }

    def step_numbers(self, phase, request):
        return None

    def validate_native(self, native):
        pass


class _Backend(_Stub):
    """The stub with the members that a publication asks."""

    rules = _Rules()

    def validate_evidence(self, evidence, cell, plan=None):
        pass

    def published_measurement(self, collection):
        if collection.measurement_metric == contract.METRIC_GPU_TIME:
            return PublishedMeasurement("gpu_time", VLLM_SELFBENCH_CUDA_POLICY, 0, 1)
        return PublishedMeasurement("wall_time", SINGLE_SAMPLE_MEASUREMENT_POLICY, 0, 1)


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout, without a memory estimate and without a retired name in the environment."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr("collector.fpm_forward.planner._git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)
    for name in contract.RETIRED_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def backend(monkeypatch) -> _Backend:
    stub = _Backend()
    monkeypatch.setitem(BACKENDS, "vllm", stub)
    return stub


# The word of --fpm-timing-source for each clock.
TIMING_SOURCES = {"gpu": "cuda-event", "host": "host"}


def _plan(tmp_path: Path, clock: str | None = "gpu", **arguments):
    """A plan of a dense model on one GPU, by default one whose cells the stub collects on the GPU clock. Without a
    clock it is the plan of Dynamo's vLLM worker."""
    own = {**AISIM_PRODUCER, "fpm_timing_source": TIMING_SOURCES[clock]} if clock is not None else DYNAMO_PRODUCER
    folder = tmp_path / "plan"
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "config.json"
    config.write_text(json.dumps(DENSE_MODEL))
    return _build(
        folder,
        _options(**{**own, **arguments}),
        model_path="org/dense-model",
        model_architecture=DENSE_MODEL["architectures"][0],
        model_config_path=str(config),
    )


def _cell(plan, phase: str):
    return next(cell for cell in plan.cells if cell.workload_kind == phase)


def _on_two_ranks(plan, phase: str):
    """``plan`` with its cell of ``phase`` on two data-parallel ranks, and that cell."""
    cell = _cell(plan, phase)
    two = dataclasses.replace(cell, topology=dataclasses.replace(cell.topology, dp=2))
    return dataclasses.replace(plan, cells=tuple(two if one is cell else one for one in plan.cells)), two


# ---------------------------------------------------------------------------------------------------------------
# A collected cell
# ---------------------------------------------------------------------------------------------------------------


class _Point(NamedTuple):
    """One point of a cell: its coordinates, its cached state, and the FAKE GPU times in seconds that each rank
    keeps of it."""

    batch: int
    new: int
    cached: int
    gpu: tuple[tuple[float, ...], ...]
    state: str = "not_applicable"
    method: str | None = None
    stamps: tuple[str, ...] = ()


def _prefill(batch, new, *gpu) -> _Point:
    return _Point(batch, new, 0, gpu)


def _decode(batch, cached, *gpu, regime="real_kv") -> _Point:
    """A decode point of the regime ``real_kv``, ``fake_fallback`` or ``skip:<reason>``."""
    stamps = {"real_kv": ("kvwarm_real_kv",), "fake_fallback": ("kvwarm_fake_fallback",)}.get(regime, ())
    return _Point(batch, 0, cached, gpu, "real" if regime == "real_kv" else "synthetic", regime, stamps)


PREFILL = (_prefill(4, 256, (0.003,)), _prefill(8, 512, (0.005,)))
DECODE = (_decode(1, 64, (0.004,)), _decode(1, 128, (0.013, 0.011, 0.012)))


def _wall(gpu: float) -> float:
    return gpu * 2 + 0.001


def _step_record(point: dict[str, Any], rank: int, kept_times: tuple[float, ...], on_gpu: bool) -> dict[str, Any]:
    decode = point["point_type"] == "decode"
    # A decode point has a step before the ones that are kept, which carries a prompt token with it.
    times = (0.09, *kept_times) if decode else kept_times
    kept = list(range(len(times)))[1 if decode else 0 :]
    method = "single_sample" if len(kept) == 1 else "upper_median"
    samples = [
        {"index": index, "wall_time": _wall(time), "basis": None, "start": None, "end": None, "graph": None}
        | ({"gpu_time": time} if on_gpu else {})
        for index, time in enumerate(times)
    ]
    record = {"counter_id": point["benchmark_id"], "dp_rank": rank}
    for name in ("wall_time", "gpu_time") if on_gpu else ("wall_time",):
        record[name] = contract.estimate_value(method, [samples[index][name] for index in kept])
    published = "gpu_time" if on_gpu else "wall_time"
    spread = contract.estimate_spread([samples[index][published] for index in kept], record[published])
    return record | {
        "scheduled_requests": contract.expected_scheduled_requests(point),
        "estimate": {"method": method, "sample_indices": kept, "spread": spread, "repeats": 0},
        "samples": samples,
    }


def _collect(
    root: Path,
    plan,
    cell,
    points=None,
    *,
    clock: str = "gpu",
    model: str | None = None,
    argv_model: str | None = None,
    context: dict[str, Any] | None = None,
    flags: tuple[str, ...] = (),
    edit=None,
) -> Path:
    """Write the folder of a collected cell and return it. ``flags`` are further arguments of the engine, and
    ``edit`` changes each rank result before it is written."""
    phase, ranks = cell.workload_kind, cell.topology.dp
    points = {"prefill": PREFILL, "decode": DECODE}[phase] if points is None else points
    on_gpu = clock == "gpu"
    pod = root / "raw" / "pod-0"
    pod.mkdir(parents=True)
    provenance = {
        "schema_name": "aic_fpm_collector_provenance",
        "schema_version": 1,
        "cell_id": cell.cell_id,
        "plan_sha256": plan.sha256,
        "attempt_id": FAKE_ATTEMPT_ID,
        "runtime": {"backend": "vllm", "backend_version": VLLM_VERSION},
    }
    (pod / COLLECTOR_PROVENANCE_FILENAME).write_text(json.dumps(provenance))

    argv = ["--model", argv_model or plan.model_path, "--kv-cache-dtype", cell.kv_cache_dtype, *flags]
    document = request_document(str(pod / "benchmark.json"), phases=(phase,), dp=ranks)
    document["run"] |= {"cell_id": cell.cell_id, "plan_sha256": plan.sha256, "attempt_id": FAKE_ATTEMPT_ID}
    layout = {axis: getattr(cell.topology, axis) for axis in ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")}
    document["target"] |= {"backend": "vllm", "backend_version": VLLM_VERSION, "layout": {**layout, "nodes": 1}}
    document["engine"]["kv_cache_dtype"] = cell.kv_cache_dtype
    document["measurement"] = {"clock": clock}
    warmed = any(point.state == "real" for point in points)
    record = {"requested": "auto", "resolved": None, "method": None, "reason": None}
    if phase == "decode":
        record |= {"resolved": "real" if warmed else "synthetic", "method": "shared_chains" if warmed else None}
        record |= context or {}
        document["state"] = {"decode_context": record["requested"]}
    text = contract.request_text(document)
    selfbench_host.write_cell_documents(
        root,
        Launch(
            spec=types.SimpleNamespace(engine_command=["stub", "--", *argv], wait_timeout_seconds=60),
            staged_files=(REQUEST_FILENAME,),
            preflight_command=(),
            host_timeout_seconds=120,
            request_text=text,
            request_sha256=contract.request_sha256(text),
            engine_argv=tuple(argv),
        ),
    )

    planned = [
        {
            "point_type": phase,
            "benchmark_id": number,
            "batch_size": point.batch,
            "total_prefill_tokens": point.new,
            "total_kv_read_tokens": point.cached,
            "sample_reasons": ["uniform"],
        }
        for number, point in enumerate(points, start=1)
    ]
    payloads = []
    for rank in range(ranks):
        payload = rank_result(document, rank, [], with_gpu_time=on_gpu)
        payload["producer"] |= {"name": "stub", "backend": "vllm"}
        payload["checks"] = []
        payload["engine"] |= {
            "name": "vllm",
            "version": VLLM_VERSION,
            "argv": argv,
            "model": {
                "path": model or plan.model_path,
                "architectures": list(DENSE_MODEL["architectures"]),
                "dtype": "bfloat16",
                "has_expert_layers": False,
            },
            "native": {
                "model": {"model_type": DENSE_MODEL["model_type"]},
                "parallel": {"prefill_context_parallel_size": 1, "enable_expert_parallel": False},
                "kv_cache": {"groups": [copy.deepcopy(_FULL_035)]},
            },
        }
        payload["engine"]["kv_cache"]["dtype"] = cell.kv_cache_dtype
        payload["protocol"]["state"] = {
            "prefill_prefix": {"requested": "auto", "resolved": None, "method": None, "reason": None},
            "decode_context": record,
        }
        payload["grid"] = {
            key: value for key, value in _Backend.rules.grid({"points": planned}).items() if key != "points"
        }
        payload["coverage"] = {"expected_points": len(points), "completed_points": len(points), "skipped_points": 0}
        payload["results"] = [
            {
                "point": {**coordinates, "sample_reasons": ["uniform", *point.stamps]},
                "state": point.state,
                "state_method": point.method,
                "fpms": [_step_record(coordinates, rank, point.gpu[rank], on_gpu)],
            }
            for coordinates, point in zip(planned, points, strict=True)
        ]
        if edit is not None:
            edit(payload)
        payloads.append(payload)
    paths = contract.result_paths(str(pod / "benchmark.json"), ranks)
    for path, payload in zip(paths["rank_paths"], payloads, strict=True):
        Path(path).write_text(json.dumps(payload, allow_nan=False))
    Path(paths["merged_path"]).write_text(json.dumps(merged_result(payloads), allow_nan=False))
    return root


def _rows(root: Path, plan, cell, points=None, **settings) -> list[dict[str, Any]]:
    """The rows of a collected cell, in the order of their coordinates."""
    _collect(root, plan, cell, points, **settings)
    rows = aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)
    return sorted(rows, key=lambda row: (row["batch_size"], row["total_kv_read_tokens"]))


def _publish(tmp_path: Path, plan, rows, **settings):
    return write_formal_database(plan, rows, systems_root=tmp_path / "systems" / "data", **settings)


def _sealed(pair) -> tuple[bytes, bytes]:
    return pair[0].read_bytes(), pair[1].read_bytes()


def _refused(call) -> str:
    with pytest.raises(ValueError) as refusal:
        call()
    return str(refusal.value)


def _rewrite_pair(pair, *, rows=None, sidecar=None) -> None:
    """Change a published pair and seal it again, so that only the rules of its policy can refuse it."""
    parquet, metadata = pair[:2]
    payload = json.loads(metadata.read_text())
    if rows is not None:
        changed = [rows(row) for row in pq.read_table(parquet).to_pylist()]
        pq.write_table(pa.Table.from_pylist(changed), parquet)
    if sidecar is not None:
        sidecar(payload)
    payload["parquet_sha256"] = hashlib.sha256(parquet.read_bytes()).hexdigest()
    metadata.write_text(json.dumps(payload))


# ---------------------------------------------------------------------------------------------------------------
# The rows and the pair
# ---------------------------------------------------------------------------------------------------------------


def test_the_collection_says_from_how_many_samples_each_rank_took_its_time(tmp_path):
    plan, cell = _on_two_ranks(_plan(tmp_path), "decode")
    points = (_decode(1, 64, (0.004,), (0.005, 0.006, 0.007)),)
    _collect(tmp_path / "cell", plan, cell, points)

    collection = validate_native_collection(cell, tmp_path / "cell/raw", expected_backend="vllm")

    (measured,) = collection.points
    assert collection.measurement_metric == "gpu_time"
    assert measured.rank_wall_times == ((0, 0.004), (1, 0.006))
    assert measured.rank_sample_counts == ((0, 1), (1, 3))


def test_gpu_timed_rows_hold_the_gpu_time_and_name_how_it_was_reduced(tmp_path):
    plan = _plan(tmp_path)
    prefill = _rows(tmp_path / "prefill", plan, _cell(plan, "prefill"))
    decode = _rows(tmp_path / "decode", plan, _cell(plan, "decode"))

    def named(rows):
        return [
            (row["latency_ms"], row["kv_seed_regime"], row["measurement_reduction"], row["source_sample_count"])
            for row in rows
        ]

    assert named(prefill) == [(3.0, "n/a", "single_sample", 1), (5.0, "n/a", "single_sample", 1)]
    assert named(decode) == [(4.0, "real_kv", "single_sample", 1), (12.0, "real_kv", "actual_upper_median", 3)]
    for row in (*prefill, *decode):
        assert (row["measurement_policy"], row["timing_scope"]) == (VLLM_SELFBENCH_CUDA_POLICY, "model_step_cuda")
        assert (row["warmup_repeats"], row["measurement_repeats"]) == (0, 1)
        assert "power_w" not in row


def test_a_row_names_the_samples_of_the_slowest_rank_and_of_the_lowest_one_of_a_tie(tmp_path):
    plan, cell = _on_two_ranks(_plan(tmp_path), "decode")
    points = (
        _decode(1, 64, (0.004,), (0.005, 0.006, 0.007)),
        _decode(1, 128, (0.009,), (0.005, 0.006, 0.007)),
        _decode(1, 256, (0.006,), (0.005, 0.006, 0.007)),
    )
    rows = _rows(tmp_path / "cell", plan, cell, points)

    assert [(row["latency_ms"], row["measurement_reduction"], row["source_sample_count"]) for row in rows] == [
        (6.0, "actual_upper_median", 3),
        (9.0, "single_sample", 1),
        (6.0, "single_sample", 1),
    ]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_only_the_rows_of_the_gpu_clock_have_the_three_columns(tmp_path, phase):
    gpu_plan, host_plan = _plan(tmp_path), _plan(tmp_path, "host")
    on_gpu = _rows(tmp_path / "gpu", gpu_plan, _cell(gpu_plan, phase))
    on_host = _rows(tmp_path / "host", host_plan, _cell(host_plan, phase), clock="host")

    assert set(on_gpu[0]) - set(on_host[0]) == CUDA_COLUMNS
    assert set(on_host[0]) <= set(on_gpu[0])
    assert {row["measurement_policy"] for row in on_host} == {SINGLE_SAMPLE_MEASUREMENT_POLICY}
    assert [row["latency_ms"] for row in on_host] == pytest.approx([2 * row["latency_ms"] + 1 for row in on_gpu])


def test_a_published_gpu_timed_pair_validates_and_is_the_form_of_the_data_library(tmp_path):
    plan = _plan(tmp_path)
    rows = [row for cell in plan.cells for row in _rows(tmp_path / cell.cell_id, plan, cell)]
    pair = _publish(tmp_path, plan, rows)

    committed = validate_formal_database_commit(*pair[:2], plan)

    sidecar = json.loads(pair[1].read_text())
    assert (sidecar["schema_version"], sidecar["measurement_policy"], sidecar["timing_scope"]) == (
        7,
        VLLM_SELFBENCH_CUDA_POLICY,
        GPU_TIMING_SCOPE,
    )
    assert (sidecar["warmup_repeats"], sidecar["measurement_repeats"], sidecar["row_count"]) == (0, 1, 4)
    assert set(committed["cell_rows"]) == {cell.cell_id for cell in plan.cells}
    assert VLLM_SELFBENCH_CUDA_POLICY in NATIVE_CUDA_POLICIES
    FpmLibraryMetadataV7.model_validate(sidecar)
    check_effective_measurement_policy(sidecar, backend="vllm", backend_version=VLLM_VERSION)
    # Published again, the pair keeps its rows. A pair on the clock of the host names no timing scope.
    before = pq.read_table(pair[0])
    assert _publish(tmp_path, plan, rows)[2] == ()
    assert pq.read_table(pair[0]).equals(before)
    host = _plan(tmp_path, "host")
    on_host = _rows(tmp_path / "host", host, _cell(host, "prefill"), clock="host")
    _parquet, metadata, _skipped = _publish(tmp_path / "host", host, on_host)
    assert "timing_scope" not in json.loads(metadata.read_text())


def test_a_gpu_timed_cell_joins_a_pair_of_its_policy(tmp_path):
    plan = _plan(tmp_path)
    prefill, decode = _cell(plan, "prefill"), _cell(plan, "decode")
    pair = _publish(tmp_path, plan, _rows(tmp_path / "prefill", plan, prefill))
    first = validate_formal_database_commit(*pair[:2], plan, required_cells=(prefill,))["cell_rows"]

    assert _publish(tmp_path, plan, _rows(tmp_path / "decode", plan, decode))[2] == ()

    committed = validate_formal_database_commit(*pair[:2], plan)
    assert (committed["row_count"], committed["timing_scope"]) == (4, GPU_TIMING_SCOPE)
    assert committed["cell_rows"][prefill.cell_id] == first[prefill.cell_id]


# ---------------------------------------------------------------------------------------------------------------
# What a backend may say of its rows
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("published", "found"),
    [
        (("wall_time", VLLM_SELFBENCH_CUDA_POLICY, 0, 1), "time 'wall_time' of a point under .* with 0 .* and 1 "),
        (("gpu_time", VLLM_SELFBENCH_CUDA_POLICY, 2, 1), "time 'gpu_time' of a point under .* with 2 .* and 1 "),
        (("gpu_time", VLLM_SELFBENCH_CUDA_POLICY, 0, 3), "time 'gpu_time' of a point under .* with 0 .* and 3 "),
        (("gpu_time", SINGLE_SAMPLE_MEASUREMENT_POLICY, 0, 1), "holds the wall time of each rank only"),
        (("gpu_time", "vllm_native_ar_model_step_cuda_v1", 0, 1), "holds the wall time of each rank only"),
        (("wall_time", SINGLE_SAMPLE_MEASUREMENT_POLICY, 0, 1), "name the time 'gpu_time', and backend 'vllm' pub"),
    ],
    ids=["wall-time", "warm-up", "repeats", "host-policy", "another-cuda-policy", "another-time-than-the-results"],
)
def test_the_gpu_time_is_published_under_its_policy_alone(tmp_path, monkeypatch, published, found):
    plan = _plan(tmp_path)
    cell = _cell(plan, "prefill")
    _collect(tmp_path / "cell", plan, cell)
    monkeypatch.setattr(_Backend, "published_measurement", lambda *_: PublishedMeasurement(*published))

    with pytest.raises(ValueError, match=found):
        aggregate_cell(plan, cell, tmp_path / "cell", expected_attempt_id=FAKE_ATTEMPT_ID)


def test_the_wall_time_of_a_run_on_the_host_clock_is_not_published_as_gpu_time(tmp_path, monkeypatch):
    plan = _plan(tmp_path, "host")
    cell = _cell(plan, "prefill")
    _collect(tmp_path / "cell", plan, cell, clock="host")
    published = PublishedMeasurement("gpu_time", VLLM_SELFBENCH_CUDA_POLICY, 0, 1)
    monkeypatch.setattr(_Backend, "published_measurement", lambda *_: published)

    with pytest.raises(ValueError, match="name the time 'wall_time', and backend 'vllm' publishes the time 'gpu_time'"):
        aggregate_cell(plan, cell, tmp_path / "cell", expected_attempt_id=FAKE_ATTEMPT_ID)


def test_a_gpu_timed_row_needs_the_sample_count_of_its_rank(tmp_path, monkeypatch):
    plan = _plan(tmp_path)
    cell = _cell(plan, "prefill")
    _collect(tmp_path / "cell", plan, cell)
    collection = validate_native_collection(cell, tmp_path / "cell/raw", expected_backend="vllm")
    points = tuple(dataclasses.replace(point, rank_sample_counts=None) for point in collection.points)
    without = dataclasses.replace(collection, points=points)
    monkeypatch.setattr(database, "validate_native_collection", lambda *_a, **_k: without)

    with pytest.raises(ValueError, match="does not say how many samples the time of rank 0 was reduced from"):
        aggregate_cell(plan, cell, tmp_path / "cell", expected_attempt_id=FAKE_ATTEMPT_ID)


def test_a_collection_with_power_is_not_published_as_gpu_time(tmp_path, monkeypatch):
    plan = _plan(tmp_path, fpm_measure_power=True)
    cell = _cell(plan, "prefill")
    _collect(tmp_path / "cell", plan, cell)
    collection = validate_native_collection(cell, tmp_path / "cell/raw", expected_backend="vllm")
    powered = dataclasses.replace(collection, power_window=True)
    monkeypatch.setattr(database, "validate_native_collection", lambda *_a, **_k: powered)

    with pytest.raises(ValueError, match="publishes the points of a collection with power under"):
        aggregate_cell(plan, cell, tmp_path / "cell", expected_attempt_id=FAKE_ATTEMPT_ID)


# ---------------------------------------------------------------------------------------------------------------
# The cached state
# ---------------------------------------------------------------------------------------------------------------

DENSE_CONTEXT = {"reason": "dense_model_content_insensitive"}
DENSE_POINTS = (_decode(1, 64, (0.004,), regime=DENSE_SKIP), _decode(1, 128, (0.009,), regime=DENSE_SKIP))


def _regimes(tmp_path: Path, plan=None, points=DENSE_POINTS, context=DENSE_CONTEXT, **settings) -> set[str]:
    plan = _plan(tmp_path) if plan is None else plan
    rows = _rows(tmp_path / "campaign/cells/cell", plan, _cell(plan, "decode"), points, context=context, **settings)
    return {row["kv_seed_regime"] for row in rows}


def test_a_dense_cell_without_a_cached_state_is_published_under_the_dense_regime(tmp_path):
    plan = _plan(tmp_path)
    assert _regimes(tmp_path, plan) == {DENSE_SKIP}
    # The sidecar names the cell, and the pair validates.
    cell = _cell(plan, "decode")
    rows = aggregate_cell(plan, cell, tmp_path / "campaign/cells/cell", expected_attempt_id=FAKE_ATTEMPT_ID)
    pair = _publish(tmp_path, plan, rows)
    committed = validate_formal_database_commit(*pair[:2], plan, required_cells=(cell,))
    assert committed["kv_seed_classification"] == {"policy": "dense_full_attention_v1", "cells": [cell.cell_id]}


def test_a_dense_cell_of_the_host_clock_has_the_same_regime(tmp_path):
    assert _regimes(tmp_path, _plan(tmp_path, "host"), clock="host") == {DENSE_SKIP}


def test_the_warm_up_record_of_a_decode_cell_is_the_one_of_its_protocol(tmp_path):
    plan = _plan(tmp_path)
    cell = _cell(plan, "decode")
    asked_for = {"requested": "synthetic", "reason": "flag_off"}
    records = {}
    for name, points, context in (
        ("warmed", DECODE, None),
        ("dense", DENSE_POINTS, DENSE_CONTEXT),
        ("flag-off", (_decode(1, 64, (0.004,), regime="skip:flag_off"),), asked_for),
    ):
        _collect(tmp_path / name, plan, cell, points, context=context)
        collection = validate_native_collection(cell, tmp_path / name / "raw", expected_backend="vllm")
        records[name] = collection.kvwarm_meta, {point.kv_seed_regime for point in collection.points}

    assert records == {
        "warmed": (
            {"enabled": True, "warm_eligible": True, "skip_reason": None, "method": "shared_chains"},
            {"real_kv"},
        ),
        "dense": (
            {"enabled": True, "warm_eligible": False, "skip_reason": DENSE_CONTEXT["reason"], "method": None},
            {DENSE_SKIP},
        ),
        "flag-off": (
            {"enabled": False, "warm_eligible": False, "skip_reason": "flag_off", "method": None},
            {"skip:flag_off"},
        ),
    }


@pytest.mark.parametrize(
    ("reason", "requested"),
    [("flag_off", "synthetic"), ("prefix_caching_disabled", "auto"), ("a_reason_nobody_knows", "auto")],
)
def test_a_cell_whose_context_was_not_warmed_is_never_published_as_legacy(tmp_path, reason, requested):
    points = (_decode(1, 64, (0.004,), regime=f"skip:{reason}"),)
    context = {"reason": reason, "requested": requested}
    assert _regimes(tmp_path, points=points, context=context) == {"fake_fallback"}


def test_a_warmed_cell_keeps_the_points_that_the_warm_up_did_not_reach(tmp_path):
    points = (_decode(1, 64, (0.004,)), _decode(1, 128, (0.009,), regime="fake_fallback"))
    assert _regimes(tmp_path, points=points, context=None) == {"real_kv", "fake_fallback"}


def _set(*path_and_value):
    *path, value = path_and_value

    def edit(payload):
        for key in path[:-1]:
            payload = payload[key]
        payload[path[-1]] = value

    return edit


@pytest.mark.parametrize(
    "edit",
    [
        _set("engine", "native", "kv_cache", "groups", [{**_FULL_035, "sliding_window": 512}]),
        _set("engine", "native", "kv_cache", "groups", []),
        _set("engine", "native", "kv_cache", None),
        _set("engine", "native", "model", "model_type", "llama"),
        _set("engine", "native", "model", {}),
        _set("engine", "native", "parallel", "enable_expert_parallel", True),
        _set("engine", "native", "parallel", "prefill_context_parallel_size", 2),
        _set("engine", "native", "parallel", {}),
        _set("engine", "native", {"another": "record"}),
        _set("engine", "model", "architectures", ["OtherForCausalLM"]),
        _set("engine", "model", "path", "org/another-model"),
    ],
    ids=[
        "sliding-window",
        "no-group",
        "no-cache-record",
        "model-type",
        "no-model-record",
        "expert-parallel",
        "prefill-context-parallel",
        "no-parallel-record",
        "another-native-record",
        "architecture",
        "another-model",
    ],
)
def test_the_dense_regime_needs_the_evidence_of_the_engine(tmp_path, edit):
    assert _regimes(tmp_path, edit=edit) == {"fake_fallback"}


SNAPSHOT = "/models/hub/models--org--dense-model/snapshots/" + "c" * 40


def _launch_files(tmp_path: Path, plan, **mount):
    """The files of the launch of the cell of ``_regimes``, and ``plan`` with the hash of its deployment inputs."""
    overrides = {"K8sConfig": mount}
    campaign = tmp_path / "campaign"
    root = campaign / "cells/cell"
    root.mkdir(parents=True)
    (campaign / "generator-overrides.json").write_text(json.dumps(overrides))
    for name in ("fpm_env.sh", "collector-runtime-env.sh"):
        (root / name).write_text("")
    path = plan.model_path
    if mount:
        path = f"{mount['k8s_pvc_mount_path']}/{mount['k8s_model_path_in_pvc']}"
    (root / "generator-request.json").write_text(json.dumps({"ServiceConfig": {"model_path": path}}))
    return dataclasses.replace(plan, generator_config_sha256=_canonical_hash(with_kv_warmup_defaults(overrides)))


def test_the_model_of_a_volume_is_the_one_that_the_arguments_of_the_engine_name(tmp_path):
    # The run script of such a cell starts the launcher, so the arguments are read from the result.
    plan = _launch_files(tmp_path, _plan(tmp_path), k8s_pvc_mount_path="/volume", k8s_model_path_in_pvc="dense")
    assert not (tmp_path / "campaign/cells/cell/run.sh").exists()
    assert _regimes(tmp_path, plan, model="/volume/dense", argv_model="/volume/dense") == {DENSE_SKIP}


@pytest.mark.parametrize(
    ("revision", "regime"), [("c" * 40, DENSE_SKIP), ("d" * 40, "fake_fallback"), (None, "fake_fallback")]
)
def test_the_hub_snapshot_of_the_launched_model_needs_the_revision_of_the_plan(tmp_path, revision, regime):
    plan = _launch_files(tmp_path, _plan(tmp_path))
    if revision is not None:

        class Pinned(type(plan)):
            # Stands for the profile of a plan that pins its model.
            fpm_profile = types.SimpleNamespace(model_revision=revision)

            def deployment_profile(self, _cell):
                return None

        plan = Pinned(**{field.name: getattr(plan, field.name) for field in dataclasses.fields(plan) if field.init})
    assert _regimes(tmp_path, plan, model=SNAPSHOT) == {regime}


# ---------------------------------------------------------------------------------------------------------------
# Two clocks and one pair
# ---------------------------------------------------------------------------------------------------------------

CLOCKS = {
    "gpu": (VLLM_SELFBENCH_CUDA_POLICY, "cuda-event"),
    "host": (SINGLE_SAMPLE_MEASUREMENT_POLICY, "host"),
}


def _clocked_rows(tmp_path: Path, clock: str, phase: str):
    plan = _plan(tmp_path, clock)
    return plan, _rows(tmp_path / f"{clock}-{phase}", plan, _cell(plan, phase), clock=clock)


@pytest.mark.parametrize(("published", "incoming"), [("gpu", "host"), ("host", "gpu")])
def test_a_pair_takes_no_cell_of_the_other_clock(tmp_path, published, incoming):
    pair = _publish(tmp_path, *_clocked_rows(tmp_path, published, "prefill"))
    before = _sealed(pair)
    plan, rows = _clocked_rows(tmp_path, incoming, "decode")

    text = _refused(lambda: _publish(tmp_path, plan, rows))

    assert text.startswith("cannot mix GPU-timed and host-clock FPM rows in one database: ")
    held, carried = CLOCKS[published][0], CLOCKS[incoming][0]
    assert f"The published pair holds {held!r}; the incoming rows carry {carried!r}" in text
    assert f"To add to the published pair, collect on its clock (--fpm-timing-source {CLOCKS[published][1]})." in text
    assert KEEP_BOTH in text and text.endswith(f"Nothing was written: {pair[0]}")
    assert _sealed(pair) == before


@pytest.mark.parametrize(("published", "incoming"), [("gpu", "host"), ("host", "gpu")])
def test_a_published_cell_that_arrives_on_the_other_clock_is_refused_and_not_skipped(tmp_path, published, incoming):
    pair = _publish(tmp_path, *_clocked_rows(tmp_path, published, "prefill"))
    before = _sealed(pair)
    plan, rows = _clocked_rows(tmp_path, incoming, "prefill")

    text = _refused(lambda: _publish(tmp_path, plan, rows))

    # The pair holds the cell, so the clock of the pair would add nothing, and none is advised.
    assert text.startswith("cannot mix GPU-timed and host-clock FPM rows") and "--fpm-timing-source" not in text
    assert _sealed(pair) == before


def test_the_cells_of_one_collection_have_one_clock(tmp_path):
    plan = _plan(tmp_path)
    rows = _rows(tmp_path / "prefill", plan, _cell(plan, "prefill"))
    rows += _rows(tmp_path / "decode", plan, _cell(plan, "decode"), clock="host")

    text = _refused(lambda: _publish(tmp_path, plan, rows))

    assert "The cells of this collection ended on different clocks" in text
    assert "The published pair holds no rows" in text
    assert not list((tmp_path / "systems").rglob("fpm_forward_perf.parquet"))


def test_rows_from_before_the_policy_column_are_rows_of_the_host_clock(tmp_path):
    plan, rows = _clocked_rows(tmp_path, "host", "prefill")
    _publish(tmp_path, plan, [{key: row[key] for key in row if key != "measurement_policy"} for row in rows])

    text = _refused(lambda: _publish(tmp_path, *_clocked_rows(tmp_path, "gpu", "decode")))

    assert text.startswith("cannot mix GPU-timed and host-clock FPM rows")
    assert f"The published pair holds {SINGLE_SAMPLE_MEASUREMENT_POLICY!r};" in text


def _dynamo_rows(tmp_path: Path, phase: str, *, plan=None):
    """The rows that the plan of Dynamo's vLLM worker of the same configuration publishes, made of the rows of the
    contract: the cell id and the source plan are those of its own cell."""
    plan = _plan(tmp_path, None) if plan is None else plan
    _own, rows = _clocked_rows(tmp_path / "dynamo", "host", phase)
    return plan, [{**row, "cell_id": _cell(plan, phase).cell_id, "source_plan_sha256": plan.sha256} for row in rows]


def test_a_plan_of_dynamos_worker_is_told_of_no_clock(tmp_path):
    pair = _publish(tmp_path, *_clocked_rows(tmp_path, "gpu", "prefill"))
    text = _refused(lambda: _publish(tmp_path, *_dynamo_rows(tmp_path, "decode")))

    assert f"The published pair was collected on the other clock. {KEEP_BOTH}. To replace" in text
    assert "--fpm-timing-source" not in text and pair[0].is_file()


@pytest.mark.parametrize("clock", ["gpu", "host"])
def test_the_two_producers_of_one_configuration_share_no_pair(tmp_path, clock):
    own_plan, own_rows = _clocked_rows(tmp_path, clock, "prefill")
    dynamo, dynamo_rows = _dynamo_rows(tmp_path, "prefill")
    own, other = _cell(own_plan, "prefill"), _cell(dynamo, "prefill")
    assert database.other_producer_cell_id(own_plan, own) == other.cell_id
    assert database.other_producer_cell_id(dynamo, other) == own.cell_id

    pair = _publish(tmp_path, dynamo, dynamo_rows)
    before = _sealed(pair)
    text = _refused(lambda: _publish(tmp_path, own_plan, own_rows))
    assert text.startswith(
        f"cannot publish cell {own.cell_id} ({POINT_SOURCE_AISIM_VLLM}) into a database that holds cell {other.cell_id}"
    )
    # No clock adds the cell, so none is advised.
    assert "--fpm-timing-source" not in text and KEEP_BOTH in text
    assert _sealed(pair) == before

    _publish(tmp_path / "other", own_plan, own_rows)
    text = _refused(lambda: _publish(tmp_path / "other", dynamo, dynamo_rows))
    assert text.startswith(f"cannot publish cell {other.cell_id} (dynamo_native_self_benchmark) into a database")
    # A cell of another configuration of the other producer is one more cell on the clock of the host.
    if clock == "host":
        assert _publish(tmp_path / "other", *_dynamo_rows(tmp_path / "decode", "decode"))[2] == ()


def test_a_cell_with_one_producer_or_with_an_id_of_its_own_has_no_twin(tmp_path):
    plan = _plan(tmp_path)
    cell = _cell(plan, "prefill")
    assert database.other_producer_cell_id(dataclasses.replace(plan, backend="sglang"), cell) is None
    assert database.other_producer_cell_id(plan, dataclasses.replace(cell, cell_id="fpm-stand-in")) is None


def _pair_of_another_policy(tmp_path: Path, policy: str, **columns):
    """A published pair on the clock of the host, sealed again under ``policy``."""
    pair = _publish(tmp_path, *_clocked_rows(tmp_path, "host", "decode"))
    counts = {key: columns[key] for key in ("warmup_repeats", "measurement_repeats") if key in columns}
    scope = {"timing_scope": columns["timing_scope"]} if "timing_scope" in columns else {}
    _rewrite_pair(
        pair,
        rows=lambda row: {**row, "measurement_policy": policy, **columns},
        sidecar=lambda payload: payload.update(measurement_policy=policy, **counts, **scope),
    )
    return pair


def _power_window_pair(tmp_path: Path):
    plan, rows = _dynamo_rows(tmp_path, "decode")
    powered = [{**row, "measurement_policy": POWER_WINDOW_MEASUREMENT_POLICY, "power_w": 300.0} for row in rows]
    return _publish(tmp_path, plan, powered)


def _median_pair(tmp_path: Path):
    return _pair_of_another_policy(
        tmp_path,
        VLLM_PREFIX_SEED_MEDIAN_POLICY,
        state_protocol=GLM_PRODUCER_PROTOCOL["state_protocol"],
        timing_boundary=GLM_TIMING_BOUNDARY,
        global_warmup_iterations=0,
        **{key: GLM_PRODUCER_PROTOCOL[key] for key in ("warmup_repeats", "measurement_repeats")},
    )


def _native_cuda_pair(tmp_path: Path):
    columns = {"timing_scope": GPU_TIMING_SCOPE, "measurement_reduction": "single_sample", "source_sample_count": 1}
    return _pair_of_another_policy(tmp_path, "vllm_native_ar_model_step_cuda_v1", **columns)


@pytest.mark.parametrize("incoming", ["gpu", "host"])
@pytest.mark.parametrize(
    ("published", "held"),
    [
        (_power_window_pair, POWER_WINDOW_MEASUREMENT_POLICY),
        (_median_pair, VLLM_PREFIX_SEED_MEDIAN_POLICY),
        (_native_cuda_pair, "vllm_native_ar_model_step_cuda_v1"),
    ],
    ids=["power-window", "median", "another-cuda-policy"],
)
def test_a_pair_of_a_policy_that_the_backend_never_collects_takes_no_row_of_either_clock(
    tmp_path, published, held, incoming
):
    pair = published(tmp_path)
    before = _sealed(pair)
    plan, rows = _clocked_rows(tmp_path / "incoming", incoming, "prefill")

    assert _refused(lambda: _publish(tmp_path, plan, rows)) == (
        "cannot add these FPM rows to a published pair of another measurement policy: the sidecar holds one "
        f"measurement_policy, which binds every row of the pair. The published pair holds {held!r}; the "
        f"incoming rows carry {CLOCKS[incoming][0]!r}. {KEEP_BOTH}. To replace the published pair, move it away "
        f"first. Nothing was written: {pair[0]}"
    )
    assert _sealed(pair) == before


def test_rows_with_power_do_not_join_a_gpu_timed_pair(tmp_path):
    pair = _publish(tmp_path, *_clocked_rows(tmp_path, "gpu", "prefill"))
    before = _sealed(pair)
    plan, rows = _dynamo_rows(tmp_path, "decode")
    powered = [{**row, "measurement_policy": POWER_WINDOW_MEASUREMENT_POLICY, "power_w": 300.0} for row in rows]

    text = _refused(lambda: _publish(tmp_path, plan, powered))

    assert f"holds {VLLM_SELFBENCH_CUDA_POLICY!r}; the incoming rows carry {POWER_WINDOW_MEASUREMENT_POLICY!r}" in text
    assert _sealed(pair) == before


@pytest.mark.parametrize("policy", [["policy"], {"name": "policy"}], ids=["list", "object"])
def test_a_sidecar_policy_that_is_no_text_names_no_policy(tmp_path, policy):
    # Such a value is the policy of no row. A pair that names the scope of a model step takes no row under it, and
    # a pair that names no scope is one on the clock of the host.
    scoped = _native_cuda_pair(tmp_path)
    _rewrite_pair(scoped, sidecar=lambda payload: payload.update(measurement_policy=policy))
    plan, rows = _clocked_rows(tmp_path / "incoming", "host", "prefill")
    assert "published pair of another measurement policy" in _refused(lambda: _publish(tmp_path, plan, rows))

    host = _publish(tmp_path / "host", *_clocked_rows(tmp_path / "host", "host", "decode"))
    _rewrite_pair(host, sidecar=lambda payload: payload.update(measurement_policy=policy))
    _publish(tmp_path / "host", plan, rows)
    assert json.loads(host[1].read_text())["measurement_policy"] == SINGLE_SAMPLE_MEASUREMENT_POLICY


# ---------------------------------------------------------------------------------------------------------------
# The other contracts of a pair: the settings of a power cap, and the capture limit of the prefill graphs
# ---------------------------------------------------------------------------------------------------------------


def _cap_aware_rows(tmp_path: Path):
    plan, rows = _dynamo_rows(tmp_path, "decode")
    cap = {"enforced_tgp_cap_mw": None, "nominal_tier_bps": None, "power_w": 650.0}
    return plan, [{**row, **cap, "measurement_policy": TGP_MEASUREMENT_POLICY} for row in rows]


@pytest.mark.parametrize("cap", [{}, {"enforced_tgp_cap_mw": 475_000, "nominal_tier_bps": None, "power_w": None}])
def test_gpu_timed_rows_are_not_published_with_the_limits_of_a_power_cap(tmp_path, cap):
    plan, rows = _clocked_rows(tmp_path, "gpu", "prefill")
    rows = [{**row, **cap} for row in rows]

    text = _refused(lambda: _publish(tmp_path, plan, rows, tgp_limits=LIMITS))

    assert text.startswith("GPU-timed FPM rows cannot be published with tgp_limits: ")
    assert VLLM_SELFBENCH_CUDA_POLICY in text and TGP_MEASUREMENT_POLICY in text
    if cap:
        with pytest.raises(ValueError, match="^cap-aware FPM publication requires tgp_limits$"):
            _publish(tmp_path, plan, rows)
    assert not (tmp_path / "systems").exists()


def test_a_cap_aware_pair_and_a_gpu_timed_pair_take_no_row_of_each_other(tmp_path):
    plan, rows = _clocked_rows(tmp_path, "gpu", "prefill")
    cap_plan, cap_rows = _cap_aware_rows(tmp_path)

    gpu_timed = _publish(tmp_path / "gpu", plan, rows)
    cap_aware = _publish(tmp_path / "cap", cap_plan, cap_rows, tgp_limits=LIMITS)
    before = _sealed(gpu_timed), _sealed(cap_aware)

    message = "cannot merge FPM profiles with different TGP contracts"
    with pytest.raises(ValueError, match=message):
        _publish(tmp_path / "gpu", cap_plan, cap_rows, tgp_limits=LIMITS)
    with pytest.raises(ValueError, match=message):
        _publish(tmp_path / "cap", plan, rows)
    assert (_sealed(gpu_timed), _sealed(cap_aware)) == before


@pytest.mark.parametrize("found_in", ["sidecar", "columns"])
def test_a_gpu_timed_pair_with_the_settings_of_a_power_cap_is_refused(tmp_path, found_in):
    plan, rows = _clocked_rows(tmp_path, "gpu", "prefill")
    pair = _publish(tmp_path, plan, rows)
    if found_in == "sidecar":
        _rewrite_pair(pair, sidecar=lambda payload: payload.update(tgp_limits=LIMITS))
    else:
        _rewrite_pair(pair, rows=lambda row: {**row, "enforced_tgp_cap_mw": 475_000})

    for call in (lambda: validate_formal_database_commit(*pair[:2], plan), lambda: _publish(tmp_path, plan, rows)):
        assert _refused(call) == "FPM TGP settings require the cap-aware measurement policy"


def test_the_capture_limit_of_the_prefill_graphs_stands_beside_the_gpu_clock(tmp_path):
    plan, rows = _clocked_rows(tmp_path, "gpu", "prefill")
    pair = _publish(tmp_path, plan, rows)
    _rewrite_pair(pair, sidecar=lambda payload: payload.update(prefill_cuda_graph_max_tokens=512))

    # Cells of the same plan and decode cells of any plan join the pair, and the limit stays.
    _publish(tmp_path, *_clocked_rows(tmp_path, "gpu", "decode"))
    sidecar = validate_formal_database_commit(*pair[:2], plan)
    assert (sidecar["prefill_cuda_graph_max_tokens"], sidecar["timing_scope"]) == (512, GPU_TIMING_SCOPE)
    before = _sealed(pair)

    # A prefill cell of another plan does not, and the clock is asked before the limit is.
    another = [{**row, "cell_id": "fpm-another-cell", "source_plan_sha256": "0" * 64} for row in rows]
    with pytest.raises(ValueError, match="cannot merge prefill rows from another collection plan"):
        _publish(tmp_path, plan, another)
    on_host = [
        {key: value for key, value in row.items() if key not in CUDA_COLUMNS}
        | {"measurement_policy": SINGLE_SAMPLE_MEASUREMENT_POLICY}
        for row in another
    ]
    with pytest.raises(ValueError, match="cannot mix GPU-timed and host-clock FPM rows"):
        _publish(tmp_path, plan, on_host)
    assert _sealed(pair) == before


# ---------------------------------------------------------------------------------------------------------------
# Pairs that break the policy, and the clock of the plan
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rows", "sidecar", "message"),
    [
        (None, lambda payload: payload.pop("timing_scope"), "requires schema 7, vllm and timing_scope"),
        (None, lambda payload: payload.update(timing_scope="wall"), "requires schema 7, vllm and timing_scope"),
        (
            None,
            lambda payload: payload.update(measurement_policy=SINGLE_SAMPLE_MEASUREMENT_POLICY),
            "GPU-timed rows must match the sidecar measurement_policy",
        ),
        ({"timing_scope": "wall"}, None, "must match the sidecar measurement_policy and timing_scope"),
        ({"measurement_policy": SINGLE_SAMPLE_MEASUREMENT_POLICY}, None, "must match the sidecar measurement_policy"),
        ({"source_sample_count": 3}, None, "disagree: found 'single_sample' with 3"),
        ({"source_sample_count": 0}, None, "disagree: found 'single_sample' with 0"),
        ({"measurement_reduction": "actual_upper_median"}, None, "disagree: found 'actual_upper_median' with 1"),
        ({"measurement_reduction": "mean", "source_sample_count": 3}, None, "disagree: found 'mean' with 3"),
        ({"execution_profile": "decoder_replay"}, None, "require the full text execution identity"),
        ("without-columns", None, "missing schema-v7 columns|attempt-bound schema-v7/v8 row-key contract"),
    ],
    ids=[
        "sidecar-without-scope",
        "sidecar-other-scope",
        "sidecar-host-policy",
        "row-other-scope",
        "row-host-policy",
        "single-sample-of-three",
        "zero-samples",
        "median-of-one",
        "unknown-reduction",
        "config-bound-execution",
        "columns-missing",
    ],
)
def test_a_pair_that_breaks_the_policy_is_refused_when_it_is_read_and_at_the_next_merge(
    tmp_path, rows, sidecar, message
):
    plan, published = _clocked_rows(tmp_path, "gpu", "prefill")
    pair = _publish(tmp_path, plan, published)
    change = None
    if rows == "without-columns":

        def change(row):
            return {key: value for key, value in row.items() if key not in CUDA_COLUMNS}

    elif rows is not None:

        def change(row):
            return {**row, **rows}

    _rewrite_pair(pair, rows=change, sidecar=sidecar)

    with pytest.raises(ValueError, match=message):
        validate_formal_database_commit(*pair[:2], plan)
    with pytest.raises(ValueError, match=message):
        _publish(tmp_path, *_clocked_rows(tmp_path, "gpu", "decode"))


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
def test_rows_that_break_the_policy_are_not_published(tmp_path, changes, message):
    plan, rows = _clocked_rows(tmp_path, "gpu", "prefill")
    assert set(EXECUTION_COLUMNS) <= set(rows[0])
    with pytest.raises(ValueError, match=message):
        _publish(tmp_path, plan, [{**row, **changes} for row in rows])
    assert not list((tmp_path / "systems").rglob("fpm_forward_perf.parquet"))


@pytest.mark.parametrize("published", ["gpu", "host"])
@pytest.mark.parametrize("planned", ["gpu", "host", None])
def test_a_published_pair_is_held_to_the_clock_of_the_plan(tmp_path, published, planned):
    plan, rows = _clocked_rows(tmp_path, published, "prefill")
    pair = _publish(tmp_path, plan, rows)
    # The clock of the plan in hand is changed alone: its hash stays that of the published rows.
    source = TIMING_SOURCES.get(planned)
    plan = dataclasses.replace(plan, options=dataclasses.replace(plan.options, timing_source=source))

    def read():
        return validate_formal_database_commit(*pair[:2], plan, required_cells=(_cell(plan, "prefill"),))

    if planned in (published, None):
        assert read()["row_count"] == 2
        return
    assert _refused(read) == (
        f"committed FPM measurement_policy {CLOCKS[published][0]!r} differs from the clock of the plan, which "
        f"freezes {CLOCKS[planned][1]!r} (--fpm-timing-source)"
    )


@pytest.mark.parametrize("clock", ["gpu", "host"])
def test_the_identity_that_is_read_back_of_a_saved_plan_holds_its_clock(tmp_path, monkeypatch, clock):
    plan, rows = _clocked_rows(tmp_path, clock, "prefill")
    pair = _publish(tmp_path, plan, rows)
    identity = saved_plan_identity(json.loads(json.dumps(plan.to_dict())))
    assert identity.options.timing_source == plan.options.timing_source == CLOCKS[clock][1]

    def read(plan):
        return validate_formal_database_commit(*pair[:2], plan, required_cells=(_cell(plan, "prefill"),))

    assert read(identity)["row_count"] == 2
    other = CLOCKS["host" if clock == "gpu" else "gpu"][1]
    with pytest.raises(ValueError, match="differs from the clock of the plan"):
        read(dataclasses.replace(identity, options=dataclasses.replace(identity.options, timing_source=other)))


# ---------------------------------------------------------------------------------------------------------------
# The loader of crates/core
# ---------------------------------------------------------------------------------------------------------------


def test_the_native_loader_prices_the_published_rows_with_the_gpu_time(tmp_path, monkeypatch):
    engine = pytest.importorskip("aisim_core.sdk.engine", reason="the native extension is not built")
    from aisim_core.sdk.operations.fpm_forward import _CELL_MATCH_COLUMNS, _norm_identity
    from aisim_core.sdk.perf_database import PerfDatabase

    plan = _plan(tmp_path)
    points = (
        _decode(1, 64, (0.005,)),
        _decode(1, 128, (0.018,), regime="fake_fallback"),
        _decode(1, 256, (0.013, 0.011, 0.012)),
    )
    prefill = _rows(tmp_path / "prefill", plan, _cell(plan, "prefill"))
    decode = _rows(tmp_path / "decode", plan, _cell(plan, "decode"), points)
    parquet, metadata, _skipped = _publish(tmp_path, plan, [*prefill, *decode])
    validate_formal_database_commit(parquet, metadata, plan)
    systems = tmp_path / "systems"
    spec = Path(__file__).resolve().parents[3] / "src/aisim_core/systems" / f"{plan.system}.yaml"
    (systems / spec.name).write_bytes(spec.read_bytes())
    monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "1")

    def load():
        # The tables of a file are kept as long as one handle of it lives, so each load has a handle of its own.
        read = PerfDatabase(plan.system, plan.backend, VLLM_VERSION, systems_root=str(systems))
        return engine.EngineHandle.for_database(read, systems_path=str(systems))

    def priced(row, handle):
        phase, batch = row["workload_kind"], row["batch_size"]
        operation = {
            "name": f"fpm_forward_{phase}",
            "phase": phase,
            "model_path": row["model_path"],
            "match_identity": [_norm_identity(row[key]) for key in _CELL_MATCH_COLUMNS],
            "sol_ops": [],
            "interpolation": "direct",
        }
        tokens = row["total_prefill_tokens"] if phase == "prefill" else row["total_kv_read_tokens"]
        (answer,) = handle.evaluate_ops_json(
            json.dumps([{"FpmForward": operation}]), is_context=phase == "prefill", batch_size=batch, s=tokens // batch
        )
        return answer[1]

    handle = load()
    assert [priced(row, handle) for row in prefill] == pytest.approx([3.0, 5.0])
    assert [priced(row, handle) for row in (decode[0], decode[2])] == pytest.approx([5.0, 12.0])
    # The point that the warm-up did not reach is published as it was measured, and the measured curve of the loader
    # leaves it out.
    assert decode[1]["latency_ms"] == pytest.approx(18.0)
    assert 5.0 < priced(decode[1], handle) < 12.0

    # The loader takes the capture limit of the prefill graphs beside the CUDA policy, as the publication does, and
    # refuses the settings of a power cap there.
    del handle
    _rewrite_pair((parquet, metadata), sidecar=lambda payload: payload.update(prefill_cuda_graph_max_tokens=512))
    assert priced(prefill[0], load()) == pytest.approx(3.0)
    _rewrite_pair((parquet, metadata), sidecar=lambda payload: payload.update(tgp_limits=LIMITS))
    with pytest.raises(Exception, match="FPM tgp_limits requires the cap-aware measurement policy"):
        priced(prefill[0], load())
