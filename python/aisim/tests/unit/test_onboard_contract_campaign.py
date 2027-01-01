# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The readers of a campaign whose backend gives the observations of its workers and the expected graphs.

A STUB backend is registered under ``vllm`` and gives what AISim's vLLM backend gives of a collected cell: the
observations of the workers under ``observed_workers`` and no ``identity``, and with each point of the measurement
evidence the ``regime``, the graph the point is expected to run on. The campaign is the one of
``test_support_validation_workflow``, with the plan and the cells of the self-benchmark contract in the place of the
ones of Dynamo's vLLM worker, so the repeatability comparison, the readiness check of the collector and the guided
route read it from end to end.

No test starts an engine or a pod, and every value is FAKE.
"""

from __future__ import annotations

# ruff: noqa: F811
import copy
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from collector.fpm_forward import (
    config,
    execution_evidence,
    readiness,
    repeatability,
    runner,
    runtime_memory,
    selfbench_evidence,
    selfbench_host,
)
from collector.fpm_forward.config import (
    POINT_SOURCE_AISIM_VLLM,
    POINT_SOURCE_DYNAMO,
    with_kv_warmup_defaults,
)
from collector.fpm_forward.selfbench_api import READER_READINESS
from collector.fpm_forward.selfbench_registry import BACKENDS

from aisim import main as cli
from aisim.support import validation_workflow as workflow
from aisim.support.collection_readiness import _cell_report, assess_readiness

from .collector import test_fpm_selfbench_gpu_publication as cells
from .collector.test_fpm_repeatability import _runtime_config
from .test_support_serving_validation import materialized_workload  # noqa: F401
from .test_support_validation import validation_case  # noqa: F401
from .test_support_validation_workflow import quality_case  # noqa: F401

pytestmark = pytest.mark.unit

CAPTURES = [1, 2, 4, 8, 16]
GRAPH = {
    "mode": "FULL_AND_PIECEWISE",
    "prefill_mode": "PIECEWISE",
    "decode_mode": "FULL",
    "max_capture_size": 16,
    "capture_sizes": CAPTURES,
    "prefill_capture_sizes": CAPTURES,
    "decode_capture_sizes": CAPTURES,
    "resolution": "pre_resolution",
}
SOURCE = "worker_observations"
STATEMENT = "FAKE: nobody has tested this release"
OF_THE_CELL = "FAKE: a statement of the evidence of the cell alone"


def _warmed(rank: int) -> dict:
    return {"stages": [{"batch": 2, "FAKE rank": rank}], "points_real_kv": 12}


def _expected_graph(point: dict, graph: dict) -> dict:
    phase = point["point_type"]
    size = point["total_prefill_tokens"] if phase == "prefill" else point["batch_size"]
    capture = min((value for value in graph[f"{phase}_capture_sizes"] if value >= size), default=None)
    return {
        "expected_cudagraph_mode": "NONE" if capture is None else graph[f"{phase}_mode"],
        "expected_capture_size": capture,
        "padding_tokens": None if capture is None else capture - size,
    }


class _Observed(cells._Backend):
    """A backend whose cells hold the observations of their workers. It keeps what each validation of a cell was
    told of the plan: where the points come from, and whether the plan measures power."""

    def __init__(self) -> None:
        super().__init__()
        self.told: list[tuple] = []

    def validate_evidence(self, evidence, cell, plan=None):
        self.told.append((None if evidence.points is None else evidence.points.source, evidence.measures_power))

    def execution_evidence_basis(self, plan):
        return {"source": SOURCE, "warnings": [STATEMENT]}

    def measurement_evidence(self, cell, raw_root, collection, *, evidence_version=2):
        evidence = selfbench_evidence.measurement_evidence(raw_root, collection, evidence_version=evidence_version)
        results = [payload for _path, payload in selfbench_evidence.rank_results(raw_root)]
        for entry in evidence["points"].values():
            entry["regime"] = _expected_graph(entry["point"], results[0]["engine"]["native"]["graph"])
        evidence["warmup_evidence"] = {str(rank): {"status": "recorded"} for rank in range(len(results))}
        return evidence

    def execution_evidence(self, plan, cell, raw_root, collection, *, evidence_version=2):
        results = selfbench_evidence.rank_results(raw_root)
        return {
            **execution_evidence.inspect_execution_evidence(
                cell,
                raw_root,
                collection,
                plan=plan,
                evidence_version=evidence_version,
                engine_argv=results[0][1]["engine"]["argv"],
                native_graphs=[
                    {
                        "dp_rank": payload["engine"]["layout"]["dp_rank"],
                        "config": payload["engine"]["native"].get("graph"),
                        "source": execution_evidence.file_evidence(path),
                    }
                    for path, payload in results
                ],
                measurements=self.measurement_evidence(cell, raw_root, collection),
            ),
            "source": SOURCE,
            "warnings": [STATEMENT, OF_THE_CELL],
        }

    compare_measurements = staticmethod(selfbench_evidence.compare_measurements)


def _points(plan, phase: str, ranks: int, factor: float) -> tuple:
    """The points that the plan lists, each with a time that grows with the rank."""
    times = tuple((factor * (0.01 + rank * 0.001),) for rank in range(ranks))
    points = []
    for item in json.loads(plan.options.benchmark_points_json)[phase]:
        batch, cached = item["batch_size"], item["total_kv_read_tokens"]
        if phase == "decode":
            points.append(cells._decode(batch, cached, *times))
        elif cached:
            points.append(
                cells._Point(
                    batch, item["total_prefill_tokens"], cached, times, "real", "real_prefix", ("prefill_real_seed",)
                )
            )
        else:
            points.append(cells._prefill(batch, item["total_prefill_tokens"], *times))
    return tuple(points)


class _World:
    """How the campaigns of a test are written: the clock, the graphs, and changes of one launch."""

    def __init__(self) -> None:
        self.clock = "gpu"
        self.graph = copy.deepcopy(GRAPH)
        self.flags: tuple[str, ...] = ()
        self.launches = 0
        self.factors: dict[int, float] = {}
        # Changes of launch ``n``, where the source is launch 0: of this world before it is written, and of what a
        # worker of it observed.
        self.prepare = lambda launch: None
        self.edit_worker = lambda launch, worker: None

    def write(self, root, checkpoint, plan, *, attempt_id, generator_overrides=None):
        launch, self.launches = self.launches, self.launches + 1
        self.prepare(launch)
        root.mkdir(parents=True, exist_ok=True)
        (root / "collection-plan.json").write_text(json.dumps(plan.to_dict()))
        (root / "generator-overrides.json").write_text(json.dumps(with_kv_warmup_defaults(generator_overrides)))
        entries = {}
        for cell in plan.cells:
            self._write_cell(launch, root / "cells" / cell.cell_id, plan, cell, attempt_id, generator_overrides)
            entries[cell.cell_id] = {"status": "passed", "attempt_id": attempt_id}
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        document = {"schema": runner.CHECKPOINT_SCHEMA, "plan_sha256": plan.sha256, "cells": entries}
        checkpoint.write_text(json.dumps(document))

    def _write_cell(self, launch, directory: Path, plan, cell, attempt_id, overrides) -> None:
        version = plan.runtime_backend_version

        def edit(payload):
            payload["run"]["run_id"] = f"{attempt_id}-{cell.cell_id}"
            payload["engine"]["native"] |= {
                "graph": copy.deepcopy(self.graph),
                "ranks": [
                    {"dp_rank": rank, "end": {"kvwarm": _warmed(rank) if cell.workload_kind == "decode" else {}}}
                    for rank in range(cell.topology.dp)
                ],
            }
            if any(row["state_method"] == "real_prefix" for row in payload["results"]):
                payload["protocol"]["state"]["prefill_prefix"] |= {"resolved": "real", "method": "FAKE"}
            for row in payload["results"]:
                for sample in row["fpms"][0]["samples"]:
                    sample["graph"] = _expected_graph(row["point"], self.graph)["expected_cudagraph_mode"]

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(cells, "VLLM_VERSION", version)
            patch.setattr(cells, "FAKE_ATTEMPT_ID", attempt_id)
            cells._collect(
                directory,
                plan,
                cell,
                _points(plan, cell.workload_kind, cell.topology.dp, self.factors.get(launch, 1.0)),
                clock=self.clock,
                flags=self.flags,
                edit=edit,
            )
        # The archived inputs of the launch are those of the twin of the plan that Dynamo's worker collects. The
        # script is not the one of the cell: a reader that takes the arguments of the engine from it finds none.
        of_dynamo = dataclasses.replace(plan.options, vllm_producer="dynamo", timing_source=None)
        twin = dataclasses.replace(plan, options=of_dynamo)
        runner._render_cell(twin, cell, directory, overrides)
        (directory / "run.sh").write_text("# the engine of this cell is started from request.json\n")
        pod = directory / "raw" / "pod-0"
        provenance = json.loads((pod / runner.COLLECTOR_PROVENANCE_FILENAME).read_text())
        for rank in range(cell.topology.dp):
            for tp in range(cell.topology.tp):
                worker = {
                    "schema_name": "aisimulate_fpm_runtime_execution",
                    "schema_version": 1,
                    "collector_provenance": provenance,
                    "backend_version": version,
                    "dp_rank": rank,
                    "tp_rank": tp,
                    "pp_rank": 0,
                    "status": "observed",
                    "attention_groups": [
                        {"kv_cache_group_id": 0, "backend_class": "FAKE.Backend", "layer_names": ["layer.0"]}
                    ],
                    "graph_config": {
                        "mode": "VLLM_COMPILE",
                        "cudagraph_mode": self.graph["mode"],
                        "cudagraph_capture_sizes": self.graph["capture_sizes"],
                        "max_cudagraph_capture_size": self.graph["max_capture_size"],
                    },
                    "resolved_config": _runtime_config(plan, cell),
                }
                self.edit_worker(launch, worker)
                (pod / f"fpm-execution-worker-dp{rank}-tp{tp}-pp0.json").write_text(json.dumps(worker))
        receipt = {
            "plan_sha256": plan.sha256,
            "cell_id": cell.cell_id,
            "attempt_id": attempt_id,
            "sha256": plan.options.benchmark_points_sha256,
            "phase": "after",
        }
        (pod / runner.POINTS_RECEIPT_FILENAME).write_text(json.dumps(receipt))


# A release whose cells are timed on the clock of the world: the collector derives the clock from it. The observers of
# the workers are audited for both.
_RELEASES = {"gpu": "0.35.0", "host": "0.33.0"}


@pytest.fixture
def world(monkeypatch, request) -> _World:
    """Plan and collect the campaign of ``quality_case`` through the contract. It stands before that fixture, and
    its parameter changes the world before the source campaign is written."""
    from . import test_support_validation_workflow as of_dynamo

    found = _World()
    getattr(request, "param", lambda _world: None)(found)
    monkeypatch.setitem(BACKENDS, "vllm", _Observed())
    monkeypatch.setattr(of_dynamo, "_COLLECTION", {"vllm_producer": "aisim"})
    monkeypatch.setattr(of_dynamo, "_RUNTIME_VERSION", _RELEASES[found.clock])
    monkeypatch.setattr(of_dynamo, "_synthetic_campaign", found.write)
    monkeypatch.setattr(repeatability, "_cell_runner", lambda *_args: SimpleNamespace(cleanup=lambda: None))
    return found


@pytest.fixture
def case(world, quality_case) -> dict:
    return quality_case


def _read(case) -> dict:
    return assess_readiness(case["request"], case["root"], case["checkpoint"].parent)


def _of(report: dict, phase: str) -> dict:
    return next(item for item in report["selected_cells"] if item["cell"]["workload_kind"] == phase)


def _raw(case, phase: str) -> Path:
    cell = next(cell for cell in case["plan"].cells if cell.workload_kind == phase)
    return case["campaign"] / "cells" / cell.cell_id / "raw" / "pod-0"


def _change(path: Path, edit) -> None:
    payload = json.loads(path.read_text())
    edit(payload)
    path.write_text(json.dumps(payload))


# ---------------------------------------------------------------------------------------------------------------
# The cell report of the guided route
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("validation_case", ["tep", "dep"], indirect=True)
def test_the_guided_check_reads_a_cell_from_its_results_and_from_its_workers(case):
    told = BACKENDS["vllm"].told
    told.clear()
    report = _read(case)

    assert report["ready_for_full_collection"], report["blockers"]
    # AISim's launcher measures no power, so the plan of its request measures none.
    assert told and set(told) == {("manifest", False)}
    ranks = case["plan"].cells[0].topology.dp
    for phase, native, diagnostic in (
        ("prefill", {"not_applicable": 10, "real_prefix": 40}, {"not_applicable": 10, "real_prefix": 40}),
        ("decode", {"real_kv": 12}, {"real_kv": 12}),
    ):
        cell = _of(report, phase)
        assert (cell["status"], cell["native_regime_counts"]) == ("ready", native)
        assert cell["warnings"] == [STATEMENT, OF_THE_CELL]
        execution = cell["execution"]
        assert (execution["status"], execution["source"]) == ("qualified", SOURCE)
        assert "identity" not in execution
        assert len(execution["observed_workers"]) == ranks * case["plan"].cells[0].topology.tp
        assert [graph["config"] for graph in execution["native_graph_config"]] == [GRAPH] * ranks
        assert execution["per_point_dispatch"] == "observed"
        # The files that say how the cell was launched are the request and the launch as well.
        launched = {Path(item["path"]).name for item in cell["launch_evidence"]}
        assert {"request.json", "launch.json", "generator-request.json"} <= launched
        assert [item["regime_counts"] for item in cell["rank_diagnostics"]] == [diagnostic] * ranks
        assert all(item["verified"] for item in cell["rank_diagnostics"])
    context = {"requested": "auto", "resolved": "real", "method": "shared_chains", "reason": None}
    # What each rank did to make the cached state stands beside what the protocol says of it.
    assert [item["kvwarm"] for item in _of(report, "decode")["rank_diagnostics"]] == [
        {**context, **_warmed(rank)} for rank in range(ranks)
    ]


def test_a_rejected_attempt_keeps_its_diagnostics_as_unverified(case):
    (path,) = _raw(case, "decode").glob("benchmark.json")
    _change(path, lambda payload: payload.update(status="partial", valid=False))

    decode = _of(_read(case), "decode")

    assert (decode["status"], decode["native_regime_counts"]) == ("blocked", {})
    assert decode["warnings"] == [STATEMENT]
    (diagnostic,) = decode["rank_diagnostics"]
    assert diagnostic["verified"] is False
    assert diagnostic["regime_counts"] == {"real_kv": 12}
    assert diagnostic["kvwarm"]["points_real_kv"] == 12


@pytest.mark.parametrize(
    ("edit", "kvwarm", "counts"),
    [
        (lambda payload: payload.pop("protocol"), None, {"real_kv": 12}),
        (lambda payload: payload.update(protocol=["FAKE"]), None, {"real_kv": 12}),
        (lambda payload: payload.pop("engine"), "protocol", {"real_kv": 12}),
        (lambda payload: payload["engine"]["native"].update(ranks=[None, {"dp_rank": 0}]), "protocol", {"real_kv": 12}),
        (lambda payload: payload.update(results=None), "all", {}),
        (lambda payload: payload.update(results=["FAKE", {"state_method": 1}, {}]), "all", None),
    ],
    ids=["no protocol", "protocol of another shape", "no engine", "ranks of another shape", "no rows", "odd rows"],
)
def test_the_diagnostics_take_a_file_of_any_shape(case, edit, kvwarm, counts):
    (path,) = _raw(case, "decode").glob("benchmark.json")
    _change(path, edit)

    (diagnostic,) = _of(_read(case), "decode")["rank_diagnostics"]

    context = {"requested": "auto", "resolved": "real", "method": "shared_chains", "reason": None}
    assert diagnostic["kvwarm"] == {None: None, "protocol": context, "all": {**context, **_warmed(0)}}[kvwarm]
    assert diagnostic["regime_counts"] == ({"invalid": 1, "not_applicable": 1} if counts is None else counts)


def _explicit(sizes: list[int]) -> dict:
    return {"cudagraph_capture_sizes": sizes, "max_cudagraph_capture_size": sizes[-1]}


EXPLICIT = _explicit(CAPTURES)


def _asked(world: _World) -> None:
    world.flags = ("--compilation-config", json.dumps(EXPLICIT))


def _asked_for_other_captures(world: _World) -> None:
    world.flags = ("--compilation-config", json.dumps({**EXPLICIT, "cudagraph_capture_sizes": [1, 2, 4, 16]}))


def _recorded_other_captures(world: _World) -> None:
    _asked(world)
    world.graph["capture_sizes"] = [1, 2, 4, 16]
    world.edit_worker = lambda _launch, worker: _capture(worker, CAPTURES)


def _observed_other_captures(world: _World) -> None:
    _asked(world)
    world.edit_worker = lambda _launch, worker: _capture(worker, [1, 2, 4, 16])


LISTED = [1, 2, 4, 128]


def _added(size: int):
    def prepare(world: _World) -> None:
        world.flags = ("--compilation-config", json.dumps(_explicit(LISTED)))
        world.graph |= {"capture_sizes": sorted([*LISTED, size]), "max_capture_size": 128}
        # A worker takes both records from one configuration, in which vLLM has added the size.
        world.edit_worker = lambda _launch, worker: worker["resolved_config"].update(
            compilation_config=dict(worker["graph_config"])
        )

    return prepare


def _capture(worker: dict, sizes: list[int]) -> None:
    worker["graph_config"]["cudagraph_capture_sizes"] = sizes


def _graph_blockers(case, sizes: list[int]) -> str:
    options = dataclasses.replace(
        case["plan"].options,
        worker_type="prefill",
        cudagraph_capture_sizes=tuple(sizes),
        max_cudagraph_capture_size=sizes[-1],
    )
    plan = dataclasses.replace(case["plan"], options=options)
    assert plan.options.compilation_config == _explicit(sizes)
    cell = next(cell for cell in plan.cells if cell.workload_kind == "prefill")
    entry = json.loads(case["checkpoint"].read_text())["cells"][cell.cell_id]
    return " | ".join(_cell_report(plan, cell, case["campaign"], entry)["blockers"])


@pytest.mark.parametrize(
    ("world", "changed"),
    [
        (_asked, None),
        (_asked_for_other_captures, "arguments"),
        (_recorded_other_captures, "native graph"),
        (_observed_other_captures, "worker"),
    ],
    indirect=["world"],
    ids=["as reviewed", "arguments", "native graph", "worker"],
)
def test_the_explicit_graph_configuration_is_held_to_the_arguments_and_the_graphs_of_the_engine(case, changed):
    blockers = _graph_blockers(case, CAPTURES)

    assert ("saved serving launch does not preserve" in blockers) is (changed == "arguments")
    assert ("native prefill graph configuration differs" in blockers) is (changed == "native graph")
    assert ("observed prefill graph configuration differs" in blockers) is (changed == "worker")
    assert bool(blockers) is (changed is not None)


@pytest.mark.parametrize(
    ("world", "accepted"), [(_added(64), True), (_added(32), False)], indirect=["world"], ids=["limit", "other size"]
)
def test_the_size_that_vllm_adds_for_its_sequence_limit_is_no_other_graph_configuration(case, accepted):
    # The limit of the engine is 64 sequences, and the reviewed list goes from 4 to 128.
    blockers = _graph_blockers(case, LISTED)

    assert ("native prefill graph configuration differs" in blockers) is not accepted
    assert ("observed prefill graph configuration differs" in blockers) is not accepted
    assert bool(blockers) is not accepted


# ---------------------------------------------------------------------------------------------------------------
# The repeatability comparison and the hold-out
# ---------------------------------------------------------------------------------------------------------------


def _on_the_host_clock(world: _World) -> None:
    world.clock = "host"


@pytest.mark.parametrize(
    ("world", "clock"), [(lambda _world: None, "gpu"), (_on_the_host_clock, "host")], indirect=["world"]
)
def test_the_guided_validation_passes_from_end_to_end_and_names_the_time_it_compares(case, clock):
    assert cli.main([*case["args"], "--execute"]) == 0

    report, _, _, _ = workflow.check_collection_report(case["output"] / "collection-validation.json")
    assert report["status"] == "passed", report["gates"]
    assert len(case["calls"]) == 10
    time = {"gpu": "gpu_time", "host": "wall_time"}[clock]
    other = {"gpu": "wall_time", "host": "gpu_time"}[clock]
    repeats = json.loads((case["output"] / "repeatability" / repeatability.REPORT_FILENAME).read_text())
    assert repeats["source_qualification"]["agreement_metric"] == f"abs(fresh_median / source_{time} - 1)"
    assert repeats["execution"] == {"status": "qualified", "source": SOURCE, "warnings": [STATEMENT, OF_THE_CELL]}
    frozen = json.loads((case["output"] / "repeatability-selection.json").read_text())
    assert {cell["measurement_metric"] for cell in frozen["cells"]} == {time}
    for point in [*repeats["points"], *(point for cell in frozen["cells"] for point in cell["points"])]:
        assert f"source_{time}_seconds" in point and f"source_{other}_seconds" not in point
    # The time of the clock and not the other one, which is twice as long and more in a FAKE cell.
    seconds = 0.01 if clock == "gpu" else cells._wall(0.01)
    for point in repeats["points"]:
        assert point[f"source_{time}_seconds"] == pytest.approx(seconds)
        assert point["samples_seconds"] == pytest.approx([seconds] * 5)
        assert all(f"rank_{time}s" in item and f"{other}_seconds" not in item for item in point["observations"])


def test_a_campaign_on_another_clock_than_the_request_plans_is_not_its_evidence(case, monkeypatch, capsys):
    # The request names no clock. Its campaign was planned on the clock that the collector derives, and then another
    # one is derived for the same release.
    assert case["request"].collection.timing_source is None and _read(case)["ready_for_full_collection"]
    monkeypatch.setattr(config, "derived_timing_source", lambda _version: "host")

    assert "saved collection differs from the reviewed onboarding request" in " ".join(_read(case)["blockers"])
    with pytest.raises(ValueError, match="measured by another vLLM producer or clock than the request asks for"):
        workflow._collection_source(case["request"], case["root"])


def test_the_hold_out_and_the_bounded_repeat_take_the_expected_graph_from_the_evidence(case, tmp_path):
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"repeatability": {"comparison_mode": "bounded"}}))

    told = BACKENDS["vllm"].told
    told.clear()
    assert cli.main([*case["args"], "--policy", str(policy)]) == 0

    assert told and set(told) == {("manifest", False)}
    holdout = json.loads((case["output"] / "holdout" / "interpolation-validation.json").read_text())
    boundaries = holdout["capture_boundaries"]
    assert (boundaries["status"], boundaries["issues"]) == ("assessed", [])
    # Both sides of the last captured size, for every batch and KV curve, as the campaign of Dynamo's worker has them.
    assert {point["total_prefill_tokens"] for point in boundaries["retained_anchors"]} == {16, 32}
    assert len(boundaries["retained_anchors"]) == 20
    assert all(cell["known_mode_point_count"] == cell["eligible_point_count"] for cell in boundaries["cells"])
    frozen = json.loads((case["output"] / "repeatability-selection.json").read_text())
    strata = {cell["phase"]: set(cell["selection_coverage"]["covered_strata"]) for cell in frozen["cells"]}
    captures = {
        cell["phase"]: cell["selection_coverage"]["observed_expected_capture_sizes"] for cell in frozen["cells"]
    }
    assert captures == {"prefill": [2, 16], "decode": [1, 2]}
    assert {"regime:real_prefix:PIECEWISE", "regime:real_prefix:NONE", "capture_16_at", "capture_16_above"} <= (
        strata["prefill"]
    )
    assert {"regime:real_kv:FULL", "capture_1_at", "capture_2_below"} <= strata["decode"]
    # No point holds the graph itself: the results of the contract have no place for it.
    points = [point["source_point"] for cell in frozen["cells"] for point in cell["points"]]
    assert points and not any(key.startswith("expected_") for point in points for key in point)


def _freeze(case, **settings) -> dict:
    return repeatability.freeze_repeatability_plan(
        case["plan"], case["campaign"], case["checkpoint"], **{"samples": 2, **settings}
    )


def _repeat(case, tmp_path, **settings) -> dict:
    return repeatability.run_repeatability(
        case["plan"],
        generator_overrides=repeatability.load_repeatability_deployment(case["campaign"]),
        source_campaign_dir=case["campaign"],
        source_checkpoint_path=case["checkpoint"],
        output_dir=tmp_path / "repeat",
        **{"samples": 2, **settings},
    )


def _attempts(report: dict) -> list[dict]:
    return [attempt for slots in report["samples"].values() for slot in slots for attempt in slot["attempts"]]


def test_a_launch_whose_workers_differ_from_the_source_is_no_sample(world, case, tmp_path):
    def another_backend(launch, worker):
        if launch == 2 and worker["tp_rank"] == 1:
            worker["attention_groups"][0]["backend_class"] = "FAKE.AnotherBackend"

    world.edit_worker = another_backend
    report = _repeat(case, tmp_path)

    first, second = _attempts(report)
    assert (first["status"], second["status"], report["status"]) == ("passed", "failed", "failed")
    assert second["error"].endswith("observed attention backend, graph or runtime configuration changed")


def test_two_launches_whose_workers_differ_are_not_compared(world, case, tmp_path, monkeypatch):
    def another_backend(launch, worker):
        if launch == 2:
            worker["attention_groups"][0]["backend_class"] = "FAKE.AnotherBackend"

    world.edit_worker = another_backend
    plain = repeatability._sample_evidence

    def sample(plan, selected, directory):
        # Without a qualified source no launch is held to it, so the comparison of the launches answers.
        return plain(plan, {**selected, "execution": {**selected["execution"], "status": "incomplete"}}, directory)

    monkeypatch.setattr(repeatability, "_sample_evidence", sample)
    report = _repeat(case, tmp_path)

    first_cell = case["plan"].cells[0].cell_id
    points = [point for point in report["points"] if point["cell_id"] == first_cell]
    assert {point["status"] for point in points} == {"mismatch"}
    for point in points:
        assert point["comparability"]["comparisons"][1]["reasons"] == ["observed worker runtime configuration differs"]


def test_a_launch_on_other_graphs_is_no_sample(world, case, tmp_path):
    def other_graphs(launch):
        # The coordinates and the workers stay, and the graph that a point is expected to run on is another one.
        world.graph["prefill_capture_sizes"] = [4, 16]

    world.prepare = other_graphs
    report = _repeat(case, tmp_path)

    (attempt,) = _attempts(report)
    assert attempt["status"] == "failed"
    assert "execution/seed regime changed for point" in attempt["error"]


def test_a_launch_on_the_other_clock_is_no_sample(world, case, tmp_path):
    world.clock = "host"
    report = _repeat(case, tmp_path)

    (attempt,) = _attempts(report)
    assert attempt["status"] == "failed"
    assert attempt["error"].endswith(
        "repeatability sample holds the time 'wall_time' of its points, and its source the time 'gpu_time'"
    )


def test_a_slower_launch_is_judged_by_the_gpu_time(world, case, tmp_path):
    world.factors = {2: 1.5}
    report = _repeat(case, tmp_path)

    points = [point for point in report["points"] if point["cell_id"] == case["plan"].cells[0].cell_id]
    assert {point["status"] for point in points} == {"unstable"}
    assert points[0]["samples_seconds"] == pytest.approx([0.01, 0.015])


# ---------------------------------------------------------------------------------------------------------------
# A cell without the observations of its workers
# ---------------------------------------------------------------------------------------------------------------


def _remove_workers(case) -> None:
    for path in case["campaign"].rglob("fpm-execution-worker-*.json"):
        path.unlink()


def test_a_cell_without_observations_is_incomplete_and_no_repeat_passes(world, case, tmp_path):
    _remove_workers(case)

    execution = _of(_read(case), "decode")["execution"]
    assert (execution["status"], execution["observed_workers"]) == ("incomplete", [])
    assert "worker execution observations missing for ranks [(0, 0, 0), (0, 1, 0)]" in execution["missing_evidence"]

    report = _repeat(case, tmp_path)
    assert (report["status"], report["source_qualification"]["status"]) == ("incomplete", "unestablished")
    assert {point["source_comparison"]["status"] for point in report["points"]} == {"unestablished"}


def test_the_readiness_check_of_the_collector_holds_a_cell_back_for_its_workers(case):
    report = readiness.assess_campaign(case["campaign"], case["checkpoint"])
    assert (report["status"], report["blockers"]) == ("ready", [])
    assert report["execution_evidence"] == {"sources": [SOURCE], "statements": [STATEMENT]}
    assert [cell["warnings"] for cell in report["selected_cells"]] == [[STATEMENT, OF_THE_CELL]] * 2

    _remove_workers(case)
    report = readiness.assess_campaign(case["campaign"], case["checkpoint"])
    assert report["status"] == "blocked"
    assert len([line for line in report["blockers"] if "worker execution observations missing" in line]) == 2


def test_the_readiness_check_names_the_backends_that_let_it_read_their_campaigns(world, monkeypatch):
    assert readiness._read_backends() == ["sglang", "vllm"]

    def refuse(reader):
        assert reader == READER_READINESS
        raise ValueError("FAKE")

    monkeypatch.setattr(BACKENDS["vllm"], "check_campaign_reader", refuse, raising=False)
    assert readiness._read_backends() == ["sglang"]


# ---------------------------------------------------------------------------------------------------------------
# The members one by one
# ---------------------------------------------------------------------------------------------------------------


def test_the_identity_of_a_launch_never_stands_in_for_its_workers():
    worker = dict.fromkeys(
        ("tp_rank", "pp_rank", "backend_version", "attention_groups", "graph_config", "resolved_config"), 0
    )
    workers = [{**worker, "dp_rank": rank, "source": rank} for rank in (1, 0)]
    observed = repeatability._worker_identity({"observed_workers": workers})
    assert [item["dp_rank"] for item in observed] == [0, 1] and "source" not in observed[0]
    assert repeatability._worker_identity({"identity": ["FAKE"]}) == ["FAKE"]
    assert repeatability._worker_identity({"identity": ["FAKE"], "observed_workers": workers}) == [["FAKE"], observed]


def test_the_expected_graph_is_the_one_of_the_evidence_and_else_the_one_of_the_point():
    point = {"point_type": "decode", "batch_size": 3, "total_kv_read_tokens": 6}
    own = {"expected_cudagraph_mode": "FULL", "expected_capture_size": 4, "padding_tokens": 1}
    given = {"expected_cudagraph_mode": "NONE", "expected_capture_size": None, "padding_tokens": None}
    key = repeatability._point_key(point)

    for evidence in (None, {}, {"points": {}}, {"points": {key: {"point": point}}}):
        assert repeatability.point_regime(point, evidence) == dict.fromkeys(own)
        assert repeatability.point_regime({**point, **own}, evidence) == own
    evidence = {"points": {key: {"regime": {**given, "more": 1}}}}
    assert repeatability.point_regime({**point, **own}, evidence) == given


def _inspect(case, phase="decode", **given) -> dict:
    """The execution evidence of a cell from what a backend hands over, with ``given`` in the place of a part."""
    plan = case["plan"]
    cell = next(cell for cell in plan.cells if cell.workload_kind == phase)
    raw = case["campaign"] / "cells" / cell.cell_id / "raw"
    collection = repeatability._validated_collection(plan, cell, raw, "synthetic-source")
    ((path, payload),) = selfbench_evidence.rank_results(raw)
    handed = {
        "engine_argv": payload["engine"]["argv"],
        "native_graphs": [
            {
                "dp_rank": 0,
                "config": payload["engine"]["native"]["graph"],
                "source": execution_evidence.file_evidence(path),
            }
        ],
        "measurements": BACKENDS["vllm"].measurement_evidence(cell, raw, collection),
    }
    return execution_evidence.inspect_execution_evidence(cell, raw, collection, plan=plan, **{**handed, **given})


def test_the_execution_evidence_reads_what_it_is_handed(case):
    assert _inspect(case)["status"] == "qualified"
    argv = ["--model", case["plan"].model_path]

    found = _inspect(case, engine_argv=[*argv, "--no-async-scheduling", "--max-num-seqs", "3"])
    assert found["scheduling"]["requested"] == {"source": "generated_flag", "async_scheduling": False}
    assert "runtime scheduler_config.max_num_seqs differs from generated --max-num-seqs" in found["failures"]
    # Nothing but the arguments names the engine command here: without them the launch script is read.
    missing = _inspect(case, engine_argv=None)["missing_evidence"]
    assert "frozen launch does not contain one literal generated engine_command array" in missing

    graphs = [{"dp_rank": 0, "config": None, "source": {"path": "/FAKE/benchmark.json"}}]
    found = _inspect(case, native_graphs=graphs)
    assert found["native_graph_config"] == graphs
    assert found["missing_evidence"] == ["native graph configuration unreported for benchmark.json"]

    measurements = {
        "reasons": ["FAKE of the cell"],
        "points": {"key": {"reasons": ["FAKE of a point"]}},
        "unobserved": ["observed_per_call_graph_dispatch"],
        "warmup_evidence": {"0": {}},
    }
    found = _inspect(case, measurements=measurements)
    assert found["per_point_dispatch"] == "incomplete"
    assert found["missing_evidence"] == [
        "measurement evidence: FAKE of a point",
        "measurement evidence: FAKE of the cell",
    ]
    del measurements["warmup_evidence"]
    assert _inspect(case, measurements=measurements)["per_point_dispatch"] == "unreported"


def test_a_snapshot_without_a_pin_is_allowed_for_the_arguments_that_a_backend_hands_over(case, monkeypatch):
    allowed = []
    monkeypatch.setattr(
        execution_evidence,
        "_inspect_config",
        lambda *_arguments, allow_unpinned_snapshot: allowed.append(allow_unpinned_snapshot),
    )
    _inspect(case)
    _inspect(case, engine_argv=None)
    assert allowed == [True, True, False, False]


@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize("handed", [True, False], ids=["arguments", "launch script"])
def test_the_hub_snapshot_of_an_offline_engine_without_a_pin_is_a_missing_pin(handed, pinned):
    # An offline engine names the snapshot directory in the place of the Hub ID that the launch names.
    commit = "a" * 40
    model = {"model": f"/hub/models--org--name/snapshots/{commit}"}
    missing, failures = [], []
    plan = SimpleNamespace(
        options=SimpleNamespace(enforce_eager=False, vllm_max_model_len=0, gpu_memory_utilization=None),
        fpm_profile=SimpleNamespace(model_revision="b" * 40) if pinned else None,
    )
    cell = SimpleNamespace(
        topology=SimpleNamespace(tp=1, pp=1, dp=1, cp=1, moe_ep=1), backend_policy=SimpleNamespace(aic_fields={})
    )
    execution_evidence._inspect_config(
        {"resolved_config": {"model_config": model}},
        cell,
        plan,
        {"--model": "org/name"},
        missing,
        failures,
        allow_unpinned_snapshot=handed,
    )
    differs = "runtime model_config.model differs from generated --model"
    assert (differs in failures) is not (handed and not pinned)
    assert ("source has no pinned model revision" in missing) is not pinned


def test_the_runtime_memory_validates_the_cell_by_the_reader_of_its_producer(case, monkeypatch):
    class Read(Exception):
        pass

    def read(backend, cell, *_arguments, **_keywords):
        raise Read(backend.name, cell.point_source)

    monkeypatch.setattr(selfbench_host, "validate_collection", read)
    cell = case["plan"].cells[0]
    arguments = {
        "expected_plan_sha256": case["plan"].sha256,
        "expected_attempt_id": "synthetic-source",
        "expected_backend_version": "0.27.0",
        "expected_context_length": 512,
        "expected_max_num_tokens": 512,
        "expected_max_batch_size": 8,
        "expected_gpu_memory_utilization": 0.9,
    }
    raw = _raw(case, cell.workload_kind).parent
    with pytest.raises(Read) as asked:
        runtime_memory.resolve_runtime_resources(cell, raw, **arguments)
    assert asked.value.args == ("vllm", POINT_SOURCE_AISIM_VLLM)

    # The same cell of Dynamo's worker is read as a rank artifact, which this folder does not hold.
    of_dynamo = dataclasses.replace(cell, point_source=POINT_SOURCE_DYNAMO)
    with pytest.raises(ValueError, match="^result is not a PR11509 native rank artifact: "):
        runtime_memory.resolve_runtime_resources(of_dynamo, raw, **arguments)
