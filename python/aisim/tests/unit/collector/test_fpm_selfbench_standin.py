# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A backend of another shape than SGLang's, run through the shared driver and the host checks. No engine, no GPU.

The backend is ``standin`` (``selfbench_standin.py``): an engine that runs its whole sweep by itself, on several
ranks with limits of their own, with points whose requests differ, fabricated state, two times for every sample
and a power block. It is written against the names without a leading underscore of the shared modules, and the
last test here holds that.

- A launch is ``selfbench_driver.main`` with the adapter of the backend and a request file of the test. The
  driver, the artifact module and the contract are the real ones.
- The clock of the driver is FAKE (``FakeClock``): it stands still unless something sleeps on it, so a launch
  waits for nothing, and a test moves it past the time budget of a run.
- A stop is a real SIGTERM, sent to the test process by the FAKE engine while the handler of the driver is
  installed.
- The cell of a host check is the stand-in cell of ``test_fpm_runner``. Its folder holds what the render of a
  cell writes (``selfbench_host.write_cell_documents``), the provenance file of the pod and the result files
  that the launch wrote.

Every time, every energy and every limit in a result is FAKE.
"""

from __future__ import annotations

import ast
import json
import os
import signal
import threading
import time
import types
from pathlib import Path
from typing import NamedTuple

import pytest
from collector.fpm_forward import selfbench_host
from collector.fpm_forward.native_artifact import COLLECTOR_PROVENANCE_FILENAME
from collector.fpm_forward.runtime import selfbench_adapter as adapters
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import selfbench_driver as driver
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME, Launch

from . import selfbench_standin as standin
from .test_fpm_runner import _cell

pytestmark = pytest.mark.unit

FAKE_PLAN_SHA256 = "7" * 64
FAKE_ATTEMPT_ID = "attempt-0001"
FAKE_RELEASE = "1.0"
ENGINE_ARGV = ("--model", "/models/fake", "--kv-cache-dtype", "fp8")
# The limits of two ranks of which the second resolves less.
TWO_RANKS = [dict(standin.DEFAULT_LIMITS), standin.DEFAULT_LIMITS | {"max_num_seqs": 4, "max_kv_tokens": 60000}]
POINT_FAILURE = (standin.REASON_POINT_FAILED, "FAKE: the point cannot be staged")


class FakeClock:
    """FAKE time: it stands still unless something sleeps on it."""

    def __init__(self) -> None:
        self._now = 5000.0
        self._lock = threading.Lock()

    def monotonic(self) -> float:
        with self._lock:
            return self._now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self._now += max(seconds, 0.0)


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """The FAKE clock in the place of the clock of the driver, and the stop signals as they were afterwards."""
    fake = FakeClock()
    stand_in = types.SimpleNamespace(
        monotonic=fake.monotonic, sleep=fake.sleep, strftime=time.strftime, gmtime=time.gmtime
    )
    monkeypatch.setattr(driver, "time", stand_in)
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield fake
    for signum, handler in handlers.items():
        signal.signal(signum, handler)


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------


def request_document(folder: Path, *, phases=("prefill",), dp: int = 1, cell=None, **blocks) -> dict:
    """A request for the backend ``standin`` whose results go to ``folder``. ``blocks`` are merged into its
    blocks; ``cell`` gives its cell id, its layout and its KV-cache label."""
    layout = {"tp": 1, "pp": 1, "dp": dp, "cp": 1, "moe_tp": 1, "moe_ep": 1, "nodes": 1}
    if cell is not None:
        layout |= {axis: getattr(cell.topology, axis) for axis in ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")}
    document = {
        "schema": contract.REQUEST_SCHEMA,
        "schema_version": contract.REQUEST_SCHEMA_VERSION,
        "run": {
            "cell_id": "cell-0001" if cell is None else cell.cell_id,
            "plan_sha256": FAKE_PLAN_SHA256,
            "attempt_id": FAKE_ATTEMPT_ID,
            "output_path": str(folder / "benchmark.json"),
        },
        "target": {
            "backend": standin.BACKEND,
            "backend_version": FAKE_RELEASE,
            "model": {"path": "/models/fake", "served_name": "fake", "revision": None, "has_expert_layers": False},
            "layout": layout,
        },
        "engine": {"kv_cache_dtype": "fp8" if cell is None else cell.kv_cache_dtype},
        "workload": {"phases": list(phases)},
    }
    for name, block in blocks.items():
        document[name] = document.get(name, {}) | block
    return document


class Launched(NamedTuple):
    """One launch: its exit code, what the adapter was called for, and the result files it left."""

    code: int
    script: standin.Script
    ranks: list[dict]
    merged: dict | None
    rank_paths: list[Path]
    merged_path: Path


def launch(document: dict, script: standin.Script | None = None, *, engine_argv=ENGINE_ARGV, request_path=None):
    """Run ``document`` through the shared driver with the adapter of the backend, and read what it wrote.

    The request file is written beside the results unless ``request_path`` names a file that holds it.
    """
    script = standin.Script() if script is None else script
    output_path = Path(document["run"]["output_path"])
    if request_path is None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        request_path = output_path.parent / "the-request.json"
        request_path.write_text(contract.request_text(document))
    code = driver.main(standin.Adapter(script), ["--request", str(request_path), "--", *engine_argv])
    names = contract.result_paths(str(output_path), document["target"]["layout"]["dp"])
    rank_paths = [Path(path) for path in names["rank_paths"]]
    merged_path = Path(names["merged_path"])
    ranks = [json.loads(path.read_text()) for path in rank_paths if path.is_file()]
    merged = json.loads(merged_path.read_text()) if merged_path.is_file() else None
    return Launched(code, script, ranks, merged, rank_paths, merged_path)


def held_by_the_contract(launched: Launched) -> None:
    """Hold the files of a launch to the contract validator with the rules of the backend."""
    assert len(launched.ranks) == len(launched.rank_paths)
    contract.validate_rank_set(launched.ranks, standin.RULES)
    if launched.merged is not None:
        files = [contract.file_entry(path.name, path.read_bytes()) for path in launched.rank_paths]
        contract.validate_merged(launched.merged, launched.ranks, files, standin.RULES)


def collected_cell(tmp_path: Path, script: standin.Script | None = None, *, phase="prefill", dp=2, **blocks):
    """Launch the request of a cell in the folder of the cell, as a collection leaves it. Returns the cell,
    the ``raw`` folder and the launch."""
    cell = _cell(phase=phase, dp=dp)
    cell_folder = tmp_path / "cell"
    pod = cell_folder / "raw" / "pod-0"
    pod.mkdir(parents=True)
    provenance = {
        "schema_name": "aic_fpm_collector_provenance",
        "schema_version": 1,
        "cell_id": cell.cell_id,
        "plan_sha256": FAKE_PLAN_SHA256,
        "attempt_id": FAKE_ATTEMPT_ID,
        "runtime": {"backend": standin.BACKEND, "backend_version": FAKE_RELEASE},
    }
    (pod / COLLECTOR_PROVENANCE_FILENAME).write_text(json.dumps(provenance))
    document = request_document(pod, phases=(phase,), dp=dp, cell=cell, **blocks)
    text = contract.request_text(document)
    command = ["standin-bench", "--request", REQUEST_FILENAME, "--", *ENGINE_ARGV]
    rendered = Launch(
        spec=types.SimpleNamespace(engine_command=command, wait_timeout_seconds=60),
        staged_files=(REQUEST_FILENAME,),
        preflight_command=(),
        host_timeout_seconds=120,
        request_text=text,
        request_sha256=contract.request_sha256(text),
        engine_argv=ENGINE_ARGV,
    )
    selfbench_host.write_cell_documents(cell_folder, rendered)
    return cell, cell_folder / "raw", launch(document, script, request_path=cell_folder / REQUEST_FILENAME)


def validated(cell, raw_root: Path, backend: standin.HostBackend, *, power: bool = False):
    return selfbench_host.validate_collection(
        backend,
        cell,
        raw_root,
        expected_plan_sha256=FAKE_PLAN_SHA256,
        expected_attempt_id=FAKE_ATTEMPT_ID,
        expected_power=power,
    )


# ---------------------------------------------------------------------------------------------------------------
# A run that completes
# ---------------------------------------------------------------------------------------------------------------


def test_a_run_of_two_ranks_goes_through_the_shared_driver_to_files_that_the_contract_and_the_gate_accept(tmp_path):
    document = request_document(
        tmp_path,
        phases=("prefill", "decode"),
        dp=2,
        engine={"limits": {"max_num_seqs": 8}},
        workload={"imbalanced": True},
        measurement={"power_window_seconds": 2.0},
    )
    launched = launch(document, standin.Script(rank_limits=TWO_RANKS))

    assert launched.code == contract.EXIT_COMPLETE
    # The engine is ended before the result files are written, and the plan is noted once more at the end.
    assert launched.script.events == [
        "request_problem",
        "preflight",
        "open",
        "prepare",
        "read_facts",
        "plan_points",
        "note_plan",
        "settle_protocol",
        "run",
        ("close", []),
        "note_plan",
    ]
    held_by_the_contract(launched)
    assert contract.check_results(0, "agg", [str(path) for path in launched.rank_paths]) == contract.CHECK_ACCEPTED

    planned = standin.RULES.grid(launched.ranks[0]["grid"]["inputs"])
    assert len(planned["points"]) == 11
    for rank, result in enumerate(launched.ranks):
        assert (result["status"], result["valid"], result["coverage"]["completed_points"]) == ("complete", True, 11)
        # The run goes by the smallest limit of each over its ranks, and says what each rank resolved.
        engine = result["engine"]
        assert engine["layout"]["dp_rank"] == rank
        assert engine["limits"] == standin.common_minimum(TWO_RANKS) | {"scope": "common_minimum"}
        assert (engine["limits"]["max_num_seqs"], engine["limits"]["max_kv_tokens"]) == (4, 60000)
        assert [entry["limits"] for entry in engine["native"]["ranks"]] == TWO_RANKS
        assert engine["argv"] == list(ENGINE_ARGV)
        # The row of the adapter, then the rows of the fact rules: the limit of the request was adjusted.
        assert [(row["rule"], row["verdict"]) for row in result["checks"]] == [
            ("engine_variables", "pass"),
            ("kv_cache_dtype", "pass"),
            ("max_num_seqs", "adjusted"),
        ]
        assert result["checks"][2] | {"detail": None} == {
            "rule": "max_num_seqs",
            "verdict": "adjusted",
            "requested": 8,
            "resolved": 4,
            "detail": None,
        }
        # The grid block is what the rules give for its inputs, and the rows are its points as they were staged.
        assert result["grid"] == {key: value for key, value in planned.items() if key != "points"}
        assert [entry["bounds"] for entry in result["grid"]["excluded"]] == [{"batch_size": [8, 8]}] * 2
        staged = [standin.staged_point(point) for point in planned["points"]]
        assert [(row["point"], row["state"], row["state_method"]) for row in result["results"]] == staged
        assert result["protocol"]["timing"] | {"reason": None} == {
            "metric": "wall_time",
            "clock": "host",
            "requested": "host",
            "status": "complete",
            "reason": None,
        }
        assert result["protocol"]["ranks"] == {"alignment": "barrier"}
        assert {record["resolved"] for record in result["protocol"]["state"].values()} == {"synthetic"}
        for row in result["results"]:
            (record,) = row["fpms"]
            assert record == standin.step_record(
                row["point"], rank, contract.read_request(document), f"GPU-FAKE-{rank}"
            )
            assert all({"wall_time", "gpu_time"} <= set(sample) for sample in record["samples"])
            assert record["power"]["status"] == "measured"
            assert [entry["gpu_uuid"] for entry in record["power"]["gpu_energy"]] == [f"GPU-FAKE-{rank}"]
        assert result["run"]["measured_seconds"] <= result["run"]["elapsed_seconds"]

    rows = launched.ranks[0]["results"]
    # Points whose requests differ lie beside the point of the same totals, and carry how they are split.
    uneven = [row["point"] for row in rows if "partition" in row["point"]]
    assert [(point["batch_size"], point["rows"]) for point in uneven] == [
        (2, [[112, 0], [16, 0]]),
        (4, [[208, 0], [16, 0], [16, 0], [16, 0]]),
    ]
    assert all(sum(new for new, _cached in point["rows"]) == point["total_prefill_tokens"] for point in uneven)
    # A point with cached state is synthetic, and a prefill point without cached tokens has no state.
    states = {(row["point"]["point_type"], row["point"]["total_kv_read_tokens"] > 0, row["state"]) for row in rows}
    assert states == {
        ("prefill", False, "not_applicable"),
        ("prefill", True, "synthetic"),
        ("decode", True, "synthetic"),
    }
    # The merged file holds the step record of every rank for every point.
    assert [[record["dp_rank"] for record in row["fpms"]] for row in launched.merged["results"]] == [[0, 1]] * 11
    # The host plans the same points from the inputs that the results record.
    selfbench_host.hold_grid(standin.RULES, launched.ranks)


def test_a_run_on_the_gpu_clock_publishes_the_gpu_time_of_its_samples(tmp_path):
    document = request_document(tmp_path, phases=("decode",), measurement={"clock": "gpu"})
    launched = launch(document)

    assert launched.code == contract.EXIT_COMPLETE
    held_by_the_contract(launched)
    (result,) = launched.ranks
    assert (result["protocol"]["timing"]["metric"], result["protocol"]["timing"]["clock"]) == ("gpu_time", "gpu")
    assert result["engine"]["limits"]["scope"] == "identical"
    for row in result["results"]:
        (record,) = row["fpms"]
        kept = [record["samples"][index]["gpu_time"] for index in record["estimate"]["sample_indices"]]
        assert record["gpu_time"] == sorted(kept)[len(kept) // 2]
        assert record["gpu_time"] < record["wall_time"]
        assert "power" not in record


# ---------------------------------------------------------------------------------------------------------------
# The host checks
# ---------------------------------------------------------------------------------------------------------------


def test_a_collected_cell_of_the_backend_passes_the_host_validation_with_its_power(tmp_path):
    script = standin.Script(rank_limits=TWO_RANKS, power_unavailable=(2,))
    cell, raw_root, launched = collected_cell(tmp_path, script, measurement={"power_window_seconds": 2.0})
    assert launched.code == contract.EXIT_COMPLETE
    backend = standin.HostBackend()

    collection = validated(cell, raw_root, backend, power=True)

    rows = launched.ranks[0]["results"]
    assert len(collection.points) == len(rows) == 6
    assert (collection.backend_version, collection.collector_attempt_id) == (FAKE_RELEASE, FAKE_ATTEMPT_ID)
    assert collection.runtime_run_id == launched.ranks[0]["run"]["run_id"]
    assert collection.runtime_grid_digest == launched.ranks[0]["grid"]["digest"]
    assert (collection.measurement_metric, collection.power_window, collection.powered) == ("wall_time", True, True)
    for measured, row in zip(collection.points, rows, strict=True):
        assert measured.point == row["point"]
        times = [
            launched.ranks[rank]["results"][row["point"]["benchmark_id"] - 1]["fpms"][0]["wall_time"] for rank in (0, 1)
        ]
        assert measured.rank_wall_times == ((0, times[0]), (1, times[1]))
        assert measured.kv_seed_regime == ("fake_prefix" if row["state"] == "synthetic" else "not_applicable")
        # A point whose window a rank could not measure keeps its latency and has no power.
        expected_power = None if row["point"]["benchmark_id"] == 2 else pytest.approx(standin.POWER_WATTS)
        assert measured.power_w == expected_power
    # The evidence check of the backend was handed the results, the request and the arguments of the launch.
    (evidence,) = backend.evidence
    assert list(evidence.rank_results) == launched.ranks
    assert (evidence.engine_argv, evidence.runtime_version, evidence.measures_power) == (
        ENGINE_ARGV,
        FAKE_RELEASE,
        True,
    )


OTHER_CELLS = [
    pytest.param("decode", {}, "wall_time", 4, 0, id="a decode cell"),
    pytest.param("decode", {"state": {"decode_context": "synthetic"}}, "wall_time", 4, 0, id="fabricated state"),
    pytest.param("prefill", {"measurement": {"clock": "gpu"}}, "gpu_time", 8, 0, id="the GPU clock"),
    pytest.param("prefill", {"workload": {"imbalanced": True}}, "wall_time", 11, 3, id="points whose requests differ"),
]


@pytest.mark.parametrize(("phase", "blocks", "metric", "points", "uneven"), OTHER_CELLS)
def test_a_collected_cell_of_another_kind_passes_the_host_validation(tmp_path, phase, blocks, metric, points, uneven):
    cell, raw_root, launched = collected_cell(tmp_path, phase=phase, **blocks)
    assert launched.code == contract.EXIT_COMPLETE

    collection = validated(cell, raw_root, standin.HostBackend())

    assert (collection.measurement_metric, len(collection.points)) == (metric, points)
    assert sum("partition" in measured.point for measured in collection.points) == uneven
    asked = {kind: record["requested"] for kind, record in launched.ranks[0]["protocol"]["state"].items()}
    assert asked == {"prefill_prefix": "auto", "decode_context": "auto"} | blocks.get("state", {})
    # The time of a point is the one on the clock of the run, for every rank.
    for measured, row in zip(collection.points, launched.ranks[0]["results"], strict=True):
        assert measured.point == row["point"]
        number = row["point"]["benchmark_id"] - 1
        times = [launched.ranks[rank]["results"][number]["fpms"][0][metric] for rank in (0, 1)]
        assert measured.rank_wall_times == ((0, times[0]), (1, times[1]))


def test_the_host_holds_the_evidence_of_a_cell_before_the_backend_does(tmp_path, monkeypatch):
    cell, raw_root, launched = collected_cell(tmp_path)
    assert launched.code == contract.EXIT_COMPLETE
    order = []
    of_the_host = selfbench_host.hold_evidence

    def watched(evidence, cell):
        order.append("host")
        of_the_host(evidence, cell)

    class Watching(standin.HostBackend):
        def validate_evidence(self, evidence, cell):
            order.append("backend")
            super().validate_evidence(evidence, cell)

    monkeypatch.setattr(selfbench_host, "hold_evidence", watched)
    validated(cell, raw_root, Watching())

    # A backend may rely on what the host has held: the echo of the request and the arguments of the launch.
    assert order == ["host", "backend"]


def test_the_host_refuses_a_cell_whose_backend_refuses_its_evidence(tmp_path):
    cell, raw_root, launched = collected_cell(tmp_path)
    assert launched.code == contract.EXIT_COMPLETE

    class Refusing(standin.HostBackend):
        def validate_evidence(self, evidence, cell):
            raise ValueError("FAKE: the backend takes no result of this cell")

    with pytest.raises(ValueError) as refused:
        validated(cell, raw_root, Refusing())
    assert str(refused.value) == selfbench_host.refusal(
        "evidence",
        cell_id=cell.cell_id,
        folder=raw_root / "pod-0",
        error="FAKE: the backend takes no result of this cell",
    )


def test_a_skipped_point_is_a_complete_result_for_the_contract_and_none_for_the_gate_and_the_host(tmp_path):
    script = standin.Script(failing={2: POINT_FAILURE})
    cell, raw_root, launched = collected_cell(tmp_path, script, dp=1, measurement={"on_point_failure": "skip"})

    assert launched.code == contract.EXIT_COMPLETE
    held_by_the_contract(launched)
    (result,) = launched.ranks
    assert (result["status"], result["valid"]) == ("complete", True)
    assert result["coverage"] == {"expected_points": 8, "completed_points": 7, "skipped_points": 1}
    (skipped,) = result["skipped_points"]
    assert (skipped["point"]["benchmark_id"], skipped["reason"], skipped["detail"]) == (2, *POINT_FAILURE)
    assert [row["point"]["benchmark_id"] for row in result["results"]] == [1, 3, 4, 5, 6, 7, 8]

    assert contract.check_results(0, "prefill", [str(launched.rank_paths[0])]) == contract.CHECK_INVALID
    with pytest.raises(ValueError) as refused:
        validated(cell, raw_root, standin.HostBackend())
    assert str(refused.value) == selfbench_host.refusal("skipped", path=launched.rank_paths[0])


# ---------------------------------------------------------------------------------------------------------------
# Runs that fail
# ---------------------------------------------------------------------------------------------------------------


def test_a_point_that_fails_under_stop_ends_the_run_with_the_rows_before_it(tmp_path):
    launched = launch(request_document(tmp_path, dp=2), standin.Script(failing={3: POINT_FAILURE}))

    assert launched.code == contract.EXIT_FAILED
    held_by_the_contract(launched)
    assert launched.merged is None
    for result in launched.ranks:
        assert (result["status"], result["stop_reason"]) == ("failed", None)
        assert result["error"] == {
            "reason": standin.REASON_POINT_FAILED,
            "detail": f"benchmark_id=3: {POINT_FAILURE[1]}",
            "engine_message": None,
        }
        assert [row["point"]["benchmark_id"] for row in result["results"]] == [1, 2]
        assert result["coverage"]["expected_points"] == 8
        (entry,) = [entry for entry in result["diagnostics"] if entry["kind"] == "failed_point"]
        assert entry["point"]["benchmark_id"] == 3
    assert launched.script.events[-3:] == ["run", ("close", []), "note_plan"]


def test_a_fact_that_the_engine_resolved_otherwise_ends_the_run_before_its_first_point(tmp_path):
    launched = launch(request_document(tmp_path), standin.Script(stored_dtype="float16"))

    assert launched.code == contract.EXIT_REJECTED
    held_by_the_contract(launched)
    (result,) = launched.ranks
    assert result["error"]["reason"] == contract.REASON_FACTS_MISMATCH
    assert result["error"]["detail"].startswith("kv_cache_dtype: the engine stores its KV cache as float16")
    assert result["checks"][1] | {"detail": None} == {
        "rule": "kv_cache_dtype",
        "verdict": "fail",
        "requested": "fp8",
        "resolved": "float16",
        "detail": None,
    }
    # The engine block is there, with what the engine resolved, and nothing was planned.
    assert result["engine"]["kv_cache"]["stored_dtype"] == "float16"
    assert "grid" not in result and result["results"] == []
    assert launched.script.events == [
        "request_problem",
        "preflight",
        "open",
        "prepare",
        "read_facts",
        ("close", []),
        "note_plan",
    ]


def test_an_engine_that_refuses_its_arguments_leaves_a_failed_result_with_its_message(tmp_path, capsys):
    launched = launch(request_document(tmp_path), engine_argv=(*ENGINE_ARGV, "--bogus", "1"))

    assert launched.code == contract.EXIT_REJECTED
    held_by_the_contract(launched)
    (result,) = launched.ranks
    assert result["error"] == {
        "reason": contract.REASON_ENGINE_REFUSED,
        "detail": "StandIn refused its arguments",
        "engine_message": "StandIn: error: unrecognized arguments: --bogus",
    }
    assert "engine" not in result
    # No session was returned, so nothing is closed.
    assert launched.script.events == ["request_problem", "preflight", "open"]
    assert "StandIn's message: StandIn: error: unrecognized arguments: --bogus" in capsys.readouterr().err


def test_ranks_that_planned_different_grids_fail_the_run_with_a_reason_of_the_backend(tmp_path):
    # Rank 0 resolves more than rank 1 and plans from its own limits, not from the smallest ones.
    launched = launch(request_document(tmp_path, dp=2), standin.Script(rank_limits=TWO_RANKS, other_grid_rank=0))

    assert launched.code == contract.EXIT_FAILED
    held_by_the_contract(launched)
    for result in launched.ranks:
        assert result["error"]["reason"] == standin.REASON_RANK_GRID
        assert result["error"]["detail"].startswith("rank 1 planned the grid ")
        assert "engine" in result and "grid" not in result and result["results"] == []


def test_a_row_that_the_rule_of_the_backend_refuses_fails_the_run_and_leaves_a_result_without_rows(tmp_path):
    launched = launch(request_document(tmp_path), standin.Script(miscounted=(2,)))

    assert launched.code == contract.EXIT_INTERNAL
    held_by_the_contract(launched)
    (result,) = launched.ranks
    refused = "ValueError: benchmark_id=2: the step record of rank 0 counts 1002"
    assert result["error"] == {"reason": contract.REASON_INTERNAL, "detail": refused, "engine_message": None}
    # The rule is asked at every build of a result, so the result that says the failure holds no row.
    assert result["results"] == []
    assert {"kind": driver.DIAGNOSTIC_BLOCKS_OMITTED, "blocks": ["results"], "error": refused} in result["diagnostics"]


def test_an_engine_that_crashes_between_two_points_fails_the_run_and_names_no_point(tmp_path):
    def crash(point, engine):
        if point["benchmark_id"] == 3:
            raise RuntimeError("FAKE: the engine is gone")

    launched = launch(request_document(tmp_path), standin.Script(before_point=crash))

    assert launched.code == contract.EXIT_INTERNAL
    held_by_the_contract(launched)
    (result,) = launched.ranks
    # The second point has its row, so no point was being staged, and the text names none.
    assert result["error"] == {
        "reason": contract.REASON_INTERNAL,
        "detail": "RuntimeError: StandIn crashed: RuntimeError: FAKE: the engine is gone",
        "engine_message": None,
    }
    assert [row["point"]["benchmark_id"] for row in result["results"]] == [1, 2]
    assert not [entry for entry in result["diagnostics"] if entry["kind"] == "failed_point"]


UNWRITABLE_FAILURES = [
    pytest.param(
        "preflight",
        ("out_of_memory", "FAKE: no memory"),
        "reason must be a shared reason word of the contract or standin:<word>, got 'out_of_memory'; the detail is "
        "another argument",
        ["request_problem", "preflight"],
        id="a word that is no reason, before the engine is started",
    ),
    pytest.param(
        "prepare",
        (contract.REASON_ENGINE_REFUSED, "FAKE: refused"),
        "the reason 'engine_refused' needs the engine's text as engine_message",
        ["request_problem", "preflight", "open", "prepare", ("close", []), "note_plan"],
        id="an engine's refusal without the engine's text, with the engine started",
    ),
]


@pytest.mark.parametrize(("member", "failure", "why", "events"), UNWRITABLE_FAILURES)
def test_a_failure_that_no_result_can_carry_is_written_as_an_internal_error_and_the_engine_is_ended(
    tmp_path, member, failure, why, events
):
    def raise_it(name):
        if name == member:
            raise adapters.Failure(*failure)

    launched = launch(request_document(tmp_path), standin.Script(on_event=raise_it))

    assert launched.code == contract.EXIT_INTERNAL
    held_by_the_contract(launched)
    (result,) = launched.ranks
    assert result["error"] == {
        "reason": contract.REASON_INTERNAL,
        "detail": f"Failure: {failure[0]}: {failure[1]}; it cannot be written as raised: {why}",
        "engine_message": None,
    }
    assert launched.script.events == events


def test_the_capability_table_that_decides_a_request_is_the_one_of_its_release(tmp_path):
    class ByRelease(standin.StandInRules):
        """FAKE: a backend whose release 0.9 has no GPU clock."""

        def capabilities(self, backend_version=None):
            table = super().capabilities(backend_version)
            if backend_version == "0.9":
                table["fields"]["measurement.clock"] = {
                    "values": [contract.AUTO, contract.CLOCK_HOST],
                    "message": "StandIn 0.9 has no GPU clock; {field} = {value} cannot be asked for",
                }
            return table

    def problem(release):
        document = request_document(tmp_path, target={"backend_version": release}, measurement={"clock": "gpu"})
        return driver.table_problem(ByRelease(), contract.read_request(document), document)

    assert problem("0.9") == "StandIn 0.9 has no GPU clock; measurement.clock = gpu cannot be asked for"
    assert problem(FAKE_RELEASE) is None


def test_the_shared_run_is_made_for_a_run_id_and_a_clock_reading_and_is_executed_once(tmp_path):
    document = request_document(tmp_path)
    rules = standin.RULES

    def a_run(**changed):
        settings = {
            "request": document,
            "request_sha256": "0" * 64,
            "run_id": "run-0001",
            "started_at_utc": "2026-01-01T00:00:00+00:00",
            "environment": contract.environment_record({}, {}, rules.measurement_env, rules.environment_prefixes),
            "rules": rules,
            "producer": standin.PRODUCER,
            "checks": [],
            "diagnostics": [],
            "started_at": 0.0,
        }
        return driver.Run(**(settings | changed))

    with pytest.raises(TypeError, match="run_id must be a str, got int"):
        a_run(run_id=7)
    with pytest.raises(TypeError, match="started_at must be a finite reading of the clock, got nan"):
        a_run(started_at=float("nan"))

    run = a_run()
    run.record_failure(contract.REASON_REJECTED, "FAKE: the request is refused")
    # A run that already holds a failure asks its session nothing, and no run is executed twice.
    run.execute(types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="execute was already called for this run"):
        run.execute(types.SimpleNamespace())
    assert (run.status, run.exit_code) == ("failed", contract.EXIT_REJECTED)


REFUSED_BEFORE_THE_ENGINE = [
    pytest.param(
        {"state": {"prefill_prefix": "real"}},
        {},
        contract.REASON_REJECTED,
        "StandIn computes no cached state; state.prefill_prefix = real cannot be asked for",
        [],
        id="by the capability table",
    ),
    pytest.param(
        {"workload": {"imbalanced": True}, "engine": {"limits": {"max_num_seqs": 1}}},
        {},
        contract.REASON_REJECTED,
        "workload.imbalanced asks for points of two requests and more, and engine.limits.max_num_seqs is 1",
        ["request_problem"],
        id="by the adapter, of the request",
    ),
    pytest.param(
        {},
        {"STANDIN_GRAPHS": "off"},
        contract.REASON_UNDECLARED_ENVIRONMENT,
        "STANDIN_GRAPHS=off takes the graphs of the engine away, with which every point is measured",
        ["request_problem", "preflight"],
        id="by the adapter, of an engine variable",
    ),
]


@pytest.mark.parametrize(("blocks", "variables", "reason", "detail", "events"), REFUSED_BEFORE_THE_ENGINE)
def test_a_launch_that_is_refused_before_the_engine_is_started_leaves_a_failed_result(
    tmp_path, monkeypatch, blocks, variables, reason, detail, events
):
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    launched = launch(request_document(tmp_path, **blocks))

    assert launched.code == contract.EXIT_REJECTED
    held_by_the_contract(launched)
    (result,) = launched.ranks
    assert result["error"] == {"reason": reason, "detail": detail, "engine_message": None}
    assert "engine" not in result
    assert result["environment"]["engine"] == {name: {"value": value} for name, value in variables.items()}
    assert launched.script.events == events


# ---------------------------------------------------------------------------------------------------------------
# The time budget and a stop
# ---------------------------------------------------------------------------------------------------------------


def test_an_engine_that_ends_its_sweep_at_the_time_budget_leaves_a_partial_result(tmp_path, clock):
    def a_long_point(point, engine):
        if point["benchmark_id"] == 2:
            # FAKE: the second point takes longer than the budget of the run. A point that has started is
            # finished, and the engine ends its sweep before the third one.
            clock.sleep(1000.0)

    document = request_document(tmp_path, dp=2, run={"time_budget_seconds": 100})
    launched = launch(document, standin.Script(before_point=a_long_point))

    assert launched.code == contract.EXIT_TIME_BUDGET
    held_by_the_contract(launched)
    for result in (*launched.ranks, launched.merged):
        assert (result["status"], result["valid"], result["stop_reason"]) == ("partial", False, "timeout")
        assert result["errors"] == ["the time budget ended the run after 2 of 8 points"]
        assert [row["point"]["benchmark_id"] for row in result["results"]] == [1, 2]
        assert result["run"]["elapsed_seconds"] >= 1000.0
    assert launched.script.events[-3:] == ["run", ("close", []), "note_plan"]


def test_a_skipped_point_counts_as_done_when_the_time_budget_ends_the_sweep(tmp_path, clock):
    def long_point(number):
        def a_long_point(point, engine):
            if point["benchmark_id"] == number:
                # FAKE: this point takes longer than the budget of the run.
                clock.sleep(1000.0)

        return a_long_point

    def launched_with(folder, number):
        document = request_document(folder, run={"time_budget_seconds": 100}, measurement={"on_point_failure": "skip"})
        return launch(document, standin.Script(failing={2: POINT_FAILURE}, before_point=long_point(number)))

    # The budget ends the sweep before the fifth point: the result says what was measured and what was skipped.
    launched = launched_with(tmp_path / "before the fifth point", 4)
    assert launched.code == contract.EXIT_TIME_BUDGET
    held_by_the_contract(launched)
    for result in (*launched.ranks, launched.merged):
        assert (result["status"], result["stop_reason"]) == ("partial", "timeout")
        assert result["errors"] == ["the time budget ended the run after 3 measured and 1 skipped of 8 points"]
        assert result["coverage"] == {"expected_points": 8, "completed_points": 3, "skipped_points": 1}

    # The budget passes during the last point: every point is a row or a skipped point, so the run is complete.
    launched = launched_with(tmp_path / "during the last point", 8)
    assert launched.code == contract.EXIT_COMPLETE
    held_by_the_contract(launched)
    (result,) = launched.ranks
    assert (result["status"], result["stop_reason"], result["errors"]) == ("complete", None, [])
    assert result["coverage"] == {"expected_points": 8, "completed_points": 7, "skipped_points": 1}


def stopped_at_the_second_point(point, engine):
    """A ``before_point`` that sends the test process a SIGTERM once the first point is handed on."""
    if point["benchmark_id"] == 2:
        # The signal arrives while the session waits for the second point, with the first one handed on.
        engine.wait_for_the_session()
        # The handler of the driver is there, or the signal would end the test process.
        assert signal.getsignal(signal.SIGTERM) not in (signal.SIG_DFL, signal.SIG_IGN, None)
        os.kill(os.getpid(), signal.SIGTERM)
        # FAKE: a point that lasts until the engine is asked to end.
        engine.wait_for_end()


def test_a_stop_signal_fails_the_run_and_the_engine_is_ended_once_the_result_files_are_written(tmp_path):
    launched = launch(request_document(tmp_path, dp=2), standin.Script(before_point=stopped_at_the_second_point))

    assert launched.code == contract.EXIT_FAILED
    held_by_the_contract(launched)
    assert launched.merged is None
    for result in launched.ranks:
        assert (result["status"], result["stop_reason"]) == ("failed", "signal")
        assert result["error"] == {"reason": "stopped", "detail": "signal SIGTERM", "engine_message": None}
        assert [row["point"]["benchmark_id"] for row in result["results"]] == [1]
    # The engine is kept until the files are written, and then ended by one request.
    names = [path.name for path in launched.rank_paths]
    assert launched.script.events[-4:] == ["run", "prepare_stop", "note_plan", ("close", names)]


def test_a_session_that_cannot_prepare_the_stop_still_leaves_the_result_files(tmp_path, capsys):
    def fail_the_preparation(name):
        if name == "prepare_stop":
            raise RuntimeError("FAKE: the engine cannot be held")

    script = standin.Script(before_point=stopped_at_the_second_point, on_event=fail_the_preparation)
    launched = launch(request_document(tmp_path, dp=2), script)

    assert launched.code == contract.EXIT_FAILED
    held_by_the_contract(launched)
    for result in launched.ranks:
        assert result["error"] == {"reason": "stopped", "detail": "signal SIGTERM", "engine_message": None}
        assert [row["point"]["benchmark_id"] for row in result["results"]] == [1]
    said = "the engine could not be prepared for the stop: RuntimeError: FAKE: the engine cannot be held"
    assert said in capsys.readouterr().err
    names = [path.name for path in launched.rank_paths]
    assert launched.script.events[-4:] == ["run", "prepare_stop", "note_plan", ("close", names)]


def test_a_note_about_the_plan_that_raises_at_the_end_changes_nothing_of_the_outcome(tmp_path):
    notes = []

    def fail_the_last_note(name):
        if name == "note_plan":
            notes.append(name)
            if len(notes) == 2:
                raise RuntimeError("FAKE: nothing can be said about the plan")

    launched = launch(request_document(tmp_path), standin.Script(on_event=fail_the_last_note))

    assert (launched.code, len(notes)) == (contract.EXIT_COMPLETE, 2)
    held_by_the_contract(launched)
    assert launched.merged is not None


def test_a_stop_handler_of_the_engine_is_left_alone_when_the_result_files_are_written(tmp_path):
    def of_the_engine(signum, frame):
        """FAKE: the handler an engine puts on a stop signal."""

    def install(name):
        if name == "run":
            signal.signal(signal.SIGINT, of_the_engine)

    launched = launch(request_document(tmp_path), standin.Script(on_event=install))

    assert launched.code == contract.EXIT_COMPLETE
    # From the start of the write the driver ignores a stop signal whose handler is still its own.
    assert signal.getsignal(signal.SIGINT) is of_the_engine
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN


def test_a_wall_clock_that_is_set_back_during_the_run_still_leaves_the_result_files(tmp_path, monkeypatch):
    readings = []

    def gmtime():
        # FAKE: the wall clock reads two hours earlier from its second reading on, as after a correction.
        readings.append(None)
        return time.gmtime(1_800_000_000 - (7200 if len(readings) > 1 else 0))

    monkeypatch.setattr(driver.time, "gmtime", gmtime)
    launched = launch(request_document(tmp_path))

    assert (launched.code, len(readings)) == (contract.EXIT_COMPLETE, 2)
    held_by_the_contract(launched)
    (result,) = launched.ranks
    # A result whose end lies before its start is refused, so the start is written as the end.
    assert (result["run"]["started_at"], result["run"]["completed_at"]) == ("2027-01-15T08:00:00+00:00",) * 2
    assert len(result["results"]) == 8


# ---------------------------------------------------------------------------------------------------------------
# What the backend is written against
# ---------------------------------------------------------------------------------------------------------------

# The modules that every backend shares, by the last part of their names.
SHARED_MODULES = (
    "selfbench_adapter",
    "selfbench_api",
    "selfbench_artifact",
    "selfbench_content",
    "selfbench_contract",
    "selfbench_driver",
    "selfbench_grid",
    "selfbench_host",
    "selfbench_registry",
)


def _shared_names_used(path: Path) -> tuple[set[str], list[str]]:
    """The shared modules that the file at ``path`` imports, and every name of them it uses, as
    ``<module>.<name>``."""
    tree = ast.parse(path.read_text())
    aliases: dict[str, str] = {}
    used: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = (node.module or "").rsplit(".", 1)[-1]
            for name in node.names:
                if name.name in SHARED_MODULES:
                    aliases[name.asname or name.name] = name.name
                elif module in SHARED_MODULES:
                    used.append(f"{module}.{name.name}")
        elif isinstance(node, ast.Import):
            for name in node.names:
                module = name.name.rsplit(".", 1)[-1]
                if module in SHARED_MODULES:
                    aliases[name.asname or name.name] = module
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
            used.append(f"{aliases[node.value.id]}.{node.attr}")
    return set(aliases.values()) | {name.split(".")[0] for name in used}, used


def test_the_backend_and_its_tests_use_no_name_with_a_leading_underscore_of_a_shared_module():
    folder = Path(__file__).parent
    modules, used = _shared_names_used(folder / "selfbench_standin.py")
    # The pod side and the rules of a backend need the protocol and the contract, and nothing else.
    assert modules == {"selfbench_adapter", "selfbench_contract"}
    assert used and not [name for name in used if name.split(".")[1].startswith("_")]

    modules, used = _shared_names_used(Path(__file__))
    assert modules == {
        "selfbench_adapter",
        "selfbench_api",
        "selfbench_contract",
        "selfbench_driver",
        "selfbench_host",
    }
    assert used and not [name for name in used if name.split(".")[1].startswith("_")]
