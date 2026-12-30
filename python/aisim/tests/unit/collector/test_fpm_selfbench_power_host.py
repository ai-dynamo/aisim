# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of power under the self-benchmark API on the collector host.

What the host does with power for every backend of the registry: it reads the length of the power window of a
cell from the collector's argument list into the request, tells the backend that the plan measures power,
qualifies the power blocks of the result files of a cell over all of its ranks, and publishes the rows under
the policy the backend names. The backend of the registry is SGLang, so the plans are SGLang plans that
measure power.

No engine wrote any result here: every time, energy and power value is FAKE and was typed in.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from collector.fpm_forward import database, runner, selfbench_host
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_artifact as artifact
from collector.fpm_forward.runtime import sglbench_recorder as recorder
from collector.fpm_forward.runtime import sglbench_rules as rules
from collector.fpm_forward.selfbench_api import ADAPTERS_WITHOUT_POWER, REQUEST_FILENAME, PublishedMeasurement
from collector.fpm_forward.sglang_backend import SglangBackend

from aisim.fpm_contract import FPM_POWER_MIN_WINDOW_S, FPM_POWER_WINDOW_FLAG

from .test_fpm_selfbench_power import GPUS, measured_power, unavailable_power
from .test_fpm_selfbench_validation import (
    BACKEND,
    FAKE_IMAGE,
    LAUNCH_FILENAME,
    _campaign,
    _cell,
    _collect,
    _hermetic_plans,  # noqa: F401  (a fixture of every test here)
    _no_retired_name_in_the_environment,  # noqa: F401  (a fixture of every test here)
    _refused,
    _request,
    _validate,
    _with_the_plan_hash_of_the_fixture,
    refusal,
)
from .test_fpm_sglang_host import SYSTEM, _moe_plan_inputs, _options, _plan_inputs
from .test_fpm_sglbench_artifact import (
    FAKE_ATTEMPT_ID,
    _point,
    _rank_artifacts,
    _samples,
    _write_points_file,
)

pytestmark = pytest.mark.unit

POWER_POLICY = "sglbench_single_sample_power_window_v1"
# The points file of the plans of this file: the two points whose power an SGLang run measures, and a prefill
# point beside them, whose window such a run reports as unavailable.
POINTS_FILE = {
    "schema_version": 1,
    "prefill": [
        {"batch_size": 4, "total_prefill_tokens": 8192, "total_kv_read_tokens": 0},
        {"batch_size": 2, "total_prefill_tokens": 1024, "total_kv_read_tokens": 0},
    ],
    "decode": [{"batch_size": 4, "total_kv_read_tokens": 32768}],
}
# The same points as a run reports them, and the benchmark id of the one without power.
RUN_POINTS = {
    "prefill": [_point("prefill", 1, 4, 8192, 0, ["explicit"]), _point("prefill", 2, 2, 1024, 0, ["explicit"])],
    "decode": [_point("decode", 1, 4, 0, 32768, ["explicit", "kvwarm_real_kv"])],
}
WITHOUT_POWER = {"prefill": (2,), "decode": ()}
# FAKE: two GPUs that spent 700 J and 850 J in a window of 2.5 s (``measured_power``) drew 280 W and 340 W. The
# power of the point is the mean over the two: (700 J + 850 J) / 2 / 2.5 s.
FAKE_POWER_W = 310.0
EAGER_CONFIG = {"config": {"server_args": {"disable_cuda_graph": True}}}
# The name under which the launcher of the pod leaves the dump of SGLang's resolved arguments.
DUMP_NAME = contract.RESOLVED_ARGUMENTS_NAME.format(node_rank=0)


# -----------------------------------------------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------------------------------------------


def _power_plan(tmp_path: Path, **inputs):
    """A dense SGLang plan that measures power: its cells run on two GPUs without graphs, on the points of a file."""
    folder = tmp_path / "plan"
    folder.mkdir(exist_ok=True)
    path = folder / "power-points.json"
    path.write_text(json.dumps(POINTS_FILE))
    options = _options(
        fpm_gpu_counts=[2], fpm_measure_power=True, fpm_enforce_eager=True, fpm_benchmark_points_file=str(path)
    )
    plan = build_collection_plan(**_plan_inputs(folder, options=options, **inputs))
    assert [(cell.workload_kind, cell.topology.tp, cell.topology.dp) for cell in plan.cells] == [
        ("prefill", 2, 1),
        ("decode", 2, 1),
    ]
    return plan


def _measurements(points: list[dict], blocks, dp: int = 1) -> list[dict]:
    """The measurements of a run of ``points`` with a power window: ``blocks`` gives the power block of a point
    on a rank."""
    measured = []
    for point in points:
        fpms = {
            rank: artifact.build_fpm(
                point,
                rank,
                _samples(point, rank),
                scheduled_requests=contract.expected_scheduled_requests(point),
                extra={"worker_id": f"fake-worker-{rank}"},
                power=blocks(point, rank),
            )
            for rank in range(dp)
        }
        measured.append(artifact.build_measurement(point, fpms))
    return measured


def _pilot_blocks(phase: str):
    """The blocks of a run that measured the window of every point of ``phase`` but those of ``WITHOUT_POWER``."""

    def blocks(point: dict, _rank: int) -> dict:
        if point["benchmark_id"] in WITHOUT_POWER[phase]:
            return unavailable_power("unsupported_power_point")
        return measured_power(point)

    return blocks


def _collect_with_power(root: Path, plan, cell, blocks=None) -> Path:
    """Write a collected cell of a plan that measures power into ``root``; returns its pod folder.

    The pod leaves the dump of SGLang's resolved arguments of a run without graphs beside its results.
    """
    phase = cell.workload_kind
    points = RUN_POINTS[phase]
    pod = _collect(root, plan, cell, points=points, measurements=_measurements(points, blocks or _pilot_blocks(phase)))
    (pod / DUMP_NAME).write_text(json.dumps(EAGER_CONFIG))
    return pod


def _power_w(collection) -> dict[int, float | None]:
    return {measurement.point["benchmark_id"]: measurement.power_w for measurement in collection.points}


# -----------------------------------------------------------------------------------------------------------------
# The window of a cell: from the argument list of the collector into the request
# -----------------------------------------------------------------------------------------------------------------


def test_one_length_of_the_window_stands_in_the_collector_the_table_and_the_recorder():
    # The collector writes the length for every backend, the host qualifies a window by it, SGLang's table
    # accepts that length alone, and the recorder of the pod closes a window after it.
    assert {FPM_POWER_MIN_WINDOW_S, rules.POWER_WINDOW_SECONDS, recorder._POWER_MIN_WINDOW_S} == {2.0}
    assert rules.capabilities()["fields"]["measurement.power_window_seconds"]["values"] == [None, 2.0]


def test_the_request_of_a_cell_asks_for_the_window_when_its_plan_measures_power(tmp_path):
    plan = _power_plan(tmp_path)
    for cell in plan.cells:
        request = _request(plan, cell)
        assert request["measurement"]["power_window_seconds"] == FPM_POWER_MIN_WINDOW_S
        assert request["engine"]["graphs"]["policy"] == "disabled"
        assert request["workload"]["points"]["source"] == "manifest"

    # A plan that measures no power asks for no window.
    folder = tmp_path / "without"
    folder.mkdir()
    without = build_collection_plan(**_plan_inputs(folder))
    assert {_request(without, cell)["measurement"]["power_window_seconds"] for cell in without.cells} == {None}


def test_the_render_tells_the_backend_that_the_plan_measures_power_and_sends_the_pod_no_mark(tmp_path):
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE}}
    plans = {
        True: _power_plan(tmp_path, generator_overrides=overrides),
        False: build_collection_plan(**_plan_inputs(tmp_path, generator_overrides=overrides)),
    }
    for power, plan in plans.items():
        cell = plan.cells[0]
        folder = tmp_path / f"cell-{power}"
        folder.mkdir()
        entries = selfbench_host.operator_entries(BACKEND, plan, cell, overrides)
        request = _request(plan, cell)
        launch = selfbench_host.render_cell(plan, cell, folder, request=request, entries=entries)

        assert ("--disable-cuda-graph" in launch.engine_argv) is power
        written = {path.name: path.read_text() for path in folder.iterdir()}
        # Neither the mark nor the vLLM flag reaches a file of the cell: the request holds the window.
        assert not [name for name, text in written.items() if runner.POWER_WINDOW_REQUIRED_ENV in text]
        assert not [name for name, text in written.items() if FPM_POWER_WINDOW_FLAG in text]
        assert json.loads(written[REQUEST_FILENAME])["measurement"]["power_window_seconds"] == (2.0 if power else None)
        assert json.loads(written[LAUNCH_FILENAME])["engine_argv"] == list(launch.engine_argv)


@pytest.mark.parametrize("name", ["DYN_FPM_DSV41_REAL_KV", "DYN_FPM_GLM53FLASH_REAL_KV"])
def test_a_plan_with_power_refuses_the_switch_of_an_adapter_that_measures_none(tmp_path, name):
    # The collector gives a cell with such a switch no window, by the value of the entry, which the request
    # of the cell is derived without.
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": [{"name": name, "value": "1"}]}}
    plan = _power_plan(tmp_path, generator_overrides=overrides)
    cell = plan.cells[0]
    entries = selfbench_host.operator_entries(BACKEND, plan, cell, overrides)
    request = _request(plan, cell)
    assert request["measurement"]["power_window_seconds"] == 2.0
    folder = tmp_path / "cell"
    folder.mkdir()

    text = (
        f"SGLang self-benchmark cell refused: K8sConfig.extra_env holds {name}, the switch of an adapter of "
        "Dynamo's vLLM worker that measures no power, and the plan measures power; remove the entry, which has "
        "no effect on an SGLang cell"
    )
    for bound in (True, False):
        with pytest.raises(ValueError, match=f"^{re.escape(text)}$"):
            selfbench_host.render_cell(plan, cell, folder, request=request, entries=entries, resolve_environment=bound)
    assert list(folder.iterdir()) == []


def _request_with_entries(plan, cell, overrides):
    """The entries of the operator in ``overrides`` for ``cell``, and the request of the cell derived with them."""
    entries = selfbench_host.operator_entries(BACKEND, plan, cell, overrides)
    values = selfbench_host.request_values(
        plan, cell, entries.generator_overrides, smoke=False, entries=entries.request_values
    )
    return entries, selfbench_host.build_request(plan, cell, values, attempt_id=FAKE_ATTEMPT_ID)[0]


@pytest.mark.parametrize("name", ADAPTERS_WITHOUT_POWER)
def test_a_cell_with_the_switch_of_such_an_adapter_has_no_window_in_its_request_and_in_either_render(
    tmp_path, monkeypatch, name
):
    # FAKE: a backend that takes the entry and whose render is reached. The backend of the registry refuses the
    # entry by its name before the settings of a cell are derived, and it renders no cell without graphs that
    # measures no power, so both are replaced here: the render says what the host tells it and renders nothing.
    monkeypatch.setattr(SglangBackend, "check_deployment", lambda *arguments: None)

    class Reached(Exception):
        pass

    def render(self, request, infrastructure):
        raise Reached(request["measurement"]["power_window_seconds"], infrastructure.power_required)

    monkeypatch.setattr(SglangBackend, "render", render)
    # The value of the entry is private: the archive of the inputs holds its digest, and the render that binds
    # the values reads it from the environment of the caller.
    monkeypatch.setenv(name, "1")
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": [{"name": name, "value": "1"}]}}
    plan = _power_plan(tmp_path, generator_overrides=overrides)
    cell = plan.cells[0]

    entries, request = _request_with_entries(plan, cell, overrides)

    # The collector gives such a cell no window, and the request, which is derived without the value, asks
    # for none. The render that binds the value and the render that does not both hold the request to the
    # settings of the cell and take it, and both tell the backend that the cell measures no power.
    assert request["measurement"]["power_window_seconds"] is None
    for bound in (True, False):
        with pytest.raises(Reached) as reached:
            selfbench_host.render_cell(
                plan, cell, tmp_path, request=request, entries=entries, resolve_environment=bound
            )
        assert reached.value.args == (None, False)


def test_the_request_of_a_cell_keeps_no_other_private_value_than_the_1_of_such_a_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(SglangBackend, "check_deployment", lambda *arguments: None)
    first, second = ADAPTERS_WITHOUT_POWER

    def reference(name, value):
        digest = hashlib.sha256(value.encode()).hexdigest()
        return {"name": name, "value": f"/__aisimulate_environment_reference__/{name}/{digest}"}

    # Where the request is derived, the switch with the value 1 keeps its value. The switch with another
    # value and another private entry with the value 1 get the placeholder of a private entry.
    inputs = [(first, "1"), (second, "0"), ("FAKE_PRIVATE_ENTRY", "1")]
    overrides = {"K8sConfig": {"extra_env": [{"name": name, "value": value} for name, value in inputs]}}
    derived = selfbench_host._placeholder_base(overrides)["K8sConfig"]["extra_env"]
    held = [item for item in derived if item["name"] in dict(inputs)]
    assert held == [{"name": first, "value": "1"}, reference(second, "0"), reference("FAKE_PRIVATE_ENTRY", "1")]

    # A switch that is not on leaves the cell its window.
    for value in ("0", "true", ""):
        folder = tmp_path / f"plan-{value}"
        folder.mkdir()
        overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": [{"name": first, "value": value}]}}
        plan = _power_plan(folder, generator_overrides=overrides)
        request = _request_with_entries(plan, plan.cells[0], overrides)[1]
        assert request["measurement"]["power_window_seconds"] == 2.0


# -----------------------------------------------------------------------------------------------------------------
# The power of a collected cell: one rank on two GPUs, a window that was not measured
# -----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_a_cell_of_one_rank_on_two_gpus_carries_the_power_of_each_point_or_none(tmp_path, phase, caplog):
    plan = _with_the_plan_hash_of_the_fixture(_power_plan(tmp_path))
    cell = _cell(plan, phase)
    root = tmp_path / "cell"
    _collect_with_power(root, plan, cell)

    with caplog.at_level(logging.INFO, logger=selfbench_host.__name__):
        collection = _validate(plan, cell, root)

    # The log says for how many points power was measured, and why the others have none.
    without = {"prefill": "1 unavailable", "decode": "none"}[phase]
    assert [record.getMessage() for record in caplog.records] == [
        f"FPM {cell.cell_id}: power measured for 1 of {len(RUN_POINTS[phase])} points (without power: {without})"
    ]

    # A measured point holds the energy of both GPUs over the window, in W for a GPU: the two spent unequal
    # energies, so the value is the mean of the two and the reading of neither. A point whose window the pod
    # reports as unavailable keeps its latency and has no power: one cell holds both.
    assert collection.power_window is True and collection.powered is True
    expected = {point["benchmark_id"]: FAKE_POWER_W for point in RUN_POINTS[phase]}
    expected.update(dict.fromkeys(WITHOUT_POWER[phase]))
    assert _power_w(collection) == expected
    assert all(measurement.rank_wall_times for measurement in collection.points)


# FAKE step times of a window of fifty steps that no reader of the power can use.
UNUSABLE_STEP_TIMES = {
    "no list": 0.05,
    "none at all": None,
    "a time that is text": [0.05] * 49 + ["0.05"],
    "a time that is null": [0.05] * 49 + [None],
    "a time of zero": [0.05] * 49 + [0.0],
    "one time too few": [0.05] * 49,
}


def _with_step_times(times):
    def blocks(point: dict, _rank: int) -> dict:
        if point["benchmark_id"] in WITHOUT_POWER[point["point_type"]]:
            return unavailable_power("unsupported_power_point")
        return {**measured_power(point), "step_wall_times_s": times}

    return blocks


@pytest.mark.parametrize("name", UNUSABLE_STEP_TIMES)
def test_a_decode_point_whose_step_times_cannot_be_used_keeps_its_latency_and_has_no_power(tmp_path, name, caplog):
    plan = _with_the_plan_hash_of_the_fixture(_power_plan(tmp_path))
    cell = _cell(plan, "decode")
    root = tmp_path / "cell"
    _collect_with_power(root, plan, cell, blocks=_with_step_times(UNUSABLE_STEP_TIMES[name]))

    with caplog.at_level(logging.INFO, logger=selfbench_host.__name__):
        collection = _validate(plan, cell, root)

    # The cell is not refused: its window qualifies by the step times, and without them the point has no power.
    assert [record.getMessage() for record in caplog.records] == [
        f"FPM {cell.cell_id}: power measured for 0 of 1 points (without power: 1 latency_evidence_invalid)"
    ]
    assert collection.power_window is True and collection.powered is True
    assert _power_w(collection) == {1: None}
    assert all(measurement.rank_wall_times for measurement in collection.points)
    assert len(database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)) == 1


@pytest.mark.parametrize("name", UNUSABLE_STEP_TIMES)
def test_the_step_times_of_a_prefill_point_are_not_read(tmp_path, name):
    plan = _with_the_plan_hash_of_the_fixture(_power_plan(tmp_path))
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    _collect_with_power(root, plan, cell, blocks=_with_step_times(UNUSABLE_STEP_TIMES[name]))

    assert _power_w(_validate(plan, cell, root)) == {1: FAKE_POWER_W, 2: None}


def test_a_cell_of_a_plan_without_power_is_a_collection_without_power(tmp_path, monkeypatch, caplog):
    folder = tmp_path / "plan"
    folder.mkdir()
    options = _options(fpm_max_gpus=1, fpm_benchmark_points_file=_write_points_file(tmp_path))
    plan = _with_the_plan_hash_of_the_fixture(build_collection_plan(**_plan_inputs(folder, options=options)))
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)

    with caplog.at_level(logging.INFO, logger=selfbench_host.__name__):
        collection = _validate(plan, cell, root)

    assert (collection.power_window, collection.powered) == (False, False)
    assert {measurement.power_w for measurement in collection.points} == {None}
    assert caplog.records == []
    assert len(database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)) == len(collection.points)

    # Under a plan that measures power the same files are those of a request that lost its window: every
    # cell of such an SGLang plan measures one.
    with_power = dataclasses.replace(plan, options=dataclasses.replace(plan.options, measure_power=True))
    assert _refused(lambda: database.aggregate_cell(with_power, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)) == (
        refusal("evidence", cell_id=cell.cell_id, folder=pod, error=refusal("no_power_window"))
    )

    # A backend that named its policy of rows with power for such a collection would publish rows without
    # power under it.
    def power_policy(_backend, _collection):
        return PublishedMeasurement("wall_time", POWER_POLICY, 0, 1)

    monkeypatch.setattr(SglangBackend, "published_measurement", power_policy)
    with pytest.raises(ValueError) as published:
        database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)
    assert str(published.value) == (
        f"{cell.cell_id}: backend 'sglang' publishes the points of a collection without power under "
        f"{POWER_POLICY!r}, which is the policy of rows with power"
    )


def test_a_window_that_does_not_cover_the_gpus_of_its_cell_is_refused_for_the_cell(tmp_path):
    plan = _with_the_plan_hash_of_the_fixture(_power_plan(tmp_path))
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    # The window of every point holds one GPU of the two of the cell.
    pod = _collect_with_power(root, plan, cell, blocks=lambda point, _rank: measured_power(point, GPUS[:1]))

    # The refusal is the one on which a resume fails a passed cell.
    assert _refused(lambda: _validate(plan, cell, root)) == refusal(
        "power_window",
        cell_id=cell.cell_id,
        folder=pod,
        error="native power covers 1 GPUs, expected 2 for benchmark_id=1",
    )


# -----------------------------------------------------------------------------------------------------------------
# Publication: the rows of a collection with power carry the policy the backend names
# -----------------------------------------------------------------------------------------------------------------


def test_the_rows_of_a_cell_with_power_carry_the_power_and_the_policy_of_the_backend(tmp_path, monkeypatch):
    plan = _with_the_plan_hash_of_the_fixture(_power_plan(tmp_path))
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    pod = _collect_with_power(root, plan, cell)

    rows = database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)

    assert [row["power_w"] for row in rows] == [FAKE_POWER_W, None]
    assert {(row["measurement_policy"], row["warmup_repeats"], row["measurement_repeats"]) for row in rows} == {
        (POWER_POLICY, 0, 1)
    }

    # The cell ran without graphs, which the dump of SGLang's resolved arguments must say.
    assert cell.backend_policy.expected_markers == {BACKEND.eager_marker: "True"}
    assert BACKEND.eager_marker == "config.server_args.disable_cuda_graph"
    dump = pod / DUMP_NAME
    dump.write_text(json.dumps({"config": {"server_args": {"disable_cuda_graph": False}}}))
    with pytest.raises(ValueError, match=r"backend marker mismatch.*config\.server_args\.disable_cuda_graph"):
        database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)
    dump.write_text(json.dumps(EAGER_CONFIG))

    # A plan that measures no power cannot publish the files of a run with a power window.
    without = dataclasses.replace(plan, options=dataclasses.replace(plan.options, measure_power=False))
    with pytest.raises(ValueError, match="wrote power-window artifacts under a plan without measure_power$"):
        database.aggregate_cell(without, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)

    # Nor can a backend that names no policy for rows with power.
    monkeypatch.setattr(SglangBackend, "power_measurement_policy", None)
    with pytest.raises(ValueError) as unnamed:
        database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)
    assert str(unnamed.value) == (
        f"{cell.cell_id} wrote power-window artifacts, and backend 'sglang' names no measurement policy for "
        "rows with power"
    )
    monkeypatch.undo()

    # A backend that published such rows under another policy would contradict the sidecar of the table.
    def latency_policy(_backend, _collection):
        return PublishedMeasurement("wall_time", database.SINGLE_SAMPLE_MEASUREMENT_POLICY, 0, 1)

    monkeypatch.setattr(SglangBackend, "published_measurement", latency_policy)
    with pytest.raises(ValueError) as refused:
        database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)
    assert str(refused.value) == (
        f"{cell.cell_id}: backend 'sglang' publishes the points of a collection with power under "
        f"'dynamo_native_single_sample_v1' with 0 warm-up and 1 measurement repeats, and the sidecar of such a "
        f"publication holds {POWER_POLICY!r}, no warm-up and one repeat"
    )


def test_a_campaign_with_power_publishes_a_table_with_the_power_column(tmp_path, monkeypatch):
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE}}
    plan = _power_plan(tmp_path, generator_overrides=overrides)

    def run(pod) -> list[dict]:
        phase = pod.cell.workload_kind
        assert pod.request["measurement"]["power_window_seconds"] == 2.0
        (pod.pod / DUMP_NAME).write_text(json.dumps(EAGER_CONFIG))
        points = RUN_POINTS[phase]
        return _rank_artifacts(
            phase,
            points,
            dp=1,
            request=pod.request,
            measurements=_measurements(points, _pilot_blocks(phase)),
        )

    errors, records, pods = _campaign(monkeypatch, tmp_path, plan, overrides, publish=True, run=run)

    assert errors == []
    assert [pod.cell for pod in pods] == list(plan.cells)
    assert {record["status"] for record in records.values()} == {"passed"}
    # The table of a campaign that measured power: every row under the policy of the backend, with the power
    # of the two measured points and none for the point whose window was unavailable.
    table = tmp_path / "systems" / SYSTEM / "sglang" / "0.5.23"
    metadata = json.loads((table / "fpm_forward_perf.metadata.json").read_text())
    assert (metadata["schema_version"], metadata["measurement_policy"]) == (8, POWER_POLICY)
    assert (metadata["warmup_repeats"], metadata["measurement_repeats"]) == (0, 1)
    rows = pq.read_table(table / "fpm_forward_perf.parquet").to_pylist()
    assert len(rows) == metadata["row_count"] == 3
    assert {row["measurement_policy"] for row in rows} == {POWER_POLICY}
    assert sorted((row["power_w"] for row in rows), key=lambda value: value or 0.0) == [None, 310.0, 310.0]

    # A resume reads the files of both cells again and starts no pod.
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True, publish=True, run=run)
    assert (errors, started) == ([], [])
    assert {record["status"] for record in records.values()} == {"passed"}


def test_rows_with_power_and_rows_without_do_not_meet_in_one_table(tmp_path, monkeypatch):
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE}}
    folders = {"power": tmp_path / "power", "latency": tmp_path / "latency"}
    for folder in folders.values():
        folder.mkdir()
    plans = {
        "power": _power_plan(folders["power"], generator_overrides=overrides),
        "latency": build_collection_plan(
            **_plan_inputs(
                folders["latency"],
                generator_overrides=overrides,
                options=_options(fpm_max_gpus=1, fpm_benchmark_points_file=_write_points_file(folders["latency"])),
            )
        ),
    }

    def run(pod) -> list[dict]:
        phase = pod.cell.workload_kind
        (pod.pod / DUMP_NAME).write_text(json.dumps(EAGER_CONFIG))
        points = RUN_POINTS[phase]
        return _rank_artifacts(
            phase, points, dp=1, request=pod.request, measurements=_measurements(points, _pilot_blocks(phase))
        )

    errors, _records, _pods = _campaign(monkeypatch, folders["power"], plans["power"], overrides, publish=True, run=run)
    assert errors == []
    sidecar = folders["power"] / "systems" / SYSTEM / "sglang" / "0.5.23" / "fpm_forward_perf.metadata.json"
    before = sidecar.read_text()
    assert json.loads(before)["schema_version"] == 8

    # The campaign without power publishes into the same tables.
    (folders["latency"] / "systems").symlink_to(folders["power"] / "systems")
    errors, _records, _pods = _campaign(monkeypatch, folders["latency"], plans["latency"], overrides, publish=True)

    assert [(error["error_type"], error["classification"]) for error in errors] == [
        ("ValueError", "formal_database_failed")
    ]
    assert errors[0]["error_message"].startswith(
        "cannot mix power-window and latency-only FPM rows in one database: schema 8 requires every row to carry "
        f"measurement_policy={POWER_POLICY!r}. Publish to a clean destination, or collect every cell with the "
        "same --fpm-measure-power setting: "
    )
    assert sidecar.read_text() == before


# -----------------------------------------------------------------------------------------------------------------
# What an SGLang plan may measure power for
# -----------------------------------------------------------------------------------------------------------------


def _power_options(tmp_path: Path, **overrides):
    path = tmp_path / "points.json"
    path.write_text(json.dumps(POINTS_FILE))
    values = {
        "fpm_gpu_counts": [2],
        "fpm_measure_power": True,
        "fpm_enforce_eager": True,
        "fpm_benchmark_points_file": str(path),
        **overrides,
    }
    return _options(**values)


def test_a_plan_with_power_is_another_plan_than_the_plan_with_graphs(tmp_path):
    plan = _power_plan(tmp_path)
    folder = tmp_path / "graphs"
    folder.mkdir()
    with_graphs = build_collection_plan(
        **_plan_inputs(folder, options=_power_options(folder, fpm_measure_power=None, fpm_enforce_eager=None))
    )

    assert plan.options.measure_power is True and with_graphs.options.measure_power is False
    assert plan.sha256 != with_graphs.sha256
    # A dense cell is the same cell in both plans: one layout under tensor parallelism alone.
    assert [cell.cell_id for cell in plan.cells] == [cell.cell_id for cell in with_graphs.cells]
    assert all(cell.topology.moe_tp == 1 for cell in plan.cells)
    assert [cell.backend_policy.expected_markers for cell in with_graphs.cells] == [{}, {}]


def _scope(field: str, value: str) -> str:
    return (
        f"^SGLang FPM power requires v0\\.5\\.23 and dense TP2/DP1: {re.escape(field)} = {re.escape(value)} is "
        "outside what the power window was measured for; leave --fpm-measure-power out to collect the cell "
        "without power$"
    )


def test_a_plan_with_power_outside_the_measured_layout_is_refused_with_the_text_of_the_table(tmp_path):
    def refused(message: str, inputs: dict) -> None:
        with pytest.raises(ValueError, match=message):
            build_collection_plan(**inputs)

    dense = _plan_inputs(tmp_path, options=_power_options(tmp_path))
    assert build_collection_plan(**dense).cells
    # One GPU, four GPUs, and the other tested release.
    for count in (1, 4):
        options = _power_options(tmp_path, fpm_gpu_counts=[count], fpm_max_gpus=4)
        refused(_scope("target.layout.tp", str(count)), {**dense, "options": options})
    older = {"runtime_backend_version": "0.5.22", "aic_database_version": "0.5.22"}
    refused(_scope("target.backend_version", "0.5.22"), {**dense, "collector_config": older})
    # A model with expert layers, whatever its cells.
    folder = tmp_path / "moe"
    folder.mkdir()
    refused(
        _scope("target.model.has_expert_layers", "true"),
        _moe_plan_inputs(folder, options=_power_options(folder)),
    )
