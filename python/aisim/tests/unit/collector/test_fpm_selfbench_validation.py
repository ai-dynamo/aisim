# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the validation of a collected cell of a registry backend and of the rows published of it. No SGLang,
no GPU, no pod.

``native_artifact.validate_native_collection`` hands a cell of a backend of the self-benchmark registry to
``selfbench_host.validate_collection``. That function holds the files of the cell folder to the contract, to
the request file and the record of the launch beside them (``selfbench_host.hold_evidence``), to the evidence
check of the backend (``SglangBackend.validate_evidence``) and to the grid rules of the backend, run again on
the inputs a result records (``selfbench_host.hold_grid``). ``database.aggregate_cell`` publishes the rows of
such a cell with what ``SglangBackend.published_measurement`` says of them.

A cell comes from a real collection plan of the backend ``sglang``, planned from the typed model configurations
of ``test_fpm_sglang_host`` (no checkpoint, and no model configuration that is loaded by a name), and its
request is derived as the cell loop of the runner derives it. Where a test needs a layout no such plan has, the
cell is the stand-in of ``test_fpm_runner`` with the request of the fixture. The result files are those of the
FAKE run of ``test_fpm_sglbench_artifact``: its points are those that the request of the cell plans on the FAKE
rank, its times are typed in there, and the writer of the pod builds the files from them.
"""

from __future__ import annotations

import copy
import dataclasses
import fnmatch
import hashlib
import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from collector.fpm_forward import database, planner, runner, selfbench_host, selfbench_registry, slurm
from collector.fpm_forward.capabilities import GENERIC_RUNTIME_TEMPLATE_ID
from collector.fpm_forward.native_artifact import (
    NativeCollection,
    SglangPointsSource,
    _InvalidGlmMeasurement,
    plan_is_moe,
    plan_points_source,
    validate_native_collection,
)
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runtime import selfbench_artifact as core_artifact
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_artifact as artifact
from collector.fpm_forward.runtime import sglbench_rules as rules
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME, CellEvidence, PublishedMeasurement
from collector.fpm_forward.selfbench_registry import selfbench_backend
from collector.fpm_forward.sglang_backend import SglangBackend

from .test_fpm_runner import _cell as _stand_in_cell
from .test_fpm_runner import _native_payload, _write_provenance
from .test_fpm_sglang_host import _moe_plan_inputs, _options, _plan_inputs
from .test_fpm_sglbench_artifact import (
    EXPECTED_KVWARM,
    EXPECTED_REGIMES,
    FAKE_ATTEMPT_ID,
    FAKE_ELAPSED_SECONDS,
    FAKE_PLAN_SHA256,
    FAKE_RUN_ID,
    GRID_DIGESTS,
    POD_SGLANG_VERSION,
    _cell_documents,
    _collected_cell,
    _decode_points,
    _elapsed_seconds,
    _expected_wall_time,
    _failure,
    _pod,
    _points,
    _rank_artifacts,
    _run_points,
    _write_points_file,
)
from .test_fpm_sglbench_artifact import _request as _fixture_request
from .test_fpm_sglbench_artifact import _validate as _validate_without_a_plan

pytestmark = pytest.mark.unit

BACKEND = selfbench_backend("sglang")
POD = "pod-0"
PROVENANCE_FILENAME = "collector-provenance.json"
LAUNCH_FILENAME = selfbench_host.LAUNCH_FILENAME
FAKE_IMAGE = "example.invalid/sglang:test"
refusal = selfbench_host.refusal


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout and without a memory estimate, so a plan depends on its inputs alone."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)


@pytest.fixture(autouse=True)
def _no_retired_name_in_the_environment(monkeypatch):
    """Take the names that a request replaces out of the environment of a test. A plan of the Slurm executor is
    refused for such a name in the environment of the collector, so no test here depends on the shell that runs
    it."""
    for name in contract.RETIRED_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------


def _with_the_plan_hash_of_the_fixture(plan):
    """``plan`` under the plan hash that ``_pod`` writes into the provenance file of a cell."""
    return dataclasses.replace(plan, sha256=FAKE_PLAN_SHA256)


def _campaign_options(tmp_path: Path, **options):
    """The options of a plan on one GPU with a points file that lists the points of the FAKE run of both phases
    (``_points``): the FAKE pod of a cell of such a plan measures those points."""
    return _options(fpm_max_gpus=1, fpm_benchmark_points_file=_write_points_file(tmp_path), **options)


def _dense_plan(tmp_path: Path, *, generated: bool = False, **options):
    """The dense plan of the host test on one GPU: a prefill cell and a decode cell, each on one GPU.

    The plan has a points file that lists the points of the FAKE run of both phases, which are the points
    the FAKE pod of a cell measures (``_campaign_options``). ``generated`` leaves the file out: such a plan
    generates its grid, and the FAKE pod of its cell measures the grid that the rules generate.
    """
    folder = tmp_path / "plan"
    folder.mkdir(exist_ok=True)
    made = _options(fpm_max_gpus=1, **options) if generated else _campaign_options(tmp_path, **options)
    plan = build_collection_plan(**_plan_inputs(folder, options=made))
    assert [(cell.workload_kind, cell.topology.total_gpus) for cell in plan.cells] == [("prefill", 1), ("decode", 1)]
    return _with_the_plan_hash_of_the_fixture(plan)


def _cell(plan, phase: str):
    """The first cell of ``phase``: the one-GPU cell of every plan here."""
    return next(cell for cell in plan.cells if cell.workload_kind == phase)


def _request(plan, cell, *, attempt_id: str = FAKE_ATTEMPT_ID) -> dict:
    """The request of an attempt of ``cell``, as the cell loop of the runner derives it: the rule on the entries
    of the operator, then the request values, then the request."""
    entries = selfbench_host.operator_entries(BACKEND, plan, cell, {})
    values = selfbench_host.request_values(
        plan, cell, entries.generator_overrides, smoke=False, entries=entries.request_values
    )
    return selfbench_host.build_request(plan, cell, values, attempt_id=attempt_id)[0]


def _collect(
    root: Path, plan, cell, *, points=None, request=None, edit=None, release=POD_SGLANG_VERSION, **extra
) -> Path:
    """Write a collected cell of ``plan`` into the cell folder ``root`` and return its pod folder.

    The folder gets the request file and the record of the launch of ``request`` (the request of ``cell``
    without one), the provenance file of a pod with the SGLang ``release`` installed, and the result files of a
    complete FAKE run of that request over ``points`` (the points the request plans without them). ``edit`` changes
    the rank results before they are written; the writer refuses what the contract refuses, so a result that
    the contract refuses is made by ``_edit_file`` afterwards. ``extra`` replaces arguments of the builder of
    a rank result (``_rank_artifacts``), such as the measurements of a run with a power window.
    """
    if request is None:
        request = _request(plan, cell)
    pod = _pod(root, cell, sglang_version=release, request=request)
    phase = cell.workload_kind
    payloads = _rank_artifacts(
        phase, _run_points(request) if points is None else points, dp=cell.topology.dp, request=request, **extra
    )
    if edit is not None:
        edit(payloads)
    artifact.write_artifacts(str(pod / "benchmark.json"), payloads)
    return pod


def _edit_file(path: Path, edit) -> None:
    """Change the JSON document of ``path`` on disk."""
    document = json.loads(path.read_text())
    edit(document)
    path.write_text(json.dumps(document))


def _edit_results(pod: Path, edit, *, ranks: int = 1) -> None:
    """Change the rank files of a collected cell of ``ranks`` ranks on disk, and its merged file with them.

    ``edit`` changes each rank result and the merged result. The merged file then lists every rank file with
    the digest and the size of its bytes on disk, and each of its rows holds the first step record of every
    rank, so the changed files are one run for the contract validator wherever it takes the change itself.
    """
    named = contract.result_paths(str(pod / "benchmark.json"), ranks)
    paths = [Path(path) for path in named["rank_paths"]]
    for path in paths:
        _edit_file(path, edit)
    payloads = [json.loads(path.read_text()) for path in paths]

    def as_the_rank_files(merged: dict) -> None:
        edit(merged)
        merged["files"] = [contract.file_entry(path.name, path.read_bytes()) for path in paths]
        for index, row in enumerate(merged["results"]):
            row["fpms"] = [payload["results"][index]["fpms"][0] for payload in payloads]

    _edit_file(Path(named["merged_path"]), as_the_rank_files)


def _validate(plan, cell, root: Path, **keywords) -> NativeCollection:
    """The validator as the cell loop and the publication call it for a cell of ``plan``: with the hash of the
    plan, the attempt, the backend, and what the plan says of expert layers and of its points."""
    expected = {
        "expected_plan_sha256": plan.sha256,
        "expected_attempt_id": FAKE_ATTEMPT_ID,
        "expected_backend": plan.backend,
        "expected_moe": plan_is_moe(plan),
        "expected_points": plan_points_source(plan),
    }
    return validate_native_collection(cell, root / "raw", **{**expected, **keywords})


def _refused(call) -> str:
    """The text with which ``call`` refuses a cell folder whose files contradict the cell: the error on which a
    resume fails a passed cell (runner.py, the refresh of a passed cell)."""
    with pytest.raises(ValueError) as refused:
        call()
    assert type(refused.value) is _InvalidGlmMeasurement
    return str(refused.value)


def _refused_plainly(call) -> str:
    """The text with which ``call`` refuses a cell folder whose files are absent, unreadable or of another shape,
    or whose provenance is another attempt's: a plain ``ValueError``, on which a resume leaves a passed cell
    passed."""
    with pytest.raises(ValueError) as refused:
        call()
    assert type(refused.value) is ValueError
    return str(refused.value)


def _evidence(cell, pod: Path, name: str, **values) -> str:
    """The text of the refusal ``name`` of the evidence check, as the host wraps it for the cell."""
    return refusal("evidence", cell_id=cell.cell_id, folder=pod, error=refusal(name, **values))


def _evidence_of_the_files(root: Path, rank_results: list[dict], **held) -> CellEvidence:
    """What the host hands the evidence check of the backend for the cell folder ``root``, with ``rank_results``
    in the place of the results of its rank files.

    The request and its digest are those of the request file, the arguments those of the record of the launch,
    and the installed release that of the FAKE pod. Of the plan the caller holds the hash and the attempt of
    the fixture, and nothing of expert layers and of the points; ``held`` replaces these.
    """
    staged = contract.parse_request((root / REQUEST_FILENAME).read_bytes())
    of_the_plan = {
        "plan_sha256": FAKE_PLAN_SHA256,
        "attempt_id": FAKE_ATTEMPT_ID,
        "has_expert_layers": None,
        "points": None,
    }
    return CellEvidence(
        rank_results=tuple(rank_results),
        request=staged["document"],
        request_sha256=staged["sha256"],
        engine_argv=tuple(json.loads((root / LAUNCH_FILENAME).read_text())["engine_argv"]),
        runtime_version=POD_SGLANG_VERSION,
        **{**of_the_plan, **held},
    )


def _measured_seconds(points: list[dict], ranks: int = 1) -> float:
    """The measured time of a FAKE run: the plain sum, in id order, of the slowest rank's time of each point."""
    measured = 0.0
    for point in points:
        measured += max(_expected_wall_time(point, rank) for rank in range(ranks))
    return measured


# ---------------------------------------------------------------------------------------------------------------
# A collected cell of a plan
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_a_collected_cell_of_a_plan_is_accepted_with_what_a_result_has_no_key_for(tmp_path, phase):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, phase)
    points = _points(phase)
    root = tmp_path / "cell"
    _collect(root, plan, cell)

    collection = _validate(plan, cell, root)

    assert [measurement.point for measurement in collection.points] == points
    assert [measurement.rank_wall_times for measurement in collection.points] == [
        ((0, _expected_wall_time(point, 0)),) for point in points
    ]
    assert collection.rank_timings == ((0, FAKE_ELAPSED_SECONDS, _measured_seconds(points)),)
    assert (collection.runtime_run_id, collection.runtime_grid_digest) == (FAKE_RUN_ID, GRID_DIGESTS[phase])
    # What a result has no key for. The seed regime of a point is the word the publication reads, and a decode
    # cell has a warm-up record, without which its rows would not be published as real KV. The prompts of a
    # model without expert layers are seeded token ids, so the record names no dataset.
    assert [measurement.kv_seed_regime for measurement in collection.points] == EXPECTED_REGIMES[phase]
    assert collection.kvwarm_meta == (EXPECTED_KVWARM if phase == "decode" else None)
    assert (collection.backend_version, collection.collector_attempt_id) == (POD_SGLANG_VERSION, FAKE_ATTEMPT_ID)
    assert (collection.execution_mode, collection.input_provenance) == (None, None)
    assert collection.kvwarm_initialization_strategies == (None,)
    assert collection.artifact_schema_version == contract.RESULT_SCHEMA_VERSION == 4

    # The summary of the cell loop reads the same folder through the same function.
    summary = runner._runtime_collection_summary(
        cell,
        root / "raw",
        plan=plan,
        expected_plan_sha256=plan.sha256,
        expected_attempt_id=FAKE_ATTEMPT_ID,
        backend=plan.backend,
        is_moe=plan_is_moe(plan),
        points_source=plan_points_source(plan),
    )
    assert summary["measured_point_count"] == len(points)


def test_the_points_of_a_collection_are_in_the_order_of_their_ids_whatever_the_order_of_the_rows(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    points = _points("prefill")
    root = tmp_path / "cell"

    def last_row_first(payloads: list[dict]) -> None:
        for payload in payloads:
            payload["results"].reverse()

    pod = _collect(root, plan, cell, edit=last_row_first)
    rows = json.loads((pod / "benchmark.json").read_text())["results"]
    assert [row["point"]["benchmark_id"] for row in rows] == [4, 3, 2, 1]

    collection = _validate(plan, cell, root)

    assert [measurement.point for measurement in collection.points] == points
    assert [measurement.rank_wall_times for measurement in collection.points] == [
        ((0, _expected_wall_time(point, 0)),) for point in points
    ]


def test_the_result_files_of_a_cell_are_read_under_the_names_its_request_gives_them(tmp_path):
    cell = _stand_in_cell()
    points = _points("prefill")
    root = tmp_path / "cell"
    raw = root / "raw"
    # A request that names another result file than the default of the contract.
    output_path = str(raw / POD / "benchmark_other.json")
    assert Path(output_path).name != Path(contract.DEFAULT_OUTPUT_PATH).name
    request = _fixture_request("prefill", output_path=output_path, cell=cell)
    pod = _pod(root, cell, request=request)
    artifact.write_artifacts(output_path, _rank_artifacts("prefill", points, request=request))
    assert sorted(path.name for path in pod.iterdir()) == [
        "benchmark_other.json",
        "benchmark_other_merged.json",
        PROVENANCE_FILENAME,
    ]

    selfbench_host.require_results(cell, root, raw, [POD])
    assert selfbench_host.timing_summary(cell, raw) == {
        "runtime_rank_count": 1,
        "benchmark_elapsed_seconds": FAKE_ELAPSED_SECONDS,
        "measured_iteration_seconds": _measured_seconds(points),
    }
    collection = _validate_without_a_plan(cell, root)
    assert [measurement.point for measurement in collection.points] == points


# ---------------------------------------------------------------------------------------------------------------
# The order of the refusals, and which backend reaches this validation
# ---------------------------------------------------------------------------------------------------------------


def test_the_refusals_come_in_one_order(tmp_path):
    cell = _stand_in_cell()
    root = tmp_path / "cell"
    raw = root / "raw"
    pod = _pod(root, cell)
    provenance, rank_file = pod / PROVENANCE_FILENAME, pod / "benchmark.json"
    request_file, launch_file = root / REQUEST_FILENAME, root / LAUNCH_FILENAME
    of_the_sglang_pod = provenance.read_bytes()
    documents = {path: path.read_bytes() for path in (request_file, launch_file)}

    def refused_plainly() -> str:
        return _refused_plainly(lambda: validate_native_collection(cell, raw, expected_backend="sglang"))

    def refused() -> str:
        return _refused(lambda: validate_native_collection(cell, raw, expected_backend="sglang"))

    # The folder of a cell of Dynamo's vLLM worker: the provenance file of a vLLM pod and one rank file of that
    # producer, with no request file and no record of a launch beside the raw folder. It is a valid collection
    # of that backend.
    request_file.unlink()
    launch_file.unlink()
    _write_provenance(provenance, cell_id=cell.cell_id)
    earlier = _native_payload(phase="prefill", rank=0, dp=1)
    rank_file.write_text(json.dumps(earlier))
    assert validate_native_collection(cell, raw).backend_version == "0.24.0"

    # 1. The provenance, with the text of a collection outside the registry. Everything after it is wrong in
    # this folder too, with and without the rank file.
    assert refused_plainly() == f"Collector provenance has invalid runtime identity: {provenance}"
    rank_file.unlink()
    assert refused_plainly() == f"Collector provenance has invalid runtime identity: {provenance}"

    # 2. A result file under the name the contract gives rank 0. No request file names another.
    provenance.write_bytes(of_the_sglang_pod)
    assert refused_plainly() == refusal("no_result", cell_id=cell.cell_id, raw_root=raw, name="benchmark.json")

    # 3. The shape of the rank file, before the request file is missed: a folder that an earlier collector left
    # has neither, and is refused as what it is.
    rank_file.write_text(json.dumps(earlier))
    assert (earlier.get("schema"), earlier["schema_version"]) == (None, 2)
    assert refused_plainly() == refusal(
        "earlier_shape",
        path=rank_file,
        schema=None,
        version=2,
        expected_schema="aisim.selfbench.result",
        expected_version=4,
    )

    # 4. The request file, then the record of the launch, each by its path. The results are those of a pod with
    # another SGLang release than the run reports, and the first of them is then changed on disk so that the
    # contract refuses it as well.
    rank_file.unlink()
    phase = cell.workload_kind
    payloads = _rank_artifacts(phase, _points(phase), output_path=str(rank_file), cell=cell)
    artifact.write_artifacts(str(rank_file), payloads)
    of_the_run = rank_file.read_bytes()
    _edit_file(provenance, lambda document: document["runtime"].update(backend_version="0.5.22"))
    _edit_file(rank_file, lambda result: result["engine"]["kv_cache"].update(stored_dtype="torch.bfloat16"))
    assert refused_plainly() == refusal("missing_document", path=request_file)
    request_file.write_bytes(documents[request_file])
    assert refused_plainly() == refusal("missing_document", path=launch_file)
    launch_file.write_bytes(documents[launch_file])

    # 5. The contract validator, before the evidence check of the backend.
    prefix = refusal("contract", cell_id=cell.cell_id, folder=pod, error="")
    text = refused()
    assert text.startswith(prefix + "rank results[0]: result.checks: ") and '"rule": "kv_cache.stored_dtype"' in text

    # 6. The evidence check.
    rank_file.write_bytes(of_the_run)
    assert refused() == _evidence(cell, pod, "release", rank=0, found=POD_SGLANG_VERSION, expected="0.5.22")

    provenance.write_bytes(of_the_sglang_pod)
    assert len(validate_native_collection(cell, raw, expected_backend="sglang").points) == len(_points(phase))


def test_only_a_backend_of_the_registry_reaches_this_validation(tmp_path, monkeypatch):
    # The folder of a cell of Dynamo's vLLM worker, as in the test of the order above.
    cell = _stand_in_cell()
    raw = tmp_path / "cell" / "raw"
    pod = raw / POD
    pod.mkdir(parents=True)
    _write_provenance(pod / PROVENANCE_FILENAME, cell_id=cell.cell_id)
    (pod / "benchmark.json").write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))
    asked = []

    def validate_collection(backend, *_arguments, **_keywords):
        asked.append(backend.name)
        raise ValueError("FAKE: the validation of a registry backend was asked")

    monkeypatch.setattr(selfbench_host, "validate_collection", validate_collection)

    # vLLM and TRT-LLM are read by the code outside the registry, with its own texts ...
    assert validate_native_collection(cell, raw).backend_version == "0.24.0"
    assert validate_native_collection(cell, raw, expected_backend="vllm").backend_version == "0.24.0"
    with pytest.raises(ValueError, match="^Collector provenance has invalid runtime identity: "):
        validate_native_collection(cell, raw, expected_backend="trtllm")
    # ... a name nobody knows is refused there ...
    with pytest.raises(ValueError, match="^no native FPM producer is admitted for backend 'tgi'$"):
        validate_native_collection(cell, raw, expected_backend="tgi")
    assert asked == []
    # ... and a backend of the registry is handed over whole: nothing of its folder is read on the way.
    with pytest.raises(ValueError, match="^FAKE: the validation of a registry backend was asked$"):
        validate_native_collection(cell, raw, expected_backend="sglang")
    assert asked == ["sglang"]


def test_the_provenance_program_names_the_backend_and_the_distribution_of_the_registry_object(monkeypatch):
    attempt = {"cell_id": "cell", "plan_sha256": "plan", "attempt_id": "attempt"}
    fake = SimpleNamespace(name="fake-engine", distribution="fake-engine-distribution")
    monkeypatch.setitem(selfbench_registry.BACKENDS, "fake-engine", fake)

    program = runner._attempt_provenance_command(**attempt, backend="fake-engine")[2]
    assert "payload['runtime'] = {'backend': 'fake-engine', " in program
    assert "'backend_version': importlib.metadata.version('fake-engine-distribution')}" in program

    sglang = runner._attempt_provenance_command(**attempt, backend="sglang")[2]
    assert (BACKEND.name, BACKEND.distribution) == ("sglang", "sglang")
    assert sglang == program.replace("fake-engine-distribution", "sglang").replace("fake-engine", "sglang")
    # A backend outside the registry is named by the closed table of the runner, and vLLM is its default.
    vllm = runner._attempt_provenance_command(**attempt)[2]
    assert vllm == runner._attempt_provenance_command(**attempt, backend="vllm")[2]
    assert vllm == program.replace("fake-engine-distribution", "vllm").replace("fake-engine", "vllm")


# ---------------------------------------------------------------------------------------------------------------
# The files of the cell folder
# ---------------------------------------------------------------------------------------------------------------


def test_a_file_of_another_kind_in_the_results_folder_is_not_read_as_a_result(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    points = _points("prefill")
    root = tmp_path / "cell"
    raw = root / "raw"
    pod = _collect(root, plan, cell)
    # A dataset in the results folder of the pod, under a name that the pattern of both runners takes for a
    # result file. It is no JSON object.
    dataset = pod / "benchmark_x.json"
    dataset.write_text(json.dumps([{"FAKE": "a conversation of a dataset"}]))
    assert fnmatch.fnmatch(dataset.name, runner.FPM_BENCHMARK_RESULT_GLOB)

    # The three places that read the collected files of a cell open them by the names of its request.
    selfbench_host.require_results(cell, root, raw, [POD])
    assert selfbench_host.timing_summary(cell, raw) == {
        "runtime_rank_count": 1,
        "benchmark_elapsed_seconds": FAKE_ELAPSED_SECONDS,
        "measured_iteration_seconds": _measured_seconds(points),
    }
    assert len(_validate(plan, cell, root).points) == len(points)

    # With the dataset alone, the cell left no result.
    for name in ("benchmark.json", "benchmark_merged.json"):
        (pod / name).unlink()
    with pytest.raises(RuntimeError) as missing:
        selfbench_host.require_results(cell, root, raw, [POD])
    assert str(missing.value) == refusal(
        "no_collected_result", cell_id=cell.cell_id, names=["benchmark.json"], pods=[POD], raw_root=raw
    )
    assert selfbench_host.timing_summary(cell, raw) == {}
    assert _refused_plainly(lambda: _validate(plan, cell, root)) == refusal(
        "no_result", cell_id=cell.cell_id, raw_root=raw, name="benchmark.json"
    )
    # A result file that holds nothing is no result either, as for the pattern of the runners.
    (pod / "benchmark.json").write_bytes(b"")
    with pytest.raises(RuntimeError, match="left no result file"):
        selfbench_host.require_results(cell, root, raw, [POD])
    # A cell folder without a request file has an empty summary: nothing names its rank files.
    (root / REQUEST_FILENAME).unlink()
    assert selfbench_host.timing_summary(cell, raw) == {}


def test_a_cell_without_a_result_is_reported_by_its_own_raw_folder_wherever_its_pods_were_collected(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    root, elsewhere = tmp_path / "cell", tmp_path / "elsewhere"
    pod = _collect(root, plan, cell)
    # The pods of the cell were collected into another folder than that of the cell, and it holds no result.
    (elsewhere / "raw" / POD).mkdir(parents=True)

    with pytest.raises(RuntimeError) as missing:
        selfbench_host.require_results(cell, root, elsewhere / "raw", [POD])

    # The text names the folder that keeps what the pods left, and the files are looked for where they were
    # collected: the result in the folder of the cell does not stand for one.
    assert str(missing.value) == refusal(
        "no_collected_result", cell_id=cell.cell_id, names=["benchmark.json"], pods=[POD], raw_root=root / "raw"
    )
    shutil.copy(pod / "benchmark.json", elsewhere / "raw" / POD / "benchmark.json")
    selfbench_host.require_results(cell, root, elsewhere / "raw", [POD])


def test_the_timing_summary_counts_the_ranks_and_holds_the_largest_of_each_time(tmp_path):
    cell = _stand_in_cell(dp=2)
    root = tmp_path / "cell"
    raw = root / "raw"
    _collected_cell(root, cell)
    # The two times of each rank, written on disk: rank 0 took longer, and rank 1 measured for longer.
    _edit_file(
        raw / POD / "benchmark.json", lambda result: result["run"].update(elapsed_seconds=20.0, measured_seconds=3.0)
    )
    _edit_file(
        raw / POD / "benchmark_dp1.json",
        lambda result: result["run"].update(elapsed_seconds=15.0, measured_seconds=5.0),
    )

    assert selfbench_host.timing_summary(cell, raw) == {
        "runtime_rank_count": 2,
        "benchmark_elapsed_seconds": 20.0,
        "measured_iteration_seconds": 5.0,
    }

    # A rank file whose measured time is below zero holds no time, and its rank is left out.
    _edit_file(raw / POD / "benchmark_dp1.json", lambda result: result["run"].update(measured_seconds=-1.0))
    assert selfbench_host.timing_summary(cell, raw) == {
        "runtime_rank_count": 1,
        "benchmark_elapsed_seconds": 20.0,
        "measured_iteration_seconds": 3.0,
    }


def test_the_timing_summary_reads_the_rank_files_of_every_pod_folder(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    points = _points("prefill")
    root = tmp_path / "cell"
    raw = root / "raw"
    pod = _collect(root, plan, cell)
    # The result files lie in the second of two pod folders; the first holds its provenance file alone.
    shutil.copytree(pod, raw / "pod-1")
    for name in ("benchmark.json", "benchmark_merged.json"):
        (pod / name).unlink()
    assert [path.name for path in pod.iterdir()] == [PROVENANCE_FILENAME]

    assert selfbench_host.timing_summary(cell, raw) == {
        "runtime_rank_count": 1,
        "benchmark_elapsed_seconds": FAKE_ELAPSED_SECONDS,
        "measured_iteration_seconds": _measured_seconds(points),
    }
    assert len(_validate(plan, cell, root).points) == len(points)


PROVENANCE_OF_ANOTHER_RUN = {
    # name -> (the key of the provenance file, its value, the text of the provenance check)
    "attempt": (
        "attempt_id",
        "another-attempt",
        "Collector provenance attempt mismatch: actual='another-attempt' expected='attempt'",
    ),
    "plan": (
        "plan_sha256",
        "7" * 64,
        f"Collector provenance plan mismatch: actual='{'7' * 64}' expected='{'5' * 64}'",
    ),
}


@pytest.mark.parametrize("name", sorted(PROVENANCE_OF_ANOTHER_RUN))
def test_a_provenance_file_of_another_attempt_or_of_another_plan_is_refused_plainly(tmp_path, name):
    key, value, text = PROVENANCE_OF_ANOTHER_RUN[name]
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    assert (plan.sha256, FAKE_ATTEMPT_ID) == ("5" * 64, "attempt")
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    _edit_file(pod / PROVENANCE_FILENAME, lambda document: document.update({key: value}))

    assert _refused_plainly(lambda: _validate(plan, cell, root)) == text


def test_a_rank_file_of_the_result_schema_with_another_version_is_refused_as_another_shape(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    _edit_file(pod / "benchmark.json", lambda result: result.update(schema_version=3))

    # It is not handed to the contract validator: the cell is refused plainly, by the shape of its file.
    assert _refused_plainly(lambda: _validate(plan, cell, root)) == refusal(
        "earlier_shape",
        path=pod / "benchmark.json",
        schema="aisim.selfbench.result",
        version=3,
        expected_schema="aisim.selfbench.result",
        expected_version=4,
    )


def _not_json(path: Path) -> None:
    path.write_bytes(b"{")


UNREADABLE_FILES = {
    # name -> (the file, counted from the cell folder; what is done to it; the refusal, of which the last part
    # is the reader's own text where the entry ends with the path)
    "rank-file-is-not-json": ("raw/pod-0/benchmark.json", _not_json, "unreadable"),
    "rank-file-is-a-list": ("raw/pod-0/benchmark.json", lambda path: path.write_text("[]"), "unreadable"),
    "request-file-is-not-json": (REQUEST_FILENAME, _not_json, "unreadable_document"),
    "launch-record-is-not-json": (LAUNCH_FILENAME, _not_json, "unreadable_document"),
    "launch-record-without-arguments": (
        LAUNCH_FILENAME,
        lambda path: _edit_file(path, lambda record: record.pop("engine_argv")),
        "unreadable_document",
    ),
}


@pytest.mark.parametrize("name", sorted(UNREADABLE_FILES))
def test_a_file_that_cannot_be_read_is_refused_by_its_path_and_leaves_a_passed_cell_passed(tmp_path, name):
    relative, damage, kind = UNREADABLE_FILES[name]
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    _collect(root, plan, cell)
    damage(root / relative)

    text = _refused_plainly(lambda: _validate(plan, cell, root))

    assert text.startswith(refusal(kind, path=root / relative, error=""))
    if name == "rank-file-is-a-list":
        assert text == refusal("unreadable", path=root / relative, error="the top-level JSON value must be an object")
    if name == "launch-record-without-arguments":
        problem = "it must hold engine_argv as a list of text and request_sha256 as text"
        assert text == refusal("unreadable_document", path=root / relative, error=problem)


def test_a_launch_record_of_another_request_than_the_request_file_is_refused(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    _collect(root, plan, cell)
    digest = hashlib.sha256((root / REQUEST_FILENAME).read_bytes()).hexdigest()
    _edit_file(root / LAUNCH_FILENAME, lambda record: record.update(request_sha256="0" * 64))

    assert _refused(lambda: _validate(plan, cell, root)) == refusal(
        "launch_request",
        launch=root / LAUNCH_FILENAME,
        recorded="0" * 64,
        request=root / REQUEST_FILENAME,
        digest=digest,
    )


def test_the_rank_files_of_a_cell_are_those_of_its_ranks_in_one_pod_folder_with_their_merged_file(tmp_path):
    cell = _stand_in_cell(dp=2)
    root = tmp_path / "cell"
    raw = root / "raw"
    pod = raw / POD
    _collected_cell(root, cell)
    files = {path.name: path.read_bytes() for path in pod.iterdir()}
    assert sorted(files) == ["benchmark.json", "benchmark_dp1.json", "benchmark_merged.json", PROVENANCE_FILENAME]

    def refused() -> str:
        return _refused(lambda: _validate_without_a_plan(cell, root))

    def refused_plainly() -> str:
        return _refused_plainly(lambda: _validate_without_a_plan(cell, root))

    assert len(_validate_without_a_plan(cell, root).points) == len(_points("prefill"))

    # A rank of the cell without its file.
    (pod / "benchmark_dp1.json").unlink()
    assert refused_plainly() == refusal("missing_rank", path=pod / "benchmark_dp1.json", cell_id=cell.cell_id, ranks=2)
    (pod / "benchmark_dp1.json").write_bytes(files["benchmark_dp1.json"])

    # A rank file beyond the ranks of the cell.
    (pod / "benchmark_dp2.json").write_bytes(files["benchmark_dp1.json"])
    assert refused() == refusal("stray_rank", path=pod / "benchmark_dp2.json", ranks=2, cell_id=cell.cell_id)
    (pod / "benchmark_dp2.json").unlink()

    # The two rank files under each other's name: the contract validator reads them in the order of the names.
    (pod / "benchmark.json").write_bytes(files["benchmark_dp1.json"])
    (pod / "benchmark_dp1.json").write_bytes(files["benchmark.json"])
    order = "rank results: must be given in ascending rank order without a gap, got the ranks [1, 0]"
    assert refused() == refusal("contract", cell_id=cell.cell_id, folder=pod, error=order)
    (pod / "benchmark.json").write_bytes(files["benchmark.json"])
    (pod / "benchmark_dp1.json").write_bytes(files["benchmark_dp1.json"])

    # A rank file with other bytes than the merged file lists for it: the same result, written with other
    # spacing. The digest and the size are those of the bytes on disk.
    (pod / "benchmark_dp1.json").write_text(json.dumps(json.loads(files["benchmark_dp1.json"]), indent=1))
    text = refused()
    assert text.startswith(
        refusal("contract", cell_id=cell.cell_id, folder=pod, error="merged result: result.files: is ")
    )
    (pod / "benchmark_dp1.json").write_bytes(files["benchmark_dp1.json"])

    # No merged file: a complete run writes one, and a cell without it is refused.
    (pod / "benchmark_merged.json").unlink()
    assert refused_plainly() == refusal("missing_merged", path=pod / "benchmark_merged.json")
    (pod / "benchmark_merged.json").write_bytes(files["benchmark_merged.json"])

    # The same files in the folder of a second pod.
    shutil.copytree(pod, raw / "pod-1")
    assert refused() == refusal("several_pods", cell_id=cell.cell_id, raw_root=raw, pods=[POD, "pod-1"])
    shutil.rmtree(raw / "pod-1")

    assert len(_validate_without_a_plan(cell, root).points) == len(_points("prefill"))


def test_every_name_the_contract_gives_a_further_rank_is_refused_beside_the_files_of_a_cell_of_one_rank(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    assert cell.topology.dp == 1
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    of_rank_zero = (pod / "benchmark.json").read_bytes()
    # The names that the contract makes of the output path of the cell for the ranks 1 to 11. The host reads a
    # name as that of a further rank by a pattern of its own.
    named = contract.result_paths(_request(plan, cell)["run"]["output_path"], 12)
    further = [Path(path).name for path in named["rank_paths"][1:]]
    assert (len(further), further[0], further[-1]) == (11, "benchmark_dp1.json", "benchmark_dp11.json")

    for name in further:
        (pod / name).write_bytes(of_rank_zero)
        assert _refused(lambda: _validate(plan, cell, root)) == refusal(
            "stray_rank", path=pod / name, ranks=1, cell_id=cell.cell_id
        )
        (pod / name).unlink()

    # The merged file of the cell and a dataset whose name begins as theirs are no rank files.
    assert Path(named["merged_path"]).name == "benchmark_merged.json" and (pod / "benchmark_merged.json").is_file()
    (pod / "benchmark_x.json").write_text(json.dumps([{"FAKE": "a conversation of a dataset"}]))
    assert len(_validate(plan, cell, root).points) == len(_points("prefill"))


def test_a_rank_file_holds_the_rank_its_name_stands_for(tmp_path):
    # A cell of one rank whose folder holds, under the name of rank 0, the result of rank 1 of a run of two
    # ranks. The contract takes one rank file of any rank as the files of one node.
    cell, two_ranks = _stand_in_cell(dp=1), _stand_in_cell(dp=2)
    root = tmp_path / "cell"
    pod = root / "raw" / POD
    request = _fixture_request("prefill", output_path=str(pod / "benchmark.json"), cell=two_ranks)
    assert _pod(root, cell, request=request) == pod
    payloads = _rank_artifacts("prefill", _points("prefill"), dp=2, request=request)
    contract.validate_rank_set(payloads[1:], rules.RULES)
    core_artifact.atomic_write_json(str(pod / "benchmark.json"), payloads[1])

    assert _refused(lambda: _validate_without_a_plan(cell, root)) == refusal(
        "rank_of_file", path=pod / "benchmark.json", found=1, expected=0
    )


# ---------------------------------------------------------------------------------------------------------------
# What a result says of itself
# ---------------------------------------------------------------------------------------------------------------


def test_a_result_of_a_run_that_failed_before_its_engine_was_built_is_refused_by_its_status(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    request = _request(plan, cell)
    pod = _pod(root, cell, request=request)
    failure = _failure("rejected", "FAKE: the engine refused its arguments")
    (payload,) = _rank_artifacts(
        "prefill", [], request=request, engine=None, protocol=None, grid=None, checks=[], failure=failure
    )
    # The folder that a failed attempt leaves: one rank file without the blocks of a run that measured, and
    # no merged file.
    assert (payload["status"], payload["valid"]) == ("failed", False)
    assert not {"engine", "protocol", "grid"} & {key for key, value in payload.items() if value is not None}
    assert artifact.write_artifacts(str(pod / "benchmark.json"), [payload])["merged_output_path"] is None

    assert _refused(lambda: _validate(plan, cell, root)) == refusal(
        "not_complete",
        path=pod / "benchmark.json",
        status="failed",
        valid=False,
        errors=["rejected: FAKE: the engine refused its arguments"],
    )
    # The presence check and the timing summary read such a file too.
    selfbench_host.require_results(cell, root, root / "raw", [POD])
    assert selfbench_host.timing_summary(cell, root / "raw") == {
        "runtime_rank_count": 1,
        "benchmark_elapsed_seconds": FAKE_ELAPSED_SECONDS,
        "measured_iteration_seconds": 0.0,
    }


def test_a_complete_result_with_a_skipped_point_is_refused_here_before_the_contract_validator_is_asked(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    points = _points("prefill")
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)

    def skip_the_last_point(result: dict) -> None:
        row = result["results"].pop()
        result["skipped_points"] = [{"point": row["point"], "reason": "samples_disagree"}]
        result["coverage"] = {
            "expected_points": len(points),
            "completed_points": len(points) - 1,
            "skipped_points": 1,
        }

    _edit_results(pod, skip_the_last_point)

    # The request of an SGLang cell says that a point that fails ends the run, so the contract validator
    # refuses the result too. The host takes no skipped point of any backend, and says so first.
    (result,) = [json.loads((pod / "benchmark.json").read_text())]
    with pytest.raises(ValueError, match=r"^result\.skipped_points: must be empty in a result with the status"):
        contract.validate_result(result, rules.RULES)
    assert _refused(lambda: _validate(plan, cell, root)) == refusal("skipped", path=pod / "benchmark.json")


CONTRACT_REFUSALS = {
    # name -> (the edit of the first rank result on disk, a part of the contract validator's text)
    "stored-dtype-of-another-label": (
        lambda result: result["engine"]["kv_cache"].update(stored_dtype="torch.float8_e4m3fn"),
        '"resolved": "torch.float8_e4m3fn", "rule": "kv_cache.stored_dtype", "verdict": "fail"',
    ),
    "argument-without-its-check-row": (
        lambda result: result["engine"]["kv_cache"].update(argument="fp8_e4m3"),
        '"requested": "auto", "resolved": "fp8_e4m3", "rule": "kv_cache.argument"',
    ),
    "layout-of-another-cell": (
        lambda result: result["engine"]["layout"].update(tp=2),
        "result.engine.layout.tp: is 2, the request says 1",
    ),
}


@pytest.mark.parametrize("name", sorted(CONTRACT_REFUSALS))
def test_what_the_engine_resolved_is_held_to_the_request_by_the_rules_of_the_backend(tmp_path, name):
    edit, part = CONTRACT_REFUSALS[name]
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    assert cell.kv_cache_dtype == "bfloat16"
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    _edit_file(pod / "benchmark.json", edit)

    text = _refused(lambda: _validate(plan, cell, root))

    # The host has no table of the dtypes and the arguments of a label and no layout rule of its own: the
    # contract validator runs the rules of the backend over the engine block of every rank result.
    assert text.startswith(refusal("contract", cell_id=cell.cell_id, folder=pod, error="rank results[0]: "))
    assert part in text
    # It does so before the merged file is asked for: a cell without one still fails on its rank results.
    (pod / "benchmark_merged.json").unlink()
    assert _refused(lambda: _validate(plan, cell, root)) == text


def test_the_result_of_a_model_with_expert_layers_that_sent_seeded_token_ids_is_refused(tmp_path):
    folder = tmp_path / "plan"
    folder.mkdir()
    options = _options(fpm_parallel_presets=["tep"], fpm_benchmark_points_file=_write_points_file(tmp_path))
    plan = _with_the_plan_hash_of_the_fixture(build_collection_plan(**_moe_plan_inputs(folder, options=options)))
    cell = _cell(plan, "prefill")
    assert plan_is_moe(plan) is True and _request(plan, cell)["target"]["model"]["has_expert_layers"] is True
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    # The prompts of such a cell are dataset text, and the warm-up record of a decode cell names the dataset.
    assert len(_validate(plan, cell, root).points) == len(_points("prefill"))

    _edit_file(
        pod / "benchmark.json",
        lambda result: result["protocol"]["content"].update(source="seeded_token_ids", dataset=None),
    )

    sentence = (
        "rank results[0]: result.protocol: native SGLang rank artifact of a MoE plan did not send dataset text: "
        "expected protocol.content.source 'dataset_text', found 'seeded_token_ids'"
    )
    assert _refused(lambda: _validate(plan, cell, root)) == refusal(
        "contract", cell_id=cell.cell_id, folder=pod, error=sentence
    )


# ---------------------------------------------------------------------------------------------------------------
# The evidence check of the backend
# ---------------------------------------------------------------------------------------------------------------


def _cell_with_an_execution_identity(tmp_path, plan, cell):
    # The files of the cell as it was collected, and a cell of a caller's own making that has the digest of a
    # model configuration, as the cells of a model with an audited execution mode have.
    pod = _collect(tmp_path / "cell", plan, cell)
    assert cell.execution_identity[0] == ""
    other = dataclasses.replace(cell, execution_identity=("a" * 64, *cell.execution_identity[1:]))
    return other, {}, pod, ("execution_identity", {})


def _another_request_in_the_cell_folder(tmp_path, plan, cell):
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    request = _request(plan, cell)
    request["run"]["label"] = "another-label"
    _cell_documents(root, request)
    return cell, {}, pod, ("echo", {"rank": 0, "request_file": REQUEST_FILENAME, "fields": "run.label"})


def _other_bytes_of_the_request_file(tmp_path, plan, cell):
    # The same document with other spacing, and a record of the launch that names the digest of those bytes.
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    of_the_run = hashlib.sha256((root / REQUEST_FILENAME).read_bytes()).hexdigest()
    data = json.dumps(json.loads((root / REQUEST_FILENAME).read_text()), indent=2).encode()
    (root / REQUEST_FILENAME).write_bytes(data)
    on_disk = hashlib.sha256(data).hexdigest()
    _edit_file(root / LAUNCH_FILENAME, lambda record: record.update(request_sha256=on_disk))
    values = {"rank": 0, "found": of_the_run, "request_file": REQUEST_FILENAME, "expected": on_disk}
    return cell, {}, pod, ("request_digest", values)


def _request_of_another_cell(tmp_path, plan, cell):
    request = _request(plan, cell)
    request["run"]["cell_id"] = "fpm-0000000000000000"
    pod = _collect(tmp_path / "cell", plan, cell, request=request)
    return cell, {}, pod, ("cell_id", {"found": "fpm-0000000000000000", "expected": cell.cell_id})


def _request_of_another_plan(tmp_path, plan, cell):
    request = _request(dataclasses.replace(plan, sha256="6" * 64), cell)
    pod = _collect(tmp_path / "cell", plan, cell, request=request)
    return cell, {}, pod, ("plan", {"found": "6" * 64, "expected": FAKE_PLAN_SHA256})


def _request_of_another_attempt(tmp_path, plan, cell):
    request = _request(plan, cell, attempt_id="another-attempt")
    pod = _collect(tmp_path / "cell", plan, cell, request=request)
    return cell, {}, pod, ("attempt", {"found": "another-attempt", "expected": FAKE_ATTEMPT_ID})


def _cell_of_the_other_phase(tmp_path, plan, cell):
    pod = _collect(tmp_path / "cell", plan, cell)
    other = dataclasses.replace(cell, workload_kind="decode")
    return other, {}, pod, ("phases", {"found": "prefill", "expected": "decode"})


def _cell_of_another_layout(tmp_path, plan, cell):
    pod = _collect(tmp_path / "cell", plan, cell)
    other = dataclasses.replace(cell, topology=dataclasses.replace(cell.topology, tp=2))
    sizes = {"tp": 1, "pp": 1, "dp": 1, "moe_tp": 1, "moe_ep": 1, "cp": 1}
    return other, {}, pod, ("layout", {"found": sizes, "expected": sizes | {"tp": 2}})


def _cell_of_another_kv_label(tmp_path, plan, cell):
    pod = _collect(tmp_path / "cell", plan, cell)
    other = dataclasses.replace(cell, kv_cache_dtype="fp8")
    return other, {}, pod, ("kv_label", {"found": "bfloat16", "expected": "fp8"})


def _pod_with_another_release(tmp_path, plan, cell):
    pod = _collect(tmp_path / "cell", plan, cell, release="0.5.22")
    return cell, {}, pod, ("release", {"rank": 0, "found": "0.5.23", "expected": "0.5.22"})


def _another_measured_time(tmp_path, plan, cell):
    measured = _measured_seconds(_points("prefill"))

    def edit(payloads: list[dict]) -> None:
        for payload in payloads:
            assert payload["run"]["measured_seconds"] == measured
            payload["run"]["measured_seconds"] = measured + 0.001

    pod = _collect(tmp_path / "cell", plan, cell, edit=edit)
    return cell, {}, pod, ("measured_seconds", {"rank": 0, "found": measured + 0.001, "expected": measured})


def _plan_of_a_model_with_expert_layers(tmp_path, plan, cell):
    pod = _collect(tmp_path / "cell", plan, cell)
    return cell, {"expected_moe": True}, pod, ("expert_layers", {"found": False})


EVIDENCE_REFUSALS = {
    "execution_identity": _cell_with_an_execution_identity,
    "echo": _another_request_in_the_cell_folder,
    "request_digest": _other_bytes_of_the_request_file,
    "cell_id": _request_of_another_cell,
    "plan": _request_of_another_plan,
    "attempt": _request_of_another_attempt,
    "phases": _cell_of_the_other_phase,
    "layout": _cell_of_another_layout,
    "kv_label": _cell_of_another_kv_label,
    "release": _pod_with_another_release,
    "measured_seconds": _another_measured_time,
    "expert_layers": _plan_of_a_model_with_expert_layers,
}


@pytest.mark.parametrize("name", list(EVIDENCE_REFUSALS))
def test_results_that_are_not_those_of_the_launch_of_the_cell_are_refused(tmp_path, name):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")

    asked, keywords, pod, (found_name, values) = EVIDENCE_REFUSALS[name](tmp_path, plan, cell)

    assert found_name == name
    assert _refused(lambda: _validate(plan, asked, tmp_path / "cell", **keywords)) == _evidence(
        cell, pod, name, **values
    )


def test_what_the_plan_says_of_expert_layers_is_held_in_one_direction(tmp_path):
    folder = tmp_path / "plan"
    folder.mkdir()
    options = _options(fpm_parallel_presets=["tep"], fpm_benchmark_points_file=_write_points_file(tmp_path))
    plan = _with_the_plan_hash_of_the_fixture(build_collection_plan(**_moe_plan_inputs(folder, options=options)))
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    _collect(root, plan, cell)

    # A plan that takes its model for one without expert layers is not held against a request that names
    # them: planning admits such a model, and its request says what SGLang finds in it.
    for expected_moe in (True, False, None):
        assert len(_validate(plan, cell, root, expected_moe=expected_moe).points) == len(_points("prefill"))


def test_an_engine_that_was_not_started_with_the_arguments_of_the_launch_record_is_refused(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    model = "private-org/dense-model"
    rendered = ["--model-path", model, "--served-model-name", model, "--tp-size", "1", "--kv-cache-dtype", "auto"]
    rendered += ["--chunked-prefill-size", "8192", "--max-prefill-tokens", "8192"]

    # No fact rule reads the model path and the served name of a run, so the contract validator takes a
    # result whose engine was started with others. The record of the launch is what holds them.
    for flag in ("--model-path", "--served-model-name"):
        root = tmp_path / flag.strip("-")
        started = list(rendered)
        started[started.index(flag) + 1] = "private-org/another-model"

        def edit(payloads: list[dict], started=started) -> None:
            for payload in payloads:
                assert payload["engine"]["argv"] == rendered
                payload["engine"]["argv"] = list(started)

        pod = _collect(root, plan, cell, edit=edit)
        assert json.loads((root / LAUNCH_FILENAME).read_text())["engine_argv"] == rendered

        assert _refused(lambda root=root: _validate(plan, cell, root)) == _evidence(
            cell, pod, "argv", rank=0, found=started, expected=rendered, launch_file=LAUNCH_FILENAME
        )


def test_a_power_block_in_a_step_record_is_refused(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    assert len(_validate(plan, cell, root).points) == len(_points("prefill"))

    def with_a_power_block(result: dict) -> None:
        result["results"][0]["fpms"][0]["power"] = {"FAKE": "the readings of a power window"}

    # The request of the cell asks for no power window, so the contract validator refuses a step record that
    # holds a power block, whatever the block holds.
    _edit_results(pod, with_a_power_block)
    assert "power" in json.loads((pod / "benchmark_merged.json").read_text())["results"][0]["fpms"][0]

    text = _refused(lambda: _validate(plan, cell, root))
    assert text.startswith(refusal("contract", cell_id=cell.cell_id, folder=pod, error=""))
    assert text.endswith("results[0].fpms[0].power: must not be there: the request asks for no power window"), text


def _two_rank_results(root: Path, cell) -> tuple[Path, str, list[dict]]:
    """The cell folder ``root`` of a stand-in cell of two ranks without its result files: the pod folder, the
    output path of the request and the two rank results of a complete FAKE run, which a test writes."""
    pod = _pod(root, cell)
    output_path = str(pod / "benchmark.json")
    payloads = _rank_artifacts("prefill", _points("prefill"), dp=2, output_path=output_path, cell=cell)
    return pod, output_path, payloads


def _second_rank_started_with_another_name(payloads: list[dict], rendered: list[str]) -> tuple[str, dict]:
    started = list(rendered)
    started[started.index("--served-model-name") + 1] = "another-name"
    assert payloads[1]["engine"]["argv"] == rendered
    payloads[1]["engine"]["argv"] = started
    return "argv", {"found": started, "expected": rendered, "launch_file": LAUNCH_FILENAME}


def _second_rank_with_another_measured_time(payloads: list[dict], _rendered: list[str]) -> tuple[str, dict]:
    measured = _measured_seconds(_points("prefill"), ranks=2)
    assert payloads[1]["run"]["measured_seconds"] == measured
    payloads[1]["run"]["measured_seconds"] = measured + 0.001
    return "measured_seconds", {"found": measured + 0.001, "expected": measured}


SECOND_RANK_REFUSALS = {
    "argv": _second_rank_started_with_another_name,
    "measured_seconds": _second_rank_with_another_measured_time,
}


@pytest.mark.parametrize("name", sorted(SECOND_RANK_REFUSALS))
def test_a_second_rank_whose_result_is_not_that_of_the_launch_is_refused_by_its_rank(tmp_path, name):
    cell = _stand_in_cell(dp=2)
    root = tmp_path / "cell"
    pod, output_path, payloads = _two_rank_results(root, cell)
    rendered = json.loads((root / LAUNCH_FILENAME).read_text())["engine_argv"]

    # The result of rank 0 is that of the launch. The contract validator holds neither value of rank 1 to it.
    found_name, values = SECOND_RANK_REFUSALS[name](payloads, rendered)
    artifact.write_artifacts(output_path, payloads)

    assert found_name == name
    assert _refused(lambda: _validate_without_a_plan(cell, root)) == _evidence(cell, pod, name, rank=1, **values)


def test_the_release_and_the_named_time_of_every_rank_result_are_held_by_its_rank(tmp_path):
    cell = _stand_in_cell(dp=2)
    root = tmp_path / "cell"
    _pod_folder, _output_path, payloads = _two_rank_results(root, cell)
    selfbench_host.hold_evidence(_evidence_of_the_files(root, payloads), cell)
    BACKEND.validate_evidence(_evidence_of_the_files(root, payloads), cell)

    # The contract validator refuses a rank result of another release than the request names and one that names
    # the time of a GPU on the clock of the host, so such results reach the two checks only when they are
    # handed over directly: the release is the host's to hold, and the named time the backend's.
    payloads[1]["engine"]["version"] = "0.5.22"
    with pytest.raises(ValueError) as refused:
        selfbench_host.hold_evidence(_evidence_of_the_files(root, payloads), cell)
    assert str(refused.value) == refusal("release", rank=1, found="0.5.22", expected=POD_SGLANG_VERSION)

    payloads[1]["engine"]["version"] = POD_SGLANG_VERSION
    payloads[1]["protocol"]["timing"]["metric"] = "gpu_time"
    with pytest.raises(ValueError) as refused:
        BACKEND.validate_evidence(_evidence_of_the_files(root, payloads), cell)
    assert str(refused.value) == refusal("metric", rank=1, found="gpu_time", expected="wall_time")


def test_the_evidence_check_of_the_backend_holds_nothing_of_a_power_block(tmp_path):
    cell = _stand_in_cell(dp=2)
    root = tmp_path / "cell"
    _pod_folder, _output_path, payloads = _two_rank_results(root, cell)
    BACKEND.validate_evidence(_evidence_of_the_files(root, payloads), cell)

    # The power block of a step record is the contract validator's and the host's to hold, which hold it for
    # every backend. Results that reach the evidence check directly are accepted with one.
    rows = payloads[1]["results"]
    rows[-1]["fpms"][0]["power"] = {"FAKE": "the readings of a power window"}
    BACKEND.validate_evidence(_evidence_of_the_files(root, payloads), cell)


def test_the_measured_time_of_a_result_is_held_to_the_sum_of_its_rows_within_the_tolerance_of_a_float_sum(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    points = _points("prefill")
    measured = _measured_seconds(points)
    # The check takes a difference of one part in a thousand millions: half of that is inside it, and twice
    # that is outside.
    inside, outside = measured * (1 + 5e-10), measured * (1 + 2e-9)
    assert measured < inside < outside

    def names(seconds: float):
        def edit(payloads: list[dict]) -> None:
            for payload in payloads:
                payload["run"]["measured_seconds"] = seconds

        return edit

    _collect(tmp_path / "inside", plan, cell, edit=names(inside))
    collection = _validate(plan, cell, tmp_path / "inside")
    assert collection.rank_timings == ((0, FAKE_ELAPSED_SECONDS, inside),)

    pod = _collect(tmp_path / "outside", plan, cell, edit=names(outside))
    assert _refused(lambda: _validate(plan, cell, tmp_path / "outside")) == _evidence(
        cell, pod, "measured_seconds", rank=0, found=outside, expected=measured
    )


def test_a_request_echo_is_compared_as_json_text_and_a_refusal_names_five_of_the_fields_that_differ(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    result = json.loads((pod / "benchmark.json").read_text())

    def refused(echo: dict) -> str:
        with pytest.raises(ValueError) as error:
            selfbench_host.hold_evidence(_evidence_of_the_files(root, [{**result, "request": echo}]), cell)
        return str(error.value)

    def echo_with(changes: dict) -> dict:
        echo = json.loads(json.dumps(result["request"]))
        for name, value in changes.items():
            *blocks, key = name.split(".")
            block = echo
            for part in blocks:
                block = block[part]
            block[key] = value
        return echo

    selfbench_host.hold_evidence(_evidence_of_the_files(root, [result]), cell)
    # A changed echo is handed to the check directly, in the result of the cell. Five fields that differ are
    # all named, in sorted order.
    changes = {
        "workload.imbalanced": True,
        "run.plan_sha256": "6" * 64,
        "run.label": "another-label",
        "run.cell_id": "fpm-0000000000000000",
        "run.attempt_id": "another-attempt",
    }
    five = "run.attempt_id, run.cell_id, run.label, run.plan_sha256, workload.imbalanced"
    assert refused(echo_with(changes)) == refusal("echo", rank=0, request_file=REQUEST_FILENAME, fields=five)
    # Of six, the first five are named.
    changes["target.backend_version"] = "0.5.22"
    shown = "run.attempt_id, run.cell_id, run.label, run.plan_sha256, target.backend_version and more"
    assert refused(echo_with(changes)) == refusal("echo", rank=0, request_file=REQUEST_FILENAME, fields=shown)

    # A number that equals the number of the request and is written otherwise is another text.
    assert result["request"]["target"]["layout"]["tp"] == 1 and type(result["request"]["target"]["layout"]["tp"]) is int
    assert refused(echo_with({"target.layout.tp": 1.0})) == refusal(
        "echo", rank=0, request_file=REQUEST_FILENAME, fields="target.layout.tp"
    )


def test_a_result_that_names_another_time_than_the_rows_publish_is_refused_by_the_backend(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    staged = contract.parse_request((root / REQUEST_FILENAME).read_bytes())
    result = json.loads((pod / "benchmark.json").read_text())

    def evidence(rank_result: dict) -> CellEvidence:
        return CellEvidence(
            rank_results=(rank_result,),
            request=staged["document"],
            request_sha256=staged["sha256"],
            engine_argv=tuple(json.loads((root / LAUNCH_FILENAME).read_text())["engine_argv"]),
            runtime_version=POD_SGLANG_VERSION,
            plan_sha256=plan.sha256,
            attempt_id=FAKE_ATTEMPT_ID,
            has_expert_layers=plan_is_moe(plan),
            points=plan_points_source(plan),
        )

    BACKEND.validate_evidence(evidence(result), cell)
    # The contract validator refuses the time of a GPU on the clock of the host, so such a result reaches the
    # backend only when it is handed over directly.
    result["protocol"]["timing"]["metric"] = "gpu_time"
    with pytest.raises(ValueError) as refused:
        BACKEND.validate_evidence(evidence(result), cell)
    assert str(refused.value) == refusal("metric", rank=0, found="gpu_time", expected="wall_time")
    assert BACKEND.published_measurement(_validate(plan, cell, root)).metric == "wall_time"


# ---------------------------------------------------------------------------------------------------------------
# The grid of a result
# ---------------------------------------------------------------------------------------------------------------


def _a_complete_result(tmp_path: Path) -> dict:
    """The rank result of a FAKE run of the prefill cell of the dense plan: the four points its request plans."""
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    request = _request(plan, cell)
    (result,) = _rank_artifacts("prefill", _run_points(request), request=request)
    assert [row["point"]["benchmark_id"] for row in result["results"]] == [1, 2, 3, 4]
    return result


def _grid_refusal(name: str, **values) -> str:
    """The text of the refusal ``name`` of the grid check for rank 0 under the rule set of the backend."""
    return refusal(name, rank=0, rules=BACKEND.rules.name, version=BACKEND.rules.version, **values)


def _refused_by_the_grid(result: dict, grid_rules=BACKEND.rules) -> str:
    with pytest.raises(ValueError) as refused:
        selfbench_host.hold_grid(grid_rules, [result])
    assert type(refused.value) is ValueError
    return str(refused.value)


def test_the_rows_of_a_result_are_held_to_the_points_of_its_grid_whatever_their_order_and_their_state(tmp_path):
    result = _a_complete_result(tmp_path)
    block = copy.deepcopy(result["grid"])
    selfbench_host.hold_grid(BACKEND.rules, [result])

    # The order of the rows is that of the run, and the stamp of a cached state says how the run made it: the
    # contract validator holds it against the state of the row.
    real, synthetic = contract.REAL_STATE_STAMPS["prefill"], contract.SYNTHETIC_STATE_STAMPS["prefill"]
    assert any(real in row["point"]["sample_reasons"] for row in result["results"])
    result["results"].reverse()
    for row in result["results"]:
        row["point"]["sample_reasons"] = [
            synthetic if name == real else name for name in row["point"]["sample_reasons"]
        ]
    selfbench_host.hold_grid(BACKEND.rules, [result])
    # The rules were run on a copy of the inputs.
    assert result["grid"] == block

    # Every rank result is held, and a refusal names the rank.
    second = copy.deepcopy(result)
    second["grid"]["digest"] = "0" * 64
    with pytest.raises(ValueError) as refused:
        selfbench_host.hold_grid(BACKEND.rules, [result, second])
    assert str(refused.value) == refusal(
        "grid_rerun",
        rank=1,
        key="digest",
        found="0" * 64,
        expected=GRID_DIGESTS["prefill"],
        rules=BACKEND.rules.name,
        version=BACKEND.rules.version,
    )


def _raises_a_key_error(_inputs):
    raise KeyError("FAKE")


# name -> (the change of the ``grid`` block, the rule set, what the rules answer)
INPUTS_WITHOUT_A_GRID = {
    "a key of the inputs is missing": (
        lambda block: block["inputs"].pop("limits"),
        BACKEND.rules,
        "inputs must have exactly the keys ['phases', 'source', 'limits', 'caps', 'manifest'], "
        "got ['caps', 'manifest', 'phases', 'source']",
    ),
    "a limit that is no number": (
        lambda block: block["inputs"]["limits"].update(max_req_input_len=None),
        BACKEND.rules,
        "limits: max_req_input_len must be an int, got NoneType: None",
    ),
    "a point of the list that the rank does not admit": (
        lambda block: block["inputs"]["limits"].update(max_running_requests=1),
        BACKEND.rules,
        None,
    ),
    # An error of another class than ValueError is named by its class.
    "rules that fail on the inputs": (
        lambda block: None,
        SimpleNamespace(name=BACKEND.rules.name, version=BACKEND.rules.version, grid=_raises_a_key_error),
        "KeyError: 'FAKE'",
    ),
}


@pytest.mark.parametrize("name", list(INPUTS_WITHOUT_A_GRID))
def test_a_result_from_whose_inputs_the_rules_plan_no_grid_is_refused(tmp_path, name):
    change, grid_rules, answer = INPUTS_WITHOUT_A_GRID[name]
    result = _a_complete_result(tmp_path)
    change(result["grid"])
    if answer is None:
        # What the grid module says of a point of a list that does not fit.
        with pytest.raises(ValueError) as unfit:
            BACKEND.rules.grid(copy.deepcopy(result["grid"]["inputs"]))
        answer = str(unfit.value)
        assert answer.startswith("prefill[0]: explicit benchmark point is infeasible: reason=running_limit ")

    assert _refused_by_the_grid(result, grid_rules) == _grid_refusal("grid_inputs", error=answer)


# key of the ``grid`` block -> (a value the rules do not give for the inputs of the FAKE result, what they give)
ANOTHER_GRID_BLOCK = {
    "digest": ("0" * 64, GRID_DIGESTS["prefill"]),
    "source": ("generated", "manifest"),
    "expected_points": (5, 4),
    "missing_phases": (["prefill"], []),
    "excluded": ([{"FAKE": 1}], []),
}


@pytest.mark.parametrize("key", list(ANOTHER_GRID_BLOCK))
def test_a_grid_block_that_the_rules_do_not_give_for_its_inputs_is_refused_by_its_key(tmp_path, key):
    found, expected = ANOTHER_GRID_BLOCK[key]
    result = _a_complete_result(tmp_path)
    assert result["grid"][key] == expected
    result["grid"][key] = found

    assert _refused_by_the_grid(result) == _grid_refusal("grid_rerun", key=key, found=found, expected=expected)


def _point_text(point: dict, **changed) -> str:
    """The JSON text of a planned point as a refusal shows it: sorted keys, without the stamp of a cached state."""
    reasons = [name for name in point["sample_reasons"] if name not in contract.STATE_STAMPS]
    return json.dumps({**point, "sample_reasons": reasons, **changed}, sort_keys=True)


# name -> (the change of the rows, the problem the refusal names; ``{planned}`` is the planned point of id 2)
ROWS_OUTSIDE_THE_GRID = {
    "an id that no planned point has": (
        lambda rows: rows[1]["point"].update(benchmark_id=9),
        "results[1] has the id 9, and no planned point has it",
    ),
    "the id of an earlier row": (
        lambda rows: rows[1]["point"].update(benchmark_id=1),
        "results[1] has the id 1 of an earlier row",
    ),
    "another coordinate than the planned point of the id": (
        lambda rows: rows[1]["point"].update(batch_size=7),
        "results[1] holds the point {changed}, and the planned point of its id is {planned}",
    ),
    "a planned point without a row": (
        lambda rows: rows.pop(),
        "no row holds the planned points with the ids [4]",
    ),
}


@pytest.mark.parametrize("name", list(ROWS_OUTSIDE_THE_GRID))
def test_rows_that_are_not_the_planned_points_of_the_grid_are_refused(tmp_path, name):
    change, problem = ROWS_OUTSIDE_THE_GRID[name]
    result = _a_complete_result(tmp_path)
    planned = result["results"][1]["point"]
    problem = problem.format(planned=_point_text(planned), changed=_point_text(planned, batch_size=7))
    change(result["results"])

    assert _refused_by_the_grid(result) == _grid_refusal("grid_points", problem=problem)


def test_a_collected_cell_whose_grid_block_is_not_that_of_the_rules_is_refused_after_the_evidence_check(tmp_path):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    assert len(_validate(plan, cell, root).points) == 4

    def another_digest(result: dict) -> None:
        result["grid"]["digest"] = "0" * 64

    # The contract validator takes the block: it holds its shape, and that every rank result has the same.
    _edit_results(pod, another_digest)
    message = refusal(
        "grid",
        cell_id=cell.cell_id,
        folder=pod,
        error=_grid_refusal("grid_rerun", key="digest", found="0" * 64, expected=GRID_DIGESTS["prefill"]),
    )
    # The error is the one on which a resume fails a passed cell.
    assert _refused(lambda: _validate(plan, cell, root)) == message
    # The rows are not published either.
    assert _refused(lambda: database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)) == message

    # A result that the evidence check refuses is refused by it, as before.
    _edit_file(pod / PROVENANCE_FILENAME, lambda document: document["runtime"].update(backend_version="0.5.22"))
    assert _refused(lambda: _validate(plan, cell, root)) == _evidence(
        cell, pod, "release", rank=0, found=POD_SGLANG_VERSION, expected="0.5.22"
    )


# ---------------------------------------------------------------------------------------------------------------
# The points of the plan
# ---------------------------------------------------------------------------------------------------------------


def _coordinates(points: list[dict], phase: str) -> list[dict]:
    """The rows of a points file for ``points``."""
    keys = ["batch_size", "total_kv_read_tokens"] + (["total_prefill_tokens"] if phase == "prefill" else [])
    return [{key: point[key] for key in keys} for point in points]


def _manifest_plan(tmp_path: Path):
    """The dense plan, by the name of what the tests below hold of it: its points file holds the points of the
    FAKE run of both phases."""
    return _dense_plan(tmp_path)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_the_points_of_a_cell_are_those_of_the_plan(tmp_path, phase):
    plan, generated = _manifest_plan(tmp_path), _dense_plan(tmp_path, generated=True)
    cell = _cell(plan, phase)
    source = plan_points_source(plan)
    digest = plan.options.benchmark_points_sha256
    assert (source.source, source.sha256) == ("manifest", digest)
    assert plan_points_source(generated) == SglangPointsSource("generated")
    # The same plan under a backend outside the registry: its rank files are not held to a points source.
    assert plan_points_source(dataclasses.replace(generated, backend="vllm")) is None
    root, other_root = tmp_path / "manifest", tmp_path / "generated"
    pod = _collect(root, plan, cell)
    # The FAKE pod of the cell of the other plan measures the grid that the rules generate for its request,
    # which has more points than the file.
    generated_points = _run_points(_request(generated, cell))
    other_pod = _collect(other_root, generated, cell)
    # The request carries the text of the file with its digest, and the cell measured the points of the file.
    points = _request(plan, cell)["workload"]["points"]
    assert (points["source"], points["sha256"]) == ("manifest", digest)
    assert json.loads(points["manifest"]) == source.manifest
    assert len(_validate(plan, cell, root).points) == len(_points(phase))
    assert len(_validate(generated, cell, other_root).points) == len(generated_points) > len(_points(phase))

    def refused(folder: Path, expected_points: SglangPointsSource) -> str:
        return _refused(lambda: _validate(plan, cell, folder, expected_points=expected_points))

    # A cell of a points file under a plan that generates its grid, and the other way round.
    assert refused(root, SglangPointsSource("generated")) == _evidence(
        cell, pod, "points_source", expected="the generated grid", found_source="manifest", found_digest=digest
    )
    wanted = f"the points file with the digest {digest!r}"
    assert refused(other_root, source) == _evidence(
        cell, other_pod, "points_source", expected=wanted, found_source="generated", found_digest=None
    )
    # A points file with another digest.
    assert refused(root, dataclasses.replace(source, sha256="0" * 64)) == _evidence(
        cell,
        pod,
        "points_source",
        expected=f"the points file with the digest {'0' * 64!r}",
        found_source="manifest",
        found_digest=digest,
    )
    # A caller that knows the digest alone cannot say which points ran.
    assert refused(root, dataclasses.replace(source, manifest=None)) == _evidence(cell, pod, "points_manifest")


def test_a_cell_that_measured_other_points_than_those_of_the_points_file_is_refused(tmp_path):
    plan = _manifest_plan(tmp_path)
    cell = _cell(plan, "decode")
    points = _decode_points()
    assert (points[-1]["batch_size"], points[-1]["total_kv_read_tokens"]) == (3, 300)
    # The last point with other coordinates. The request, with the digest of the file, is the one of the cell.
    points[-1] = {**points[-1], "batch_size": 5, "total_kv_read_tokens": 500}
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell, points=points)

    assert _refused(lambda: _validate(plan, cell, root)) == _evidence(
        cell, pod, "points_coordinates", phase="decode", missing={(3, 0, 300): 1}, unexpected={(5, 0, 500): 1}
    )


def test_a_run_that_measured_once_a_coordinate_the_frozen_points_name_twice_is_refused(tmp_path):
    plan = _manifest_plan(tmp_path)
    cell = _cell(plan, "decode")
    source = plan_points_source(plan)
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    assert len(_validate(plan, cell, root).points) == len(_decode_points())
    # The frozen points of a caller with the last decode point named twice, under the digest of the file of the
    # plan: a plan of this backend refuses a file that names a coordinate twice, and the validator is handed
    # the points by its caller. The run measured each of its coordinates once.
    last = source.manifest["decode"][-1]
    assert last == {"batch_size": 3, "total_kv_read_tokens": 300}
    twice = dataclasses.replace(source, manifest={**source.manifest, "decode": [*source.manifest["decode"], last]})

    assert _refused(lambda: _validate(plan, cell, root, expected_points=twice)) == _evidence(
        cell, pod, "points_coordinates", phase="decode", missing={(3, 0, 300): 1}, unexpected={}
    )


def test_the_summary_of_a_cell_reads_from_the_plan_what_its_caller_does_not_name(tmp_path):
    plan, generated = _manifest_plan(tmp_path), _dense_plan(tmp_path, generated=True)
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)
    held = {"expected_plan_sha256": plan.sha256, "expected_attempt_id": FAKE_ATTEMPT_ID}

    def summary(**keywords) -> dict:
        return runner._runtime_collection_summary(cell, root / "raw", **held, **keywords)

    # The backend: the folder holds results of the contract, which are no collection of vLLM.
    assert summary(plan=plan)["measured_point_count"] == len(_points("prefill"))
    # The source of the points: the cell measured a points file, and the other plan generates its grid.
    assert _refused(lambda: summary(plan=generated)) == _evidence(
        cell,
        pod,
        "points_source",
        expected="the generated grid",
        found_source="manifest",
        found_digest=plan.options.benchmark_points_sha256,
    )
    # Whether the model has expert layers.
    with_experts = dataclasses.replace(plan, capability=dataclasses.replace(plan.capability, is_moe=True))
    assert _refused(lambda: summary(plan=with_experts)) == _evidence(cell, pod, "expert_layers", found=False)
    # What the caller names is taken as named.
    assert summary(plan=with_experts, is_moe=False) == summary(plan=plan)
    assert summary(plan=generated, points_source=plan_points_source(plan)) == summary(plan=plan)
    with pytest.raises(ValueError, match="Collector provenance has invalid runtime identity"):
        summary(plan=plan, backend="vllm")
    # A caller with neither a plan nor a backend validates a collection of vLLM, and so does one with the
    # plan of a backend outside the registry, which names nothing here.
    outside = dataclasses.replace(plan, backend="FAKE")
    for keywords in ({}, {"plan": outside}):
        with pytest.raises(ValueError, match="Collector provenance has invalid runtime identity"):
            summary(**keywords)
    assert summary(plan=outside, backend="sglang") == summary(plan=plan)
    # No backend at all is not the backend of the plan.
    with pytest.raises(ValueError, match="no native FPM producer is admitted for backend None"):
        summary(plan=plan, backend=None)


# ---------------------------------------------------------------------------------------------------------------
# The published rows
# ---------------------------------------------------------------------------------------------------------------

# Every column that the rows of the two cells of the dense plan share. Typed in, with the plan hash of the
# fixture as the hash of the plan.
ROW_COLUMNS = {
    "aic_database_version": "0.5.23",
    "attention_backend": "auto",
    "backend": "sglang",
    "backend_version": "0.5.23",
    "collector_attempt_id": "attempt",
    "comm_quant_mode": "half",
    "cp": 1,
    "dp": 1,
    "enable_eplb": False,
    "enable_wideep": False,
    "engram_residency": "none",
    "execution_profile": "full",
    "fmha_quant_mode": "bfloat16",
    "fmha_resolution": "checkpoint_native",
    "gemm_quant_mode": "bfloat16",
    "global_warmup_iterations": 5,
    "input_modality": "text",
    "input_text_sha256": None,
    "input_token_ids_sha256": None,
    "input_tokenizer_revision": None,
    "kv_cache_dtype": "bfloat16",
    "measurement_policy": "dynamo_native_single_sample_v1",
    "measurement_repeats": 1,
    "model_config_sha256": "",
    "model_path": "private-org/dense-model",
    "model_support_level": "bootstrap_template",
    "model_template_id": "generic:dense_gqa",
    "model_template_version": 1,
    "moe_backend": "auto",
    "moe_ep": 1,
    "moe_quant_mode": "bfloat16",
    "moe_tp": 1,
    "parallel_strategy": "single",
    "partition_policy": "balanced_v1",
    "pp": 1,
    "runtime_backend_version": "0.5.23",
    "runtime_run_id": "fake-run-1",
    "source_plan_sha256": "5" * 64,
    "system": "h200_sxm",
    "tp": 1,
    "warmup_repeats": 0,
    "weight_quantization": "bfloat16",
}
# The columns of each row that differ: the id of the cell, the regime under which its rows are published, and
# per point (batch_size, total_prefill_tokens, total_kv_read_tokens, latency_ms). The latency is the FAKE time
# of rank 0 in milliseconds. A cached prefill point (the first and the third) is published with the label of a
# prefill row, like the points without cached tokens.
ROWS = {
    "decode": (
        "fpm-ae05a39f3304ddfa",
        "real_kv",
        [(2, 0, 2048, 5.0), (2, 0, 8, 5.4), (3, 0, 300, 6.3999999999999995)],
    ),
    "prefill": (
        "fpm-2d2ff408d9a08ff7",
        "n/a",
        [(2, 256, 128, 5.0), (2, 256, 0, 5.4), (1, 48, 32, 6.3999999999999995), (4, 64, 0, 6.800000000000001)],
    ),
}


def _expected_rows(phase: str, **columns) -> list[dict]:
    cell_id, regime, points = ROWS[phase]
    names = ("batch_size", "total_prefill_tokens", "total_kv_read_tokens", "latency_ms")
    shared = {**ROW_COLUMNS, "cell_id": cell_id, "workload_kind": phase, "kv_seed_regime": regime, **columns}
    shared["runtime_grid_digest"] = GRID_DIGESTS[phase]
    return [{**shared, **dict(zip(names, point, strict=True))} for point in points]


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_the_rows_of_a_cell_column_by_column(tmp_path, phase):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, phase)
    root = tmp_path / "cell"
    _collect(root, plan, cell)

    rows = database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)

    assert rows == _expected_rows(phase)
    assert len(rows[0]) == 50


def test_the_rows_of_cached_prefill_points_under_the_template_that_wants_a_real_prefix(tmp_path):
    plan = _dense_plan(tmp_path)
    # The generic template publishes a cached prefill row only when the collection names its regime
    # "real_prefix", which the validation supplies from the state of the row.
    capability = dataclasses.replace(plan.capability, template_id=GENERIC_RUNTIME_TEMPLATE_ID)
    plan = dataclasses.replace(plan, capability=capability)
    cell = _cell(plan, "prefill")
    root = tmp_path / "cell"
    _collect(root, plan, cell)

    rows = database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)

    assert rows == _expected_rows("prefill", model_template_id="generic:native_runtime")
    assert [row["total_kv_read_tokens"] > 0 for row in rows] == [True, False, True, False]


def _a_synthetic_state(kind: str, phase: str):
    """An edit of a result of ``phase``: the state ``kind`` of its protocol is resolved as a synthetic one, and
    every row that held a real state holds the synthetic one, with the stamp the contract ties to it."""
    real, synthetic = contract.REAL_STATE_STAMPS[phase], contract.SYNTHETIC_STATE_STAMPS[phase]

    def edit(result: dict) -> None:
        for row in result["results"]:
            reasons = row["point"]["sample_reasons"]
            if real in reasons:
                row["state"] = contract.STATE_SYNTHETIC
                row["point"]["sample_reasons"] = [synthetic if reason == real else reason for reason in reasons]
        result["protocol"]["state"][kind]["resolved"] = contract.STATE_SYNTHETIC

    return edit


def test_files_that_state_a_synthetic_state_give_the_regime_of_a_state_no_engine_computed(tmp_path):
    plan = _dense_plan(tmp_path)
    decode, prefill = _cell(plan, "decode"), _cell(plan, "prefill")

    # A decode cell whose contexts were not computed by the engine.
    pod = _collect(tmp_path / "decode", plan, decode)
    _edit_results(pod, _a_synthetic_state("decode_context", "decode"))
    collection = _validate(plan, decode, tmp_path / "decode")
    assert [measurement.kv_seed_regime for measurement in collection.points] == ["fake_fallback"] * len(
        _decode_points()
    )

    # A prefill cell whose cached prefixes were not: the points without cached tokens have no state.
    pod = _collect(tmp_path / "prefill", plan, prefill)
    _edit_results(pod, _a_synthetic_state("prefill_prefix", "prefill"))
    collection = _validate(plan, prefill, tmp_path / "prefill")
    assert [measurement.kv_seed_regime for measurement in collection.points] == [
        "fake_prefix",
        "not_applicable",
        "fake_prefix",
        "not_applicable",
    ]
    # The generic template publishes a cached prefill row of a real prefix only, and refuses these.
    capability = dataclasses.replace(plan.capability, template_id=GENERIC_RUNTIME_TEMPLATE_ID)
    generic = dataclasses.replace(plan, capability=capability)
    with pytest.raises(ValueError) as refused:
        database.aggregate_cell(generic, prefill, tmp_path / "prefill", expected_attempt_id=FAKE_ATTEMPT_ID)
    assert str(refused.value) == "cached prefill for this cache layout requires real_prefix seeding, got fake_prefix"


def test_the_rows_carry_what_the_backend_says_of_its_measurement_and_no_time_but_the_wall_time(tmp_path, monkeypatch):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, "decode")
    root = tmp_path / "cell"
    _collect(root, plan, cell)
    handed_over = []

    def another_policy(_backend, collection):
        handed_over.append(collection)
        return PublishedMeasurement("wall_time", "FAKE-policy", 2, 9)

    monkeypatch.setattr(SglangBackend, "published_measurement", another_policy)
    rows = database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)

    assert {(row["measurement_policy"], row["warmup_repeats"], row["measurement_repeats"]) for row in rows} == {
        ("FAKE-policy", 2, 9)
    }
    # The backend is handed the validated collection of the cell.
    (collection,) = handed_over
    assert isinstance(collection, NativeCollection)
    assert [measurement.point for measurement in collection.points] == _decode_points()

    # A collection holds the wall time of each rank and no other time, so no other time can be published.
    def another_time(_backend, _collection):
        return PublishedMeasurement("gpu_time", "FAKE-policy", 0, 1)

    monkeypatch.setattr(SglangBackend, "published_measurement", another_time)
    with pytest.raises(ValueError) as refused:
        database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)
    assert str(refused.value) == (
        f"{cell.cell_id}: backend 'sglang' publishes the time 'gpu_time' of a point, and a collection holds the "
        "wall time of each rank only"
    )


def _onto_the_gpu_clock(result: dict) -> None:
    """Change a rank result, or the merged one, of a run on the clock of the host into what a run on the clock
    of a GPU writes: the request leaves the clock to the run, the run names the time of the GPU, and every
    sample and every step record carries one. The FAKE time of the GPU is a quarter of the wall time, so a
    reader that takes the other time shows."""
    result["request"]["measurement"]["clock"] = "auto"
    result["protocol"]["timing"] = {
        "metric": "gpu_time",
        "clock": "gpu",
        "requested": "auto",
        "status": "complete",
        "reason": None,
    }
    for row in result["results"]:
        for fpm in row["fpms"]:
            for sample in fpm["samples"]:
                sample["gpu_time"] = sample["wall_time"] / 4
            kept = [fpm["samples"][index]["gpu_time"] for index in fpm["estimate"]["sample_indices"]]
            fpm["gpu_time"] = contract.estimate_value(fpm["estimate"]["method"], kept)
            fpm["estimate"]["spread"] = contract.estimate_spread(kept, fpm["gpu_time"])


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_a_collection_holds_the_time_its_results_name_and_carries_the_name(tmp_path, monkeypatch, phase):
    plan = _dense_plan(tmp_path)
    cell = _cell(plan, phase)
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)

    collection = _validate(plan, cell, root)
    assert collection.measurement_metric == "wall_time"
    on_the_host = [measurement.rank_wall_times for measurement in collection.points]

    # SGLang's evidence check takes no time but the wall time, and its capability table no clock but the
    # host's. A backend that takes the clock of a GPU is stood in for by leaving that check out, and with it
    # the echo of the request, which the host holds: the request of an SGLang cell names the clock of the host.
    _edit_results(pod, _onto_the_gpu_clock)
    monkeypatch.setattr(SglangBackend, "validate_evidence", lambda _backend, _evidence, _cell: None)
    monkeypatch.setattr(selfbench_host, "hold_evidence", lambda _evidence, _cell: None)
    collection = _validate(plan, cell, root)
    assert collection.measurement_metric == "gpu_time"
    result = json.loads((pod / "benchmark.json").read_text())
    by_id = {row["point"]["benchmark_id"]: row["fpms"][0] for row in result["results"]}
    assert [measurement.rank_wall_times for measurement in collection.points] == [
        ((0, by_id[measurement.point["benchmark_id"]]["gpu_time"]),) for measurement in collection.points
    ]
    assert [measurement.rank_wall_times for measurement in collection.points] != on_the_host

    # The rows of a publication hold the wall time, so such a cell is not published as if its times were.
    with pytest.raises(ValueError) as refused:
        database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)
    assert str(refused.value) == (
        f"{cell.cell_id}: the results of the cell name the time 'gpu_time', and backend 'sglang' publishes the "
        "time 'wall_time' of a point"
    )


def test_the_sidecar_of_a_publication_states_what_the_backend_returns_and_asks_no_backend(tmp_path, monkeypatch):
    plan = _dense_plan(tmp_path)
    rows = []
    for cell in plan.cells:
        root = tmp_path / cell.cell_id
        _collect(root, plan, cell)
        rows += database.aggregate_cell(plan, cell, root, expected_attempt_id=FAKE_ATTEMPT_ID)
    published = BACKEND.published_measurement(_validate(plan, plan.cells[0], tmp_path / plan.cells[0].cell_id))
    assert tuple(published) == ("wall_time", "dynamo_native_single_sample_v1", 0, 1)

    def asked(*_arguments):
        raise AssertionError("the publication asked the backend how its rows are measured")

    monkeypatch.setattr(SglangBackend, "published_measurement", asked)
    parquet, metadata, _skipped = database.write_formal_database(plan, rows, systems_root=tmp_path / "systems")
    database.validate_formal_database_commit(parquet, metadata, plan)

    # The sidecar states the policy and the repeats of rows without a power window and without a median
    # itself. They are what the backend returns, so the rows and the sidecar of an SGLang table agree.
    sidecar = json.loads(metadata.read_text())
    assert (sidecar["measurement_policy"], sidecar["warmup_repeats"], sidecar["measurement_repeats"]) == tuple(
        published
    )[1:]
    assert sidecar["row_count"] == len(_points("prefill")) + len(_points("decode"))


# ---------------------------------------------------------------------------------------------------------------
# The cell loop: a private delivery folder, and the resume of a passed cell
# ---------------------------------------------------------------------------------------------------------------


def _campaign(
    monkeypatch,
    tmp_path: Path,
    plan,
    overrides: dict,
    *,
    resume: bool = False,
    results: bool = True,
    smoke: bool = False,
    retry_failed: bool = False,
    publish: bool = False,
    run=None,
):
    """Run the cells of ``plan`` through the cell loop of the runner on a cluster double, or resume the campaign.

    A cell is rendered by the real render and its files are read by the real validation. The double stands
    for the pod of either executor: it records the installed release that the plan names in the provenance
    file, and leaves the result files of a complete FAKE run of the request that was staged for it in the
    folder a runner collects a pod into, ``raw/<pod>`` of its output folder. That is the folder of the cell
    unless the cell loop names another, as it does for the Slurm runner of a private delivery. Without
    ``results`` the pod leaves a dataset under a name of the pattern of the result files and no result.

    ``smoke`` runs the smoke of the plan, ``retry_failed`` starts the failed cells of a resumed campaign again,
    and ``publish`` publishes the rows of the campaign under ``tmp_path``. ``run`` stands for the run of a pod:
    it is handed the pod, leaves what it likes in its folder and returns the rank results of its run. Returns
    the errors of the run, the cells of the checkpoint and the pods.
    """
    cells = {cell.cell_id: cell for cell in plan.cells}
    pods = []

    class FakeCluster:
        def __init__(self, manifest, cell_dir, **_settings):
            self.cell = cells[cell_dir.name]
            self.cell_dir = cell_dir
            self.rendered_into = manifest.parent
            # The folder a runner collects its pods into, which the cell loop may replace.
            self.output_dir = cell_dir
            self.request = None
            self.staged_from = {}
            self.collected_into = None
            pods.append(self)

        @property
        def pod(self) -> Path:
            return self.output_dir / "raw" / POD

        def apply(self):
            pass

        def cleanup(self):
            pass

        def wait_ready(self, _expected_nodes):
            return [POD]

        def stage(self, _pods, files):
            (staged,) = [path for path in files if path.name == REQUEST_FILENAME]
            self.request = json.loads(staged.read_text())
            # The bytes of every file of the folder the pod is staged from, which a private delivery removes
            # with the attempt.
            self.staged_from = {
                str(path.relative_to(self.rendered_into)): path.read_bytes()
                for path in sorted(self.rendered_into.rglob("*"))
                if path.is_file()
            }

        def prepare_attempt(self, _pods, **keywords):
            self.pod.mkdir(parents=True, exist_ok=True)
            provenance = {
                "schema_name": "aic_fpm_collector_provenance",
                "schema_version": 1,
                "cell_id": keywords["cell_id"],
                "plan_sha256": keywords["plan_sha256"],
                "attempt_id": keywords["attempt_id"],
                "backend_version": keywords["expected_backend_version"],
                "runtime": {"backend": keywords["backend"], "backend_version": keywords["runtime_backend_version"]},
            }
            (self.pod / PROVENANCE_FILENAME).write_text(json.dumps(provenance))

        def _exec(self, _pod, command, *, timeout):
            # The receipt of the points file of a plan with one: the collector has the pod write it beside its
            # results before and after the run, once the staged file has the digest of the plan.
            receipt, target = command[3], command[5]
            (self.pod / Path(target).name).write_text(json.dumps(json.loads(receipt), sort_keys=True))

        def execute(self, _pods, *, timeout_seconds):
            if not results:
                (self.pod / "benchmark_x.json").write_text(json.dumps([{"FAKE": "a conversation of a dataset"}]))
                return
            phase = self.cell.workload_kind
            if run is not None:
                payloads = run(self)
            else:
                payloads = _rank_artifacts(
                    phase, _run_points(self.request), dp=self.cell.topology.dp, request=self.request
                )
            artifact.write_artifacts(str(self.pod / "benchmark.json"), payloads)

        def collect(self, _pods, *, require_benchmark=True):
            # The cell loop asks for the result files of a registry backend itself, by their names.
            assert require_benchmark is False
            self.collected_into = self.pod

    monkeypatch.setattr(runner, "KubernetesCellRunner", FakeCluster)
    monkeypatch.setattr(slurm, "SlurmCellRunner", FakeCluster)
    errors = runner.run_collection(
        plan,
        generator_overrides=overrides,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        artifact_root=str(tmp_path / "artifacts"),
        resume=resume,
        retry_failed=retry_failed,
        smoke=smoke,
        publish_database=publish,
        database_root=str(tmp_path / "systems"),
    )
    checkpoint = "fpm_forward_smoke.json" if smoke else "fpm_forward.json"
    records = json.loads((tmp_path / "checkpoints" / checkpoint).read_text())["cells"]
    return errors, records, pods


def _cell_folder(tmp_path: Path, plan, cell) -> Path:
    return tmp_path / "artifacts" / plan.sha256[:16] / "cells" / cell.cell_id


def _files_that_hold(folder: Path, value: str) -> list[str]:
    """The files under ``folder`` whose bytes hold ``value``, by their paths under it."""
    return [
        str(path.relative_to(folder))
        for path in sorted(folder.rglob("*"))
        if path.is_file() and value.encode() in path.read_bytes()
    ]


def _assert_staged_without_the_private_value(pod, secret: str) -> None:
    """Hold what a private delivery leaves of ``pod``: the folder the pod was staged from held the seven files
    of a render with the bytes that the folder of the cell keeps, ``secret`` stood in none of them, and it was
    handed to the runner for the environment of the pod."""
    assert sorted(pod.staged_from) == [
        "collector-runtime-env.sh",
        "fpm_env.sh",
        "generator-request.json",
        "k8s_deploy.yaml",
        LAUNCH_FILENAME,
        REQUEST_FILENAME,
        "run.sh",
    ]
    for name, data in pod.staged_from.items():
        assert (pod.cell_dir / name).read_bytes() == data
        assert secret.encode() not in data
    assert pod._worker_environment == {"SGLANG_PRIVATE_SETTING": secret}


def _forget(tmp_path: Path, *keys: str) -> None:
    """Take ``keys`` out of the record of every cell of the checkpoint."""
    path = tmp_path / "checkpoints" / "fpm_forward.json"
    checkpoint = json.loads(path.read_text())
    for record in checkpoint["cells"].values():
        for key in keys:
            del record[key]
    path.write_text(json.dumps(checkpoint))


def _read_from_the_files(cell, request: dict | None = None) -> dict:
    """What the record of a passed cell holds of its result files: the number of its points, and the timing of
    its ranks. The points are those of the FAKE run of ``request``, and without one those of the points file
    of the plans here."""
    points = _points(cell.workload_kind) if request is None else _run_points(request)
    measured = _measured_seconds(points)
    return {
        "measured_point_count": len(points),
        "runtime_rank_count": 1,
        "benchmark_elapsed_seconds": _elapsed_seconds(measured),
        "measured_iteration_seconds": measured,
    }


def test_a_cell_is_validated_from_its_own_folder_after_the_private_delivery_folder_is_gone(tmp_path, monkeypatch):
    secret = "synthetic-private-setting"
    environment = [{"name": "SGLANG_PRIVATE_SETTING", "value": secret}]
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": environment}}
    plan = build_collection_plan(
        **_plan_inputs(tmp_path, options=_campaign_options(tmp_path), generator_overrides=overrides)
    )

    errors, records, pods = _campaign(monkeypatch, tmp_path, plan, overrides)

    assert errors == []
    assert [pod.cell for pod in pods] == list(plan.cells)
    for pod in pods:
        # The pod was staged from a folder of its own, which is removed with the attempt. The folder of the
        # cell keeps the request file and the record of the launch, with the bytes that were staged.
        assert pod.rendered_into != pod.cell_dir and not pod.rendered_into.exists()
        assert pod.cell_dir == _cell_folder(tmp_path, plan, pod.cell)
        assert json.loads((pod.cell_dir / REQUEST_FILENAME).read_text()) == pod.request
        assert (pod.cell_dir / LAUNCH_FILENAME).is_file()
        record = records[pod.cell.cell_id]
        assert record["status"] == "passed"
        assert {key: record[key] for key in _read_from_the_files(pod.cell)} == _read_from_the_files(pod.cell)
        _assert_staged_without_the_private_value(pod, secret)
    # The private value stands in no file of the campaign either.
    assert _files_that_hold(tmp_path / "artifacts", secret) == []
    assert _files_that_hold(tmp_path / "checkpoints", secret) == []

    # A resume validates the files of a passed cell again and reads its record from them, and the publication
    # validates them once more. Neither starts a pod.
    _forget(tmp_path, *_read_from_the_files(plan.cells[0]))
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True)
    assert (errors, started) == ([], [])
    for cell in plan.cells:
        record = records[cell.cell_id]
        assert record["status"] == "passed"
        assert {key: record[key] for key in _read_from_the_files(cell)} == _read_from_the_files(cell)
        rows = database.aggregate_cell(
            plan, cell, _cell_folder(tmp_path, plan, cell), expected_attempt_id=records[cell.cell_id]["attempt_id"]
        )
        assert len(rows) == len(_points(cell.workload_kind))


def test_the_retained_folder_of_a_private_delivery_is_rendered_without_the_variable_of_the_caller(
    tmp_path, monkeypatch
):
    secret = "synthetic-private-setting"
    # The entry as the archive of the deployment inputs holds it: the name of a variable of the caller and the
    # digest of its value.
    reference = {
        "name": "SGLANG_PRIVATE_SETTING",
        "value_from_env": "SGLANG_PRIVATE_SETTING",
        "value_sha256": hashlib.sha256(secret.encode()).hexdigest(),
    }
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": [reference]}}
    monkeypatch.setenv("SGLANG_PRIVATE_SETTING", secret)
    plan = build_collection_plan(
        **_plan_inputs(tmp_path, options=_campaign_options(tmp_path), generator_overrides=overrides)
    )

    # The cell loop reads the private values of the campaign and of each cell from the environment of the
    # caller (runner.py ``private_values``). The variable is set for those reads and for nothing else.
    read_private_values = runner.private_values

    def with_the_variable(*arguments, **keywords):
        monkeypatch.setenv("SGLANG_PRIVATE_SETTING", secret)
        try:
            return read_private_values(*arguments, **keywords)
        finally:
            monkeypatch.delenv("SGLANG_PRIVATE_SETTING")

    monkeypatch.setattr(runner, "private_values", with_the_variable)

    errors, records, pods = _campaign(monkeypatch, tmp_path, plan, overrides)

    # The folder of the cell is rendered from the archived form of the deployment inputs, which needs no
    # value of the caller, and the folder of the delivery with the values that were read.
    assert errors == []
    assert [pod.cell for pod in pods] == list(plan.cells)
    for pod in pods:
        assert records[pod.cell.cell_id]["status"] == "passed"
        _assert_staged_without_the_private_value(pod, secret)
    assert _files_that_hold(tmp_path / "artifacts", secret) == []


def test_a_slurm_cell_of_a_private_delivery_is_asked_for_its_results_in_the_folder_of_the_delivery(
    tmp_path, monkeypatch
):
    secret = "synthetic-private-setting"
    environment = [{"name": "SGLANG_PRIVATE_SETTING", "value": secret}]
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": environment}}
    options = _campaign_options(tmp_path, fpm_executor="slurm", fpm_slurm_container_image="example/sglang:test")
    plan = build_collection_plan(**_plan_inputs(tmp_path, options=options, generator_overrides=overrides))
    # The Slurm runner of a private delivery works in a folder of the private root of the operator, which lies
    # outside the campaign and is the operator's alone.
    private_root = tmp_path / "private-root"
    private_root.mkdir(mode=0o700)
    monkeypatch.setenv("AISIMULATE_PRIVATE_DELIVERY_ROOT", str(private_root))

    errors, records, pods = _campaign(monkeypatch, tmp_path, plan, overrides)

    assert errors == []
    assert [pod.cell for pod in pods] == list(plan.cells)
    for pod in pods:
        # The runner collected the pod into a folder of the delivery, where the cell loop asked for the result
        # files of the cell. The delivery is gone, and the folder of the cell holds what was collected.
        assert pod.collected_into == pod.rendered_into / "diagnostics" / "raw" / POD
        assert private_root in pod.rendered_into.parents and not pod.rendered_into.exists()
        assert pod.cell_dir == _cell_folder(tmp_path, plan, pod.cell)
        # The plan has a points file, so the pod left the receipt of the file beside its results.
        assert sorted(path.name for path in (pod.cell_dir / "raw" / POD).iterdir()) == sorted(
            ["benchmark.json", "benchmark_merged.json", PROVENANCE_FILENAME, runner.POINTS_RECEIPT_FILENAME]
        )
        record = records[pod.cell.cell_id]
        assert record["status"] == "passed"
        assert {key: record[key] for key in _read_from_the_files(pod.cell)} == _read_from_the_files(pod.cell)
        _assert_staged_without_the_private_value(pod, secret)
    assert list(private_root.iterdir()) == []
    assert _files_that_hold(tmp_path / "artifacts", secret) == []
    assert _files_that_hold(tmp_path / "checkpoints", secret) == []

    # A resume reads the files of the passed cells from their own folders and starts no pod.
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True)
    assert (errors, started) == ([], [])
    assert {record["status"] for record in records.values()} == {"passed"}


def test_a_smoke_run_gives_the_pod_and_the_record_of_a_cell_the_caps_of_a_smoke(tmp_path, monkeypatch):
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE}}
    plan = build_collection_plan(
        **_plan_inputs(tmp_path, options=_options(fpm_max_gpus=1), generator_overrides=overrides)
    )
    prefill, _decode = plan.cells
    # The caps that a smoke puts on the grid of a cell, by its phase. A collection puts others on the same cells.
    of_a_smoke = {
        "prefill": {"prefill_batch_size_samples": 1, "prefill_new_token_samples": 2, "prefill_cached_token_samples": 2},
        "decode": {"decode_batch_size_samples": 2, "decode_context_token_samples": 2},
    }
    for cell in plan.cells:
        caps = _request(plan, cell)["workload"]["points"]["caps"]
        assert not [key for key, value in of_a_smoke[cell.workload_kind].items() if caps[key] == value]
    recorded = {"prefill_max_new_token_samples": 2, "prefill_max_kv_read_token_samples": 2}

    errors, records, pods = _campaign(monkeypatch, tmp_path, plan, overrides, smoke=True)

    # The smoke of this plan runs both of its cells. The request that was staged for each holds the caps of a
    # smoke, and the record of the prefill cell names the two of its token axes.
    assert errors == []
    assert [pod.cell for pod in pods] == list(plan.cells)
    for pod in pods:
        caps = pod.request["workload"]["points"]["caps"]
        expected = of_a_smoke[pod.cell.workload_kind]
        assert {key: caps[key] for key in expected} == expected
    assert {key: records[prefill.cell_id][key] for key in recorded} == recorded

    # A resume of the smoke reads the record of a passed cell from the request values of a smoke again.
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, smoke=True, resume=True)
    assert (errors, started) == ([], [])
    assert {key: records[prefill.cell_id][key] for key in recorded} == recorded


def test_a_cell_whose_pod_left_no_result_file_fails_by_the_names_of_its_request(tmp_path, monkeypatch):
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE}}
    plan = build_collection_plan(
        **_plan_inputs(tmp_path, options=_options(fpm_max_gpus=1), generator_overrides=overrides)
    )

    errors, records, pods = _campaign(monkeypatch, tmp_path, plan, overrides, results=False)

    # The pattern of both runners takes the dataset of the pod for a result. The cell loop asks for the rank
    # file that the request names, in the folder the pod was collected into.
    assert fnmatch.fnmatch("benchmark_x.json", runner.FPM_BENCHMARK_RESULT_GLOB)
    assert [pod.cell for pod in pods] == list(plan.cells)
    for pod, error in zip(pods, errors, strict=True):
        missing = refusal(
            "no_collected_result",
            cell_id=pod.cell.cell_id,
            names=["benchmark.json"],
            pods=[POD],
            raw_root=pod.cell_dir / "raw",
        )
        assert (error["cell_id"], error["error_type"], error["error_message"]) == (
            pod.cell.cell_id,
            "RuntimeError",
            missing,
        )
        record = records[pod.cell.cell_id]
        assert (record["status"], record["error_type"], record["error"]) == ("failed", "RuntimeError", missing)


def test_a_resume_keeps_a_passed_cell_whose_files_it_cannot_read_and_fails_one_whose_files_contradict_it(
    tmp_path, monkeypatch, caplog
):
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE}}
    plan = build_collection_plan(
        **_plan_inputs(tmp_path, options=_campaign_options(tmp_path), generator_overrides=overrides)
    )
    prefill, decode = plan.cells
    errors, passed, _pods = _campaign(monkeypatch, tmp_path, plan, overrides)
    assert errors == [] and {record["status"] for record in passed.values()} == {"passed"}

    # The prefill cell: its rank file is replaced by one of an earlier shape, as a campaign holds it whose
    # cells an earlier collector ran. The decode cell: its provenance file names another installed release
    # than the results of the run.
    earlier = _cell_folder(tmp_path, plan, prefill) / "raw" / POD / "benchmark.json"
    earlier.write_text(json.dumps(_native_payload(phase="prefill", rank=0, dp=1)))
    decode_pod = _cell_folder(tmp_path, plan, decode) / "raw" / POD
    _edit_file(decode_pod / PROVENANCE_FILENAME, lambda document: document["runtime"].update(backend_version="0.5.22"))
    _forget(tmp_path, "measured_point_count")
    without_the_count = {cell_id: dict(record) for cell_id, record in passed.items()}
    for record in without_the_count.values():
        del record["measured_point_count"]

    with caplog.at_level(logging.WARNING, logger=runner.logger.name):
        errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True)

    # The resume starts no pod, and it reports a campaign with a cell that is not passed.
    assert started == []
    assert [(error["error_type"], error["classification"]) for error in errors] == [
        ("IncompleteCampaign", "campaign_incomplete")
    ]
    # A file of an earlier shape is not read: the cell stays passed with the record it had, and the resume
    # says why the record was not read again.
    assert records[prefill.cell_id] == without_the_count[prefill.cell_id]
    shape = refusal(
        "earlier_shape",
        path=earlier,
        schema=None,
        version=2,
        expected_schema="aisim.selfbench.result",
        expected_version=4,
    )
    assert f"Skipping metadata refresh for passed FPM cell {prefill.cell_id}: {shape}" in caplog.messages
    # Files that contradict the cell fail it, so that it is collected again before anything is published.
    release = _evidence(decode, decode_pod, "release", rank=0, found="0.5.23", expected="0.5.22")
    assert records[decode.cell_id] == {
        **without_the_count[decode.cell_id],
        "status": "failed",
        "error_type": "_InvalidGlmMeasurement",
        "error": release,
    }


def test_a_passed_cell_without_its_merged_file_stays_passed_is_not_published_and_is_not_started_again(
    tmp_path, monkeypatch, caplog
):
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE}}
    plan = build_collection_plan(
        **_plan_inputs(tmp_path, options=_campaign_options(tmp_path), generator_overrides=overrides)
    )
    prefill, _decode = plan.cells
    errors, passed, _pods = _campaign(monkeypatch, tmp_path, plan, overrides)
    assert errors == [] and {record["status"] for record in passed.values()} == {"passed"}
    merged = _cell_folder(tmp_path, plan, prefill) / "raw" / POD / "benchmark_merged.json"
    merged.unlink()
    missing = refusal("missing_merged", path=merged)

    # A resume leaves the cell passed with the record it had, and says why the record was not read again.
    with caplog.at_level(logging.WARNING, logger=runner.logger.name):
        errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True)
    assert (errors, records, started) == ([], passed, [])
    assert f"Skipping metadata refresh for passed FPM cell {prefill.cell_id}: {missing}" in caplog.messages

    # The retry of failed cells starts a failed cell again, and this cell is passed.
    errors, records, started = _campaign(monkeypatch, tmp_path, plan, overrides, resume=True, retry_failed=True)
    assert (errors, records, started) == ([], passed, [])

    # The publication reads the files of every passed cell again and refuses the campaign for the missing
    # file, with and without the retry of failed cells.
    not_published = {
        "module": "fpm_forward.database",
        "error_type": "ValueError",
        "error_message": missing,
        "classification": "formal_database_failed",
    }
    for retry_failed in (False, True):
        errors, records, started = _campaign(
            monkeypatch, tmp_path, plan, overrides, resume=True, publish=True, retry_failed=retry_failed
        )
        assert (errors, records, started) == ([not_published], passed, [])
