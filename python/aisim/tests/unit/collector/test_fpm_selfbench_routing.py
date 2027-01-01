# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every place of the collector that chooses the path of a plan, asked for one name with two producers.

A STUB backend is registered under ``vllm``, so the name stands on both sides of the registry
(selfbench_registry.py). Two plans of one configuration then differ in who produces their points alone: the
contract plan has the point source of AISim's own launcher, and the Dynamo plan that of Dynamo's vLLM worker.
Every lookup is asked with both. The contract plan must reach the stub, and the Dynamo plan must take the path
that it takes without a stub.

No engine, no pod and no cluster is involved, and no value here is measured.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from collector.fpm_forward import (
    cli,
    database,
    planner,
    readiness,
    repeatability,
    runner,
    selfbench_host,
    selfbench_registry,
)
from collector.fpm_forward.capabilities import resolve_model_capability
from collector.fpm_forward.config import (
    POINT_SOURCE_AISIM_VLLM,
    POINT_SOURCE_DYNAMO,
    POINT_SOURCES,
    TEXT_PREFILL_CONTENT,
    FPMCollectionOptions,
)
from collector.fpm_forward.native_artifact import (
    NativeCollection,
    NativePointMeasurement,
    SglangPointsSource,
    plan_points_source,
    validate_native_collection,
)
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime_memory import cell_from_dict, resolve_runtime_resources, saved_plan_identity
from collector.fpm_forward.selfbench_api import READER_READINESS, PointGeneration, PublishedMeasurement
from collector.fpm_forward.selfbench_registry import (
    BACKENDS,
    CONTRACT_POINT_SOURCES,
    OUTSIDE_THE_CONTRACT,
    cell_backend,
    plan_backend,
    producer_backend,
    saved_plan_backend,
    selfbench_backend,
    selfbench_backend_names,
)

from .test_fpm_sglang_host import MOE_CONFIG, MOE_MODEL, SYSTEM, _config
from .test_fpm_sglang_host import _plan_inputs as _sglang_plan_inputs

pytestmark = pytest.mark.unit

AISIM_ROOT = Path(__file__).resolve().parents[3]
VLLM_VERSION = "0.35.0"
DEPLOYMENT = {"K8sConfig": {"k8s_image": "example.invalid/vllm:test"}}
# --fpm-vllm-producer: AISim's own launcher produces the points, or Dynamo's worker. Every plan here names one.
AISIM_PRODUCER = {"fpm_vllm_producer": "aisim"}
DYNAMO_PRODUCER = {"fpm_vllm_producer": "dynamo"}
WORDS = PointGeneration("stub.owner", "stub_admission", "stub_precondition")
DYNAMO_OWNER = "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"


class _Asked(Exception):
    """The member of the stub that was asked."""


class _Stub:
    """A backend named ``vllm`` that takes every plan. A member that only a collected or a launched cell asks
    raises ``_Asked`` with its name, so a test sees that the lookup before it chose the stub."""

    name = "vllm"
    distribution = "vllm"
    rules = SimpleNamespace(backend="vllm")
    point_generation = WORDS
    power_by_default = False
    power_measurement_policy = None
    eager_marker = "config.engine_args.enforce_eager"
    moe_pure_tp = True

    def __init__(self) -> None:
        self.planned: list[str] = []

    def check_plan_inputs(self, **_inputs) -> None:
        self.planned.append("check_plan_inputs")

    def check_plan(self, **_facts) -> None:
        self.planned.append("check_plan")

    def check_plan_entries(self, _entries, **_facts) -> tuple[str, ...]:
        self.planned.append("check_plan_entries")
        return ()

    def check_campaign_reader(self, reader: str) -> None:
        self.planned.append(f"check_campaign_reader {reader}")

    def __getattr__(self, member: str):
        if member.startswith("_"):
            raise AttributeError(member)

        def asked(*_arguments, **_keywords):
            raise _Asked(member)

        return asked


class _Plans(NamedTuple):
    stub: _Stub
    contract: planner.FPMCollectionPlan
    dynamo: planner.FPMCollectionPlan


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout, without a memory estimate and without a retired name in the environment."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)
    for name in contract.RETIRED_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def stub(monkeypatch) -> _Stub:
    """The stub, registered under ``vllm`` for one test."""
    backend = _Stub()
    monkeypatch.setitem(BACKENDS, "vllm", backend)
    return backend


def _options(**arguments) -> FPMCollectionOptions:
    values = {
        "backend": "vllm",
        "fpm_max_gpus": 1,
        "fpm_measure_power": False,
        "fpm_prefill_cudagraph_policy": "runtime",
        **arguments,
    }
    return FPMCollectionOptions.from_args(argparse.Namespace(**values))


def _build(tmp_path: Path, options: FPMCollectionOptions, **overrides):
    inputs = {
        "backend": "vllm",
        "options": options,
        "collector_config": {"runtime_backend_version": VLLM_VERSION, "aic_database_version": VLLM_VERSION},
        "generator_overrides": DEPLOYMENT,
    }
    return build_collection_plan(**_sglang_plan_inputs(tmp_path, **{**inputs, **overrides}))


@pytest.fixture
def plans(tmp_path, stub) -> _Plans:
    """The two plans of one configuration: a dense model on one GPU."""
    dynamo = _build(tmp_path, _options(**DYNAMO_PRODUCER))
    assert stub.planned == []
    of_the_contract = _build(tmp_path, _options(**AISIM_PRODUCER))
    assert stub.planned == ["check_plan_inputs", "check_plan", "check_plan_entries"]
    stub.planned.clear()
    return _Plans(stub, of_the_contract, dynamo)


def _saved(folder: Path, plan) -> Path:
    """``plan`` as the campaign folder that a run leaves, without a collected cell."""
    folder.mkdir()
    (folder / "collection-plan.json").write_text(json.dumps(plan.to_dict()))
    checkpoint = {"schema": runner.CHECKPOINT_SCHEMA, "plan_sha256": plan.sha256, "cells": {}}
    (folder / "fpm_forward.json").write_text(json.dumps(checkpoint))
    return folder


# ---------------------------------------------------------------------------------------------------------------
# The functions of the registry
# ---------------------------------------------------------------------------------------------------------------


def test_vllm_has_a_producer_on_either_side_of_the_contract():
    backend = BACKENDS["vllm"]
    assert (backend.name, list(BACKENDS)) == ("vllm", ["sglang", "vllm"])
    assert OUTSIDE_THE_CONTRACT == ("vllm",)
    assert CONTRACT_POINT_SOURCES == {"vllm": "aisim_vllm_self_benchmark"}
    assert producer_backend("vllm", POINT_SOURCE_AISIM_VLLM) is backend
    for point_source in (None, POINT_SOURCE_DYNAMO):
        assert producer_backend("vllm", point_source) is None


@pytest.mark.parametrize("point_source", [None, *POINT_SOURCES, "another", 7, ["a list"]])
def test_the_point_source_decides_for_a_name_with_two_producers_alone(stub, point_source):
    of_the_contract = point_source == POINT_SOURCE_AISIM_VLLM
    assert producer_backend("vllm", point_source) is (stub if of_the_contract else None)
    # A name with one producer is not asked for its point source.
    assert producer_backend("sglang", point_source) is BACKENDS["sglang"]
    for name in ("trtllm", "another", "", None, 7, ["vllm"]):
        assert producer_backend(name, point_source) is None


def test_the_name_alone_never_gives_the_backend_of_a_name_with_two_producers(stub):
    assert selfbench_backend("vllm") is None
    assert selfbench_backend("sglang") is BACKENDS["sglang"]
    assert selfbench_backend_names() == ("sglang", "vllm")


def test_a_name_outside_the_contract_needs_an_entry_to_have_a_producer_inside_it(monkeypatch, stub):
    monkeypatch.setattr(selfbench_registry, "CONTRACT_POINT_SOURCES", {})
    for point_source in (None, *POINT_SOURCES):
        assert producer_backend("vllm", point_source) is None


def test_a_name_that_is_inside_the_contract_alone_needs_no_point_source(monkeypatch, stub):
    monkeypatch.setattr(selfbench_registry, "OUTSIDE_THE_CONTRACT", ())
    assert selfbench_backend("vllm") is producer_backend("vllm", POINT_SOURCE_DYNAMO) is stub


def test_a_plan_a_cell_and_a_saved_plan_give_the_backend_of_their_producer(plans):
    for plan, expected in ((plans.contract, plans.stub), (plans.dynamo, None)):
        saved = json.loads(json.dumps(plan.to_dict()))
        assert plan_backend(plan) is expected
        assert saved_plan_backend(saved) is expected
        assert [cell_backend("vllm", cell) for cell in plan.cells] == [expected] * 2
        # The identity that is read back of a saved plan keeps no producer among its options.
        identity = saved_plan_identity(saved)
        assert not hasattr(identity.options, "point_source")
        assert plan_backend(identity) is expected


def test_a_stand_in_that_names_no_point_source_is_a_plan_outside_the_contract(stub):
    for stand_in in (
        SimpleNamespace(backend="vllm"),
        SimpleNamespace(backend="vllm", options=SimpleNamespace(), cells=()),
        SimpleNamespace(backend="vllm", cells=[SimpleNamespace()]),
        SimpleNamespace(),
        None,
    ):
        assert plan_backend(stand_in) is None
    assert plan_backend(SimpleNamespace(backend="sglang")) is BACKENDS["sglang"]
    assert cell_backend("vllm", SimpleNamespace()) is None
    for document in (None, [], "vllm", {}, {"backend": "vllm"}, {"backend": "vllm", "options": None}):
        assert saved_plan_backend(document) is None
    assert saved_plan_backend({"backend": "sglang"}) is BACKENDS["sglang"]


# ---------------------------------------------------------------------------------------------------------------
# The identity of a cell and of a plan
# ---------------------------------------------------------------------------------------------------------------


def test_the_two_producers_of_one_configuration_share_no_cell_and_no_plan(plans):
    assert plans.contract.sha256 != plans.dynamo.sha256
    assert len(plans.contract.cells) == len(plans.dynamo.cells) == 2
    for own, other in zip(plans.contract.cells, plans.dynamo.cells, strict=True):
        assert (own.point_source, other.point_source) == (POINT_SOURCE_AISIM_VLLM, POINT_SOURCE_DYNAMO)
        assert own.cell_id != other.cell_id
        assert dataclasses.replace(own, cell_id=other.cell_id, point_source=other.point_source) == other
    for plan, point_source in ((plans.contract, POINT_SOURCE_AISIM_VLLM), (plans.dynamo, POINT_SOURCE_DYNAMO)):
        saved = plan.to_dict()
        assert saved["options"]["point_source"] == point_source
        assert {cell["point_source"] for cell in saved["cells"]} == {point_source}


def test_the_dynamo_plan_is_the_one_that_is_made_without_a_second_producer(plans, tmp_path, monkeypatch):
    monkeypatch.delitem(BACKENDS, "vllm")
    assert _build(tmp_path, _options(**DYNAMO_PRODUCER)).to_dict() == plans.dynamo.to_dict()


def test_a_saved_cell_keeps_its_point_source_and_must_name_one_that_is_known(plans):
    for plan in (plans.contract, plans.dynamo):
        for cell in plan.cells:
            assert cell_from_dict(cell.to_dict()) == cell
    saved = plans.dynamo.cells[0].to_dict()
    with pytest.raises(ValueError, match="^FPM cell point_source must be one of "):
        cell_from_dict({**saved, "point_source": "another_self_benchmark"})
    with pytest.raises(ValueError, match="^invalid saved FPM cell: 'point_source'$"):
        cell_from_dict({key: value for key, value in saved.items() if key != "point_source"})
    # The producer is in the hash of a plan, so a saved plan cannot change it.
    document = json.loads(json.dumps(plans.contract.to_dict()))
    document["cells"][0]["point_source"] = POINT_SOURCE_DYNAMO
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        saved_plan_identity(document)


# ---------------------------------------------------------------------------------------------------------------
# Options and planner
# ---------------------------------------------------------------------------------------------------------------


def test_the_command_line_takes_each_backend_once_and_keeps_the_power_default_of_dynamos_worker(stub):
    (action,) = [action for action in cli._parser()._actions if action.dest == "backend"]
    assert action.choices == ("vllm", "sglang", "trtllm")
    # The producer is chosen before the backend is asked for its power default.
    dynamo, aisim = (_options(fpm_measure_power=None, **producer) for producer in (DYNAMO_PRODUCER, AISIM_PRODUCER))
    assert (dynamo.point_source, dynamo.measure_power) == (POINT_SOURCE_DYNAMO, True)
    assert (aisim.point_source, aisim.measure_power) == (POINT_SOURCE_AISIM_VLLM, False)
    # The option that asks for power is carried to the backend, which decides about it.
    assert _options(fpm_measure_power=True, **AISIM_PRODUCER).measure_power is True


def test_a_moe_plan_of_the_contract_is_given_no_content_variable_of_dynamos_worker(tmp_path, stub):
    model = {
        "model_path": MOE_MODEL,
        "model_architecture": MOE_CONFIG["architectures"][0],
        "model_config_path": _config(tmp_path, MOE_CONFIG),
    }
    default = {
        producer: _build(tmp_path, _options(fpm_vllm_producer=producer), **model).options.default_prefill_content
        for producer in ("aisim", "dynamo")
    }
    assert default == {"aisim": None, "dynamo": TEXT_PREFILL_CONTENT}


def test_what_an_option_asks_of_the_request_is_taken_for_the_producer_that_is_given_one(tmp_path, stub):
    asked = {"fpm_time_budget": 600}
    plan = _build(tmp_path, _options(**AISIM_PRODUCER, **asked))
    assert plan.to_dict()["options"]["time_budget_seconds"] == 600
    with pytest.raises(ValueError, match="^--fpm-time-budget is not supported with --backend vllm and "):
        _build(tmp_path, _options(**DYNAMO_PRODUCER, **asked))


def test_a_plan_document_carries_the_words_of_its_producer(plans):
    def words(plan) -> tuple[str, ...]:
        block = plan.to_dict()["point_generation"]
        return block["owner"], block["point_admission"], block["precondition"]

    assert words(plans.contract) == tuple(WORDS)
    assert words(plans.dynamo) == (DYNAMO_OWNER, "dynamo_live_scheduler", "vllm_engine_initialized")


def test_what_is_asked_by_the_name_alone_is_the_same_for_both_producers(tmp_path, monkeypatch):
    def answers():
        capability = resolve_model_capability(
            backend="vllm",
            model_path=MOE_MODEL,
            model_architecture=MOE_CONFIG["architectures"][0],
            selected_ops={"attention_context", "attention_generation"},
            has_model_cases=False,
            system=SYSTEM,
            requested_weight_quantizations=(),
            requested_kv_cache_dtypes=("auto",),
            model_config_path=_config(tmp_path, MOE_CONFIG),
            database_version=VLLM_VERSION,
            checkpoint_native_dtypes=True,
        )
        eager = dataclasses.replace(_options(**DYNAMO_PRODUCER), enforce_eager=True)
        (policy,) = planner._backend_policies(eager, {}, backend="vllm", architecture=None)
        identity = {"cell_id": "cell", "plan_sha256": "plan", "attempt_id": "attempt"}
        return (
            capability.allow_pure_tp,
            policy.expected_markers,
            database._power_policy("vllm"),
            database._power_policies(),
            runner._attempt_provenance_command(**identity, backend="vllm"),
        )

    alone = answers()
    backend = _Stub()
    monkeypatch.setitem(BACKENDS, "vllm", backend)
    assert answers() == alone
    # The answers above are also those that the backend of the contract itself gives.
    assert alone[0] is backend.moe_pure_tp
    assert list(alone[1]) == [backend.eager_marker]


# ---------------------------------------------------------------------------------------------------------------
# Runner and publication
# ---------------------------------------------------------------------------------------------------------------


def _decode_cell(plan):
    return next(cell for cell in plan.cells if cell.workload_kind == "decode")


def test_the_sampling_record_of_a_cell_is_the_one_of_its_producer(plans):
    with pytest.raises(_Asked, match="^sampling_facts$"):
        runner._configured_sampling_metadata(plans.contract, _decode_cell(plans.contract), smoke=False)
    dynamo = runner._configured_sampling_metadata(plans.dynamo, _decode_cell(plans.dynamo), smoke=False)
    assert set(dynamo) == {"decode_prefix_caching"}


def test_a_cell_is_rendered_by_the_render_of_its_producer(plans, tmp_path):
    cell = plans.contract.cells[0]
    with pytest.raises(ValueError, match=r"is rendered from its request \(selfbench_host\.render_cell\)"):
        runner._render_cell(plans.contract, cell, tmp_path, DEPLOYMENT)
    entries = selfbench_host.OperatorEntries({}, DEPLOYMENT)
    with pytest.raises(_Asked, match="^read_collector_flags$"):
        selfbench_host.request_values(plans.contract, cell, DEPLOYMENT, smoke=False)
    with pytest.raises(_Asked, match="^check_deployment$"):
        selfbench_host.render_cell(plans.contract, cell, tmp_path, request={}, entries=entries)
    assert list(tmp_path.glob("run.sh")) == []

    cell = plans.dynamo.cells[0]
    with pytest.raises(ValueError, match="is built for a backend of the self-benchmark registry, not 'vllm'"):
        selfbench_host.request_values(plans.dynamo, cell, DEPLOYMENT, smoke=False)
    with pytest.raises(ValueError, match="for a backend of the self-benchmark registry, not 'vllm'"):
        selfbench_host.render_cell(plans.dynamo, cell, tmp_path, request={}, entries=entries)
    runner._render_cell(plans.dynamo, cell, tmp_path, DEPLOYMENT)
    assert "dynamo.vllm" in (tmp_path / "run.sh").read_text()


def test_the_cell_loop_runs_a_cell_the_way_of_its_producer_and_records_its_point_source(plans, tmp_path, monkeypatch):
    staged: list[list[str]] = []

    class FakeCluster:
        def __init__(self, *_arguments, **_settings):
            pass

        def apply(self):
            pass

        def cleanup(self):
            pass

        def wait_ready(self, _expected_nodes):
            return ["pod-0"]

        def stage(self, _pods, files):
            staged.append([path.name for path in files])
            raise RuntimeError("the FAKE cluster starts no pod")

    monkeypatch.setattr(runner, "KubernetesCellRunner", FakeCluster)

    def run(plan, folder: Path) -> tuple[list[dict], dict]:
        errors = runner.run_collection(
            plan,
            generator_overrides=DEPLOYMENT,
            checkpoint_dir=str(folder / "checkpoints"),
            artifact_root=str(folder / "artifacts"),
            resume=False,
            retry_failed=False,
            publish_database=False,
        )
        return errors, json.loads((folder / "checkpoints/fpm_forward.json").read_text())["cells"]

    # The entries of the operator are read for a cell of the contract before anything of it is rendered.
    errors, records = run(plans.contract, tmp_path / "contract")
    assert {error["error_type"] for error in errors if "cell_id" in error} == {"_Asked"}
    assert {record["point_source"] for record in records.values()} == {POINT_SOURCE_AISIM_VLLM}
    assert staged == []

    errors, records = run(plans.dynamo, tmp_path / "dynamo")
    assert {error["error_type"] for error in errors if "cell_id" in error} == {"RuntimeError"}
    assert {record["point_source"] for record in records.values()} == {POINT_SOURCE_DYNAMO}
    assert staged and all("preflight.py" in names for names in staged)


def test_a_cell_is_validated_by_the_reader_of_its_producer_also_where_no_backend_is_named(plans, tmp_path, monkeypatch):
    read = []

    def validate(backend, cell, raw_root, **expected):
        read.append((backend, cell.cell_id, expected["expected_points"]))
        raise _Asked("validate_collection")

    monkeypatch.setattr(selfbench_host, "validate_collection", validate)
    cell = plans.contract.cells[0]
    memory = {
        "expected_plan_sha256": "plan",
        "expected_attempt_id": "attempt",
        "expected_backend_version": VLLM_VERSION,
        "expected_context_length": 4096,
        "expected_max_num_tokens": 4096,
        "expected_max_batch_size": 8,
        "expected_gpu_memory_utilization": 0.9,
    }
    for call in (
        lambda of: validate_native_collection(of, tmp_path),
        lambda of: validate_native_collection(of, tmp_path, expected_backend="vllm"),
        lambda of: resolve_runtime_resources(of, tmp_path, **memory),
    ):
        with pytest.raises(_Asked):
            call(cell)
        # The reader of the rank artifacts looks for the files of Dynamo's worker.
        with pytest.raises(ValueError, match="integrated runtime emitted no benchmark results"):
            call(plans.dynamo.cells[0])
    assert read == [(plans.stub, cell.cell_id, None)] * 3

    # The summary of a cell reads the source of its points from a plan of the contract.
    with pytest.raises(_Asked):
        runner._runtime_collection_summary(cell, tmp_path, plan=plans.contract)
    assert read[-1] == (plans.stub, cell.cell_id, SglangPointsSource("generated"))
    with pytest.raises(ValueError, match="integrated runtime emitted no benchmark results"):
        runner._runtime_collection_summary(plans.dynamo.cells[0], tmp_path, plan=plans.dynamo)


def test_the_source_of_the_points_is_held_for_a_plan_of_the_contract(plans):
    assert plan_points_source(plans.contract) == SglangPointsSource("generated")
    assert plan_points_source(plans.dynamo) is None


def _collection(metric: str | None) -> NativeCollection:
    """A FAKE validated decode cell of one point."""
    point = {
        "point_type": "decode",
        "benchmark_id": 1,
        "batch_size": 1,
        "total_prefill_tokens": 0,
        "total_kv_read_tokens": 64,
    }
    return NativeCollection(
        points=(NativePointMeasurement(point, ((0, 0.01),), "real_kv"),),
        rank_timings=((0, 1.0, 0.01),),
        backend_version=VLLM_VERSION,
        collector_attempt_id="attempt",
        runtime_run_id="run",
        runtime_grid_digest="0" * 64,
        measurement_metric=metric,
    )


def test_the_rows_of_a_cell_are_published_as_its_producer_says(plans, tmp_path, monkeypatch):
    monkeypatch.setattr(database, "validate_native_collection", lambda *_a, **_k: _collection("wall_time"))
    published = PublishedMeasurement("wall_time", "stub_policy", 3, 7)
    monkeypatch.setattr(_Stub, "published_measurement", lambda _self, _collection: published, raising=False)

    def columns(plan) -> tuple:
        (row,) = database.aggregate_cell(plan, _decode_cell(plan), tmp_path, expected_attempt_id="attempt")
        return row["measurement_policy"], row["warmup_repeats"], row["measurement_repeats"]

    assert columns(plans.contract) == ("stub_policy", 3, 7)
    assert columns(plans.dynamo) == (database.SINGLE_SAMPLE_MEASUREMENT_POLICY, 0, 1)


# ---------------------------------------------------------------------------------------------------------------
# The loaders and the readers of a campaign
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture
def campaigns(plans, tmp_path) -> tuple[Path, Path]:
    return _saved(tmp_path / "contract", plans.contract), _saved(tmp_path / "dynamo", plans.dynamo)


def test_a_saved_campaign_is_loaded_under_the_rules_of_its_producer(plans, campaigns):
    assert repeatability.load_repeatability_source(campaigns[1]).to_dict() == plans.dynamo.to_dict()
    assert plans.stub.planned == []

    loaded = repeatability.load_repeatability_source(campaigns[0])
    assert (loaded.to_dict(), plan_backend(loaded)) == (plans.contract.to_dict(), plans.stub)
    assert plans.stub.planned == ["check_campaign_reader onboard"]


def test_the_readiness_check_reads_the_campaign_of_the_producer_that_is_run_through_the_contract(plans, campaigns):
    with pytest.raises(ValueError, match="^the readiness check .* reads no campaign of --backend vllm: "):
        readiness.assess_campaign(campaigns[1], campaigns[1] / "fpm_forward.json")
    # The refusal names the backends whose campaigns the check reads, and each says so itself.
    assert plans.stub.planned == [f"check_campaign_reader {READER_READINESS}"]
    plans.stub.planned.clear()

    with pytest.raises(_Asked, match="^execution_evidence_basis$"):
        readiness.assess_campaign(campaigns[0], campaigns[0] / "fpm_forward.json")
    assert plans.stub.planned == [f"check_campaign_reader {READER_READINESS}"]


def test_a_repeat_reads_and_compares_the_evidence_of_the_producer(plans, tmp_path, monkeypatch):
    held = []

    def validate(cell, _raw_root, **expected):
        held.append({key for key in expected if key.startswith("expected_")})
        return _collection(None)

    monkeypatch.setattr(repeatability, "validate_native_collection", validate)
    monkeypatch.setattr(repeatability, "inspect_execution_evidence", lambda *_a, **_k: "workers")
    monkeypatch.setattr(repeatability, "extract_measurement_evidence", lambda *_a, **_k: "rank artifacts")
    rendered = []
    monkeypatch.setattr(repeatability, "_render_cell", lambda plan, *_a, **_k: rendered.append(plan))

    for plan, of_the_contract in ((plans.contract, True), (plans.dynamo, False)):
        cell = plan.cells[0]
        collection = repeatability._validated_collection(plan, cell, tmp_path, "attempt")
        assert ("expected_points" in held[-1]) is of_the_contract
        evidence = {
            "execution_evidence": lambda: repeatability._execution_evidence(plan, cell, tmp_path, collection, 2),
            "measurement_evidence": lambda: repeatability._measurement_evidence(plan, cell, tmp_path, collection, 2),
            "read_collector_flags": lambda: repeatability._preview_cell(plan, cell, tmp_path, DEPLOYMENT),
        }
        if of_the_contract:
            for member, call in evidence.items():
                with pytest.raises(_Asked, match=f"^{member}$"):
                    call()
            assert rendered == []
        else:
            assert [call() for call in evidence.values()] == ["workers", "rank artifacts", None]
            assert rendered == [plan]

        repeatability._hold_operator_entries(plan, DEPLOYMENT)
        assert plans.stub.planned == (["check_plan_entries"] if of_the_contract else [])
        plans.stub.planned.clear()


def test_a_frozen_repeat_names_the_backend_of_the_contract_and_no_other(plans, campaigns, monkeypatch):
    # A frozen plan names a backend for a campaign of the contract alone, so the name is enough there.
    with pytest.raises(_Asked, match="^compare_measurements$"):
        repeatability._measurement_comparison("vllm")({}, {})
    assert repeatability._measurement_comparison(None) is repeatability.compare_measurements

    monkeypatch.setattr(repeatability, "_validated_collection", lambda *_a: _collection("wall_time"))
    monkeypatch.setattr(repeatability, "_validate_points_receipts", lambda *_a, **_k: None)
    execution = {"status": "qualified", "missing_evidence": [], "failures": []}
    monkeypatch.setattr(repeatability, "_execution_evidence", lambda *_a: dict(execution))
    monkeypatch.setattr(repeatability, "_measurement_evidence", lambda *_a: {})
    for plan, campaign, of_the_contract in (
        (plans.contract, campaigns[0], True),
        (plans.dynamo, campaigns[1], False),
    ):
        path = campaign / "fpm_forward.json"
        checkpoint = json.loads(path.read_text())
        checkpoint["cells"] = {
            cell.cell_id: {"status": "passed", "attempt_id": f"attempt-{cell.workload_kind}"} for cell in plan.cells
        }
        path.write_text(json.dumps(checkpoint))
        frozen = repeatability.freeze_repeatability_plan(plan, campaign, path, bind_source_placement=False)
        assert frozen.get("backend") == ("vllm" if of_the_contract else None)
        assert all(("measurement_metric" in cell) is of_the_contract for cell in frozen["cells"])


# ---------------------------------------------------------------------------------------------------------------
# No lookup by the name of a plan
# ---------------------------------------------------------------------------------------------------------------

# The functions that ask by the name alone, because both producers of a name have the same answer there. A
# caller that holds a plan, a cell or a saved plan asks with that.
ASKED_BY_NAME = {
    ("capabilities.py", "resolve_model_capability"),
    ("database.py", "_power_policy"),
    ("planner.py", "_backend_policies"),
    ("runner.py", "_attempt_provenance_command"),
}


def _lookups_by_name(source: str) -> list[tuple[str, int]]:
    """Every use of ``selfbench_backend`` in ``source`` but its import, by the outermost function or class that
    holds it. An import under another name is a use, since the uses of that name would not be seen."""
    found = []
    for outer in ast.parse(source).body:
        for node in ast.walk(outer):
            if (
                (isinstance(node, ast.Name) and node.id == "selfbench_backend")
                or (isinstance(node, ast.Attribute) and node.attr == "selfbench_backend")
                or (isinstance(node, ast.alias) and node.name == "selfbench_backend" and node.asname)
            ):
                found.append((getattr(outer, "name", "<module>"), node.lineno))
    return found


def test_no_code_asks_for_the_backend_of_a_plan_by_its_name():
    by_name = {
        (path.name, function): line
        for folder in ("collector", "src")
        for path in sorted((AISIM_ROOT / folder).rglob("*.py"))
        if path.name != "selfbench_registry.py" and "selfbench_backend" in (source := path.read_text())
        for function, line in _lookups_by_name(source)
    }
    assert set(by_name) == ASKED_BY_NAME, (
        "ask with plan_backend, cell_backend, saved_plan_backend or producer_backend (selfbench_registry.py): the "
        f"name of a backend does not say who produces the points of a plan. Uses by the name: {by_name}"
    )


@pytest.mark.parametrize(
    "line",
    [
        "selfbench = selfbench_backend(plan.backend)",
        'selfbench = selfbench_backend(getattr(plan, "backend", None))',
        "selfbench = selfbench_registry.selfbench_backend(plan.backend)",
        "from .selfbench_registry import selfbench_backend as lookup",
    ],
)
def test_the_scan_sees_a_new_lookup_by_name(line):
    assert _lookups_by_name(f"def new_reader(plan):\n    {line}\n") == [("new_reader", 2)]
    assert _lookups_by_name("def reader(plan):\n    return plan_backend(plan)\n") == []
