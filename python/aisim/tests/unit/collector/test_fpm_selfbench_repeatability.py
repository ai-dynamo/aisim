# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The repeatability comparison of a campaign of a backend of the self-benchmark registry.

A source campaign here is the FAKE SGLang campaign of ``test_fpm_selfbench_validation``: the cells of a dense
plan run through the cell loop of the runner on a cluster double, with the real render and the real
validation. The launches of a repeat run through the same loop on a double of this file, which gives every
launch a run of its own and can make one slower or change what its results record.

No test starts an engine, a pod or a job, and every value is FAKE.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from collector.fpm_forward import cli, planner, readiness, repeatability, runner, selfbench_evidence, slurm
from collector.fpm_forward.native_artifact import plan_is_moe, plan_points_source, validate_native_collection
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_artifact as artifact
from collector.fpm_forward.runtime import sglbench_rules as rules
from collector.fpm_forward.selfbench_api import (
    READER_ONBOARD,
    READER_READINESS,
    READER_REPEATABILITY,
    REQUEST_FILENAME,
)
from collector.fpm_forward.selfbench_registry import selfbench_backend

from . import test_fpm_sglbench_artifact as artifact_tests
from .test_fpm_runner import _cell as _stand_in_cell
from .test_fpm_selfbench_validation import (
    FAKE_ATTEMPT_ID,
    FAKE_IMAGE,
    POD,
    PROVENANCE_FILENAME,
    _campaign,
    _campaign_options,
    _collect,
    _coordinates,
    _dense_plan,
    _evidence,
    _manifest_plan,
    _refused,
    _two_rank_results,
)
from .test_fpm_sglang_host import _moe_plan_inputs, _options, _plan_inputs
from .test_fpm_sglbench_artifact import _expected_wall_time, _points, _rank_artifacts, _write_points_file
from .test_fpm_sglbench_artifact import _validate as _validate_without_a_plan

pytestmark = pytest.mark.unit

BACKEND = selfbench_backend("sglang")
OVERRIDES = {"K8sConfig": {"k8s_image": FAKE_IMAGE}}
WORKERS = rules.CAPABILITIES["features"][rules.FEATURE_WORKER_OBSERVATION]["message"]
CPUS = rules.CAPABILITIES["features"][rules.FEATURE_CPU_OBSERVATION]["message"]
# What the execution evidence of a cell states in the place of the two observations.
STATEMENTS = [WORKERS, f"CPU affinity: {CPUS}"]
# What the result files of a FAKE run do not record. No sample of one names the graph it ran on, as no sample
# of the SGLang launcher does.
UNOBSERVED = ["cpu_affinity", "observed_per_call_graph_dispatch", "worker_observations"]


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout and without a memory estimate, so a plan depends on its inputs alone."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)


@pytest.fixture(autouse=True)
def _no_retired_name_in_the_environment(monkeypatch):
    for name in contract.RETIRED_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------


def _source(monkeypatch, tmp_path: Path, **options):
    """Collect the FAKE source campaign: a prefill cell and a decode cell on one GPU, on the points of a points
    file that lists the points of the FAKE run. Returns the plan, the campaign folder and the checkpoint file."""
    folder = tmp_path / "source"
    folder.mkdir()
    plan = build_collection_plan(
        **_plan_inputs(folder, options=_campaign_options(folder, **options), generator_overrides=OVERRIDES)
    )
    errors, records, _pods = _campaign(monkeypatch, folder, plan, OVERRIDES)
    assert errors == []
    assert [record["status"] for record in records.values()] == ["passed", "passed"]
    return plan, folder / "artifacts" / plan.sha256[:16], folder / "checkpoints" / "fpm_forward.json"


def _launches(monkeypatch, *, run_ids=None, slower=None, edit=None) -> list:
    """Stand for the pods of the launches that follow, and return the list they are added to.

    Launch ``n`` (from 0) leaves the result files of a complete FAKE run of the request that was staged for
    it, under the run id ``run_ids[n]`` (one of its own without it), with every time multiplied by
    ``slower[n]``. ``edit`` changes the rank results of launch ``n`` before they are written.
    """
    started = []
    plain = artifact_tests._fake_wall_time

    class FakeCluster:
        def __init__(self, _manifest, cell_dir, **_settings):
            self.output_dir = cell_dir
            self.request = None
            started.append(self)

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
            self.points_list = [path.read_bytes() for path in files if path.name == runner.POINTS_FILENAME]

        def _exec(self, _pod, command, *, timeout):
            # The one command the cell loop runs in a pod here: the receipt of the points list that was
            # staged, written beside the results once the digest of the list is the one of the receipt.
            assert command[:2] == ["python3", "-c"]
            receipt = json.loads(command[3])
            (staged,) = self.points_list
            assert hashlib.sha256(staged).hexdigest() == receipt["sha256"]
            self.pod.mkdir(parents=True, exist_ok=True)
            (self.pod / runner.POINTS_RECEIPT_FILENAME).write_text(json.dumps(receipt, sort_keys=True))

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

        def execute(self, _pods, *, timeout_seconds):
            index = started.index(self)
            (phase,) = self.request["workload"]["phases"]
            # The points the request plans on the FAKE rank: those of its points list, numbered in its order.
            points = artifact_tests._run_points(self.request)
            # A pod records the words its request asked for the cached state with.
            protocol = artifact_tests._protocol(self.request, points)
            for kind, asked in self.request["state"].items():
                protocol["state"][kind]["requested"] = asked
            factor = (slower or {}).get(index, 1.0)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(artifact_tests, "_fake_wall_time", lambda point, rank: factor * plain(point, rank))
                payloads = _rank_artifacts(
                    phase,
                    points,
                    dp=self.request["target"]["layout"]["dp"],
                    request=self.request,
                    run_id=run_ids[index] if run_ids else f"fake-repeat-{index + 1}",
                    protocol=protocol,
                )
            if edit is not None:
                edit(index, payloads)
            artifact.write_artifacts(str(self.pod / "benchmark.json"), payloads)

        def collect(self, _pods, *, require_benchmark=True):
            assert require_benchmark is False

    monkeypatch.setattr(runner, "KubernetesCellRunner", FakeCluster)
    monkeypatch.setattr(slurm, "SlurmCellRunner", FakeCluster)
    return started


def _repeat(tmp_path: Path, plan, campaign: Path, checkpoint: Path, **keywords) -> dict:
    """Repeat the cells of the source three times into ``tmp_path / "repeat"``."""
    return repeatability.run_repeatability(
        plan,
        generator_overrides=OVERRIDES,
        source_campaign_dir=campaign,
        source_checkpoint_path=checkpoint,
        output_dir=tmp_path / "repeat",
        **{"samples": 3, **keywords},
    )


def _freeze(plan, campaign: Path, checkpoint: Path, **keywords) -> dict:
    return repeatability.freeze_repeatability_plan(plan, campaign, checkpoint, **{"samples": 3, **keywords})


def _requiring(monkeypatch, feature: str) -> None:
    """Give SGLang's table a row that takes the observation ``feature`` names, as the table of a backend
    whose runs write that observation does."""
    monkeypatch.setitem(rules.CAPABILITIES["features"], feature, {"values": [True], "message": "FAKE"})


# ---------------------------------------------------------------------------------------------------------------
# The readers of a campaign
# ---------------------------------------------------------------------------------------------------------------


def test_a_campaign_is_read_by_the_readers_its_backend_names_and_refused_from_its_table_for_another(
    monkeypatch, tmp_path
):
    plan, campaign, _checkpoint = _source(monkeypatch, tmp_path)

    for reader in (READER_REPEATABILITY, READER_READINESS):
        assert repeatability.load_repeatability_source(campaign, reader=reader).to_dict() == plan.to_dict()
    row = rules.CAPABILITIES["features"][rules.FEATURE_CAMPAIGN_READER]
    # A caller that names no reader is a part of the guided route, which the table does not name.
    for call in (
        lambda: repeatability.load_repeatability_source(campaign),
        lambda: repeatability.load_repeatability_source(campaign, reader=READER_ONBOARD),
        lambda: BACKEND.check_campaign_reader(READER_ONBOARD),
    ):
        with pytest.raises(ValueError) as refused:
            call()
        assert str(refused.value) == row["message"].format(value=READER_ONBOARD)
    assert BACKEND.check_campaign_reader(READER_REPEATABILITY) is None

    # The table decides, not the name of the backend: a table that names one reader leaves the other out.
    monkeypatch.setitem(
        rules.CAPABILITIES["features"], rules.FEATURE_CAMPAIGN_READER, {**row, "values": [READER_READINESS]}
    )
    with pytest.raises(ValueError) as refused:
        repeatability.load_repeatability_source(campaign, reader=READER_REPEATABILITY)
    assert str(refused.value) == row["message"].format(value=READER_REPEATABILITY)


def test_a_plan_with_what_the_operator_asked_of_the_request_is_loaded_under_its_hash(tmp_path):
    asked = {
        "fpm_content": "dataset_text",
        "fpm_content_seed": "s1",
        "fpm_state": "real",
        "fpm_engine_option": ["local_control_broadcast=false"],
    }
    plan = build_collection_plan(**_plan_inputs(tmp_path, options=_options(fpm_max_gpus=1, **asked)))
    saved = plan.to_dict()
    assert {"content", "state", "engine_options"} <= set(saved["options"])
    (tmp_path / "collection-plan.json").write_text(json.dumps(saved))

    loaded = repeatability.load_repeatability_source(tmp_path, reader=READER_REPEATABILITY)
    assert (loaded.sha256, loaded.to_dict()) == (plan.sha256, saved)
    for name in ("content_source", "content_seed", "state_prefill_prefix", "state_decode_context"):
        assert getattr(loaded.options, name) == getattr(plan.options, name)
    assert loaded.options.engine_options == plan.options.engine_options


# ---------------------------------------------------------------------------------------------------------------
# The frozen plan
# ---------------------------------------------------------------------------------------------------------------


def test_the_frozen_plan_names_the_backend_the_time_and_where_the_execution_evidence_comes_from(monkeypatch, tmp_path):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)

    frozen = _freeze(plan, campaign, checkpoint)

    assert frozen["backend"] == "sglang"
    assert [(cell["phase"], len(cell["points"])) for cell in frozen["cells"]] == [
        ("prefill", len(_points("prefill"))),
        ("decode", len(_points("decode"))),
    ]
    for cell in frozen["cells"]:
        assert cell["measurement_metric"] == "wall_time"
        execution = cell["execution"]
        assert (execution["status"], execution["missing_evidence"], execution["failures"]) == ("qualified", [], [])
        assert (execution["source"], execution["warnings"]) == (selfbench_evidence.SOURCE_RESULT_RECORD, STATEMENTS)
        measurement = cell["source_measurement"]
        assert (measurement["status"], measurement["reasons"]) == ("recorded", [])
        assert measurement["measurement_metric"] == "wall_time"
        assert measurement["unobserved"] == UNOBSERVED


def test_a_backend_that_requires_an_observation_its_results_do_not_hold_leaves_the_cell_incomplete(
    monkeypatch, tmp_path
):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    cell = plan.cells[0]
    raw = campaign / "cells" / cell.cell_id / "raw"
    attempt = json.loads(checkpoint.read_text())["cells"][cell.cell_id]["attempt_id"]
    collection = validate_native_collection(
        cell,
        raw,
        expected_plan_sha256=plan.sha256,
        expected_attempt_id=attempt,
        expected_backend=plan.backend,
        expected_moe=plan_is_moe(plan),
        expected_points=plan_points_source(plan),
    )

    def evidence(of_plan=plan):
        return BACKEND.execution_evidence(of_plan, cell, raw, collection)

    assert (evidence()["status"], evidence()["warnings"]) == ("qualified", STATEMENTS)

    # SGLang requires the observation of neither the workers nor the CPUs, so a cell of a plan with a CPU
    # policy is qualified as well: its evidence says that the policy asks for the CPUs and that none is recorded.
    with_policy = dataclasses.replace(
        plan,
        options=dataclasses.replace(
            plan.options,
            executor="slurm",
            slurm_container_image="example.invalid/sglang:test",
            slurm_cpus_per_task=8,
            slurm_cpu_bind="cores",
        ),
    )
    assert (evidence(with_policy)["status"], evidence(with_policy)["warnings"]) == ("qualified", STATEMENTS)
    assert evidence(with_policy)["cpu_affinity"] == {
        "status": "not_recorded",
        "policy_required": True,
        "requested": {"cpus_per_task": 8, "cpu_bind": "cores"},
        "missing_evidence": [],
        "failures": [],
    }


# ---------------------------------------------------------------------------------------------------------------
# The repeat
# ---------------------------------------------------------------------------------------------------------------


def test_three_launches_of_each_cell_pass_and_the_report_states_what_the_execution_evidence_is(monkeypatch, tmp_path):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    launches = _launches(monkeypatch)

    report = _repeat(tmp_path, plan, campaign, checkpoint)

    assert len(launches) == 6
    assert (report["status"], report["repeatability"]["status"]) == ("passed", "passed")
    assert (report["new_population"]["status"], report["source_qualification"]["status"]) == (
        "qualified",
        "qualified",
    )
    # Both statements, where an operator reads the result of the comparison.
    assert report["execution"] == {
        "status": "qualified",
        "source": selfbench_evidence.SOURCE_RESULT_RECORD,
        "warnings": STATEMENTS,
    }
    saved = json.loads((tmp_path / "repeat" / repeatability.REPORT_FILENAME).read_text())
    assert saved["execution"] == report["execution"]
    # The aggregate file beside the report states them as well.
    aggregate = json.loads(Path(report["aggregate"]["path"]).read_text())
    assert aggregate["execution"] == {"source": selfbench_evidence.SOURCE_RESULT_RECORD, "warnings": STATEMENTS}
    for phase in ("prefill", "decode"):
        expected = sorted(_expected_wall_time(point, 0) for point in _points(phase))
        found = [point for point in report["points"] if point["phase"] == phase]
        assert sorted(point["source_wall_time_seconds"] for point in found) == expected
        for point in found:
            assert point["samples_seconds"] == [point["source_wall_time_seconds"]] * 3
            assert (point["status"], point["comparability"]["status"]) == ("passed", "comparable")
            assert point["source_comparison"]["status"] == "comparable"
            assert point["source_comparison"]["unobserved"] == UNOBSERVED
            assert len({item["runtime_run_id"] for item in point["observations"]}) == 3

    # A resume of the finished comparison reads the saved samples and launches nothing.
    assert _repeat(tmp_path, plan, campaign, checkpoint, resume=True) == report
    assert len(launches) == 6

    # The saved samples are read again without a launch, under the policy of the frozen plan or another.
    frozen = json.loads((tmp_path / "repeat" / repeatability.PLAN_FILENAME).read_text())
    again = repeatability.assess_repeatability(frozen, saved, cv_threshold=0.01)
    assert (again["status"], again["execution"]) == ("passed", report["execution"])
    assert len(launches) == 6


def test_a_repeat_on_slurm_holds_the_retired_names_of_the_collectors_shell_as_the_making_of_a_plan_does(
    monkeypatch, tmp_path
):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    launches = _launches(monkeypatch)
    # FAKE: the plan of the source as a plan of the Slurm executor, whose cells inherit the environment of the
    # collector. A repeat loads its plan and does not make it, so the check of a plan does not run for it.
    on_slurm = dataclasses.replace(
        plan,
        options=dataclasses.replace(
            plan.options, executor="slurm", slurm_container_image="example.invalid/sglang:test"
        ),
    )
    monkeypatch.setenv("DYN_BENCH_POOL_TAG", "FAKE")

    with pytest.raises(ValueError, match="DYN_BENCH_POOL_TAG.*a cell on Slurm inherits it"):
        _repeat(tmp_path, on_slurm, campaign, checkpoint)
    # Nothing of the repeat is written, and no cell is launched.
    assert launches == [] and not (tmp_path / "repeat").exists()

    # With the Kubernetes executor the environment of the collector reaches no pod and is not read.
    assert _repeat(tmp_path, plan, campaign, checkpoint)["status"] == "passed"
    assert len(launches) == 6


def test_a_launch_whose_times_differ_makes_the_points_unstable(monkeypatch, tmp_path):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    _launches(monkeypatch, slower={2: 1.5})

    report = _repeat(tmp_path, plan, campaign, checkpoint)

    assert (report["status"], report["repeatability"]["status"]) == ("failed", "unstable")
    unstable = [point for point in report["points"] if point["status"] == "unstable"]
    assert {point["phase"] for point in unstable} == {plan.cells[0].workload_kind}
    for point in unstable:
        first, second, third = point["samples_seconds"]
        assert first == second == point["source_wall_time_seconds"]
        assert third == pytest.approx(1.5 * first)


def test_a_launch_under_the_run_of_another_launch_is_not_an_independent_sample(monkeypatch, tmp_path):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    launches = _launches(monkeypatch, run_ids=["fake-repeat-1", "fake-repeat-1"])

    report = _repeat(tmp_path, plan, campaign, checkpoint)

    assert len(launches) == 2
    (first, second, third) = report["samples"][plan.cells[0].cell_id]
    assert first["attempts"][0]["status"] == "passed"
    assert (second["attempts"][0]["status"], second["attempts"][0]["failure_kind"]) == ("failed", "validation_failed")
    assert second["attempts"][0]["error"] == (
        "ValueError: repeatability reused a runtime run instead of an independent launch"
    )
    assert third["attempts"] == []
    assert report["status"] == "failed"


def _another_build(index: int, payloads: list[dict]) -> None:
    for payload in payloads:
        payload["engine"]["build"] = {**(payload["engine"]["build"] or {}), "FAKE": "another build"}


def _other_gpus_and_another_kv_pool(index: int, payloads: list[dict]) -> None:
    for payload in payloads:
        engine = payload["engine"]
        engine["host"]["gpu_model"] = "another FAKE GPU"
        # A pool that is one token smaller, in the limits record of the rank and in what restates it: the
        # block of the limits and the inputs of the grid, which plans the same points from the smaller pool.
        record = engine["native"]["limits"]
        record["max_total_num_tokens"] -= 1
        engine["limits"] |= rules.restated_limits(record)["limits"]
        block = rules.grid(payload["grid"]["inputs"] | {"limits": record})
        assert [point["benchmark_id"] for point in block.pop("points")] == [
            row["point"]["benchmark_id"] for row in payload["results"]
        ]
        payload["grid"] = block


@pytest.mark.parametrize(
    ("edit", "place"),
    [
        (_another_build, "[0].engine.build.FAKE"),
        # Other GPUs are refused, and another size of the KV pool is not what refuses the launch.
        (_other_gpus_and_another_kv_pool, "[0].engine.host.gpu_model"),
    ],
    ids=["another build", "other GPUs and another KV pool"],
)
def test_a_launch_of_another_engine_than_that_of_the_source_is_refused(monkeypatch, tmp_path, edit, place):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    _launches(monkeypatch, edit=edit)

    report = _repeat(tmp_path, plan, campaign, checkpoint)

    (attempt,) = report["samples"][plan.cells[0].cell_id][0]["attempts"]
    assert (attempt["status"], attempt["failure_kind"]) == ("failed", "validation_failed")
    # The refusal names the place where the record of the launch differs from that of the source.
    assert attempt["error"] == (
        f"ValueError: repeatability observed attention backend, graph or runtime configuration changed: {place}"
    )
    assert (report["status"], report["execution"]["status"]) == ("failed", "failed")


def test_a_bounded_repeat_measures_the_frozen_points_from_a_points_list_and_cannot_qualify_the_source(
    monkeypatch, tmp_path
):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    launches = _launches(monkeypatch)

    report = _repeat(tmp_path, plan, campaign, checkpoint, comparison_mode="bounded")

    # Each launch was handed the frozen points as a list, and its pod left the receipt of that list.
    assert len(launches) == 6
    assert len(list((tmp_path / "repeat").rglob(runner.POINTS_RECEIPT_FILENAME))) == 6
    for launch in launches:
        listed = launch.request["workload"]["points"]
        (phase,) = launch.request["workload"]["phases"]
        assert listed["source"] == "manifest"
        assert sorted(json.loads(listed["manifest"])[phase], key=json.dumps) == sorted(
            _coordinates(_points(phase), phase), key=json.dumps
        )
    assert (report["repeatability"]["status"], report["new_population"]) == (
        "passed",
        {"status": "qualified", "scope": "bounded_diagnostic"},
    )
    assert (report["status"], report["source_qualification"]["status"]) == ("incomplete", "unestablished")
    assert {point["source_comparison"]["context"] for point in report["points"]} == {"cross_context_unproven"}


@pytest.mark.parametrize("mode", ["full_grid", "bounded"])
def test_a_smoke_campaign_is_no_source_and_the_command_says_so_before_a_launch(monkeypatch, tmp_path, mode):
    folder = tmp_path / "source"
    folder.mkdir()
    plan = build_collection_plan(
        **_plan_inputs(folder, options=_options(fpm_max_gpus=1), generator_overrides=OVERRIDES)
    )
    errors, _records, _pods = _campaign(monkeypatch, folder, plan, OVERRIDES, smoke=True)
    assert errors == []
    campaign = folder / "artifacts" / plan.sha256[:16] / "smoke"
    checkpoint = folder / "checkpoints" / "fpm_forward_smoke.json"
    launches = _launches(monkeypatch)

    with pytest.raises(ValueError) as refused:
        _repeat(tmp_path, plan, campaign, checkpoint, comparison_mode=mode)
    assert str(refused.value) == (
        f"repeatability source campaign {campaign}: a smoke collection ran its cells under the limits of a "
        "smoke, and no repeatability launch runs under them: use a formal collection of the plan as the source"
    )
    assert launches == []
    assert not (tmp_path / "repeat").exists()
    # What said so is the manifest of the last run in the campaign folder. The checkpoint of a smoke that
    # passed with the publication on says so as well, and is enough in a folder that holds no manifest.
    assert repeatability._smoke_campaign(tmp_path, {"smoke": {"status": "passed"}})


def test_a_cell_is_held_to_the_points_source_and_the_expert_layers_of_its_plan(tmp_path):
    plan, generated = _manifest_plan(tmp_path), _dense_plan(tmp_path, generated=True)
    cell = next(cell for cell in plan.cells if cell.workload_kind == "prefill")
    root = tmp_path / "cell"
    pod = _collect(root, plan, cell)

    def validated(of_plan):
        return repeatability._validated_collection(of_plan, cell, root / "raw", FAKE_ATTEMPT_ID)

    assert len(validated(plan).points) == len(_points("prefill"))
    # The source of the points: the cell measured a points file, and the other plan generates its grid.
    assert _refused(lambda: validated(dataclasses.replace(generated, sha256=plan.sha256))) == _evidence(
        cell,
        pod,
        "points_source",
        expected="the generated grid",
        found_source="manifest",
        found_digest=plan.options.benchmark_points_sha256,
    )
    # Whether the model has expert layers.
    with_experts = dataclasses.replace(plan, capability=dataclasses.replace(plan.capability, is_moe=True))
    assert _refused(lambda: validated(with_experts)) == _evidence(cell, pod, "expert_layers", found=False)


def test_a_campaign_of_an_expert_model_on_more_than_one_rank_is_checked_and_repeated(monkeypatch, tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    options = _options(fpm_benchmark_points_file=_write_points_file(folder))
    plan = build_collection_plan(**_moe_plan_inputs(folder, options=options, generator_overrides=OVERRIDES))
    ranks = {cell.cell_id: cell.topology.dp for cell in plan.cells}
    assert sorted(set(ranks.values())) == [1, 2]
    assert {cell.topology.tp for cell in plan.cells} == {1, 2}
    errors, _records, _pods = _campaign(monkeypatch, folder, plan, OVERRIDES)
    assert errors == []
    campaign, checkpoint = folder / "artifacts" / plan.sha256[:16], folder / "checkpoints" / "fpm_forward.json"

    ready = readiness.assess_campaign(campaign, checkpoint)

    assert (ready["status"], ready["blockers"]) == ("ready", [])
    for item in ready["selected_cells"]:
        assert (item["status"], item["warnings"]) == ("ready", STATEMENTS)
        assert [rank["dp_rank"] for rank in item["execution"]["identity"]] == list(
            range(ranks[item["cell"]["cell_id"]])
        )

    launches = _launches(monkeypatch)
    report = _repeat(tmp_path, plan, campaign, checkpoint, samples=2)

    assert (len(launches), report["status"]) == (2 * len(plan.cells), "passed")
    assert report["execution"] == {
        "status": "qualified",
        "source": selfbench_evidence.SOURCE_RESULT_RECORD,
        "warnings": STATEMENTS,
    }
    assert {point["comparability"]["status"] for point in report["points"]} == {"comparable"}


# ---------------------------------------------------------------------------------------------------------------
# The comparison of two launches
# ---------------------------------------------------------------------------------------------------------------


def _measurements(monkeypatch, tmp_path: Path) -> tuple[dict, dict, str]:
    """The measurement evidence of the first cell of the source and of one repeat of it, and the key of one
    of its points."""
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    _launches(monkeypatch)
    report = _repeat(tmp_path, plan, campaign, checkpoint, samples=2)
    frozen = json.loads((tmp_path / "repeat" / repeatability.PLAN_FILENAME).read_text())
    cell = frozen["cells"][0]
    sample = report["samples"][cell["cell_id"]][0]["attempts"][0]["evidence"]["measurement"]
    return cell["source_measurement"], sample, cell["points"][0]["key"]


def _changed(evidence: dict, path: tuple, value) -> dict:
    changed = copy.deepcopy(evidence)
    target = changed
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return changed


def test_two_launches_are_compared_by_what_their_results_record_beside_the_times(monkeypatch, tmp_path):
    source, sample, key = _measurements(monkeypatch, tmp_path)
    compare = BACKEND.compare_measurements

    same = compare(source, sample, point_key=key)
    assert (same["status"], same["identity_status"], same["reasons"]) == ("comparable", "comparable", [])
    assert (same["context"], same["unobserved"]) == ("matched_native_sweep", UNOBSERVED)
    assert same["scope"] == (
        "recorded protocol and, for each rank of the point, the cached state, the scheduled requests, the "
        "estimate and the basis of each sample, with the graph of a sample where the run records it; the engine "
        "is compared by the execution evidence"
    )
    # A subset is not the whole list: equal records do not establish that the history of the engine was equal.
    subset = compare(source, sample, point_key=key, same_context=False)
    assert (subset["status"], subset["identity_status"]) == ("unestablished", "comparable")
    assert subset["reasons"] == ["cross-context execution history equivalence has not been established"]
    assert subset["context"] == "cross_context_unproven"

    point = ("points", key)
    rank = (*point, "ranks", "0")
    estimate = {**sample["points"][key]["ranks"]["0"]["estimate"], "method": "FAKE"}
    samples = [{**item, "graph": "FAKE"} for item in sample["points"][key]["ranks"]["0"]["samples"]]
    protocol = {**sample["measurement_protocol"], "FAKE": True}
    mismatches = {
        ("backend_version",): ("0.0.0", "backend_version differs"),
        ("measurement_metric",): ("gpu_time", "measurement_metric differs"),
        ("measurement_protocol",): (protocol, "measurement_protocol differs"),
        ("runtime_run_id",): (source["runtime_run_id"], "runtime_run_id is not an independent launch"),
        ("runtime_grid_digest",): ("FAKE", "runtime_grid_digest differs"),
        (*point, "kv_seed_regime"): ("FAKE", "kv_seed_regime differs"),
        (*point, "state"): ("FAKE", "state differs"),
        (*point, "state_method"): ("FAKE", "state_method differs"),
        (*point, "ranks"): ({"1": sample["points"][key]["ranks"]["0"]}, "DP rank set differs"),
        (*rank, "scheduled_requests"): (99, "rank 0: scheduled_requests differs"),
        (*rank, "estimate"): (estimate, "rank 0: estimate differs"),
        (*rank, "samples"): (samples, "rank 0: samples differs"),
    }
    for path, (value, reason) in mismatches.items():
        found = compare(source, _changed(sample, path, value), point_key=key)
        assert (found["status"], found["reasons"]) == ("mismatch", [reason]), path
    # Another grid is a difference of two launches of one list of points only.
    found = compare(source, _changed(sample, ("runtime_grid_digest",), "FAKE"), point_key=key, same_context=False)
    assert found["identity_status"] == "comparable"

    missing = {
        ("reasons",): (["FAKE reason"], "candidate: FAKE reason"),
        ("result_schema",): ({"name": "FAKE", "version": 1}, "candidate: missing supported measurement evidence"),
        ("measurement_protocol",): (None, "candidate: missing supported measurement evidence"),
        ("runtime_run_id",): (None, "candidate: missing independent runtime run identity"),
        ("points",): ({}, "point is missing from reference or candidate"),
        (*point, "reasons"): (["FAKE reason"], "candidate: FAKE reason"),
    }
    for path, (value, reason) in missing.items():
        found = compare(source, _changed(sample, path, value), point_key=key)
        assert (found["status"], found["reasons"]) == ("unestablished", [reason]), path
    found = compare(_changed(source, ("runtime_run_id",), None), sample, point_key=key)
    assert found["reasons"] == ["reference: missing independent runtime run identity"]


def test_the_evidence_of_a_cell_of_two_ranks_holds_each_rank_and_the_slower_time_of_a_point(tmp_path):
    cell = _stand_in_cell(dp=2)
    root = tmp_path / "cell"
    _pod, output_path, payloads = _two_rank_results(root, cell)
    # The second rank names the graph of its samples and the first does not, so the record of one rank is
    # not that of the other.
    for row in payloads[1]["results"]:
        for sample in row["fpms"][0]["samples"]:
            sample["graph"] = 4
    artifact.write_artifacts(output_path, payloads)
    collection = _validate_without_a_plan(cell, root)
    plan = SimpleNamespace(options=SimpleNamespace())

    execution = selfbench_evidence.execution_evidence(
        plan, root / "raw", collection, worker_statement="FAKE workers", cpu_statement="FAKE CPUs"
    )
    assert (execution["status"], execution["warnings"]) == ("qualified", ["FAKE workers", "CPU affinity: FAKE CPUs"])
    assert [rank["dp_rank"] for rank in execution["identity"]] == [0, 1]
    # What two launches share is the engine without the rank that reports it.
    assert execution["identity"][0]["engine"] == execution["identity"][1]["engine"]
    assert "dp_rank" not in execution["identity"][0]["engine"]["layout"]

    measurement = selfbench_evidence.measurement_evidence(root / "raw", collection)
    by_key = {repeatability._point_key(point): point for point in _points("prefill")}
    assert set(measurement["points"]) == set(by_key)
    for key, point in by_key.items():
        found = measurement["points"][key]
        assert set(found["ranks"]) == {"0", "1"}
        times = [_expected_wall_time(point, rank) for rank in (0, 1)]
        assert times[0] != times[1]
        assert found["wall_time_seconds"] == max(times)
        assert found["ranks"]["0"] != found["ranks"]["1"]
    # The protocol is that of the results without the words the request asked with and without the place
    # the pod kept its dataset in.
    protocol = copy.deepcopy(payloads[0]["protocol"])
    assert "requested" in protocol["timing"]
    for block in (protocol["timing"], *protocol["state"].values()):
        block.pop("requested")
    assert protocol["content"]["dataset"].pop("path") == "/fake-cache/fpm_datasets/fake_dataset.json"
    assert measurement["measurement_protocol"] == protocol
    # No sample of the first rank names a graph, and the evidence says that the graphs were not observed.
    assert measurement["unobserved"] == UNOBSERVED

    # A difference in what one rank records of a point is a difference of that rank.
    key = next(iter(by_key))
    other = _changed(measurement, ("runtime_run_id",), "another-run")
    other = _changed(other, ("points", key, "ranks", "1", "scheduled_requests"), 99)
    found = selfbench_evidence.compare_measurements(measurement, other, point_key=key)
    assert (found["status"], found["reasons"]) == ("mismatch", ["rank 1: scheduled_requests differs"])

    # Once every sample of the first rank names its graph as well, the graphs were observed.
    for row in payloads[0]["results"]:
        for sample in row["fpms"][0]["samples"]:
            sample["graph"] = 4
    artifact.write_artifacts(output_path, payloads)
    measurement = selfbench_evidence.measurement_evidence(root / "raw", _validate_without_a_plan(cell, root))
    assert measurement["unobserved"] == ["cpu_affinity", "worker_observations"]


def test_the_dataset_of_two_launches_is_compared_by_what_says_which_text_was_measured(tmp_path):
    _pod, _output_path, payloads = _two_rank_results(tmp_path / "cell", _stand_in_cell(dp=2))
    protocol = payloads[0]["protocol"]
    without = copy.deepcopy(protocol)
    without["content"]["dataset"] = None
    assert selfbench_evidence._resolved_protocol(without)["content"]["dataset"] is None
    record = {
        "path": "/FAKE/cache/one/dataset.json",
        "sha256": "1" * 64,
        "collection_pool": "FAKE pool",
        "conversations": 3,
        "url": "https://example.invalid/dataset.json",
        "downloaded": True,
        "cache_dir": "/FAKE/cache/one",
    }

    def resolved(**changes) -> dict:
        changed = copy.deepcopy(protocol)
        changed["content"]["dataset"] = {**record, **changes}
        return selfbench_evidence._resolved_protocol(changed)

    assert resolved()["content"]["dataset"] == {
        "sha256": "1" * 64,
        "collection_pool": "FAKE pool",
        "conversations": 3,
        "url": "https://example.invalid/dataset.json",
    }
    # Where a pod kept the file and whether its launch downloaded it are of one launch.
    assert resolved(path="/FAKE/cache/two/dataset.json", downloaded=False, cache_dir="/FAKE/cache/two") == resolved()
    for name, value in (("sha256", "2" * 64), ("collection_pool", "x"), ("conversations", 4), ("url", "x")):
        assert resolved(**{name: value}) != resolved(), name


# ---------------------------------------------------------------------------------------------------------------
# The command line
# ---------------------------------------------------------------------------------------------------------------


# The state option of the source plan, and the cached state each launch of the repeat asks for.
STATE_OF_A_REPEAT = [
    # The archive names the cached state that the campaign left to the run, so each launch asks for it by its
    # word.
    pytest.param({}, "real", id="no-state-option"),
    # ``--fpm-state auto`` leaves the state to the run in so many words. The entries of the archive are no
    # second setting beside it, and each launch asks what the campaign asked.
    pytest.param({"fpm_state": "auto"}, "auto", id="state-auto"),
]


@pytest.mark.parametrize(("options", "asked"), STATE_OF_A_REPEAT)
def test_the_command_repeats_an_sglang_campaign_with_the_deployment_inputs_the_campaign_archived(
    monkeypatch, tmp_path, capsys, options, asked
):
    _plan, campaign, checkpoint = _source(monkeypatch, tmp_path, **options)
    archived = json.loads((campaign / "generator-overrides.json").read_text())
    assert archived["K8sConfig"]["k8s_image"] == FAKE_IMAGE
    launches = _launches(monkeypatch)
    arguments = [
        *("--repeatability-source-campaign", str(campaign)),
        *("--repeatability-source-checkpoint", str(checkpoint)),
        *("--repeatability-output-dir", str(tmp_path / "repeat")),
        *("--repeatability-samples", "3"),
    ]

    assert cli.main(arguments) == 0

    printed = json.loads(capsys.readouterr().out)
    assert (len(launches), printed["status"]) == (6, "passed")
    # The archive holds an entry for each state switch although none was written. The comparison reads the
    # protocol as each run resolved it.
    assert archived["K8sConfig"]["extra_env"] == [
        {"name": "DYN_BENCH_KV_WARMUP", "value": "on"},
        {"name": "DYN_BENCH_PREFILL_REAL_SEED", "value": "on"},
    ]
    source_request = json.loads(next(campaign.rglob("request.json")).read_text())
    assert source_request["state"] == {"prefill_prefix": "auto", "decode_context": "auto"}
    assert {json.dumps(launch.request["state"], sort_keys=True) for launch in launches} == {
        json.dumps({"prefill_prefix": asked, "decode_context": asked}, sort_keys=True)
    }
    assert printed == json.loads((tmp_path / "repeat" / repeatability.REPORT_FILENAME).read_text())
    assert printed["execution"]["warnings"] == STATEMENTS
