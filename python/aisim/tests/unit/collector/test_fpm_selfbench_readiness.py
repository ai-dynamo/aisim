# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The readiness check of a collected campaign from the collector's command.

The campaign is the FAKE SGLang campaign of ``test_fpm_selfbench_repeatability``: a prefill cell and a decode
cell on one GPU, collected through the cell loop of the runner on a cluster double. The check reads its
files and launches nothing. Every value is FAKE.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from collector.fpm_forward import cli, planner, readiness, selfbench_evidence
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runner import CHECKPOINT_SCHEMA
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_rules as rules
from collector.fpm_forward.selfbench_api import READER_READINESS, READER_REPEATABILITY
from collector.fpm_forward.sglang_backend import SglangBackend

from .test_fpm_selfbench_repeatability import OVERRIDES, STATEMENTS, WORKERS, _requiring, _source
from .test_fpm_selfbench_validation import POD, _a_synthetic_state, _campaign, _edit_file, _edit_results
from .test_fpm_sglang_host import _options, _plan_inputs
from .test_fpm_sglbench_artifact import _points

pytestmark = pytest.mark.unit

NOT_READY = "inspect preserved evidence and resolve the blocker before an unchanged full collection"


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


def _cell(plan, phase: str):
    return next(cell for cell in plan.cells if cell.workload_kind == phase)


def _entry(checkpoint: Path, cell, edit) -> None:
    """Change the record of ``cell`` in the checkpoint file."""
    _edit_file(checkpoint, lambda document: edit(document["cells"], cell.cell_id))


def test_a_collected_campaign_is_ready_and_its_report_states_what_the_execution_evidence_is(monkeypatch, tmp_path):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    before = {path: path.read_bytes() for path in sorted(tmp_path.rglob("*")) if path.is_file()}

    report = readiness.assess_campaign(campaign, checkpoint)

    assert (report["status"], report["ready_for_full_collection"], report["blockers"]) == ("ready", True, [])
    assert (report["backend"], report["plan_sha256"]) == ("sglang", plan.sha256)
    assert report["scope"] == (
        "sampled native timing readiness of the collected cells; not complete query coverage, repeatability, "
        "runtime memory or serving accuracy"
    )
    # Both statements at the top of the report, and with every cell.
    assert report["execution_evidence"] == {
        "sources": [selfbench_evidence.SOURCE_RESULT_RECORD],
        "statements": STATEMENTS,
    }
    records = json.loads(checkpoint.read_text())["cells"]
    assert [item["cell"] for item in report["selected_cells"]] == [cell.to_dict() for cell in plan.cells]
    for cell, item in zip(plan.cells, report["selected_cells"], strict=True):
        count = len(_points(cell.workload_kind))
        assert (item["status"], item["blockers"], item["warnings"]) == ("ready", [], STATEMENTS)
        assert (item["checkpoint_status"], item["attempt_id"]) == ("passed", records[cell.cell_id]["attempt_id"])
        assert item["raw_artifact_root"] == str(campaign / "cells" / cell.cell_id / "raw")
        assert (item["direct_eligible_points"], item["coverage"]) == (count, "sampled_points_only")
        assert sum(item["native_regime_counts"].values()) == sum(item["formal_regime_counts"].values()) == count
        assert (item["measurement_metric"], item["observed_backend_version"]) == ("wall_time", "0.5.23")
        assert (item["execution"]["status"], item["execution"]["source"]) == ("qualified", "result_record")
        assert {"request.json", "launch.json", "run.sh"} <= {
            Path(file["path"]).name for file in item["launch_evidence"]
        }
        assert item["next_action"].startswith("full collection may proceed; ")
    # The check reads: no file of the campaign is written, and none is added.
    assert {path: path.read_bytes() for path in sorted(tmp_path.rglob("*")) if path.is_file()} == before


def test_a_smoke_campaign_is_checked_by_its_own_folder_and_checkpoint(monkeypatch, tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    plan = build_collection_plan(
        **_plan_inputs(folder, options=_options(fpm_max_gpus=1), generator_overrides=OVERRIDES)
    )
    errors, _records, _pods = _campaign(monkeypatch, folder, plan, OVERRIDES, smoke=True)
    assert errors == []

    report = readiness.assess_campaign(
        folder / "artifacts" / plan.sha256[:16] / "smoke", folder / "checkpoints" / "fpm_forward_smoke.json"
    )

    assert (report["status"], report["ready_for_full_collection"]) == ("ready", True)
    assert [item["status"] for item in report["selected_cells"]] == ["ready", "ready"]


def _not_passed(_campaign: Path, checkpoint: Path, cell) -> None:
    _entry(checkpoint, cell, lambda cells, key: cells[key].update(status="failed"))


def _without_a_record(_campaign: Path, checkpoint: Path, cell) -> None:
    _entry(checkpoint, cell, lambda cells, key: cells.pop(key))


def _with_a_cleanup_error(_campaign: Path, checkpoint: Path, cell) -> None:
    _entry(checkpoint, cell, lambda cells, key: cells[key].update(cleanup_error="FAKE cleanup error"))


def _of_another_attempt(_campaign: Path, checkpoint: Path, cell) -> None:
    _entry(checkpoint, cell, lambda cells, key: cells[key].update(attempt_id="another-attempt"))


def _without_its_result(campaign: Path, _checkpoint: Path, cell) -> None:
    pod = campaign / "cells" / cell.cell_id / "raw" / POD
    (pod / "benchmark.json").rename(pod / "moved.json")


def _of_a_state_no_engine_computed(campaign: Path, _checkpoint: Path, cell) -> None:
    pod = campaign / "cells" / cell.cell_id / "raw" / POD
    _edit_results(pod, _a_synthetic_state("decode_context", "decode"))


NOT_READY_CELLS = {
    "not passed": (
        _not_passed,
        "blocked",
        "current attempt is not passed; inspect or resume saved evidence before collection",
    ),
    "no record": (
        _without_a_record,
        "incomplete",
        "checkpoint has no current attempt identity; inspect existing artifacts before retrying",
    ),
    "cleanup error": (
        _with_a_cleanup_error,
        "blocked",
        "current attempt has unresolved resource cleanup; retain its cleanup error and inspect",
    ),
    "another attempt": (
        _of_another_attempt,
        "incomplete",
        "Collector provenance attempt mismatch: actual=",
    ),
    "no result": (_without_its_result, "incomplete", "/raw holds the result file benchmark.json"),
    "synthetic state": (
        _of_a_state_no_engine_computed,
        "blocked",
        "no direct-eligible timing points; inspect how the cached state of the points was made; "
        "an unchanged full collection is not justified",
    ),
}


@pytest.mark.parametrize("name", list(NOT_READY_CELLS))
def test_a_cell_that_is_not_ready_blocks_the_campaign_and_says_why(monkeypatch, tmp_path, name):
    change, status, blocker = NOT_READY_CELLS[name]
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    decode, prefill = _cell(plan, "decode"), _cell(plan, "prefill")
    change(campaign, checkpoint, decode)

    report = readiness.assess_campaign(campaign, checkpoint)

    by_id = {item["cell"]["cell_id"]: item for item in report["selected_cells"]}
    assert by_id[prefill.cell_id]["status"] == "ready"
    found = by_id[decode.cell_id]
    # A cell that is not ready states both facts as a ready one does.
    assert found["warnings"] == STATEMENTS
    assert (found["status"], len(found["blockers"]), found["next_action"]) == (status, 1, NOT_READY)
    if status == "blocked":
        assert found["blockers"] == [blocker]
    else:
        assert blocker in found["blockers"][0]
    assert (report["status"], report["ready_for_full_collection"]) == ("blocked", False)
    assert report["blockers"] == [f"decode {decode.cell_id}: {found['blockers'][0]}"]


def test_a_campaign_without_a_cell_that_can_be_read_states_what_the_execution_evidence_is(monkeypatch, tmp_path):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    for cell in plan.cells:
        _without_its_result(campaign, checkpoint, cell)

    report = readiness.assess_campaign(campaign, checkpoint)

    assert (report["status"], len(report["blockers"])) == ("blocked", 2)
    assert report["execution_evidence"] == {
        "sources": [selfbench_evidence.SOURCE_RESULT_RECORD],
        "statements": STATEMENTS,
    }
    for item in report["selected_cells"]:
        assert (item["status"], item["warnings"]) == ("incomplete", STATEMENTS)
        assert "execution" not in item
    # What the backend says before a file is read is what the evidence of a cell states.
    backend = SglangBackend()
    assert backend.execution_evidence_basis(plan) == {
        "source": selfbench_evidence.SOURCE_RESULT_RECORD,
        "warnings": STATEMENTS,
    }


def test_the_two_statements_of_a_report_are_these_sentences():
    assert STATEMENTS == [
        "the execution evidence is the record of the result files: an SGLang run writes no observation of its "
        "workers, and the reports read the engine block and the checks that each rank result records",
        "CPU affinity: the CPUs the processes of the cell ran on were not recorded: an SGLang run writes no "
        "observation of its CPU affinity; for a cell on Slurm the count of CPUs allocated on each node is recorded "
        "and checked against --fpm-slurm-cpus-per-task before the cell starts, so a CPU policy of the plan is "
        "what the job asked of Slurm and nothing shows that the binding held",
    ]


def test_an_observation_the_backend_requires_and_the_results_do_not_hold_blocks_every_cell(monkeypatch, tmp_path):
    _plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    _requiring(monkeypatch, rules.FEATURE_WORKER_OBSERVATION)

    report = readiness.assess_campaign(campaign, checkpoint)

    assert report["status"] == "blocked"
    for item in report["selected_cells"]:
        assert (item["status"], item["execution"]["status"]) == ("blocked", "incomplete")
        assert item["blockers"] == ["the observations of the workers are required, and the result files hold none"]
        assert WORKERS not in item["warnings"]
    assert report["execution_evidence"]["statements"] == STATEMENTS[1:]


def test_execution_evidence_that_contradicts_the_plan_blocks_the_cell(monkeypatch, tmp_path):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    decode = _cell(plan, "decode")
    of_the_files = SglangBackend.execution_evidence

    # SGLang's evidence holds no failure: what contradicts the plan is refused when the cell is validated.
    # A backend whose evidence can contradict the plan is stood in for.
    def contradicted(backend, of_plan, cell, raw_root, collection, **keywords):
        evidence = of_the_files(backend, of_plan, cell, raw_root, collection, **keywords)
        if cell.cell_id == decode.cell_id:
            evidence.update(status="failed", failures=["FAKE: the engine ran another graph than the plan names"])
            evidence["warnings"] = [*evidence["warnings"], "FAKE: a warning of this cell alone"]
        return evidence

    monkeypatch.setattr(SglangBackend, "execution_evidence", contradicted)
    report = readiness.assess_campaign(campaign, checkpoint)

    assert report["status"] == "blocked"
    assert report["blockers"] == [f"decode {decode.cell_id}: FAKE: the engine ran another graph than the plan names"]
    # What the evidence of one cell warns of beyond the statements of every cell is stated with that cell.
    by_phase = {item["cell"]["workload_kind"]: item["warnings"] for item in report["selected_cells"]}
    assert by_phase == {"prefill": STATEMENTS, "decode": [*STATEMENTS, "FAKE: a warning of this cell alone"]}
    assert report["execution_evidence"]["statements"] == STATEMENTS


@pytest.mark.parametrize("status", ["failed", "incomplete"])
def test_execution_evidence_that_is_not_qualified_blocks_the_cell_also_without_a_reason(monkeypatch, tmp_path, status):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    decode = _cell(plan, "decode")
    of_the_files = SglangBackend.execution_evidence

    def unqualified(backend, of_plan, cell, raw_root, collection, **keywords):
        evidence = of_the_files(backend, of_plan, cell, raw_root, collection, **keywords)
        if cell.cell_id == decode.cell_id:
            evidence.update(status=status)
        return evidence

    monkeypatch.setattr(SglangBackend, "execution_evidence", unqualified)
    report = readiness.assess_campaign(campaign, checkpoint)

    assert [item["status"] for item in report["selected_cells"]] == ["ready", "blocked"]
    assert report["blockers"] == [
        f"decode {decode.cell_id}: the execution evidence of the cell is {status} and gives no reason; inspect "
        "the result files of the cell before an unchanged full collection"
    ]


def test_the_check_reads_the_campaigns_its_backend_names_and_sends_any_other_to_the_guided_check(monkeypatch, tmp_path):
    _plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    row = rules.CAPABILITIES["features"][rules.FEATURE_CAMPAIGN_READER]
    with monkeypatch.context() as patch:
        patch.setitem(
            rules.CAPABILITIES["features"], rules.FEATURE_CAMPAIGN_READER, {**row, "values": [READER_REPEATABILITY]}
        )
        with pytest.raises(ValueError) as refused:
            readiness.assess_campaign(campaign, checkpoint)
        assert str(refused.value) == row["message"].format(value=READER_READINESS)

    # The campaign of a backend that is not in the registry: vLLM's, and one whose saved plan no reader of
    # a campaign loads. The check says so itself, before the plan is loaded.
    other = tmp_path / "other"
    other.mkdir()
    saved = build_collection_plan(**_plan_inputs(other, backend="vllm")).to_dict()
    for backend in ("vllm", "trtllm"):
        (other / "collection-plan.json").write_text(json.dumps({**saved, "backend": backend}))
        with pytest.raises(ValueError) as refused:
            readiness.assess_campaign(other, checkpoint)
        assert str(refused.value) == (
            f"the readiness check of python -m collector.fpm_forward reads no campaign of --backend {backend}: it "
            "reads a campaign of --backend sglang; a campaign of --backend vllm is checked with aisim onboard "
            "collect-fpm --check-readiness, which holds the campaign to its onboarding request and to the "
            "runtime memory"
        )


@pytest.mark.parametrize(
    "change",
    [
        lambda document: document.update(plan_sha256="0" * 64),
        lambda document: document.update(schema="FAKE"),
        lambda document: document.update(cells=[]),
    ],
)
def test_a_checkpoint_of_another_campaign_is_refused(monkeypatch, tmp_path, change):
    _plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    assert json.loads(checkpoint.read_text())["schema"] == CHECKPOINT_SCHEMA
    _edit_file(checkpoint, change)

    with pytest.raises(ValueError) as refused:
        readiness.assess_campaign(campaign, checkpoint)
    assert str(refused.value) == "readiness source checkpoint does not match its campaign"


def _arguments(campaign: Path, checkpoint: Path) -> list[str]:
    return ["--readiness-source-campaign", str(campaign), "--readiness-source-checkpoint", str(checkpoint)]


def test_the_command_prints_the_report_and_exits_with_whether_the_campaign_is_ready(monkeypatch, tmp_path, capsys):
    plan, campaign, checkpoint = _source(monkeypatch, tmp_path)

    # Neither a model nor a system is named: the campaign holds its plan.
    assert cli.main(_arguments(campaign, checkpoint)) == 0
    assert json.loads(capsys.readouterr().out) == readiness.assess_campaign(campaign, checkpoint)

    _not_passed(campaign, checkpoint, _cell(plan, "decode"))
    assert cli.main(_arguments(campaign, checkpoint)) == 1
    printed = json.loads(capsys.readouterr().out)
    assert (printed["status"], len(printed["blockers"])) == ("blocked", 1)


def test_the_command_refuses_half_of_its_options_another_command_beside_them_and_a_campaign_it_does_not_read(
    monkeypatch, tmp_path, capsys
):
    _plan, campaign, checkpoint = _source(monkeypatch, tmp_path)
    both = _arguments(campaign, checkpoint)
    repeat = [
        *("--repeatability-source-campaign", str(campaign)),
        *("--repeatability-source-checkpoint", str(checkpoint)),
        *("--repeatability-output-dir", str(tmp_path / "repeat")),
    ]
    other = tmp_path / "other"
    other.mkdir()
    (other / "collection-plan.json").write_text(
        json.dumps(build_collection_plan(**_plan_inputs(other, backend="vllm")).to_dict())
    )
    refused = {
        tuple(both[:2]): "the readiness check requires --readiness-source-campaign and --readiness-source-checkpoint",
        tuple(both[2:]): "the readiness check requires --readiness-source-campaign and --readiness-source-checkpoint",
        (*both, *repeat): "the readiness check and repeatability are separate commands; give the options of one",
        tuple(_arguments(other, checkpoint)): "reads no campaign of --backend vllm: it reads a campaign of "
        "--backend sglang; a campaign of --backend vllm is checked with aisim onboard collect-fpm "
        "--check-readiness",
    }
    for arguments, message in refused.items():
        with pytest.raises(SystemExit) as stopped:
            cli.main(list(arguments))
        assert stopped.value.code == 2
        assert message in " ".join(capsys.readouterr().err.split())
    assert not (tmp_path / "repeat").exists()
