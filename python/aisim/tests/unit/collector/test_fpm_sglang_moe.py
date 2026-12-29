# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The dataset record of a result file (FAKE_DATASET) has the key names of ai-dynamo/dynamo
# (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/instrumented_scheduler.py at
# b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""MoE cells of an SGLang self-benchmark collection, seen from the host.

One packaged MoE model is planned on one and two GPUs through the functions of the entry point, with the TEP
preset or with the default preset, which also plans the DEP cell of two data-parallel ranks and the pure TP
cell of two tensor-parallel ranks. Its capability, the memory estimate of each topology and its backend policy
are therefore the ones a user gets. The request of a cell is derived as the cell loop of the runner derives
it. In a campaign the cells are rendered by the host with the real Generator, a cluster double leaves the
result files of a run of the request that was staged for it, and the validation of the host, the row builder
and the table writer read them.

A result is held against its cell in three steps: the contract validator holds it to the request it echoes,
with SGLang's rules; the evidence check of the backend holds that request to the request file of the cell
folder and to the cell; and the provenance file of the pod holds the attempt. The rules that hold what SGLang
resolved for a cell of a dense plan have their tests here too, beside those of a MoE plan: one packaged dense
model is planned the same way, with a one-GPU cell and a TP cell of two GPUs.

So has the rule that holds the dtype of the engine's KV pool against the KV-cache label of the cell: both
models are planned with bfloat16 cells, with fp8 cells and with both. No engine stored a KV cache for them.
For the labels nvfp4 and int8, which no plan carries, a planned cell is relabelled.

No SGLang, no GPU and no cluster are involved, and a fixture counts every attempt to open a network
connection. Every result file is a FAKE of ``test_fpm_sglbench_artifact.py``: its times were typed in and
never measured, and the dataset it names was never read. That holds for the two rank files of a DEP cell and
for the file of a pure TP cell too: no launcher run with DP attention or with pure TP produced them. The
writer of the pod refuses a result that the contract validator refuses, so a result that the host must refuse
is a written one that was changed on disk.
"""

from __future__ import annotations

import collections
import copy
import dataclasses
import hashlib
import json
import shlex
import socket
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from collector.fpm_forward import cli, planner, runner, selfbench_host
from collector.fpm_forward.database import aggregate_cell
from collector.fpm_forward.entry import resolve_inputs
from collector.fpm_forward.native_artifact import (
    SglangPointsSource,
    _InvalidGlmMeasurement,
    plan_is_moe,
    plan_points_source,
    validate_native_collection,
)
from collector.fpm_forward.runtime import selfbench_artifact as core_artifact
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_artifact as artifact
from collector.fpm_forward.runtime import sglbench_content as content
from collector.fpm_forward.runtime import sglbench_rules as rules
from collector.fpm_forward.runtime_memory import saved_plan_identity
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME
from collector.fpm_forward.selfbench_registry import selfbench_backend
from collector.fpm_forward.types import ParallelTopology
from collector.model_cases import build_collection_case_plan

from .test_fpm_sglbench_artifact import (
    POD_SGLANG_VERSION,
    _cell_documents,
    _engine,
    _points,
    _protocol,
    _rank_artifacts,
    _run_points,
)

pytestmark = pytest.mark.unit

MODEL = "Qwen/Qwen3-30B-A3B"
SYSTEM = "h200_sxm"
FAKE_IMAGE = "example.invalid/sglang:test"
# AISim's data holds the operator tables of this SGLang version for the system, so the planner gets a memory
# estimate for it.
LABEL_WITH_TABLES = "0.5.21"
BACKEND = selfbench_backend("sglang")
# The attempt of every cell folder that a test writes itself: the provenance file and the request name it.
ATTEMPT = "attempt"
refusal = selfbench_host.refusal

# What a text run records about its dataset in the protocol block of a result, and what the host hands on of
# it with the warm-up record of a decode cell: the four keys of Dynamo's vLLM self-benchmark. Every value is
# FAKE.
FAKE_DATASET = {
    "path": "/models/fpm_datasets/fake-conversations.json",
    "sha256": "0123456789abcdef" * 4,
    "collection_pool": "conversation_sha256_even",
    "conversations": 3,
}
# What the FAKE pod of a cell records of its KV cache beside the label, by the KV-cache label of the cell: the
# argument SGLang resolves for the command of the cell and the text of the torch dtype of its KV pool. Typed
# here on their own.
KV_CACHE_OF_A_LABEL = {
    "bfloat16": {"argument": "auto", "stored_dtype": "torch.bfloat16"},
    "fp8": {"argument": "fp8_e4m3", "stored_dtype": "torch.float8_e4m3fn"},
}


@pytest.fixture(autouse=True)
def _no_git_and_no_network(monkeypatch):
    """Plan without a git checkout, and fail the test when anything tries to open a network connection."""
    attempts = []

    def refuse(*arguments, **_keywords):
        attempts.append(arguments[-1] if arguments else None)
        raise OSError("this suite has no network")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    yield
    assert attempts == []


def _arguments(*extra: str, presets: tuple[str, ...] = ("tep",)) -> list[str]:
    """What a user passes to ``python -m collector.fpm_forward`` for the MoE cells of one and two GPUs.

    ``presets`` are the values of ``--fpm-parallel-presets``. Without one the option is left out and the
    default preset applies, which plans the one-GPU cell, the DEP cell, the pure TP cell and the TEP cell.
    """
    return [
        *("--backend", "sglang", "--model-path", MODEL, "--gpu", SYSTEM),
        *("--fpm-max-gpus", "2", "--fpm-gpu-counts", "1", "2"),
        *(("--fpm-parallel-presets", *presets) if presets else ()),
        *("--fpm-prefill-cudagraph-policy", "runtime"),
        *("--fpm-runtime-backend-version", POD_SGLANG_VERSION, "--fpm-backend-version", LABEL_WITH_TABLES),
        *("--generator-set", f"K8sConfig.k8s_image={FAKE_IMAGE}"),
        *extra,
    ]


def _resolved(*extra: str, presets: tuple[str, ...] = ("tep",)):
    """The plan and the deployment inputs as the entry point resolves them (cli.py ``main``)."""
    arguments = cli._parser().parse_args(_arguments(*extra, presets=presets))
    case_plan = build_collection_case_plan(
        backend=arguments.backend,
        model_path=arguments.model_path,
        model_architecture=arguments.model_architecture,
        gpu_type=arguments.gpu,
        sm_version=arguments.sm,
        model_cases_path=arguments.model_cases,
    )
    return resolve_inputs(arguments, case_plan)


def _cell(plan, phase: str, strategy: str):
    (cell,) = [cell for cell in plan.cells if cell.workload_kind == phase and cell.parallel_strategy == strategy]
    return cell


def _request(plan, cell) -> dict:
    """The request of the attempt ``ATTEMPT`` of ``cell``, as the cell loop of the runner derives it: the rule on
    the entries of the operator, then the request values, then the request."""
    entries = selfbench_host.operator_entries(BACKEND, plan, cell, {})
    values = selfbench_host.request_values(
        plan, cell, entries.generator_overrides, smoke=False, entries=entries.request_values
    )
    return selfbench_host.build_request(plan, cell, values, attempt_id=ATTEMPT)[0]


def _planned(plan, cell) -> int:
    """How many points a FAKE run of ``cell`` measures: those that the request of the cell plans on the FAKE rank."""
    return len(_run_points(_request(plan, cell)))


def _with_points(request: dict, points_file: dict | None) -> dict:
    """``request`` with the points of ``points_file``, or with the generated grid for None.

    The points block of a request holds the text of a points file with the digest of that text, or neither.
    """
    changed = copy.deepcopy(request)
    if points_file is None:
        changed["workload"]["points"].update(source="generated", sha256=None, manifest=None)
    else:
        text = json.dumps(points_file)
        changed["workload"]["points"].update(source="manifest", sha256=_digest(text), manifest=text)
    return changed


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _results(cell, request: dict, points: list[dict] | None = None, **extra) -> list[dict]:
    """The rank results of a complete FAKE run of ``request`` for ``cell``: one per data-parallel rank, whatever
    the TP size. Without ``points`` they are the points that the request plans on the FAKE rank.

    The run resolved what the request asks for. A request of a model with expert layers is answered with
    dataset text, and the protocol block then names ``FAKE_DATASET``. ``extra`` replaces arguments of the
    writer's ``build_rank_artifact``.
    """
    phase = cell.workload_kind
    points = _run_points(request) if points is None else points
    if request["target"]["model"]["has_expert_layers"] and "protocol" not in extra:
        extra["protocol"] = _protocol(request, points)
        extra["protocol"]["content"]["dataset"] = dict(FAKE_DATASET)
    return _rank_artifacts(phase, points, dp=cell.topology.dp, request=request, **extra)


def _pod(root: Path, plan, cell, request: dict) -> Path:
    """The cell folder ``root`` of a collected cell without its result files. Returns its pod folder.

    The pod folder holds the provenance file the collector writes, and the cell folder the request file and the
    record of the launch of ``request``, as the render of a cell writes them.
    """
    pod = root / "raw" / "pod-0"
    pod.mkdir(parents=True)
    provenance = {
        "schema_name": "aic_fpm_collector_provenance",
        "schema_version": 1,
        "cell_id": cell.cell_id,
        "plan_sha256": plan.sha256,
        "attempt_id": ATTEMPT,
        "runtime": {"backend": "sglang", "backend_version": POD_SGLANG_VERSION},
    }
    (pod / "collector-provenance.json").write_text(json.dumps(provenance))
    _cell_documents(root, request)
    return pod


def _collected(root: Path, plan, cell, *, points=None, request: dict | None = None, **extra) -> Path:
    """Write the cell folder ``root`` of a collected cell of ``plan`` and return its pod folder.

    The run is that of ``request``, and without one that of the request of ``cell``. The result files are
    written as the launcher writes them: the rank files and the merged file. ``points`` and ``extra`` are
    those of ``_results``.
    """
    request = _request(plan, cell) if request is None else request
    pod = _pod(root, plan, cell, request)
    artifact.write_artifacts(str(pod / "benchmark.json"), _results(cell, request, points, **extra))
    return pod


def _rank_file(pod: Path, rank: int) -> Path:
    return Path(core_artifact.rank_output_path(str(pod / "benchmark.json"), rank))


def _edit_file(path: Path, edit) -> None:
    """Change the JSON document of ``path`` on disk."""
    document = json.loads(path.read_text())
    edit(document)
    path.write_text(json.dumps(document))


def _edit_results(pod: Path, cell, edit, ranks=None) -> None:
    """Change the rank results of ``cell`` in ``pod`` on disk with ``edit``: those of ``ranks``, or all of them.

    The merged file is left as it was written: the host holds the rank files before it reads the merged one.
    """
    for rank in range(cell.topology.dp) if ranks is None else ranks:
        _edit_file(_rank_file(pod, rank), edit)


def _validate(plan, cell, root: Path, **keywords):
    """Validate as the runner and the row builder do: with the backend of the plan, what it says of the model
    and where it takes its points from."""
    keywords.setdefault("expected_moe", plan_is_moe(plan))
    keywords.setdefault("expected_points", plan_points_source(plan))
    return validate_native_collection(
        cell,
        root / "raw",
        expected_plan_sha256=plan.sha256,
        expected_attempt_id=ATTEMPT,
        expected_backend="sglang",
        **keywords,
    )


def _refused(call) -> str:
    """The text with which ``call`` refuses a cell folder whose files are there and contradict the cell: the
    error on which a resume fails a passed cell (runner.py, the refresh of a passed cell)."""
    with pytest.raises(ValueError) as refused:
        call()
    assert type(refused.value) is _InvalidGlmMeasurement
    return str(refused.value)


def _refused_plainly(call) -> str:
    """The text with which ``call`` refuses a cell folder whose files are absent or cannot be read: a plain
    ``ValueError``, on which a resume leaves a passed cell passed."""
    with pytest.raises(ValueError) as refused:
        call()
    assert type(refused.value) is ValueError
    return str(refused.value)


def _refusals_of_every_reader(plan, cell, root: Path) -> set[str]:
    """The texts with which every reader of a collected cell refuses the cell folder ``root``.

    The readers are the validation as the cell loop and the row builder call it, the row builder, the summary
    the runner keeps of a cell, and the validation and the summary of a caller without a plan.
    """
    raw = root / "raw"
    calls = (
        lambda: _validate(plan, cell, root),
        lambda: aggregate_cell(plan, cell, root, expected_attempt_id=ATTEMPT),
        lambda: runner._runtime_collection_summary(cell, raw, backend="sglang", is_moe=plan_is_moe(plan)),
        lambda: _validate(plan, cell, root, expected_moe=None),
        lambda: runner._runtime_collection_summary(cell, raw, backend="sglang"),
    )
    return {_refused(call) for call in calls}


def _contract_refusal(cell, pod: Path, problem: str, rank: int = 0) -> str:
    """The text of the host when the contract validator refuses rank result ``rank`` of ``cell`` for ``problem``."""
    return refusal("contract", cell_id=cell.cell_id, folder=pod, error=f"rank results[{rank}]: {problem}")


def _evidence_refusal(cell, pod: Path, name: str, **values) -> str:
    """The text of the refusal ``name`` of the evidence check of the backend, as the host words it for ``cell``."""
    return refusal("evidence", cell_id=cell.cell_id, folder=pod, error=refusal(name, **values))


def _no_such_row(row: dict) -> str:
    """What the contract validator says of a result whose ``checks[]`` lacks ``row``.

    It runs SGLang's rules over the engine block again, and every row they give must be a row of the result.
    A row is shown as its JSON with sorted keys, cut after 200 characters.
    """
    text = json.dumps(row, sort_keys=True)
    shown = text if len(text) <= 200 else f"{text[:200]}... ({len(text)} characters)"
    return f"result.checks: holds no row equal to {shown}, which the rules give for the engine block"


# ---------------------------------------------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------------------------------------------


def test_the_default_preset_of_the_moe_model_plans_a_single_a_dep_a_pure_tp_and_a_tep_cell(monkeypatch, capsys):
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", MODEL)
    arguments = _arguments("--plan-only", presets=())
    assert "--fpm-parallel-presets" not in arguments

    assert cli.main(arguments) == 0

    printed = json.loads(capsys.readouterr().out)
    # Per phase: the one-GPU cell, then on two GPUs the DEP cell (one GPU and one expert-parallel rank per
    # data-parallel rank), the pure TP cell (a slice of every expert on each tensor-parallel rank) and the TEP
    # cell (one expert-parallel rank per tensor-parallel rank).
    per_phase = [
        ("single", {"tp": 1, "pp": 1, "dp": 1, "moe_tp": 1, "moe_ep": 1, "cp": 1}),
        ("dep", {"tp": 1, "pp": 1, "dp": 2, "moe_tp": 1, "moe_ep": 2, "cp": 1}),
        ("pure_tp", {"tp": 2, "pp": 1, "dp": 1, "moe_tp": 2, "moe_ep": 1, "cp": 1}),
        ("tep", {"tp": 2, "pp": 1, "dp": 1, "moe_tp": 1, "moe_ep": 2, "cp": 1}),
    ]
    assert [(cell["workload_kind"], cell["parallel_strategy"], cell["topology"]) for cell in printed["cells"]] == [
        (phase, strategy, topology) for phase in ("prefill", "decode") for strategy, topology in per_phase
    ]
    assert [(topology["strategy"], topology["dp"]) for topology in printed["topologies"]] == [
        ("single", 1),
        ("dep", 2),
        ("pure_tp", 1),
        ("tep", 1),
    ]
    # Memory admission estimated the four topologies for this backend and found each below the capacity of one
    # GPU. A rank of each two-GPU cell holds half of the expert weights, as half of the experts or as half of
    # every expert, so it needs less than the one-GPU cell.
    admission = printed["topology_memory_admission"]
    assert [(decision["topology"]["dp"], decision["disposition"]) for decision in admission] == [
        (1, "admitted"),
        (2, "admitted"),
        (1, "admitted"),
        (1, "admitted"),
    ]
    single, dep, pure_tp, tep = (decision["estimates"][0] for decision in admission)
    for two_gpu_cell in (dep, pure_tp, tep):
        assert 0 < two_gpu_cell["estimated_non_kv_bytes"] < single["estimated_non_kv_bytes"]
    assert single["estimated_non_kv_bytes"] < single["gpu_capacity_bytes"]
    assert (printed["counts"]["memory_rejected_topologies"], printed["counts"]["memory_unknown_topologies"]) == (0, 0)
    identity = saved_plan_identity(printed)
    assert (identity.backend, identity.sha256, len(identity.cells)) == ("sglang", printed["sha256"], 8)
    # The one-GPU and the TEP cells are the cells of the plan with the TEP preset.
    tep_plan, _overrides = _resolved()
    assert {cell.cell_id for cell in tep_plan.cells} == {
        cell["cell_id"] for cell in printed["cells"] if cell["parallel_strategy"] in ("single", "tep")
    }


def test_the_pure_tp_preset_and_the_tep_and_dep_presets_share_out_the_cells_of_the_default_preset():
    default_plan, _overrides = _resolved(presets=())

    def cells_of_the_default_plan(*strategies: str) -> list:
        return [cell for cell in default_plan.cells if cell.parallel_strategy in strategies]

    # --fpm-parallel-presets pure_tp: the one-GPU cell and the pure TP cell of each phase.
    pure_tp_plan, _overrides = _resolved(presets=("pure_tp",))
    assert list(pure_tp_plan.cells) == cells_of_the_default_plan("single", "pure_tp")
    # --fpm-parallel-presets tep dep: every other cell, which is what the default preset planned before pure TP
    # was admitted for this backend.
    tep_and_dep_plan, _overrides = _resolved(presets=("tep", "dep"))
    assert list(tep_and_dep_plan.cells) == cells_of_the_default_plan("single", "dep", "tep")
    # The cells are the same cells under each choice of presets, with the same ids, and each choice is another
    # plan.
    assert len({default_plan.sha256, pure_tp_plan.sha256, tep_and_dep_plan.sha256}) == 3


# ---------------------------------------------------------------------------------------------------------------
# Validation of one cell
# ---------------------------------------------------------------------------------------------------------------


def test_the_files_of_one_data_parallel_rank_are_no_result_of_a_dep_cell(tmp_path):
    plan, _overrides = _resolved()
    tep = _cell(plan, "decode", "tep")
    # The DEP cell of the same two GPUs, under the id of the TEP cell: two data-parallel ranks.
    dep = dataclasses.replace(
        tep, parallel_strategy="dep", topology=ParallelTopology(tp=1, pp=1, dp=2, moe_tp=1, moe_ep=2, cp=1)
    )
    pod = _collected(tmp_path, plan, tep)

    assert len(_validate(plan, tep, tmp_path).points) == _planned(plan, tep)
    # The files are asked for by the names of the ranks of the cell, and the second rank left none.
    assert _refused_plainly(lambda: _validate(plan, dep, tmp_path)) == refusal(
        "missing_rank", path=_rank_file(pod, 1), cell_id=dep.cell_id, ranks=2
    )


# ---------------------------------------------------------------------------------------------------------------
# What the pod recorded, held against the cell
# ---------------------------------------------------------------------------------------------------------------

# The sentence of SGLang's rule for a result of a model with expert layers that did not send dataset text
# (runtime/sglbench_rules.py ``protocol_refusal``), as the contract validator gives it. The braces take the
# content word the result holds. Typed here on its own.
_NOT_TEXT = (
    "result.protocol: native SGLang rank artifact of a MoE plan did not send dataset text: "
    "expected protocol.content.source 'dataset_text', found {}"
)
# What the contract validator says of the block of SGLang's sizes (``engine.native``) when a size is no size.
_NO_ATTENTION_DP_SIZE = "result.engine.native: attn_dp_size is required"
_NO_EXPERT_PARALLEL_SIZE = (
    "result.engine.native: moe must be null or a mapping whose ep_size is a whole number of at least 1"
)


def _says(problem: str):
    """A refusal of the contract validator that is the same for every cell."""
    return lambda _cell: problem


def _native(**sizes):
    """The change of a rank result whose engine resolved other sizes than its cell asks for.

    ``sizes`` replace keys of ``engine.native``, which holds what SGLang resolved under SGLang's names. The
    six sizes of ``engine.layout`` stay those of the request, so SGLang's rules alone tell the run from one of
    the cell.
    """
    return lambda result: result["engine"]["native"].update(sizes)


def _layout(detail: str, tp_size: object, attn_dp_size: object, ep_size: object):
    """The refusal of a result whose engine resolved these three sizes: the failing row of SGLang's layout rule
    (runtime/sglbench_rules.py ``layout_check``) is not among its checks.

    The row names the four sizes of the cell the rule reads, the three sizes SGLang resolved (``ep_size`` is
    None for a pod that found no expert layers) and ``detail``, the sentence of the rule. Typed here on its own.
    """

    def problem(cell) -> str:
        sizes = cell.topology
        row = {
            "rule": "layout",
            "verdict": "fail",
            "requested": {"tp": sizes.tp, "dp": sizes.dp, "moe_tp": sizes.moe_tp, "moe_ep": sizes.moe_ep},
            "resolved": {"tp_size": tp_size, "attn_dp_size": attn_dp_size, "ep_size": ep_size},
            "detail": detail,
        }
        return _no_such_row(row)

    return problem


def _no_expert_layers_found(result: dict) -> None:
    """What a pod records whose SGLang finds no expert count in the model config: no expert layers in the model
    and no block of expert-parallel sizes."""
    result["engine"]["model"]["has_expert_layers"] = False
    result["engine"]["native"]["moe"] = None


def _seeded_ids(result: dict) -> None:
    """A result that says its prompts were seeded token ids."""
    result["protocol"]["content"].update(source="seeded_token_ids", dataset=None)


# name: (the strategy of the cell, the change of each rank result on disk, the refusal of the contract validator)
DIFFERS_FROM_THE_CELL = {
    # The prompts were seeded token ids, although the request is for a model with expert layers.
    "seeded-ids": ("single", _seeded_ids, _says(_NOT_TEXT.format("'seeded_token_ids'"))),
    "no-content-block": (
        "single",
        lambda result: result["protocol"].pop("content"),
        _says("result.protocol.content: is required"),
    ),
    # The pod found no expert layers, although the plan's config has them, and sent text all the same.
    "text-without-expert-layers": (
        "single",
        _no_expert_layers_found,
        _layout("ep_size must be 1, and the pod found no expert layers in the model", 1, 1, None),
    ),
    # The command reached the pod without --ep-size: every rank holds a slice of every expert. That is the layout
    # of the pure TP cell of the same GPUs, which the launcher accepts, and it is no result of the TEP cell.
    "tep-without-the-expert-parallel-size": (
        "tep",
        _native(moe={"ep_size": 1}),
        _layout("ep_size must be 2, SGLang resolved 1", 2, 1, 1),
    ),
    "single-on-two-ranks": ("single", _native(tp_size=2), _layout("tp_size must be 1, SGLang resolved 2", 2, 1, 1)),
    # True equals 1 and is no size.
    "a-bool": ("single", _native(moe={"ep_size": True}), _says(_NO_EXPERT_PARALLEL_SIZE)),
    # The attention-DP size of a cell with one data-parallel rank must be 1. A pod of the TEP cell that ran DP
    # attention ran another cell on the same GPUs.
    "tep-run-with-dp-attention": (
        "tep",
        _native(attn_dp_size=2),
        _layout("attn_dp_size must be 1, SGLang resolved 2", 2, 2, 2),
    ),
    # A block without the key is no record of one rank: the launcher writes the size into every result file,
    # with 1 for a run without DP attention.
    "tep-without-an-attention-dp-size": (
        "tep",
        lambda result: result["engine"]["native"].pop("attn_dp_size"),
        _says(_NO_ATTENTION_DP_SIZE),
    ),
    # The DEP cell of two ranks. SGLang's tp_size counts both ranks, so the sizes of the cell are 2, 2 and 2.
    # The command reached the pod without --attn-dp-size: two tensor-parallel ranks of one scheduler group.
    "dep-run-without-dp-attention": (
        "dep",
        _native(attn_dp_size=1),
        _layout("attn_dp_size must be 2, SGLang resolved 1", 2, 1, 2),
    ),
    # A block without the key holds no attention-DP size, in a DEP cell as in any other.
    "dep-without-an-attention-dp-size": (
        "dep",
        lambda result: result["engine"]["native"].pop("attn_dp_size"),
        _says(_NO_ATTENTION_DP_SIZE),
    ),
    "dep-without-the-expert-parallel-size": (
        "dep",
        _native(moe={"ep_size": 1}),
        _layout("ep_size must be 2, SGLang resolved 1", 2, 2, 1),
    ),
    # The sizes as vLLM writes them for the cell: one tensor-parallel rank in each data-parallel rank.
    "dep-with-the-tensor-parallel-size-of-one-rank": (
        "dep",
        _native(tp_size=1),
        _layout("tp_size must be 2, SGLang resolved 1", 1, 2, 2),
    ),
    # The pure TP cell of two GPUs, for which SGLang resolves 2, 1 and 1. The command reached the pod with the
    # --ep-size of the TEP cell: one expert-parallel rank per tensor-parallel rank. The launcher accepts that
    # layout too, so this comparison alone tells the two cells apart.
    "pure-tp-run-with-the-expert-parallel-size-of-the-tep-cell": (
        "pure_tp",
        _native(moe={"ep_size": 2}),
        _layout("ep_size must be 1, SGLang resolved 2", 2, 1, 2),
    ),
}


@pytest.mark.parametrize("name", list(DIFFERS_FROM_THE_CELL))
def test_a_moe_result_that_differs_from_its_cell_is_refused(tmp_path, name):
    strategy, change, problem = DIFFERS_FROM_THE_CELL[name]
    phase = "decode"
    # The DEP cell and the pure TP cell are cells of the plan with the default preset.
    plan, _overrides = _resolved(presets=()) if strategy in ("dep", "pure_tp") else _resolved()
    assert plan_is_moe(plan) is True
    cell = _cell(plan, phase, strategy)
    pod = _collected(tmp_path, plan, cell)
    assert len(_validate(plan, cell, tmp_path).points) == _planned(plan, cell)

    # One file per data-parallel rank, each with the same change.
    _edit_results(pod, cell, change)

    # The validation, the row builder and the summary the runner keeps refuse the files with one text, and so
    # does a caller without a plan: the rules of the backend are run over every result, whatever the caller
    # says of the model.
    assert _refusals_of_every_reader(plan, cell, tmp_path) == {_contract_refusal(cell, pod, problem(cell))}


def test_the_text_source_the_validator_expects_is_the_one_the_content_plan_writes():
    # The host validator holds the result of a model with expert layers to the word of the contract for dataset
    # text, through the rules of the backend (runtime/sglbench_rules.py ``protocol_refusal``). The content plan
    # has a name of its own for a run of dataset text, and a result carries the word of the contract for it.
    assert content.CONTENT_TEXT_CHAINS == "dataset_text_chains"
    assert content.content_word(content.CONTENT_TEXT_CHAINS) == contract.CONTENT_DATASET_TEXT == "dataset_text"


# ---------------------------------------------------------------------------------------------------------------
# What the pod recorded, held against the cell of a dense plan
# ---------------------------------------------------------------------------------------------------------------

# A packaged model without expert layers. Its plan holds tensor-parallel cells only.
DENSE_MODEL = "Qwen/Qwen3-0.6B"


def _dense_plan():
    """The plan of the dense model on one and two GPUs: per phase the one-GPU cell and the TP cell of two GPUs.

    The model is given once more after the one of ``_arguments``, and the parser keeps the last. No preset is
    named: the default preset of a dense model is tensor parallelism.
    """
    plan, _overrides = _resolved("--model-path", DENSE_MODEL, presets=())
    assert (plan.model_path, plan_is_moe(plan)) == (DENSE_MODEL, False)
    cells = [(cell.workload_kind, cell.parallel_strategy, cell.topology.tp, cell.topology.dp) for cell in plan.cells]
    assert cells == [
        (phase, strategy, tp, 1) for phase in ("prefill", "decode") for strategy, tp in (("single", 1), ("tp", 2))
    ]
    return plan


def _as_run_without_expert_layers(_plan, _cell) -> dict:
    """The keywords of ``_collected`` for the files of a pod that finds no expert layers, as the plan of a dense
    model finds none: the run of the request as it is, with seeded token ids."""
    return {}


def _as_run_with_expert_layers_found(plan, cell) -> dict:
    """The keywords of ``_collected`` for the files of a pod whose launcher finds expert layers where the plan
    finds none.

    The launcher looks up six config keys (sglbench_compat.py, ``EXPERT_KEYS``) and the plan reads three counts
    (capabilities.py, ``_is_moe``). Such a pod sends dataset text and records a block of expert-parallel sizes
    with the size SGLang resolved: 1 for the command of a dense cell, which has no ``--ep-size``. The rule on
    expert layers gives such a run the verdict ``adjusted``, and the writer of the pod takes it.
    """
    request = _request(plan, cell)
    engine = _engine(request)
    engine["model"]["has_expert_layers"] = True
    engine["native"]["moe"] = {"ep_size": 1}
    protocol = _protocol(request, _run_points(request))
    protocol["content"].update(source="dataset_text", dataset=dict(FAKE_DATASET))
    checks = rules.fact_checks(request, engine)
    assert {row["rule"]: row["verdict"] for row in checks}["model.has_expert_layers"] == "adjusted"
    return {"request": request, "engine": engine, "checks": checks, "protocol": protocol}


@pytest.mark.parametrize(
    ("strategy", "phase", "files", "ep_size"),
    [
        ("tp", "prefill", _as_run_without_expert_layers, None),
        ("single", "decode", _as_run_without_expert_layers, None),
        # The launcher took the model for one with expert layers and ran it with SGLang's default: every
        # tensor-parallel rank holds a slice of every expert. That is tensor parallelism alone, so the files pass.
        ("tp", "decode", _as_run_with_expert_layers_found, 1),
    ],
    ids=["tp-prefill", "single-decode", "a-moe-block-with-the-expert-parallel-size-1"],
)
def test_the_files_of_a_dense_cell_are_accepted_with_the_sizes_of_the_cell(tmp_path, strategy, phase, files, ep_size):
    plan = _dense_plan()
    cell = _cell(plan, phase, strategy)
    pod = _collected(tmp_path, plan, cell, **files(plan, cell))
    recorded = json.loads(_rank_file(pod, 0).read_text())["engine"]["native"]
    assert (recorded["tp_size"], recorded["attn_dp_size"]) == (cell.topology.tp, 1)
    # No block of expert layers, or one with the expert-parallel size 1.
    assert (recorded["moe"] and recorded["moe"]["ep_size"]) == ep_size

    # ``_validate`` passes what the plan says of the model, which is False here.
    assert len(_validate(plan, cell, tmp_path).points) == _planned(plan, cell)
    # The row builder and the summary the runner keeps read the same files, from the plan.
    rows = aggregate_cell(plan, cell, tmp_path, expected_attempt_id=ATTEMPT)
    assert [(row["parallel_strategy"], row["tp"]) for row in rows] == [(strategy, cell.topology.tp)] * len(rows)
    summary = runner._runtime_collection_summary(cell, tmp_path / "raw", backend="sglang", is_moe=plan_is_moe(plan))
    assert summary["measured_point_count"] == len(rows) == _planned(plan, cell)


# name: (the strategy of the cell, the files of the pod, the change of the rank result on disk, the refusal of
# the contract validator)
DIFFERS_FROM_THE_DENSE_CELL = {
    # The command reached the pod with another --tp-size, or without one: the launcher runs the size SGLang
    # resolved to the end, and the times are those of another number of GPUs.
    "tp-on-one-rank": (
        "tp",
        _as_run_without_expert_layers,
        _native(tp_size=1),
        _layout("tp_size must be 2, SGLang resolved 1", 1, 1, None),
    ),
    "single-on-two-ranks": (
        "single",
        _as_run_without_expert_layers,
        _native(tp_size=2),
        _layout("tp_size must be 1, SGLang resolved 2", 2, 1, None),
    ),
    # A block without the key is no record of the size: the launcher writes it into every result file.
    "no-tensor-parallel-size": (
        "tp",
        _as_run_without_expert_layers,
        lambda result: result["engine"]["native"].pop("tp_size"),
        _says("result.engine.native: tp_size is required"),
    ),
    # True equals 1 and is no size.
    "a-bool": (
        "single",
        _as_run_without_expert_layers,
        _native(tp_size=True),
        _says("result.engine.native: tp_size must be a whole number of at least 1, got True"),
    ),
    # A cell of a dense plan has one data-parallel rank, so the attention-DP size must be 1.
    "an-attention-dp-size-of-2": (
        "tp",
        _as_run_without_expert_layers,
        _native(attn_dp_size=2),
        _layout("attn_dp_size must be 1, SGLang resolved 2", 2, 2, None),
    ),
    # The launcher found expert layers and the command reached the pod with an --ep-size of the tensor-parallel
    # size: the TEP layout, which the launcher accepts and no cell of a dense plan describes.
    "a-tep-run": (
        "tp",
        _as_run_with_expert_layers_found,
        _native(tp_size=2, moe={"ep_size": 2}),
        _layout("ep_size must be 1, SGLang resolved 2", 2, 1, 2),
    ),
    # A moe block that is no mapping says nothing of the layout.
    "a-moe-block-that-is-no-mapping": (
        "single",
        _as_run_with_expert_layers_found,
        _native(moe=[1]),
        _says(_NO_EXPERT_PARALLEL_SIZE),
    ),
    # A block without the key is no record of a model without expert layers: the launcher writes the key into
    # every result file, with null for such a model.
    "no-moe-key": (
        "tp",
        _as_run_without_expert_layers,
        lambda result: result["engine"]["native"].pop("moe"),
        _says("result.engine.native: moe is required"),
    ),
}


@pytest.mark.parametrize("name", list(DIFFERS_FROM_THE_DENSE_CELL))
def test_a_dense_result_that_differs_from_its_cell_is_refused(tmp_path, name):
    strategy, files, change, problem = DIFFERS_FROM_THE_DENSE_CELL[name]
    phase = "decode"
    plan = _dense_plan()
    cell = _cell(plan, phase, strategy)
    pod = _collected(tmp_path, plan, cell, **files(plan, cell))
    assert len(_validate(plan, cell, tmp_path).points) == _planned(plan, cell)

    _edit_results(pod, cell, change)

    # Every reader refuses the files with one text, a caller without a plan among them.
    assert _refusals_of_every_reader(plan, cell, tmp_path) == {_contract_refusal(cell, pod, problem(cell))}


# ---------------------------------------------------------------------------------------------------------------
# The dtype of the engine's KV pool, held against the KV-cache label of the cell
# ---------------------------------------------------------------------------------------------------------------

# The stored dtypes that each label with a rule stands for, as the rule words them. Typed here on their own.
_STANDS_FOR = {
    "bfloat16": "'torch.bfloat16'",
    "fp8": "'torch.float8_e4m3fn'",
    "nvfp4": "'torch.float4_e2m1fn_x2'",
}


def _stored_dtype_row(label: str, stored: object) -> dict:
    """The failing row of SGLang's rule on the dtype of the KV pool (runtime/sglbench_rules.py
    ``kv_stored_dtype_check``) for a cell with the KV-cache label ``label`` whose engine stored ``stored``."""
    return {
        "rule": "kv_cache.stored_dtype",
        "verdict": "fail",
        "requested": label,
        "resolved": stored,
        "detail": f"the label {label!r} stands for the stored dtype {_STANDS_FOR[label]}",
    }


def _stored(dtype: object):
    """The change of a rank result whose engine stored its KV cache in ``dtype``."""
    return lambda result: result["engine"]["kv_cache"].update(stored_dtype=dtype)


def _plan_of(kind: str, *kv_cache_dtypes: str):
    """The dense plan or the MoE plan of this suite, with ``--fpm-kv-cache-dtypes`` when dtypes are named."""
    option = ("--fpm-kv-cache-dtypes", *kv_cache_dtypes) if kv_cache_dtypes else ()
    if kind == "dense":
        plan, _overrides = _resolved("--model-path", DENSE_MODEL, *option, presets=())
    else:
        plan, _overrides = _resolved(*option)
    assert plan_is_moe(plan) is (kind == "moe")
    return plan


def _two_gpu_cell(plan, phase: str, label: str):
    """The cell of two GPUs of ``plan`` with this phase and KV-cache label: the TP cell or the TEP cell."""
    (cell,) = [
        cell for cell in plan.cells if (cell.workload_kind, cell.topology.tp, cell.kv_cache_dtype) == (phase, 2, label)
    ]
    return cell


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_a_plan_of_both_kv_cache_dtypes_takes_the_files_of_each_cell_for_that_cell_only(tmp_path, kind, phase):
    plan = _plan_of(kind, "bfloat16", "fp8")
    cells = {label: _two_gpu_cell(plan, phase, label) for label in ("bfloat16", "fp8")}
    assert cells["bfloat16"].cell_id != cells["fp8"].cell_id

    for label, cell in cells.items():
        other = cells["fp8" if label == "bfloat16" else "bfloat16"]

        # The files of the cell, in the folder of the cell: accepted, and the rows carry the label.
        own = tmp_path / f"{label}-own"
        pod = _collected(own, plan, cell)
        recorded = json.loads(_rank_file(pod, 0).read_text())["engine"]["kv_cache"]
        assert recorded == {"dtype": label, **KV_CACHE_OF_A_LABEL[label], "prefix_cache": True}
        assert len(_validate(plan, cell, own).points) == _planned(plan, cell)
        rows = aggregate_cell(plan, cell, own, expected_attempt_id=ATTEMPT)
        assert {row["kv_cache_dtype"] for row in rows} == {label} and len(rows) == _planned(plan, cell)

        # A run under the same label in the folder of the cell with the other label: the request of that cell
        # in all but the label, and the results of a run of it. Refused, by the plan and without one.
        swapped = tmp_path / f"{label}-in-the-folder-of-the-other"
        request = _request(plan, other)
        request["engine"]["kv_cache_dtype"] = label
        pod = _collected(swapped, plan, other, request=request)
        message = _evidence_refusal(other, pod, "kv_label", found=label, expected=other.kv_cache_dtype)
        for keywords in ({}, {"expected_moe": None}):
            assert _refused(lambda keywords=keywords: _validate(plan, other, swapped, **keywords)) == message
        assert _refused(lambda: aggregate_cell(plan, other, swapped, expected_attempt_id=ATTEMPT)) == message


@pytest.mark.parametrize("label", ["bfloat16", "fp8"])
def test_a_float16_pool_is_refused_for_a_bfloat16_cell_and_for_an_fp8_cell(tmp_path, label):
    # A model that SGLang loads in float16 stores float16 for ``auto``. No label stands for that pool: rows
    # of it under ``bfloat16`` would answer a lookup for a bfloat16 engine with a float16 measurement.
    phase = "decode"
    plan = _plan_of("dense", "bfloat16", "fp8")
    cell = _two_gpu_cell(plan, phase, label)
    pod = _collected(tmp_path, plan, cell)

    _edit_results(pod, cell, _stored("torch.float16"))

    message = _contract_refusal(cell, pod, _no_such_row(_stored_dtype_row(label, "torch.float16")))
    assert _refused(lambda: _validate(plan, cell, tmp_path)) == message
    # The writer of the rows refuses the files as well, so no row of the cell carries the label.
    assert _refused(lambda: aggregate_cell(plan, cell, tmp_path, expected_attempt_id=ATTEMPT)) == message


# ---------------------------------------------------------------------------------------------------------------
# The points a pod measured, held against the points of its plan
# ---------------------------------------------------------------------------------------------------------------

# A points file of one point for each phase, and another one.
ONE_POINT_FILE = {
    "schema_version": 3,
    "prefill": [{"batch_size": 1, "total_prefill_tokens": 16, "total_kv_read_tokens": 0}],
    "decode": [{"batch_size": 1, "total_kv_read_tokens": 16}],
}
ANOTHER_POINT_FILE = {
    "schema_version": 3,
    "prefill": [{"batch_size": 1, "total_prefill_tokens": 32, "total_kv_read_tokens": 0}],
    "decode": [{"batch_size": 1, "total_kv_read_tokens": 32}],
}
_THE_GENERATED_GRID = "the generated grid"
_THE_POINTS_FILE = "the points file with the digest {!r}"


def _manifest_points(plan, cell, coordinates=None) -> list[dict]:
    """The points of a FAKE run at ``coordinates``, with fresh sequential benchmark IDs. Without ``coordinates``
    they are those of the points file of ``plan`` for the phase of ``cell``."""
    phase = cell.workload_kind
    if coordinates is None:
        coordinates = json.loads(plan.options.benchmark_points_json)[phase]
    return [
        {
            "point_type": phase,
            "benchmark_id": index,
            "batch_size": point["batch_size"],
            "total_prefill_tokens": point.get("total_prefill_tokens", 0),
            "total_kv_read_tokens": point["total_kv_read_tokens"],
            "sample_reasons": [
                "explicit",
                *(
                    ["kvwarm_real_kv"]
                    if phase == "decode"
                    else ["prefill_real_seed"]
                    if point["total_kv_read_tokens"]
                    else []
                ),
            ],
        }
        for index, point in enumerate(coordinates, start=1)
    ]


def _counted(points: list[dict]) -> dict:
    """How often each coordinate is among ``points``, in their order: batch size, new tokens, cached tokens."""
    return dict(
        collections.Counter(
            (point["batch_size"], point.get("total_prefill_tokens", 0), point["total_kv_read_tokens"])
            for point in points
        )
    )


def test_a_plan_says_where_its_points_come_from_and_a_stand_in_without_options_says_nothing(tmp_path):
    points = tmp_path / "points.json"
    points.write_text(json.dumps(ONE_POINT_FILE))

    without = _plan_of("dense")
    frozen, _overrides = _resolved("--model-path", DENSE_MODEL, "--fpm-benchmark-points-file", str(points), presets=())

    assert plan_points_source(without) == SglangPointsSource("generated")
    # The digest is the one of the text the request of a cell carries, which the launcher plans its points from.
    digest = frozen.options.benchmark_points_sha256
    assert digest == _digest(frozen.options.benchmark_points_json)
    assert plan_points_source(frozen) == SglangPointsSource("manifest", digest, ONE_POINT_FILE)
    # A saved plan keeps the points and the frozen digest, and the text of its points is not the canonical
    # one. The digest is still the one of the frozen text. The same plan read back for vLLM says nothing:
    # the rank files of a vLLM cell are not held against the source of their points.
    saved = saved_plan_identity(json.loads(json.dumps(frozen.to_dict())))
    assert saved.backend == "sglang" and saved.options.benchmark_points_sha256 == digest
    assert saved.options.benchmark_points_json != frozen.options.benchmark_points_json
    assert plan_points_source(saved) == SglangPointsSource("manifest", digest, ONE_POINT_FILE)
    assert plan_points_source(saved_plan_identity(json.loads(json.dumps(without.to_dict())))) == SglangPointsSource(
        "generated"
    )
    assert plan_points_source(dataclasses.replace(saved, backend="vllm")) is None
    assert plan_points_source(SimpleNamespace(sha256="plan-sha", backend="sglang")) is None
    stand_in = SimpleNamespace(backend="sglang", options=SimpleNamespace(warmup_iterations=3))
    assert plan_points_source(stand_in) is None
    assert plan_points_source(SimpleNamespace(options=SimpleNamespace(benchmark_points_json=None))) is None


@pytest.mark.parametrize("kind", ["dense", "moe"])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_the_files_of_a_pod_that_ran_a_points_file_are_refused_for_a_plan_without_one(tmp_path, kind, phase):
    plan = _plan_of(kind)
    cell = _two_gpu_cell(plan, phase, plan.cells[0].kv_cache_dtype)

    # As a launcher writes them for the request of the cell, the files are those of the plan.
    accepted = tmp_path / "accepted"
    _collected(accepted, plan, cell)
    assert len(_validate(plan, cell, accepted).points) == _planned(plan, cell)

    # A pod that was given a request with a points file ran the points of that file. Every other rule passes:
    # the files account for every point they expected.
    refused_root = tmp_path / "refused"
    request = _with_points(_request(plan, cell), ONE_POINT_FILE)
    pod = _collected(refused_root, plan, cell, request=request)
    message = _evidence_refusal(
        cell,
        pod,
        "points_source",
        expected=_THE_GENERATED_GRID,
        found_source="manifest",
        found_digest=_digest(json.dumps(ONE_POINT_FILE)),
    )
    assert len(_validate(plan, cell, refused_root, expected_points=None).points) == len(_run_points(request))
    assert _refused(lambda: _validate(plan, cell, refused_root)) == message
    # The writer of the rows refuses them too, so no row of the other points is published as the cell.
    assert _refused(lambda: aggregate_cell(plan, cell, refused_root, expected_attempt_id=ATTEMPT)) == message

    # So does the summary the runner makes of a collected cell.
    def summary():
        return runner._runtime_collection_summary(
            cell,
            refused_root / "raw",
            expected_plan_sha256=plan.sha256,
            expected_attempt_id=ATTEMPT,
            backend="sglang",
            is_moe=plan_is_moe(plan),
            points_source=plan_points_source(plan),
        )

    assert _refused(summary) == message


# name: the points file of the request the pod ran, or None for the generated grid
_REQUEST_FOR_OTHER_POINTS = {
    "the-generated-grid": None,
    "another-file": ANOTHER_POINT_FILE,
}
# name: (the change of the points block of the request a rank result echoes, what the contract validator says
# of the echo). A request names a points file by its text and the digest of that text, or neither, so such a
# block is that of no request.
_NO_POINTS_OF_A_REQUEST = {
    "a-file-without-a-digest": (
        lambda points: points.pop("sha256"),
        "result.request.workload.points.sha256: must be given for the points source 'manifest' and must be null "
        "otherwise",
    ),
    "a-source-and-no-file": (
        lambda points: points.update(manifest=None, sha256=None),
        "result.request.workload.points.manifest: must be given for the points source 'manifest' and must be null "
        "otherwise",
    ),
    "no-source": (
        lambda points: points.update(source=None),
        'result.request.workload.points.source: must be one of "generated", "manifest", got null',
    ),
}


@pytest.mark.parametrize("name", [None, *_REQUEST_FOR_OTHER_POINTS, *_NO_POINTS_OF_A_REQUEST])
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_the_files_of_a_plan_with_a_points_file_must_record_that_very_file(tmp_path, name, phase):
    points = tmp_path / "points.json"
    points.write_text(json.dumps(ONE_POINT_FILE))
    plan, _overrides = _resolved("--model-path", DENSE_MODEL, "--fpm-benchmark-points-file", str(points), presets=())
    digest = plan.options.benchmark_points_sha256
    cell = _two_gpu_cell(plan, phase, plan.cells[0].kv_cache_dtype)
    # The request of the cell carries the text of the file with its digest.
    request = _request(plan, cell)
    named = request["workload"]["points"]
    assert (named["source"], named["sha256"], json.loads(named["manifest"])) == ("manifest", digest, ONE_POINT_FILE)
    root = tmp_path / "cell"

    if name in _REQUEST_FOR_OTHER_POINTS:
        # The pod ran a request with other points, and its files and the cell folder are of that request.
        other = _with_points(request, _REQUEST_FOR_OTHER_POINTS[name])
        pod = _collected(root, plan, cell, points=_manifest_points(plan, cell), request=other)
        message = _evidence_refusal(
            cell,
            pod,
            "points_source",
            expected=_THE_POINTS_FILE.format(digest),
            found_source=other["workload"]["points"]["source"],
            found_digest=other["workload"]["points"]["sha256"],
        )
        assert other["workload"]["points"]["sha256"] != digest
        assert _refused(lambda: _validate(plan, cell, root)) == message
        assert _refused(lambda: aggregate_cell(plan, cell, root, expected_attempt_id=ATTEMPT)) == message
        return

    pod = _collected(root, plan, cell, points=_manifest_points(plan, cell))
    (measurement,) = _validate(plan, cell, root).points
    assert measurement.point["batch_size"] == 1
    assert measurement.point["total_prefill_tokens"] == (16 if phase == "prefill" else 0)
    assert measurement.point["total_kv_read_tokens"] == (16 if phase == "decode" else 0)
    assert len(aggregate_cell(plan, cell, root, expected_attempt_id=ATTEMPT)) == 1
    saved = saved_plan_identity(json.loads(json.dumps(plan.to_dict())))
    assert len(_validate(saved, cell, root).points) == 1
    if name is None:
        return

    # The same files with a request echo that is no request: the contract validator reads the echo of every
    # result with the reader of requests.
    change, problem = _NO_POINTS_OF_A_REQUEST[name]
    _edit_results(pod, cell, lambda result: change(result["request"]["workload"]["points"]))
    message = _contract_refusal(cell, pod, problem)
    assert _refused(lambda: _validate(plan, cell, root)) == message
    assert _refused(lambda: aggregate_cell(plan, cell, root, expected_attempt_id=ATTEMPT)) == message


@pytest.mark.parametrize(
    ("phase", "changed_field"),
    [
        ("prefill", None),
        ("decode", None),
        ("prefill", "batch_size"),
        ("decode", "batch_size"),
        ("prefill", "total_prefill_tokens"),
        ("prefill", "total_kv_read_tokens"),
        ("decode", "total_kv_read_tokens"),
    ],
)
def test_correct_manifest_digest_does_not_admit_other_measured_coordinates(tmp_path, phase, changed_field):
    points = tmp_path / "points.json"
    points.write_text(json.dumps(ONE_POINT_FILE))
    plan, _overrides = _resolved("--model-path", DENSE_MODEL, "--fpm-benchmark-points-file", str(points), presets=())
    cell = _two_gpu_cell(plan, phase, plan.cells[0].kv_cache_dtype)
    if changed_field is None:
        measured = _points(phase)  # The unrelated three-point decode fixture (four for prefill).
    else:
        value = 2 if changed_field == "batch_size" else 32
        measured = _manifest_points(plan, cell, [{**ONE_POINT_FILE[phase][0], changed_field: value}])
    # The request is that of the cell, with the digest of the file of the plan.
    pod = _collected(tmp_path, plan, cell, points=measured)

    # Every other rule admits these complete, internally consistent rank files.
    assert len(_validate(plan, cell, tmp_path, expected_points=None).points) == len(measured)
    message = _evidence_refusal(
        cell,
        pod,
        "points_coordinates",
        phase=phase,
        missing=_counted(ONE_POINT_FILE[phase]),
        unexpected=_counted(measured),
    )
    assert _refused(lambda: _validate(plan, cell, tmp_path)) == message
    assert _refused(lambda: aggregate_cell(plan, cell, tmp_path, expected_attempt_id=ATTEMPT)) == message

    def summary():
        return runner._runtime_collection_summary(
            cell,
            tmp_path / "raw",
            expected_plan_sha256=plan.sha256,
            expected_attempt_id=ATTEMPT,
            backend="sglang",
            is_moe=False,
            points_source=plan_points_source(plan),
        )

    assert _refused(summary) == message


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("case", ["reordered", "missing"])
def test_manifest_coordinate_comparison_preserves_counts_and_ignores_order(tmp_path, phase, case):
    manifest = json.loads(json.dumps(ONE_POINT_FILE))
    manifest[phase].append({**manifest[phase][0], "total_kv_read_tokens": 32})
    points = tmp_path / "points.json"
    points.write_text(json.dumps(manifest))
    plan, _overrides = _resolved("--fpm-benchmark-points-file", str(points), presets=())
    cell = _cell(plan, phase, "dep")
    coordinates = {
        "reordered": list(reversed(manifest[phase])),
        "missing": manifest[phase][:1],
    }[case]
    pod = _collected(tmp_path, plan, cell, points=_manifest_points(plan, cell, coordinates))
    if case == "reordered":
        assert len(_validate(plan, cell, tmp_path).points) == 2
        assert len(aggregate_cell(plan, cell, tmp_path, expected_attempt_id=ATTEMPT)) == 2
    else:
        assert _refused(lambda: _validate(plan, cell, tmp_path)) == _evidence_refusal(
            cell, pod, "points_coordinates", phase=phase, missing=_counted(manifest[phase][1:]), unexpected={}
        )


# name: (the change of the rank result of a bfloat16 cell on disk, the refusal of the contract validator)
NOT_THE_KV_CACHE_OF_A_BFLOAT16_CELL = {
    # SGLang stored FP8 for ``auto``: the quantization config of the loaded model asked for it.
    "fp8-stored-for-auto": (
        _stored("torch.float8_e4m3fn"),
        _no_such_row(_stored_dtype_row("bfloat16", "torch.float8_e4m3fn")),
    ),
    # A dtype no label stands for.
    "float32": (_stored("torch.float32"), _no_such_row(_stored_dtype_row("bfloat16", "torch.float32"))),
    # A block without the key is no record of a dtype: the launcher writes it into every complete result file.
    "no-stored-dtype": (
        lambda result: result["engine"]["kv_cache"].pop("stored_dtype"),
        "result.engine.kv_cache.stored_dtype: is required",
    ),
    # A value that is not the text of a dtype: null, as the result of a run holds it that ended before its
    # engine was built.
    "null": (_stored(None), _no_such_row(_stored_dtype_row("bfloat16", None))),
}


# Every row on the dense plan, and one on the MoE plan.
@pytest.mark.parametrize(
    ("kind", "name"),
    [*(("dense", name) for name in NOT_THE_KV_CACHE_OF_A_BFLOAT16_CELL), ("moe", "fp8-stored-for-auto")],
)
def test_a_result_whose_engine_did_not_store_the_kv_cache_of_its_label_is_refused(tmp_path, kind, name):
    change, problem = NOT_THE_KV_CACHE_OF_A_BFLOAT16_CELL[name]
    # No KV-cache dtype is named: both models of this suite are planned with bfloat16 cells.
    plan = _plan_of(kind)
    cell = _two_gpu_cell(plan, "decode", "bfloat16")
    pod = _collected(tmp_path, plan, cell)

    _edit_results(pod, cell, change)

    # The row builder and the summary the runner keeps make the same comparison, and so does a caller without
    # a plan: the rule is asked of every SGLang rank result.
    assert _refusals_of_every_reader(plan, cell, tmp_path) == {_contract_refusal(cell, pod, problem)}


# What the file of one rank of a DEP cell says differently from the file of the other rank: the change and the
# refusal of the contract validator. Both the layout and the KV cache are held for every caller.
ONE_RANK_DIFFERS = {
    "attention-dp-size": (_native(attn_dp_size=1), _layout("attn_dp_size must be 2, SGLang resolved 1", 2, 1, 2)),
    "kv-cache-stored-dtype": (
        _stored("torch.float8_e4m3fn"),
        _says(_no_such_row(_stored_dtype_row("bfloat16", "torch.float8_e4m3fn"))),
    ),
}


@pytest.mark.parametrize("faulty_rank", [0, 1])
@pytest.mark.parametrize("name", list(ONE_RANK_DIFFERS))
def test_every_rank_file_is_held_against_the_cell(tmp_path, name, faulty_rank):
    change, problem = ONE_RANK_DIFFERS[name]
    plan, _overrides = _resolved(presets=())
    cell = _cell(plan, "prefill", "dep")
    assert (cell.topology.dp, cell.kv_cache_dtype) == (2, "bfloat16")
    pod = _collected(tmp_path, plan, cell)

    _edit_results(pod, cell, change, ranks=[faulty_rank])

    message = _contract_refusal(cell, pod, problem(cell), rank=faulty_rank)
    assert _refused(lambda: _validate(plan, cell, tmp_path)) == message
    assert _refused(lambda: _validate(plan, cell, tmp_path, expected_moe=None)) == message


def _relabelled_request(result: dict, label: str, stored: str, argument: str) -> None:
    """Make a rank result that of a run under the KV-cache label ``label``: the request it echoes names the label,
    and its engine block records this stored dtype and this resolved argument for it."""
    result["request"]["engine"]["kv_cache_dtype"] = label
    result["engine"]["kv_cache"].update(dtype=label, stored_dtype=stored, argument=argument)


def test_a_cell_with_the_kv_cache_label_int8_which_has_no_rule_is_refused(tmp_path):
    # No cell of a plan carries ``int8``: planning refuses the label for this backend. A planned cell is
    # relabelled, as a caller could hand it over.
    label, stored = "int8", "torch.bfloat16"
    plan = _plan_of("dense")
    planned = _two_gpu_cell(plan, "decode", "bfloat16")
    cell = dataclasses.replace(planned, kv_cache_dtype=label)
    pod = _collected(tmp_path, plan, planned)

    # The files are those of a run under the label of the planned cell.
    message = _evidence_refusal(cell, pod, "kv_label", found="bfloat16", expected=label)
    for keywords in ({}, {"expected_moe": None}):
        assert _refused(lambda keywords=keywords: _validate(plan, cell, tmp_path, **keywords)) == message
    assert _refused(lambda: aggregate_cell(plan, cell, tmp_path, expected_attempt_id=ATTEMPT)) == message

    # No rule says which stored dtype the label stands for, and no request can name it: the capability table
    # of the backend refuses the label, at the render of a cell and in a result that echoes such a request.
    row = rules.kv_stored_dtype_check(label, stored)
    assert (row["verdict"], row["detail"]) == ("fail", "no rule says which stored dtype the label 'int8' stands for")
    not_sent = (
        "SGLang self-benchmark cell refused: --fpm-kv-cache-dtypes int8: SGLang accepts auto, fp8_e5m2, fp8_e4m3, "
        "mxfp8, bf16, bfloat16, nvfp4, fp4_mx_block16"
    )
    request = _request(plan, planned)
    request["engine"]["kv_cache_dtype"] = label
    with pytest.raises(ValueError) as refused:
        _cell_documents(tmp_path / "another-cell", request)
    assert str(refused.value) == not_sent
    _edit_results(pod, cell, lambda result: _relabelled_request(result, label, stored, "auto"))
    assert _refused(lambda: _validate(plan, cell, tmp_path)) == _contract_refusal(
        cell, pod, f"result.request: {not_sent}"
    )


# ---------------------------------------------------------------------------------------------------------------
# The label ``nvfp4``: refused for every cell, with rules for its stored dtype and its resolved argument
# ---------------------------------------------------------------------------------------------------------------

# The text with which SGLang's capability table refuses a request with the label (runtime/sglbench_rules.py
# ``CAPABILITIES``). Typed here on its own.
_NO_NVFP4_CELL = (
    "engine.kv_cache_dtype = nvfp4 is not supported: no SGLang cell with an NVFP4 KV cache has run on an engine"
)
# What a pod records of an NVFP4 KV cache: SGLang's FP4 dtype, and the argument that names the recipe.
_NVFP4_POOL = {"stored": "torch.float4_e2m1fn_x2", "argument": "nvfp4"}


def _nvfp4_cell(plan, phase: str):
    """A cell of two GPUs of ``plan`` relabelled ``nvfp4``, and the cell it was planned as.

    No plan carries that label: AISim infers it for a checkpoint whose quantization config declares an NVFP4
    KV cache, planning refuses such a checkpoint, and no option names the label (test_fpm_sglang_host.py).
    """
    planned = _two_gpu_cell(plan, phase, "bfloat16")
    return dataclasses.replace(planned, kv_cache_dtype="nvfp4"), planned


def test_the_files_of_an_nvfp4_cell_are_refused_with_the_fp4_dtype_and_the_argument_nvfp4_too(tmp_path):
    phase = "decode"
    plan = _plan_of("dense")
    cell, planned = _nvfp4_cell(plan, phase)
    pod = _collected(tmp_path, plan, planned)

    # The files of the planned cell are those of a run under another label.
    message = _evidence_refusal(cell, pod, "kv_label", found="bfloat16", expected="nvfp4")
    assert _refused(lambda: _validate(plan, cell, tmp_path)) == message
    # No request can name the label: the capability table of the backend refuses it at the render of a cell.
    request = _request(plan, planned)
    request["engine"]["kv_cache_dtype"] = "nvfp4"
    with pytest.raises(ValueError) as refused:
        _cell_documents(tmp_path / "another-cell", request)
    assert str(refused.value) == _NO_NVFP4_CELL

    # Rank results that echo such a request and record the FP4 dtype with the argument nvfp4. SGLang's rules on
    # the KV cache pass them, and the capability table refuses the request they echo.
    _edit_results(pod, cell, lambda result: _relabelled_request(result, "nvfp4", **_NVFP4_POOL))
    result = json.loads(_rank_file(pod, 0).read_text())
    verdicts = {row["rule"]: row["verdict"] for row in rules.fact_checks(result["request"], result["engine"])}
    assert (verdicts["kv_cache.argument"], verdicts["kv_cache.stored_dtype"]) == ("pass", "pass")
    message = _contract_refusal(cell, pod, f"result.request: {_NO_NVFP4_CELL}")
    assert _refused(lambda: _validate(plan, cell, tmp_path)) == message
    # The row builder refuses the files too, so no row carries the label.
    assert _refused(lambda: aggregate_cell(plan, cell, tmp_path, expected_attempt_id=ATTEMPT)) == message


# name: (the stored dtype and the resolved argument the result records, the row of SGLang's rules that fails)
NOT_THE_KV_CACHE_OF_AN_NVFP4_CELL = {
    # SGLang's other FP4 recipe is stored in the same dtype: the argument alone tells the two apart.
    "the-other-fp4-recipe": (
        {**_NVFP4_POOL, "argument": "fp4_mx_block16"},
        {
            "rule": "kv_cache.argument",
            "verdict": "fail",
            "requested": "nvfp4",
            "resolved": "fp4_mx_block16",
            "detail": "the label 'nvfp4' stands for a KV cache that SGLang builds for the argument 'nvfp4' only",
        },
    ),
    # A record without the argument is no record of the recipe: the launcher writes it into every result of a
    # run that got as far as building its engine.
    "no-argument": (
        {**_NVFP4_POOL, "argument": None},
        {
            "rule": "kv_cache.argument",
            "verdict": "fail",
            "requested": "nvfp4",
            "resolved": None,
            "detail": "SGLang's resolved kv_cache_dtype is not the name of a dtype",
        },
    ),
    # The right argument beside another stored dtype.
    "an-fp8-pool": (
        {**_NVFP4_POOL, "stored": "torch.float8_e4m3fn"},
        _stored_dtype_row("nvfp4", "torch.float8_e4m3fn"),
    ),
}


@pytest.mark.parametrize("name", list(NOT_THE_KV_CACHE_OF_AN_NVFP4_CELL))
def test_an_nvfp4_cell_is_refused_for_another_stored_dtype_and_for_another_resolved_argument(tmp_path, name):
    recorded, failing = NOT_THE_KV_CACHE_OF_AN_NVFP4_CELL[name]
    plan = _plan_of("dense")
    cell, planned = _nvfp4_cell(plan, "decode")
    pod = _collected(tmp_path, plan, planned)

    _edit_results(pod, cell, lambda result: _relabelled_request(result, "nvfp4", **recorded))

    # SGLang's rules give the failing row for the record of the result.
    result = json.loads(_rank_file(pod, 0).read_text())
    rows = [row for row in rules.fact_checks(result["request"], result["engine"]) if row["verdict"] == "fail"]
    assert rows == [failing]
    # The host refuses the files before it comes to that row: the request they echo names a label that the
    # capability table refuses, whatever KV cache the result records.
    message = _contract_refusal(cell, pod, f"result.request: {_NO_NVFP4_CELL}")
    for keywords in ({}, {"expected_moe": None}):
        assert _refused(lambda keywords=keywords: _validate(plan, cell, tmp_path, **keywords)) == message
    assert _refused(lambda: aggregate_cell(plan, cell, tmp_path, expected_attempt_id=ATTEMPT)) == message


# ---------------------------------------------------------------------------------------------------------------
# A whole campaign: render, the files a pod leaves, validation, publication
# ---------------------------------------------------------------------------------------------------------------


def _fake_cluster(plan, changed=None):
    """A cluster double for ``plan``: one pod per cell, which leaves the files of a complete FAKE run of the
    request file that was staged for it.

    ``changed`` maps a cell id to a function that changes each rank result of that cell on disk, after the
    writer of the pod wrote it.
    """
    cells = {cell.cell_id: cell for cell in plan.cells}
    changed = changed or {}

    class FakeCluster:
        def __init__(self, _manifest, cell_dir, **_slurm_settings):
            self.cell = cells[cell_dir.name]
            self.pod = cell_dir / "raw" / "pod-0"

        def apply(self):
            pass

        def cleanup(self):
            pass

        def wait_ready(self, _expected_nodes):
            return ["pod-0"]

        def stage(self, _pods, files):
            self.points_file = next((path for path in files if path.name == runner.POINTS_FILENAME), None)
            (request_file,) = [path for path in files if path.name == REQUEST_FILENAME]
            self.request = json.loads(request_file.read_text())

        def _exec_checked(self, _pod, command, **_keywords):
            # The remote command checks the staged file and writes an attempt-bound receipt. Simulate that
            # handoff locally; all paths and bytes here are synthetic pytest data.
            receipt = json.loads(command[3])
            assert hashlib.sha256(self.points_file.read_bytes()).hexdigest() == receipt["sha256"]
            (self.pod / runner.POINTS_RECEIPT_FILENAME).write_text(json.dumps(receipt))

        def prepare_attempt(self, _pods, **keywords):
            # What the provenance program writes in a pod whose installed release is the one the plan names.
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
            (self.pod / "collector-provenance.json").write_text(json.dumps(provenance))

        def execute(self, _pods, *, timeout_seconds):
            points = None
            if plan.options.benchmark_points_json is not None:
                points = _manifest_points(plan, self.cell)
            artifact.write_artifacts(str(self.pod / "benchmark.json"), _results(self.cell, self.request, points))
            if self.cell.cell_id in changed:
                _edit_results(self.pod, self.cell, changed[self.cell.cell_id])

        def collect(self, _pods, *, require_benchmark=True):
            pass

    return FakeCluster


def _count_renders(monkeypatch) -> list[str]:
    """Count the cells the cell loop renders from here on: the returned list gets the id of the cell of every
    call of ``selfbench_host.render_cell``, which then renders as before.

    The cell loop renders a cell just before it runs it, so a resume that ran no cell again leaves the list
    empty, and one that ran a cell again names it.
    """
    rendered: list[str] = []
    render = selfbench_host.render_cell

    def counted(plan, cell, *arguments, **keywords):
        rendered.append(cell.cell_id)
        return render(plan, cell, *arguments, **keywords)

    monkeypatch.setattr(selfbench_host, "render_cell", counted)
    return rendered


def _release_row(resolved: str) -> dict:
    """The failing row of SGLang's rule on the release (runtime/sglbench_rules.py ``release_check``) for a
    result that names a release no launcher was tested with."""
    return {
        "rule": "release",
        "verdict": "fail",
        "requested": POD_SGLANG_VERSION,
        "resolved": resolved,
        "detail": f"SGLang {resolved} is not a tested version (tested: 0.5.22, 0.5.23)",
    }


@pytest.mark.parametrize(
    ("dense", "change", "problem"),
    [
        pytest.param(
            True, _native(tp_size=1), _layout("tp_size must be 2, SGLang resolved 1", 1, 1, None), id="dense-tp"
        ),
        pytest.param(
            True,
            _native(moe={"ep_size": 2}),
            _layout("ep_size must be 1, SGLang resolved 2", 2, 1, 2),
            id="dense-ep",
        ),
        pytest.param(
            False,
            lambda result: result["engine"].update(version="0.0.0"),
            _says(_no_such_row(_release_row("0.0.0"))),
            id="release",
        ),
        pytest.param(
            False,
            lambda result: result["engine"].pop("version"),
            _says("result.engine.version: is required"),
            id="missing-release",
        ),
        pytest.param(
            False,
            _stored("torch.float16"),
            _says(_no_such_row(_stored_dtype_row("bfloat16", "torch.float16"))),
            id="kv",
        ),
        pytest.param(False, _seeded_ids, _says(_NOT_TEXT.format("'seeded_token_ids'")), id="content"),
        pytest.param(
            False, _native(moe={"ep_size": 1}), _layout("ep_size must be 2, SGLang resolved 1", 2, 1, 1), id="moe-ep"
        ),
        pytest.param(
            False, _native(attn_dp_size=2), _layout("attn_dp_size must be 1, SGLang resolved 2", 2, 2, 2), id="moe-dp"
        ),
    ],
)
def test_resume_retries_contradictory_sglang_producer_evidence(tmp_path, monkeypatch, dense, change, problem):
    extra = ("--model-path", DENSE_MODEL) if dense else ()
    plan, overrides = _resolved(*extra, presets=() if dense else ("tep",))
    monkeypatch.setattr(runner, "KubernetesCellRunner", _fake_cluster(plan))
    campaign = {
        "generator_overrides": overrides,
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "artifact_root": str(tmp_path / "artifacts"),
        "publish_database": False,
    }
    assert runner.run_collection(plan, resume=False, retry_failed=False, **campaign) == []
    checkpoint_path = tmp_path / "checkpoints" / "fpm_forward.json"
    cell = _cell(plan, "prefill", "tp" if dense else "tep")
    old_attempt = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]["attempt_id"]
    cell_dir = tmp_path / "artifacts" / plan.sha256[:16] / "cells" / cell.cell_id
    pod = cell_dir / "raw" / "pod-0"
    _edit_results(pod, cell, change)

    rendered = _count_renders(monkeypatch)
    errors = runner.run_collection(plan, resume=True, retry_failed=False, **campaign)
    assert [error["error_type"] for error in errors] == ["IncompleteCampaign"]
    assert rendered == []
    failed = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert (failed["status"], failed["attempt_id"], failed["error_type"]) == (
        "failed",
        old_attempt,
        "_InvalidGlmMeasurement",
    )
    assert failed["error"] == _contract_refusal(cell, pod, problem(cell))

    # The retry runs the failed cell again, and no other: it is rendered through the function counted above.
    assert runner.run_collection(plan, resume=True, retry_failed=True, **campaign) == []
    assert rendered == [cell.cell_id]
    repaired = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert repaired["status"] == "passed" and repaired["attempt_id"] != old_attempt
    assert aggregate_cell(plan, cell, cell_dir, expected_attempt_id=repaired["attempt_id"])


@pytest.mark.parametrize("mismatch", ["source", "coordinates"])
def test_resume_fails_and_retries_an_unpublished_passed_cell_with_points_from_another_plan(
    tmp_path, monkeypatch, mismatch
):
    points = tmp_path / "points.json"
    points.write_text(json.dumps(ONE_POINT_FILE))
    plan, overrides = _resolved("--fpm-benchmark-points-file", str(points))
    monkeypatch.setattr(runner, "KubernetesCellRunner", _fake_cluster(plan))
    campaign = {
        "generator_overrides": overrides,
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "artifact_root": str(tmp_path / "artifacts"),
        "publish_database": False,
    }
    assert runner.run_collection(plan, resume=False, retry_failed=False, **campaign) == []
    checkpoint_path = tmp_path / "checkpoints" / "fpm_forward.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    cell = _cell(plan, "decode", "tep")
    old_attempt = checkpoint["cells"][cell.cell_id]["attempt_id"]
    cell_dir = tmp_path / "artifacts" / plan.sha256[:16] / "cells" / cell.cell_id
    pod = cell_dir / "raw" / "pod-0"
    # The files of the attempt are replaced by those of a run of one point at another coordinate. For the
    # mismatch of the source the run is that of a request for the generated grid, and the cell folder holds
    # that request.
    request = json.loads((cell_dir / REQUEST_FILENAME).read_text())
    measured = _manifest_points(plan, cell, [{"batch_size": 1, "total_kv_read_tokens": 32}])
    if mismatch == "source":
        request = _with_points(request, None)
        _cell_documents(cell_dir, request)
        message = _evidence_refusal(
            cell,
            pod,
            "points_source",
            expected=_THE_POINTS_FILE.format(plan.options.benchmark_points_sha256),
            found_source="generated",
            found_digest=None,
        )
    else:
        message = _evidence_refusal(
            cell,
            pod,
            "points_coordinates",
            phase="decode",
            missing=_counted(ONE_POINT_FILE["decode"]),
            unexpected=_counted(measured),
        )
    artifact.write_artifacts(str(pod / "benchmark.json"), _results(cell, request, measured))

    # A plain resume must demote the old passed record, even when publication is disabled. It must not
    # silently relaunch a failed cell without the retry option.
    rendered = _count_renders(monkeypatch)
    assert runner.run_collection(plan, resume=True, retry_failed=False, **campaign) == [
        {
            "module": "fpm_forward",
            "error_type": "IncompleteCampaign",
            "error_message": "validation collection has incomplete cells",
            "classification": "campaign_incomplete",
        }
    ]
    assert rendered == []
    failed = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert failed["status"] == "failed" and failed["attempt_id"] == old_attempt
    assert (failed["error_type"], failed["error"]) == ("_InvalidGlmMeasurement", message)

    # The existing retry path replaces the invalid files with one measurement at the requested coordinate.
    assert runner.run_collection(plan, resume=True, retry_failed=True, **campaign) == []
    assert rendered == [cell.cell_id]
    repaired = json.loads(checkpoint_path.read_text())["cells"][cell.cell_id]
    assert repaired["status"] == "passed" and repaired["attempt_id"] != old_attempt
    assert repaired["measured_point_count"] == 1
    assert len(aggregate_cell(plan, cell, cell_dir, expected_attempt_id=repaired["attempt_id"])) == 1


@pytest.mark.parametrize("mismatch", ["points", "producer"])
def test_resume_keeps_a_validated_terminal_publication_when_retained_evidence_no_longer_matches(
    tmp_path, monkeypatch, caplog, mismatch
):
    plan, overrides = _resolved()
    monkeypatch.setattr(runner, "KubernetesCellRunner", _fake_cluster(plan))
    campaign = {
        "generator_overrides": overrides,
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "artifact_root": str(tmp_path / "artifacts"),
        "database_root": str(tmp_path / "systems"),
    }
    assert runner.run_collection(plan, resume=False, retry_failed=False, **campaign) == []
    checkpoint_path = tmp_path / "checkpoints" / "fpm_forward.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    cell = _cell(plan, "decode", "tep")
    cell_dir = tmp_path / "artifacts" / plan.sha256[:16] / "cells" / cell.cell_id
    pod = cell_dir / "raw" / "pod-0"
    if mismatch == "points":
        # The cell folder and its files become those of a run of a points file, which the plan has none of.
        request = _with_points(json.loads((cell_dir / REQUEST_FILENAME).read_text()), ONE_POINT_FILE)
        _cell_documents(cell_dir, request)
        artifact.write_artifacts(str(pod / "benchmark.json"), _results(cell, request))
        message = _evidence_refusal(
            cell,
            pod,
            "points_source",
            expected=_THE_GENERATED_GRID,
            found_source="manifest",
            found_digest=_digest(json.dumps(ONE_POINT_FILE)),
        )
    else:
        change = _native(tp_size=1)
        _edit_results(pod, cell, change)
        message = _contract_refusal(cell, pod, _layout("tp_size must be 2, SGLang resolved 1", 1, 1, 2)(cell))
    monkeypatch.setattr(selfbench_host, "render_cell", lambda *_a, **_k: pytest.fail("terminal resume launched work"))

    assert runner.run_collection(plan, resume=True, retry_failed=True, **campaign) == []

    resumed = json.loads(checkpoint_path.read_text())
    assert resumed["cells"][cell.cell_id] == checkpoint["cells"][cell.cell_id]
    assert resumed["database"] == checkpoint["database"]
    assert f"Skipping metadata refresh for passed FPM cell {cell.cell_id}: {message}" in caplog.messages


def test_a_campaign_of_the_default_preset_renders_the_sizes_of_each_layout_and_publishes_dep_and_pure_tp_rows(
    tmp_path, monkeypatch
):
    plan, generator_overrides = _resolved(presets=())
    assert [(cell.workload_kind, cell.parallel_strategy) for cell in plan.cells] == [
        (phase, strategy) for phase in ("prefill", "decode") for strategy in ("single", "dep", "pure_tp", "tep")
    ]
    monkeypatch.setattr(runner, "KubernetesCellRunner", _fake_cluster(plan))

    errors = runner.run_collection(
        plan,
        generator_overrides=generator_overrides,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        artifact_root=str(tmp_path / "artifacts"),
        resume=False,
        retry_failed=False,
        database_root=str(tmp_path / "systems"),
    )

    assert errors == []
    # Each cell was rendered by the host with the Generator: the command of the gate starts the launcher with
    # the request file of the cell, and SGLang's arguments follow. A DEP cell carries the three sizes SGLang
    # takes for it, and its pod left one rank file per data-parallel rank and the merged file. A pure TP cell
    # carries the tensor-parallel size alone, where the TEP cell of the same GPUs has the expert-parallel size
    # after it: without --ep-size SGLang runs one expert-parallel rank, which is the pure TP layout.
    root = tmp_path / "artifacts" / plan.sha256[:16]
    expected_sizes = {
        "single": ["--tp-size", "1"],
        "pure_tp": ["--tp-size", "2"],
        "tep": ["--tp-size", "2", "--ep-size", "2"],
        "dep": ["--tp-size", "2", "--ep-size", "2", "--attn-dp-size", "2"],
    }
    rendered = set()
    for cell in plan.cells:
        cell_dir = root / "cells" / cell.cell_id
        (line,) = [
            line for line in (cell_dir / "run.sh").read_text().splitlines() if line.startswith("engine_command=(")
        ]
        command = shlex.split(line[len("engine_command=(") : -1])
        assert command[:5] == [
            "python3",
            "/tmp/fpm-bench/sglbench_launcher.py",
            "--request",
            "/tmp/fpm-bench/request.json",
            "--",
        ]
        assert (
            command[command.index("--tp-size") : command.index("--kv-cache-dtype")]
            == (expected_sizes[cell.parallel_strategy])
        )
        if cell.parallel_strategy == "pure_tp":
            # Nowhere in the command of either phase, not only between the two flags above.
            assert "--ep-size" not in command and "--attn-dp-size" not in command
            rendered.add(cell.workload_kind)
        # The request file of the cell names the layout of the cell, and that the model has expert layers.
        target = json.loads((cell_dir / REQUEST_FILENAME).read_text())["target"]
        assert target["layout"] == {**dataclasses.asdict(cell.topology), "nodes": 1}
        assert target["model"]["has_expert_layers"] is True
        results = sorted(path.name for path in (cell_dir / "raw" / "pod-0").glob("benchmark*.json"))
        if cell.parallel_strategy == "dep":
            assert results == ["benchmark.json", "benchmark_dp1.json", "benchmark_merged.json"]
        else:
            assert results == ["benchmark.json", "benchmark_merged.json"]
    assert rendered == {"prefill", "decode"}
    # Every cell passed. The record of a cell counts its rank files.
    checkpoint = json.loads((tmp_path / "checkpoints" / "fpm_forward.json").read_text())
    assert {record["status"] for record in checkpoint["cells"].values()} == {"passed"}
    ranks_of_strategy = {"single": 1, "pure_tp": 1, "tep": 1, "dep": 2}
    # By cell, so that the prefill cell and the decode cell of a strategy are both looked at.
    assert {cell.cell_id: checkpoint["cells"][cell.cell_id]["runtime_rank_count"] for cell in plan.cells} == {
        cell.cell_id: ranks_of_strategy[cell.parallel_strategy] for cell in plan.cells
    }
    # The record of a decode cell keeps the warm-up record with the dataset.
    for cell in plan.cells:
        record = checkpoint["cells"][cell.cell_id]
        if cell.workload_kind == "decode":
            assert record["native_kvwarm"] == {
                "enabled": True,
                "warm_eligible": True,
                "skip_reason": None,
                "method": "radix_cache_seed",
                "dataset": FAKE_DATASET,
            }
        else:
            assert "native_kvwarm" not in record
    assert checkpoint["database"]["status"] == "passed"

    # The table holds the rows of the eight cells with their labels: a DEP row says tp 1 and dp 2, and a pure
    # TP row says moe_tp 2 and moe_ep 1 where a TEP row says moe_tp 1 and moe_ep 2.
    table = tmp_path / "systems" / SYSTEM / "sglang" / LABEL_WITH_TABLES
    rows = pq.read_table(table / "fpm_forward_perf.parquet").to_pylist()
    planned = {cell.cell_id: _planned(plan, cell) for cell in plan.cells}
    assert len(rows) == sum(planned.values())
    # The table lies under the data label of the plan, and its metadata names the backend and counts the rows.
    metadata = json.loads((table / "fpm_forward_perf.metadata.json").read_text())
    assert (metadata["backend"], metadata["backend_version"]) == ("sglang", LABEL_WITH_TABLES)
    assert metadata["row_count"] == len(rows)
    # The table has no column for the content of the prompts.
    published = pq.read_table(table / "fpm_forward_perf.parquet")
    assert not [name for name in published.schema.names if "dataset" in name or "content" in name]
    labels = collections.Counter(
        (
            row["workload_kind"],
            row["parallel_strategy"],
            row["tp"],
            row["dp"],
            row["moe_tp"],
            row["moe_ep"],
            row["kv_seed_regime"],
        )
        for row in rows
    )

    def count(phase: str, strategy: str) -> int:
        return planned[_cell(plan, phase, strategy).cell_id]

    assert labels == {
        ("prefill", "single", 1, 1, 1, 1, "n/a"): count("prefill", "single"),
        ("prefill", "dep", 1, 2, 1, 2, "n/a"): count("prefill", "dep"),
        ("prefill", "pure_tp", 2, 1, 2, 1, "n/a"): count("prefill", "pure_tp"),
        ("prefill", "tep", 2, 1, 1, 2, "n/a"): count("prefill", "tep"),
        ("decode", "single", 1, 1, 1, 1, "real_kv"): count("decode", "single"),
        ("decode", "dep", 1, 2, 1, 2, "real_kv"): count("decode", "dep"),
        ("decode", "pure_tp", 2, 1, 2, 1, "real_kv"): count("decode", "pure_tp"),
        ("decode", "tep", 2, 1, 1, 2, "real_kv"): count("decode", "tep"),
    }
    # The pure TP rows and the TEP rows of each phase carry the ids of two cells.
    assert len({row["cell_id"] for row in rows if row["parallel_strategy"] in ("pure_tp", "tep")}) == 4
    # A DEP row carries the batch of one rank, as the points of the FAKE launcher run name it.
    dep = _cell(plan, "decode", "dep")
    dep_decode = sorted(
        (row["batch_size"], row["total_kv_read_tokens"])
        for row in rows
        if (row["workload_kind"], row["parallel_strategy"]) == ("decode", "dep")
    )
    assert dep_decode == sorted(
        (point["batch_size"], point["total_kv_read_tokens"]) for point in _run_points(_request(plan, dep))
    )

    # A resume reads the two rank files of a DEP cell again and takes them without a rerun.
    attempt_id = checkpoint["cells"][dep.cell_id]["attempt_id"]
    checkpoint["cells"][dep.cell_id] = {"status": "interrupted", "attempt_id": attempt_id}
    del checkpoint["database"]
    (tmp_path / "checkpoints" / "fpm_forward.json").write_text(json.dumps(checkpoint))
    monkeypatch.setattr(selfbench_host, "render_cell", lambda *_a, **_k: pytest.fail("a resume ran a cell again"))

    assert (
        runner.run_collection(
            plan,
            generator_overrides=generator_overrides,
            checkpoint_dir=str(tmp_path / "checkpoints"),
            artifact_root=str(tmp_path / "artifacts"),
            resume=True,
            retry_failed=False,
            database_root=str(tmp_path / "systems"),
        )
        == []
    )

    resumed = json.loads((tmp_path / "checkpoints" / "fpm_forward.json").read_text())
    assert resumed["cells"][dep.cell_id]["status"] == "passed"
    assert resumed["cells"][dep.cell_id]["artifact_recovery"]["original_status"] == "interrupted"
    assert resumed["cells"][dep.cell_id]["runtime_rank_count"] == 2


def test_a_campaign_whose_pod_sent_seeded_ids_for_a_moe_cell_fails_that_cell_and_publishes_nothing(
    tmp_path, monkeypatch
):
    plan, generator_overrides = _resolved()
    # The pod of the one-GPU decode cell left a complete result that says its prompts were seeded token ids.
    # The writer of the pod takes no such result of a model with expert layers, so the double changes the
    # written file; every other rule of the validation accepts it.
    seeded = _cell(plan, "decode", "single")
    monkeypatch.setattr(runner, "KubernetesCellRunner", _fake_cluster(plan, {seeded.cell_id: _seeded_ids}))

    errors = runner.run_collection(
        plan,
        generator_overrides=generator_overrides,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        artifact_root=str(tmp_path / "artifacts"),
        resume=False,
        retry_failed=False,
        database_root=str(tmp_path / "systems"),
    )

    pod = tmp_path / "artifacts" / plan.sha256[:16] / "cells" / seeded.cell_id / "raw" / "pod-0"
    message = _contract_refusal(seeded, pod, _NOT_TEXT.format("'seeded_token_ids'"))
    assert errors == [
        {
            "module": "fpm_forward",
            "cell_id": seeded.cell_id,
            "error_type": "_InvalidGlmMeasurement",
            "error_message": message,
            "classification": "campaign_cell_failed",
        }
    ]
    checkpoint = json.loads((tmp_path / "checkpoints" / "fpm_forward.json").read_text())
    assert {cell_id: record["status"] for cell_id, record in checkpoint["cells"].items()} == {
        cell.cell_id: "failed" if cell is seeded else "passed" for cell in plan.cells
    }
    assert checkpoint["cells"][seeded.cell_id]["error"] == message
    # No table is written for a campaign with a failed cell, so no row carries the label of that cell.
    assert "database" not in checkpoint
    assert not (tmp_path / "systems").exists()

    # A resume looks at the complete files of a failed cell again, to take them without a rerun. They are refused
    # again, so the cell stays failed and is not run: the cluster double of the resume would leave good files.
    # The runner catches what a render raises and marks the cell failed, so the calls are counted here.
    rendered_again = []

    def reject_rerun(*arguments, **_keywords):
        rendered_again.append(arguments)
        raise AssertionError("a failed cell is not run again without --resume-retry-failed")

    monkeypatch.setattr(selfbench_host, "render_cell", reject_rerun)
    runner.run_collection(
        plan,
        generator_overrides=generator_overrides,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        artifact_root=str(tmp_path / "artifacts"),
        resume=True,
        retry_failed=False,
        database_root=str(tmp_path / "systems"),
    )

    assert rendered_again == []
    resumed = json.loads((tmp_path / "checkpoints" / "fpm_forward.json").read_text())
    assert {cell_id: record["status"] for cell_id, record in resumed["cells"].items()} == {
        cell.cell_id: "failed" if cell is seeded else "passed" for cell in plan.cells
    }
    assert resumed["cells"][seeded.cell_id]["error"] == message
    assert "artifact_recovery" not in resumed["cells"][seeded.cell_id]
    assert "database" not in resumed
    assert not (tmp_path / "systems").exists()
    # The files of a failed cell that differ from good ones in nothing are taken: the refusal is this rule's.
    good = _cell(plan, "decode", "tep")
    root = tmp_path / "artifacts" / plan.sha256[:16]
    as_failed = {**resumed["cells"][good.cell_id], "status": "failed"}
    assert runner._recover_completed_attempt(plan, good, root, as_failed)["status"] == "passed"
    assert runner._recover_completed_attempt(plan, seeded, root, resumed["cells"][seeded.cell_id]) is None
