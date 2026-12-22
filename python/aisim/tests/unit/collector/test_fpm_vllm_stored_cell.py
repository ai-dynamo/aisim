# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One cell of a default vLLM collection renders, through the collector, as its stored copy, byte for byte.

``tests/unit/generator/test_fpm_stored_cells.py`` holds a cell of the request of the Generator's own tests,
which is not one a collection builds: there the Generator derives the limits of the engine, and the flags that
a collection sets are absent. The cell of this file goes the way of a collection. ``build_collection_plan``
plans a FAKE model with expert layers on up to two GPUs with no other option, and ``runner._render_cell``
writes the folder of the prefill cell with tp 1 and dp 2 on one node, through
``runner._cell_generator_overrides``: no template version, the limits and the flags of the collector as engine
arguments, a KV-cache dtype and expert parallelism. No GPU, no cluster and no model file are involved, and no
model configuration is looked up by name.

``fixtures/vllm_collection_cell.yaml`` stores four of the five files of that folder as YAML literal blocks,
which keep every byte and the final newline: the pod specification, ``fpm_env.sh`` and ``run.sh`` of the
Generator, and ``collector-runtime-env.sh`` of the runner. The fifth file, ``generator-request.json``, is for
the most part serving defaults of the Generator, so its bytes are not stored; the first test holds which files
the folder has and a few facts of that one.

No test refreshes the stored file and none reads a template as an expected value. Change the stored file by
hand, in the same change that alters the rendered text of this cell (a comment or a blank line of a template
counts, and so does an edit of the inputs below), and review the two against each other. The stored texts hold
the cell id and sixteen digits of the plan hash. Both follow from the inputs of this file and from nothing of
the machine, and the plan hash also from what the planner puts into it beside them, such as the capability, the
policies, the cells, the layouts and their memory admission. So a change of an input or of that part of the
planner shows there first, whether or not the rendered text differs as well; the first test says so before it
compares the texts.
"""

from __future__ import annotations

import argparse
import difflib
import json
import shlex
from pathlib import Path

import pytest
import yaml
from collector.fpm_forward import planner, runner
from collector.fpm_forward.config import FPMCollectionOptions
from collector.fpm_forward.planner import build_collection_plan

from aisim.generator import api as generator_api
from aisim_core.sdk import hf_model_files, perf_database

pytestmark = pytest.mark.unit

AISIM_ROOT = Path(__file__).resolve().parents[3]
STORED_CELL = AISIM_ROOT / "tests/unit/collector/fixtures/vllm_collection_cell.yaml"
# The stored files in the order of the stored document, and the file of the folder that is not stored.
STORED_NAMES = ("k8s_deploy.yaml", "fpm_env.sh", "run.sh", "collector-runtime-env.sh")
REQUEST_NAME = "generator-request.json"
# What the Generator returns: every stored file but the one that the runner writes.
GENERATOR_NAMES = {"k8s_deploy.yaml", "fpm_env.sh", "run.sh"}
# The files that a pod executes or sources.
EXECUTABLE_NAMES = {"fpm_env.sh", "run.sh"}

# The inputs of the plan. The model does not exist: no engine knows the architecture and no checkpoint has these
# sizes. More than one routed expert makes its layers expert layers, and the plan of such a model has the cell
# with data-parallel ranks and expert parallelism (the strategy ``dep``).
FAKE_MODEL = "example-org/fake-moe-model"
FAKE_MODEL_CONFIG = {
    "architectures": ["FakeMoeForCausalLM"],
    "num_attention_heads": 12,
    "num_key_value_heads": 12,
    "hidden_size": 1320,
    "intermediate_size": 2640,
    "num_hidden_layers": 6,
    "vocab_size": 23456,
    "n_routed_experts": 12,
    "max_position_embeddings": 6789,
}
FAKE_IMAGE = "example.invalid/fake-collection:test"
SYSTEM = "h200_sxm"
VLLM_VERSION = "0.33.0"
MAX_GPUS = 2
# The memory share of the second test, as --fpm-gpu-memory-utilization takes it.
MEMORY_SHARE = 0.85

# The labels of the pod that carry the two ids (runner.py ``_cell_generator_overrides``), and how many digits
# of the plan hash the label holds.
CELL_LABEL = "aiconfigurator.nvidia.com/cell"
PLAN_LABEL = "aiconfigurator.nvidia.com/plan"
PLAN_HASH_DIGITS = 16
COMMAND_LINE_START = "engine_command=("


@pytest.fixture(autouse=True)
def _render_from_the_inputs_alone(monkeypatch, tmp_path):
    """Plan and render from the inputs of this file alone, so that the stored bytes hold on every machine.

    Three things of the process reach the cell. The plan hash covers the source revision, which is a fixed word
    here, and the memory admission of every layout, whose estimate is unavailable here (the real one would look
    the FAKE model up by name). The pod and its node count follow the hardware file of the system, which comes from
    the packaged files when the process holds no other root. The rest keeps the shell of a run and the caches of
    the machine away from the code that a plan and a render call into: the names that the hardware lookup, the
    data library, the runner, the Slurm paths and the planner read are taken out of the environment, and the
    caches of the model files and of the data library are folders of the test.
    """

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    monkeypatch.setattr(hf_model_files, "default_cache_root", lambda: tmp_path / "hf-model-configs")
    for name in (
        "AICONFIGURATOR_SYSTEMS_PATH",
        "AISIM_OP_LATENCY_LOCAL",
        "VLLM_BATCH_INVARIANT",
        "SLURM_JOB_ID",
        "FPM_COLLECTOR_SOURCE_REVISION",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "data-cache"))


def _stored() -> dict[str, str]:
    """The stored texts by file name, in the order of the stored document."""
    stored = yaml.safe_load(STORED_CELL.read_bytes().decode("utf-8"))
    assert list(stored) == list(STORED_NAMES)
    assert all(isinstance(text, str) for text in stored.values())
    return stored


def _deployment() -> dict:
    """The deployment inputs of the collection: an image and nothing else."""
    return {"K8sConfig": {"k8s_image": FAKE_IMAGE}}


def _plan(tmp_path: Path, **options):
    """The plan of a collection of the FAKE model with no option but the GPU cap and ``options``."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps(FAKE_MODEL_CONFIG), encoding="utf-8")
    return build_collection_plan(
        backend="vllm",
        model_path=FAKE_MODEL,
        model_architecture=FAKE_MODEL_CONFIG["architectures"][0],
        system=SYSTEM,
        selected_ops={"attention_context", "attention_generation"},
        has_model_cases=False,
        # The backend is among the arguments, as on the command line: the default of the power option depends on it.
        options=FPMCollectionOptions.from_args(argparse.Namespace(backend="vllm", fpm_max_gpus=MAX_GPUS, **options)),
        model_config_path=str(config),
        collector_config={"runtime_backend_version": VLLM_VERSION, "aic_database_version": VLLM_VERSION},
        generator_overrides=_deployment(),
    )


def _cell(plan):
    """The prefill cell of ``plan`` that runs both GPUs as data-parallel ranks with expert parallelism."""
    cells = [
        cell
        for cell in plan.cells
        if (cell.workload_kind, cell.parallel_strategy, cell.topology.dp) == ("prefill", "dep", MAX_GPUS)
    ]
    assert len(cells) == 1, [(cell.workload_kind, cell.parallel_strategy, cell.topology) for cell in plan.cells]
    topology = cells[0].topology
    assert (topology.tp, topology.pp, topology.dp, topology.moe_tp, topology.moe_ep) == (1, 1, 2, 1, 2)
    return cells[0]


def _render(plan, cell, folder: Path) -> dict[str, str]:
    """Write the folder of ``cell`` as the cell loop of the runner does, and return what the render returns."""
    folder.mkdir()
    return runner._render_cell(plan, cell, folder, _deployment())


def _text(path: Path) -> str:
    """The text of a file without any translation of its line ends."""
    return path.read_bytes().decode("utf-8")


def _stored_ids(stored: dict[str, str]) -> tuple[str, str]:
    """The cell id and the digits of the plan hash that the stored pod specification holds."""
    labels = yaml.safe_load(stored["k8s_deploy.yaml"])["metadata"]["labels"]
    return labels[CELL_LABEL], labels[PLAN_LABEL]


def _inputs_changed(stored: dict[str, str], plan, cell) -> str:
    """What a failure says when the ids of the stored texts are not those of the plan of this file."""
    stored_cell_id, stored_plan_digits = _stored_ids(stored)
    return (
        "the ids of the stored texts are not those of the plan of this file: an input of the plan changed, or what "
        "the planner puts into the plan hash did, and the rendered text may differ as well. "
        f"{STORED_CELL.relative_to(AISIM_ROOT)} holds the cell id {stored_cell_id} and the plan hash digits "
        f"{stored_plan_digits}, and the plan of this file gives {cell.cell_id} and "
        f"{plan.sha256[:PLAN_HASH_DIGITS]}. The cell id covers the backend, the model path, the system, the phase, "
        "the layout, the dtypes and the backend policy. The plan hash covers every input of build_collection_plan "
        "in this file, the model configuration, the defaults of the options and the revision word of the fixture, "
        "and what the planner puts beside them, such as the capability, the policies, the cells, the layouts and "
        "their memory admission. When the change is meant, put the ids of this message into the stored file by "
        "hand in the same change; the comparison of the texts follows."
    )


def _command_lines(text: str) -> list[str]:
    """The lines of a file that set the engine command: one in a ``run.sh``, none in another file."""
    return [line for line in text.splitlines() if line.startswith(COMMAND_LINE_START)]


def _command(run_script: str) -> list[str]:
    """The words of the engine command of a ``run.sh``, as the shell splits the one line that sets them."""
    lines = _command_lines(run_script)
    assert len(lines) == 1 and lines[0].endswith(")"), lines
    return shlex.split(lines[0][len(COMMAND_LINE_START) : -1])


def _without_command(run_script: str) -> list[str]:
    """Every line of a ``run.sh`` but the one that sets the engine command."""
    return [line for line in run_script.splitlines(keepends=True) if not line.startswith(COMMAND_LINE_START)]


def _difference(name: str, stored: str, rendered: bytes) -> str:
    """A unified diff from the stored text of ``name`` to the rendered file, empty when the bytes are equal.

    The engine command of ``run.sh`` is one line of more than a thousand characters, so a changed command is
    shown a second time, one word a line.
    """
    if rendered == stored.encode("utf-8"):
        return ""
    text = rendered.decode("utf-8", errors="replace")
    shown = []
    for line in difflib.unified_diff(
        stored.splitlines(keepends=True),
        text.splitlines(keepends=True),
        fromfile=f"{name} as stored",
        tofile=f"{name} as rendered",
    ):
        # A carriage return is shown, and so is a last line that does not end.
        line = line.replace("\r", "\\r")
        shown.append(line if line.endswith("\n") else line + "\n\\ no newline at the end\n")
    before, after = _command_lines(stored), _command_lines(text)
    if len(before) == len(after) == 1 and before != after:
        words = difflib.unified_diff(
            before[0].split(),
            after[0].split(),
            fromfile="the words of the engine command as stored",
            tofile="the words of the engine command as rendered",
            lineterm="",
            n=1,
        )
        for position, word in enumerate(words):
            # The two head lines and the range lines stay as they are. A word is set off from its sign: most
            # words of a command begin with dashes.
            shown.append(f"{word}\n" if position < 2 or word.startswith("@@") else f"{word[:1]} {word[1:]}\n")
    return "".join(shown) or f"{name}: the bytes differ and the decoded lines do not\n"


def _keys(document) -> set[str]:
    """Every key of every mapping of a parsed JSON document."""
    if isinstance(document, dict):
        return set(document).union(*(_keys(value) for value in document.values()))
    if isinstance(document, list):
        return set().union(*(_keys(value) for value in document))
    return set()


def test_a_default_vllm_collection_cell_renders_as_stored(tmp_path, monkeypatch):
    stored = _stored()
    plan = _plan(tmp_path)
    cell = _cell(plan)
    folder = tmp_path / "cell"
    sent = []
    generate = generator_api.generate_from_request

    def generate_and_keep(request, **keywords):
        sent.append(request)
        return generate(request, **keywords)

    # The render looks the function up at each call, so it takes this one, which renders as the real one does.
    monkeypatch.setattr(generator_api, "generate_from_request", generate_and_keep)

    returned = _render(plan, cell, folder)

    # One request, with no template version: a collection refuses the option that names one (entry.py), so its
    # cells come from the unversioned templates.
    assert [(request.backend.generated_config_version, request.emit.deployment_target) for request in sent] == [
        (None, "fpm")
    ]
    assert sorted(path.name for path in folder.iterdir()) == sorted([*STORED_NAMES, REQUEST_NAME])
    assert returned.keys() == GENERATOR_NAMES
    for name in sorted(returned):
        assert returned[name] == _text(folder / name), name

    # The ids first: a changed input of the plan moves them, and a diff of ids alone would not say so.
    assert _stored_ids(stored) == (cell.cell_id, plan.sha256[:PLAN_HASH_DIGITS]), _inputs_changed(stored, plan, cell)

    # Bytes of the written files, so that a writer that changes line ends or rewrites a file is noticed; whole
    # texts, so that every line, comment and blank line of the cell is held, and nothing besides them.
    differences = {name: _difference(name, stored[name], (folder / name).read_bytes()) for name in STORED_NAMES}
    changed = [name for name in STORED_NAMES if differences[name]]
    if changed:
        pytest.fail(
            f"the cell is not rendered as stored in {', '.join(changed)}. The stored texts are in "
            f"{STORED_CELL.relative_to(AISIM_ROOT)}. No test refreshes that file: when the change of the rendered "
            "text is meant, change the stored file by hand in the same change and review the two against each "
            "other.\n\n" + "\n".join(differences[name] for name in changed)
        )

    # The writer of the Generator adds the three execute bits to what the umask of the process left, so those
    # bits are the cell's own and the rest of a mode is not.
    for path in folder.iterdir():
        assert (path.stat().st_mode & 0o111) == (0o111 if path.name in EXECUTABLE_NAMES else 0), path.name

    # The fifth file holds what the cell was rendered from. Its bytes are not stored; these facts of it are held.
    request = json.loads((folder / REQUEST_NAME).read_bytes())
    assert isinstance(request, dict)
    # No key of it names a template version.
    assert "generated_config_version" not in _keys(request)
    worker = request["params"]["agg"]
    # The model path and the tensor-parallel size are those of the request that was sent to the Generator.
    assert request["ServiceConfig"]["model_path"] == sent[0].model.model_path == FAKE_MODEL
    assert worker["tensor_parallel_size"] == sent[0].topology.roles["agg"].tensor_parallel_size == cell.topology.tp
    words = _command(stored["run.sh"])
    # The limits are the collector's. The Generator is told to derive none, and the arguments of the collector,
    # its two limits among them, stand in the engine command as the request holds them.
    assert request["preserve_engine_limits"] is True
    arguments = worker["extra_cli_args"]
    assert {"--max-model-len", "--max-num-batched-tokens"} <= set(arguments)
    start = words.index(arguments[0])
    assert words[start : start + len(arguments)] == arguments
    # The KV-cache dtype and the expert parallelism of the cell, which the Generator writes as flags.
    assert worker["kv_cache_dtype"] == cell.kv_cache_dtype == words[words.index("--kv-cache-dtype") + 1]
    assert (worker["moe_tensor_parallel_size"], worker["moe_expert_parallel_size"]) == (1, 2)
    assert "--enable-expert-parallel" in words


def test_the_memory_share_option_adds_one_flag_to_the_stored_command(tmp_path):
    """The memory share is an option of a collection that the default cell does not carry.

    With it the engine command is the stored one with one flag more, and every other line of ``run.sh`` is the
    stored one. The option is part of the plan hash and not of the cell id, so the pod specification differs
    from the stored one in the digits of the plan hash alone, and the two environment files are the stored ones.
    """
    stored = _stored()
    stored_cell_id, stored_plan_digits = _stored_ids(stored)
    plan = _plan(tmp_path, fpm_gpu_memory_utilization=MEMORY_SHARE)
    cell = _cell(plan)
    folder = tmp_path / "cell"

    _render(plan, cell, folder)

    assert cell.cell_id == stored_cell_id, "the inputs of the plan changed: the first test of this file says how"
    plan_digits = plan.sha256[:PLAN_HASH_DIGITS]
    assert plan_digits != stored_plan_digits

    words = _command(stored["run.sh"])
    place = words.index("--enable-expert-parallel") + 1
    run_script = _text(folder / "run.sh")
    assert _command(run_script) == [*words[:place], "--gpu-memory-utilization", str(MEMORY_SHARE), *words[place:]]
    assert _without_command(run_script) == _without_command(stored["run.sh"])
    for name in ("fpm_env.sh", "collector-runtime-env.sh"):
        assert (folder / name).read_bytes() == stored[name].encode("utf-8"), name
    assert stored["k8s_deploy.yaml"].count(stored_plan_digits) == 1
    assert _text(folder / "k8s_deploy.yaml") == stored["k8s_deploy.yaml"].replace(stored_plan_digits, plan_digits)
