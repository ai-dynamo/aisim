# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The self-benchmark registry of the collector host: the function that chooses the path of a plan, the shared
modules that ask it, and what the SGLang backend refuses when a plan is made.

No SGLang, no GPU and no cluster are involved. The plans are those of ``test_fpm_sglang_host``: a FAKE dense
model and a FAKE model with expert layers, each given by its config file.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import pytest
import yaml
from collector.fpm_forward import cli, planner, runner, sglang_backend
from collector.fpm_forward.capabilities import resolve_model_capability
from collector.fpm_forward.config import FPMCollectionOptions
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.selfbench_api import Backend
from collector.fpm_forward.selfbench_registry import (
    BACKENDS,
    selfbench_backend,
)
from collector.fpm_forward.types import ParallelTopology

from .test_fpm_selfbench_contract import AISIM_ROOT, request_document
from .test_fpm_sglang_host import (
    _EVEN_DECODE,
    _EVEN_PREFILL,
    DENSE_CONFIG,
    MODEL,
    MOE_CONFIG,
    MOE_MODEL,
    SYSTEM,
    _cli_argv,
    _config,
    _moe_plan_inputs,
    _options,
    _plan_inputs,
    _points_file,
)

pytestmark = pytest.mark.unit

GLM_ARCHITECTURE = "GlmMoeDsaForCausalLM"
GLM_CONFIG = {**MOE_CONFIG, "architectures": [GLM_ARCHITECTURE]}


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout and without a memory estimate, as ``test_fpm_sglang_host`` does."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)


def _refusal(**inputs) -> str:
    """The text with which ``build_collection_plan`` refuses ``inputs``."""
    with pytest.raises(ValueError) as refused:
        build_collection_plan(**inputs)
    return str(refused.value)


def _sglang_table() -> dict:
    return selfbench_backend("sglang").capabilities("0.5.23")


# ---------------------------------------------------------------------------------------------------------------
# The registry and the function that chooses the path
# ---------------------------------------------------------------------------------------------------------------


class _CasePlanWasAsked(Exception):
    pass


def _collect_py(monkeypatch, capsys, *argv: str) -> tuple[str, list[str]]:
    """What ``collect.py`` says of ``argv`` on its error stream, and the backends it asked a case plan for."""
    from collector import collect, model_cases

    asked = []

    def case_plan(**arguments):
        asked.append(arguments["backend"])
        raise _CasePlanWasAsked

    monkeypatch.setattr(model_cases, "build_collection_case_plan", case_plan)
    monkeypatch.setattr(sys, "argv", ["collect.py", *argv])
    # ``collect.py`` puts the model of the command line into the environment before it asks for a case plan.
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "")
    with pytest.raises((SystemExit, _CasePlanWasAsked)) as stopped:
        collect.main()
    assert stopped.type is _CasePlanWasAsked or stopped.value.code == 2
    return capsys.readouterr().err.rpartition("error: ")[2].strip(), asked


def test_collect_py_refuses_an_fpm_collection_without_a_backend_before_anything_is_planned(monkeypatch, capsys):
    fpm = ("--ops", "fpm_forward", "--model-path", MODEL)

    assert _collect_py(monkeypatch, capsys, *fpm) == ("fpm_forward requires --backend: one of sglang, vllm", [])
    # The refusal stands before the one that asks for a model.
    said, asked = _collect_py(monkeypatch, capsys, "--ops", "fpm_forward")
    assert (said, asked) == ("fpm_forward requires --backend: one of sglang, vllm", [])


@pytest.mark.parametrize("backend", ["sglang", "vllm", "trtllm"])
def test_collect_py_takes_an_fpm_collection_of_a_backend_that_is_named_as_far_as_its_plan(monkeypatch, capsys, backend):
    # A backend that is typed is not the default: trtllm too goes on to the plan, which refuses it there.
    said, asked = _collect_py(monkeypatch, capsys, "--backend", backend, "--ops", "fpm_forward", "--model-path", MODEL)

    assert (said, asked) == ("", [backend])


def test_collect_py_keeps_trtllm_as_the_backend_of_every_other_op_without_a_backend(monkeypatch, capsys):
    assert _collect_py(monkeypatch, capsys, "--ops", "gemm", "--model-path", MODEL) == ("", ["trtllm"])
    assert _collect_py(monkeypatch, capsys, "--model-path", MODEL) == ("", ["trtllm"])


@pytest.mark.parametrize("name", list(BACKENDS))
def test_a_backend_stands_in_the_registry_under_its_own_name_with_its_own_table(name):
    backend = BACKENDS[name]

    assert isinstance(backend, Backend)
    assert backend.name == name == backend.rules.backend
    table = backend.capabilities(None)
    contract.check_capabilities(table)
    assert table["backend"] == name


# ---------------------------------------------------------------------------------------------------------------
# The shared modules
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "backend", [{"backend": "trtllm"}, {"backend": None}, {}], ids=["trtllm", "none", "no attribute"]
)
def test_options_outside_the_registry_measure_power_unless_it_is_switched_off(backend):
    def measured(**asked):
        return FPMCollectionOptions.from_args(argparse.Namespace(**backend, fpm_max_gpus=1, **asked)).measure_power

    assert measured() is True
    assert measured(fpm_measure_power=None) is True
    assert measured(fpm_measure_power=False) is False


def test_the_power_default_of_a_backend_of_the_registry_is_the_one_the_backend_gives(monkeypatch):
    def measured() -> bool:
        return FPMCollectionOptions.from_args(argparse.Namespace(backend="sglang", fpm_max_gpus=1)).measure_power

    assert measured() is False
    monkeypatch.setattr(sglang_backend.SglangBackend, "power_by_default", True)
    assert measured() is True


def test_the_point_generation_words_of_a_plan_are_those_its_backend_gives(tmp_path):
    def words(backend: str) -> tuple[str, ...]:
        saved = build_collection_plan(**_plan_inputs(tmp_path, backend=backend)).to_dict()["point_generation"]
        return saved["owner"], saved["point_admission"], saved["precondition"]

    assert words("sglang") == tuple(sglang_backend.SglangBackend.point_generation)
    # A plan of a backend outside the registry names Dynamo's scheduler.
    dynamo = ("dynamo.vllm.instrumented_scheduler.InstrumentedScheduler", "dynamo_live_scheduler")
    assert words("vllm") == (*dynamo, "vllm_engine_initialized")


def _moe_capability(tmp_path, backend: str):
    """What the collector resolves for the FAKE model with expert layers under ``backend``."""
    return resolve_model_capability(
        backend=backend,
        model_path=MOE_MODEL,
        model_architecture=MOE_CONFIG["architectures"][0],
        selected_ops={"attention_context", "attention_generation"},
        has_model_cases=False,
        system=SYSTEM,
        requested_weight_quantizations=(),
        requested_kv_cache_dtypes=("auto",),
        model_config_path=_config(tmp_path, MOE_CONFIG),
        database_version="0.5.23",
        checkpoint_native_dtypes=True,
    )


@pytest.mark.parametrize(("backend", "pure_tp"), [("vllm", True), ("sglang", True), ("trtllm", False)])
def test_pure_tp_is_planned_for_vllm_and_for_a_backend_of_the_registry_that_has_the_layout(tmp_path, backend, pure_tp):
    capability = _moe_capability(tmp_path, backend)

    assert capability.is_moe
    assert capability.allow_pure_tp is pure_tp


_LOADED = """
import sys
before = set(sys.modules)
sys.path.insert(0, {root!r})
import {module}
loaded = sorted(set(sys.modules) - before)
print("\\n".join(name for name in loaded if name.partition(".")[0] not in sys.stdlib_module_names))
"""


def _loaded_by(module: str, *flags: str) -> list[str]:
    """The modules outside the standard library that a fresh interpreter loads when it imports ``module``."""
    code = _LOADED.format(root=str(AISIM_ROOT), module=module)
    # -I: no variable of this process and no user folder reach the interpreter.
    done = subprocess.run(
        [sys.executable, "-I", "-B", *flags, "-c", code], capture_output=True, text=True, check=False, timeout=60
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.split()


# ---------------------------------------------------------------------------------------------------------------
# What the SGLang backend refuses when a plan is made
# ---------------------------------------------------------------------------------------------------------------


def _sglang_request() -> dict:
    """A request for an SGLang cell that the table accepts."""
    document = request_document()
    document["target"].update(backend="sglang", backend_version="0.5.23")
    document["engine"] = {"kv_cache_dtype": "bfloat16"}
    return document


# An option of the collector that planning refuses by a rule of the table, the rule and its value, and the field
# and the value of a request that asks the pod for the same thing.
TABLE_REFUSALS = [
    pytest.param(
        {"fpm_prefill_cudagraph_policy": "explicit"},
        ("engine.graphs.policy", "explicit"),
        ("engine", "graphs", {"policy": "explicit"}),
        id="graph policy",
    ),
    pytest.param(
        {"fpm_kv_cache_dtypes": ["int8"]},
        ("engine.kv_cache_dtype", "int8"),
        ("engine", "kv_cache_dtype", "int8"),
        id="KV-cache label",
    ),
]


@pytest.mark.parametrize(("option", "rule", "requested"), TABLE_REFUSALS)
def test_a_refusal_of_the_table_has_one_text_for_a_plan_and_for_a_request(tmp_path, option, rule, requested):
    table = _sglang_table()
    # The facts of a cell of one rank that measures no power, which the plan and the request below are of.
    text = contract.capability_refusal(table, *rule, contract.capability_facts())
    assert text is not None

    assert _refusal(**_plan_inputs(tmp_path, options=_options(**option))) == text

    document = _sglang_request()
    assert contract.request_refusals(table, document) == []
    section, key, value = requested
    document.setdefault(section, {})[key] = value
    assert [refusal["message"] for refusal in contract.request_refusals(table, document)] == [text]


@pytest.mark.parametrize(("held", "missing"), [("prefill", "decode"), ("decode", "prefill")])
def test_a_points_file_without_a_point_for_a_phase_of_the_plan_is_refused_with_the_ways_on(tmp_path, held, missing):
    points = {"prefill": [_EVEN_PREFILL], "decode": [_EVEN_DECODE], missing: []}
    file = _points_file(tmp_path, points["prefill"], points["decode"])
    text = (
        "--fpm-benchmark-points-file is not supported with --backend sglang as it is: "
        f"{missing}: the file holds no point for a phase that runs: add {missing} points to the file, "
        f"or plan the {held} phase alone with --fpm-worker-type {held}"
    )

    # A plan runs both phases unless it names one, and it is refused for the phase the file has no point for.
    options = _options(fpm_benchmark_points_file=file)
    assert options.workload_kinds == ("prefill", "decode")
    assert _refusal(**_plan_inputs(tmp_path, options=options)) == text
    # So is the plan of that phase alone.
    alone = _options(fpm_worker_type=missing, fpm_benchmark_points_file=file)
    assert _refusal(**_plan_inputs(tmp_path, options=alone)) == text

    # The second way the text names: the plan of the other phase alone takes the file as it is.
    other = _options(fpm_worker_type=held, fpm_benchmark_points_file=file)
    plan = build_collection_plan(**_plan_inputs(tmp_path, options=other))
    assert plan.cells and {cell.workload_kind for cell in plan.cells} == {held}
    assert plan.options.benchmark_points_sha256 == options.benchmark_points_sha256


def test_every_cell_shape_of_a_plan_is_held_against_the_backend(tmp_path, monkeypatch):
    sizes = {"pp": 1, "dp": 1, "moe_tp": 1, "moe_ep": 1, "cp": 1}
    measured, refused = ParallelTopology(tp=1, **sizes), ParallelTopology(tp=2, **{**sizes, "pp": 2})

    # One shape is one the launcher measures and the other is not, wherever it stands.
    for shapes in ((measured, refused), (refused, measured)):
        monkeypatch.setattr(planner, "enumerate_fpm_topologies", lambda *, _shapes=shapes, **_kwargs: _shapes)
        text = _refusal(**_plan_inputs(tmp_path))
        assert text.startswith("SGLang FPM collection supports tensor-parallel cells only")
        assert "'pp': 2" in text


def _glm_plan_inputs(tmp_path, **overrides) -> dict:
    """The inputs of an SGLang collection of a FAKE model with expert layers of the GLM architecture."""
    model = {"model_architecture": GLM_ARCHITECTURE, "model_config_path": _config(tmp_path, GLM_CONFIG)}
    return _moe_plan_inputs(tmp_path, **{**model, **overrides})


def test_a_model_whose_cells_start_with_vllm_only_flags_is_refused_when_the_plan_is_made(tmp_path):
    assert _refusal(**_glm_plan_inputs(tmp_path)) == (
        "SGLang FPM collection does not support the architecture GlmMoeDsaForCausalLM: the collector starts a "
        "cell of that model with the vLLM flags --trust-remote-code and --reasoning-parser, and an SGLang cell "
        "has no translation for them"
    )

    # A vLLM plan of the same model is made, and so is an SGLang plan of the same config under another name.
    vllm = build_collection_plan(**_glm_plan_inputs(tmp_path, backend="vllm"))
    assert vllm.capability.architecture == GLM_ARCHITECTURE
    assert build_collection_plan(**_moe_plan_inputs(tmp_path)).cells


def test_the_flags_named_for_the_refused_architecture_are_those_the_runner_adds(tmp_path):
    def engine_arguments(inputs: dict) -> list[str]:
        """What the runner hands the engine of the first cell of the vLLM plan of ``inputs``."""
        plan = build_collection_plan(**{**inputs, "backend": "vllm"})
        return runner._cell_generator_overrides(plan, plan.cells[0], {})["params"]["agg"]["extra_cli_args"]

    # One config under two names: the architecture and another one.
    with_the_architecture = engine_arguments(_glm_plan_inputs(tmp_path))
    without_it = engine_arguments(_moe_plan_inputs(tmp_path))

    added = tuple(argument.partition("=")[0] for argument in with_the_architecture if argument not in without_it)

    assert added == ("--trust-remote-code", "--reasoning-parser")
    assert {GLM_ARCHITECTURE: added} == sglang_backend._VLLM_ONLY_MODEL_FLAGS


def test_a_refused_variable_of_an_operator_refuses_a_plan_and_one_without_effect_is_named_when_the_plan_is_made(
    tmp_path, capsys
):
    # Two entries of the deployment inputs under names that a request replaces: one that the backend refuses
    # and one that has no effect.
    extra_env = [{"name": "DYN_BENCH_POOL_TAG", "value": "tag"}, {"name": "DYN_BENCHMARK_MODE", "value": "abc"}]
    overrides = {"K8sConfig": {"extra_env": extra_env}}

    refused = _refusal(**_plan_inputs(tmp_path, options=_options(), generator_overrides=overrides))
    assert refused == "K8sConfig.extra_env sets DYN_BENCH_POOL_TAG: it is not supported. Remove it."
    # Nothing is printed for a plan that is not made.
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")

    # Without the refused entry the plan is made, and only then the entry without an effect is named.
    del extra_env[0]
    assert build_collection_plan(**_plan_inputs(tmp_path, options=_options(), generator_overrides=overrides)).cells
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "fpm_forward: no effect on an SGLang cell: K8sConfig.extra_env sets DYN_BENCHMARK_MODE. An SGLang cell "
        "reads none of them, and the result of a cell names each one its pod held.\n"
    )


# ---------------------------------------------------------------------------------------------------------------
# The table of the architectures an SGLang plan is refused for
# ---------------------------------------------------------------------------------------------------------------

# The five rows of ``sglang_backend._REFUSED_ARCHITECTURES`` beside that of the collector's flags: where the
# name of a row is looked for, and what the table leaves as it is. The reason of a row is the backend's own
# text: a refusal is held here by its start, which names the architecture.
REFUSED_NAMES = (
    "DeepseekV4ForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration",
    "MiniMaxM3SparseForCausalLM",
    "MiniMaxM3VLForConditionalGeneration",
    "MiniMaxM3ForCausalLM",
)


def _architecture_refusal(name: str) -> str:
    """The start of the text with which an SGLang plan is refused for the architecture ``name``."""
    return f"SGLang FPM collection does not support the architecture {name}: "


def _flat(name: str) -> dict:
    return {**MOE_CONFIG, "architectures": [name]}


def _wrapper(name: str, decoder: dict) -> dict:
    return {"architectures": [name], "text_config": decoder}


def _named_inputs(tmp_path, document: dict, declared: str | None, **overrides) -> dict:
    """The inputs of a collection of a FAKE model whose config is ``document``, in a file of its own."""
    path = tmp_path / f"config-{len(list(tmp_path.iterdir()))}.json"
    path.write_text(json.dumps(document))
    return _moe_plan_inputs(tmp_path, model_architecture=declared, model_config_path=str(path), **overrides)


# The ways in which the FAKE config of a plan names an architecture: the config for a name, and whether the
# plan declares the name as well (``model_architecture``). The collector's name of the architecture of such a
# config is the first entry of the list of the text decoder where the decoder has one, else the first entry of
# the list at the top of the file. The name is in the list at the top of the file and is the collector's name,
# unless the line above a way says otherwise.
WAYS = [
    pytest.param(_flat, True, id="flat, declared"),
    # The list alone: the collector's name is that of the decoder.
    pytest.param(
        lambda name: _wrapper(name, _flat("InnerDecoderForCausalLM")), True, id="wrapper, decoder names another"
    ),
    # The collector's name alone: the list names the wrapper.
    pytest.param(
        lambda name: _wrapper("OtherWrapperForConditionalGeneration", _flat(name)),
        False,
        id="another wrapper, decoder names it",
    ),
    # The list alone, in its second place: the collector's name is the first entry.
    pytest.param(
        lambda name: {**MOE_CONFIG, "architectures": ["OtherForCausalLM", name]}, False, id="second of two entries"
    ),
]


@pytest.mark.parametrize("name", REFUSED_NAMES)
@pytest.mark.parametrize(("document", "declared"), WAYS)
def test_a_model_that_names_a_refused_architecture_is_refused_with_the_reason_of_its_row(
    tmp_path, name, document, declared
):
    inputs = _named_inputs(tmp_path, document(name), name if declared else None)

    assert _refusal(**inputs).startswith(_architecture_refusal(name))


def test_a_name_beside_a_row_of_the_table_is_planned(tmp_path):
    # The name of a row in lower case, with a letter behind it and with a letter in front of it, in the list at
    # the top of the file and as the collector's name.
    for row in (GLM_ARCHITECTURE, *REFUSED_NAMES):
        for name in (row.lower(), f"{row}X", f"X{row}"):
            assert build_collection_plan(**_named_inputs(tmp_path, _flat(name), name)).cells, name


def test_plan_only_refuses_a_refused_architecture_and_prints_no_plan(tmp_path, monkeypatch, capsys):
    name = "MiniMaxM3VLForConditionalGeneration"
    # main() sets this variable; registering it here restores the environment after the test.
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", MODEL)
    versions = ("--fpm-backend-version", "0.5.23", "--fpm-runtime-backend-version", "0.5.23")
    # The later value of an option that is given twice stands: the model of the command is a dense one of the
    # architecture.
    config = _config(tmp_path, {**DENSE_CONFIG, "architectures": [name]})
    model = ("--model-architecture", name, "--fpm-model-config", config)

    with pytest.raises(SystemExit) as ended:
        cli.main(_cli_argv(tmp_path, "--fpm-prefill-cudagraph-policy", "runtime", *versions, *model))

    assert ended.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.rpartition("error: ")[2].startswith(_architecture_refusal(name))


def test_a_vllm_plan_of_a_refused_architecture_is_the_one_that_is_made_without_the_table(tmp_path, monkeypatch):
    name = "DeepseekV4ForCausalLM"
    inputs = _named_inputs(tmp_path, _flat(name), name, backend="vllm")

    with_the_table = build_collection_plan(**inputs)
    assert with_the_table.capability.architecture == name
    monkeypatch.setattr(sglang_backend, "_REFUSED_ARCHITECTURES", {})
    without_it = build_collection_plan(**inputs)

    assert with_the_table.sha256 == without_it.sha256
    assert [cell.cell_id for cell in with_the_table.cells] == [cell.cell_id for cell in without_it.cells]
    # Without the table the SGLang plan of the model is made as well.
    assert build_collection_plan(**{**inputs, "backend": "sglang"}).cells


def test_deepseek_v41_is_refused_for_its_execution_identity(tmp_path):
    name = "DeepseekV41ForCausalLM"
    refused = _refusal(**_named_inputs(tmp_path, _flat(name), name))
    assert refused.startswith("SGLang FPM collection does not support a model with an FPM execution identity (")


def test_no_architecture_with_vllm_engine_arguments_in_the_generators_facts_gets_an_sglang_plan(tmp_path):
    facts = yaml.safe_load((AISIM_ROOT / "src/aisim/generator/facts/models.yaml").read_text())["models"]
    # The architectures of every model to which the facts give engine arguments of the vLLM worker: by an entry
    # for that backend, or by one that names no backend and so holds for each (facts/apply.py).
    architectures = {
        model_id: model.get("match", {}).get("architectures")
        for model_id, model in facts.items()
        if any(
            entry.get("match", {}).get("backend") in (None, "vllm") and entry.get("backend_args")
            for entry in model.get("defaults", ())
        )
    }
    # The facts hold such models, and each of them names an architecture: one that named none would not be
    # held against a plan here.
    assert architectures and all(architectures.values())

    for name in sorted({name for names in architectures.values() for name in names}):
        refused = _refusal(**_named_inputs(tmp_path, _flat(name), name))
        assert refused.startswith("SGLang FPM collection does not support "), name
