# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The self-benchmark registry of the collector host: the function that chooses the path of a plan, the shared
modules that ask it, and what the SGLang backend refuses when a plan is made.

No SGLang, no GPU and no cluster are involved. The plans are those of ``test_fpm_sglang_host``: a FAKE dense
model and a FAKE model with expert layers, each given by its config file.
"""

from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import inspect
import json
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml
from collector.fpm_forward import cli, planner, runner, sglang_backend
from collector.fpm_forward.capabilities import resolve_model_capability
from collector.fpm_forward.config import FPMCollectionOptions
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_rules as rules
from collector.fpm_forward.selfbench_api import Backend, PointGeneration
from collector.fpm_forward.selfbench_registry import (
    BACKENDS,
    OUTSIDE_THE_CONTRACT,
    selfbench_backend,
    selfbench_backend_names,
)
from collector.fpm_forward.types import ParallelTopology

from aisim_core.sdk.fpm_identity import LEGACY_EXECUTION_IDENTITY

from .test_fpm_selfbench_contract import AISIM_ROOT, request_document
from .test_fpm_sglang_host import (
    _EVEN_DECODE,
    _EVEN_PREFILL,
    _UNEVEN_PREFILL,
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

FPM_FORWARD = AISIM_ROOT / "collector/fpm_forward"
# The modules that plan, run, validate and publish the cells of every backend.
SHARED_MODULES = (
    "planner.py",
    "config.py",
    "capabilities.py",
    "cli.py",
    "entry.py",
    "runner.py",
    "native_artifact.py",
    "database.py",
    "repeatability.py",
    "readiness.py",
)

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


def test_selfbench_backend_gives_the_backend_of_a_registry_name_and_none_for_every_other_value():
    assert list(BACKENDS) == ["sglang"]
    assert selfbench_backend("sglang") is BACKENDS["sglang"]

    # The two engines outside the contract, no backend at all, and what names nothing. A list cannot be the key
    # of a dict: nothing is raised for it either.
    for name in ("vllm", "trtllm", None, "", "SGLANG", "sglang ", 7, ("sglang",), ["sglang"]):
        assert selfbench_backend(name) is None


def test_the_backends_with_a_self_benchmark_are_those_of_the_registry_and_those_outside_the_contract(monkeypatch):
    assert OUTSIDE_THE_CONTRACT == ("vllm",)
    assert not set(OUTSIDE_THE_CONTRACT) & set(BACKENDS)
    assert selfbench_backend_names() == ("sglang", "vllm")

    # A backend that joins the registry is named with no edit, in its place of the order; a name that stands
    # in both places is named once.
    monkeypatch.setitem(BACKENDS, "alpha", BACKENDS["sglang"])
    monkeypatch.setitem(BACKENDS, "vllm", BACKENDS["sglang"])
    assert selfbench_backend_names() == ("alpha", "sglang", "vllm")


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

    # The text names the backends of the list: one that joins the registry is named with no edit.
    with monkeypatch.context() as patch:
        patch.setitem(BACKENDS, "alpha", BACKENDS["sglang"])
        said, asked = _collect_py(patch, capsys, *fpm)
    assert (said, asked) == ("fpm_forward requires --backend: one of alpha, sglang, vllm", [])


@pytest.mark.parametrize("backend", ["sglang", "vllm", "trtllm"])
def test_collect_py_takes_an_fpm_collection_of_a_backend_that_is_named_as_far_as_its_plan(monkeypatch, capsys, backend):
    # A backend that is typed is not the default: trtllm too goes on to the plan, which refuses it there.
    said, asked = _collect_py(monkeypatch, capsys, "--backend", backend, "--ops", "fpm_forward", "--model-path", MODEL)

    assert (said, asked) == ("", [backend])


def test_collect_py_keeps_trtllm_as_the_backend_of_every_other_op_without_a_backend(monkeypatch, capsys):
    assert _collect_py(monkeypatch, capsys, "--ops", "gemm", "--model-path", MODEL) == ("", ["trtllm"])
    assert _collect_py(monkeypatch, capsys, "--model-path", MODEL) == ("", ["trtllm"])


def test_a_plan_refuses_a_backend_outside_the_list_and_names_the_backends_of_the_list(tmp_path, monkeypatch):
    for backend in ("trtllm", None, "SGLANG"):
        with pytest.raises(ValueError) as refused:
            build_collection_plan(**_plan_inputs(tmp_path, backend=backend))
        assert str(refused.value) == f"FPM collection supports only these backends: sglang, vllm; got {backend!r}"

    monkeypatch.setitem(BACKENDS, "alpha", BACKENDS["sglang"])
    with pytest.raises(ValueError) as refused:
        build_collection_plan(**_plan_inputs(tmp_path, backend="trtllm"))
    assert str(refused.value) == "FPM collection supports only these backends: alpha, sglang, vllm; got 'trtllm'"


@pytest.mark.parametrize("name", list(BACKENDS))
def test_a_backend_stands_in_the_registry_under_its_own_name_with_its_own_table(name):
    backend = BACKENDS[name]

    assert isinstance(backend, Backend)
    assert backend.name == name == backend.rules.backend
    table = backend.capabilities(None)
    contract.check_capabilities(table)
    assert table["backend"] == name


def test_the_sglang_backend_gives_the_rules_and_the_table_of_the_rules_module():
    sglang = selfbench_backend("sglang")

    assert (sglang.name, sglang.distribution) == ("sglang", "sglang")
    assert sglang.rules is rules.RULES
    assert sglang.capabilities("0.5.23") == rules.CAPABILITIES

    # The table a caller gets is its own: what it does to it does not reach the rules.
    of_the_rules = copy.deepcopy(rules.CAPABILITIES)
    for part in sglang.capabilities("0.5.23").values():
        if isinstance(part, dict | list):
            part.clear()
    assert of_the_rules == rules.CAPABILITIES


# ---------------------------------------------------------------------------------------------------------------
# The shared modules
# ---------------------------------------------------------------------------------------------------------------


def _comparisons_with(source: str, word: str) -> list[int]:
    """The lines of ``source`` that compare a value with the string ``word``, alone or in a tuple, list or set."""

    def is_word(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and node.value == word

    def holds_word(node: ast.AST) -> bool:
        return is_word(node) or (isinstance(node, ast.Tuple | ast.List | ast.Set) and any(map(is_word, node.elts)))

    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Compare) and any(map(holds_word, (node.left, *node.comparators)))
    ]


_COMPARISONS = """\
first = backend == "sglang"
second = "sglang" != backend
third = backend in ("vllm", "sglang")
fourth = backend not in ["sglang"]
fifth = backend in {"sglang"}
a_key = {"sglang": backend}
choices = parser.add_argument("--backend", choices=("vllm", "sglang"))
another_name = backend == "vllm"
"""


def test_no_shared_module_compares_the_name_of_a_backend_of_the_registry():
    # The count finds each form of a comparison, and neither the key of a dict nor the choices of an option.
    assert _comparisons_with(_COMPARISONS, "sglang") == [1, 2, 3, 4, 5]

    found = {
        (module, name): _comparisons_with((FPM_FORWARD / module).read_text(), name)
        for module in SHARED_MODULES
        for name in BACKENDS
    }

    assert found == {(module, "sglang"): [] for module in SHARED_MODULES}


def _backend_attributes(source: str) -> set[str]:
    """The attributes that ``source`` reads on a backend object.

    A backend object is what ``selfbench_backend`` returns and what a parameter annotated with ``Backend``
    holds. A read counts on the call of that function itself, and on a name inside the function that binds the
    name to a backend: by assigning it the call, or as such a parameter.
    """

    def of_the_registry(node: ast.AST | None) -> bool:
        if not isinstance(node, ast.Call):
            return False
        return getattr(node.func, "id", getattr(node.func, "attr", None)) == "selfbench_backend"

    tree = ast.parse(source)
    read = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and of_the_registry(node.value)}
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        parameters = (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)
        names = {
            parameter.arg
            for parameter in parameters
            if parameter.annotation is not None
            and any(isinstance(part, ast.Name) and part.id == "Backend" for part in ast.walk(parameter.annotation))
        }
        for node in ast.walk(function):
            if isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr) and of_the_registry(node.value):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                names |= {target.id for target in targets if isinstance(target, ast.Name)}
        read |= {
            node.attr
            for node in ast.walk(function)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in names
        }
    return read


_BACKEND_READS = """\
def by_the_registry(plan):
    backend = selfbench_backend(plan.backend)
    return backend.name, backend.rules.backend, plan.sha256

def by_a_parameter(backend: Backend, other: Backend | None, cell):
    def inner():
        return backend.render
    if (found := registry.selfbench_backend(cell.backend)) is not None:
        return found.check_plan, other.capabilities, cell.cell_id, inner

def on_the_call(name):
    return selfbench_backend(name).distribution

def on_the_name_of_a_backend(backend: str, plan):
    return backend.upper(), plan.backend.lower()
"""


def test_every_attribute_that_the_host_reads_on_a_backend_is_a_member_of_the_protocol():
    # The reader finds a read on the call of the registry, on a name that the call is assigned to and on a
    # parameter of the protocol's type, and none on the name of a backend or on another object.
    found = {"name", "rules", "render", "check_plan", "capabilities", "distribution"}
    assert _backend_attributes(_BACKEND_READS) == found

    members = set(Backend.__annotations__) | {
        name for name, member in vars(Backend).items() if inspect.isfunction(member) and not name.startswith("_")
    }
    # The host module of the registry and the modules that plan, run, validate and publish the cells of every
    # backend.
    read = {
        module: _backend_attributes((FPM_FORWARD / module).read_text())
        for module in ("selfbench_host.py", *SHARED_MODULES)
    }

    outside_the_protocol = {module: sorted(attributes - members) for module, attributes in read.items()}
    assert outside_the_protocol == {module: [] for module in read}
    # They read every member but the capability table, which is the backend's own.
    assert members - set().union(*read.values()) == {"capabilities"}


def test_the_backend_option_offers_the_registry_between_vllm_and_trtllm():
    option = next(action for action in cli._parser()._actions if action.dest == "backend")

    assert option.choices == ("vllm", "sglang", "trtllm")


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


@pytest.mark.parametrize("name", list(BACKENDS))
def test_a_backend_that_measures_power_by_default_names_the_policy_of_its_rows_with_power(name):
    backend = selfbench_backend(name)

    # Rows with power are published under the backend's own policy, so a backend without one may not measure
    # power when the operator does not say.
    assert not (backend.power_by_default and backend.power_measurement_policy is None)
    if name == "sglang":
        # SGLang measures power only when it is asked to, and names the policy AISim's reader holds for it.
        assert backend.power_by_default is False
        assert backend.power_measurement_policy == "sglbench_single_sample_power_window_v1"


def test_the_point_generation_words_of_a_plan_are_those_its_backend_gives(tmp_path, monkeypatch):
    def words(backend: str) -> tuple[str, ...]:
        saved = build_collection_plan(**_plan_inputs(tmp_path, backend=backend)).to_dict()["point_generation"]
        return saved["owner"], saved["point_admission"], saved["precondition"]

    dynamo = ("dynamo.vllm.instrumented_scheduler.InstrumentedScheduler", "dynamo_live_scheduler")
    assert words("sglang") == tuple(sglang_backend.SglangBackend.point_generation)
    assert words("vllm") == (*dynamo, "vllm_engine_initialized")

    other = PointGeneration(owner="another.module", point_admission="another_rule", precondition="another_state")
    monkeypatch.setattr(sglang_backend.SglangBackend, "point_generation", other)
    assert words("sglang") == ("another.module", "another_rule", "another_state")
    # A plan of a backend outside the registry names Dynamo's scheduler, whatever a backend of the registry says.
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


def test_pure_tp_of_a_backend_of_the_registry_is_what_the_backend_says(tmp_path, monkeypatch):
    monkeypatch.setattr(sglang_backend.SglangBackend, "moe_pure_tp", False)

    assert _moe_capability(tmp_path, "sglang").allow_pure_tp is False
    assert _moe_capability(tmp_path, "vllm").allow_pure_tp is True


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


def test_the_options_module_loads_without_the_registry_and_without_aisim():
    # ``FPMCollectionOptions.from_args`` asks the registry when it is called, not when its module is loaded.
    loaded = _loaded_by("collector.fpm_forward.config")

    assert [name for name in loaded if name.startswith(("aisim", "yaml"))] == []
    # Of the collector, the package and the module alone: no planner, no registry and no backend.
    of_the_collector = [name for name in loaded if name.startswith("collector.")]
    assert of_the_collector == ["collector.fpm_forward", "collector.fpm_forward.config"]


_SHARED_MODULES_LOADED = """
import sys
sys.path[:0] = {paths!r}
import collector.fpm_forward.planner, collector.fpm_forward.capabilities, collector.fpm_forward.cli
registry = [name for name in {names!r} if "collector.fpm_forward." + name in sys.modules]
collector.fpm_forward.cli._parser()
print(registry, "collector.fpm_forward.selfbench_registry" in sys.modules)
"""


def test_the_shared_modules_load_without_the_registry_and_ask_it_when_they_are_called():
    names = ("selfbench_registry", "selfbench_api", "sglang_backend")
    code = _SHARED_MODULES_LOADED.format(paths=[path for path in sys.path if path], names=names)
    done = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False, timeout=120)

    assert done.returncode == 0, done.stderr
    # Nothing of the registry after the three imports; the registry once the parser is built.
    assert done.stdout.split("\n")[0] == "[] True"


@pytest.mark.parametrize(
    ("module", "host_modules"),
    [
        ("selfbench_api", ["selfbench_api"]),
        ("sglang_backend", ["selfbench_api", "sglang_backend"]),
        ("selfbench_registry", ["selfbench_api", "selfbench_registry", "sglang_backend"]),
    ],
)
def test_a_module_of_the_registry_imports_alone_with_the_standard_library(module, host_modules):
    package = "collector.fpm_forward."
    # -S: no site-packages, so the SDK, yaml and every installed package are out of reach.
    loaded = _loaded_by(package + module, "-S")

    assert all(name == "collector" or name.startswith("collector.") for name in loaded)
    # Beside the modules of ``runtime/``, which the pod runs too, the options module, which the package itself
    # imports, and the modules of the registry: no planner, no runner and no check of a result.
    on_the_host = [name.removeprefix(package) for name in loaded if name.startswith(package)]
    assert [name for name in on_the_host if not name.startswith("runtime")] == ["config", *host_modules]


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


def test_a_points_file_is_refused_with_the_text_of_the_table_around_what_the_grid_says(tmp_path):
    options = _options(fpm_benchmark_points_file=_points_file(tmp_path, [_UNEVEN_PREFILL], [_EVEN_DECODE]))
    found = rules.points_file_refusal(options.benchmark_points_json, ["prefill", "decode"])
    assert found.startswith("prefill[0]: uniform requests only")

    # A request has no field for the points file of the collector, so the pod is not asked here.
    text = contract.capability_refusal(_sglang_table(), rules.FEATURE_POINTS_FILE, found)
    assert text.endswith(found)
    assert _refusal(**_plan_inputs(tmp_path, options=options)) == text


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
    for both in ({}, {"fpm_worker_type": "aggregated"}):
        options = _options(fpm_benchmark_points_file=file, **both)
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

    # The first way: with a point for each phase the plan of both phases is made.
    whole = _options(fpm_benchmark_points_file=_points_file(tmp_path, [_EVEN_PREFILL], [_EVEN_DECODE]))
    assert {cell.workload_kind for cell in build_collection_plan(**_plan_inputs(tmp_path, options=whole)).cells} == {
        "prefill",
        "decode",
    }


def test_every_kv_cache_label_of_a_plan_is_held_against_the_table(tmp_path):
    plan = build_collection_plan(**_plan_inputs(tmp_path, options=_options(fpm_kv_cache_dtypes=["fp8"])))
    assert {cell.kv_cache_dtype for cell in plan.cells} == {"fp8"}

    # One label is the one the table refuses, wherever it stands, and the text names the option and the label.
    for labels in (["fp8", "int8"], ["int8", "fp8"]):
        text = _refusal(**_plan_inputs(tmp_path, options=_options(fpm_kv_cache_dtypes=labels)))
        assert text.startswith("SGLang self-benchmark cell refused: --fpm-kv-cache-dtypes int8: SGLang accepts auto, ")


def test_a_label_a_request_cannot_hold_is_the_error_of_the_reader_and_no_refusal_of_the_backend():
    capability = SimpleNamespace(
        architecture="Phi3ForCausalLM", is_moe=False, dtype=SimpleNamespace(kv_cache_dtypes=(7,))
    )

    with pytest.raises(ValueError, match=r"^request\.engine\.kv_cache_dtype: "):
        selfbench_backend("sglang").check_plan(
            backend_version="0.5.23", capability=capability, execution=LEGACY_EXECUTION_IDENTITY, topologies=()
        )


def test_every_cell_shape_of_a_plan_is_held_against_the_backend(tmp_path, monkeypatch):
    sizes = {"pp": 1, "dp": 1, "moe_tp": 1, "moe_ep": 1, "cp": 1}
    measured, refused = ParallelTopology(tp=1, **sizes), ParallelTopology(tp=2, **{**sizes, "pp": 2})

    # One shape is one the launcher measures and the other is not, wherever it stands.
    for shapes in ((measured, refused), (refused, measured)):
        monkeypatch.setattr(planner, "enumerate_fpm_topologies", lambda *, _shapes=shapes, **_kwargs: _shapes)
        text = _refusal(**_plan_inputs(tmp_path))
        assert text.startswith("SGLang FPM collection supports tensor-parallel cells only")
        assert "'pp': 2" in text


def test_the_backend_is_asked_at_the_release_of_the_image_and_not_at_the_label_of_the_data(tmp_path, monkeypatch):
    asked = []
    table_of = sglang_backend.SglangBackend.capabilities

    def recorded(self, version):
        asked.append(version)
        return table_of(self, version)

    monkeypatch.setattr(sglang_backend.SglangBackend, "capabilities", recorded)
    versions = {"runtime_backend_version": "0.5.22", "aic_database_version": "0.5.23"}

    assert build_collection_plan(**_plan_inputs(tmp_path, collector_config=versions)).cells
    assert asked == ["0.5.22", "0.5.22"]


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


def test_every_label_of_a_plan_is_held_before_the_architecture_of_its_model(tmp_path):
    # The refused label is named wherever it stands, also behind a label the table accepts.
    for labels in (["int8", "fp8"], ["fp8", "int8"]):
        options = _options(fpm_parallel_presets=["tep"], fpm_kv_cache_dtypes=labels)
        assert "--fpm-kv-cache-dtypes int8" in _refusal(**_glm_plan_inputs(tmp_path, options=options))

    accepted = _options(fpm_parallel_presets=["tep"], fpm_kv_cache_dtypes=["fp8"])
    assert "does not support the architecture" in _refusal(**_glm_plan_inputs(tmp_path, options=accepted))


def test_the_flags_named_for_the_refused_architecture_are_those_the_runner_adds_and_the_flag_table_has_no_row_for(
    tmp_path,
):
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
    # The closed table of the collector's flags has no row for either, so a cell that carries one is refused.
    assert not set(added) & set(sglang_backend._COLLECTOR_FLAGS)


def test_the_refusals_of_an_sglang_plan_come_in_one_order(tmp_path, monkeypatch):
    # A plan with every fault below at once. Each entry names what is refused and what removes that fault, so
    # the next text is that of the fault that stands behind it.
    plan_execution_identity, plan_topologies = planner.execution_identity, planner.enumerate_fpm_topologies
    monkeypatch.setattr(planner, "execution_identity", lambda *_args, **_kwargs: ("0" * 64, "full", "none", "text"))
    two_pipeline_stages = ParallelTopology(tp=2, pp=2, dp=1, moe_tp=1, moe_ep=2, cp=1)
    monkeypatch.setattr(planner, "enumerate_fpm_topologies", lambda **_kwargs: (two_pipeline_stages,))
    option_values = {
        "fpm_parallel_presets": ["tep"],
        "fpm_prefill_cudagraph_policy": "explicit",
        # A graph mode needs a worker type. The capture sizes can stand only beside the engine's policy
        # (FPMCollectionOptions), so they are given by the entry that takes the explicit policy away.
        "fpm_worker_type": "aggregated",
        "fpm_cudagraph_mode": "PIECEWISE",
        "fpm_cudagraph_capture_sizes": None,
        "fpm_max_cudagraph_capture_size": None,
        "fpm_enforce_eager": True,
        "fpm_decoder_replay": True,
        "fpm_measure_power": True,
        "fpm_benchmark_points_file": _points_file(tmp_path, [_UNEVEN_PREFILL], [_EVEN_DECODE]),
        "fpm_kv_cache_dtypes": ["int8"],
    }
    inputs = _glm_plan_inputs(
        tmp_path,
        collector_config={},
        fpm_profile=object(),
        runtime_instrumentation=object(),
        runtime_launch={},
        runtime_configuration="another",
        options=None,
    )
    release, label = {"runtime_backend_version": "0.5.23"}, {"aic_database_version": "0.5.23"}
    another_model = {"model_architecture": "NewMoeDsaForCausalLM", "model_config_path": _config(tmp_path, MOE_CONFIG)}
    in_order = [
        # Before the model is resolved: the release and the label of the data, what describes vLLM alone, and
        # the options, where a rule of the table stands between the refusals that are code.
        ("requires --fpm-runtime-backend-version", {"collector_config": {"runtime_backend_version": "0.5.21"}}),
        ("'0.5.21' is not an SGLang release the launcher was tested with", {"collector_config": release}),
        ("requires --fpm-backend-version", {"collector_config": release | label}),
        ("--fpm-model-profile is not supported with --backend sglang", {"fpm_profile": None}),
        ("--fpm-runtime-instrumentation is not supported with --backend sglang", {"runtime_instrumentation": None}),
        ("--fpm-runtime-launch is not supported with --backend sglang", {"runtime_launch": None}),
        ("--fpm-runtime-configuration is not supported with --backend sglang", {"runtime_configuration": "collection"}),
        # The rule on the graph policy holds the word a request of the cells would hold: a plan without graphs
        # holds ``disabled`` whatever its policy field says, which is the word of a plan that measures power.
        # The vLLM settings stand behind it, then what a plan that measures power must give: its points file,
        # which is read first, and without the file the file itself.
        ("--fpm-cudagraph-mode is a vLLM engine setting", {"fpm_cudagraph_mode": None}),
        ("--fpm-decoder-replay is a vLLM engine setting", {"fpm_decoder_replay": False}),
        ("--fpm-benchmark-points-file is not supported with --backend sglang", {"fpm_benchmark_points_file": None}),
        (
            "SGLang FPM power requires --fpm-enforce-eager and an explicit points file: workload.points.source = "
            "generated",
            {"fpm_measure_power": None},
        ),
        # A plan without graphs that measures no power, and behind it the explicit policy, which the word of a
        # plan without graphs had covered.
        ("SGLang FPM eager collection is supported only with --fpm-measure-power", {"fpm_enforce_eager": False}),
        (
            "requires --fpm-prefill-cudagraph-policy runtime",
            {
                "fpm_prefill_cudagraph_policy": "runtime",
                "fpm_cudagraph_capture_sizes": [1, 2],
                "fpm_max_cudagraph_capture_size": 2,
            },
        ),
        ("--fpm-cudagraph-capture-sizes is a vLLM engine setting", {"fpm_cudagraph_capture_sizes": None}),
        ("--fpm-max-cudagraph-capture-size is a vLLM engine setting", {"fpm_max_cudagraph_capture_size": None}),
        # With the model resolved: the execution identity and the cells, then what no cell of the plan could be
        # rendered with, the KV-cache label before the flags of the model.
        ("does not support a model with an FPM execution identity", {"execution_identity": plan_execution_identity}),
        (
            "supports the TEP, the pure TP and the DEP cells of a MoE model only",
            {"enumerate_fpm_topologies": plan_topologies},
        ),
        ("--fpm-kv-cache-dtypes int8", {"fpm_kv_cache_dtypes": None}),
        ("does not support the architecture GlmMoeDsaForCausalLM", another_model),
    ]

    for text, without_the_fault in in_order:
        inputs["options"] = _options(**option_values)
        with pytest.raises(ValueError, match=re.escape(text)):
            build_collection_plan(**inputs)
        for name, value in without_the_fault.items():
            if name in option_values:
                option_values[name] = value
            elif name in inputs:
                inputs[name] = value
            else:
                monkeypatch.setattr(planner, name, value)

    assert build_collection_plan(**{**inputs, "options": _options(**option_values)}).cells


def test_the_variables_of_an_operator_are_held_behind_every_other_refusal_of_a_plan(tmp_path, monkeypatch, capsys):
    # A plan with three faults at once: an option that the table of the backend refuses, the revision of the
    # collector that the planner cannot find, which it asks for behind the check of the backend, and an entry
    # of the deployment inputs under a name that a request replaces, which the backend refuses. Beside them
    # stands an entry under such a name that has no effect.
    def no_revision():
        raise ValueError("FAKE: the revision of the collector cannot be determined")

    monkeypatch.setattr(planner, "_git_revision", no_revision)
    option_values = {"fpm_state": "synthetic"}
    extra_env = [{"name": "DYN_BENCH_POOL_TAG", "value": "tag"}, {"name": "DYN_BENCHMARK_MODE", "value": "abc"}]
    overrides = {"K8sConfig": {"extra_env": extra_env}}

    def refusal() -> str:
        inputs = _plan_inputs(tmp_path, options=_options(**option_values), generator_overrides=overrides)
        text = _refusal(**inputs)
        # Nothing is printed for a plan that is not made.
        captured = capsys.readouterr()
        assert (captured.out, captured.err) == ("", "")
        return text

    # The option first, then the refusal of the planner, then the entry.
    assert refusal().startswith("state.prefill_prefix = synthetic is not supported")
    option_values.clear()
    assert refusal() == "FAKE: the revision of the collector cannot be determined"
    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    assert refusal() == "K8sConfig.extra_env sets DYN_BENCH_POOL_TAG: it is not supported. Remove it."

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
# name of a row is looked for and in which order, where the refusal stands among those of a plan, and what the
# table leaves as it is. The reason of each row is written out here as its refusal gives it, and so are the
# sentence that follows the reason of each of the five and the one that the refusal of DeepSeek V4 ends with.
_A_HYBRID_MODEL = (
    "SGLang 0.5.22 and 0.5.23 hold that name in their set of hybrid sliding-window architectures, and the launcher "
    "refuses a hybrid model in the pod (is_hybrid_swa), after the engine is built, because its rules for which "
    "points of a cell are feasible assume a model that is not hybrid"
)
_A_POOL_OF_ITS_OWN = (
    "SGLang 0.5.22 and 0.5.23 build a KV pool of a class of its own for that architecture, whose sparse index takes "
    "its dtype by a rule of its own and which at 0.5.23 can pack keys and values as NVFP4 under the argument "
    "fp8_e4m3 (MiniMaxM3Nvfp4KVPool), and the launcher holds one dtype against the KV-cache label of a cell, the "
    "one the model runner holds, so it cannot hold such a pool to the label"
)
_NO_MODEL_CLASS = (
    "SGLang 0.5.22 and 0.5.23 have no model class of that name, so they would not load the model as MiniMax-M3"
)
_SUPPORT_PLANNED = "Support for this model in SGLang FPM collection is planned as separate work"
_VLLM_PLANS = "The vLLM backend plans this architecture (--backend vllm)"
_PLANNED_BY_VLLM = "DeepseekV4ForCausalLM"
REFUSED_REASONS = {
    "DeepseekV4ForCausalLM": _A_HYBRID_MODEL,
    "MiniMaxM3SparseForConditionalGeneration": _A_POOL_OF_ITS_OWN,
    "MiniMaxM3SparseForCausalLM": _A_POOL_OF_ITS_OWN,
    "MiniMaxM3VLForConditionalGeneration": _NO_MODEL_CLASS,
    "MiniMaxM3ForCausalLM": _NO_MODEL_CLASS,
}
_DECODER = {key: value for key, value in MOE_CONFIG.items() if key != "architectures"}


def _architecture_refusal(name: str) -> str:
    """The text with which an SGLang plan is refused for the architecture ``name``."""
    more = f" {_VLLM_PLANS}." if name == _PLANNED_BY_VLLM else ""
    return (
        f"SGLang FPM collection does not support the architecture {name}: {REFUSED_REASONS[name]}. "
        f"{_SUPPORT_PLANNED}.{more}"
    )


def _flat(name: str) -> dict:
    return {**MOE_CONFIG, "architectures": [name]}


def _wrapper(name: str, decoder: dict) -> dict:
    return {"architectures": [name], "text_config": decoder}


def _named_inputs(tmp_path, document: dict, declared: str | None, inputs_of=_moe_plan_inputs, **overrides) -> dict:
    """The inputs of a collection of a FAKE model whose config is ``document``, in a file of its own."""
    path = tmp_path / f"config-{len(list(tmp_path.iterdir()))}.json"
    path.write_text(json.dumps(document))
    return inputs_of(tmp_path, model_architecture=declared, model_config_path=str(path), **overrides)


# The ways in which the FAKE config of a plan names an architecture: the config for a name, whether the plan
# declares the name as well (``model_architecture``), and the inputs the plan is made from. The collector's
# name of the architecture of such a config is the first entry of the list of the text decoder where the
# decoder has one, else the first entry of the list at the top of the file, and the declared name where the
# file has no list. The name is in the list at the top of the file and is the collector's name, unless the
# line above a way says otherwise.
WAYS = [
    pytest.param(_flat, True, _moe_plan_inputs, id="flat, declared"),
    # The collector's name alone: the file has no list.
    pytest.param(lambda _name: _DECODER, True, _moe_plan_inputs, id="declared only"),
    # The list alone: the collector's name is that of the decoder.
    pytest.param(
        lambda name: _wrapper(name, _flat("InnerDecoderForCausalLM")),
        True,
        _moe_plan_inputs,
        id="wrapper, decoder names another",
    ),
    # The collector's name alone: the list names the wrapper.
    pytest.param(
        lambda name: _wrapper("OtherWrapperForConditionalGeneration", _flat(name)),
        False,
        _moe_plan_inputs,
        id="another wrapper, decoder names it",
    ),
    # The list alone, in its second place: the collector's name is the first entry.
    pytest.param(
        lambda name: {**MOE_CONFIG, "architectures": ["OtherForCausalLM", name]},
        False,
        _moe_plan_inputs,
        id="second of two entries",
    ),
    # A dense model under the default preset.
    pytest.param(lambda name: {**DENSE_CONFIG, "architectures": [name]}, True, _plan_inputs, id="dense"),
]


@pytest.mark.parametrize("name", list(REFUSED_REASONS))
@pytest.mark.parametrize(("document", "declared", "inputs_of"), WAYS)
def test_a_model_that_names_a_refused_architecture_is_refused_with_the_reason_of_its_row(
    tmp_path, name, document, declared, inputs_of
):
    inputs = _named_inputs(tmp_path, document(name), name if declared else None, inputs_of)

    assert _refusal(**inputs) == _architecture_refusal(name)


def test_the_names_of_a_config_are_held_in_the_order_of_its_list_and_before_the_name_of_the_collector(tmp_path):
    # Each of the two names has a row: that of the wrapper, which SGLang reads, and that of its decoder, which
    # is the collector's name.
    wrapper, decoder = "MiniMaxM3SparseForConditionalGeneration", "MiniMaxM3ForCausalLM"
    inputs = _named_inputs(tmp_path, _wrapper(wrapper, _flat(decoder)), None)
    assert build_collection_plan(**{**inputs, "backend": "vllm"}).capability.architecture == decoder

    assert _refusal(**inputs) == _architecture_refusal(wrapper)

    # Two names with a row in one list: the first of the list is named, whatever the order of the table.
    first, second = "MiniMaxM3ForCausalLM", "DeepseekV4ForCausalLM"
    listed = _named_inputs(tmp_path, {**MOE_CONFIG, "architectures": [first, second]}, None)
    assert _refusal(**listed) == _architecture_refusal(first)


def test_the_row_of_the_collectors_flags_is_held_against_the_collectors_name_alone_and_before_every_other_row(tmp_path):
    def inputs(wrapper: str, decoder: str) -> dict:
        return _named_inputs(tmp_path, _wrapper(wrapper, _flat(decoder)), None)

    # The runner adds the flags by the collector's name, which is that of the decoder: a wrapper of the name
    # around a decoder of another name is planned.
    assert build_collection_plan(**inputs(GLM_ARCHITECTURE, "InnerDecoderForCausalLM")).cells
    # Where the collector's name has the row of the flags and the name at the top of the file has a row too,
    # the refusal is that of the flags.
    assert _refusal(**inputs("DeepseekV4ForCausalLM", GLM_ARCHITECTURE)) == (
        "SGLang FPM collection does not support the architecture GlmMoeDsaForCausalLM: the collector starts a "
        "cell of that model with the vLLM flags --trust-remote-code and --reasoning-parser, and an SGLang cell "
        "has no translation for them"
    )
    # The other way round the name at the top of the file is passed over, and the collector's name is refused.
    assert _refusal(**inputs(GLM_ARCHITECTURE, "DeepseekV4ForCausalLM")) == _architecture_refusal(
        "DeepseekV4ForCausalLM"
    )


def test_the_table_holds_six_names_and_among_them_every_architecture_of_the_collectors_flags():
    table = sglang_backend._REFUSED_ARCHITECTURES

    assert set(table) == {GLM_ARCHITECTURE, *REFUSED_REASONS}
    assert set(sglang_backend._VLLM_ONLY_MODEL_FLAGS) <= set(table)


def test_each_of_the_five_texts_says_what_is_planned_and_that_of_deepseek_v4_alone_names_the_vllm_backend():
    table = sglang_backend._REFUSED_ARCHITECTURES

    for name in REFUSED_REASONS:
        assert table[name].startswith(f"{REFUSED_REASONS[name]}. {_SUPPORT_PLANNED}."), name
        assert (_VLLM_PLANS in table[name]) == (name == _PLANNED_BY_VLLM), name
    # The row of the collector's flags says neither.
    assert _SUPPORT_PLANNED not in table[GLM_ARCHITECTURE]
    assert _VLLM_PLANS not in table[GLM_ARCHITECTURE]
    # The option the sentence names is one of the collector's parser, and it takes the value named with it.
    option, value = re.search(r"\((--[a-z-]+) ([a-z]+)\)", _VLLM_PLANS).groups()
    (action,) = [action for action in cli._parser()._actions if option in action.option_strings]
    assert value in action.choices


def test_a_name_beside_a_row_of_the_table_is_planned(tmp_path):
    # The name of a row in lower case, with a letter behind it and with a letter in front of it, in the list at
    # the top of the file and as the collector's name.
    for row in (GLM_ARCHITECTURE, *REFUSED_REASONS):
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
    assert captured.err.endswith(f"error: {_architecture_refusal(name)}\n")


def test_a_refused_architecture_stands_behind_every_label_of_a_plan_and_before_what_the_options_ask(tmp_path):
    name = "MiniMaxM3SparseForCausalLM"

    def refusal(**asked) -> str:
        options = _options(fpm_parallel_presets=["tep"], **asked)
        return _refusal(**_named_inputs(tmp_path, _flat(name), name, options=options))

    # A label the table refuses is named, also behind one it accepts and beside a refused field of the request.
    assert "--fpm-kv-cache-dtypes int8" in refusal(fpm_kv_cache_dtypes=["fp8", "int8"], fpm_state="synthetic")
    assert refusal(fpm_kv_cache_dtypes=["fp8"], fpm_state="synthetic") == _architecture_refusal(name)


@pytest.mark.parametrize("release", rules.TESTED_RELEASES)
def test_the_backend_refuses_an_architecture_without_options_at_every_tested_release(tmp_path, release):
    plan = build_collection_plan(**_plan_inputs(tmp_path))
    name = "DeepseekV4ForCausalLM"

    with pytest.raises(ValueError) as refused:
        selfbench_backend("sglang").check_plan(
            backend_version=release,
            capability=dataclasses.replace(plan.capability, architecture=name),
            execution=LEGACY_EXECUTION_IDENTITY,
            topologies=tuple(cell.topology for cell in plan.cells),
        )

    assert str(refused.value) == _architecture_refusal(name)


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


def test_the_reason_of_every_row_read_in_sglangs_source_names_the_tested_releases():
    releases = " and ".join(rules.TESTED_RELEASES)

    for name in REFUSED_REASONS:
        assert releases in sglang_backend._REFUSED_ARCHITECTURES[name], name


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
