# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The producer of a vLLM FPM cell and the clock of its plan: the two options, and what shared code makes of them.

No vLLM, no GPU and no pod: plans are built by the real planner from a typed-in model config. The backend of the
contract that a plan of AISim's launcher is planned through is a STUB (``test_fpm_selfbench_routing.py``), so what is
tested here is what the options, the planner and the runner do for it. What the backend itself refuses and
renders is held by its own tests.

Order: selection of the producer; saved form of a plan; the clock; what the planner hands the backend; one node;
the observers and the staged files; saved plans and resume.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from collector.fpm_forward import cli, config, planner, runner, selfbench_host, slurm
from collector.fpm_forward.config import (
    POINT_SOURCE_AISIM_VLLM,
    POINT_SOURCE_DYNAMO,
    FPMCollectionOptions,
    derived_timing_source,
    reject_fpm_arguments_without_fpm,
    resolve_vllm_producer,
)
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.repeatability import load_repeatability_source
from collector.fpm_forward.runtime import vllmbench_rules as rules
from collector.fpm_forward.runtime import vllmbench_timing
from collector.fpm_forward.runtime_memory import saved_plan_identity, validate_saved_plan
from collector.fpm_forward.selfbench_api import Launch
from collector.fpm_forward.selfbench_registry import BACKENDS, plan_backend

from aisim import fpm_contract
from aisim.support.fpm import execution_command
from aisim.support.schema import CollectionSpec

from .test_fpm_profile_collection import _plan as _profile_plan
from .test_fpm_profile_collection import hardware_profile  # noqa: F401
from .test_fpm_selfbench_routing import _Stub
from .test_fpm_sglang_host import DENSE_CONFIG, MODEL, SYSTEM, _config
from .test_fpm_sglang_host import _options as _sglang_options
from .test_fpm_sglang_host import _plan_inputs as _sglang_plan_inputs

pytestmark = pytest.mark.unit

AISIM = {"fpm_vllm_producer": "aisim"}
DYNAMO = {"fpm_vllm_producer": "dynamo"}
USE_DYNAMO = "--fpm-vllm-producer dynamo"
# What every text that sends its reader to the Dynamo producer says about that producer.
NEEDS_DYNAMO_IMAGE = f"{USE_DYNAMO} needs a Dynamo vLLM runtime image whose worker has --benchmark-mode"
STAGED_FOR_EVERY_CELL = ["run.sh", "fpm_env.sh", "collector-runtime-env.sh", "fpm_exec.sh"]


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout and without a memory estimate, so a plan hash depends on its inputs alone."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)


class _Planned(_Stub):
    """The stub, which keeps what the planner hands each check."""

    def __init__(self) -> None:
        super().__init__()
        self.told: dict[str, dict] = {}

    def check_plan_inputs(self, **inputs) -> None:
        self.told["check_plan_inputs"] = inputs

    def check_plan(self, **facts) -> None:
        self.told["check_plan"] = facts

    def check_plan_entries(self, entries, **facts) -> tuple[str, ...]:
        self.told["check_plan_entries"] = facts
        return ()


@pytest.fixture(autouse=True)
def stub(monkeypatch) -> _Planned:
    backend = _Planned()
    monkeypatch.setitem(BACKENDS, "vllm", backend)
    return backend


def _options(**overrides) -> FPMCollectionOptions:
    values = {"backend": "vllm", "fpm_max_gpus": 2, "fpm_gpu_counts": [2], **overrides}
    return FPMCollectionOptions.from_args(argparse.Namespace(**values))


def _versions(version: str, label: str | None = None) -> dict:
    """--fpm-runtime-backend-version and --fpm-backend-version (entry.py, resolve_inputs)."""
    return {"runtime_backend_version": version, "aic_database_version": version if label is None else label}


def _plan(tmp_path: Path, **overrides):
    """A dense TP collection of AISim's launcher on two GPUs of one node with vLLM 0.35.0."""
    inputs = {"backend": "vllm", "options": _options(**AISIM), "collector_config": _versions("0.35.0")}
    return build_collection_plan(**_sglang_plan_inputs(tmp_path, **{**inputs, **overrides}))


def _dynamo_plan(tmp_path: Path, **options):
    return _plan(tmp_path, options=_options(**DYNAMO, **options))


def _argv(tmp_path: Path, *extra: str, system: str = SYSTEM, gpus: tuple[str, ...] = ("2",)) -> list[str]:
    return [
        *("--model-path", MODEL, "--model-architecture", "Phi3ForCausalLM", "--fpm-model-config", _config(tmp_path)),
        *("--gpu", system, "--fpm-max-gpus", gpus[-1], "--fpm-gpu-counts", *gpus),
        *("--fpm-backend-version", "0.35.0", "--fpm-runtime-backend-version", "0.35.0"),
        *extra,
    ]


# ---------------------------------------------------------------------------------------------------------------
# Selection of the producer
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "producer"),
    [
        ({}, "dynamo"),
        ({"backend": "vllm"}, "aisim"),
        ({"backend": "vllm", **AISIM}, "aisim"),
        ({"backend": "vllm", **DYNAMO}, "dynamo"),
        # A producer that is asked for is taken, also by options that are built without a backend.
        (AISIM, "aisim"),
        # The option does not apply to a plan of another backend, which keeps the field default.
        ({"backend": "trtllm"}, "dynamo"),
        ({"backend": "sglang", "fpm_prefill_cudagraph_policy": "runtime"}, "dynamo"),
    ],
    ids=["no-backend", "vllm", "vllm-aisim", "vllm-dynamo", "no-backend-aisim", "trtllm", "sglang"],
)
def test_the_producer_of_the_options(arguments, producer):
    options = FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2, **arguments))

    assert options.vllm_producer == producer
    assert options.aisim_vllm_producer is (producer == "aisim")
    assert options.point_source == (POINT_SOURCE_AISIM_VLLM if producer == "aisim" else POINT_SOURCE_DYNAMO)


@pytest.mark.parametrize("default", ["aisim", "dynamo"])
def test_only_a_vllm_command_line_takes_the_default_producer(monkeypatch, default):
    monkeypatch.setattr(fpm_contract, "FPM_DEFAULT_VLLM_PRODUCER", default)

    assert _options().vllm_producer == default
    # The TRT-LLM pilot compares its options with options that are built without a backend (trtllm_plan.build_plan).
    for arguments in ({}, {"backend": "trtllm"}):
        options = FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2, **arguments))
        assert options.vllm_producer == "dynamo"
        assert options.measure_power is True


def test_power_follows_the_producer_and_not_the_name_of_the_backend():
    assert _options(**DYNAMO).measure_power is True
    assert _options(**DYNAMO, fpm_measure_power=False).measure_power is False
    # The backend of the contract measures none unless it is asked, and decides about a plan that asks.
    assert _options(**AISIM).measure_power is False
    assert _options(**AISIM, fpm_measure_power=False) == _options(**AISIM)
    assert _options(**AISIM, fpm_measure_power=True).measure_power is True


def test_options_that_are_built_without_the_command_line_keep_dynamos_worker():
    # runtime_probe.py and every saved plan build the options from their fields. The field default is the
    # producer of every plan that was written before the option existed.
    fields = {field.name: field for field in dataclasses.fields(FPMCollectionOptions)}
    assert fields["vllm_producer"].default == "dynamo"
    assert fields["timing_source"].default is None
    assert fields["measure_power"].default is False


def test_the_words_of_the_two_options():
    actions = {action.dest: action for action in cli._parser()._actions}
    assert tuple(actions["fpm_vllm_producer"].choices) == ("aisim", "dynamo")
    # The clock has the words of the module that decides in the pod, and each is a word of the request.
    assert tuple(actions["fpm_timing_source"].choices) == vllmbench_timing.TIMING_SOURCES
    assert set(rules.CLOCK_WORDS.values()) == set(config.TIMING_SOURCES)
    assert (actions["fpm_vllm_producer"].default, actions["fpm_timing_source"].default) == (None, None)


def test_the_collector_and_onboarding_name_the_producers_with_the_same_words():
    # config.py loads without the package, so it holds the words a second time.
    assert config.VLLM_PRODUCER_OPTION == fpm_contract.FPM_VLLM_PRODUCER_OPTION == "--fpm-vllm-producer"
    assert config.VLLM_PRODUCERS == fpm_contract.FPM_VLLM_PRODUCERS == ("aisim", "dynamo")
    assert (config.VLLM_PRODUCER_AISIM, config.VLLM_PRODUCER_DYNAMO) == (
        fpm_contract.FPM_VLLM_PRODUCER_AISIM,
        fpm_contract.FPM_VLLM_PRODUCER_DYNAMO,
    )
    assert config.DYNAMO_PRODUCER_IMAGE == fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE
    assert fpm_contract.FPM_DEFAULT_VLLM_PRODUCER == "aisim"


@pytest.mark.parametrize("default", ["aisim", "dynamo"])
def test_the_collector_and_onboarding_read_the_default_when_they_need_it(tmp_path, monkeypatch, default):
    monkeypatch.setattr(fpm_contract, "FPM_DEFAULT_VLLM_PRODUCER", default)

    def producer(command: list[str]) -> str:
        return FPMCollectionOptions.from_args(cli._parser().parse_args(command)).vllm_producer

    command = _argv(tmp_path)
    assert producer(command) == config.default_vllm_producer() == default
    # A request that was saved without a producer is Dynamo's. Its command says so whenever the default is another one.
    saved = SimpleNamespace(collection=CollectionSpec())
    onboarding = execution_command(saved, command)
    assert producer(onboarding) == "dynamo"
    assert (onboarding == command) is (default == "dynamo")


def test_the_help_of_the_producer_option_says_what_dynamos_producer_needs_and_which_one_is_the_default():
    # Without white space: the help formatter may break a line inside an option name.
    text = "".join(cli._parser().format_help().split())
    # The last mention of the option is its own paragraph; the first one is the usage line.
    start = text.rindex("--fpm-vllm-producer{aisim,dynamo}")
    paragraph = text[start : text.index("--fpm-timing-source{", start)]

    for needle in (
        "dynamo starts Dynamo's vLLM worker, needs a Dynamo vLLM runtime image whose worker has --benchmark-mode",
        f"A new campaign takes {fpm_contract.FPM_DEFAULT_VLLM_PRODUCER}; --resume keeps the producer",
    ):
        assert "".join(needle.split()) in paragraph


def test_the_command_line_carries_the_producer_and_the_clock_into_the_printed_plan(tmp_path, monkeypatch, capsys):
    # main() sets this variable; registering it here restores the environment after the test.
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", MODEL)

    def printed(*extra: str) -> dict:
        assert cli.main(_argv(tmp_path, "--plan-only", *extra)) == 0
        return json.loads(capsys.readouterr().out)

    aisim = printed("--fpm-vllm-producer", "aisim")
    host = printed("--fpm-vllm-producer", "aisim", "--fpm-timing-source", "host")
    dynamo = printed("--fpm-vllm-producer", "dynamo")

    assert (aisim["options"]["vllm_producer"], aisim["options"]["timing_source"]) == ("aisim", "cuda-event")
    assert (host["options"]["vllm_producer"], host["options"]["timing_source"]) == ("aisim", "host")
    assert "vllm_producer" not in dynamo["options"] and "timing_source" not in dynamo["options"]
    assert len({aisim["sha256"], host["sha256"], dynamo["sha256"]}) == 3
    assert "measure_power" not in aisim["options"] and dynamo["options"]["measure_power"] is True
    assert printed() == aisim


@pytest.mark.parametrize("backend", ["sglang", "trtllm"])
@pytest.mark.parametrize(
    ("arguments", "option"),
    [
        (AISIM, "--fpm-vllm-producer"),
        (DYNAMO, "--fpm-vllm-producer"),
        ({"fpm_timing_source": "host"}, "--fpm-timing-source"),
    ],
    ids=["aisim", "dynamo", "clock"],
)
def test_the_two_options_are_refused_for_another_backend(backend, arguments, option):
    values = {"backend": backend, "fpm_max_gpus": 2, "fpm_prefill_cudagraph_policy": "runtime", **arguments}

    with pytest.raises(ValueError) as refusal:
        FPMCollectionOptions.from_args(argparse.Namespace(**values))

    assert (
        str(refusal.value) == f"{option} is an option of the vLLM backend and is not supported with --backend {backend}"
    )


@pytest.mark.parametrize(
    ("fields", "option"),
    [
        ({"vllm_producer": "aisim"}, "--fpm-vllm-producer aisim"),
        ({"vllm_producer": "aisim", "timing_source": "host"}, "--fpm-vllm-producer aisim"),
    ],
)
def test_options_that_were_built_another_way_are_refused_by_the_planner(tmp_path, fields, option):
    built = dataclasses.replace(_sglang_options(), **fields)

    with pytest.raises(ValueError) as refusal:
        build_collection_plan(**_sglang_plan_inputs(tmp_path, options=built))

    assert str(refusal.value) == f"{option} is an option of the vLLM backend and is not supported with --backend sglang"


def test_the_clock_is_an_option_of_the_aisim_producer_alone():
    with pytest.raises(ValueError) as refusal:
        _options(**DYNAMO, fpm_timing_source="host")
    assert str(refusal.value) == (
        "--fpm-timing-source selects the clock of AISim's vLLM producer and requires --fpm-vllm-producer aisim; "
        "Dynamo's vLLM worker times on the host clock"
    )
    with pytest.raises(ValueError, match="^--fpm-timing-source must be one of auto, cuda-event, host$"):
        dataclasses.replace(_options(**AISIM), timing_source="gpu")
    with pytest.raises(ValueError, match="^--fpm-vllm-producer must be one of aisim, dynamo$"):
        dataclasses.replace(_options(), vllm_producer="vllm")


@pytest.mark.parametrize(
    ("name", "value"), [("fpm_vllm_producer", "dynamo"), ("fpm_timing_source", "auto")], ids=["producer", "clock"]
)
def test_the_two_options_need_the_fpm_operation(name, value):
    with pytest.raises(ValueError, match=f"^FPM-only arguments require --ops fpm_forward: --{name.replace('_', '-')}$"):
        reject_fpm_arguments_without_fpm(argparse.Namespace(ops=["gemm"], **{name: value}))


# ---------------------------------------------------------------------------------------------------------------
# The saved form of a plan
# ---------------------------------------------------------------------------------------------------------------


def test_an_aisim_plan_names_no_dynamo_worker(tmp_path):
    saved = _plan(tmp_path).to_dict()

    assert (saved["options"]["vllm_producer"], saved["options"]["timing_source"]) == ("aisim", "cuda-event")
    assert saved["options"]["point_source"] == "aisim_vllm_self_benchmark"
    assert {cell["point_source"] for cell in saved["cells"]} == {"aisim_vllm_self_benchmark"}
    assert "dynamo" not in json.dumps({key: saved[key] for key in ("options", "point_generation", "cells")})


def test_a_dynamo_plan_is_saved_without_any_of_the_new_keys(tmp_path, monkeypatch):
    explicit = _dynamo_plan(tmp_path)
    monkeypatch.setattr(fpm_contract, "FPM_DEFAULT_VLLM_PRODUCER", "dynamo")
    by_default = _plan(tmp_path, options=_options())
    saved = explicit.to_dict()

    assert explicit.sha256 == by_default.sha256 and saved == by_default.to_dict()
    assert "vllm_producer" not in saved["options"] and "timing_source" not in saved["options"]
    assert saved["options"]["point_source"] == "dynamo_native_self_benchmark"
    assert saved["options"]["measure_power"] is True


# ---------------------------------------------------------------------------------------------------------------
# The clock of a plan
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "source"),
    [
        ("0.33.0", "host"),
        ("0.34.0", "host"),
        ("0.35.0", "cuda-event"),
        ("0.35.0+cu130", "cuda-event"),
        ("0.36.1", "cuda-event"),
        # A pre-release of the first release with GPU iteration timing is older than it.
        ("0.35.0rc1", "host"),
    ],
)
def test_the_clock_is_derived_from_the_vllm_version_of_the_image(tmp_path, version, source):
    assert derived_timing_source(version) == source
    # The pod decides by the same rule.
    assert vllmbench_timing.decide_timing_source("auto", version).enabled is (source == "cuda-event")

    plan = _plan(tmp_path, collector_config=_versions(version))
    assert plan.options.timing_source == plan.to_dict()["options"]["timing_source"] == source


def test_the_data_label_of_a_plan_decides_no_clock(tmp_path):
    for version, label, source in (("0.35.0", "0.34.0", "cuda-event"), ("0.34.0", "0.35.0", "host")):
        plan = _plan(tmp_path, collector_config=_versions(version, label))
        assert (plan.backend_version, plan.options.timing_source) == (label, source)


@pytest.mark.parametrize("given", [None, "auto", "cuda-event", "host"])
def test_a_plan_freezes_one_of_two_clocks_and_the_clock_is_part_of_its_hash(tmp_path, given):
    derived = _plan(tmp_path)
    plan = _plan(tmp_path, options=_options(**AISIM, fpm_timing_source=given))

    assert plan.options.timing_source == ("host" if given == "host" else "cuda-event")
    assert (plan.sha256 == derived.sha256) is (given != "host")
    # The cells of one configuration are the same cells on either clock.
    assert [cell.cell_id for cell in plan.cells] == [cell.cell_id for cell in derived.cells]


@pytest.mark.parametrize("version", ["0.34.0", "0.35.0rc1"])
def test_the_gpu_clock_is_refused_for_an_image_whose_vllm_has_no_gpu_iteration_timing(tmp_path, version):
    # The launcher decides from the same version with the same module, in the pod, where every cell would fail.
    decision = vllmbench_timing.decide_timing_source("cuda-event", version)
    assert vllmbench_timing.timing_failure(decision) == "gpu_timing_unavailable:vllm_version_below_0.35.0"
    versions = _versions(version, "0.35.0")

    with pytest.raises(ValueError) as refusal:
        _plan(tmp_path, options=_options(**AISIM, fpm_timing_source="cuda-event"), collector_config=versions)

    assert str(refusal.value) == (
        f"--fpm-timing-source cuda-event is not supported on vLLM {version}: vLLM's GPU iteration timing starts "
        "with release 0.35.0, so every cell of the plan would fail in its pod; leave --fpm-timing-source out, or "
        "give --fpm-timing-source host"
    )
    for given in ("host", "auto", None):
        options = _options(**AISIM, fpm_timing_source=given)
        assert _plan(tmp_path, options=options, collector_config=versions).options.timing_source == "host"


# ---------------------------------------------------------------------------------------------------------------
# What the planner hands the backend
# ---------------------------------------------------------------------------------------------------------------


def test_the_backend_is_told_the_version_of_the_image_and_then_the_clock(tmp_path, stub):
    plan = _plan(tmp_path, collector_config=_versions("0.34.0", "my-label"))

    # The version is an input of the plan, which the backend holds before anything is derived from it.
    inputs = stub.told["check_plan_inputs"]
    assert inputs["collector_config"] == _versions("0.34.0", "my-label")
    assert (inputs["options"].aisim_vllm_producer, inputs["options"].timing_source) == (True, None)
    # What the checks of the cells are told is what the plan holds.
    assert stub.told["check_plan"]["backend_version"] == "0.34.0"
    for check in ("check_plan", "check_plan_entries"):
        assert stub.told[check]["options"] == plan.options
        assert stub.told[check]["options"].timing_source == "host"


@pytest.mark.parametrize("given", [{}, {"runtime_backend_version": None}, {"aic_database_version": "0.35.0"}])
def test_the_backend_sees_that_a_plan_names_no_version_of_its_image(tmp_path, stub, monkeypatch, given):
    def refuse(**inputs):
        if inputs["collector_config"].get("runtime_backend_version") is None:
            raise ValueError("the STUB wants the version of the image")

    monkeypatch.setattr(stub, "check_plan_inputs", refuse, raising=False)
    with pytest.raises(ValueError, match="^the STUB wants the version of the image$"):
        _plan(tmp_path, collector_config=given)
    # Dynamo's worker is planned without one.
    assert _plan(tmp_path, collector_config=given, options=_options(**DYNAMO)).runtime_backend_version is None


def test_the_backend_speaks_about_a_model_before_the_rules_of_dynamos_path_do(tmp_path, stub, monkeypatch):
    # DeepSeek V4.1 runs without graphs through Dynamo's worker, and the planner says so with an option of that
    # path. A plan of the contract is refused by its backend, which takes no such model.
    architecture = "DeepseekV41ForCausalLM"
    model = {
        "model_architecture": architecture,
        "model_config_path": _config(tmp_path, {**DENSE_CONFIG, "architectures": [architecture]}),
    }

    def refuse(**facts):
        raise ValueError(
            f"the STUB takes no {facts['capability'].architecture}, eager {facts['options'].enforce_eager}"
        )

    monkeypatch.setattr(planner, "execution_identity", lambda *_a, **_k: ("sha", "full", "none", "text"))
    monkeypatch.setattr(stub, "check_plan", refuse, raising=False)
    with pytest.raises(ValueError, match=f"^the STUB takes no {architecture}, eager False$"):
        _plan(tmp_path, **model)
    with pytest.raises(ValueError, match="^DeepSeek V4.1 requires eager execution; pass --fpm-enforce-eager"):
        _plan(tmp_path, **model, options=_options(**DYNAMO))


@pytest.mark.parametrize("producer", ["aisim", "dynamo"])
def test_a_speculative_profile_is_refused_for_either_producer_with_the_same_words(tmp_path, monkeypatch, producer):
    """No producer collects an autoregressive workload for a speculative profile, so the refusal names none."""

    class _Profile(SimpleNamespace):
        def select(self, **_kwargs):
            return self.deployments[0]

    deployment = SimpleNamespace(
        system=SYSTEM,
        backend="vllm",
        backend_version="0.35.0",
        execution_profile="speculative",
        parallel_tuple=(2, 1, 1, 1, 1, 1),
    )
    profile = _Profile(model=MODEL, architecture="Phi3ForCausalLM", context_length=4096, deployments=[deployment])
    monkeypatch.setattr(planner, "load_fpm_profile", lambda value: value)

    with pytest.raises(ValueError) as refusal:
        _plan(tmp_path, fpm_profile=profile, options=_options(fpm_vllm_producer=producer))

    message = str(refusal.value)
    assert message.startswith(
        "FPM collection does not support speculative execution_profile for the selected deployment "
        f"{SYSTEM}/vllm/0.35.0"
    )
    assert message.endswith("refusing to collect an autoregressive workload for a speculative profile")
    assert "--fpm-vllm-producer" not in message


# ---------------------------------------------------------------------------------------------------------------
# One node
# ---------------------------------------------------------------------------------------------------------------

# gb200 holds 4 GPUs per node, so the 8-GPU cells of such a plan take two nodes.
SEVERAL_NODES = {"fpm_max_gpus": 8, "fpm_gpu_counts": [4, 8]}


def test_a_plan_with_a_cell_of_several_nodes_is_refused_when_it_is_made(tmp_path, monkeypatch, capsys):
    with pytest.raises(ValueError) as refusal:
        _plan(tmp_path, system="gb200", options=_options(**AISIM, **SEVERAL_NODES))

    assert str(refusal.value) == (
        "a cell of more than one node (8 GPUs on gb200, whose nodes hold 4) is not supported with "
        "--fpm-vllm-producer aisim: the launcher runs on one node; keep every cell on one node (--fpm-max-gpus 4, "
        f"or --fpm-gpu-counts), or collect a cell of several nodes with {USE_DYNAMO}. {NEEDS_DYNAMO_IMAGE}"
    )
    # The same plan on one node is made, and Dynamo's worker takes the plan of several nodes.
    one_node = _plan(tmp_path, system="gb200", options=_options(**AISIM, fpm_max_gpus=4, fpm_gpu_counts=[4]))
    assert {cell.topology.total_gpus for cell in one_node.cells} == {4}
    dynamo = _plan(tmp_path, system="gb200", options=_options(**DYNAMO, **SEVERAL_NODES))
    assert sorted({cell.topology.total_gpus for cell in dynamo.cells}) == [4, 8]

    # The rule is the Generator's: it renders the cells the plan refuses over two nodes and the others over one.
    for cell in dynamo.cells:
        cell_dir = tmp_path / "dynamo" / cell.cell_id
        cell_dir.mkdir(parents=True)
        runner._render_cell(dynamo, cell, cell_dir, {"K8sConfig": {}})
        environment = (cell_dir / "fpm_env.sh").read_text().splitlines()
        (line,) = [line for line in environment if "FPM_NODE_COUNT=" in line]
        assert int(line.rsplit("=", 1)[1]) == (2 if cell.topology.total_gpus == 8 else 1)

    # The command line refuses it before anything is printed or run, also for a smoke run and for a preview.
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", MODEL)
    monkeypatch.setattr(runner, "run_collection", lambda *_a, **_k: pytest.fail("a refused plan was run"))
    folders = ("--checkpoint-dir", str(tmp_path / "checkpoints"), "--fpm-artifact-root", str(tmp_path / "artifacts"))
    for mode in (["--plan-only"], ["--smoke"], []):
        with pytest.raises(SystemExit) as stopped:
            cli.main(_argv(tmp_path, "--fpm-vllm-producer", "aisim", *folders, *mode, system="gb200", gpus=("4", "8")))
        assert stopped.value.code == 2
        assert "a cell of more than one node (8 GPUs on gb200, whose nodes hold 4)" in capsys.readouterr().err
    assert not (tmp_path / "checkpoints").exists() and not (tmp_path / "artifacts").exists()


def test_a_backend_with_one_producer_is_held_to_one_node_too_and_named_by_itself(tmp_path):
    with pytest.raises(ValueError) as refusal:
        build_collection_plan(**_sglang_plan_inputs(tmp_path, system="gb200", options=_sglang_options(**SEVERAL_NODES)))
    assert str(refusal.value) == (
        "a cell of more than one node (8 GPUs on gb200, whose nodes hold 4) is not supported with --backend sglang: "
        "the launcher runs on one node; keep every cell on one node (--fpm-max-gpus 4, or --fpm-gpu-counts)"
    )


def test_the_node_size_of_a_plan_is_the_one_the_generator_reads(tmp_path):
    import aisim_core
    from aisim.generator.naive import _get_system_config

    sized = {}
    for path in sorted((Path(aisim_core.__file__).parent / "systems").glob("*.yaml")):
        node = (yaml.safe_load(path.read_text()) or {}).get("node")
        if isinstance(node, dict) and "num_gpus_per_node" in node:
            sized[path.stem] = node["num_gpus_per_node"]
    assert (sized["h200_sxm"], sized["gb200"]) == (8, 4)
    for system, per_node in sized.items():
        assert planner._gpus_per_node(system) == _get_system_config(system)["gpus_per_node"] == per_node, system
    # A plan with an FPM profile freezes its hardware, and its cells are rendered from that copy.
    assert planner._gpus_per_node("h200_sxm", {"node": {"num_gpus_per_node": 1}}) == 1
    cells = _plan(tmp_path).cells
    with pytest.raises(ValueError, match="a cell of more than one node \\(2 GPUs on h200_sxm, whose nodes hold 1\\)"):
        planner._require_one_node("vllm", "h200_sxm", cells, {"node": {"num_gpus_per_node": 1}})
    # A system without a file is rendered with the Generator's default. A file that names no node size leaves the
    # plan to the render.
    assert planner._gpus_per_node("no-such-system") == _get_system_config("no-such-system")["gpus_per_node"]
    assert planner._gpus_per_node("h200_sxm", {}) is None
    assert planner._require_one_node("vllm", "h200_sxm", cells, {}) is None


def test_a_plan_with_a_profile_is_held_to_the_hardware_that_it_freezes(hardware_profile):  # noqa: F811
    options = {
        "fpm_max_gpus": 8,
        "fpm_gpu_counts": [8],
        "fpm_parallel_presets": ["tep"],
        "fpm_kv_cache_dtypes": ["fp8"],
    }

    def plan(per_node: int):
        spec = {"gpu": {"mem_capacity": 192 << 30}, "node": {"num_gpus_per_node": per_node}}
        versions = {"runtime_backend_version": "0.35.0"}
        return _profile_plan(
            hardware_profile, options=_options(**AISIM, **options), system_spec=spec, collector_config=versions
        )

    assert {cell.topology.total_gpus for cell in plan(8).cells} == {8}
    # The packaged file of the system says 8. The plan and its cells follow the hardware in the plan.
    with pytest.raises(ValueError, match="more than one node \\(8 GPUs on b200_sxm, whose nodes hold 4\\)"):
        plan(4)


# ---------------------------------------------------------------------------------------------------------------
# The observers and the staged files
# ---------------------------------------------------------------------------------------------------------------


def _with_pending_memory(monkeypatch, plan):
    """The plan as one of an FPM profile whose memory is pending."""
    deployment = SimpleNamespace(resources=SimpleNamespace(memory_source="pending"))
    monkeypatch.setattr(type(plan), "deployment_profile", lambda self, cell: deployment)
    monkeypatch.setattr(type(plan), "fpm_profile", property(lambda self: object()), raising=False)
    return plan


@pytest.mark.parametrize("producer", ["aisim", "dynamo"])
def test_the_observers_follow_the_release_and_not_the_producer(tmp_path, monkeypatch, producer):
    for version, observed in (("0.33.0", True), ("0.35.0", True), ("0.34.0", False)):
        plan = _plan(tmp_path, collector_config=_versions(version), options=_options(fpm_vllm_producer=producer))
        for cell in plan.cells:
            assert runner._observe_runtime_execution(plan, cell) is observed
            assert not runner._observe_runtime_memory(plan, cell)
            with monkeypatch.context() as patch:
                assert runner._observe_runtime_memory(_with_pending_memory(patch, plan), cell) is observed


def _run_cells(monkeypatch, root: Path, plan):
    """Run every cell of ``plan`` on an in-process FAKE cluster; return what each cell staged and the checkpoint."""
    seen = SimpleNamespace(staged={}, attempts={}, timeouts=set())
    files = ("request.json", "vllmbench_launcher.py", "fpm_memory_vllmbench_scheduler.py")

    def write_cell(cell_dir):
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        for name in ("run.sh", "fpm_env.sh", "collector-runtime-env.sh"):
            (cell_dir / name).write_text("#!/bin/sh\n")

    def render_contract_cell(_plan, _cell, cell_dir, **_keywords):
        write_cell(cell_dir)
        return Launch(None, files, (), 20000, "{}", "0" * 64, ())

    class FakeResource:
        def __init__(self, _manifest, cell_dir, **_slurm_settings):
            self.cell_id = cell_dir.name

        def apply(self):
            pass

        def wait_ready(self, _expected_nodes):
            return ["pod-0"]

        def stage(self, _pods, files):
            seen.staged[self.cell_id] = [path.name for path in files]

        def prepare_attempt(self, _pods, **keywords):
            seen.attempts[self.cell_id] = keywords

        def execute(self, _pods, *, timeout_seconds=None):
            seen.timeouts.add(timeout_seconds)

        def collect(self, _pods, *, require_benchmark=True):
            pass

        def cleanup(self):
            pass

    monkeypatch.setattr(runner, "_render_cell", lambda _plan, _cell, cell_dir, *_a, **_k: write_cell(cell_dir))
    monkeypatch.setattr(runner, "KubernetesCellRunner", FakeResource)
    monkeypatch.setattr(slurm, "SlurmCellRunner", FakeResource)
    monkeypatch.setattr(runner, "_runtime_collection_summary", lambda *_a, **_k: {"measured_point_count": 3})
    monkeypatch.setattr(runner, "_configured_sampling_metadata", lambda *_a, **_k: {})
    # The steps of a cell of the contract, which the backend answers (test_fpm_selfbench_host.py).
    entries = selfbench_host.OperatorEntries({}, {})
    for name, value in {
        "operator_entries": entries,
        "request_values": {},
        "build_request": ({}, "0" * 64),
        "require_results": None,
        "timing_summary": {},
        "environment_summary": {},
    }.items():
        monkeypatch.setattr(selfbench_host, name, lambda *_a, _value=value, **_k: _value)
    monkeypatch.setattr(selfbench_host, "render_cell", render_contract_cell)
    monkeypatch.setattr(
        selfbench_host, "staged_files", lambda launch, folder: [folder / name for name in launch.staged_files]
    )
    errors = runner.run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(root / "checkpoints"),
        artifact_root=str(root / "artifacts"),
        resume=False,
        retry_failed=False,
        cell_limit=len(plan.cells),
        publish_database=False,
    )
    assert errors == []
    return seen, json.loads((root / "checkpoints" / "fpm_forward.json").read_text())["cells"], list(files)


@pytest.mark.parametrize("executor", ["kubernetes", "slurm"])
@pytest.mark.parametrize("version", ["0.35.0", "0.34.0"])
@pytest.mark.parametrize("producer", ["aisim", "dynamo"])
def test_a_cell_stages_the_observers_that_its_image_can_load(tmp_path, monkeypatch, executor, version, producer):
    transport = {"fpm_executor": "slurm", "fpm_slurm_container_image": "example/vllm:test"}
    plan = _plan(
        tmp_path,
        options=_options(fpm_vllm_producer=producer, **(transport if executor == "slurm" else {})),
        collector_config=_versions(version),
    )

    seen, records, of_the_launch = _run_cells(monkeypatch, tmp_path, plan)

    # The gate runs a CPU observation on every Slurm cell and loads this one file for it. A release that the
    # observers are audited for gets the worker observers too, and the scheduler observers of its own producer: the
    # ones of Dynamo's scheduler do not load in an image without Dynamo.
    observers = ["fpm_memory_observer.py"] if executor == "slurm" else []
    if version == "0.35.0":
        observers = ["fpm_memory_observer.py", "fpm_memory_worker.py"]
        observers += ["fpm_memory_scheduler.py"] if producer == "dynamo" else []
    expected = (
        [*STAGED_FOR_EVERY_CELL, *observers, *of_the_launch]
        if producer == "aisim"
        else [*STAGED_FOR_EVERY_CELL, "preflight.py", *observers]
    )
    assert seen.staged == {cell.cell_id: expected for cell in plan.cells}
    assert seen.timeouts == ({20000} if producer == "aisim" else {None})
    for cell in plan.cells:
        keywords = dict(seen.attempts[cell.cell_id])
        assert len(keywords.pop("attempt_id")) == 32
        # The pod records the installed vllm distribution for either producer.
        assert keywords.pop("backend", "vllm") == "vllm"
        assert keywords == {
            "cell_id": cell.cell_id,
            "plan_sha256": plan.sha256,
            "expected_backend_version": version,
            "runtime_backend_version": version,
        }
        assert (records[cell.cell_id]["status"], records[cell.cell_id]["point_source"]) == ("passed", cell.point_source)


# ---------------------------------------------------------------------------------------------------------------
# Saved plans and resume
# ---------------------------------------------------------------------------------------------------------------


def test_a_saved_aisim_plan_verifies_and_reloads_exactly(tmp_path):
    plan = _plan(tmp_path, options=_options(**AISIM, fpm_timing_source="host"))
    saved = json.loads(json.dumps(plan.to_dict()))

    validate_saved_plan(saved)
    identity = saved_plan_identity(saved)
    assert (identity.sha256, identity.cells) == (plan.sha256, plan.cells)
    # The identity carries the clock the plan freezes, which a published pair is held against.
    assert identity.options.timing_source == "host"
    # The identity that finalization reads keeps a few options; its cells still say who produces them.
    assert not hasattr(identity.options, "vllm_producer")
    assert plan_backend(identity) is BACKENDS["vllm"]

    campaign = tmp_path / "campaign"
    campaign.mkdir()
    (campaign / "collection-plan.json").write_text(json.dumps(saved))
    reloaded = load_repeatability_source(campaign)
    assert reloaded.to_dict() == saved
    assert (reloaded.options.vllm_producer, reloaded.options.timing_source) == ("aisim", "host")

    # The clock is in the hash, so a saved plan cannot change it.
    saved["options"]["timing_source"] = "cuda-event"
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        saved_plan_identity(saved)


def test_a_plan_that_was_saved_without_the_new_keys_is_a_dynamo_plan(tmp_path):
    saved = json.loads(json.dumps(_dynamo_plan(tmp_path).to_dict()))
    assert "vllm_producer" not in json.dumps(saved) and "timing_source" not in json.dumps(saved)

    campaign = tmp_path / "campaign"
    campaign.mkdir()
    (campaign / "collection-plan.json").write_text(json.dumps(saved))
    reloaded = load_repeatability_source(campaign)

    assert (reloaded.options.vllm_producer, reloaded.options.timing_source) == ("dynamo", None)
    assert saved_plan_identity(saved).options.timing_source is None
    assert {cell.point_source for cell in reloaded.cells} == {POINT_SOURCE_DYNAMO}
    assert reloaded.to_dict() == saved


def _archive(root: Path, plan, *, smoke: bool = False) -> dict[str, str]:
    """Save ``plan`` and its checkpoint as a campaign leaves them; return the two locations as keywords."""
    campaign = root / "artifacts" / plan.sha256[:16]
    if smoke:
        campaign /= "smoke"
    campaign.mkdir(parents=True)
    (campaign / "collection-plan.json").write_text(json.dumps(plan.to_dict()))
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    (checkpoints / ("fpm_forward_smoke.json" if smoke else "fpm_forward.json")).write_text(
        json.dumps({"schema": runner.CHECKPOINT_SCHEMA, "plan_sha256": plan.sha256, "cells": {}})
    )
    return {"checkpoint_dir": str(checkpoints), "artifact_root": str(root / "artifacts")}


@pytest.mark.parametrize("default", ["aisim", "dynamo"])
@pytest.mark.parametrize("smoke", [False, True])
def test_a_resumed_campaign_keeps_its_producer(tmp_path, monkeypatch, smoke, default):
    monkeypatch.setattr(fpm_contract, "FPM_DEFAULT_VLLM_PRODUCER", default)
    dynamo = _archive(tmp_path / "dynamo", _dynamo_plan(tmp_path), smoke=smoke)
    aisim = _archive(tmp_path / "aisim", _plan(tmp_path), smoke=smoke)

    # A campaign that was planned before the option existed, or for Dynamo's worker since, resumes with it.
    assert resolve_vllm_producer(None, resume=True, smoke=smoke, **dynamo) == "dynamo"
    assert resolve_vllm_producer(None, resume=True, smoke=smoke, **aisim) == "aisim"
    # The option wins, and a command that does not resume plans a new campaign.
    assert resolve_vllm_producer("aisim", resume=True, smoke=smoke, **dynamo) == "aisim"
    assert resolve_vllm_producer("dynamo", resume=True, smoke=smoke, **aisim) == "dynamo"
    for campaign in (dynamo, aisim):
        assert resolve_vllm_producer(None, resume=False, smoke=smoke, **campaign) == default
        # The other kind of campaign of the same folders was never started.
        assert resolve_vllm_producer(None, resume=True, smoke=not smoke, **campaign) == default


@pytest.mark.parametrize("default", ["aisim", "dynamo"])
def test_resume_without_a_readable_archived_plan_plans_the_default(tmp_path, monkeypatch, caplog, default):
    monkeypatch.setattr(fpm_contract, "FPM_DEFAULT_VLLM_PRODUCER", default)
    other = "dynamo" if default == "aisim" else "aisim"
    locations = _archive(tmp_path, _plan(tmp_path, options=_options(fpm_vllm_producer=other)))
    checkpoint = Path(locations["checkpoint_dir"]) / "fpm_forward.json"
    plan_path = next(Path(locations["artifact_root"]).glob("*/collection-plan.json"))
    caplog.set_level("WARNING", logger="collector.fpm_forward.config")

    # No campaign to resume: the default, and nothing to say.
    assert resolve_vllm_producer(None, resume=True) == default
    assert resolve_vllm_producer(None, resume=True, checkpoint_dir=str(tmp_path / "none"), artifact_root="x") == default
    # The plan of the checkpoint is read, and a command that names the producer needs none: nothing to say.
    assert resolve_vllm_producer(None, resume=True, **locations) == other
    assert resolve_vllm_producer(other, resume=True, checkpoint_dir=locations["checkpoint_dir"]) == other
    assert caplog.messages == []

    # A plan that no longer verifies does not answer; the runner then refuses the checkpoint of another plan.
    # The default is planned, and a warning says that the producer of the campaign is not known.
    def unknown_producer() -> None:
        caplog.clear()
        assert resolve_vllm_producer(None, resume=True, **locations) == default
        (message,) = caplog.messages
        assert message == (
            f"--resume: the plan archived for the checkpoint {checkpoint} cannot be read under the artifact root "
            f"{locations['artifact_root']}, or does not verify, so the vLLM producer of its campaign is unknown. "
            f"Planning for the default producer '{default}'; give --fpm-vllm-producer to name the producer of the "
            "campaign."
        )

    # The archive folder has the first 16 characters of the hash alone, so the hash of the checkpoint is held too.
    written = checkpoint.read_text()
    document = json.loads(written)
    document["plan_sha256"] = document["plan_sha256"][:16] + "0" * 48
    checkpoint.write_text(json.dumps(document))
    unknown_producer()
    checkpoint.write_text(written)
    tampered = json.loads(plan_path.read_text())
    tampered["system"] = "b200_sxm"
    plan_path.write_text(json.dumps(tampered))
    unknown_producer()
    plan_path.unlink()
    unknown_producer()
    checkpoint.write_text("{")
    unknown_producer()


@pytest.mark.parametrize("smoke", [False, True])
@pytest.mark.parametrize("producer", ["aisim", "dynamo"])
def test_a_command_that_names_no_producer_resumes_the_campaign_of_either(tmp_path, monkeypatch, producer, smoke):
    existing = _plan(tmp_path, options=_options(fpm_vllm_producer=producer))
    locations = _archive(tmp_path, existing, smoke=smoke)
    arguments = {
        "fpm_artifact_root": locations["artifact_root"],
        "checkpoint_dir": locations["checkpoint_dir"],
        "smoke": smoke,
    }

    resumed = _plan(tmp_path, options=_options(resume=True, **arguments))
    assert resumed.sha256 == existing.sha256 and resumed.to_dict() == existing.to_dict()
    checkpoint = Path(locations["checkpoint_dir"]) / ("fpm_forward_smoke.json" if smoke else "fpm_forward.json")
    assert runner._load_checkpoint(checkpoint, resumed, True)["plan_sha256"] == existing.sha256

    # Without --resume the same command plans a new campaign, here one of the other producer.
    monkeypatch.setattr(fpm_contract, "FPM_DEFAULT_VLLM_PRODUCER", "dynamo" if producer == "aisim" else "aisim")
    fresh = _plan(tmp_path, options=_options(resume=False, **arguments))
    with pytest.raises(ValueError) as refusal:
        runner._load_checkpoint(checkpoint, fresh, True)
    hint = (
        ": an option or an input of the plan differs from those of the campaign. This plan is for the vLLM producer "
        "'aisim'; a campaign that Dynamo's vLLM worker collected is resumed with --fpm-vllm-producer dynamo"
    )
    # A plan of Dynamo's worker is refused with the words it had.
    assert str(refusal.value) == (
        "FPM checkpoint does not match the current frozen plan" + (hint if producer == "dynamo" else "")
    )


def test_only_a_plan_of_aisims_vllm_producer_names_the_other_producer(tmp_path):
    aisim = _plan(tmp_path)
    assert runner._other_producer_hint(aisim)
    sglang = build_collection_plan(**_sglang_plan_inputs(tmp_path))
    for other in (_dynamo_plan(tmp_path), sglang, SimpleNamespace(sha256="x")):
        assert runner._other_producer_hint(other) == ""
