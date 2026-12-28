# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The producer of a vLLM FPM cell: AISim's own launcher by default, Dynamo's vLLM worker by choice.

No vLLM, no GPU and no pod: plans are built by the real planner from a typed-in model config, cells are rendered
by the real ``runner._render_cell`` (so by the real Generator) and rewritten by ``vllm_fpm_builder.py``, and the
launcher's own flag reader takes the rendered command. What stands in for a cluster is FAKE and named so.

Order: selection of the producer; identity of a plan and its cells; the clock of a plan; every refusal of the
AISim producer; the rendered cell; staging; saved plans and resume; what the readers do with a launcher cell.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from collector.fpm_forward import cli, config, database, planner, repeatability, runner, slurm, vllm_fpm_builder
from collector.fpm_forward.config import (
    POINT_SOURCE_AISIM_VLLM,
    POINT_SOURCE_DYNAMO,
    FPMCollectionOptions,
    derived_timing_source,
    resolve_vllm_producer,
)
from collector.fpm_forward.execution_evidence import _AISIM_LAUNCHER_COMMAND, _effective_launch
from collector.fpm_forward.native_artifact import validate_native_collection
from collector.fpm_forward.planner import (
    AISIM_VLLM_MIN_VERSION,
    AISIM_VLLM_POINT_OWNER,
    DYNAMO_POINT_OWNER,
    aisim_vllm_plan,
    build_collection_plan,
    other_producer_cell_id,
)
from collector.fpm_forward.repeatability import _gpu_times, load_repeatability_source
from collector.fpm_forward.runner import _render_cell
from collector.fpm_forward.runtime import vllmbench_timing
from collector.fpm_forward.runtime_memory import cell_from_dict, saved_plan_identity, validate_saved_plan

from aisim import fpm_contract

from .test_fpm_forward import _synthetic_plan_and_cell

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# The pod holds the runtime files flat in one directory and imports them by their plain names. The directory
# goes to the END of the path so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_launcher as launcher

pytestmark = pytest.mark.unit

MODEL = "private-org/dense-model"
SYSTEM = "h200_sxm"
DENSE_CONFIG = {
    "architectures": ["Phi3ForCausalLM"],
    "hidden_size": 3072,
    "intermediate_size": 8192,
    "num_hidden_layers": 32,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "vocab_size": 200064,
    "max_position_embeddings": 131072,
    "torch_dtype": "bfloat16",
}
MOE_CONFIG = {
    "architectures": ["NewMoeDsaForCausalLM"],
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "hidden_size": 4096,
    "intermediate_size": 8192,
    "num_hidden_layers": 4,
    "vocab_size": 32000,
    "n_routed_experts": 8,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 64,
    "max_position_embeddings": 4096,
}
FAKE_IMAGE = "example.invalid/vllm:test"
DEPLOYMENT = {"K8sConfig": {"k8s_image": FAKE_IMAGE}}
USE_DYNAMO = "--fpm-vllm-producer dynamo"
# What every text that sends its reader to the Dynamo producer says about that producer.
NEEDS_DYNAMO_IMAGE = f"{USE_DYNAMO} needs a Dynamo vLLM runtime image whose worker has --benchmark-mode"
VLLMBENCH_FILES = sorted(path.name for path in RUNTIME.glob("vllmbench_*.py"))
STAGED_FOR_EVERY_CELL = ["run.sh", "fpm_env.sh", "collector-runtime-env.sh", "fpm_exec.sh"]
COMMAND_LINE_START = "engine_command=("


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout and without a memory estimate, so a plan hash depends on its inputs alone."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)


def _options(**overrides) -> FPMCollectionOptions:
    values = {"backend": "vllm", "fpm_max_gpus": 2, "fpm_gpu_counts": [2], **overrides}
    return FPMCollectionOptions.from_args(argparse.Namespace(**values))


def _config(tmp_path: Path, document: dict = DENSE_CONFIG) -> str:
    path = tmp_path / f"{document['architectures'][0]}.json"
    path.write_text(json.dumps(document))
    return str(path)


def _plan_inputs(tmp_path: Path, **overrides) -> dict:
    """The inputs of a dense TP collection on two GPUs of one node with vLLM 0.35.0."""
    inputs = {
        "backend": "vllm",
        "model_path": MODEL,
        "model_architecture": "Phi3ForCausalLM",
        "system": SYSTEM,
        "selected_ops": {"attention_context", "attention_generation"},
        "has_model_cases": False,
        "options": _options(),
        "model_config_path": _config(tmp_path),
        # --fpm-runtime-backend-version and --fpm-backend-version (entry.py, resolve_inputs).
        "collector_config": {"runtime_backend_version": "0.35.0", "aic_database_version": "0.35.0"},
    }
    return {**inputs, **overrides}


def _plan(tmp_path: Path, **overrides):
    return build_collection_plan(**_plan_inputs(tmp_path, **overrides))


def _dynamo_plan(tmp_path: Path, **options):
    return _plan(tmp_path, options=_options(fpm_vllm_producer="dynamo", **options))


def _cell(plan, phase: str):
    return next(cell for cell in plan.cells if cell.workload_kind == phase)


def _command(cell_dir: Path) -> list[str]:
    """The tokens of the one command line of the cell's ``run.sh``."""
    lines = [line for line in (cell_dir / "run.sh").read_text().splitlines() if line.startswith(COMMAND_LINE_START)]
    assert len(lines) == 1 and lines[0].endswith(")")
    return shlex.split(lines[0][len(COMMAND_LINE_START) : -1])


def _render(plan, cell, cell_dir: Path, overrides=None) -> dict:
    cell_dir.mkdir(parents=True, exist_ok=True)
    return _render_cell(plan, cell, cell_dir, DEPLOYMENT if overrides is None else overrides)


# ---------------------------------------------------------------------------------------------------------------
# Selection of the producer
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arguments", "producer"),
    [
        # Options that name no vLLM backend and no producer keep the field default, as before the option.
        ({}, "dynamo"),
        ({"backend": "trtllm"}, "dynamo"),
        ({"backend": "vllm"}, "aisim"),
        ({"backend": "vllm", "fpm_vllm_producer": "aisim"}, "aisim"),
        ({"backend": "vllm", "fpm_vllm_producer": "dynamo"}, "dynamo"),
        # A producer that is asked for is taken, also by options that are built without a backend.
        ({"fpm_vllm_producer": "aisim"}, "aisim"),
        # The option does not apply to an SGLang plan, which keeps the field default.
        ({"backend": "sglang", "fpm_prefill_cudagraph_policy": "runtime"}, "dynamo"),
    ],
    ids=["no-backend", "trtllm", "vllm", "vllm-aisim", "vllm-dynamo", "no-backend-aisim", "sglang"],
)
def test_a_new_vllm_plan_takes_aisims_launcher_unless_it_names_dynamos_worker(arguments, producer):
    options = FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2, **arguments))

    assert options.vllm_producer == producer
    assert options.aisim_vllm_producer is (producer == "aisim")
    assert options.point_source == (POINT_SOURCE_AISIM_VLLM if producer == "aisim" else POINT_SOURCE_DYNAMO)


@pytest.mark.parametrize("arguments", [{}, {"backend": "trtllm"}], ids=["no-backend", "trtllm"])
def test_options_of_another_backend_keep_their_power_default_and_their_saved_form(arguments):
    # The TRT-LLM pilot requires power and compares its options with options that are built without a backend
    # (trtllm_plan.build_plan). Neither is a vLLM plan, so neither takes the launcher's defaults.
    options = FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2, **arguments))

    assert options.measure_power is True
    saved = options.to_dict()
    assert saved["measure_power"] is True
    assert "vllm_producer" not in saved and "timing_source" not in saved
    assert options == FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2))

    # Switched off by name, power stays off, as before.
    off = FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2, fpm_measure_power=False, **arguments))
    assert off.measure_power is False and "measure_power" not in off.to_dict()

    # The vLLM backend is the one whose new plans take the launcher, which measures no power.
    vllm = FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2, backend="vllm"))
    assert vllm.vllm_producer == "aisim" and vllm.measure_power is False


def test_options_that_are_built_without_the_command_line_keep_dynamos_worker():
    # runtime_probe.py and every saved plan build the options from their fields. The field default is the
    # producer of every plan that was written before the option existed.
    fields = {field.name: field for field in dataclasses.fields(FPMCollectionOptions)}
    assert fields["vllm_producer"].default == "dynamo"
    assert fields["timing_source"].default is None
    assert fields["measure_power"].default is False


def test_the_names_of_the_option_are_those_of_the_contract_that_onboarding_reads():
    assert config.VLLM_PRODUCER_OPTION == fpm_contract.FPM_VLLM_PRODUCER_OPTION == "--fpm-vllm-producer"
    assert config.VLLM_PRODUCERS == fpm_contract.FPM_VLLM_PRODUCERS == ("aisim", "dynamo")
    assert (config.VLLM_PRODUCER_AISIM, config.VLLM_PRODUCER_DYNAMO) == (
        fpm_contract.FPM_VLLM_PRODUCER_AISIM,
        fpm_contract.FPM_VLLM_PRODUCER_DYNAMO,
    )
    assert fpm_contract.FPM_DEFAULT_VLLM_PRODUCER == "aisim"
    # What a text that sends its reader to Dynamo's producer says about the image, in the same words on both sides.
    assert config.DYNAMO_PRODUCER_IMAGE == fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE
    assert tuple(config.TIMING_SOURCES) == tuple(launcher.TIMING_SOURCES)
    assert vllm_fpm_builder.TIMING_SOURCE_FLAG == "--benchmark-timing-source"


def test_the_command_line_carries_the_producer_and_the_clock_into_the_printed_plan(tmp_path, monkeypatch, capsys):
    # main() sets this variable; registering it here restores the environment after the test.
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", MODEL)
    argv = [
        *("--model-path", MODEL, "--model-architecture", "Phi3ForCausalLM", "--fpm-model-config", _config(tmp_path)),
        *("--gpu", SYSTEM, "--fpm-max-gpus", "2", "--fpm-gpu-counts", "2", "--plan-only"),
        *("--fpm-backend-version", "0.35.0", "--fpm-runtime-backend-version", "0.35.0"),
    ]

    assert cli.main(argv) == 0
    default = json.loads(capsys.readouterr().out)
    assert cli.main([*argv, "--fpm-timing-source", "host"]) == 0
    host = json.loads(capsys.readouterr().out)
    assert cli.main([*argv, "--fpm-vllm-producer", "dynamo"]) == 0
    dynamo = json.loads(capsys.readouterr().out)

    assert (default["options"]["vllm_producer"], default["options"]["timing_source"]) == ("aisim", "cuda-event")
    assert (host["options"]["vllm_producer"], host["options"]["timing_source"]) == ("aisim", "host")
    assert "vllm_producer" not in dynamo["options"] and "timing_source" not in dynamo["options"]
    assert len({default["sha256"], host["sha256"], dynamo["sha256"]}) == 3
    # The option is off by default for the launcher and on by default for Dynamo's worker.
    assert "measure_power" not in default["options"] and dynamo["options"]["measure_power"] is True


@pytest.mark.parametrize(
    ("arguments", "option"),
    [({"fpm_vllm_producer": "aisim"}, "--fpm-vllm-producer"), ({"fpm_timing_source": "host"}, "--fpm-timing-source")],
)
def test_the_two_options_are_refused_for_an_sglang_plan(tmp_path, arguments, option):
    values = {"backend": "sglang", "fpm_max_gpus": 2, "fpm_prefill_cudagraph_policy": "runtime", **arguments}

    with pytest.raises(
        ValueError, match=f"^{option} is an option of the vLLM backend and is not supported with sglang$"
    ):
        FPMCollectionOptions.from_args(argparse.Namespace(**values))

    # Options that were built another way are refused by the planner.
    sglang = FPMCollectionOptions.from_args(
        argparse.Namespace(backend="sglang", fpm_max_gpus=2, fpm_prefill_cudagraph_policy="runtime")
    )
    built = dataclasses.replace(sglang, vllm_producer="aisim", timing_source="host")
    versions = {"runtime_backend_version": "0.5.23", "aic_database_version": "0.5.23"}
    with pytest.raises(ValueError, match="is an option of the vLLM backend and is not supported with --backend sglang"):
        _plan(tmp_path, backend="sglang", options=built, collector_config=versions)


def test_the_clock_is_an_option_of_the_aisim_producer_alone():
    with pytest.raises(ValueError, match="--fpm-timing-source selects the clock of AISim's vLLM producer"):
        _options(fpm_vllm_producer="dynamo", fpm_timing_source="host")
    with pytest.raises(ValueError, match="--fpm-timing-source must be one of auto, cuda-event, host"):
        dataclasses.replace(_options(), timing_source="gpu")
    with pytest.raises(ValueError, match="--fpm-vllm-producer must be one of aisim, dynamo"):
        dataclasses.replace(_options(), vllm_producer="vllm")


# ---------------------------------------------------------------------------------------------------------------
# Identity of a plan and of its cells
# ---------------------------------------------------------------------------------------------------------------


def test_an_aisim_plan_names_aisim_in_every_identity_string(tmp_path):
    plan = _plan(tmp_path)
    saved = plan.to_dict()

    assert aisim_vllm_plan(plan)
    assert saved["options"]["vllm_producer"] == "aisim"
    assert saved["options"]["point_source"] == "aisim_vllm_self_benchmark"
    assert saved["point_generation"]["owner"] == AISIM_VLLM_POINT_OWNER
    assert saved["point_generation"]["owner"] == "collector.fpm_forward.runtime.vllmbench_scheduler.VllmBenchScheduler"
    assert saved["point_generation"]["point_admission"] == "vllmbench_live_scheduler"
    assert saved["point_generation"]["precondition"] == "vllm_engine_initialized"
    assert {cell["point_source"] for cell in saved["cells"]} == {"aisim_vllm_self_benchmark"}
    assert {cell.point_source for cell in plan.cells} == {POINT_SOURCE_AISIM_VLLM}
    assert "dynamo" not in json.dumps({key: saved[key] for key in ("options", "point_generation", "cells")})
    # No power and no observer is planned for it.
    assert plan.options.measure_power is False and "measure_power" not in saved["options"]
    assert "runtime_memory_policy" not in saved and "runtime_observation" not in saved


def test_the_cells_and_the_hash_of_the_two_producers_differ_for_one_configuration(tmp_path):
    aisim = _plan(tmp_path)
    dynamo = _dynamo_plan(tmp_path, fpm_measure_power=False)

    assert not aisim_vllm_plan(dynamo)
    assert aisim.sha256 != dynamo.sha256
    assert len(aisim.cells) == len(dynamo.cells) == 2
    for own, other in zip(aisim.cells, dynamo.cells, strict=True):
        assert (own.workload_kind, own.topology) == (other.workload_kind, other.topology)
        assert own.cell_id != other.cell_id
        # Each producer can name the cell of the other one for the same configuration.
        assert other_producer_cell_id(aisim, own) == other.cell_id
        assert other_producer_cell_id(dynamo, other) == own.cell_id
        assert dataclasses.replace(own, cell_id=other.cell_id, point_source=POINT_SOURCE_DYNAMO) == other


def test_a_dynamo_plan_is_saved_without_any_of_the_new_keys(tmp_path, monkeypatch):
    explicit = _dynamo_plan(tmp_path)
    # The same plan as the one of a command line that names no producer where Dynamo's worker is the default.
    monkeypatch.setattr(fpm_contract, "FPM_DEFAULT_VLLM_PRODUCER", "dynamo")
    by_default = _plan(tmp_path, options=_options())
    saved = explicit.to_dict()

    assert explicit.sha256 == by_default.sha256 and saved == by_default.to_dict()
    assert "vllm_producer" not in saved["options"] and "timing_source" not in saved["options"]
    assert saved["options"]["point_source"] == "dynamo_native_self_benchmark"
    assert saved["options"]["measure_power"] is True
    assert (
        saved["point_generation"]["owner"]
        == DYNAMO_POINT_OWNER
        == ("dynamo.vllm.instrumented_scheduler.InstrumentedScheduler")
    )
    assert saved["point_generation"]["point_admission"] == "dynamo_live_scheduler"
    assert {cell["point_source"] for cell in saved["cells"]} == {"dynamo_native_self_benchmark"}


# ---------------------------------------------------------------------------------------------------------------
# The clock of a plan
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "source"),
    [
        ("0.33.0", "host"),
        ("0.34.0", "host"),
        ("0.35.0", "cuda-event"),
        ("0.36.1", "cuda-event"),
        # A pre-release of the first release with GPU iteration timing is older than it.
        ("0.35.0rc1", "host"),
        ("my-vllm-patch-3", "auto"),
        (None, "auto"),
    ],
)
def test_the_clock_is_derived_from_the_vllm_version(tmp_path, version, source):
    assert derived_timing_source(version) == source

    versions = {} if version is None else {"runtime_backend_version": version, "aic_database_version": version}
    plan = _plan(tmp_path, collector_config=versions)
    assert plan.options.timing_source == source
    assert plan.to_dict()["options"]["timing_source"] == source


def test_the_observed_version_of_the_image_decides_before_the_data_label(tmp_path):
    label_only = _plan(tmp_path, collector_config={"aic_database_version": "0.34.0"})
    custom_label = _plan(
        tmp_path, collector_config={"runtime_backend_version": "0.35.0", "aic_database_version": "my-label"}
    )
    old_runtime = _plan(
        tmp_path, collector_config={"runtime_backend_version": "0.34.0", "aic_database_version": "0.35.0"}
    )

    assert label_only.options.timing_source == "host"
    assert custom_label.options.timing_source == "cuda-event"
    assert old_runtime.options.timing_source == "host"


@pytest.mark.parametrize("source", ["auto", "cuda-event", "host"])
def test_the_option_overrides_the_derived_clock_and_is_part_of_the_plan_hash(tmp_path, source):
    derived = _plan(tmp_path)
    plan = _plan(tmp_path, options=_options(fpm_timing_source=source))

    assert derived.options.timing_source == "cuda-event"
    assert plan.options.timing_source == source
    assert (plan.sha256 == derived.sha256) is (source == "cuda-event")
    # The cells of one configuration are the same cells on either clock.
    assert [cell.cell_id for cell in plan.cells] == [cell.cell_id for cell in derived.cells]


@pytest.mark.parametrize(
    ("runtime", "label"),
    [("0.34.0", "0.34.0"), ("0.33.0", "0.35.0"), ("0.35.0rc1", "0.35.0")],
    ids=["runtime-0.34.0", "runtime-0.33.0-label-0.35.0", "runtime-0.35.0rc1"],
)
def test_the_gpu_clock_is_refused_for_an_image_whose_vllm_has_no_gpu_iteration_timing(tmp_path, runtime, label):
    # The launcher decides from the same version with the same module, in the pod, where every cell would fail.
    decision = vllmbench_timing.decide_timing_source("cuda-event", runtime)
    assert vllmbench_timing.timing_failure(decision) == "gpu_timing_unavailable:vllm_version_below_0.35.0"
    versions = {"runtime_backend_version": runtime, "aic_database_version": label}

    with pytest.raises(ValueError) as refusal:
        _plan(tmp_path, options=_options(fpm_timing_source="cuda-event"), collector_config=versions)

    assert str(refusal.value) == (
        f"--fpm-timing-source cuda-event is not supported on vLLM {runtime}: vLLM's GPU iteration timing starts "
        "with release 0.35.0, so every cell of the plan would fail in its pod; leave --fpm-timing-source out, or "
        "give --fpm-timing-source host"
    )
    # The other two clocks of the same image are planned, and so is the plan that names no clock.
    for source, planned in (("host", "host"), ("auto", "auto"), (None, "host")):
        options = _options(**({"fpm_timing_source": source} if source else {}))
        assert _plan(tmp_path, options=options, collector_config=versions).options.timing_source == planned


@pytest.mark.parametrize(
    "versions",
    [
        {"runtime_backend_version": "0.35.0", "aic_database_version": "0.35.0"},
        {"runtime_backend_version": "0.36.1", "aic_database_version": "0.36.1"},
        # The observed version of the image decides, not the label of the data.
        {"runtime_backend_version": "0.35.0", "aic_database_version": "0.34.0"},
        # A version that is no release number, and a plan without a version, are left to the pod.
        {"runtime_backend_version": "my-vllm-patch-3", "aic_database_version": "my-vllm-patch-3"},
        {},
        # A label says nothing about the image: the same plan with the observed version of an old image is
        # refused (above), and with that of a new image it is collected.
        {"aic_database_version": "0.34.0"},
    ],
    ids=["0.35.0", "0.36.1", "label-0.34.0-runtime-0.35.0", "no-release-number", "no-version", "label-only-0.34.0"],
)
def test_the_gpu_clock_is_planned_where_the_image_may_have_gpu_iteration_timing(tmp_path, versions):
    plan = _plan(tmp_path, options=_options(fpm_timing_source="cuda-event"), collector_config=versions)

    assert plan.options.timing_source == "cuda-event"


# ---------------------------------------------------------------------------------------------------------------
# Every refusal of the AISim producer names the producer that serves the request
# ---------------------------------------------------------------------------------------------------------------


def _refused(tmp_path: Path, message: str, **overrides) -> None:
    with pytest.raises(ValueError, match=message) as refusal:
        _plan(tmp_path, **overrides)
    assert USE_DYNAMO in str(refusal.value)
    assert "--fpm-vllm-producer aisim" in str(refusal.value)
    # The way out is named with what it needs.
    assert str(refusal.value).endswith(f". {NEEDS_DYNAMO_IMAGE}")


def test_power_is_refused_and_switching_it_off_changes_nothing(tmp_path):
    plan = _plan(tmp_path)
    switched_off = _plan(tmp_path, options=_options(fpm_measure_power=False))
    assert switched_off.sha256 == plan.sha256

    _refused(
        tmp_path,
        "^--fpm-measure-power is not supported with --fpm-vllm-producer aisim: AISim's vLLM launcher has no power "
        "window",
        options=_options(fpm_measure_power=True),
    )


@pytest.mark.parametrize(
    ("inputs", "flag"),
    [
        ({"runtime_instrumentation": "bundle/manifest.json"}, "--fpm-runtime-instrumentation"),
        ({"runtime_launch": {"identity": {}}}, "--fpm-runtime-launch"),
        ({"runtime_configuration": "tp2"}, "--fpm-runtime-configuration"),
    ],
)
def test_runtime_observers_of_an_instrumentation_bundle_are_refused(tmp_path, inputs, flag):
    _refused(
        tmp_path,
        f"^{flag} is not supported with --fpm-vllm-producer aisim: the runtime observers of an instrumentation "
        "bundle take the place of vLLM's worker and scheduler classes, which the launcher sets itself, and their "
        "scheduler class is a subclass of Dynamo's vLLM scheduler",
        **inputs,
    )


@pytest.mark.parametrize(
    ("architecture", "message"),
    [
        ("DeepseekV41ForCausalLM", "^DeepseekV41ForCausalLM FPM collection is not supported .*DeepSeek-V4.1 real-KV"),
        (
            "Glm5NextForConditionalGeneration",
            "^Glm5NextForConditionalGeneration FPM collection is not supported .*GLM-5.3-Flash prefix-seed",
        ),
        ("KimiK31ForConditionalGeneration", "^Kimi K3.1 FPM collection is not supported"),
    ],
)
def test_the_models_with_a_dynamo_bound_adapter_or_policy_are_refused(tmp_path, monkeypatch, architecture, message):
    # A stand-in for the capability of such a checkpoint: the refusal speaks before any of its other facts is read.
    payload = {**DENSE_CONFIG, "architectures": [architecture]}
    capability = SimpleNamespace(
        architecture=architecture,
        template_id=None,
        model_config=SimpleNamespace(payload=payload, effective_payload=payload),
    )
    monkeypatch.setattr(planner, "resolve_model_capability", lambda **_kwargs: capability)

    _refused(tmp_path, message)
    # The wrapper of a Kimi K3.1 checkpoint is recognised by its config when the plan names another architecture.
    if architecture.startswith("Kimi"):
        capability.architecture = "KimiK3ForConditionalGeneration"
        _refused(tmp_path, message)


def test_a_model_with_an_execution_identity_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(planner, "execution_identity", lambda *_args, **_kwargs: ("sha", "full", "none", "text"))

    _refused(tmp_path, "^a model with an FPM execution identity .* is not supported with --fpm-vllm-producer aisim")


@pytest.mark.parametrize(
    ("options", "marker"),
    [
        ({"fpm_moe_backend": "flashinfer_cutlass"}, "config.engine_args.kernel_config.moe_backend"),
        ({"fpm_enable_eplb": "true"}, "config.engine_args.enable_eplb"),
    ],
)
def test_a_pinned_backend_identity_is_refused_for_want_of_dynamos_config_dump(tmp_path, options, marker):
    _refused(
        tmp_path,
        "^an explicit backend identity \\(--fpm-moe-backend or --fpm-enable-eplb\\) is not supported with "
        "--fpm-vllm-producer aisim: the collector verifies it against the resolved-config dump that Dynamo's vLLM "
        f"worker writes \\({marker}\\)",
        options=_options(**options),
    )
    # Dynamo's worker serves the same request.
    assert _dynamo_plan(tmp_path, **options).cells[0].backend_policy.expected_markers


@pytest.mark.parametrize("producer", ["dynamo", "aisim"])
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"fpm_attention_backend": "flashmla"}, "^attention_backend pinning has no verified vllm plumbing yet"),
        ({"fpm_enforce_eager": True}, "^explicit eager FPM collection is currently qualified only for DeepSeek V4.1$"),
    ],
    ids=["attention-backend", "enforce-eager"],
)
def test_the_two_pins_of_one_model_each_are_refused_for_either_producer_and_name_none(
    tmp_path, producer, options, message
):
    # Neither pin reaches the refusal of the backend identity, which therefore names neither flag: on a model
    # that does not plan the pin, the plan of either producer ends with the same words.
    with pytest.raises(ValueError, match=message) as refusal:
        _plan(tmp_path, options=_options(fpm_vllm_producer=producer, **options))

    assert USE_DYNAMO not in str(refusal.value)


@pytest.mark.parametrize("version", ["0.32.0", "0.27.0", "0.31.2"])
def test_a_release_the_launcher_does_not_start_on_is_refused(tmp_path, version):
    assert AISIM_VLLM_MIN_VERSION == launcher.MIN_SUPPORTED_VERSION
    _refused(
        tmp_path,
        f"^vLLM {version} is not supported with --fpm-vllm-producer aisim: AISim's vLLM launcher starts on vLLM "
        "0.33.0 or later",
        collector_config={"runtime_backend_version": version, "aic_database_version": version},
    )
    assert _plan(
        tmp_path, collector_config={"runtime_backend_version": "0.33.0", "aic_database_version": "0.33.0"}
    ).options.timing_source == ("host")


@pytest.mark.parametrize("label", ["0.32.0", "0.27.0", "0.32.0.dev3+custom"])
def test_a_data_label_below_the_oldest_release_is_no_vllm_version_of_the_image(tmp_path, label):
    # The label alone: the plan names no image version, so nothing is known that refuses it. Its pods refuse an
    # image the launcher does not start on.
    label_only = _plan(tmp_path, collector_config={"aic_database_version": label})
    assert (label_only.backend_version, label_only.runtime_backend_version) == (label, None)
    assert label_only.options.timing_source == "host"

    # With the observed version of the image, that version decides: a new image under an old label is planned
    # and keeps the label, and an old image under a new label is refused by its own version.
    new_image = _plan(tmp_path, collector_config={"aic_database_version": label, "runtime_backend_version": "0.35.0"})
    assert (new_image.backend_version, new_image.options.timing_source) == (label, "cuda-event")
    _refused(
        tmp_path,
        "^vLLM 0.32.0 is not supported with --fpm-vllm-producer aisim: AISim's vLLM launcher starts on vLLM 0.33.0 "
        "or later",
        collector_config={"aic_database_version": "0.35.0", "runtime_backend_version": "0.32.0"},
    )


def _node_count(cell_dir: Path) -> int:
    (line,) = [line for line in (cell_dir / "fpm_env.sh").read_text().splitlines() if "FPM_NODE_COUNT=" in line]
    return int(line.rsplit("=", 1)[1])


def test_a_plan_with_a_cell_of_several_nodes_is_refused_when_it_is_made(tmp_path, monkeypatch, capsys):
    # gb200 holds 4 GPUs per node, so the 8-GPU cells of this plan take two nodes.
    several = {"fpm_max_gpus": 8, "fpm_gpu_counts": [4, 8]}

    with pytest.raises(ValueError) as refusal:
        _plan(tmp_path, system="gb200", options=_options(**several))

    assert str(refusal.value) == (
        "a cell of more than one node (8 GPUs on gb200, whose nodes hold 4) is not supported with "
        "--fpm-vllm-producer aisim: the launcher runs on one node; keep every cell on one node (--fpm-max-gpus 4, "
        f"or --fpm-gpu-counts), or collect a cell of several nodes with {USE_DYNAMO}. {NEEDS_DYNAMO_IMAGE}"
    )
    # The same plan on one node is made, and Dynamo's worker takes the plan of several nodes.
    one_node = _plan(tmp_path, system="gb200", options=_options(fpm_max_gpus=4, fpm_gpu_counts=[4]))
    assert {cell.topology.total_gpus for cell in one_node.cells} == {4}
    dynamo = _plan(tmp_path, system="gb200", options=_options(fpm_vllm_producer="dynamo", **several))
    assert sorted({cell.topology.total_gpus for cell in dynamo.cells}) == [4, 8]

    # The rule is the Generator's: it renders the cells the plan refuses over two nodes and the others over one.
    for cell in dynamo.cells:
        cell_dir = tmp_path / "dynamo" / cell.cell_id
        _render(dynamo, cell, cell_dir, {"K8sConfig": {}})
        assert _node_count(cell_dir) == (2 if cell.topology.total_gpus == 8 else 1)

    # The command line refuses it before anything is printed or run, also for a smoke run and for a preview.
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", MODEL)
    argv = [
        *("--model-path", MODEL, "--model-architecture", "Phi3ForCausalLM", "--fpm-model-config", _config(tmp_path)),
        *("--gpu", "gb200", "--fpm-max-gpus", "8", "--fpm-gpu-counts", "4", "8"),
        *("--fpm-backend-version", "0.35.0", "--fpm-runtime-backend-version", "0.35.0"),
        *("--checkpoint-dir", str(tmp_path / "checkpoints"), "--fpm-artifact-root", str(tmp_path / "artifacts")),
    ]
    monkeypatch.setattr(runner, "run_collection", lambda *_a, **_k: pytest.fail("a refused plan was run"))
    for mode in (["--plan-only"], ["--smoke"], []):
        with pytest.raises(SystemExit) as stopped:
            cli.main([*argv, *mode])
        assert stopped.value.code == 2
        assert "a cell of more than one node (8 GPUs on gb200, whose nodes hold 4)" in capsys.readouterr().err
    assert not (tmp_path / "checkpoints").exists() and not (tmp_path / "artifacts").exists()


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
    with pytest.raises(ValueError, match="a cell of more than one node \\(2 GPUs on h200_sxm, whose nodes hold 1\\)"):
        planner._require_aisim_vllm_one_node("h200_sxm", _plan(tmp_path).cells, {"node": {"num_gpus_per_node": 1}})
    # A system without a file is rendered with the Generator's default. A file that names no node size leaves the
    # plan to the builder, which reads the node count of the render.
    assert planner._gpus_per_node("no-such-system") == _get_system_config("no-such-system")["gpus_per_node"]
    assert planner._gpus_per_node("h200_sxm", {}) is None
    assert planner._require_aisim_vllm_one_node("h200_sxm", _plan(tmp_path).cells, {}) is None


def test_memory_observation_is_refused_and_a_release_without_observers_is_not(tmp_path, monkeypatch):
    class _Profile(SimpleNamespace):
        def select(self, **_kwargs):
            return self.deployments[0]

        def model_dump(self, **_kwargs):
            return {"schema_version": 1}

    resources = SimpleNamespace(
        memory_source="pending",
        max_num_tokens=8192,
        max_batch_size=256,
        validate_envelope=lambda **_kwargs: None,
    )
    deployment = SimpleNamespace(
        system=SYSTEM,
        backend="vllm",
        backend_version="0.33.0",
        execution_profile=None,
        resources=resources,
        match_identity=lambda: None,
    )
    profile = _Profile(model=MODEL, architecture="Phi3ForCausalLM", context_length=4096, deployments=[deployment])
    monkeypatch.setattr(planner, "load_fpm_profile", lambda value: value)
    monkeypatch.setattr(planner, "_validate_profile_identities", lambda *_args, **_kwargs: (deployment,))
    audited = {"runtime_backend_version": "0.33.0", "aic_database_version": "0.33.0"}

    _refused(
        tmp_path,
        "^runtime memory observation \\(the FPM profile has pending memory and vLLM 0.33.0 is an audited release\\) "
        "is not supported with --fpm-vllm-producer aisim: the memory observers take the place of vLLM's worker and "
        "scheduler classes, which the launcher sets itself, and their scheduler class is a subclass of Dynamo's "
        "vLLM scheduler",
        fpm_profile=profile,
        collector_config=audited,
    )
    # A resolved profile on the same release is collected, and so is a pending one on a release that no
    # producer has observers for.
    resources.memory_source = "declared"
    assert planner._require_aisim_vllm_runtime(profile, (deployment,), "0.33.0") is None
    resources.memory_source = "pending"
    assert planner._require_aisim_vllm_runtime(profile, (deployment,), "0.34.0") is None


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


def test_the_observers_stay_off_for_an_aisim_plan_on_an_audited_release(tmp_path):
    audited = {"runtime_backend_version": "0.33.0", "aic_database_version": "0.33.0"}
    aisim = _plan(tmp_path, collector_config=audited)
    dynamo = _plan(tmp_path, collector_config=audited, options=_options(fpm_vllm_producer="dynamo"))

    for cell in aisim.cells:
        assert not runner._observe_runtime_memory(aisim, cell)
        assert not runner._observe_runtime_execution(aisim, cell)
    # The execution observers of Dynamo's worker are staged on that release as before.
    assert all(runner._observe_runtime_execution(dynamo, cell) for cell in dynamo.cells)


# ---------------------------------------------------------------------------------------------------------------
# The rendered cell
# ---------------------------------------------------------------------------------------------------------------

LAUNCHER = "python3 /tmp/fpm-bench/vllmbench_launcher.py"
ENGINE = (
    f"--model {MODEL} --served-model-name {MODEL} --tensor-parallel-size 2 --pipeline-parallel-size 1 "
    "--data-parallel-size 1 --kv-cache-dtype bfloat16 --distributed-executor-backend mp --distributed-timeout-seconds "
    "1800 --no-enable-log-requests"
)
BENCHMARK = "--benchmark-timeout 10800 --benchmark-mode {phase} --benchmark-warmup-iterations 5 --max-model-len -1"
RESULT = "--benchmark-output-path /results/benchmark.json --benchmark-timing-source cuda-event"


def test_a_cell_starts_the_launcher_with_the_vllm_flags_of_the_dynamo_cell_and_the_clock_of_the_plan(tmp_path):
    plan = _plan(tmp_path, options=_options(fpm_prefill_cudagraph_policy="runtime"))
    dynamo = _dynamo_plan(tmp_path, fpm_prefill_cudagraph_policy="runtime", fpm_measure_power=False)
    for phase, own in (
        ("prefill", "--no-async-scheduling {b} --prefill-max-kv-read-token-samples 29 --max-num-batched-tokens 8192"),
        ("decode", "--no-enable-prefix-caching {b}"),
    ):
        cell_dir = tmp_path / f"aisim-{phase}"
        _render(plan, _cell(plan, phase), cell_dir)
        command = _command(cell_dir)

        expected = f"{LAUNCHER} {ENGINE} {own.format(b=BENCHMARK.format(phase=phase))} {RESULT}"
        assert command == expected.split()

        # The command is the one of the Dynamo cell of the same configuration, without the worker's start, without
        # its config dump, and with the clock.
        dynamo_dir = tmp_path / f"dynamo-{phase}"
        _render(dynamo, _cell(dynamo, phase), dynamo_dir)
        worker = _command(dynamo_dir)
        assert worker[:3] == ["python3", "-m", "dynamo.vllm"]
        # vLLM 0.35.0 is a release that the observers of Dynamo's worker are audited for, so its command also sets
        # the observing worker and scheduler classes. No observer runs under the launcher.
        for option in ("--worker-cls", "--scheduler-cls", "--dump-config-to"):
            at = worker.index(option)
            del worker[at : at + 2]
        assert command == [*LAUNCHER.split(), *worker[3:], *RESULT.split()[-2:]]
        assert not any("dynamo" in token for token in command)

        # The launcher's own flag reader takes the command and leaves the rest to vLLM's parser.
        read = launcher._read_options(command[2:], {})
        assert (read.rejection, read.output_problem, read.input_problem) == (None, None, None)
        assert "--benchmark-timing-source" not in read.vllm_argv and "--benchmark-mode" not in read.vllm_argv
        assert read.vllm_argv[:2] == ["--model", MODEL]


def test_a_cell_is_rendered_for_the_hardware_that_the_campaign_froze(tmp_path):
    # The runner hands the render one hardware definition per attempt. One GPU per node spreads the two GPUs of the
    # cell over two nodes, which the launcher does not run on; the packaged h200_sxm has eight.
    plan = _plan(tmp_path)
    cell = _cell(plan, "decode")
    frozen = {"gpu": {"mem_capacity": 150754820096}, "node": {"num_gpus_per_node": 1}}
    (tmp_path / "frozen").mkdir()

    _render(plan, cell, tmp_path / "packaged")
    with pytest.raises(ValueError, match="exports 2 as FPM_NODE_COUNT"):
        _render_cell(plan, cell, tmp_path / "frozen", DEPLOYMENT, system_spec=frozen)


def test_the_launcher_command_keeps_the_engine_flags_of_a_model_default_and_the_last_compilation_config():
    command = vllm_fpm_builder._launcher_command(
        [
            *("python3", "-m", "dynamo.vllm", "--model", MODEL, "--compilation-config", '{"mode": 3}'),
            *("--block-size", "256", "--moe-backend", "deep_gemm_mega_moe", "--no-enable-flashinfer-autotune"),
            *('--compilation-config={"cudagraph_capture_sizes": [4]}', "--benchmark-mode", "prefill"),
        ],
        "cuda-event",
    )

    # vLLM's parser takes the last --compilation-config whole, for Dynamo's worker as for the launcher.
    assert command == [
        *(*LAUNCHER.split(), "--model", MODEL, "--block-size", "256", "--moe-backend", "deep_gemm_mega_moe"),
        *("--no-enable-flashinfer-autotune", '--compilation-config={"cudagraph_capture_sizes": [4]}'),
        *("--benchmark-mode", "prefill", "--benchmark-timing-source", "cuda-event"),
    ]


@pytest.mark.parametrize("system", ["h200_sxm", "gb200"])
@pytest.mark.parametrize(
    "model", ["deepseek-ai/DeepSeek-V4-Flash", "deepseek-ai/DeepSeek-V4-Pro", "MiniMaxAI/MiniMax-M3"]
)
def test_a_packaged_model_with_engine_defaults_renders_the_flags_of_the_dynamo_cell(tmp_path, model, system):
    def flags(producer: str, phase: str) -> dict[str, str | None]:
        gpus = 4 if system == "gb200" else 8
        plan = build_collection_plan(
            backend="vllm",
            model_path=model,
            system=system,
            selected_ops={"attention_context", "attention_generation"},
            has_model_cases=False,
            options=_options(
                fpm_max_gpus=gpus, fpm_gpu_counts=[gpus], fpm_vllm_producer=producer, fpm_measure_power=False
            ),
            # No observers on 0.34.0, whose classes Dynamo's command would name.
            collector_config={"runtime_backend_version": "0.34.0", "aic_database_version": "0.34.0"},
        )
        cell_dir = tmp_path / f"{producer}-{phase}"
        _render(plan, _cell(plan, phase), cell_dir)
        read: dict[str, str | None] = {}
        for token in _command(cell_dir)[2 if producer == "aisim" else 3 :]:
            if token.startswith("--"):
                name, joined, value = token.partition("=")
                read[name] = value if joined else None
            else:
                read[name] = token
        return read

    for phase in ("prefill", "decode"):
        launcher_flags, worker_flags = flags("aisim", phase), flags("dynamo", phase)
        assert launcher_flags["--block-size"] == ("128" if "MiniMax" in model else "256")
        assert launcher_flags.pop("--benchmark-timing-source") == "host"
        worker_flags.pop("--dump-config-to")
        assert launcher_flags == worker_flags


def test_a_moe_cell_gets_dataset_text_by_default_and_the_launcher_reads_it(tmp_path):
    from .test_fpm_forward import _unknown_fp8_moe_config

    path = tmp_path / "moe.json"
    path.write_text(json.dumps(_unknown_fp8_moe_config()))
    plan = _plan(
        tmp_path,
        model_architecture="NewMoeDsaForCausalLM",
        model_config_path=str(path),
        options=_options(fpm_prefill_cudagraph_policy="runtime"),
    )
    assert plan.capability.is_moe and plan.options.vllm_producer == "aisim"
    assert plan.to_dict()["options"]["default_prefill_content"] == "sharegpt_chain"

    _render(plan, plan.cells[0], tmp_path / "cell")

    line = "export DYN_BENCH_PREFILL_CONTENT=sharegpt_chain"
    for name in ("collector-runtime-env.sh", "run.sh"):
        assert line in (tmp_path / "cell" / name).read_text().splitlines()
    # A dense plan keeps the seeded token ids and holds no default.
    assert "default_prefill_content" not in _plan(tmp_path).to_dict()["options"]


def test_the_other_files_of_the_cell_are_those_of_the_dynamo_render_but_for_the_gate_and_the_working_folder(tmp_path):
    plan = _plan(tmp_path, options=_options(fpm_timing_source="host"))
    cell = _cell(plan, "prefill")
    cell_dir = tmp_path / "aisim"
    artifacts = _render(plan, cell, cell_dir)
    dynamo_dir = tmp_path / "dynamo"
    dynamo_dir.mkdir()
    _render_cell(plan, cell, dynamo_dir, DEPLOYMENT, launcher_rewrite=False)

    def files(directory: Path) -> dict[str, str]:
        return {path.name: path.read_text() for path in sorted(directory.iterdir())}

    own, rendered = files(cell_dir), files(dynamo_dir)
    assert (
        set(own)
        == set(rendered)
        == {
            "run.sh",
            "fpm_env.sh",
            "k8s_deploy.yaml",
            "collector-runtime-env.sh",
            "generator-request.json",
        }
    )
    assert own["fpm_env.sh"] == rendered["fpm_env.sh"]
    assert own["generator-request.json"] == rendered["generator-request.json"]
    # run.sh differs in its one command line.
    changed = [
        (old, new)
        for old, new in zip(rendered["run.sh"].split("\n"), own["run.sh"].split("\n"), strict=True)
        if old != new
    ]
    assert len(changed) == 1 and changed[0][1].startswith(f"{COMMAND_LINE_START}{LAUNCHER} ")
    assert artifacts["run.sh"] == own["run.sh"]
    # The resource Pod names the given image and no folder of a Dynamo image.
    assert f"image: {FAKE_IMAGE}\n" in own["k8s_deploy.yaml"] and "workingDir" not in own["k8s_deploy.yaml"]
    assert own["k8s_deploy.yaml"] == "".join(
        line for line in rendered["k8s_deploy.yaml"].splitlines(keepends=True) if "workingDir" not in line
    )
    # The gate gets its mode without etcd and the clock for the preflight, after the lines of the Dynamo render.
    assert own["collector-runtime-env.sh"] == (
        rendered["collector-runtime-env.sh"]
        + "export AISIMULATE_VLLMBENCH_GATE=1\nexport AISIMULATE_VLLMBENCH_TIMING_SOURCE=host\n"
    )
    assert "FPM_POWER_WINDOW_REQUIRED" not in own["collector-runtime-env.sh"] + own["run.sh"]
    assert _command(cell_dir)[-2:] == ["--benchmark-timing-source", "host"]
    assert (vllm_fpm_builder._RUNTIME_ENV_FILENAME, vllm_fpm_builder._REMOTE_WORKDIR) == (
        runner.RUNTIME_ENV_FILENAME,
        runner.REMOTE_WORKDIR,
    )


def _dynamo_command(*flags: str) -> list[str]:
    return ["python3", "-m", "dynamo.vllm", "--benchmark-mode", "decode", *flags]


@pytest.mark.parametrize(
    ("tokens", "message"),
    [
        (["python3", "-m", "vllm.entrypoints.cli", "--benchmark-mode", "decode"], "the command starts with"),
        (
            _dynamo_command("--endpoint", "dyn://x"),
            "the engine command holds --endpoint, which this builder does not know",
        ),
        (_dynamo_command("--benchmark-power-window-s", "2.0"), "--benchmark-power-window-s: the launcher has no power"),
        (_dynamo_command("--scheduler-cls", "fpm_memory_scheduler.X"), "--scheduler-cls: the launcher sets vLLM's"),
        (_dynamo_command("--worker-cls", "fpm_memory_worker.X"), "--worker-cls: the launcher sets vLLM's worker"),
        (_dynamo_command("--benchmark-timing-source", "host"), "the clock of a cell comes from the plan"),
        (_dynamo_command("--enable-logging-iteration-details"), "switches vLLM's iteration details on and off"),
        (_dynamo_command("--max-num-seqs", "4", "--max-num-seqs=8"), "--max-num-seqs is given twice"),
        (_dynamo_command("--max-num-seqs"), "--max-num-seqs has no value"),
        (_dynamo_command("--no-async-scheduling=1"), "--no-async-scheduling takes no value"),
        (["python3", "-m", "dynamo.vllm", "--model", "m"], "the command has no --benchmark-mode"),
    ],
)
def test_what_the_builder_cannot_rewrite_refuses_the_cell(tokens, message):
    with pytest.raises(ValueError, match=f"^vLLM self-benchmark cell refused: .*{message}") as refusal:
        vllm_fpm_builder._launcher_command(tokens, "host")

    # A refusal that sends its reader to Dynamo's producer says what that producer needs; no other one does.
    text = str(refusal.value)
    assert text.endswith(f". {NEEDS_DYNAMO_IMAGE}") is (USE_DYNAMO in text)


def test_every_flag_refusal_that_names_dynamos_producer_says_what_it_needs():
    sent_to_dynamo = []
    for flag, row in vllm_fpm_builder._FLAGS.items():
        if row.refusal is None:
            continue
        text = str(vllm_fpm_builder._refused(f"{flag}: {row.refusal}"))
        assert text.endswith(f". {NEEDS_DYNAMO_IMAGE}") is (USE_DYNAMO in row.refusal), flag
        if USE_DYNAMO in row.refusal:
            sent_to_dynamo.append(flag)
    assert sent_to_dynamo == ["--benchmark-power-window-s", "--worker-cls", "--scheduler-cls"]
    assert config.DYNAMO_PRODUCER_NEEDS == NEEDS_DYNAMO_IMAGE
    # Only a scheduler observer is a subclass of a Dynamo class (runtime/fpm_memory_scheduler.py); a worker
    # observer subclasses vLLM's own worker (runtime/fpm_memory_worker.py).
    assert "Dynamo" not in vllm_fpm_builder._FLAGS["--worker-cls"].refusal
    assert "a subclass of Dynamo's scheduler" in vllm_fpm_builder._FLAGS["--scheduler-cls"].refusal
    worker_source = (RUNTIME / "fpm_memory_worker.py").read_text()
    assert "class FpmExecutionWorker(Worker):" in worker_source and "dynamo" not in worker_source.lower()
    assert "(InstrumentedScheduler):" in (RUNTIME / "fpm_memory_scheduler.py").read_text()


def test_the_help_of_the_producer_option_says_what_dynamos_producer_needs():
    # Without white space: the help formatter may break a line inside an option name.
    text = "".join(cli._parser().format_help().split())
    # The last mention of the option is its own paragraph; the first one is the usage line.
    start = text.rindex("--fpm-vllm-producer{aisim,dynamo}")
    paragraph = text[start : text.index("--fpm-timing-source{", start)]

    needle = "dynamo starts Dynamo's vLLM worker, needs a Dynamo vLLM runtime image whose worker has --benchmark-mode"
    assert "".join(needle.split()) in paragraph


def test_the_builder_keeps_joined_values_and_drops_the_config_dump():
    command = vllm_fpm_builder._launcher_command(
        _dynamo_command("--max-model-len=-1", "--dump-config-to=/results/resolved-config-node0.json", "--model", "m"),
        "auto",
    )

    assert command == [
        *vllm_fpm_builder.LAUNCHER_COMMAND,
        *("--benchmark-mode", "decode", "--max-model-len=-1", "--model", "m", "--benchmark-timing-source", "auto"),
    ]
    with pytest.raises(ValueError, match="the plan names the clock 'gpu'"):
        vllm_fpm_builder._launcher_command(_dynamo_command(), "gpu")


def test_a_cell_without_an_image_is_refused_before_it_is_rendered(tmp_path):
    plan = _plan(tmp_path)
    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()

    with pytest.raises(ValueError, match="K8sConfig.k8s_image must name the vLLM image of the cell") as refusal:
        _render_cell(plan, _cell(plan, "decode"), cell_dir, {"K8sConfig": {}})

    assert USE_DYNAMO in str(refusal.value)
    assert str(refusal.value).endswith(f". {NEEDS_DYNAMO_IMAGE}")
    assert list(cell_dir.iterdir()) == []
    # On Slurm the image is the one of the transport.
    slurm_plan = _plan(tmp_path, options=_options(fpm_executor="slurm", fpm_slurm_container_image="example/vllm:test"))
    _render_cell(slurm_plan, _cell(slurm_plan, "decode"), cell_dir, {"K8sConfig": {}})
    assert _command(cell_dir)[:2] == LAUNCHER.split()


def test_a_cell_of_several_nodes_is_refused_when_it_is_rendered(tmp_path):
    plan = _plan(tmp_path)
    cell = _cell(plan, "decode")
    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()

    def two_nodes(*arguments, **keywords):
        artifacts = _render_cell(*arguments, **keywords, launcher_rewrite=False)
        env = cell_dir / "fpm_env.sh"
        env.write_text(env.read_text().replace("export FPM_NODE_COUNT=1", "export FPM_NODE_COUNT=2"))
        return artifacts

    with pytest.raises(ValueError, match="the launcher runs on one node, and fpm_env.sh exports 2") as refusal:
        vllm_fpm_builder.render_cell(plan, cell, cell_dir, DEPLOYMENT, render_dynamo_cell=two_nodes)

    assert USE_DYNAMO in str(refusal.value)
    assert str(refusal.value).endswith(f". {NEEDS_DYNAMO_IMAGE}")
    # The refused cell keeps the files of the Dynamo render; nothing of the launcher was written.
    assert _command(cell_dir)[:3] == ["python3", "-m", "dynamo.vllm"]
    assert "AISIMULATE_VLLMBENCH_GATE" not in (cell_dir / "collector-runtime-env.sh").read_text()


def _images(manifest: str) -> list[str]:
    return [
        container["image"]
        for document in yaml.safe_load_all(manifest)
        if document and document.get("kind") == "Pod"
        for container in document["spec"]["containers"]
    ]


@pytest.mark.parametrize("overrides", [{"K8sConfig": {}}, DEPLOYMENT], ids=["no-k8s-image", "k8s-image"])
def test_a_slurm_cell_archives_the_image_of_the_transport(tmp_path, overrides):
    transport = {"fpm_executor": "slurm", "fpm_slurm_container_image": "example/vllm:slurm"}
    plan = _plan(tmp_path, options=_options(**transport))
    cell = _cell(plan, "decode")
    cell_dir, rendered_dir = tmp_path / "aisim", tmp_path / "rendered"
    rendered_dir.mkdir()

    artifacts = _render(plan, cell, cell_dir, overrides)
    _render_cell(plan, cell, rendered_dir, overrides, launcher_rewrite=False)

    # The manifest of a Slurm cell is not applied. It is archived with the launch, so it names the image the
    # cell runs in, and not the Generator's default (a Dynamo vLLM image) or an image that Slurm does not use.
    manifest = (cell_dir / "k8s_deploy.yaml").read_text()
    rendered = (rendered_dir / "k8s_deploy.yaml").read_text()
    assert _images(manifest) == ["example/vllm:slurm"]
    assert _images(rendered) == [overrides["K8sConfig"].get("k8s_image", "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.3.0")]
    assert artifacts["k8s_deploy.yaml"] == manifest
    # Every other line is the one of the Dynamo render, without its working folder.
    kept = [line for line in rendered.splitlines() if "workingDir" not in line]
    changed = [new for old, new in zip(kept, manifest.splitlines(), strict=True) if old != new]
    assert changed == ["  - image: example/vllm:slurm"]

    # A cell of Dynamo's worker on the same transport keeps the manifest the Generator rendered.
    dynamo = _plan(tmp_path, options=_options(fpm_vllm_producer="dynamo", **transport))
    dynamo_dir = tmp_path / "dynamo"
    _render(dynamo, _cell(dynamo, "decode"), dynamo_dir, overrides)
    assert _images((dynamo_dir / "k8s_deploy.yaml").read_text()) == _images(rendered)


def test_the_image_of_a_manifest_is_rewritten_only_where_the_pod_has_one():
    manifest = "spec:\n  containers:\n  - image: a/b:1\n    name: fpm-resource\n"

    assert vllm_fpm_builder._with_image(manifest, "c/d:2") == manifest.replace("a/b:1", "c/d:2")
    # A name that YAML would not read back as it is, such as a path with a space, is quoted.
    path = "/images/vllm 0.35 #1.sqsh"
    assert _images("kind: Pod\n" + vllm_fpm_builder._with_image(manifest, path)) == [path]
    # A container that a deployment input added: the manifest is not applied on Slurm, so it stays as rendered.
    two = manifest + "  - image: e/f:3\n    name: sidecar\n"
    assert vllm_fpm_builder._with_image(two, "c/d:2") == two


def test_a_plan_without_a_clock_is_not_rendered(tmp_path):
    plan = _plan(tmp_path)
    unresolved = dataclasses.replace(plan, options=dataclasses.replace(plan.options, timing_source=None))

    with pytest.raises(ValueError, match="the plan names no clock"):
        vllm_fpm_builder.render_cell(
            unresolved, _cell(plan, "decode"), tmp_path, DEPLOYMENT, render_dynamo_cell=pytest.fail
        )


def test_a_dynamo_cell_is_rendered_as_before(tmp_path, monkeypatch):
    plan = _dynamo_plan(tmp_path)
    monkeypatch.setattr(vllm_fpm_builder, "render_cell", lambda *_a, **_k: pytest.fail("a Dynamo cell was rewritten"))
    cell_dir = tmp_path / "cell"
    cell_dir.mkdir()

    # No image is needed: the Generator's default is the image of Dynamo's worker.
    _render_cell(plan, _cell(plan, "prefill"), cell_dir, {"K8sConfig": {}})

    command = _command(cell_dir)
    assert command[:3] == ["python3", "-m", "dynamo.vllm"]
    assert command[command.index("--benchmark-power-window-s") + 1] == "2.0"
    assert "--dump-config-to" in command and "--benchmark-timing-source" not in command
    assert "workingDir: /workspace/examples/backends/vllm" in (cell_dir / "k8s_deploy.yaml").read_text()
    assert "AISIMULATE_VLLMBENCH_GATE" not in (cell_dir / "collector-runtime-env.sh").read_text()


# ---------------------------------------------------------------------------------------------------------------
# Staging, the attempt and the checkpoint record
# ---------------------------------------------------------------------------------------------------------------


def _run_cells(monkeypatch, root: Path, plan):
    """Run every cell of ``plan`` on an in-process FAKE cluster; return what each cell staged and the checkpoint."""
    seen = SimpleNamespace(staged={}, attempts={}, summary_backends=[])

    def render_cell(_plan, _cell, cell_dir, _overrides, **_kwargs):
        (cell_dir / "k8s_deploy.yaml").write_text("apiVersion: v1\nkind: Pod\nmetadata:\n  name: cell\n")
        for name in ("run.sh", "collector-runtime-env.sh"):
            (cell_dir / name).write_text("#!/bin/sh\n")
        (cell_dir / "fpm_env.sh").write_text("export FPM_WAIT_TIMEOUT_SECONDS=20000\n")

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
            assert timeout_seconds is None

        def collect(self, _pods, *, require_benchmark=True):
            pass

        def cleanup(self):
            pass

    def summary(_cell, _raw_root, **keywords):
        seen.summary_backends.append(keywords["backend"])
        return {"measured_point_count": 3, "measured_new_token_axis_count": 2}

    monkeypatch.setattr(runner, "_render_cell", render_cell)
    monkeypatch.setattr(runner, "KubernetesCellRunner", FakeResource)
    monkeypatch.setattr(slurm, "SlurmCellRunner", FakeResource)
    monkeypatch.setattr(runner, "_runtime_collection_summary", summary)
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
    return seen, json.loads((root / "checkpoints" / "fpm_forward.json").read_text())["cells"]


def test_the_pattern_finds_every_module_of_the_launcher():
    assert {"vllmbench_launcher.py", "vllmbench_preflight.py", "vllmbench_scheduler.py"} <= set(VLLMBENCH_FILES)
    assert len(VLLMBENCH_FILES) >= 11


@pytest.mark.parametrize("executor", ["kubernetes", "slurm"])
@pytest.mark.parametrize("version", ["0.35.0", "0.33.0"])
def test_an_aisim_cell_stages_the_launcher_in_the_place_of_the_dynamo_preflight(
    tmp_path, monkeypatch, executor, version
):
    transport = {"fpm_executor": "slurm", "fpm_slurm_container_image": "example/vllm:test"}
    plan = _plan(
        tmp_path,
        options=_options(**(transport if executor == "slurm" else {})),
        collector_config={"runtime_backend_version": version, "aic_database_version": version},
    )

    seen, records = _run_cells(monkeypatch, tmp_path, plan)

    # The gate runs a CPU observation on every Slurm cell and loads this one file for it. No other observer file
    # is staged, also on a release that Dynamo's worker has execution observers for.
    slurm_observer = ["fpm_memory_observer.py"] if executor == "slurm" else []
    assert seen.staged == {
        cell.cell_id: [*STAGED_FOR_EVERY_CELL, *slurm_observer, *VLLMBENCH_FILES] for cell in plan.cells
    }
    assert not any("preflight.py" in names for names in seen.staged.values())
    for cell in plan.cells:
        keywords = dict(seen.attempts[cell.cell_id])
        assert len(keywords.pop("attempt_id")) == 32
        # The pod records the installed vllm distribution, as for a Dynamo cell.
        assert keywords == {
            "cell_id": cell.cell_id,
            "plan_sha256": plan.sha256,
            "expected_backend_version": version,
            "runtime_backend_version": version,
        }
        assert records[cell.cell_id]["status"] == "passed"
        assert records[cell.cell_id]["point_source"] == "aisim_vllm_self_benchmark"
    assert seen.summary_backends == ["vllm"] * len(plan.cells)


def test_a_dynamo_cell_stages_what_it_staged_and_records_its_point_source(tmp_path, monkeypatch):
    # On a release that the observers are not audited for, which stages none of them.
    plan = _plan(
        tmp_path,
        options=_options(fpm_vllm_producer="dynamo"),
        collector_config={"runtime_backend_version": "0.34.0", "aic_database_version": "0.34.0"},
    )

    seen, records = _run_cells(monkeypatch, tmp_path, plan)

    assert seen.staged == {cell.cell_id: [*STAGED_FOR_EVERY_CELL, "preflight.py"] for cell in plan.cells}
    assert {record["point_source"] for record in records.values()} == {"dynamo_native_self_benchmark"}


# ---------------------------------------------------------------------------------------------------------------
# A whole campaign of the default producer: the real cell builder, the files a pod leaves, publication, resume
# ---------------------------------------------------------------------------------------------------------------

# The FAKE points of a pod, by phase: (requests, new tokens, KV tokens read).
_CAMPAIGN_POINTS = {"prefill": [(4, 256, 0)], "decode": [(4, 0, 128), (4, 0, 256)]}


def _launcher_rank_file(cell, *, version: str, timing_source: str) -> dict:
    """The rank file a complete FAKE run of the launcher leaves for a cell of one data-parallel rank.

    Typed in, never written by an engine: the envelope of the reader's own tests (test_fpm_forward.py), with the
    measurement records and what AISim's producer writes differently (test_fpm_vllmbench_host.py). Every point
    holds a host wall time of 10 ms times its number and a GPU time of half of it.
    """
    # That module needs pyarrow, which this one asks for in the tests that publish only.
    from .test_fpm_vllmbench_host import _add_records, _as_vllmbench

    phase = cell.workload_kind
    prefill = phase == "prefill"
    rows, groups = [], []
    for benchmark_id, (batch, new_tokens, kv_tokens) in enumerate(_CAMPAIGN_POINTS[phase], start=1):
        point = {
            "point_type": phase,
            "benchmark_id": benchmark_id,
            "total_prefill_tokens": new_tokens,
            "total_kv_read_tokens": kv_tokens,
            "batch_size": batch,
            "expected_cudagraph_mode": "PIECEWISE" if prefill else "FULL",
            "expected_capture_size": new_tokens or batch,
            "padding_tokens": 0,
            "sample_reasons": ["post_capture"] if prefill else ["capture", "kvwarm_real_kv"],
        }
        fpm = {
            "counter_id": benchmark_id,
            "dp_rank": 0,
            "wall_time": 0.01 * benchmark_id,
            "scheduled_requests": {
                "num_prefill_requests": batch if prefill else 0,
                "sum_prefill_tokens": new_tokens,
                "sum_prefill_kv_tokens": kv_tokens if prefill else 0,
                "num_decode_requests": 0 if prefill else batch,
                "sum_decode_kv_tokens": 0 if prefill else kv_tokens,
            },
        }
        rows.append({"point": point, "fpms": [fpm]})
        groups.append(
            {
                "benchmark_id": benchmark_id,
                "point": point,
                "expected_dp_ranks": [0],
                "complete": True,
                "wall_time": fpm["wall_time"],
                "rank_results": [{"dp_rank": 0, "fpms": [fpm]}],
            }
        )
    measured = sum(group["wall_time"] for group in groups)
    payload = {
        "schema_version": 2,
        "artifact_type": "rank",
        "status": "complete",
        "valid": True,
        "usable": True,
        "timing_valid": True,
        "stop_reason": None,
        "error": None,
        "run_id": f"fake-run-{phase}",
        "grid_digest": f"fake-grid-{phase}",
        "config": {"mode": phase},
        "coverage": {"expected_points": len(rows), "completed_points": len(rows), "skipped_points": 0},
        "dp": {"rank": 0, "size": 1},
        "results": rows,
        "iteration_groups": groups,
        "skipped_points": [],
        "missing_phases": [],
        "timing": {"benchmark_elapsed_seconds": measured + 1.0, "measured_iteration_seconds": measured},
    }
    if not prefill:
        payload["kvwarm"] = {"enabled": True, "warm_eligible": True, "skip_reason": None}
    _add_records(payload)
    _as_vllmbench(payload, requested=timing_source)
    payload["producer"].update(vllm_version=version, tested_versions=[version], vllm_version_tested=True)
    payload["engine"]["versions"]["vllm"] = version
    return payload


def _fake_cluster(plan, *, timing_source: str | None = None):
    """A cluster double for ``plan``: one pod per cell, which leaves the files of a complete FAKE launcher run.

    Unlike ``_run_cells`` it replaces neither the render nor the validation: a cell is rendered by the real
    builder and its files are read by the real reader. The launcher of a pod runs with the clock of
    ``timing_source``, the clock of the plan unless given. Returns the class and the list of the pods it made.
    """
    cells = {cell.cell_id: cell for cell in plan.cells}
    created = []

    class FakeCluster:
        def __init__(self, _manifest, cell_dir, **_slurm_settings):
            self.cell = cells[cell_dir.name]
            self.pod = cell_dir / "raw" / "pod-0"
            self.staged: list[str] = []
            created.append(self)

        def apply(self):
            pass

        def cleanup(self):
            pass

        def wait_ready(self, _expected_nodes):
            return ["pod-0"]

        def stage(self, _pods, files):
            self.staged = [path.name for path in files]

        def prepare_attempt(self, _pods, **keywords):
            # What the provenance program writes in a pod whose installed vLLM is the one the plan names.
            self.pod.mkdir(parents=True, exist_ok=True)
            provenance = {
                "schema_name": "aic_fpm_collector_provenance",
                "schema_version": 1,
                "cell_id": keywords["cell_id"],
                "plan_sha256": keywords["plan_sha256"],
                "attempt_id": keywords["attempt_id"],
                "backend_version": keywords["expected_backend_version"],
                "runtime": {"backend": "vllm", "backend_version": keywords["runtime_backend_version"]},
            }
            (self.pod / "collector-provenance.json").write_text(json.dumps(provenance))

        def execute(self, _pods, *, timeout_seconds=None):
            payload = _launcher_rank_file(
                self.cell,
                version=plan.runtime_backend_version,
                timing_source=timing_source or plan.options.timing_source,
            )
            (self.pod / "benchmark.json").write_text(json.dumps(payload))

        def collect(self, _pods, *, require_benchmark=True):
            pass

    return FakeCluster, created


def _campaign(tmp_path: Path) -> dict:
    return {
        "generator_overrides": DEPLOYMENT,
        "checkpoint_dir": str(tmp_path / "checkpoints"),
        "artifact_root": str(tmp_path / "artifacts"),
        "retry_failed": False,
        "database_root": str(tmp_path / "systems"),
    }


def test_a_campaign_of_the_default_producer_renders_with_the_real_builder_publishes_and_resumes(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    # A command that names no producer and no clock, with the image a stock vLLM cell needs.
    plan = _plan(tmp_path, generator_overrides=DEPLOYMENT)
    assert (plan.options.vllm_producer, plan.options.timing_source) == ("aisim", "cuda-event")
    prefill, decode = plan.cells
    cluster, pods = _fake_cluster(plan)
    monkeypatch.setattr(runner, "KubernetesCellRunner", cluster)
    campaign = _campaign(tmp_path)

    assert runner.run_collection(plan, resume=False, **campaign) == []

    # Each cell went through the branch of _render_cell to vllm_fpm_builder.py and staged the launcher.
    root = tmp_path / "artifacts" / plan.sha256[:16]
    assert [pod.cell for pod in pods] == [prefill, decode]
    for pod in pods:
        cell_dir = root / "cells" / pod.cell.cell_id
        command = _command(cell_dir)
        assert command[:2] == LAUNCHER.split()
        assert command[-2:] == ["--benchmark-timing-source", "cuda-event"]
        assert command[command.index("--benchmark-mode") + 1] == pod.cell.workload_kind
        assert pod.staged == [*STAGED_FOR_EVERY_CELL, *VLLMBENCH_FILES]
        assert f"image: {FAKE_IMAGE}\n" in (cell_dir / "k8s_deploy.yaml").read_text()
        assert "export AISIMULATE_VLLMBENCH_GATE=1\n" in (cell_dir / "collector-runtime-env.sh").read_text()
    # The files of both pods were read as files of AISim's producer and published on the GPU clock.
    checkpoint_path = tmp_path / "checkpoints" / "fpm_forward.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    for cell in plan.cells:
        record = checkpoint["cells"][cell.cell_id]
        points = _CAMPAIGN_POINTS[cell.workload_kind]
        assert (record["status"], record["point_source"]) == ("passed", "aisim_vllm_self_benchmark")
        assert record["measured_point_count"] == len(points)
        assert record["producer_vllm_version_tested"] is True
        # The measured GPU time of the run: half of the wall time of every point.
        assert record["measured_gpu_iteration_seconds"] == pytest.approx(0.5 * record["measured_iteration_seconds"])
    assert checkpoint["database"]["status"] == "passed"
    table = tmp_path / "systems" / SYSTEM / "vllm" / "0.35.0"
    metadata = json.loads((table / "fpm_forward_perf.metadata.json").read_text())
    assert (metadata["backend"], metadata["backend_version"], metadata["schema_version"]) == ("vllm", "0.35.0", 7)
    assert (metadata["measurement_policy"], metadata["timing_scope"]) == (
        "vllm_selfbench_ar_model_step_cuda_v1",
        "model_step_cuda",
    )
    assert metadata["source_plan_sha256"] == [plan.sha256]
    rows = pq.read_table(table / "fpm_forward_perf.parquet").to_pylist()
    assert metadata["row_count"] == len(rows) == 3
    latency = {(row["workload_kind"], row["total_kv_read_tokens"]): row["latency_ms"] for row in rows}
    # gpu_time x 1000 of every point, not its wall time.
    assert latency == pytest.approx({("prefill", 0): 5.0, ("decode", 128): 5.0, ("decode", 256): 10.0})
    assert {row["cell_id"] for row in rows} == {prefill.cell_id, decode.cell_id}
    assert {row["runtime_backend_version"] for row in rows} == {"0.35.0"}

    # A resume reads the files of both cells again, with no cluster work: it recovers the attempt whose record
    # says it was interrupted and refreshes the record of the passed one.
    attempt_id = checkpoint["cells"][decode.cell_id]["attempt_id"]
    checkpoint["cells"][decode.cell_id] = {"status": "interrupted", "attempt_id": attempt_id}
    del checkpoint["cells"][prefill.cell_id]["measured_point_count"]
    del checkpoint["database"]
    checkpoint_path.write_text(json.dumps(checkpoint))
    monkeypatch.setattr(runner, "_render_cell", lambda *_a, **_k: pytest.fail("a resume ran a cell again"))
    sealed = (table / "fpm_forward_perf.parquet").read_bytes()

    assert runner.run_collection(plan, resume=True, **campaign) == []

    resumed = json.loads(checkpoint_path.read_text())
    assert len(pods) == 2
    assert resumed["cells"][decode.cell_id]["status"] == "passed"
    assert resumed["cells"][decode.cell_id]["artifact_recovery"]["original_status"] == "interrupted"
    assert resumed["cells"][prefill.cell_id]["measured_point_count"] == 1
    assert resumed["database"]["status"] == "passed"
    assert (table / "fpm_forward_perf.parquet").read_bytes() == sealed


def test_a_campaign_whose_pods_ran_on_another_clock_than_the_plan_fails_its_cells_and_publishes_nothing(
    tmp_path, monkeypatch
):
    # The plan freezes cuda-event. A pod whose launcher ran with auto (an image variable, a command that is not
    # the rendered one) leaves complete, GPU-timed files that were not collected from this plan.
    pytest.importorskip("pyarrow")
    plan = _plan(tmp_path, generator_overrides=DEPLOYMENT)
    cluster, pods = _fake_cluster(plan, timing_source="auto")
    monkeypatch.setattr(runner, "KubernetesCellRunner", cluster)

    errors = runner.run_collection(plan, resume=False, **_campaign(tmp_path))

    assert len(pods) == 2
    checkpoint = json.loads((tmp_path / "checkpoints" / "fpm_forward.json").read_text())
    for cell in plan.cells:
        record = checkpoint["cells"][cell.cell_id]
        assert record["status"] == "failed"
        assert record["error"] == (
            f"{cell.cell_id} does not match the clock of its plan: its rank files were collected with the timing "
            "source 'auto', and the plan freezes 'cuda-event' (--fpm-timing-source); collect the cell again from "
            "the plan"
        )
    assert {error["classification"] for error in errors} >= {"campaign_cell_failed"}
    assert not list((tmp_path / "systems").rglob("fpm_forward_perf.parquet"))


def test_a_campaign_whose_publication_is_refused_publishes_its_cells_into_another_tree_on_resume(tmp_path, monkeypatch):
    # What the refusal says of its two ways out: a resume with another tree publishes the collected cells, and
    # another data label is another plan.
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    # The tree holds both cells on the host clock. The default plan collects them GPU-timed.
    systems = tmp_path / "systems"
    host = _plan(tmp_path, options=_options(fpm_timing_source="host"))
    published = [_row(cell.cell_id, backend_version="0.35.0", workload_kind=cell.workload_kind) for cell in host.cells]
    parquet, metadata, _skipped = database.write_formal_database(host, published, systems_root=systems)
    sealed = parquet.read_bytes(), metadata.read_bytes()
    plan = _plan(tmp_path, generator_overrides=DEPLOYMENT)
    assert [cell.cell_id for cell in plan.cells] == [cell.cell_id for cell in host.cells]
    cluster, pods = _fake_cluster(plan)
    monkeypatch.setattr(runner, "KubernetesCellRunner", cluster)
    campaign = _campaign(tmp_path)

    (error,) = runner.run_collection(plan, resume=False, **campaign)

    assert error["classification"] == "formal_database_failed"
    assert error["error_message"].startswith("cannot mix GPU-timed and host-clock FPM rows in one database")
    assert "--resume with --fpm-database-root publishes the collected cells as they are" in error["error_message"]
    assert "--fpm-backend-version makes a new plan, which collects every cell again" in error["error_message"]
    checkpoint_path = tmp_path / "checkpoints" / "fpm_forward.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    assert checkpoint["database"]["status"] == "failed"
    attempts = {cell.cell_id: checkpoint["cells"][cell.cell_id]["attempt_id"] for cell in plan.cells}
    assert len(pods) == 2

    # Another tree, with a resume: no cell runs again, and the rows are those of the collected attempts.
    other = tmp_path / "other"
    assert runner.run_collection(plan, resume=True, **{**campaign, "database_root": str(other)}) == []

    assert len(pods) == 2
    assert json.loads(checkpoint_path.read_text())["database"]["status"] == "passed"
    rows = pq.read_table(other / SYSTEM / "vllm" / "0.35.0" / "fpm_forward_perf.parquet").to_pylist()
    assert {row["cell_id"]: row["collector_attempt_id"] for row in rows} == attempts
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed

    # Another data label: the same cells under another plan, which the checkpoint of the collected cells is not
    # a checkpoint of.
    relabeled = _plan(
        tmp_path,
        generator_overrides=DEPLOYMENT,
        collector_config={"runtime_backend_version": "0.35.0", "aic_database_version": "0.35.0-other"},
    )
    assert relabeled.sha256 != plan.sha256
    assert [cell.cell_id for cell in relabeled.cells] == [cell.cell_id for cell in plan.cells]
    with pytest.raises(ValueError, match="^FPM checkpoint does not match the current frozen plan"):
        runner.run_collection(relabeled, resume=True, **campaign)
    assert len(pods) == 2


# ---------------------------------------------------------------------------------------------------------------
# Saved plans and resume
# ---------------------------------------------------------------------------------------------------------------


def test_a_saved_aisim_plan_verifies_and_reloads_exactly(tmp_path):
    plan = _plan(tmp_path, options=_options(fpm_timing_source="host"))
    saved = json.loads(json.dumps(plan.to_dict()))

    validate_saved_plan(saved)
    identity = saved_plan_identity(saved)
    assert (identity.sha256, identity.cells) == (plan.sha256, plan.cells)
    # The identity carries the clock the plan freezes, which publication holds the rank files against.
    assert identity.options.timing_source == "host"
    # The identity that finalization reads keeps a few options; its cells still say who produces them.
    assert not hasattr(identity.options, "vllm_producer") and aisim_vllm_plan(identity)
    assert [cell_from_dict(cell) for cell in saved["cells"]] == list(plan.cells)

    campaign = tmp_path / "campaign"
    campaign.mkdir()
    (campaign / "collection-plan.json").write_text(json.dumps(saved))
    reloaded = load_repeatability_source(campaign)
    assert reloaded.to_dict() == saved
    assert (reloaded.options.vllm_producer, reloaded.options.timing_source) == ("aisim", "host")
    assert aisim_vllm_plan(reloaded)


def test_a_plan_that_was_saved_without_the_new_keys_is_a_dynamo_plan(tmp_path):
    saved = json.loads(json.dumps(_dynamo_plan(tmp_path).to_dict()))
    assert "vllm_producer" not in json.dumps(saved) and "timing_source" not in json.dumps(saved)

    validate_saved_plan(saved)
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    (campaign / "collection-plan.json").write_text(json.dumps(saved))
    reloaded = load_repeatability_source(campaign)

    assert (reloaded.options.vllm_producer, reloaded.options.timing_source) == ("dynamo", None)
    assert not aisim_vllm_plan(reloaded) and not aisim_vllm_plan(saved_plan_identity(saved))
    assert saved_plan_identity(saved).options.timing_source is None
    assert {cell.point_source for cell in reloaded.cells} == {POINT_SOURCE_DYNAMO}
    assert reloaded.to_dict() == saved


def test_a_saved_cell_must_name_a_point_source_the_reader_knows(tmp_path):
    saved = _plan(tmp_path).to_dict()["cells"][0]

    with pytest.raises(ValueError, match="FPM cell point_source must be one of"):
        cell_from_dict({**saved, "point_source": "another_self_benchmark"})
    with pytest.raises(ValueError, match="invalid saved FPM cell: 'point_source'"):
        cell_from_dict({key: value for key, value in saved.items() if key != "point_source"})
    # A cell whose saved source is not the source of its id is not the cell that was planned.
    swapped = saved_plan = _plan(tmp_path).to_dict()
    swapped["cells"][0]["point_source"] = "dynamo_native_self_benchmark"
    with pytest.raises(ValueError, match="saved collection plan SHA-256 does not match"):
        validate_saved_plan(saved_plan)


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


@pytest.mark.parametrize("smoke", [False, True])
def test_a_resumed_campaign_keeps_its_producer(tmp_path, smoke):
    legacy = _archive(tmp_path / "legacy", _dynamo_plan(tmp_path), smoke=smoke)
    aisim = _archive(tmp_path / "aisim", _plan(tmp_path), smoke=smoke)

    # A campaign that was planned before the option existed, or for Dynamo's worker since, resumes with it.
    assert resolve_vllm_producer(None, resume=True, smoke=smoke, **legacy) == "dynamo"
    assert resolve_vllm_producer(None, resume=True, smoke=smoke, **aisim) == "aisim"
    # The option wins, and a command that does not resume plans a new campaign.
    assert resolve_vllm_producer("aisim", resume=True, smoke=smoke, **legacy) == "aisim"
    assert resolve_vllm_producer(None, resume=False, smoke=smoke, **legacy) == "aisim"
    # The other kind of campaign of the same folders was never started.
    assert resolve_vllm_producer(None, resume=True, smoke=not smoke, **legacy) == "aisim"


def test_resume_without_a_readable_archived_plan_plans_the_default(tmp_path, caplog):
    locations = _archive(tmp_path, _dynamo_plan(tmp_path))
    checkpoint = Path(locations["checkpoint_dir"]) / "fpm_forward.json"
    plan_path = next(Path(locations["artifact_root"]).glob("*/collection-plan.json"))
    caplog.set_level("WARNING", logger="collector.fpm_forward.config")

    # No campaign to resume: the default, and nothing to say.
    assert resolve_vllm_producer(None, resume=True) == "aisim"
    assert resolve_vllm_producer(None, resume=True, checkpoint_dir=str(tmp_path / "none"), artifact_root="x") == "aisim"
    assert caplog.messages == []
    # The plan of the checkpoint is read, and a command that names the producer needs none: nothing to say.
    assert resolve_vllm_producer(None, resume=True, **locations) == "dynamo"
    assert resolve_vllm_producer("dynamo", resume=True, checkpoint_dir=locations["checkpoint_dir"]) == "dynamo"
    assert caplog.messages == []

    # A plan that no longer verifies does not answer; the runner then refuses the checkpoint of another plan.
    # The default is planned, and a warning says that the producer of the campaign is not known.
    def unknown_producer() -> None:
        caplog.clear()
        assert resolve_vllm_producer(None, resume=True, **locations) == "aisim"
        (message,) = caplog.messages
        assert message == (
            f"--resume: the plan archived for the checkpoint {checkpoint} cannot be read under the artifact root "
            f"{locations['artifact_root']}, or does not verify, so the vLLM producer of its campaign is unknown. "
            "Planning for the default producer 'aisim'; give --fpm-vllm-producer to name the producer of the "
            "campaign."
        )

    tampered = json.loads(plan_path.read_text())
    tampered["system"] = "b200_sxm"
    plan_path.write_text(json.dumps(tampered))
    unknown_producer()
    plan_path.unlink()
    unknown_producer()
    checkpoint.write_text("{")
    unknown_producer()


def test_resuming_an_existing_dynamo_campaign_plans_the_plan_of_its_checkpoint(tmp_path):
    # The campaign was planned for Dynamo's worker with a command that named no producer, as before the option.
    existing = _dynamo_plan(tmp_path)
    locations = _archive(tmp_path, existing)
    arguments = {
        "backend": "vllm",
        "fpm_max_gpus": 2,
        "fpm_gpu_counts": [2],
        "fpm_artifact_root": locations["artifact_root"],
        "checkpoint_dir": locations["checkpoint_dir"],
    }

    resumed = _plan(tmp_path, options=FPMCollectionOptions.from_args(argparse.Namespace(resume=True, **arguments)))
    fresh = _plan(tmp_path, options=FPMCollectionOptions.from_args(argparse.Namespace(resume=False, **arguments)))

    assert resumed.sha256 == existing.sha256 and resumed.to_dict() == existing.to_dict()
    checkpoint = Path(locations["checkpoint_dir"]) / "fpm_forward.json"
    assert runner._load_checkpoint(checkpoint, resumed, True)["plan_sha256"] == existing.sha256
    # Without --resume the same command plans a new campaign of the launcher, which this checkpoint is not for.
    # The refusal names the producer of the plan and the option that names the other one.
    assert fresh.options.vllm_producer == "aisim"
    with pytest.raises(ValueError) as refusal:
        runner._load_checkpoint(checkpoint, fresh, True)
    assert str(refusal.value) == (
        "FPM checkpoint does not match the current frozen plan: the plan was built for the vLLM producer 'aisim'; "
        "when the campaign of the checkpoint was collected by the other producer, resume it with "
        "--fpm-vllm-producer"
    )
    # A plan of Dynamo's worker, of another backend, or a stand-in is refused with the words it had.
    for other in (resumed, SimpleNamespace(backend="sglang", options=fresh.options), SimpleNamespace(sha256="x")):
        assert runner._other_producer_hint(other) == ""
    stale = Path(locations["checkpoint_dir"]) / "stale.json"
    stale.write_text(json.dumps({"schema": runner.CHECKPOINT_SCHEMA, "plan_sha256": "0" * 64, "cells": {}}))
    with pytest.raises(ValueError, match="^FPM checkpoint does not match the current frozen plan$"):
        runner._load_checkpoint(stale, resumed, True)


# ---------------------------------------------------------------------------------------------------------------
# What the readers do with a launcher cell
# ---------------------------------------------------------------------------------------------------------------


def _saved_launch(tmp_path: Path, plan, phase: str = "decode") -> Path:
    """A cell of ``plan`` rendered into a campaign folder, as the runner archives it."""
    campaign = tmp_path / "campaign"
    cell = _cell(plan, phase)
    cell_dir = campaign / "cells" / cell.cell_id
    cell_dir.mkdir(parents=True)
    (campaign / "generator-overrides.json").write_text(json.dumps(DEPLOYMENT))
    _render_cell(plan, cell, cell_dir, DEPLOYMENT)
    return cell_dir


def test_the_launch_reader_reads_the_command_of_the_producer_the_plan_names(tmp_path):
    overrides = {"generator_overrides": DEPLOYMENT}
    aisim = _plan(tmp_path, **overrides)
    dynamo = _plan(tmp_path, options=_options(fpm_vllm_producer="dynamo"), **overrides)
    cell_dir = _saved_launch(tmp_path / "aisim", aisim)
    worker_dir = _saved_launch(tmp_path / "dynamo", dynamo)

    assert tuple(vllm_fpm_builder.LAUNCHER_COMMAND) == _AISIM_LAUNCHER_COMMAND
    flags = _effective_launch(aisim, cell_dir)
    assert flags["--model"] == MODEL and flags["--benchmark-timing-source"] == "cuda-event"
    assert flags["--no-enable-prefix-caching"] is True and "--dump-config-to" not in flags
    assert _effective_launch(dynamo, worker_dir)["--dump-config-to"] == "/results/resolved-config-node0.json"
    # A plan does not read the launch of the other producer as its own.
    for plan, directory in ((aisim, worker_dir), (dynamo, cell_dir)):
        with pytest.raises(ValueError, match="frozen launch uses an unsupported engine command"):
            _effective_launch(
                dataclasses.replace(plan, generator_config_sha256=plan.generator_config_sha256), directory
            )


@pytest.mark.parametrize(
    ("group", "full"),
    [
        ({"manager": "FullAttentionManager", "manager_params": {}, "sliding_window_reach": 0}, True),
        ({"manager": "RSWAManager", "manager_params": {"rswa_window": 512}, "sliding_window_reach": 0}, False),
        ({"manager": "SinkFullAttentionManager", "manager_params": {"sink_len": 64}, "sliding_window_reach": 0}, False),
        ({"manager": "SlidingWindowManager", "manager_params": {}, "sliding_window_reach": 4096}, False),
        ({"manager": "FullAttentionManager", "manager_params": {}, "sliding_window_reach": 128}, False),
        ({"manager": "FullAttentionManager", "sliding_window_reach": 0}, False),
        ({"manager": "FullAttentionManager", "manager_params": {}}, False),
        ({"manager": "FullAttentionManager", "manager_params": {}, "sliding_window_reach": False}, False),
        ({"manager": "FullAttentionManager", "manager_params": {}, "sliding_window_reach": 0, "specs": []}, False),
    ],
)
def test_the_dense_classification_reads_the_attention_group_of_vllm_035(group, full):
    recorded = {"type": "AttentionSpec", "dtype": "bfloat16", "head_size": 128, "num_kv_heads": 8, "block_size": 64}

    # The launcher records the group that the audited 0.35.0 check reads; a release without an audit keeps the
    # fake_fallback classification.
    assert database._full_attention_group_035({**recorded, **group}) is full
    assert database._full_attention_group({**recorded, **group}) is False


def _row(cell_id: str, **changes) -> dict:
    row = dict.fromkeys(database._ROW_KEY, "x")
    row.update(dict.fromkeys(database._RUN_IDENTITY_FIELDS, "run"))
    row.update(cell_id=cell_id, backend_version="0.34.0", measurement_policy="dynamo_native_single_sample_v1")
    row.update(latency_ms=1.0, source_plan_sha256="plan", **changes)
    return row


def test_publication_refuses_a_configuration_that_the_other_producer_has_published(tmp_path):
    pytest.importorskip("pyarrow")
    aisim = _plan(tmp_path, collector_config={"runtime_backend_version": "0.34.0", "aic_database_version": "0.34.0"})
    dynamo = _dynamo_plan(tmp_path, fpm_measure_power=False)
    assert aisim.options.timing_source == "host"
    own, other = _cell(aisim, "decode"), _cell(dynamo, "decode")
    systems = tmp_path / "systems"
    parquet, metadata, _skipped = database.write_formal_database(dynamo, [_row(other.cell_id)], systems_root=systems)
    sealed = parquet.read_bytes(), metadata.read_bytes()

    with pytest.raises(
        ValueError, match=f"cannot publish cell {own.cell_id} \\(aisim_vllm_self_benchmark\\)"
    ) as refusal:
        database.write_formal_database(aisim, [_row(own.cell_id)], systems_root=systems)

    assert f"holds cell {other.cell_id}" in str(refusal.value)
    assert "--fpm-backend-version" in str(refusal.value) and "--fpm-database-root" in str(refusal.value)
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed
    # The other way round, and a cell of another configuration of the same producer is not refused.
    other_systems = tmp_path / "other"
    database.write_formal_database(aisim, [_row(own.cell_id)], systems_root=other_systems)
    with pytest.raises(ValueError, match=f"cannot publish cell {other.cell_id} \\(dynamo_native_self_benchmark\\)"):
        database.write_formal_database(dynamo, [_row(other.cell_id)], systems_root=other_systems)
    prefill = _cell(aisim, "prefill")
    database.write_formal_database(aisim, [_row(prefill.cell_id, workload_kind="prefill")], systems_root=other_systems)


def test_a_configuration_of_the_other_producer_is_refused_by_name_on_the_other_clock_too(tmp_path):
    pytest.importorskip("pyarrow")
    # The pair holds the cell of Dynamo's worker on the host clock, without power, and the launcher's cell of that
    # configuration arrives GPU-timed. Collected on the clock of the pair it would be refused as well, so the
    # refusal is the one that names the two cells, and it advises no clock.
    dynamo = _dynamo_plan(tmp_path, fpm_measure_power=False)
    aisim = _plan(tmp_path)
    assert aisim.options.timing_source == "cuda-event"
    own, other = _cell(aisim, "decode"), _cell(dynamo, "decode")
    systems = tmp_path / "systems"
    parquet, metadata, _skipped = database.write_formal_database(
        dynamo, [_row(other.cell_id, backend_version="0.35.0")], systems_root=systems
    )
    sealed = parquet.read_bytes(), metadata.read_bytes()
    gpu_timed = _row(
        own.cell_id,
        backend_version="0.35.0",
        measurement_policy=database.VLLM_SELFBENCH_CUDA_POLICY,
        timing_scope="model_step_cuda",
        measurement_reduction="single_sample",
        source_sample_count=1,
        **dict(zip(database.EXECUTION_COLUMNS, database.LEGACY_EXECUTION_IDENTITY, strict=True)),
    )

    with pytest.raises(
        ValueError, match=f"^cannot publish cell {own.cell_id} \\(aisim_vllm_self_benchmark\\)"
    ) as refusal:
        database.write_formal_database(aisim, [gpu_timed], systems_root=systems)

    assert f"holds cell {other.cell_id}: the two are the same configuration" in str(refusal.value)
    assert "--fpm-timing-source" not in str(refusal.value)
    assert (parquet.read_bytes(), metadata.read_bytes()) == sealed


@pytest.mark.parametrize(
    "policy",
    [[database.SINGLE_SAMPLE_MEASUREMENT_POLICY], {"name": database.SINGLE_SAMPLE_MEASUREMENT_POLICY}],
    ids=["list", "object"],
)
def test_a_sidecar_policy_that_is_no_string_names_no_policy_that_refuses_the_launcher(tmp_path, policy):
    pytest.importorskip("pyarrow")
    # A sidecar is JSON, so the policy of a pair that was edited by hand may be a list or an object. Such a value
    # names neither the power window nor a median policy: the host-clock cell of AISim's launcher joins the pair
    # as a cell of Dynamo's worker does, and the merge writes the policy of the rows back into the sidecar.
    dynamo = _dynamo_plan(tmp_path, fpm_measure_power=False)
    aisim = _plan(tmp_path, options=_options(fpm_timing_source="host"))
    held = _cell(dynamo, "decode")
    outcomes = {}
    for producer, plan in (("dynamo", dynamo), ("aisim", aisim)):
        systems = tmp_path / producer
        _parquet, metadata, _skipped = database.write_formal_database(
            dynamo, [_row(held.cell_id, backend_version="0.35.0")], systems_root=systems
        )
        sidecar = json.loads(metadata.read_text())
        metadata.write_text(json.dumps({**sidecar, "measurement_policy": policy}))
        added = _row(_cell(plan, "prefill").cell_id, backend_version="0.35.0", workload_kind="prefill")

        _parquet, metadata, skipped = database.write_formal_database(plan, [added], systems_root=systems)

        merged = json.loads(metadata.read_text())
        outcomes[producer] = skipped, merged["row_count"], merged["measurement_policy"]

    assert outcomes["dynamo"] == ((), 2, database.SINGLE_SAMPLE_MEASUREMENT_POLICY)
    assert outcomes["aisim"] == outcomes["dynamo"]


def test_the_reader_holds_the_producer_of_an_artifact_against_the_cell(tmp_path):
    plan, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    planned_for_aisim = dataclasses.replace(cell, point_source=POINT_SOURCE_AISIM_VLLM)

    # The typed-in artifact names no producer, as Dynamo's worker writes it.
    assert validate_native_collection(cell, cell_dir / "raw").points
    with pytest.raises(ValueError, match="names no producer, as the artifact of Dynamo's vLLM worker, and the cell"):
        validate_native_collection(planned_for_aisim, cell_dir / "raw")


def test_a_failed_rank_file_of_the_launcher_is_refused_with_what_it_says(tmp_path):
    _plan_, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    cell = dataclasses.replace(cell, point_source=POINT_SOURCE_AISIM_VLLM)
    for path in sorted((cell_dir / "raw").glob("pod-*/benchmark*.json")):
        payload = json.loads(path.read_text())
        # What runtime/vllmbench_artifact.py build_failed_rank_artifact writes where a failed run left no file.
        payload.update(
            status="failed",
            valid=False,
            usable=False,
            timing_valid=False,
            grid_digest=None,
            results=[],
            iteration_groups=[],
            error="rejected: vLLM's argument parser exited with status 2",
            errors=["rejected: vLLM's argument parser exited with status 2"],
            producer={"name": "aisim_vllmbench", "artifact_format": 1, "written_by": "launcher"},
        )
        path.write_text(json.dumps(payload))

    with pytest.raises(ValueError) as refusal:
        validate_native_collection(cell, cell_dir / "raw")

    assert str(refusal.value).startswith(
        "invalid native terminal result envelope (producer 'aisim_vllmbench', written by the launcher, status "
        "'failed': rejected: vLLM's argument parser exited with status 2): "
    )


def test_a_failed_dynamo_rank_file_is_refused_as_before(tmp_path):
    _plan_, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    for path in sorted((cell_dir / "raw").glob("pod-*/benchmark*.json")):
        payload = json.loads(path.read_text())
        payload.update(status="failed", error="engine died")
        path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="^invalid native terminal result envelope: /"):
        validate_native_collection(cell, cell_dir / "raw")


def test_the_launcher_object_of_a_merged_file_is_not_read_as_a_rank(tmp_path):
    _plan_, cell, cell_dir = _synthetic_plan_and_cell(tmp_path)
    rank = json.loads((cell_dir / "raw" / "pod-0" / "benchmark.json").read_text())
    merged = {**rank, "artifact_type": "merged", "launcher": {"vllm_version": "0.35.0", "timing": {"enabled": True}}}
    (cell_dir / "raw" / "pod-0" / "benchmark_merged.json").write_text(json.dumps(merged))

    assert len(validate_native_collection(cell, cell_dir / "raw").points) == 1
    assert runner._runtime_timing_summary(cell_dir / "raw")["runtime_rank_count"] == 2


def test_repeatability_names_the_gpu_time_of_a_gpu_timed_point_only():
    host = SimpleNamespace(rank_gpu_times=None)
    gpu = SimpleNamespace(rank_gpu_times=((0, 0.004), (1, 0.006)))

    assert _gpu_times("source_", host) == {}
    assert _gpu_times("source_", gpu) == {
        "source_gpu_time_seconds": 0.006,
        "source_rank_gpu_times": [[0, 0.004], [1, 0.006]],
    }
    assert _gpu_times("", gpu) == {"gpu_time_seconds": 0.006, "rank_gpu_times": [[0, 0.004], [1, 0.006]]}


def test_the_run_summary_reports_the_measured_gpu_time_only_when_every_rank_has_one(tmp_path):
    _plan_, _cell_, cell_dir = _synthetic_plan_and_cell(tmp_path)
    raw = cell_dir / "raw"
    assert "measured_gpu_iteration_seconds" not in runner._runtime_timing_summary(raw)

    paths = sorted(raw.glob("pod-*/benchmark*.json"))
    for seconds, path in zip((0.004, 0.005), paths, strict=True):
        payload = json.loads(path.read_text())
        payload["timing"]["measured_gpu_iteration_seconds"] = seconds
        path.write_text(json.dumps(payload))
    assert runner._runtime_timing_summary(raw)["measured_gpu_iteration_seconds"] == 0.005

    payload = json.loads(paths[0].read_text())
    del payload["timing"]["measured_gpu_iteration_seconds"]
    paths[0].write_text(json.dumps(payload))
    assert "measured_gpu_iteration_seconds" not in runner._runtime_timing_summary(raw)


def _repeatability_run(monkeypatch, *, source: dict, samples: list[dict]) -> dict:
    """``_summarize`` over one point with FAKE qualified evidence: only the timings of the point differ."""
    comparable = {"status": "comparable", "reasons": [], "scope": "FAKE comparison"}
    monkeypatch.setattr(repeatability, "compare_measurements", lambda *_args, **_kwargs: dict(comparable))
    monkeypatch.setattr(repeatability, "_worker_identity", lambda _evidence: [])
    frozen = {
        "policy": {
            "samples": len(samples),
            "comparison_mode": "full_grid",
            "cv_threshold": 0.05,
            "source_agreement_threshold": 0.05,
        },
        "cells": [
            {
                "cell_id": "cell",
                "phase": "decode",
                "execution": {"status": "qualified"},
                "source_measurement": {},
                "points": [{"key": "point", "coordinates": {"batch_size": 1}, **source}],
            }
        ],
    }
    attempts = [
        {
            "status": "passed",
            "directory": f"sample-{index}",
            "evidence": {
                "attempt_id": f"attempt-{index}",
                "runtime_run_id": f"run-{index}",
                "execution": {"status": "qualified"},
                "measurement": {"points": {"point": {"status": "recorded"}}},
                "points": {"point": sample},
            },
        }
        for index, sample in enumerate(samples)
    ]
    report = {"samples": {"cell": [{"attempts": [attempt]} for attempt in attempts]}}
    repeatability._summarize(frozen, report)
    return report


def test_a_gpu_timed_source_is_judged_on_the_gpu_time_of_every_sample(monkeypatch):
    # The wall times scatter by a factor of two; the GPU times agree with each other and with the source.
    report = _repeatability_run(
        monkeypatch,
        source={"source_wall_time_seconds": 0.010, "source_gpu_time_seconds": 0.0040},
        samples=[
            {"wall_time_seconds": 0.010, "gpu_time_seconds": 0.0040},
            {"wall_time_seconds": 0.020, "gpu_time_seconds": 0.0041},
            {"wall_time_seconds": 0.015, "gpu_time_seconds": 0.0040},
        ],
    )

    (point,) = report["points"]
    assert point["timing_metric"] == "gpu_time"
    assert point["source_gpu_time_seconds"] == 0.0040
    assert point["source_wall_time_seconds"] == 0.010
    assert point["samples_seconds"] == [0.0040, 0.0041, 0.0040]
    assert point["median_seconds"] == 0.0040
    assert point["source_relative_difference"] == 0
    assert (point["status"], point["source_agreement"]) == ("passed", "passed")
    assert report["source_qualification"]["agreement_metric"] == "abs(fresh_median / source_gpu_time - 1)"
    assert report["status"] == "passed"


def test_a_host_clock_source_is_judged_on_the_wall_time_as_before(monkeypatch):
    report = _repeatability_run(
        monkeypatch,
        source={"source_wall_time_seconds": 0.010},
        # A fresh sample may carry a GPU time; a host-clock source is not compared on it.
        samples=[
            {"wall_time_seconds": 0.010, "gpu_time_seconds": 0.001},
            {"wall_time_seconds": 0.020},
            {"wall_time_seconds": 0.015},
        ],
    )

    (point,) = report["points"]
    assert "timing_metric" not in point and "source_gpu_time_seconds" not in point
    assert point["samples_seconds"] == [0.010, 0.020, 0.015]
    assert point["status"] == "unstable"
    assert report["source_qualification"]["agreement_metric"] == "abs(fresh_median / source_wall_time - 1)"


def test_a_sample_without_a_gpu_time_does_not_stand_in_with_its_wall_time(monkeypatch):
    report = _repeatability_run(
        monkeypatch,
        source={"source_wall_time_seconds": 0.010, "source_gpu_time_seconds": 0.0040},
        samples=[
            {"wall_time_seconds": 0.010, "gpu_time_seconds": 0.0040},
            {"wall_time_seconds": 0.010},
            {"wall_time_seconds": 0.010, "gpu_time_seconds": 0.0040},
        ],
    )

    (point,) = report["points"]
    assert point["status"] == "mismatch"
    assert point["raw_samples_seconds"] == [0.0040, 0.0040]
    # Nothing is pooled into a population that mixes the two clocks.
    assert point["samples_seconds"] == []
    assert point["comparability"]["comparisons"][-1] == {
        "status": "mismatch",
        "reasons": ["a fresh sample has no GPU time for a GPU-timed source"],
        "scope": "timing clock of the source and of every fresh sample",
    }
    assert report["status"] == "failed"
