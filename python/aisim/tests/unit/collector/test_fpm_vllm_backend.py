# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vLLM backend of the self-benchmark (``collector/fpm_forward/vllm_backend.py``). No vLLM, no GPU and no pod.

Every plan here is made by the real planner from a typed-in model config, and every cell is rendered by the real host
module and the real Generator. The arguments that a cell is expected to have are typed in: vLLM's arguments of the cell
of Dynamo's worker for the same configuration, without the benchmark flags that the request replaces.

A collected cell comes from the real launcher, loaded flat as in the pod, against the FAKE vLLM of
``_fake_vllm_engine.py``. It runs the request and the arguments of the rendered cell, and the host validates what it
wrote. Every limit and every time in it is FAKE.

Order: the members that are words; the refusals of a plan; the argument list of the collector; the request; the
defaults of a model; the command and the files of a cell; the deployment; a collected cell.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import logging
import os
import re
import shlex
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest
from collector.fpm_forward import cli, planner, runner, selfbench_host, vllm_backend
from collector.fpm_forward.config import POINT_SOURCE_AISIM_VLLM, POINT_SOURCE_DYNAMO, FPMCollectionOptions
from collector.fpm_forward.database import (
    GPU_TIMING_SCOPE,
    SINGLE_SAMPLE_MEASUREMENT_POLICY,
    VLLM_SELFBENCH_CUDA_POLICY,
)
from collector.fpm_forward.native_artifact import (
    COLLECTOR_PROVENANCE_FILENAME,
    SglangPointsSource,
    plan_points_source,
    validate_native_collection,
)
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runtime import selfbench_content, vllmbench_rules, vllmbench_timing
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.selfbench_api import Backend, CellEvidence, Infrastructure
from collector.fpm_forward.selfbench_registry import BACKENDS, plan_backend, producer_backend
from collector.fpm_forward.types import ParallelTopology

from aisim.fpm_contract import FpmLayout
from aisim_core.sdk.fpm_identity import LEGACY_EXECUTION_IDENTITY

from ._fake_vllm_engine import RUNTIME, World, install
from ._results_dir import redirect_results_dir

# isort: split
import selfbench_driver as driver
import vllmbench_launcher as launcher

pytestmark = pytest.mark.unit

BACKEND = BACKENDS["vllm"]
VERSION = "0.35.0"
MODEL = "private-org/dense-model"
MOE_MODEL = "private-org/moe-model"
SYSTEM = "h200_sxm"
DENSE_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "vocab_size": 32000,
    "max_position_embeddings": 40960,
    "torch_dtype": "bfloat16",
}
# Nothing in this config says that every layer keeps the whole context.
UNKNOWN_CONFIG = {key: value for key, value in DENSE_CONFIG.items() if key != "model_type"} | {
    "architectures": ["Phi3ForCausalLM"]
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
DEPLOYMENT = {"K8sConfig": {"k8s_image": "example.invalid/vllm:test"}}
VOLUME = {
    "K8sConfig": {
        **DEPLOYMENT["K8sConfig"],
        "k8s_pvc_name": "models",
        "k8s_pvc_mount_path": "/models",
        "k8s_model_path_in_pvc": "hub/checkpoint",
    }
}
POINTS = {
    "schema_version": 2,
    "prefill": [
        {"batch_size": 1, "total_prefill_tokens": 64, "total_kv_read_tokens": 0},
        {"batch_size": 2, "total_prefill_tokens": 64, "total_kv_read_tokens": 32},
    ],
    # The second entry leaves less than two tokens to a request, so its step measures a context of eight.
    "decode": [{"batch_size": 2, "total_kv_read_tokens": 64}, {"batch_size": 4, "total_kv_read_tokens": 5}],
}
USE_DYNAMO = "--fpm-vllm-producer dynamo"
NEEDS_DYNAMO_IMAGE = f"{USE_DYNAMO} needs a Dynamo vLLM runtime image whose worker has --benchmark-mode"
RUNTIME_GRAPHS = {"fpm_prefill_cudagraph_policy": "runtime"}

# vLLM's arguments that every cell on two GPUs has, and those of the observers of a release they are audited for.
ENGINE = (
    "--model {model} --served-model-name {name} --tensor-parallel-size {tp}{layout} --kv-cache-dtype bfloat16{memory} "
    "--distributed-executor-backend mp --distributed-timeout-seconds 1800 --no-enable-log-requests"
)
OBSERVERS = (
    " --worker-cls fpm_memory_worker.FpmExecutionWorker "
    "--scheduler-cls fpm_memory_vllmbench_scheduler.FpmExecutionVllmBenchScheduler"
)


# ---------------------------------------------------------------------------------------------------------------
# Plans and cells
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout, without a memory estimate and without a retired name in the environment."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)
    for name in contract.RETIRED_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    # A warning about the defaults of a model is said once in a process.
    vllm_backend._model_defaults.cache_clear()


def _options(**overrides) -> FPMCollectionOptions:
    values = {
        "backend": "vllm",
        "fpm_vllm_producer": "aisim",
        "fpm_max_gpus": 2,
        "fpm_gpu_counts": [2],
        **overrides,
    }
    return FPMCollectionOptions.from_args(argparse.Namespace(**values))


def _config(tmp_path: Path, document: dict) -> str:
    path = tmp_path / f"{document['architectures'][0]}.json"
    path.write_text(json.dumps(document))
    return str(path)


def _plan(tmp_path: Path, config: dict = DENSE_CONFIG, *, version: str = VERSION, **overrides):
    """A plan of AISim's vLLM producer, by default of a dense model on two GPUs of one node."""
    inputs = {
        "backend": "vllm",
        "model_path": MODEL,
        "model_architecture": config["architectures"][0],
        "model_config_path": _config(tmp_path, config),
        "system": SYSTEM,
        "selected_ops": {"attention_context", "attention_generation"},
        "has_model_cases": False,
        "options": _options(),
        "collector_config": {"runtime_backend_version": version, "aic_database_version": version},
        "generator_overrides": DEPLOYMENT,
    }
    return build_collection_plan(**{**inputs, **overrides})


def _moe_plan(tmp_path: Path, options: FPMCollectionOptions | None = None, **overrides):
    """A plan of the FAKE MoE model, by default with every preset on two GPUs."""
    options = _options(**RUNTIME_GRAPHS) if options is None else options
    return _plan(tmp_path, MOE_CONFIG, model_path=MOE_MODEL, options=options, **overrides)


def _points_plan(tmp_path: Path, document: dict = POINTS, **options):
    path = tmp_path / "points.json"
    path.write_text(json.dumps(document))
    return _plan(tmp_path, options=_options(fpm_benchmark_points_file=str(path), **RUNTIME_GRAPHS, **options))


def _cell(plan, phase: str, strategy: str | None = None):
    return next(
        cell for cell in plan.cells if cell.workload_kind == phase and strategy in (None, cell.parallel_strategy)
    )


def _derive(plan, cell, overrides: dict = DEPLOYMENT, *, smoke: bool = False):
    """The entries and the request of an attempt, as the cell loop of the runner derives them."""
    entries = selfbench_host.operator_entries(BACKEND, plan, cell, overrides, smoke=smoke)
    values = selfbench_host.request_values(
        plan, cell, entries.generator_overrides, smoke=smoke, entries=entries.request_values
    )
    return entries, selfbench_host.build_request(plan, cell, values, attempt_id="attempt-0")[0]


def _render(plan, cell, folder: Path, overrides: dict = DEPLOYMENT, *, smoke: bool = False):
    """The launch and the request of a cell, whose folder is written to ``folder``."""
    folder.mkdir(parents=True)
    entries, request = _derive(plan, cell, overrides, smoke=smoke)
    launch = selfbench_host.render_cell(plan, cell, folder, request=request, entries=entries, smoke=smoke)
    return launch, request


def _launch(plan, cell, overrides: dict = DEPLOYMENT):
    """The launch and the request of a cell without the files of the Generator, which reads the whole config of a
    model that the SDK knows."""
    _entries, request = _derive(plan, cell, overrides)
    sizes = {axis: getattr(cell.topology, axis) for axis in ("tp", "pp", "dp", "cp", "moe_tp", "moe_ep")}
    placed = Infrastructure(staging_dir="/staging", layout=FpmLayout(**sizes, nodes=1), executor="kubernetes")
    return BACKEND.render(request, placed), request


def _command(folder: Path) -> list[str]:
    """The words of the one command line of the ``run.sh`` of a cell."""
    start = "engine_command=("
    (line,) = [line for line in (folder / "run.sh").read_text().splitlines() if line.startswith(start)]
    return shlex.split(line[len(start) : -1])


def _engine(*, model=MODEL, name=None, tp=2, layout="", memory="", more="") -> list[str]:
    return (ENGINE.format(model=model, name=name or model, tp=tp, layout=layout, memory=memory) + more).split()


def _flags(argv) -> dict[str, Any]:
    """The flags of an argument list, each with its value, or None for one without."""
    flags: dict[str, Any] = {}
    for word in argv:
        if word.startswith("--"):
            flags[word] = None
            last = word
        else:
            flags[last] = json.loads(word) if last == "--compilation-config" else word
    return flags


# ---------------------------------------------------------------------------------------------------------------
# The members that are words
# ---------------------------------------------------------------------------------------------------------------


def test_the_backend_serves_the_plans_of_aisims_producer_alone(tmp_path):
    assert isinstance(BACKEND, Backend) and isinstance(BACKEND, vllm_backend.VllmBackend)
    assert producer_backend("vllm", POINT_SOURCE_AISIM_VLLM) is BACKEND
    assert producer_backend("vllm", POINT_SOURCE_DYNAMO) is None
    assert plan_backend(_plan(tmp_path)) is BACKEND
    assert plan_backend(_plan(tmp_path, options=_options(fpm_vllm_producer="dynamo"))) is None


def test_the_words_of_a_plan_document_are_those_of_the_launcher(tmp_path):
    saved = _plan(tmp_path).to_dict()

    generation = saved["point_generation"]
    assert generation["owner"] == "collector.fpm_forward.runtime.vllmbench_scheduler.VllmBenchScheduler"
    assert generation["point_admission"] == "vllmbench_live_scheduler"
    assert generation["precondition"] == "vllm_engine_initialized"
    # The class that is named exists, and the pod runs it.
    module, _dot, name = generation["owner"].rpartition(".")
    assert f"class {name}(" in (RUNTIME / f"{module.rpartition('.')[2]}.py").read_text()
    # A plan of this producer measures no power, asked or not.
    assert "measure_power" not in saved["options"]
    assert (BACKEND.name, BACKEND.distribution, BACKEND.rules.backend) == ("vllm", "vllm", "vllm")
    assert (BACKEND.power_by_default, BACKEND.power_measurement_policy) == (False, None)
    assert (BACKEND.eager_marker, BACKEND.moe_pure_tp) == ("config.engine_args.enforce_eager", True)


def test_the_module_loads_without_the_sdk_and_without_a_table_reader():
    program = (
        "import sys, collector.fpm_forward.selfbench_registry; "
        "print(*[m for m in ('aisim', 'aisim_core', 'numpy', 'pandas', 'pyarrow', 'yaml') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == ""


def test_the_table_of_a_release_is_that_of_the_pod():
    for version in (None, "0.33.0", VERSION, "no-release"):
        assert BACKEND.capabilities(version) == vllmbench_rules.RULES.capabilities(version)
        contract.check_capabilities(BACKEND.capabilities(version))


# ---------------------------------------------------------------------------------------------------------------
# The refusals of a plan
# ---------------------------------------------------------------------------------------------------------------


def _refused(tmp_path: Path, config: dict = DENSE_CONFIG, **overrides) -> str:
    with pytest.raises(ValueError) as refusal:
        _plan(tmp_path, config, **overrides)
    return str(refusal.value)


@pytest.mark.parametrize(
    ("option", "start"),
    [
        ({"fpm_measure_power": True}, "--fpm-measure-power is not supported with --fpm-vllm-producer aisim: "),
        ({"fpm_moe_backend": "flashinfer_cutlass"}, "--fpm-moe-backend is not supported with"),
        ({"fpm_enable_eplb": "true"}, "--fpm-enable-eplb is not supported with"),
        ({"fpm_attention_backend": "flashmla"}, "--fpm-attention-backend is not supported with"),
        ({"fpm_enforce_eager": True}, "--fpm-enforce-eager is not supported with"),
        ({"fpm_graph_policy": "disabled"}, "--fpm-enforce-eager is not supported with"),
        ({"fpm_decoder_replay": True}, "--fpm-decoder-replay is not supported with"),
    ],
    ids=lambda value: next(iter(value)) if isinstance(value, dict) else "",
)
def test_an_option_that_only_dynamos_worker_serves_is_refused_by_name(tmp_path, option, start):
    message = _refused(tmp_path, options=_options(**option))

    assert message.startswith(start)
    assert USE_DYNAMO in message
    # The way out is named with what it needs.
    assert message.endswith(f". {NEEDS_DYNAMO_IMAGE}")
    # The help of the refused option names that producer as well.
    (action,) = [action for action in cli._parser()._actions if start.split()[0] in action.option_strings]
    assert USE_DYNAMO in action.help


@pytest.mark.parametrize(
    ("inputs", "flag"),
    [
        ({"runtime_instrumentation": "bundle/manifest.json"}, "--fpm-runtime-instrumentation"),
        ({"runtime_launch": {"identity": {}}}, "--fpm-runtime-launch"),
        ({"runtime_configuration": "tp2"}, "--fpm-runtime-configuration"),
    ],
)
def test_an_instrumentation_bundle_is_refused(tmp_path, inputs, flag):
    assert _refused(tmp_path, **inputs) == (
        f"{flag} is not supported with --fpm-vllm-producer aisim: the scheduler class of an instrumentation bundle is "
        "a subclass of Dynamo's vLLM scheduler, which the launcher does not run; collect with "
        f"{USE_DYNAMO}. {NEEDS_DYNAMO_IMAGE}"
    )


def test_wide_ep_is_refused_without_a_producer_that_would_serve_it(tmp_path):
    message = _refused(tmp_path, options=_options(fpm_enable_wideep="true"))
    assert message == "--fpm-enable-wideep is not collectable on vLLM: wide EP is a setting of SGLang"


def test_a_plan_names_the_release_of_its_image(tmp_path):
    assert _refused(tmp_path, collector_config={"aic_database_version": VERSION}) == (
        "--fpm-vllm-producer aisim requires --fpm-runtime-backend-version, the vLLM release of the image (0.33.0 or "
        "later)"
    )
    # The data label is no vLLM version, and a plan needs none.
    plan = _plan(tmp_path, collector_config={"runtime_backend_version": VERSION, "aic_database_version": "my-label"})
    assert (plan.runtime_backend_version, plan.backend_version) == (VERSION, "my-label")


@pytest.mark.parametrize("version", ["0.27.0", "0.32.9"])
def test_a_release_below_the_floor_is_refused(tmp_path, version):
    assert _refused(tmp_path, version=version) == (
        f"vLLM {version} is not supported with --fpm-vllm-producer aisim: AISim's vLLM launcher starts on vLLM 0.33.0 "
        f"or later; collect an older release with {USE_DYNAMO}. {NEEDS_DYNAMO_IMAGE}"
    )
    assert _plan(tmp_path, version="0.33.0").runtime_backend_version == "0.33.0"


def test_a_text_that_is_no_release_is_refused_with_the_text_of_the_pod(tmp_path):
    message = _refused(tmp_path, version="my-patch")
    table = BACKEND.capabilities("my-patch")
    of_the_pod = contract.capability_refusal(table, "target.backend_version", "my-patch")
    assert message == f"--fpm-runtime-backend-version: {of_the_pod}"


@pytest.mark.parametrize("version", ["v0.35.0", "V0.35.0", "0.35", "v0.34.0"])
def test_a_version_that_no_installed_vllm_reports_is_refused(tmp_path, version):
    """The pod compares the text with the one of the installed package, so every cell would end there."""
    assert _refused(tmp_path, version=version) == (
        f"--fpm-runtime-backend-version {version} is no version text of an installed vLLM: give it as "
        "vllm.__version__ prints it, for example 0.35.0"
    )


@pytest.mark.parametrize("version", ["0.35.0+cu130", "0.35.1.dev7+g1a2b3c4", "0.36.0rc1"])
def test_the_version_of_a_build_is_planned_as_the_package_reports_it(tmp_path, version):
    assert _plan(tmp_path, version=version).runtime_backend_version == version


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        # Two entries whose steps measure one coordinate.
        ({"decode": [{"batch_size": 4, "total_kv_read_tokens": total} for total in (5, 8)]}, "the same coordinate"),
        ({"prefill": []}, "prefill"),
    ],
    ids=["one-coordinate-twice", "no-point-for-a-phase"],
)
def test_a_points_file_that_cannot_run_is_refused_with_the_text_of_the_pod(tmp_path, change, reason):
    document = {**POINTS, **change}
    with pytest.raises(ValueError, match="^--fpm-benchmark-points-file cannot run on vLLM: ") as refusal:
        _points_plan(tmp_path, document)
    assert reason in str(refusal.value)


def _capability(architecture: str = "Qwen3ForCausalLM", payload: dict = DENSE_CONFIG, **changes) -> SimpleNamespace:
    """What ``check_plan`` reads of a capability profile."""
    return SimpleNamespace(
        **{
            "architecture": architecture,
            "is_moe": False,
            "attention_source": "dense_attention",
            "template_id": "aic_family:qwen3:dense",
            "model_config": SimpleNamespace(payload=payload, effective_payload=payload),
            "dtype": SimpleNamespace(kv_cache_dtypes=("bfloat16",)),
            **changes,
        }
    )


def _check(capability, *topologies, execution=LEGACY_EXECUTION_IDENTITY, options=None, version=VERSION) -> str | None:
    """The refusal of ``check_plan``, or None. A topology is given by its sizes tp, dp, moe_tp and moe_ep."""
    placed = tuple(
        ParallelTopology(tp=tp, pp=1, dp=dp, moe_tp=moe_tp, moe_ep=moe_ep, cp=1)
        for tp, dp, moe_tp, moe_ep in topologies or ((2, 1, 1, 1),)
    )
    try:
        BACKEND.check_plan(
            backend_version=version, capability=capability, execution=execution, topologies=placed, options=options
        )
    except ValueError as error:
        return str(error)
    return None


@pytest.mark.parametrize(
    ("architecture", "start"),
    [
        ("DeepseekV41ForCausalLM", "DeepseekV41ForCausalLM FPM collection is not supported with"),
        ("Glm5NextForConditionalGeneration", "Glm5NextForConditionalGeneration FPM collection is not supported with"),
        ("KimiK31ForConditionalGeneration", "Kimi K3.1 FPM collection is not supported with"),
    ],
)
def test_a_model_whose_collection_is_bound_to_dynamos_worker_is_refused(architecture, start):
    message = _check(_capability(architecture))
    assert message.startswith(start) and message.endswith(f"collect with {USE_DYNAMO}. {NEEDS_DYNAMO_IMAGE}")
    # The wrapper of a Kimi K3.1 checkpoint is known by its config when the plan names another architecture.
    if architecture.startswith("Kimi"):
        payload = {**DENSE_CONFIG, "architectures": [architecture]}
        assert _check(_capability("KimiK3ForConditionalGeneration", payload)) == message


def test_deepseek_v41_is_refused_without_the_advice_of_the_other_path(tmp_path):
    # The other producer asks for --fpm-enforce-eager first, which this one refuses.
    message = _refused(tmp_path, {**MOE_CONFIG, "architectures": ["DeepseekV41ForCausalLM"]})
    assert message.startswith("DeepseekV41ForCausalLM FPM collection is not supported with --fpm-vllm-producer aisim: ")


def test_a_model_with_an_execution_identity_is_refused():
    message = _check(_capability(), execution=("sha", "full", "none", "text"))
    assert message.startswith("a model with an FPM execution identity ({'")
    assert message.endswith(f"collect with {USE_DYNAMO}. {NEEDS_DYNAMO_IMAGE}")


# The sizes tp, dp, moe_tp and moe_ep of the layouts of a model with expert layers.
SINGLE, TEP, DEP, PURE_TP, DEP_OF_TP = (1, 1, 1, 1), (4, 1, 1, 4), (1, 4, 1, 4), (4, 1, 4, 1), (2, 2, 1, 4)


def test_the_layouts_of_vllm_are_planned():
    moe = _capability("NewMoeDsaForCausalLM", MOE_CONFIG, is_moe=True)
    assert _check(moe, SINGLE, TEP, DEP, PURE_TP) is None
    assert _check(_capability(), (1, 1, 1, 1), (4, 1, 1, 1)) is None


@pytest.mark.parametrize(
    ("moe", "topology", "resolved"),
    [
        # Expert parallelism spreads the experts over all ranks.
        (True, (4, 1, 1, 2), {"moe_tp": 1, "moe_ep": 4}),
        (True, (4, 1, 2, 2), {"moe_tp": 1, "moe_ep": 4}),
        # Without it every rank holds a slice of each expert.
        (True, (4, 1, 2, 1), {"moe_tp": 4, "moe_ep": 1}),
        (False, (4, 1, 4, 1), {"moe_tp": 1, "moe_ep": 1}),
    ],
)
def test_a_layout_that_vllm_would_run_as_another_one_is_refused(moe, topology, resolved):
    capability = _capability("NewMoeDsaForCausalLM", MOE_CONFIG, is_moe=True) if moe else _capability()
    message = _check(capability, topology)
    assert message.startswith("vLLM FPM collection does not support the topology {'tp': 4")
    assert "vLLM runs these sizes as {" in message
    assert all(f"'{name}': {size}" in message.rpartition("as {")[2] for name, size in resolved.items())


def test_data_parallelism_of_a_dense_model_is_refused_with_the_text_of_the_pod():
    message = _check(_capability(), (1, 2, 1, 1))
    assert message == (
        "target.layout.dp = 2 is not supported for a model without expert layers: vLLM runs the data-parallel ranks of "
        "such a model as independent engines"
    )


def test_the_planner_and_vllm_must_agree_about_expert_layers():
    # The planner finds the experts by the selected operators, vLLM by the configuration.
    message = _check(_capability(is_moe=True), TEP)
    assert message.startswith("vLLM FPM collection does not support a model that the planner takes for one with expert")
    assert message.endswith("num_local_experts, num_experts, n_routed_experts, moe_num_experts")
    # The other way round the planner gives a cell the layout of a dense model. On one GPU both layouts are the same.
    one_expert = _capability("OtherForCausalLM", {**DENSE_CONFIG, "num_experts": 1})
    assert _check(one_expert, SINGLE) is None
    message = _check(one_expert, (2, 1, 1, 1))
    assert "the planner takes the model for one without expert layers, and vLLM finds them" in message
    # The experts of a wrapper stand in the configuration of its text decoder.
    wrapper = _capability("WrapperForConditionalGeneration", {"architectures": ["WrapperForConditionalGeneration"]})
    wrapper.is_moe = True
    wrapper.model_config.effective_payload = MOE_CONFIG
    assert _check(wrapper, TEP) is None


def test_a_kv_cache_label_without_an_argument_of_vllm_is_refused():
    capability = _capability(dtype=SimpleNamespace(kv_cache_dtypes=("bfloat16", "int8")))
    message = _check(capability)
    assert message == (
        "engine.kv_cache_dtype = int8 is not supported: the KV-cache labels of a vLLM cell are auto, bfloat16, fp8"
    )


def test_a_computed_context_is_refused_where_the_config_shows_full_attention_alone(tmp_path):
    options = _options(fpm_state="real")
    # The option asks for computed prefixes as well, which the plan has without it and not with ``auto``.
    assert _refused(tmp_path, options=options) == (
        "--fpm-state real is refused for this plan: a decode step of a dense model does not depend on the content of "
        "its context. Leave the option out: cached prefixes are then computed"
    )
    default, auto = (
        _derive(plan, _cell(plan, "prefill"))[1]["state"]["prefill_prefix"]
        for plan in (_plan(tmp_path), _plan(tmp_path, options=_options(fpm_state="auto")))
    )
    assert (default, auto) == ("real", "auto")
    # Any other config may be that of a model with a recurrent state. The pod asks again with the model it loaded.
    assert _plan(tmp_path, UNKNOWN_CONFIG, options=options).cells
    assert _moe_plan(tmp_path, options).cells
    # A plan without a decode cell has no decode context.
    assert _plan(tmp_path, options=_options(fpm_state="real", fpm_worker_type="prefill")).cells


def test_a_synthetic_context_is_refused_for_cells_that_are_published_with_a_computed_one(tmp_path):
    message = _refused(tmp_path, MOE_CONFIG, options=_options(fpm_state="synthetic"))
    assert message == (
        "--fpm-state synthetic is refused for this plan: a decode cell of a model with expert layers on more than one "
        "GPU is published with a computed context alone: the routing of its tokens to the experts depends on the "
        "content. Leave the option out"
    )
    # A cell on one GPU, a prefill cell and a dense cell are published with either state.
    assert _moe_plan(tmp_path, _options(fpm_state="synthetic", fpm_gpu_counts=[1])).cells
    assert _moe_plan(tmp_path, _options(fpm_state="synthetic", fpm_worker_type="prefill")).cells
    assert _plan(tmp_path, options=_options(fpm_state="synthetic")).cells


def test_a_cache_that_the_config_does_not_describe_needs_computed_state_in_either_phase():
    unknown = _capability("NewHybridForCausalLM", UNKNOWN_CONFIG, template_id="generic:native_runtime")
    for worker_type in ("aggregated", "prefill", "decode"):
        message = _check(unknown, options=_options(fpm_state="synthetic", fpm_worker_type=worker_type))
        assert message.startswith("--fpm-state synthetic is refused for this plan: config.json does not describe")
    assert _check(unknown, options=_options()) is None
    # ``auto`` fabricates a prefix, and its cached prefill rows refuse the publication of the whole campaign.
    for worker_type in ("aggregated", "prefill"):
        assert _check(unknown, options=_options(fpm_state="auto", fpm_worker_type=worker_type)) == (
            "--fpm-state auto is refused for this plan: config.json does not describe the cache of this model, and a "
            "fabricated state does not stand for a computed one. Leave the option out: cached prefixes are then "
            "computed"
        )
    assert _check(unknown, options=_options(fpm_state="auto", fpm_worker_type="decode")) is None
    assert _check(_capability(), options=_options(fpm_state="auto")) is None


WINDOWED = {
    "sliding_window": 128,
    "layer_types": ["sliding_attention", "full_attention"] * 2,
}


def test_a_computed_context_is_refused_for_a_cell_that_runs_without_prefix_caching(tmp_path, caplog):
    """A cell of a model with experts on one GPU has no prefix cache, through which its contexts are computed."""
    message = _refused(tmp_path, MOE_CONFIG, options=_options(fpm_state="real", fpm_gpu_counts=[1, 2]))
    assert message == (
        "--fpm-state real is refused for this plan: a decode cell on one GPU runs without prefix caching, and no "
        "context of this model can be computed without it. Leave the option out, or plan larger cells alone with "
        "--fpm-gpu-counts"
    )
    assert _moe_plan(tmp_path, _options(fpm_state="real", fpm_gpu_counts=[1], fpm_worker_type="prefill")).cells
    # Beside a window every request can be continued from a prefill of its own, on one GPU as well.
    for config in (WINDOWED, {"sliding_window_size": 128}):
        windowed = _capability("MoeForCausalLM", {**MOE_CONFIG, **config}, is_moe=True)
        assert _check(windowed, (1, 1, 1, 1), options=_options(fpm_state="real", fpm_gpu_counts=[1])) is None
    unknown = _capability("MoeForCausalLM", MOE_CONFIG, is_moe=True, template_id="generic:native_runtime")
    assert _check(unknown, (1, 1, 1, 1), options=_options(fpm_state="real", fpm_gpu_counts=[1])) is None
    assert "fake_fallback" not in caplog.text


DECLARED = {"is_causal": True, "layer_types": ["full_attention"] * 4}
MISTRAL = {**DENSE_CONFIG, "architectures": ["MistralForCausalLM"], "model_type": "mistral"}


@pytest.mark.parametrize(
    ("config", "version", "images"),
    [
        (DENSE_CONFIG, "0.33.0", None),
        (DENSE_CONFIG, "0.34.0", None),
        (DENSE_CONFIG, "0.35.0rc1", None),
        (DENSE_CONFIG, "0.35.0", None),
        (DENSE_CONFIG, "0.35.0+cu130", "0.35.0, 0.34.0 or 0.33.0"),
        (DENSE_CONFIG, "0.35.1", "0.35.0, 0.34.0 or 0.33.0"),
        (DENSE_CONFIG, "0.36.0", "0.35.0, 0.34.0 or 0.33.0"),
        (MISTRAL, "0.34.0", None),
        (MISTRAL, "0.35.0", "0.34.0 or 0.33.0"),
        ({**MISTRAL, **DECLARED}, "0.35.0", None),
    ],
)
def test_a_dense_plan_whose_decode_rows_direct_timing_leaves_out_says_so(tmp_path, caplog, config, version, images):
    plan = _plan(tmp_path, config, version=version)

    reason = vllm_backend.fabricated_decode_cells(plan)
    said = [message for message in caplog.messages if "fake_fallback" in message]
    if images is None:
        assert (reason, said) == (None, [])
        return
    assert said == [f"The decode rows of this plan: {reason}"]
    assert f"on vLLM {version} the collector cannot verify" in reason
    assert reason.endswith(f"Use an image of vLLM {images}")
    # Nothing to say of a plan without decode cells, and of one that asks for fabricated contexts.
    for options in ({"fpm_worker_type": "prefill"}, {"fpm_state": "synthetic"}):
        caplog.clear()
        assert vllm_backend.fabricated_decode_cells(_plan(tmp_path, config, options=_options(**options))) is None
        assert "fake_fallback" not in caplog.text


def test_a_plan_with_decode_cells_of_an_expert_model_on_one_gpu_says_what_their_rows_are(tmp_path, caplog):
    plan = _moe_plan(tmp_path, _options(fpm_gpu_counts=[1, 2], **RUNTIME_GRAPHS))

    reason = vllm_backend.fabricated_decode_cells(plan)
    assert reason.startswith("a decode cell of this model on one GPU runs without prefix caching")
    assert reason.endswith("Measure decode on two or more GPUs")
    assert f"The decode rows of this plan: {reason}" in caplog.messages
    caplog.clear()
    larger = _moe_plan(tmp_path)
    assert vllm_backend.fabricated_decode_cells(larger) is None and "fake_fallback" not in caplog.text
    windowed = _capability("MoeForCausalLM", {**MOE_CONFIG, **WINDOWED}, is_moe=True)
    asked = {"version": VERSION, "capability": windowed, "strategies": ["single"]}
    assert vllm_backend.fabricated_decode_reason(**asked) is None


def test_seeded_token_ids_are_refused_for_a_context_that_is_computed_from_text(tmp_path):
    options = {"fpm_content": "seeded_token_ids"}
    message = _refused(tmp_path, MOE_CONFIG, options=_options(**options))
    assert message.startswith("content.source = seeded_token_ids cannot give the real decode context of this model")
    assert _moe_plan(tmp_path, _options(fpm_worker_type="prefill", **options)).cells
    assert _plan(tmp_path, options=_options(**options)).cells


@pytest.mark.parametrize(
    ("option", "message"),
    [
        (
            "observer=execution",
            "--fpm-engine-option observer is not supported with --fpm-vllm-producer aisim: the collector sets it from "
            "the plan and the model. The options are repeat_threshold_tokens and gc_freeze_interval_seconds",
        ),
        ("recurrent_state=random", "--fpm-engine-option recurrent_state is not supported with"),
        (
            "tokenizer_mode=slow",
            "--fpm-engine-option tokenizer_mode is not supported with --fpm-vllm-producer aisim: the launcher has no "
            "such option. The options are repeat_threshold_tokens and gc_freeze_interval_seconds",
        ),
        (
            "repeat_threshold_tokens=-1",
            "engine.options.vllm.repeat_threshold_tokens must be a whole number of at least 0, got -1",
        ),
        (
            'repeat_threshold_tokens="8"',
            'engine.options.vllm.repeat_threshold_tokens must be a whole number of at least 0, got "8"',
        ),
    ],
)
def test_an_engine_option_that_is_not_an_operators_is_refused_by_name(tmp_path, option, message):
    assert _refused(tmp_path, options=_options(fpm_engine_option=[option])).startswith(message)


# ---------------------------------------------------------------------------------------------------------------
# The argument list of the collector
# ---------------------------------------------------------------------------------------------------------------


def _list(plan, cell, *, smoke: bool = False) -> list[str]:
    overrides = runner._cell_generator_overrides(plan, cell, DEPLOYMENT, smoke=smoke)
    return overrides["params"]["agg"]["extra_cli_args"]


CAPS = "workload.points.caps."
GENERATED = {"workload.points.source": "generated", "measurement.warmup_iterations": 5}


def test_the_list_of_a_cell_gives_the_neutral_fields_of_its_request(tmp_path):
    plan = _plan(tmp_path, options=_options(**RUNTIME_GRAPHS))
    prefill, decode = _cell(plan, "prefill"), _cell(plan, "decode")
    no_length = {"engine.limits.context_length": None, "engine.graphs.policy": "engine"}

    assert BACKEND.read_collector_flags(_list(plan, prefill)) == {
        **GENERATED,
        **no_length,
        "workload.phases": ["prefill"],
        "engine.prefix_cache": True,
        "engine.limits.max_num_batched_tokens": 8192,
        f"{CAPS}prefill_cached_token_samples": 29,
    }
    assert BACKEND.read_collector_flags(_list(plan, decode)) == {
        **GENERATED,
        **no_length,
        "workload.phases": ["decode"],
        "engine.prefix_cache": False,
    }
    assert BACKEND.read_collector_flags(_list(plan, prefill, smoke=True)) == {
        **GENERATED,
        **no_length,
        "workload.phases": ["prefill"],
        "engine.prefix_cache": True,
        f"{CAPS}prefill_new_token_samples": 2,
        f"{CAPS}prefill_cached_token_samples": 2,
        f"{CAPS}prefill_batch_size_samples": 1,
    }
    smoke = BACKEND.read_collector_flags(_list(plan, decode, smoke=True))
    assert {name: value for name, value in smoke.items() if name.startswith(CAPS)} == {
        f"{CAPS}decode_context_token_samples": 2,
        f"{CAPS}decode_batch_size_samples": 2,
    }


def test_the_capture_sizes_of_a_cell_stand_under_the_phase_it_measures(tmp_path):
    # The default policy gives a prefill cell a list of sizes and a decode cell none.
    plan = _plan(tmp_path)
    prefill = BACKEND.read_collector_flags(_list(plan, _cell(plan, "prefill")))
    assert prefill["engine.graphs.policy"] == "explicit"
    assert prefill["engine.graphs.prefill_token_sizes"] == list(plan.options.prefill_sampling.cudagraph_capture_sizes)
    assert "engine.graphs.decode_batch_sizes" not in prefill
    assert prefill[f"{CAPS}prefill_new_token_samples"] == plan.options.prefill_sampling.max_new_token_samples
    decode = BACKEND.read_collector_flags(_list(plan, _cell(plan, "decode")))
    assert decode["engine.graphs.policy"] == "engine"
    # Generic sizes come with the policy runtime and are an explicit list all the same.
    sizes = {"fpm_worker_type": "aggregated", "fpm_cudagraph_capture_sizes": [1, 2, 4]}
    plan = _plan(tmp_path, options=_options(**RUNTIME_GRAPHS, **sizes))
    decode = BACKEND.read_collector_flags(_list(plan, _cell(plan, "decode")))
    assert (decode["engine.graphs.policy"], decode["engine.graphs.decode_batch_sizes"]) == ("explicit", [1, 2, 4])


def test_the_list_of_a_cell_with_a_points_file_names_the_source(tmp_path):
    plan = _points_plan(tmp_path)
    fields = BACKEND.read_collector_flags(_list(plan, _cell(plan, "decode")))
    assert fields["workload.points.source"] == "manifest"


@pytest.mark.parametrize(
    ("words", "message"),
    [
        (
            "--kernel-config {}",
            "the argument list of the cell holds --kernel-config, and the request of a ",
        ),
        ("--enable-eplb", "the argument list of the cell holds --enable-eplb"),
        ("--benchmark-power-window-s 2.0", "the argument list of the cell holds --benchmark-power-window-s"),
        ("--max-num-seqs 4 --max-num-seqs=8", "--max-num-seqs is given twice"),
        ("--max-num-seqs", "--max-num-seqs has no value"),
        ("--max-num-seqs 0", "--max-num-seqs 0: a positive integer is required"),
        ("--max-num-seqs --no-async-scheduling", "--max-num-seqs has no value"),
        ("--no-async-scheduling=1", "--no-async-scheduling takes no value, got '1'"),
        ("--benchmark-warmup-iterations -1", "--benchmark-warmup-iterations -1: a whole number of at least 0"),
        ("--benchmark-timeout 600", "--benchmark-timeout 600: the time budget of a cell is given by --fpm-time-budget"),
        ("--distributed-executor-backend ray", "--distributed-executor-backend ray: every cell runs with mp"),
        ("--distributed-timeout-seconds 60", "--distributed-timeout-seconds 60: every cell runs with 1800"),
        ("--worker-cls own.Worker", "--worker-cls own.Worker with --scheduler-cls None: the launcher takes the memory"),
        ("--compilation-config [", "--compilation-config is no JSON text"),
        ("--compilation-config 3", "--compilation-config must hold an object"),
        ('--compilation-config {"backend":"eager"}', "--compilation-config sets backend, and the request of a cell"),
        ('--compilation-config {"cudagraph_capture_sizes":[]}', "cudagraph_capture_sizes must be a list of sizes"),
        ('--compilation-config {"cudagraph_capture_sizes":[0]}', "cudagraph_capture_sizes must be a list of sizes"),
        (
            '--compilation-config {"cudagraph_capture_sizes":[1,2],"max_cudagraph_capture_size":4}',
            "max_cudagraph_capture_size is not the largest of cudagraph_capture_sizes",
        ),
    ],
)
def test_a_flag_that_gives_the_request_nothing_refuses_the_cell(words, message):
    with pytest.raises(ValueError) as refusal:
        BACKEND.read_collector_flags(["--benchmark-mode", "prefill", *words.split()])
    text = str(refusal.value)
    assert text.startswith("vLLM self-benchmark cell refused: ") and message in text
    # A refusal that sends its reader to Dynamo's worker says what that needs, and no other one does.
    assert text.endswith(f". {NEEDS_DYNAMO_IMAGE}") is (USE_DYNAMO in text)


def test_a_list_names_the_phase_of_its_cell():
    with pytest.raises(ValueError, match="the argument list of the cell has no --benchmark-mode"):
        BACKEND.read_collector_flags([])
    with pytest.raises(ValueError, match="--benchmark-mode agg: a cell measures prefill or decode"):
        BACKEND.read_collector_flags(["--benchmark-mode", "agg"])


# ---------------------------------------------------------------------------------------------------------------
# The request
# ---------------------------------------------------------------------------------------------------------------


def test_the_request_of_a_dense_prefill_cell(tmp_path):
    plan = _plan(tmp_path, options=_options(**RUNTIME_GRAPHS))
    cell = _cell(plan, "prefill")

    _entries, request = _derive(plan, cell)

    assert request == {
        "schema": "aisim.selfbench.request",
        "schema_version": 1,
        "run": {
            "cell_id": cell.cell_id,
            "plan_sha256": plan.sha256,
            "attempt_id": "attempt-0",
            "output_path": "/results/benchmark.json",
            "time_budget_seconds": 11400,
            "stop_grace_seconds": 30,
            "label": f"{cell.cell_id}-node0",
        },
        "target": {
            "backend": "vllm",
            "backend_version": "0.35.0",
            "model": {"path": MODEL, "served_name": MODEL, "revision": None, "has_expert_layers": False},
            "layout": {"tp": 2, "pp": 1, "dp": 1, "cp": 1, "moe_tp": 1, "moe_ep": 1, "nodes": 1},
        },
        "engine": {
            "limits": {"max_num_batched_tokens": 8192, "max_num_seqs": None, "context_length": None},
            "memory_fraction": None,
            "kv_cache_dtype": "bfloat16",
            "environment": {},
            "prefix_cache": True,
            "graphs": {"policy": "engine", "decode_batch_sizes": None, "prefill_token_sizes": None},
            "options": {"vllm": {"context_length_auto_fit": True, "async_scheduling": False, "observer": "execution"}},
        },
        "workload": {
            "phases": ["prefill"],
            "points": {
                "source": "generated",
                "manifest": None,
                "sha256": None,
                "caps": {
                    "prefill_new_token_samples": 64,
                    "prefill_cached_token_samples": 29,
                    "prefill_batch_size_samples": 3,
                    "decode_context_token_samples": 128,
                    "decode_batch_size_samples": 128,
                    "decode_max_batch_size": None,
                },
            },
            "imbalanced": False,
        },
        "content": {"source": "auto", "seed": "0", "dataset": None},
        "state": {"prefill_prefix": "real", "decode_context": "auto"},
        "measurement": {
            "warmup_iterations": 5,
            "decode_repeats": None,
            "power_window_seconds": None,
            "gc_policy": "default",
            "clock": "gpu",
            "point_timeout_seconds": None,
            "on_point_failure": "stop",
            "agreement": {"tolerance": None, "max_repeats": 0},
        },
    }


def test_the_default_caps_are_those_of_the_contract():
    minimal = {
        "schema": contract.REQUEST_SCHEMA,
        "schema_version": contract.REQUEST_SCHEMA_VERSION,
        "run": {"cell_id": "c", "plan_sha256": "0" * 64, "attempt_id": "a"},
        "target": {
            "backend": "vllm",
            "backend_version": VERSION,
            "model": {"path": "m", "served_name": "m", "revision": None, "has_expert_layers": False},
            "layout": dict.fromkeys(("tp", "pp", "dp", "cp", "moe_tp", "moe_ep", "nodes"), 1),
        },
        "engine": {"kv_cache_dtype": "auto"},
        "workload": {"phases": ["decode"]},
    }
    caps = contract.read_request(minimal)["workload"]["points"]["caps"]
    defaults = BACKEND.request_defaults()
    assert {name: defaults.pop(f"{CAPS}{name}") for name in caps} == caps
    assert defaults == {"run.time_budget_seconds": 10_800 + 600, "state.prefill_prefix": "real"}


@pytest.mark.parametrize(
    ("version", "option", "word", "clock"),
    [
        ("0.35.0", None, "cuda-event", "gpu"),
        ("0.34.0", None, "host", "host"),
        ("0.35.0", "auto", "cuda-event", "gpu"),
        ("0.35.0", "host", "host", "host"),
        ("0.36.1", "cuda-event", "cuda-event", "gpu"),
    ],
)
def test_the_clock_of_a_request_is_the_one_that_the_plan_froze(tmp_path, version, option, word, clock):
    options = _options(**({} if option is None else {"fpm_timing_source": option}))
    plan = _plan(tmp_path, options=options, version=version)
    assert plan.options.timing_source == word
    assert _derive(plan, plan.cells[0])[1]["measurement"]["clock"] == clock


def test_every_word_of_the_plan_has_a_clock_and_a_plan_without_one_is_refused(tmp_path):
    assert set(vllm_backend._REQUEST_CLOCKS) == set(vllmbench_timing.TIMING_SOURCES)
    plan = _plan(tmp_path)
    unfrozen = dataclasses.replace(plan, options=dataclasses.replace(plan.options, timing_source=None))
    with pytest.raises(ValueError, match="the plan names no clock; plan again, or give --fpm-timing-source"):
        BACKEND.request_facts(unfrozen, plan.cells[0])


def test_the_options_of_an_operator_reach_the_request(tmp_path):
    options = _options(
        fpm_engine_option=["repeat_threshold_tokens=1000"],
        fpm_time_budget=600,
        fpm_content="dataset_text",
        fpm_content_seed="7",
        **RUNTIME_GRAPHS,
    )
    plan = _plan(tmp_path, options=options)
    _entries, request = _derive(plan, _cell(plan, "decode"))
    assert request["engine"]["options"]["vllm"] == {
        "context_length_auto_fit": True,
        "observer": "execution",
        "repeat_threshold_tokens": 1000,
    }
    assert request["run"]["time_budget_seconds"] == 600
    assert (request["content"]["source"], request["content"]["seed"]) == ("dataset_text", "7")


def test_an_option_that_the_operator_cannot_set_is_never_random_state(tmp_path):
    """No table takes rows whose recurrent state was filled at random, and nothing of a plan asks for it."""
    for plan in (_plan(tmp_path), _moe_plan(tmp_path)):
        for cell in plan.cells:
            assert "recurrent_state" not in _derive(plan, cell)[1]["engine"]["options"]["vllm"]


def test_the_sampling_record_says_what_the_request_does_not(tmp_path):
    plan = _moe_plan(tmp_path, _options(fpm_gpu_counts=[1, 2]))
    for strategy, word in (("single", "disabled"), ("tep", "enabled"), ("dep", "enabled"), ("pure_tp", "enabled")):
        cell = _cell(plan, "decode", strategy)
        assert BACKEND.sampling_facts(plan, cell, generated=True) == {"decode_prefix_caching": word}
        # The word is that of the engine: the request switches the prefix cache off or leaves it on.
        assert _derive(plan, cell)[1]["engine"]["prefix_cache"] is (word == "enabled")
    prefill = _cell(plan, "prefill")
    assert BACKEND.sampling_facts(plan, prefill, generated=True) == {"prefill_cudagraph_policy": "explicit"}
    assert BACKEND.sampling_facts(plan, prefill, generated=False) == {}
    runtime = _plan(tmp_path, options=_options(**RUNTIME_GRAPHS))
    facts = BACKEND.sampling_facts(runtime, _cell(runtime, "prefill"), generated=True)
    assert facts == {"prefill_cudagraph_policy": "runtime"}


# ---------------------------------------------------------------------------------------------------------------
# The defaults of a model
# ---------------------------------------------------------------------------------------------------------------

V4 = {"--trust-remote-code": None, "--block-size": "256", "--no-enable-flashinfer-autotune": None}
V4_GB200 = {**V4, "--moe-backend": "deep_gemm_mega_moe"}
V4_GB200_COMPILATION = {
    "mode": 3,
    "cudagraph_mode": "FULL_AND_PIECEWISE",
    "custom_ops": ["all"],
    "pass_config": {"fuse_allreduce_rms": True},
}
GLM = {"--trust-remote-code": None, "--reasoning-parser": "glm45"}
MODEL_FLAGS = {*V4_GB200, *GLM}


def _named(tmp_path: Path, model: str, architecture: str, system: str, overrides: dict = DEPLOYMENT, **options):
    """A plan of a model by its name, whose defaults the Generator's facts hold. The sizes of the model are FAKE."""
    config = {**MOE_CONFIG, "architectures": [architecture]}
    return _plan(
        tmp_path, config, model_path=model, system=system, options=_options(**options), generator_overrides=overrides
    )


@pytest.mark.parametrize("overrides", [DEPLOYMENT, VOLUME], ids=["name", "volume"])
@pytest.mark.parametrize(
    ("model", "architecture", "system", "expected"),
    [
        ("deepseek-ai/DeepSeek-V4-Flash", "DeepseekV4ForCausalLM", "h200_sxm", V4),
        ("deepseek-ai/DeepSeek-V4-Pro", "DeepseekV4ForCausalLM", "gb200", V4_GB200),
        ("MiniMaxAI/MiniMax-M3", "MiniMaxM3SparseForConditionalGeneration", "gb200", {"--block-size": "128"}),
        # The collector adds these to every cell of the architecture, whatever its name.
        ("private-org/glm", "GlmMoeDsaForCausalLM", "h200_sxm", GLM),
    ],
)
def test_a_cell_runs_with_the_engine_arguments_of_its_model(tmp_path, model, architecture, system, expected, overrides):
    """The Generator's defaults for the model come with the name of the plan, also where the checkpoint lies on a
    volume and the engine is given its path."""
    plan = _named(tmp_path, model, architecture, system, overrides, **RUNTIME_GRAPHS)
    for cell in plan.cells:
        launch, request = _launch(plan, cell, overrides)
        flags = _flags(launch.engine_argv)
        assert {name: value for name, value in flags.items() if name in MODEL_FLAGS} == expected
        path = model if overrides is DEPLOYMENT else "/models/hub/checkpoint"
        assert (flags["--model"], flags["--served-model-name"]) == (path, model)
        assert request["target"]["model"]["path"] == path
        compilation = V4_GB200_COMPILATION if expected is V4_GB200 else None
        assert flags.get("--compilation-config") == compilation


def test_the_list_of_the_collector_replaces_the_compilation_settings_of_a_model_whole(tmp_path):
    plan = _named(tmp_path, "deepseek-ai/DeepSeek-V4-Flash", "DeepseekV4ForCausalLM", "gb200")
    sizes = list(plan.options.prefill_sampling.cudagraph_capture_sizes)
    prefill = BACKEND.request_facts(plan, _cell(plan, "prefill"))["engine.options"]["vllm"]
    decode = BACKEND.request_facts(plan, _cell(plan, "decode"))["engine.options"]["vllm"]
    assert "compilation" not in prefill and decode["compilation"] == V4_GB200_COMPILATION
    launch, _request = _launch(plan, _cell(plan, "prefill"))
    assert _flags(launch.engine_argv)["--compilation-config"] == {
        "cudagraph_capture_sizes": sizes,
        "max_cudagraph_capture_size": sizes[-1],
    }


@pytest.mark.parametrize("system", ["a100_sxm", "l4", "vr_nvl72", "no-such-system"])
def test_a_system_without_hardware_facts_keeps_the_defaults_that_hold_on_every_system(caplog, system):
    model = "deepseek-ai/DeepSeek-V4-Flash"
    with caplog.at_level(logging.WARNING):
        words = [vllm_backend._model_defaults(model, system, "DeepseekV4ForCausalLM") for _time in range(2)]
    assert words[0] == words[1] == ("--trust-remote-code", "--block-size", "256", "--no-enable-flashinfer-autotune")
    (record,) = caplog.records
    assert f"no hardware facts for the system {system}" in record.message and model in record.message
    # A model without defaults loses nothing there.
    caplog.clear()
    assert vllm_backend._model_defaults(MODEL, system, "Qwen3ForCausalLM") == () and not caplog.records


@pytest.mark.parametrize(
    ("model", "system", "architecture", "said"),
    [
        (
            "nvidia/DeepSeek-V4-Pro-NVFP4",
            "h200_sxm",
            "DeepseekV4ForCausalLM",
            "the profile deepseek-v4, which gives a vLLM engine --trust-remote-code, --block-size, "
            "--no-enable-flashinfer-autotune: the cells run without them",
        ),
        ("/models/m3", "gb200", "MiniMaxM3SparseForConditionalGeneration", "the profile minimax-m3, which gives a "),
    ],
)
def test_a_name_that_no_profile_matches_gets_no_defaults_and_says_which(caplog, model, system, architecture, said):
    with caplog.at_level(logging.WARNING):
        assert vllm_backend._model_defaults(model, system, architecture) == ()
        assert vllm_backend._model_defaults(model, system, architecture) == ()
    (record,) = caplog.records
    assert model in record.message and architecture in record.message and said in record.message


def test_every_vllm_default_of_the_generators_facts_has_a_place_in_a_request():
    profiles = vllm_backend._model_profiles()
    assert {"deepseek-v4", "minimax-m3"} <= set(profiles)
    for profile in profiles.values():
        for system in (None, "h200", "gb200"):
            words = vllm_backend._default_words(profile, system)
            given = vllm_backend._read_words(["--benchmark-mode", "decode", *words])
            fields, options = vllm_backend._request_parts(given)
            assert len(options) == len(given) - 1
            assert fields == vllm_backend._request_parts({"--benchmark-mode": "decode"})[0]


def test_a_default_of_a_model_that_gives_a_neutral_field_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(vllm_backend, "_model_defaults", lambda *_asked: ("--max-num-seqs", "4"))
    plan = _plan(tmp_path)
    message = f"a default of the model {MODEL} sets engine.limits.max_num_seqs of the request"
    with pytest.raises(ValueError, match=re.escape(message)):
        BACKEND.request_facts(plan, plan.cells[0])


# ---------------------------------------------------------------------------------------------------------------
# The command and the files of a cell
# ---------------------------------------------------------------------------------------------------------------


class Case(NamedTuple):
    """One kind of cell: its plan, the cell, and vLLM's arguments of the cell."""

    plan: Any
    phase: str
    argv: list[str]
    strategy: str | None = None
    smoke: bool = False
    overrides: dict = DEPLOYMENT


PREFILL = f" --max-model-len -1 --max-num-batched-tokens 8192 --no-async-scheduling{OBSERVERS}"
DECODE = f" --max-model-len -1 --no-enable-prefix-caching{OBSERVERS}"
WARMED = f" --max-model-len -1{OBSERVERS}"
EXPERTS = " --enable-expert-parallel"
RANKS = f" --data-parallel-size 2 --data-parallel-backend mp{EXPERTS}"
SIZES = '{"cudagraph_capture_sizes":[1,2,4,8],"cudagraph_mode":"FULL_AND_PIECEWISE","max_cudagraph_capture_size":8}'
AGGREGATED = {"fpm_worker_type": "aggregated", **RUNTIME_GRAPHS}
LIMITS = {
    "fpm_max_model_len": 8192,
    "fpm_max_num_batched_tokens": 4096,
    "fpm_max_num_seqs": 64,
    "fpm_gpu_memory_utilization": 0.8,
    "fpm_warmup_iterations": 0,
}
LIMITED = "--max-model-len 8192 --max-num-batched-tokens 4096 --max-num-seqs 64"


def _case(name: str, tmp_path: Path) -> Case:
    def dense(**options):
        return _plan(tmp_path, options=_options(**RUNTIME_GRAPHS, **options))

    def moe(**options):
        return _moe_plan(tmp_path, _options(**RUNTIME_GRAPHS, **options))

    return {
        "tp-prefill": lambda: Case(dense(), "prefill", _engine(more=PREFILL)),
        "tp-decode": lambda: Case(dense(), "decode", _engine(more=DECODE)),
        "single-prefill": lambda: Case(dense(fpm_gpu_counts=[1]), "prefill", _engine(tp=1, more=PREFILL)),
        "single-decode": lambda: Case(dense(fpm_gpu_counts=[1]), "decode", _engine(tp=1, more=DECODE)),
        "tep-prefill": lambda: Case(moe(), "prefill", _engine(model=MOE_MODEL, layout=EXPERTS, more=PREFILL), "tep"),
        "tep-decode": lambda: Case(moe(), "decode", _engine(model=MOE_MODEL, layout=EXPERTS, more=WARMED), "tep"),
        "dep-prefill": lambda: Case(
            moe(), "prefill", _engine(model=MOE_MODEL, tp=1, layout=RANKS, more=PREFILL), "dep"
        ),
        "dep-decode": lambda: Case(moe(), "decode", _engine(model=MOE_MODEL, tp=1, layout=RANKS, more=WARMED), "dep"),
        "pure-tp-prefill": lambda: Case(moe(), "prefill", _engine(model=MOE_MODEL, more=PREFILL), "pure_tp"),
        "pure-tp-decode": lambda: Case(moe(), "decode", _engine(model=MOE_MODEL, more=WARMED), "pure_tp"),
        "moe-single-decode": lambda: Case(
            moe(fpm_gpu_counts=[1]), "decode", _engine(model=MOE_MODEL, tp=1, more=DECODE), "single"
        ),
        "smoke-prefill": lambda: Case(
            dense(),
            "prefill",
            _engine(more=PREFILL.replace(" --max-num-batched-tokens 8192", "")),
            smoke=True,
        ),
        "smoke-decode": lambda: Case(dense(), "decode", _engine(more=DECODE), smoke=True),
        "points-prefill": lambda: Case(_points_plan(tmp_path), "prefill", _engine(more=PREFILL)),
        "points-decode": lambda: Case(_points_plan(tmp_path), "decode", _engine(more=DECODE)),
        "volume-decode": lambda: Case(
            dense(), "decode", _engine(model="/models/hub/checkpoint", name=MODEL, more=DECODE), overrides=VOLUME
        ),
        "limits-prefill": lambda: Case(
            dense(**LIMITS),
            "prefill",
            _engine(memory=" --gpu-memory-utilization 0.8", more=f" {LIMITED} --no-async-scheduling{OBSERVERS}"),
        ),
        "limits-decode": lambda: Case(
            dense(**LIMITS),
            "decode",
            _engine(memory=" --gpu-memory-utilization 0.8", more=f" {LIMITED} --no-enable-prefix-caching{OBSERVERS}"),
        ),
        "sizes-decode": lambda: Case(
            _plan(
                tmp_path,
                options=_options(
                    fpm_cudagraph_mode="FULL_AND_PIECEWISE", fpm_cudagraph_capture_sizes=[1, 2, 4, 8], **AGGREGATED
                ),
            ),
            "decode",
            _engine(more=f" --max-model-len -1 --no-enable-prefix-caching --compilation-config {SIZES}{OBSERVERS}"),
        ),
        "largest-size-decode": lambda: Case(
            _plan(tmp_path, options=_options(fpm_max_cudagraph_capture_size=256, **AGGREGATED)),
            "decode",
            _engine(
                more=" --max-model-len -1 --no-enable-prefix-caching --compilation-config "
                f'{{"max_cudagraph_capture_size":256}}{OBSERVERS}'
            ),
        ),
        "graph-mode-none-decode": lambda: Case(
            _plan(tmp_path, options=_options(fpm_cudagraph_mode="NONE", **AGGREGATED)),
            "decode",
            _engine(
                more=" --max-model-len -1 --no-enable-prefix-caching --compilation-config "
                f'{{"cudagraph_mode":"NONE"}}{OBSERVERS}'
            ),
        ),
        # A release that no observer is audited for. Nothing else of the command follows from the release.
        "no-observer-decode": lambda: Case(
            _plan(tmp_path, options=_options(**RUNTIME_GRAPHS), version="0.34.0"),
            "decode",
            _engine(more=DECODE.removesuffix(OBSERVERS)),
        ),
    }[name]()


CASES = [
    *("tp-prefill", "tp-decode", "single-prefill", "single-decode", "tep-prefill", "tep-decode", "dep-prefill"),
    *("dep-decode", "pure-tp-prefill", "pure-tp-decode", "moe-single-decode", "smoke-prefill", "smoke-decode"),
    *("points-prefill", "points-decode", "volume-decode", "limits-prefill", "limits-decode", "sizes-decode"),
    *("largest-size-decode", "graph-mode-none-decode", "no-observer-decode"),
]


@pytest.mark.parametrize("name", CASES)
def test_every_kind_of_cell_is_rendered_with_its_arguments_and_a_request_the_pod_accepts(tmp_path, name):
    case = _case(name, tmp_path)
    cell = _cell(case.plan, case.phase, case.strategy)

    launch, request = _render(case.plan, cell, tmp_path / "cell", case.overrides, smoke=case.smoke)

    assert list(launch.engine_argv) == case.argv
    # The command starts the launcher by its path, with the request file and vLLM's arguments behind the separator.
    folder = "/tmp/fpm-bench"
    start = ["python3", f"{folder}/vllmbench_launcher.py", "--request", f"{folder}/request.json", "--"]
    assert _command(tmp_path / "cell") == list(launch.spec.engine_command) == [*start, *case.argv]
    assert json.loads((tmp_path / "cell" / "request.json").read_text()) == request
    # The pod holds the request to the same rules, and its first look at the arguments finds nothing to refuse.
    held = contract.read_request(request)
    assert contract.request_refusals(vllmbench_rules.RULES.capabilities(held["target"]["backend_version"]), held) == []
    context = SimpleNamespace(request=held, engine_argv=launch.engine_argv)
    assert launcher.VllmAdapter().request_problem(context) is None
    # The gate waits for the budget of the run and for its last point, and the host longer than the gate.
    assert launch.spec.wait_timeout_seconds == 11_400 + 1_200
    assert launch.host_timeout_seconds == 11_400 + 1_200 + 3_600
    lifecycle = (launch.spec.discovery, launch.spec.exits_when_done, launch.spec.result_schema_versions)
    assert lifecycle == ("none", True, (4,)) and launch.spec.phase == case.phase


def test_the_memory_observer_of_a_pending_profile_runs_synchronously(tmp_path, monkeypatch):
    plan = _plan(tmp_path, options=_options(**RUNTIME_GRAPHS))
    monkeypatch.setattr(runner, "_observe_runtime_memory", lambda *_asked: True)
    launch, request = _render(plan, _cell(plan, "decode"), tmp_path / "cell")
    assert request["engine"]["options"]["vllm"] == {
        "context_length_auto_fit": True,
        "async_scheduling": False,
        "observer": "memory",
    }
    flags = _flags(launch.engine_argv)
    assert flags["--worker-cls"] == "fpm_memory_worker.FpmResourceWorker"
    assert flags["--scheduler-cls"] == "fpm_memory_vllmbench_scheduler.FpmResourceVllmBenchScheduler"
    assert "--no-async-scheduling" in flags


def test_the_observers_of_the_collectors_list_have_a_class_pair_of_the_launcher():
    assert set(vllm_backend._LISTED_OBSERVERS.values()) == set(vllmbench_rules.OBSERVERS)
    for (worker, _listed), observer in vllm_backend._LISTED_OBSERVERS.items():
        own_worker, own_scheduler = vllmbench_rules.OBSERVERS[observer]
        assert worker == own_worker
        for name in (own_worker, own_scheduler):
            module, _dot, name = name.partition(".")
            source = (RUNTIME / f"{module}.py").read_text()
            assert f"class {name}(" in source and "dynamo" not in source.split('"""')[-1]


def test_what_a_cell_stages_is_what_its_modules_import(tmp_path):
    plan = _plan(tmp_path)
    launch, _request = _render(plan, plan.cells[0], tmp_path / "cell")

    assert launch.staged_files[-2:] == ("fpm_memory_vllmbench_scheduler.py", "request.json")
    assert len(set(launch.staged_files)) == len(launch.staged_files)
    paths = selfbench_host.staged_files(launch, tmp_path / "cell")
    assert all(path.is_file() for path in paths)
    staged = {path.stem for path in paths}
    assert {"selfbench_contract", "selfbench_driver", "vllmbench_launcher", "vllmbench_scheduler"} <= staged
    # The two modules that a cell with an observer needs beside it are staged by the runner.
    of_the_runner = {"fpm_memory_observer", "fpm_memory_worker"}
    siblings = {path.stem for path in RUNTIME.glob("*.py")}
    for path in paths:
        if path.suffix == ".py":
            imported = set(re.findall(r"^\s*(?:import|from) (\w+)", path.read_text(), flags=re.MULTILINE))
            assert imported & siblings <= staged | of_the_runner, path.name
    folder = "/tmp/fpm-bench"
    assert launch.preflight_command == (
        *("python3", f"{folder}/vllmbench_preflight.py"),
        *("--request", f"{folder}/request.json"),
    )


def test_no_file_of_a_cell_holds_a_retired_name(tmp_path):
    plan = _moe_plan(tmp_path)
    for index, cell in enumerate(plan.cells):
        _render(plan, cell, tmp_path / str(index))
        for path in (tmp_path / str(index)).iterdir():
            text = path.read_text()
            assert not [name for name in contract.RETIRED_ENV_NAMES if name in text], path.name


@pytest.mark.parametrize("system", ["h200_sxm", "gb200"])
def test_the_pod_admits_the_engine_variables_of_the_hardware(tmp_path, system):
    """``run.sh`` exports what the Generator's hardware facts set. On GB200 one of the variables is vLLM's own."""
    plan = _plan(tmp_path, system=system)
    _render(plan, plan.cells[0], tmp_path / "cell")
    exported = dict(
        line.removeprefix("export ").split("=", 1)
        for line in (tmp_path / "cell" / "run.sh").read_text().splitlines()
        if line.startswith("export VLLM_")
    )
    assert exported == ({"VLLM_USE_NCCL_SYMM_MEM": "1"} if system == "gb200" else {})
    held = vllmbench_rules.engine_variable_checks(exported, declared={})
    assert (held["reason"], held["messages"]) == (None, [])
    assert [row["verdict"] for row in held["checks"]] == ["pass"] * len(exported)


def test_the_request_of_a_cell_on_a_model_volume_names_no_dataset_folder(tmp_path):
    """The pod then keeps a fetched dataset beside the model cache."""
    plan = _moe_plan(tmp_path, generator_overrides=VOLUME)
    cell = _cell(plan, "decode")
    _launch, request = _render(plan, cell, tmp_path / "cell", VOLUME)
    assert request["content"]["dataset"] is None
    assert "export HF_HOME=/models/hub/checkpoint" in (tmp_path / "cell" / "run.sh").read_text().splitlines()


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permission bits")
def test_a_model_volume_that_cannot_be_written_leaves_a_fetched_dataset_to_a_fresh_folder(tmp_path):
    volume = tmp_path / "volume" / "hub"
    volume.mkdir(parents=True)
    volume.chmod(0o555)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    try:
        folder = selfbench_content.dataset_cache_folder(None, str(volume / "checkpoint"), str(scratch))
        assert not (volume / "fpm_datasets").exists()
    finally:
        volume.chmod(0o755)
    assert Path(folder).parent == scratch and os.access(folder, os.W_OK)


INFRASTRUCTURE = Infrastructure(
    staging_dir="/staging",
    layout=FpmLayout(tp=2, pp=1, dp=1, cp=1, moe_tp=1, moe_ep=1, nodes=1),
    executor="kubernetes",
)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("target.backend_version", "0.32.0", "vLLM 0.32.0 is not supported: the self-benchmark needs vLLM 0.33.0"),
        ("target.layout.tp", 4, "the layout of the infrastructure, {'tp': 2"),
        ("workload.phases", ["prefill", "decode"], "workload.phases prefill and decode: a cell measures prefill or"),
        ("engine.kv_cache_dtype", "int8", "engine.kv_cache_dtype = int8 is not supported"),
        ("engine.graphs.policy", "disabled", "engine.graphs.policy = disabled is not supported"),
        ("engine.limits.context_length", 512, "engine.options.vllm.context_length_auto_fit: cannot be given beside"),
        ("measurement.power_window_seconds", 2.0, "a vLLM run has no power window"),
        ("state.decode_context", "real", None),
    ],
)
def test_a_request_that_the_pod_would_refuse_is_not_rendered(tmp_path, path, value, message):
    plan = _plan(tmp_path, options=_options(**RUNTIME_GRAPHS))
    _entries, request = _derive(plan, _cell(plan, "decode"))
    assert BACKEND.render(request, INFRASTRUCTURE).spec.layout is INFRASTRUCTURE.layout
    *blocks, key = path.split(".")
    block = request
    for name in blocks:
        block = block[name]
    block[key] = value
    if message is None:
        # Whether the model has a recurrent state is known in the pod alone.
        assert BACKEND.render(request, INFRASTRUCTURE)
        return
    with pytest.raises(ValueError, match=re.escape(message)):
        BACKEND.render(request, INFRASTRUCTURE)


# ---------------------------------------------------------------------------------------------------------------
# The deployment
# ---------------------------------------------------------------------------------------------------------------


def test_a_cell_names_the_image_it_runs_in(tmp_path):
    plan = _plan(tmp_path)
    with pytest.raises(ValueError) as refusal:
        BACKEND.check_deployment(plan, plan.cells[0], {"K8sConfig": {}})
    assert str(refusal.value) == (
        "vLLM self-benchmark cell refused: K8sConfig.k8s_image must name the vLLM image of the cell (for example "
        "--generator-set K8sConfig.k8s_image=vllm/vllm-openai:v0.35.0); the Generator's default is a Dynamo vLLM "
        f"image, which is the image of {USE_DYNAMO}. {NEEDS_DYNAMO_IMAGE}"
    )
    BACKEND.check_deployment(plan, plan.cells[0], DEPLOYMENT)
    # On Slurm the image of the transport is the one that runs.
    slurm = _plan(tmp_path, options=_options(fpm_executor="slurm", fpm_slurm_container_image="vllm/vllm-openai:test"))
    BACKEND.check_deployment(slurm, slurm.cells[0], {"K8sConfig": {}})


# The two lists that give the worker of a cell its variables.
ENTRY_LISTS = {
    "K8sConfig.extra_env": lambda entries: {"extra_env": entries},
    "K8sConfig.worker_extra_pod_spec.mainContainer.env": lambda entries: {
        "worker_extra_pod_spec": {"mainContainer": {"env": entries}}
    },
}


@pytest.mark.parametrize("channel", ENTRY_LISTS)
@pytest.mark.parametrize("name", ["DYN_FPM_DSV41_REAL_KV", "DYN_FPM_GLM53FLASH_REAL_KV"])
def test_the_switch_of_an_adapter_of_dynamos_worker_is_refused(tmp_path, name, channel):
    plan = _plan(tmp_path)
    overrides = {"K8sConfig": {**DEPLOYMENT["K8sConfig"], **ENTRY_LISTS[channel]([{"name": name, "value": "0"}])}}
    with pytest.raises(ValueError, match=f"{channel} holds {name}, the switch of an adapter of Dynamo's"):
        BACKEND.check_deployment(plan, plan.cells[0], overrides)


@pytest.mark.parametrize("channel", ENTRY_LISTS)
@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("VLLM_BATCH_INVARIANT", "1", 'VLLM_BATCH_INVARIANT = "1" changes how vLLM computes a step'),
        ("VLLM_ENABLE_V1_MULTIPROCESSING", "0", 'VLLM_ENABLE_V1_MULTIPROCESSING must be 1 or unset, got "0"'),
        ("VLLM_USE_NCCL_SYMM_MEM", "yes", 'VLLM_USE_NCCL_SYMM_MEM must be 0, 1 or unset, got "yes"'),
    ],
)
def test_an_engine_variable_that_ends_a_run_in_the_pod_is_refused_before_the_cell_is_rendered(
    tmp_path, name, value, message, channel
):
    plan = _plan(tmp_path)
    cell = _cell(plan, "prefill")

    def inputs(entry: dict) -> dict:
        return {"K8sConfig": {**DEPLOYMENT["K8sConfig"], **ENTRY_LISTS[channel]([entry])}}

    with pytest.raises(ValueError) as refusal:
        _render(plan, cell, tmp_path / "cell", inputs({"name": name, "value": value}))
    text = str(refusal.value)
    assert text.startswith(f"vLLM self-benchmark cell refused: the pod would refuse an entry of {channel}: {message}")
    assert text.endswith(". No option of the collector declares a variable of the engine; remove the entry")
    # The backend policy of a cell holds deployment inputs too.
    policy = planner.BackendPolicy("vllm", inputs({"name": name, "value": value}), {})
    with pytest.raises(ValueError, match="^vLLM self-benchmark cell refused: the pod would refuse an entry of "):
        BACKEND.check_deployment(plan, dataclasses.replace(cell, backend_policy=policy), DEPLOYMENT)
    # An entry of an archive names the variable of the caller that gives the value, which the pod alone sees.
    by_name = {"name": name, "value_from_env": name, "value_sha256": "0" * 64}
    for entry in ({"name": name, "value": "1" if name.endswith("MULTIPROCESSING") else "0"}, by_name):
        BACKEND.check_deployment(plan, cell, inputs(entry))


# ---------------------------------------------------------------------------------------------------------------
# A collected cell
# ---------------------------------------------------------------------------------------------------------------

ATTEMPT = "attempt-0"
# The limits of the FAKE engine (``_fake_vllm_engine._config``), so that the grid of a run stays small.
SMALL = {"fpm_max_model_len": 512, "fpm_max_num_batched_tokens": 128, "fpm_max_num_seqs": 8, **RUNTIME_GRAPHS}


@dataclasses.dataclass
class Collected:
    """A cell that the real launcher ran on the FAKE engine, as the runner keeps it."""

    plan: Any
    cell: Any
    folder: Path

    @property
    def raw(self) -> Path:
        return self.folder / "raw"

    def validate(self, **changes):
        expected = {
            "expected_backend": "vllm",
            "expected_plan_sha256": self.plan.sha256,
            "expected_attempt_id": ATTEMPT,
            "expected_moe": self.plan.capability.is_moe,
            "expected_points": plan_points_source(self.plan),
            "expected_power": False,
        }
        return validate_native_collection(self.cell, self.raw, **{**expected, **changes})

    def evidence(self) -> CellEvidence:
        """What the host hands the backend of the cell."""
        ranks = self.cell.topology.dp
        names = ["benchmark.json", *(f"benchmark_dp{rank}.json" for rank in range(1, ranks))]
        request = (self.folder / "request.json").read_bytes()
        return CellEvidence(
            rank_results=tuple(json.loads((self.raw / "pod-0" / name).read_text()) for name in names),
            request=json.loads(request),
            request_sha256=contract.request_sha256(request),
            engine_argv=(),
            runtime_version=self.plan.runtime_backend_version,
            plan_sha256=self.plan.sha256,
            attempt_id=ATTEMPT,
            has_expert_layers=self.plan.capability.is_moe,
            points=plan_points_source(self.plan),
            measures_power=False,
        )


@pytest.fixture
def _pod_process(monkeypatch):
    """What a launch changes in its process is put back when the test ends."""
    for name in ("VLLM_NO_USAGE_STATS", "VLLM_WORKER_MULTIPROC_METHOD", "VLLM_ENABLE_STARTUP_PLAN"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    for name in ("VLLMBENCH_GC_POLICY", "VLLMBENCH_GC_FREEZE_INTERVAL_S", *vllmbench_rules.MEASUREMENT_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    monkeypatch.setattr(sys, "path", list(sys.path))
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    yield
    for signum, handler in handlers.items():
        signal.signal(signum, handler)


@pytest.fixture
def collect(tmp_path, monkeypatch, _pod_process):
    """Render a cell, run its launcher with the FAKE vLLM and keep its files where the runner keeps them."""
    dataset = tmp_path / "inputs" / "conversations.json"
    dataset.parent.mkdir()
    dataset.write_text(json.dumps([{"conversations": [{"value": "FAKE text " * 20}]}]))
    results = tmp_path / "results"
    redirect_results_dir(monkeypatch, results)
    monkeypatch.setattr(driver, "FINAL_WAIT_SECONDS", 0.0)
    monkeypatch.setattr(launcher, "POLL_SECONDS", 0.0005)
    step = launcher.VllmSession._step

    def run(make_plan, phase: str, strategy: str | None = None, *entries: tuple[str, str]) -> Collected:
        given = [("DYN_BENCH_KV_WARMUP_DATASET", str(dataset)), *entries]
        overrides = copy.deepcopy(DEPLOYMENT)
        overrides["K8sConfig"]["extra_env"] = [{"name": name, "value": value} for name, value in given]
        plan = make_plan(overrides)
        cell = _cell(plan, phase, strategy)
        folder = tmp_path / "cell"
        launch, request = _render(plan, cell, folder, overrides)
        world = World(version=plan.runtime_backend_version, experts=request["target"]["model"]["has_expert_layers"])

        def counted(session) -> None:
            world.turns += 1
            step(session)

        install(monkeypatch, world)
        monkeypatch.setattr(launcher.VllmSession, "_step", counted)
        assert launcher.main(["--request", str(folder / "request.json"), "--", *launch.engine_argv]) == 0
        (folder / "raw").mkdir()
        results.rename(folder / "raw" / "pod-0")
        provenance = {
            "schema_name": "aic_fpm_collector_provenance",
            "schema_version": 1,
            "cell_id": cell.cell_id,
            "plan_sha256": plan.sha256,
            "attempt_id": ATTEMPT,
            "runtime": {"backend": "vllm", "backend_version": plan.runtime_backend_version},
        }
        (folder / "raw" / "pod-0" / COLLECTOR_PROVENANCE_FILENAME).write_text(json.dumps(provenance))
        return Collected(plan, cell, folder)

    return run


def _dense(tmp_path: Path, **options):
    return lambda overrides: _plan(tmp_path, options=_options(**SMALL, **options), generator_overrides=overrides)


def _moe(tmp_path: Path, **options):
    return lambda overrides: _moe_plan(tmp_path, _options(**SMALL, **options), generator_overrides=overrides)


@pytest.mark.parametrize(
    ("make", "phase", "strategy", "regimes"),
    [
        (_dense, "prefill", "tp", {"not_applicable", "real_prefix"}),
        (_dense, "decode", "tp", {"skip:dense_model_content_insensitive"}),
        (_moe, "prefill", "tep", {"not_applicable", "real_prefix"}),
        (_moe, "decode", "tep", {"real_kv", "fake_fallback"}),
        (_moe, "decode", "pure_tp", {"real_kv", "fake_fallback"}),
        (_moe, "prefill", "dep", {"not_applicable", "real_prefix"}),
        # Several ranks measure points with a computed context alone.
        (_moe, "decode", "dep", {"real_kv"}),
    ],
    ids=lambda value: value.strip("_") if isinstance(value, str) else getattr(value, "__name__", ""),
)
def test_what_the_launcher_writes_for_a_cell_is_what_the_host_publishes(
    tmp_path, collect, make, phase, strategy, regimes
):
    collected = collect(make(tmp_path), phase, strategy)

    collection = collected.validate()

    assert len(collection.points) == collected.evidence().rank_results[0]["grid"]["expected_points"] > 10
    assert {point.kv_seed_regime for point in collection.points} == regimes
    assert {len(point.rank_wall_times) for point in collection.points} == {collected.cell.topology.dp}
    assert collection.measurement_metric == "gpu_time" and not collection.powered
    published = BACKEND.published_measurement(collection)
    assert published == ("gpu_time", VLLM_SELFBENCH_CUDA_POLICY, 0, 1)


def test_a_release_without_gpu_iteration_timing_publishes_the_wall_time(tmp_path, collect):
    collected = collect(
        lambda overrides: _plan(tmp_path, options=_options(**SMALL), version="0.34.0", generator_overrides=overrides),
        "decode",
    )
    collection = collected.validate()
    assert collection.measurement_metric == "wall_time"
    published = BACKEND.published_measurement(collection)
    assert published == ("wall_time", SINGLE_SAMPLE_MEASUREMENT_POLICY, 0, 1)


def test_the_scope_of_the_published_gpu_time_is_the_one_the_pod_writes():
    assert vllmbench_timing.GPU_TIMING_SCOPE == GPU_TIMING_SCOPE


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_the_points_of_a_file_are_held_at_the_coordinates_that_their_steps_measure(tmp_path, collect, phase):
    path = tmp_path / "points.json"
    path.write_text(json.dumps(POINTS))
    collected = collect(_dense(tmp_path, fpm_benchmark_points_file=str(path)), phase)

    points = collected.validate().points

    found = {(p.point["batch_size"], p.point["total_prefill_tokens"], p.point["total_kv_read_tokens"]) for p in points}
    assert found == ({(1, 64, 0), (2, 64, 32)} if phase == "prefill" else {(2, 0, 64), (4, 0, 8)})
    source = plan_points_source(collected.plan)
    for other, message in (
        (SglangPointsSource("generated", None, None), "the cell did not measure the points of its plan"),
        (dataclasses.replace(source, sha256="0" * 64), "the cell did not measure the points of its plan"),
        (dataclasses.replace(source, manifest=None), "manifest validation requires the frozen points"),
        (
            dataclasses.replace(source, manifest={phase: []}),
            f"the measured points differ from the {phase} ",
        ),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            collected.validate(expected_points=other)


# Each case edits the evidence of a decode cell on two data-parallel ranks and names the refusal that follows.
def _every(evidence, edit) -> None:
    for result in evidence.rank_results:
        edit(result)


def _native(result) -> dict:
    return result["engine"]["native"]


def _small_pool(result) -> None:
    """A pool whose planned warm-up reaches few points, in both places that say so."""
    for limits in (_native(result)["planning"]["limits"], result["grid"]["inputs"]["limits"]):
        limits.update(usable_blocks_with_watermark=2, usable_blocks_without_watermark=2)


def _warm_up(result, strategy: str, reason: str | None) -> None:
    """Another warm-up than the run planned, in both places that say so."""
    for block in (_native(result)["planning"], result["grid"]["inputs"]):
        block["warmup"] = {"strategy": strategy, "skip_reason": reason}


def _without_prefix_cache(result) -> None:
    """An engine without prefix caching, in every place that says so."""
    native = _native(result)
    for block in (native["planning"]["cache"], result["grid"]["inputs"]["cache"]):
        block["prefix_caching"] = False
    native["kv_cache"]["enable_prefix_caching"] = result["engine"]["kv_cache"]["prefix_cache"] = False


EVIDENCE = {
    "random-state": (
        lambda e: e.request["engine"]["options"]["vllm"].update(recurrent_state="random"),
        "the recurrent state of the model was filled at random",
    ),
    "clock": (
        lambda e: e.request["measurement"].update(clock="host"),
        "rank result 0: protocol.timing.metric is 'gpu_time', and the rows of a cell publish 'wall_time'",
    ),
    "measured-seconds": (
        lambda e: e.rank_results[1]["run"].update(measured_seconds=9.0),
        "rank result 1: run.measured_seconds is 9.0, and the largest rank time of each point sums to ",
    ),
    "expert-layers": (
        lambda e: e.request["target"]["model"].update(has_expert_layers=False),
        "the plan is that of a model with expert layers",
    ),
    "no-planning": (
        lambda e: _native(e.rank_results[1]).update(planning=None),
        "rank result 1: engine.native.planning of the result is null",
    ),
    "no-end": (
        lambda e: _native(e.rank_results[1])["ranks"][0].update(end=None),
        "rank result 1: the status of the GPU times of the data-parallel rank 0 at the end of its run is None",
    ),
    "gpu-times-lost": (
        lambda e: _native(e.rank_results[0])["ranks"][1]["end"]["timing"].update(status="invalid"),
        "rank result 0: the status of the GPU times of the data-parallel rank 1 at the end of its run is 'invalid'",
    ),
    "planning-of-another-engine": (
        lambda e: _native(e.rank_results[0])["planning"]["cache"].update(lookahead_tokens=1),
        "rank result 0: grid.inputs of the result is not what the request of the cell and engine.native.planning of "
        "the result give: they differ in cache",
    ),
    "planning-without-limits": (
        lambda e: _native(e.rank_results[0])["planning"].update(limits=[]),
        "rank result 0: no grid inputs follow from the request of the cell and engine.native.planning of the result",
    ),
    "limits": (
        lambda e: e.rank_results[1]["engine"]["limits"].update(max_num_seqs=4),
        "engine.native.planning.limits.max_num_running_reqs is 8 and engine.limits.max_num_seqs is 4",
    ),
    "graphs": (
        lambda e: _native(e.rank_results[1])["graph"].update(prefill_mode="NONE"),
        "rank result 1: engine.native.planning of the result, from which its grid was planned, contradicts the engine "
        "block: engine.native.planning.graphs.prefill_mode is",
    ),
    "warm-up-word-of-no-scheduler": (
        lambda e: _every(e, lambda r: _warm_up(r, "none", "moe_tp_balanced_by_construction")),
        "rank result 0: engine.native.planning.warmup of the result is none of a run of the launcher: skip_reason is "
        "'moe_tp_balanced_by_construction'",
    ),
    "chains-without-a-prefix-cache": (
        lambda e: _without_prefix_cache(e.rank_results[1]),
        "rank result 1: engine.native.planning.warmup of the result is none of a run of the launcher: strategy is "
        "'shared_chains', and the engine ran without prefix caching",
    ),
    "context-that-was-not-planned": (
        lambda e: _small_pool(e.rank_results[1]),
        "rank result 1: the decode points with benchmark_id [",
    ),
    "caps-of-another-request": (
        lambda e: e.request["workload"]["points"]["caps"].update(decode_batch_size_samples=4),
        "they differ in workload",
    ),
    "step-record": (
        lambda e: _every(e, lambda r: r["results"][1]["fpms"][0]["vllm"].update(planned_samples=9)),
        "the step records of the results are not those of a run of the cell: benchmark_id=2, rank 0: planned_samples",
    ),
    "state-method": (
        lambda e: _every(e, lambda r: r["results"][0].update(state_method="skip:flag_off")),
        "benchmark_id=1: the state is ('real', 'skip:flag_off'), its point gives ('real', 'real_kv')",
    ),
    "no-stamp-and-no-reason": (
        lambda e: _every(e, lambda r: r["results"][0]["point"].update(sample_reasons=["capture"])),
        "a decode point without a stamp needs the reason why the run computed no decode context",
    ),
    "no-computed-context": (
        lambda e: _every(e, lambda r: r["protocol"]["state"]["decode_context"].update(resolved="synthetic")),
        "a decode cell of the strategy dep is published with a computed decode context, and the run resolved it to "
        "'synthetic' (reason: None)",
    ),
}


def test_evidence_that_contradicts_the_cell_is_refused(tmp_path, collect):
    collected = collect(_moe(tmp_path), "decode", "dep")
    BACKEND.validate_evidence(collected.evidence(), collected.cell)

    for name, (edit, message) in EVIDENCE.items():
        evidence = collected.evidence()
        edit(evidence)
        with pytest.raises(ValueError) as refusal:
            BACKEND.validate_evidence(evidence, collected.cell)
        assert message in str(refusal.value), name

    identified = dataclasses.replace(collected.cell, execution_identity=("sha", "full", "none", "text"))
    with pytest.raises(ValueError, match="the cell has an FPM execution identity"):
        BACKEND.validate_evidence(collected.evidence(), identified)
    with pytest.raises(ValueError, match="the plan measures power"):
        BACKEND.validate_evidence(collected.evidence()._replace(measures_power=True), collected.cell)
    # A caller without a plan holds what the files say of each other.
    unknown = collected.evidence()._replace(has_expert_layers=None, points=None, measures_power=None)
    BACKEND.validate_evidence(unknown, collected.cell)


def test_a_synthetic_context_that_was_asked_for_is_no_row_of_an_older_producer(tmp_path, collect):
    collected = collect(_dense(tmp_path, fpm_state="synthetic"), "decode")
    collection = collected.validate()
    assert {point.kv_seed_regime for point in collection.points} == {"skip:flag_off"}
    assert collection.kvwarm_meta["skip_reason"] == "flag_off" and collection.kvwarm_meta["enabled"] is False


def test_the_readers_of_a_campaign_are_those_of_the_table():
    BACKEND.check_campaign_reader("onboard")
    BACKEND.check_campaign_reader("repeatability")
    with pytest.raises(ValueError, match="^the readiness reader of a collected campaign does not read a campaign of"):
        BACKEND.check_campaign_reader("readiness")


def test_the_evidence_members_are_those_of_the_evidence_module(monkeypatch):
    calls = []

    def record(name):
        return lambda *positional, **keywords: calls.append((name, positional, keywords)) or {"of": name}

    members = ("execution_evidence_basis", "execution_evidence", "measurement_evidence", "compare_measurements")
    module = SimpleNamespace(**{name: record(name) for name in members})
    monkeypatch.setitem(sys.modules, "collector.fpm_forward.vllm_evidence", module)
    monkeypatch.setattr("collector.fpm_forward.vllm_evidence", module, raising=False)

    assert BACKEND.execution_evidence_basis("plan") == {"of": "execution_evidence_basis"}
    BACKEND.execution_evidence("plan", "cell", "raw", "collection")
    BACKEND.execution_evidence("plan", "cell", "raw", "collection", evidence_version=1)
    BACKEND.measurement_evidence("cell", "raw", "collection")
    BACKEND.compare_measurements("reference", "candidate", point_key="key", same_context=False)

    assert calls == [
        ("execution_evidence_basis", ("plan",), {}),
        ("execution_evidence", ("plan", "cell", "raw", "collection"), {"evidence_version": 2}),
        ("execution_evidence", ("plan", "cell", "raw", "collection"), {"evidence_version": 1}),
        ("measurement_evidence", ("cell", "raw", "collection"), {"evidence_version": 2}),
        ("compare_measurements", ("reference", "candidate"), {"point_key": "key", "same_context": False}),
    ]
