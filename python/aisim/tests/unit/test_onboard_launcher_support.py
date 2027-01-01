# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Onboarding refuses what AISim's vLLM launcher cannot collect, before the collector is asked.

A refusal stands wherever the request holds the facts: at ``onboard init``, at ``onboard plan``, and when a plan is
checked or previewed. It names the field of the request and the option of ``onboard init``. The vLLM version is the one
fact that only an image gives, so a request is made, planned and checked without it, and its first execution asks the
image before anything is frozen.

The facts and the release numbers repeat those of the collector, and the first section compares the two.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import aisim.main as cli
from aisim import fpm_contract
from aisim.support import producer
from aisim.support.plan import check_plan
from aisim.support.schema import SupportRequest

from .test_onboard_model_config import _CONFIG, _OVERRIDES, _args, _files, _terminal
from .test_support_cli import _init_args

pytestmark = [
    pytest.mark.unit,
    # Onboarding still writes the old estimator fields into its replay configs, so reading one back warns.
    pytest.mark.filterwarnings("ignore::aisim_core.ais_perf_model.AisPerfModelDeprecationWarning"),
]

USE_DYNAMO = (
    "set collection.vllm_producer: dynamo (onboard init --vllm-producer dynamo), which needs a Dynamo vLLM runtime "
    "image whose worker has --benchmark-mode"
)
IDENTITY = {
    "model": "fixture/model",
    "model_revision": "a" * 40,
    "model_kind": "moe",
    "framework_version": "0.35.0",
    "gpu": "h200_sxm",
    "interconnect": "nvswitch",
}
_PACKAGED = Path(producer.__file__).parents[2] / "aisim_core/systems"
SYSTEMS = sorted(path.stem for path in _PACKAGED.glob("*.yaml") if "num_gpus_per_node" in path.read_text())


def _payload(collection: dict | None = None, *, identity: dict | None = None, search: dict | None = None, **profile):
    """A request with a declared profile of a mixture-of-experts model on one GPU. ``profile`` changes the profile."""
    names = {**IDENTITY, **(identity or {})}
    sizes = {"tensor_parallel": 1, "attention_data_parallel": 1, "moe_tensor_parallel": 1, "moe_expert_parallel": 1}
    sizes |= search or {}
    deployment = {
        "system": names["gpu"],
        "backend": "vllm",
        "backend_version": names.get("framework_version"),
        "tp": sizes["tensor_parallel"],
        "dp": sizes["attention_data_parallel"],
        "moe_tp": sizes["moe_tensor_parallel"],
        "moe_ep": sizes["moe_expert_parallel"],
        "gemm_quant_mode": "bfloat16",
        "moe_quant_mode": "bfloat16",
        "fmha_quant_mode": "bfloat16",
        "comm_quant_mode": "half",
        "kv_cache_dtype": "bfloat16",
        **{key: profile.pop(key) for key in ("moe_backend", "attention_backend") if key in profile},
        "resources": {name: _OVERRIDES[name] for name in _OVERRIDES if name.endswith(("_bytes", "_per_token"))}
        | {"cache_layout": "linear", "max_num_tokens": 4096, "max_batch_size": 8, "provenance": "Synthetic bounds."},
    }
    return {
        "identity": {name: value for name, value in names.items() if value is not None},
        "search": {**sizes, "context_length": 16384},
        "collection": {"prefill_cudagraph_policy": "runtime", "gpu_memory_utilization": 0.9, **(collection or {})},
        "fpm_profile": {
            "schema_version": 1,
            "model": names["model"],
            "model_revision": names["model_revision"],
            "architecture": "DeepseekV3ForCausalLM",
            "context_length": 32768,
            "num_experts": 16,
            "provenance": "Synthetic profile; not measured.",
            "deployments": [deployment],
            **profile,
        },
    }


def _request(collection: dict | None = None, **changes) -> SupportRequest:
    return SupportRequest.model_validate(_payload({"vllm_producer": "aisim", **(collection or {})}, **changes))


def _error(capsys, arguments: list[str]) -> str:
    """The error line of a command that is refused as a bad input."""
    with pytest.raises(SystemExit) as stopped:
        cli.main(arguments)
    assert stopped.value.code == 2
    (line,) = [line for line in capsys.readouterr().err.splitlines() if "error: " in line]
    return line


# ---------------------------------------------------------------------------------------------------------------
# The copies of the collector's facts
# ---------------------------------------------------------------------------------------------------------------

_VERSIONS = (
    "0.27.0",
    "0.31.0",
    "0.32.0",
    "0.32.3",
    "0.32.9.1",
    "0.32",
    "0",
    "v0.32.0",
    "V0.32.0",
    " 0.32.0 ",
    "0.32.0rc1",
    "0.32.0.dev7+g1a2b3c4",
    "0.32.0+cu130",
    "0.32.0-rc.1",
    "0.32.\u0661",
    "0.33.0rc1",
    "0.33.0",
    "0.33",
    "0.33.1",
    "0.34.0",
    "0.34.0.post1",
    "0.35.0rc1",
    "0.35.0.dev3",
    "0.35.0a1",
    "0.35.0",
    "0.35.0+cu130",
    "0.35.0.0",
    "0.35.0.0rc1",
    "0.35.0.post1",
    "0.35.0-rev1",
    "0.35.0.post1.dev2",
    "0.35.1rc1",
    "0.36.0",
    "1.0",
    # No version to the collector.
    "0.32.0-custom",
    "0.32.0-1",
    "0.32.0+",
    "0.32.0+cu 130",
    "0.32.0 rc1",
    "0.32.x",
    "1!0.32.0",
    "release-0.32.0",
    ".32.0",
    "",
    None,
    32,
)


def test_the_release_numbers_are_those_of_the_collector():
    from collector.fpm_forward.runtime import vllmbench_rules, vllmbench_timing

    assert producer.LAUNCHER_MIN_VERSION == vllmbench_rules.MIN_SUPPORTED_RELEASE
    assert producer.LAUNCHER_GPU_TIMING_VERSION == vllmbench_timing.MIN_GPU_TIMING_VERSION
    timed, read = set(), set()
    for version in _VERSIONS:
        assert producer.release_numbers(version) == vllmbench_timing.parse_version(version), version
        assert producer.supports_gpu_timing(version) is vllmbench_timing.supports_gpu_timing(version), version
        read |= {version} if producer.release_numbers(version) is not None else set()
        timed |= {version} if producer.supports_gpu_timing(version) else set()
    assert {"0.27.0", "0.32.0rc1", "0.33.0rc1", "0.32.\u0661"} <= read
    assert not {"0.32.x", "0.32.0-custom", "1!0.32.0", None} & read
    assert {"0.35.0", "0.35.0.0", "0.35.0.post1", "0.35.1rc1"} <= timed
    assert not {"0.35.0rc1", "0.35.0.dev3", "0.35.0.0rc1", "0.34.0.post1"} & timed


@pytest.mark.parametrize("version", ["0.31.0", "0.32.0rc1", "0.33.0", "0.34.0", "0.35.0rc1", "0.35.0", "0.32.x"])
@pytest.mark.parametrize("clock", [None, "auto", "cuda-event", "host"])
def test_an_image_is_refused_exactly_when_the_collector_refuses_its_version_or_clock(version, clock):
    from collector.fpm_forward.config import FPMCollectionOptions
    from collector.fpm_forward.vllm_backend import VllmBackend

    options = FPMCollectionOptions.from_args(
        argparse.Namespace(backend="vllm", fpm_vllm_producer="aisim", fpm_timing_source=clock, fpm_max_gpus=1)
    )

    def planned() -> None:
        VllmBackend().check_plan_inputs(
            options=options,
            collector_config={"runtime_backend_version": version},
            fpm_profile=None,
            runtime_instrumentation=None,
            runtime_launch=None,
            runtime_configuration="collection",
        )
        options.resolve_timing_source(version)

    request = _request(
        {} if clock is None else {"timing_source": clock}, identity={"runtime_framework_version": version}
    )
    refusal = producer.launcher_refusal(request)
    try:
        planned()
    except ValueError:
        assert refusal is not None
    else:
        assert refusal is None


def test_the_models_that_dynamos_worker_alone_collects_are_those_of_the_collector():
    from collector.fpm_forward.vllm_backend import _refuse_dynamo_bound_model

    from aisim_core.sdk import common
    from aisim_core.sdk.fpm_identity import LEGACY_EXECUTION_IDENTITY

    refused = {}
    for architecture in (*common.ARCHITECTURE_TO_MODEL_FAMILY, *producer.DYNAMO_BOUND_MODELS):
        config = SimpleNamespace(payload={"architectures": [architecture]}, effective_payload={})
        capability = SimpleNamespace(architecture=architecture, model_config=config)
        try:
            _refuse_dynamo_bound_model(capability, LEGACY_EXECUTION_IDENTITY)
        except ValueError as error:
            refused[architecture] = str(error)
    assert refused.keys() == producer.DYNAMO_BOUND_MODELS.keys()
    for architecture, name in producer.DYNAMO_BOUND_MODELS.items():
        assert name in refused[architecture]


@pytest.mark.parametrize("system", SYSTEMS)
def test_the_nodes_of_a_system_are_those_that_the_collector_plans_for(system):
    from collector.fpm_forward.planner import _gpus_per_node

    per_node = _gpus_per_node(system)

    def refusal(width: int) -> str | None:
        return producer.launcher_refusal(
            _request(
                identity={"gpu": system},
                search={"tensor_parallel": width, "moe_tensor_parallel": width},
            )
        )

    assert refusal(per_node) is None
    assert f"a worker of {per_node * 2} GPUs on {system}, whose nodes hold {per_node}: " in refusal(per_node * 2)


# ---------------------------------------------------------------------------------------------------------------
# What a request says is refused at init, at plan and at every check
# ---------------------------------------------------------------------------------------------------------------

_REFUSALS = {
    "DeepSeek-V4.1": (
        {"architecture": "DeepseekV41ForCausalLM"},
        "collection.vllm_producer: aisim cannot collect DeepSeek-V4.1 (DeepseekV41ForCausalLM): its collection runs in "
        f"Dynamo's vLLM worker only; {USE_DYNAMO}",
    ),
    "GLM-5.3-Flash": (
        {"architecture": "Glm5NextForConditionalGeneration"},
        "collection.vllm_producer: aisim cannot collect GLM-5.3-Flash (Glm5NextForConditionalGeneration): its "
        f"collection runs in Dynamo's vLLM worker only; {USE_DYNAMO}",
    ),
    "Kimi K3.1": (
        {"architecture": "KimiK31ForConditionalGeneration", "attention_backend": "FLASHMLA_SPARSE"},
        "collection.vllm_producer: aisim cannot collect Kimi K3.1 (KimiK31ForConditionalGeneration): its collection "
        f"runs in Dynamo's vLLM worker only; {USE_DYNAMO}",
    ),
    "pinned engine setting": (
        {"moe_backend": "deep_gemm"},
        "collection.vllm_producer: aisim cannot collect a profile with moe_backend: deep_gemm: the collector checks a "
        "pinned engine setting in a file that Dynamo's vLLM worker writes and AISim's launcher does not; "
        f"{USE_DYNAMO}",
    ),
    "several nodes": (
        {"search": {"attention_data_parallel": 16, "moe_expert_parallel": 16}},
        "collection.vllm_producer: aisim cannot collect a worker of 16 GPUs on h200_sxm, whose nodes hold 8: AISim's "
        "vLLM launcher runs on one node; select a topology of at most 8 GPUs, or "
        f"{USE_DYNAMO}",
    ),
}


@pytest.mark.parametrize("labelled", [True, False], ids=["label", "no-version"])
@pytest.mark.parametrize("case", _REFUSALS)
def test_what_the_launcher_cannot_collect_is_refused_wherever_the_request_is_read(tmp_path, capsys, case, labelled):
    changes, refusal = _REFUSALS[case]
    identity = {} if labelled else {"framework_version": None}

    def written(name: str, collection: dict) -> str:
        path = tmp_path / f"{name}.yaml"
        request = SupportRequest.model_validate(_payload(collection, identity=identity, **changes))
        path.write_text(yaml.safe_dump(request.model_dump(mode="json", exclude_none=True), sort_keys=False))
        return str(path)

    aisim, dynamo = written("aisim", {"vllm_producer": "aisim"}), written("dynamo", {"vllm_producer": "dynamo"})
    root = tmp_path / "plan"

    # Nothing is written for a request that the launcher cannot collect.
    for arguments in (
        ["onboard", "plan", "-c", aisim, "--output-dir", str(root)],
        *([["onboard", "collect-fpm", "-c", aisim, "--output-dir", str(root)]] if labelled else ()),
    ):
        assert _error(capsys, arguments) == f"aisim: error: {refusal}"
        assert not root.exists()

    # The way out that the refusal names.
    assert cli.main(["onboard", "plan", "-c", dynamo, "--output-dir", str(root)]) == 0
    capsys.readouterr()

    # A plan whose saved request is read as one of the launcher is refused by every check of it.
    with pytest.raises(ValueError) as stopped:
        check_plan(SupportRequest.from_yaml(aisim), root)
    assert "refusing to mix a different request identity" in str(stopped.value)

    # Setup says it first, and saves nothing.
    profile = tmp_path / "profile.json"
    payload = SupportRequest.from_yaml(aisim).model_dump(mode="json")
    profile.write_text(json.dumps(payload["fpm_profile"]))
    output = tmp_path / "init.yaml"
    names = {**IDENTITY, **identity, "fpm_profile": profile, "context_length": None}
    names |= {name: payload["search"][name] for name in ("tensor_parallel", "attention_data_parallel")}
    names |= {name: payload["search"][name] for name in ("moe_tensor_parallel", "moe_expert_parallel")}
    init = _init_args(output, **names)
    assert _error(capsys, init) == f"aisim: error: {refusal}"
    assert not output.exists()
    assert cli.main([*init, "--vllm-producer", "dynamo"]) == 0
    assert SupportRequest.from_yaml(output).collection.producer == "dynamo"


def test_a_saved_plan_of_the_launcher_is_checked_against_the_same_facts(tmp_path, capsys, monkeypatch):
    path, root = tmp_path / "request.yaml", tmp_path / "plan"
    path.write_text(yaml.safe_dump(_request().model_dump(mode="json", exclude_none=True), sort_keys=False))
    assert cli.main(["onboard", "plan", "-c", str(path), "--output-dir", str(root)]) == 0
    capsys.readouterr()

    monkeypatch.setitem(producer.DYNAMO_BOUND_MODELS, "DeepseekV3ForCausalLM", "FAKE")
    for flags in ((), ("--check-readiness",), ("--execute", "--image", "example.invalid/vllm:test")):
        error = _error(capsys, ["onboard", "collect-fpm", "-c", str(path), "--output-dir", str(root), *flags])
        assert "cannot collect FAKE (DeepseekV3ForCausalLM)" in error


def test_a_request_that_an_external_launcher_collects_is_not_held_to_aisims_launcher(tmp_path, capsys):
    system = "gpu: {sm_version: 99, mem_capacity: 85899345920}\nnode: {num_gpus_per_node: 2}\n"
    for changes, _refusal in _REFUSALS.values():
        payload = _payload({"vllm_producer": "aisim"}, **changes)
        request = SupportRequest.model_validate({**payload, "system_spec": system})
        assert producer.launcher_refusal(request) is None and not producer.needs_runtime_version(request)


def test_an_attention_backend_that_no_producer_collects_is_left_to_the_collector():
    # The collector pins one for Kimi K3.1 alone, so sending the request to Dynamo's worker would not help.
    assert producer.launcher_refusal(_request(attention_backend="FLASHINFER_MLA")) is None


# ---------------------------------------------------------------------------------------------------------------
# Setup in a terminal, and the shortlist of topologies
# ---------------------------------------------------------------------------------------------------------------


# Enough attention heads for two nodes of eight GPUs.
_WIDE = {**_CONFIG, "num_attention_heads": 16, "num_key_value_heads": 16}
_RANK_LOCAL = {name: value for name, value in _OVERRIDES.items() if name.endswith(("_bytes", "_per_token"))}
_SHARED = {name: value for name, value in _OVERRIDES.items() if name not in _RANK_LOCAL}


def _config_init(tmp_path, *flags: str, overrides: dict = _OVERRIDES, **changes) -> tuple[Path, list[str]]:
    source, resources = _files(tmp_path, config=_WIDE, overrides=overrides)
    output = tmp_path / "request.yaml"
    return output, [*_args(output, source, resources, framework_version="0.35.0", **changes), *flags]


def test_an_interactive_setup_asks_for_the_producer_that_can_collect(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(producer.DYNAMO_BOUND_MODELS, _CONFIG["architectures"][0], "FAKE")
    output, arguments = _config_init(tmp_path, "--interactive")
    prompts = _terminal(monkeypatch, ["dynamo", "accept"])

    assert cli.main(arguments) == 0

    assert prompts == ["Producer of the vLLM cells (aisim/dynamo): ", "Review action (accept/edit/cancel): "]
    shown = capsys.readouterr().out
    assert "vllm_producer: collection.vllm_producer: aisim cannot collect FAKE (LlamaForCausalLM)" in shown
    collection = SupportRequest.from_yaml(output).collection
    assert (collection.producer, collection.measure_power) == ("dynamo", True)


@pytest.mark.parametrize("missing", [False, True])
def test_init_says_that_the_launcher_cannot_collect_a_model_before_it_asks_for_its_facts(
    tmp_path, capsys, monkeypatch, missing
):
    """The facts would be read from a stock image, in which this model is not collected."""
    monkeypatch.setitem(producer.DYNAMO_BOUND_MODELS, _CONFIG["architectures"][0], "FAKE")
    overrides = {} if missing else _OVERRIDES
    output, arguments = _config_init(tmp_path, overrides=overrides)

    error = _error(capsys, arguments)

    assert "collection.vllm_producer: aisim cannot collect FAKE (LlamaForCausalLM)" in error
    assert not output.exists()
    if missing:
        with pytest.raises(SystemExit):
            cli.main([*arguments, "--vllm-producer", "dynamo"])
        assert "Unresolved profile fields for this deployment:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("answers", "saved"),
    [(["--tensor-parallel", "8"], ("aisim", 8)), (["--vllm-producer", "dynamo"], ("dynamo", 16))],
    ids=["one-node", "dynamo"],
)
def test_an_interactive_setup_asks_what_to_change_for_a_worker_of_several_nodes(
    tmp_path, capsys, monkeypatch, answers, saved
):
    output, arguments = _config_init(tmp_path, "--interactive", tensor_parallel=16)
    prompts = _terminal(monkeypatch, [*answers, "accept"])

    assert cli.main(arguments) == 0

    assert prompts[0] == "Option to correct (for example --tensor-parallel): "
    assert "cannot collect a worker of 16 GPUs on h200_sxm, whose nodes hold 8" in capsys.readouterr().out
    request = SupportRequest.from_yaml(output)
    assert (request.collection.producer, request.search.tensor_parallel) == saved


def test_a_changed_producer_of_one_of_several_configurations_measures_power_again(tmp_path, capsys, monkeypatch):
    entries = [{"tensor_parallel": tp, "resource_overrides": _RANK_LOCAL} for tp in (1, 16)]
    choices, root = tmp_path / "choices.yaml", tmp_path / "configurations"
    choices.write_text(yaml.safe_dump(entries))
    flags = ("--interactive", "--parallel-configs", str(choices))
    output, arguments = _config_init(tmp_path, *flags, overrides=_SHARED, tensor_parallel=None)
    arguments[arguments.index("--output") : arguments.index("--output") + 2] = ["--output-dir", str(root)]
    _terminal(monkeypatch, ["accept", "--vllm-producer", "dynamo", "accept"])

    assert cli.main(arguments) == 0

    saved = json.loads((root / "onboarding.json").read_text())["configurations"]
    collections = [SupportRequest.from_yaml(entry["request"]).collection for entry in saved]
    assert [(item.producer, item.measure_power) for item in collections] == [("aisim", False), ("dynamo", True)]


def test_an_edit_of_a_reviewed_profile_is_held_to_the_launcher(tmp_path, capsys, monkeypatch):
    output, arguments = _config_init(tmp_path, "--interactive")
    _terminal(monkeypatch, ["edit", "moe_backend", "deep_gemm", "accept"])

    assert cli.main(arguments) == 0

    shown = capsys.readouterr().out
    assert "Edit rejected: collection.vllm_producer: aisim cannot collect a profile with moe_backend: deep" in shown
    assert SupportRequest.from_yaml(output).profile_deployment().moe_backend == "auto"


def _shortlist(tmp_path, capsys, *flags: str) -> dict:
    """The suggestions for a rack whose four-GPU nodes share one fabric."""
    _output, arguments = _config_init(
        tmp_path, "--suggest-parallel", *flags, overrides=_SHARED, tensor_parallel=None, gpu="gb200"
    )
    assert cli.main(arguments) == 0
    return json.loads(capsys.readouterr().out)


def test_the_shortlist_of_the_launcher_stays_on_one_node(tmp_path, capsys):
    launcher = _shortlist(tmp_path, capsys)
    assert launcher["hardware"]["fast_domain"] == "node" and launcher["hardware"]["fast_domain_gpus"] == 4
    assert launcher["hardware"]["assumption"].endswith(
        "AISim's vLLM launcher runs on one node; a topology of several nodes needs --vllm-producer dynamo and "
        f"{fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE}."
    )
    dynamo = _shortlist(tmp_path, capsys, "--vllm-producer", "dynamo")
    assert dynamo["hardware"]["fast_domain"] == "rack" and dynamo["hardware"]["fast_domain_gpus"] == 72
    assert "AISim's vLLM launcher" not in dynamo["hardware"]["assumption"]


# ---------------------------------------------------------------------------------------------------------------
# The vLLM version, which only an image gives
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture
def image(monkeypatch):
    """A FAKE image: what its metadata say, and every plan that the collector is then asked to run. No cell runs."""
    from collector.fpm_forward import planner, runner

    from aisim.support import versioning

    found = SimpleNamespace(reports={"backend_version": "0.35.0"}, asked=[], plans=[])

    def detect(deployment, *, gpu=None):
        found.asked.append((deployment.image, gpu))
        return dict(found.reports)

    monkeypatch.setattr(versioning, "detect_runtime_versions", detect)
    monkeypatch.setattr(planner, "_git_revision", lambda: "test-source-revision")
    monkeypatch.setattr(runner, "run_collection", lambda plan, **_settings: found.plans.append(plan) or [])
    return found


def _registered(tmp_path, capsys, *, label: str | None, config: dict = _CONFIG, **collection) -> tuple[Path, list[str]]:
    """Init and plan a request without a profile: the plan directory and the collect-fpm command."""
    flags = [part for name, value in collection.items() for part in ("--" + name.replace("_", "-"), value)]
    path, root = tmp_path / "request.yaml", tmp_path / "plan"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(config))
    assert cli.main([*_init_args(path, model=str(model), framework_version=label, tensor_parallel=1), *flags]) == 0
    assert cli.main(["onboard", "plan", "-c", str(path), "--output-dir", str(root)]) == 0
    capsys.readouterr()
    return root, ["onboard", "collect-fpm", "-c", str(path), "--output-dir", str(root)]


IMAGE = ("--image", "example.invalid/vllm:test")


def _entry(name: str, value: str) -> tuple[str, str]:
    """One variable of the cells, as the command line takes it."""
    return "--extra-env", json.dumps([{"name": name, "value": value}])


@pytest.mark.parametrize("label", ["0.35.0", "my-label", "0.31.0", None])
def test_a_request_is_made_planned_and_checked_without_a_version_and_executed_with_that_of_the_image(
    tmp_path, capsys, image, label
):
    root, collect = _registered(tmp_path, capsys, label=label)
    saved = yaml.safe_load((root / "request.yaml").read_text())
    assert saved["collection"]["vllm_producer"] == "aisim"
    assert "runtime_framework_version" not in saved["identity"]
    check_plan(SupportRequest.from_yaml(root / "request.yaml"), root)

    # The plan records no command that the collector would refuse, but the preview.
    commands = json.loads((root / "commands.json").read_text())
    recorded = commands["fpm_run_local" if label is None else "fpm_plan_local"]
    assert recorded[1:] == ["onboard", "collect-fpm", "--config", str(root / "request.yaml"), "--output-dir", str(root)]

    # The preview waits for the version, and so does the readiness check. Neither writes anything or reads an image.
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    for command, code in (
        (recorded[1:], 0),
        (collect, 0),
        ([*collect, "--smoke"], 0),
        ([*collect, "--check-readiness"], 1),
    ):
        assert cli.main(command) == code
        assert json.loads(capsys.readouterr().out) == {
            "status": "pending_runtime_version",
            "simulation_ready": False,
            "next": "Use --execute --image IMAGE to detect the target runtime version. IMAGE is "
            f"{producer.LAUNCHER_IMAGE}.",
        }
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
    assert image.asked == [] and image.plans == []

    # The execution reads the version of the image once, freezes it, and plans the launcher for it.
    image.reports = {"backend_version": "0.34.0"}
    cli.main([*collect, "--execute", "--smoke", *IMAGE])
    assert f"Resolved collection: --config {root / 'runtime-resolved/request.yaml'}" in capsys.readouterr().out
    resolved = SupportRequest.from_yaml(root / "runtime-resolved/request.yaml")
    assert resolved.identity.framework_version == (label or "0.34.0")
    assert resolved.identity.runtime_framework_version == "0.34.0"
    (plan,) = image.plans
    assert plan.runtime_backend_version == "0.34.0"
    assert (plan.options.vllm_producer, plan.options.timing_source, plan.options.measure_power) == (
        "aisim",
        "host",
        False,
    )
    assert image.asked == [(IMAGE[1], "h200_sxm")]

    # The preview of the same request now shows the command for that version, and the resolved plan records it.
    assert cli.main([*collect, *IMAGE]) == 0
    resolved_commands = json.loads((root / "runtime-resolved/commands.json").read_text())
    for command in (shlex.split(capsys.readouterr().out), resolved_commands["fpm_plan_local"]):
        assert command[1:3] == ["-m", "collector.fpm_forward"]
        assert command[command.index("--fpm-runtime-backend-version") + 1] == "0.34.0"
        assert command[command.index("--fpm-vllm-producer") + 1] == "aisim" and "--no-fpm-measure-power" in command
    assert image.asked == [(IMAGE[1], "h200_sxm")]


def test_a_labelled_request_is_previewed_before_it_is_planned(tmp_path, capsys):
    path, root = tmp_path / "request.yaml", tmp_path / "plan"
    assert cli.main(_init_args(path)) == 0
    capsys.readouterr()
    collect = ["onboard", "collect-fpm", "-c", str(path), "--output-dir", str(root)]

    assert cli.main(collect) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "pending_runtime_version"
    assert not root.exists()
    # The other inputs of the command are checked all the same.
    assert "limit must be a positive cell count and requires smoke=True" in _error(capsys, [*collect, "--limit", "1"])
    outside = str(tmp_path / "elsewhere")
    assert "checkpoint_dir must stay within" in _error(capsys, [*collect, "--checkpoint-dir", outside])
    for flags in (("--check-readiness",), ("--resume",)):
        assert "a readable onboarding plan is required" in _error(capsys, [*collect, *flags])
    # A saved plan that was edited is not previewed.
    assert cli.main(["onboard", "plan", "-c", str(path), "--output-dir", str(root)]) == 0
    (root / "commands.json").write_text("{}")
    assert "was modified or missing" in _error(capsys, collect)


@pytest.mark.parametrize(
    ("reported", "clock", "refusal"),
    [
        (
            "0.32.0",
            None,
            "collection.vllm_producer: aisim cannot collect on this image: AISim's vLLM launcher starts on vLLM 0.33.0 "
            f"or later, and the image runs vLLM 0.32.0; use another image, or {USE_DYNAMO}",
        ),
        (
            "0.35.0-custom",
            None,
            "collection.vllm_producer: aisim cannot collect on this image: AISim's vLLM launcher starts on vLLM 0.33.0 "
            "or later, and '0.35.0-custom' is no release number; use another image, or "
            f"{USE_DYNAMO}",
        ),
        (
            "0.34.0",
            "cuda-event",
            "collection.timing_source: cuda-event cannot be used on vLLM 0.34.0: vLLM times its iterations on the GPU "
            "from release 0.35.0 on; leave timing_source out, or set collection.timing_source: host (onboard init "
            "--timing-source host)",
        ),
    ],
)
def test_an_image_that_the_launcher_cannot_use_freezes_nothing(tmp_path, capsys, image, reported, clock, refusal):
    root, collect = _registered(tmp_path, capsys, label="0.35.0", **({} if clock is None else {"timing_source": clock}))
    image.reports = {"backend_version": reported}

    assert _error(capsys, [*collect, "--execute", "--smoke", *IMAGE]) == f"aisim: error: {refusal}"
    assert not (root / "runtime-version.json").exists() and not (root / "runtime-resolved").exists()
    assert image.plans == []

    # The same plan runs on another image.
    image.reports = {"backend_version": "0.35.0"}
    cli.main([*collect, "--execute", "--smoke", *IMAGE])
    assert [plan.options.timing_source for plan in image.plans] == ["cuda-event"]


@pytest.mark.parametrize(
    ("entry", "refusal"),
    [
        (("DYN_BENCH_GIANT_KV_REPEATS", "zero"), "DYN_BENCH_GIANT_KV_REPEATS"),
        (("DYN_BENCHMARK_POINTS_FILE", "/points.json"), "--fpm-benchmark-points-file"),
    ],
)
def test_an_input_that_the_collector_refuses_binds_nothing(tmp_path, capsys, image, entry, refusal):
    """The launcher is planned with the version of the image, so the first execution is the first to hold the other
    inputs to the collector. Whoever corrects them goes on in the same directory."""
    root, collect = _registered(tmp_path, capsys, label="0.35.0")
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}

    error = _error(capsys, [*collect, "--execute", "--smoke", *IMAGE, *_entry(*entry)])

    assert error.startswith("python -m collector.fpm_forward: error: ") and refusal in error
    assert {path: path.read_bytes() for path in root.rglob("*") if path.is_file()} == before
    assert image.plans == []
    cli.main([*collect, "--execute", "--smoke", *IMAGE, *_entry("DYN_BENCH_GIANT_KV_REPEATS", "5")])
    assert len(image.plans) == 1


# A model with experts, of which the collector plans a decode cell without a prefix cache on one GPU.
_EXPERTS = {
    **_CONFIG,
    "architectures": ["Qwen3MoeForCausalLM"],
    "model_type": "qwen3_moe",
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
}


@pytest.mark.parametrize(
    ("config", "version", "cause", "usable"),
    [
        (_CONFIG, "0.36.0", "on vLLM 0.36.0 the collector cannot verify", "0.35.0"),
        (_CONFIG, "0.35.0+cu130", "on vLLM 0.35.0+cu130 the collector cannot verify", "0.33.0"),
        ({**_CONFIG, "architectures": ["MistralForCausalLM"], "model_type": "mistral"}, "0.35.0", "on vLLM", "0.34.0"),
        (_EXPERTS, "0.35.0", "Measure decode on two or more GPUs", None),
    ],
    ids=["0.36", "local-build", "mistral", "experts-on-one-gpu"],
)
def test_a_collection_whose_decode_rows_are_of_no_use_is_not_started(
    tmp_path, capsys, image, config, version, cause, usable
):
    """Two smoke cells would run on the GPU before the readiness check refused the full collection."""
    kind = "moe" if config is _EXPERTS else "dense"
    root, collect = _registered(tmp_path, capsys, label=None, config=config, model_kind=kind)
    image.reports = {"backend_version": version}

    error = _error(capsys, [*collect, "--execute", "--smoke", *IMAGE])

    assert "this collection is not started, because its decode cells could never admit the full one: " in error
    assert cause in error and "fake_fallback" in error
    assert image.plans == [] and not (root / "runtime-version.json").exists()
    assert not (root / "runtime-resolved").exists()
    if usable is None:
        return
    image.reports = {"backend_version": usable}
    cli.main([*collect, "--execute", "--smoke", *IMAGE])
    assert [plan.runtime_backend_version for plan in image.plans] == [usable]


def test_a_request_that_holds_the_version_is_held_to_usable_decode_rows_too(tmp_path, capsys, image):
    root, _collect = _registered(tmp_path, capsys, label="0.36.0")
    payload = yaml.safe_load((root / "request.yaml").read_text())
    payload["identity"]["runtime_framework_version"] = "0.36.0"
    path = tmp_path / "observed.yaml"
    path.write_text(yaml.safe_dump(payload))
    collect = ["onboard", "collect-fpm", "-c", str(path), "--output-dir", str(tmp_path / "observed")]
    assert cli.main(["onboard", "plan", *collect[2:]]) == 0

    assert cli.main([*collect, "--execute", "--smoke", *IMAGE]) == 1

    assert "its decode cells could never admit the full one: " in capsys.readouterr().err
    assert image.plans == []
    # A prefill role has no decode cell.
    payload["worker_type"] = "prefill"
    path.write_text(yaml.safe_dump(payload))
    prefill = [*collect[:-1], str(tmp_path / "prefill")]
    assert cli.main(["onboard", "plan", *prefill[2:]]) == 0
    cli.main([*prefill, "--execute", "--smoke", *IMAGE])
    assert [plan.options.worker_type for plan in image.plans] == ["prefill"]


def test_the_preview_of_a_labelled_profile_request_holds_it_to_the_collector(tmp_path, capsys, image):
    """The data label stands for the version that the image has not said yet."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(_WIDE))
    for label, refused in (("0.35.0", True), ("0.35.0-custom", False), ("my-label", False), ("v0.35.0", False)):
        work = tmp_path / label
        work.mkdir()
        source, resources = _files(work, config=_WIDE)
        path = work / "request.yaml"
        assert cli.main(_args(path, source, resources, framework_version=label, model=str(model))) == 0
        capsys.readouterr()
        collect = ["onboard", "collect-fpm", "-c", str(path), "--output-dir", str(work / "plan")]
        assert cli.main(collect) == 0
        assert json.loads(capsys.readouterr().out)["status"] == "pending_runtime_version"
        wrong = [*collect, *_entry("DYN_BENCH_GIANT_KV_REPEATS", "zero")]
        if refused:
            assert "DYN_BENCH_GIANT_KV_REPEATS" in _error(capsys, wrong)
            # The readiness check reads what was collected and plans nothing.
            assert cli.main(["onboard", "plan", *collect[2:]]) == 0
            capsys.readouterr()
            assert cli.main([*wrong, "--check-readiness"]) == 1
            assert json.loads(capsys.readouterr().out)["status"] == "pending_runtime_version"
        else:
            assert cli.main(wrong) == 0
            capsys.readouterr()
    assert image.asked == [] and image.plans == []


def test_an_execution_of_the_launcher_needs_the_image_of_its_cells(tmp_path, capsys, image):
    root, collect = _registered(tmp_path, capsys, label="0.35.0")
    missing = f"aisim: error: --execute needs --image, the image of the cells: {producer.LAUNCHER_IMAGE}"

    assert _error(capsys, [*collect, "--execute", "--smoke"]) == missing
    assert image.asked == []
    # Nor does a request that holds the version run in the Generator's default, which is a Dynamo image.
    path = tmp_path / "observed.yaml"
    payload = yaml.safe_load((root / "request.yaml").read_text())
    payload["identity"]["runtime_framework_version"] = "0.35.0"
    path.write_text(yaml.safe_dump(payload))
    observed = ["onboard", "collect-fpm", "-c", str(path), "--output-dir", str(tmp_path / "observed")]
    assert cli.main(["onboard", "plan", *observed[2:]]) == 0
    capsys.readouterr()
    assert _error(capsys, [*observed, "--execute", "--smoke"]) == missing
    assert image.plans == []

    # Once an image is bound to the plan, the command need not repeat it.
    cli.main([*collect, "--execute", "--smoke", *IMAGE])
    cli.main([*collect, "--execute", "--smoke"])
    assert len(image.plans) == 2 and len(image.asked) == 1


@pytest.mark.parametrize("name", ["aisim", "dynamo"])
def test_a_dynamo_image_for_the_launcher_is_pointed_out(tmp_path, capsys, image, name):
    _root, collect = _registered(tmp_path, capsys, label="0.35.0", vllm_producer=name)
    image.reports = {"backend_version": "0.35.0", "dynamo_version": "1.5.0"}

    cli.main([*collect, "--execute", "--smoke", *IMAGE])

    note = (
        "Note: image example.invalid/vllm:test holds ai-dynamo 1.5.0, and AISim's vLLM launcher collects this request "
        f"(collection.vllm_producer: aisim). Use {producer.LAUNCHER_IMAGE}. To collect with Dynamo's worker, "
        f"{USE_DYNAMO}."
    )
    assert (note in capsys.readouterr().err) is (name == "aisim")
    assert [plan.options.vllm_producer for plan in image.plans] == [name]


@pytest.mark.parametrize("name", ["aisim", "dynamo"])
def test_a_stock_image_for_dynamos_worker_is_pointed_out(tmp_path, capsys, image, name):
    _root, collect = _registered(tmp_path, capsys, label="0.35.0", vllm_producer=name)

    cli.main([*collect, "--execute", "--smoke", *IMAGE])

    note = (
        "Note: image example.invalid/vllm:test reports no ai-dynamo package, and Dynamo's vLLM worker collects this "
        f"request. It needs {fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE}; the pod refuses another image before it loads "
        "the model."
    )
    assert (note in capsys.readouterr().err) is (name == "dynamo")
    assert [plan.options.vllm_producer for plan in image.plans] == [name]


def test_a_campaign_without_an_observed_version_is_not_executed_again(tmp_path, capsys, image):
    # A formal campaign that was started for this request outside the guided route: its version is not known here.
    root, collect = _registered(tmp_path, capsys, label="0.35.0")
    (root / "fpm-checkpoint").mkdir()
    (root / "fpm-checkpoint/fpm_forward.json").write_text("{}")

    assert cli.main([*collect, "--execute", *IMAGE]) == 1

    assert json.loads(capsys.readouterr().out) == {
        "status": "pending_runtime_version",
        "simulation_ready": False,
        "next": "Resolve the request's backend version before executing this existing campaign.",
    }
    assert image.asked == [] and image.plans == []
