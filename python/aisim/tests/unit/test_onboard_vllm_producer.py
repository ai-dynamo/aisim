# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Onboarding carries the producer of the vLLM cells and its clock from the request to the collector command.

A new request names AISim's own launcher. A request without the key was saved before the option existed and is
collected by Dynamo's vLLM worker, with the command its saved plan recorded.

No test of this module selects Dynamo's worker through the ``dynamo_vllm_producer`` fixture, so each one runs with
the producer that a new request and a new campaign get. The last section walks that producer from ``onboard init``
to the formal campaign, its readiness and its finalization on a FAKE cluster, whose pods run the real launcher with a
FAKE vLLM.
"""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from collector.fpm_forward.cli import _parser
from collector.fpm_forward.config import FPMCollectionOptions

import aisim.main as cli
from aisim import fpm_contract
from aisim.support import runtime as support_runtime
from aisim.support.checkpoint import _load, save_checkpoint
from aisim.support.collection_readiness import _matches_request, _missing_cpu_records_are_optional
from aisim.support.fpm import execution_command, fpm_cli_args
from aisim.support.plan import _plan_documents, check_plan, launcher_memory_note, request_id
from aisim.support.producer import LAUNCHER_IMAGE
from aisim.support.schema import CollectionSpec, SupportRequest

from .test_onboard_model_config import (
    _CONFIG,
    _NATIVE_TIMING_POLICY,
    _OBSERVED_PENDING_MEMORY_DETAILS,
    _OVERRIDES,
    _SAVED_PENDING_MEMORY_DETAIL,
    _SYNCHRONOUS_POLICY,
    _files,
    _terminal,
)
from .test_onboard_model_config import _args as _config_args
from .test_onboard_runtime import _campaign, _import
from .test_support_cli import _init_args
from .test_support_plan import _pre_rename_plan

pytestmark = [
    pytest.mark.unit,
    # Onboarding still writes the old estimator fields into its replay configs, so reading one back warns.
    pytest.mark.filterwarnings("ignore::aisim_core.ais_perf_model.AisPerfModelDeprecationWarning"),
]

IDENTITY = {
    "model": "fixture/model",
    "model_revision": "a" * 40,
    "model_kind": "dense",
    "framework": "vllm",
    "framework_version": "0.35.0",
    "gpu": "h200_sxm",
    "interconnect": "nvswitch",
}


def _request(**collection) -> SupportRequest:
    return SupportRequest.model_validate({"identity": IDENTITY, "collection": collection})


def _flag(command: list[str], name: str) -> str | None:
    return command[command.index(name) + 1] if name in command else None


def _saved(tmp_path, capsys, *flags: str) -> tuple[SupportRequest, dict]:
    path = tmp_path / "request.yaml"
    assert cli.main([*_init_args(path), *flags]) == 0
    capsys.readouterr()
    return SupportRequest.from_yaml(path), yaml.safe_load(path.read_text())["collection"]


# ---------------------------------------------------------------------------------------------------------------
# onboard init
# ---------------------------------------------------------------------------------------------------------------


def test_a_new_request_names_aisims_launcher_and_measures_no_power(tmp_path, capsys):
    request, saved = _saved(tmp_path, capsys)

    # The producer says that no power is measured, so the saved request holds no power setting of its own.
    assert saved["vllm_producer"] == "aisim" and "measure_power" not in saved
    assert request.collection.measure_power is False
    assert "timing_source" not in saved
    assert (request.collection.vllm_producer, request.collection.producer) == ("aisim", "aisim")
    command = fpm_cli_args(request, output_dir=tmp_path / "plan", plan_only=True)
    assert _flag(command, "--fpm-vllm-producer") == "aisim"
    assert "--no-fpm-measure-power" in command and "--fpm-timing-source" not in command
    # The command names its producer, so nothing is added when it is previewed or run.
    assert execution_command(request, command) == command

    options = FPMCollectionOptions.from_args(_parser().parse_args(command[3:]))
    assert (options.vllm_producer, options.timing_source, options.measure_power) == ("aisim", None, False)


def test_init_takes_dynamos_worker_and_keeps_its_power_window(tmp_path, capsys):
    request, saved = _saved(tmp_path, capsys, "--vllm-producer", "dynamo")

    assert saved["vllm_producer"] == "dynamo" and "measure_power" not in saved
    assert request.collection.measure_power is True
    command = fpm_cli_args(request, output_dir=tmp_path / "plan", plan_only=True)
    assert _flag(command, "--fpm-vllm-producer") == "dynamo" and "--no-fpm-measure-power" not in command
    options = FPMCollectionOptions.from_args(_parser().parse_args(command[3:]))
    assert (options.vllm_producer, options.measure_power) == ("dynamo", True)


@pytest.mark.parametrize("source", ["auto", "cuda-event", "host"])
def test_init_takes_the_clock_of_an_aisim_collection(tmp_path, capsys, source):
    request, saved = _saved(tmp_path, capsys, "--timing-source", source)

    assert (saved["vllm_producer"], saved["timing_source"]) == ("aisim", source)
    command = fpm_cli_args(request, output_dir=tmp_path / "plan", plan_only=True)
    assert _flag(command, "--fpm-timing-source") == source
    options = FPMCollectionOptions.from_args(_parser().parse_args(command[3:]))
    assert (options.vllm_producer, options.timing_source) == ("aisim", source)


def test_init_refuses_a_clock_for_dynamos_worker(tmp_path, capsys):
    path = tmp_path / "request.yaml"

    with pytest.raises(SystemExit):
        cli.main([*_init_args(path), "--vllm-producer", "dynamo", "--timing-source", "host"])
    assert "timing_source selects the clock of AISim's vLLM producer" in capsys.readouterr().err
    assert not path.exists()


def test_a_profile_with_an_accepted_runtime_probe_keeps_dynamos_worker(tmp_path, capsys, monkeypatch):
    # The probe ran Dynamo's worker with an instrumentation bundle, and the collection is held against it.
    # A stand-in for such a profile: the request builder and the refusal of the launcher are told that the profile
    # holds a probe, and every other reader of the profile gets the real answer.
    real = support_runtime.runtime_probe_manifest

    def manifest(request):
        if sys._getframe(1).f_code.co_name in ("_request_from_args", "_probe_refusal"):
            return {"configuration": "tp1"}
        return real(request)

    monkeypatch.setattr(support_runtime, "runtime_probe_manifest", manifest)

    request, saved = _saved(tmp_path, capsys)
    assert saved["vllm_producer"] == "dynamo" and "measure_power" not in saved
    assert _flag(fpm_cli_args(request, output_dir=tmp_path / "plan", plan_only=True), "--fpm-vllm-producer") == "dynamo"

    other = tmp_path / "other.yaml"
    with pytest.raises(SystemExit):
        cli.main([*_init_args(other), "--vllm-producer", "aisim"])
    assert "collection.vllm_producer: aisim cannot collect a profile that holds an accepted runtime probe" in (
        capsys.readouterr().err
    )
    assert not other.exists()

    # A clock belongs to the launcher. Init chose Dynamo's worker for this profile, so the refusal gives the probe
    # as the reason and does not ask for the launcher, which the profile cannot have.
    clock = tmp_path / "clock.yaml"
    with pytest.raises(SystemExit):
        cli.main([*_init_args(clock), "--timing-source", "host"])
    error = capsys.readouterr().err
    assert (
        "--timing-source cannot be used with a profile that holds an accepted runtime probe: such a request keeps "
        "Dynamo's vLLM worker, which times on the host clock"
    ) in error
    assert "requires vllm_producer: aisim" not in error
    assert not clock.exists()


def test_the_plan_says_which_self_benchmark_measures_the_grid(tmp_path, capsys):
    launches = {}
    for name, flags in (("aisim", ()), ("dynamo", ("--vllm-producer", "dynamo"))):
        path, root = tmp_path / f"{name}.yaml", tmp_path / name
        assert cli.main([*_init_args(path), *flags]) == 0
        assert cli.main(["onboard", "plan", "-c", str(path), "--output-dir", str(root)]) == 0
        capsys.readouterr()
        plan = json.loads((root / "support-plan.json").read_text())
        launches[name] = plan["fpm"]["launch"]
        # The collector command that the plan records names its producer. The collector plans the launcher for the vLLM
        # version of an image, and no image was read: the plan of its request records the guided preview.
        command = plan["fpm"]["plan_command"]
        assert json.loads((root / "commands.json").read_text())["fpm_plan_local"] == command
        if name == "dynamo":
            assert command[1:3] == ["-m", "collector.fpm_forward"]
            assert _flag(command, "--fpm-vllm-producer") == name
        else:
            assert command == [
                *("aisim", "onboard", "collect-fpm", "--config", str(root / "request.yaml")),
                *("--output-dir", str(root)),
            ]

    assert "AISim's vLLM self-benchmark generates and measures the feasible grid" in launches["aisim"]
    assert "Dynamo self-benchmark generates and measures the feasible grid" in launches["dynamo"]


# ---------------------------------------------------------------------------------------------------------------
# A runtime probe runs Dynamo's worker: probe-runtime, import-observations, acceptance, plan and collect-fpm
# ---------------------------------------------------------------------------------------------------------------

_PROBE_REFUSAL = (
    "draft_request.collection.vllm_producer: aisim cannot be probed: the runtime probe runs Dynamo's vLLM worker "
    "with an instrumentation bundle, which AISim's launcher does not start, and the collection of the imported "
    "profile is held against that probe; set collection.vllm_producer: dynamo in the draft request, which needs "
    "a Dynamo vLLM runtime image whose worker has --benchmark-mode"
)
_REQUEST_REFUSAL = (
    "collection.vllm_producer: aisim cannot collect a profile that holds an accepted runtime probe: the probe ran "
    "Dynamo's vLLM worker with an instrumentation bundle, which AISim's launcher does not start, and the "
    "collection is held against that probe; set collection.vllm_producer: dynamo (onboard init --vllm-producer "
    "dynamo), which needs a Dynamo vLLM runtime image whose worker has --benchmark-mode"
)


def _probe_preview(checkpoint, index, output) -> tuple[int, dict]:
    code = cli.main(
        [
            "onboard",
            "probe-runtime",
            "--checkpoint",
            str(checkpoint),
            "--configuration",
            "tp2",
            "--instrumentation",
            str(index.parent / "manifest.yaml"),
            "--output-dir",
            str(output),
        ]
    )
    return code, output


def _draft_of_a_new_request(tmp_path, checkpoint, launch, capsys) -> dict:
    """The request that ``onboard init --model-config`` writes for the model and the launch of the probe fixture."""
    state = _load(checkpoint)
    identity = launch["identity"]
    precision = state.configurations["tp2"].inputs["precision"]
    overrides = tmp_path / "resource-overrides.json"
    overrides.write_text(
        json.dumps({name: precision[name] for name in ("fmha_quant_mode", "kv_cache_dtype") if name in precision})
    )
    path = tmp_path / "init-request.yaml"
    arguments = {
        "model": identity["model"],
        "model_revision": identity["model_revision"],
        "model_kind": identity["model_kind"],
        "framework_version": identity["framework_version"],
        "gpu": identity["gpu"],
        "interconnect": identity["interconnect"],
        "sm": identity.get("sm"),
        "model_config": state.inputs["model_config"],
        "resource_overrides": overrides,
        "tensor_parallel": 2,
        "context_length": 4096,
        "max_num_tokens": 1024,
        "max_batch_size": 64,
        "gpu_memory_utilization": 0.9,
        "prefill_cudagraph_policy": "runtime",
    }
    flags = [
        part
        for name, value in arguments.items()
        if value is not None
        for part in ("--" + name.replace("_", "-"), str(value))
    ]
    assert cli.main(["onboard", "init", "--output", str(path), *flags]) == 0
    capsys.readouterr()
    return yaml.safe_load(path.read_text())


def _replace_draft(checkpoint, draft: dict) -> None:
    # A draft is a merge patch, so the old one is removed first.
    state = _load(checkpoint)
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": None}}},
        expected_revision=state.revision,
        accept=[],
    )
    save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": draft}}},
        expected_revision=state.revision,
        accept=[],
    )


def _deployment_flags(deployment: dict) -> list[str]:
    flags = []
    for name, value in deployment.items():
        flag = "--" + name.replace("_", "-")
        for item in value if name == "container_mount" else [value]:
            flags.extend((flag, json.dumps(item) if name == "extra_env" else str(item)))
    return flags


def test_a_probe_refuses_the_draft_of_a_new_request_until_it_names_dynamos_worker(tmp_path, capsys):
    checkpoint, index, launch = _campaign(tmp_path, capacity_multiplier=10)

    # A draft that names no producer is probed, as it was before the option existed.
    code, _ = _probe_preview(checkpoint, index, tmp_path / "preview-legacy")
    assert code == 0 and json.loads(capsys.readouterr().out)["status"] == "preview"

    # The documented session: the request of a default onboard init is the draft of the configuration.
    draft = _draft_of_a_new_request(tmp_path, checkpoint, launch, capsys)
    assert draft["collection"]["vllm_producer"] == "aisim" and "measure_power" not in draft["collection"]
    _replace_draft(checkpoint, draft)

    code, output = _probe_preview(checkpoint, index, tmp_path / "preview-aisim")
    result = json.loads(capsys.readouterr().out)
    assert code == 1 and result["status"] == "failed"
    assert result["configurations"]["tp2"] == {"status": "incomplete", "diagnostics": [_PROBE_REFUSAL]}
    assert not (output / "probe-plan.json").exists()

    refused = tmp_path / "drafts-aisim"
    assert _import(checkpoint, index, refused, configurations=["tp2"]) == 1
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    assert result["status"] == "incomplete" and _PROBE_REFUSAL in result["diagnostics"]
    assert "request" not in result
    # The refused import keeps its validation of the evidence and writes no request, and its directory is used.
    assert (refused / "configuration-001" / "validation.json").exists()
    assert not list(refused.rglob("request.yaml"))
    with pytest.raises(SystemExit):
        _import(checkpoint, index, refused, configurations=["tp2"])
    assert "runtime import output must be a fresh directory" in capsys.readouterr().err

    # The way out the refusal names: the draft is edited to Dynamo's worker, and nothing else.
    state = _load(checkpoint)
    save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": {"collection": {"vllm_producer": "dynamo"}}}}},
        expected_revision=state.revision,
        accept=[],
    )
    code, _ = _probe_preview(checkpoint, index, tmp_path / "preview-dynamo")
    assert code == 0 and json.loads(capsys.readouterr().out)["status"] == "preview"
    assert _import(checkpoint, index, tmp_path / "drafts-dynamo", configurations=["tp2"]) == 0
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    saved = yaml.safe_load(Path(result["request"]).read_text())["collection"]
    request = SupportRequest.from_yaml(result["request"])
    assert support_runtime.runtime_probe_manifest(request) is not None
    # No power setting stays behind from the launcher, so the collection measures power as Dynamo's worker does.
    assert saved["vllm_producer"] == "dynamo" and "measure_power" not in saved
    assert request.collection.measure_power is True
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    root = tmp_path / "collection"
    assert cli.main(["onboard", "plan", "--config", result["request"], "--output-dir", str(root)]) == 0
    capsys.readouterr()
    preview = [
        "onboard",
        "collect-fpm",
        "--config",
        result["request"],
        "--output-dir",
        str(root),
        *_deployment_flags(launch["deployment"]),
    ]
    assert cli.main(preview) == 0
    command = capsys.readouterr().out.strip().splitlines()[-1].split()
    assert _flag(command, "--fpm-vllm-producer") == "dynamo"
    assert "--fpm-runtime-instrumentation" in command and "--no-fpm-measure-power" not in command


def test_a_probe_refuses_a_draft_of_aisims_launcher_that_holds_no_profile(tmp_path, capsys):
    checkpoint, index, _launch = _campaign(tmp_path, capacity_multiplier=10)
    state = _load(checkpoint)
    draft = state.configurations["tp2"].draft_request
    assert "fpm_profile" not in draft and "vllm_producer" not in draft.get("collection", {})

    # The draft that names no producer is probed, as it was before the option existed.
    code, _ = _probe_preview(checkpoint, index, tmp_path / "preview-legacy")
    assert code == 0 and json.loads(capsys.readouterr().out)["status"] == "preview"

    # The same draft, still without a profile, is refused once it names the launcher.
    state = _load(checkpoint)
    save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": {"collection": {"vllm_producer": "aisim"}}}}},
        expected_revision=state.revision,
        accept=[],
    )
    assert "fpm_profile" not in _load(checkpoint).configurations["tp2"].draft_request
    code, output = _probe_preview(checkpoint, index, tmp_path / "preview-aisim")
    result = json.loads(capsys.readouterr().out)
    assert code == 1 and result["status"] == "failed"
    assert result["configurations"]["tp2"] == {"status": "incomplete", "diagnostics": [_PROBE_REFUSAL]}
    assert not (output / "probe-plan.json").exists()


def test_a_request_of_aisims_launcher_that_holds_a_probe_is_refused_by_its_request_field(tmp_path, capsys):
    checkpoint, index, launch = _campaign(tmp_path, capacity_multiplier=10)
    assert _import(checkpoint, index, tmp_path / "drafts", configurations=["tp2"]) == 0
    result = json.loads(capsys.readouterr().out)["configurations"]["tp2"]
    state = _load(checkpoint)
    save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    imported = SupportRequest.from_yaml(result["request"])
    assert support_runtime.runtime_probe_manifest(imported) is not None

    # The imported request names no producer and is collected by Dynamo's worker with the bundle of its probe.
    assert imported.collection.vllm_producer is None
    command = fpm_cli_args(imported, output_dir=tmp_path / "legacy", plan_only=True)
    assert "--fpm-runtime-instrumentation" in command and "--fpm-vllm-producer" not in command
    assert cli.main(["onboard", "plan", "--config", result["request"], "--output-dir", str(tmp_path / "legacy")]) == 0
    capsys.readouterr()

    def named(producer: str):
        payload = imported.model_dump(mode="json", exclude_none=True)
        payload["collection"]["vllm_producer"] = producer
        path = tmp_path / f"{producer}.yaml"
        path.write_text(yaml.safe_dump(payload, sort_keys=False))
        return path, SupportRequest.from_yaml(path)

    # So is the request that names Dynamo's worker.
    _path, dynamo = named("dynamo")
    command = fpm_cli_args(dynamo, output_dir=tmp_path / "dynamo", plan_only=True)
    assert "--fpm-runtime-instrumentation" in command and _flag(command, "--fpm-vllm-producer") == "dynamo"

    # The request that names AISim's launcher is refused before a plan is written, and by its own field.
    path, aisim = named("aisim")
    with pytest.raises(ValueError) as refusal:
        fpm_cli_args(aisim, output_dir=tmp_path / "aisim", plan_only=True)
    assert str(refusal.value) == _REQUEST_REFUSAL
    root = tmp_path / "aisim"
    deployment = _deployment_flags(launch["deployment"])
    for arguments in (
        ["onboard", "plan", "--config", str(path), "--output-dir", str(root)],
        ["onboard", "collect-fpm", "--config", str(path), "--output-dir", str(root), *deployment],
    ):
        with pytest.raises(SystemExit) as stopped:
            cli.main(arguments)
        assert stopped.value.code == 2
        error = capsys.readouterr().err
        assert _REQUEST_REFUSAL in error
        # Not the collector's refusal of its own flags, which names no request field.
        assert "--fpm-runtime-instrumentation is not supported" not in error
    assert not root.exists()

    # A draft that holds the probe is not accepted once it names the launcher.
    state = _load(checkpoint)
    state, _ = save_checkpoint(
        checkpoint,
        patch={"configurations": {"tp2": {"draft_request": {"collection": {"vllm_producer": "aisim"}}}}},
        expected_revision=state.revision,
        accept=[],
    )
    assert state.configurations["tp2"].acceptance is None
    with pytest.raises(ValueError) as refusal:
        save_checkpoint(checkpoint, patch={}, expected_revision=state.revision, accept=["tp2"])
    assert str(refusal.value) == _PROBE_REFUSAL


# ---------------------------------------------------------------------------------------------------------------
# onboard init --parallel-configs: an entry names the producer of its own configuration
# ---------------------------------------------------------------------------------------------------------------


def _entry_requests(tmp_path, capsys, name: str, entries: list[dict], *flags: str) -> dict[int, tuple]:
    """The request and its saved collection that init writes for each entry, by tensor-parallel size."""
    # Several configurations cannot share the bytes of one rank, so every entry declares its own.
    rank_local = {name: value for name, value in _OVERRIDES.items() if name.endswith(("_bytes", "_per_token"))}
    shared = {name: value for name, value in _OVERRIDES.items() if name not in rank_local}
    source, resources = _files(tmp_path, overrides=shared)
    choices = tmp_path / f"{name}.yaml"
    choices.write_text(yaml.safe_dump([{**entry, "resource_overrides": rank_local} for entry in entries]))
    root = tmp_path / name
    args = _config_args(root, source, resources, tensor_parallel=None, framework_version="0.35.0")
    args[args.index("--output")] = "--output-dir"
    assert cli.main([*args, *flags, "--parallel-configs", str(choices)]) == 0
    capsys.readouterr()
    saved = {}
    for entry in json.loads((root / "onboarding.json").read_text())["configurations"]:
        collection = yaml.safe_load(Path(entry["request"]).read_text())["collection"]
        saved[entry["topology"]["tensor_parallel"]] = (SupportRequest.from_yaml(entry["request"]), collection)
    return saved


def _power(saved: tuple) -> tuple[str | None, bool]:
    request, _collection = saved
    return request.collection.vllm_producer, request.collection.measure_power


def test_an_entry_that_names_dynamos_worker_keeps_the_power_window(tmp_path, capsys):
    plain = [{"tensor_parallel": 1}, {"tensor_parallel": 2}]
    entry = _entry_requests(
        tmp_path, capsys, "entry", [{"tensor_parallel": 1, "collection": {"vllm_producer": "dynamo"}}, plain[1]]
    )
    shared = _entry_requests(tmp_path, capsys, "shared", plain, "--vllm-producer", "dynamo")

    # The entry that names no producer keeps the launcher of the shared request.
    assert _power(entry[2]) == ("aisim", False)
    # The producer measures the same whether the entry or the command line names it, and saves the same request.
    assert _power(entry[1]) == _power(shared[1]) == ("dynamo", True)
    assert entry[1][1] == shared[1][1] and "measure_power" not in entry[1][1]
    assert request_id(entry[1][0]) == request_id(shared[1][0])
    command = fpm_cli_args(entry[1][0], output_dir=tmp_path / "plan", plan_only=True)
    assert _flag(command, "--fpm-vllm-producer") == "dynamo" and "--no-fpm-measure-power" not in command


def test_an_entry_that_names_aisims_launcher_under_a_dynamo_request_measures_no_power(tmp_path, capsys):
    entry = _entry_requests(
        tmp_path,
        capsys,
        "reverse",
        [{"tensor_parallel": 1, "collection": {"vllm_producer": "aisim"}}, {"tensor_parallel": 2}],
        "--vllm-producer",
        "dynamo",
    )

    assert _power(entry[1]) == ("aisim", False)
    assert _power(entry[2]) == ("dynamo", True)


def test_an_entry_that_states_its_power_setting_keeps_it(tmp_path, capsys):
    entry = _entry_requests(
        tmp_path,
        capsys,
        "stated",
        [
            {"tensor_parallel": 1, "collection": {"vllm_producer": "dynamo", "measure_power": False}},
            {"tensor_parallel": 2},
        ],
    )

    assert _power(entry[1]) == ("dynamo", False)
    assert entry[1][1]["measure_power"] is False


# ---------------------------------------------------------------------------------------------------------------
# A request that was saved before the option existed
# ---------------------------------------------------------------------------------------------------------------


def test_a_request_without_the_key_is_collected_by_dynamos_worker(tmp_path, monkeypatch):
    legacy = _request()
    explicit_none = _request(vllm_producer=None, timing_source=None)

    assert (legacy.collection.vllm_producer, legacy.collection.producer) == (None, "dynamo")
    assert legacy.collection.measure_power is True
    # Its saved form and its identity are those it had before the option existed.
    assert "vllm_producer" not in legacy.model_dump(mode="json")["collection"]
    assert "timing_source" not in legacy.model_dump(mode="json")["collection"]
    assert legacy.model_dump(mode="json") == explicit_none.model_dump(mode="json")
    assert request_id(legacy) == request_id(explicit_none) != request_id(_request(vllm_producer="aisim"))

    # The command its plan recorded names no producer, so the producer is added wherever it is previewed or run.
    command = fpm_cli_args(legacy, output_dir=tmp_path, plan_only=True)
    assert "--fpm-vllm-producer" not in command
    assert execution_command(legacy, command) == [*command, "--fpm-vllm-producer", "dynamo"]
    options = FPMCollectionOptions.from_args(_parser().parse_args(execution_command(legacy, command)[3:]))
    assert (options.vllm_producer, options.measure_power) == ("dynamo", True)
    # Left alone, the collector would plan the recorded command for its own default, the launcher.
    assert FPMCollectionOptions.from_args(_parser().parse_args(command[3:])).vllm_producer == "aisim"

    # Where the collector's default is Dynamo's worker, the recorded command is run as it is.
    monkeypatch.setattr(fpm_contract, "FPM_DEFAULT_VLLM_PRODUCER", "dynamo")
    assert execution_command(legacy, command) == command


@pytest.mark.parametrize("case", ["no-profile", "pending-memory", "decode-role", "unresolved-version"])
def test_a_plan_that_was_saved_before_the_option_existed_is_kept_to_the_byte(tmp_path, capsys, case):
    # The stored documents are those of the writers before the option existed (fixtures/legacy_onboarding/README.md).
    root = tmp_path / "plan"
    request = _pre_rename_plan(root, case, name="plans-before-vllm-producer.json")
    saved = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert all(b"vllm_producer" not in text and b"vllm-producer" not in text for text in saved.values())
    assert (request.collection.vllm_producer, request.collection.producer) == (None, "dynamo")

    # The current writer gives the same request, plan and commands, and the check accepts what was saved.
    _plan, documents = _plan_documents(request, root)
    assert documents == saved
    check_plan(request, root)
    again = ["onboard", "plan", "-c", str(root / "request.yaml"), "--output-dir", str(root), "--overwrite"]
    assert cli.main(again) == 0
    assert {path: (root / path).read_bytes() for path in saved} == saved
    capsys.readouterr()
    if case == "unresolved-version":
        return

    recorded = json.loads(saved[Path("commands.json")])["fpm_plan_local"]
    hardware = None if case == "no-profile" else root / "systems/h200_sxm.yaml"
    assert fpm_cli_args(request, output_dir=root, plan_only=True, hardware_path=hardware) == recorded
    # It is previewed and run with the recorded command and the producer that it was planned for.
    assert execution_command(request, recorded) == [*recorded, "--fpm-vllm-producer", "dynamo"]
    options = FPMCollectionOptions.from_args(_parser().parse_args(execution_command(request, recorded)[3:])).to_dict()
    assert "vllm_producer" not in options and "timing_source" not in options
    if case == "no-profile":
        # The preview of a request with a profile reads the configuration of its model, and this model has none.
        collect = ["onboard", "collect-fpm", "-c", str(root / "request.yaml"), "--output-dir", str(root)]
        assert cli.main(collect) == 0
        assert shlex.split(capsys.readouterr().out) == [*recorded, "--fpm-vllm-producer", "dynamo"]


@pytest.mark.parametrize(
    ("collection", "message"),
    [
        ({"vllm_producer": "aisim", "measure_power": True}, "measure_power is not supported with vllm_producer: aisim"),
        ({"timing_source": "host"}, "timing_source selects the clock of AISim's vLLM producer"),
        ({"vllm_producer": "dynamo", "timing_source": "auto"}, "requires vllm_producer: aisim"),
        ({"vllm_producer": "sglang"}, "Input should be 'aisim' or 'dynamo'"),
        ({"vllm_producer": "aisim", "timing_source": "gpu"}, "Input should be 'auto', 'cuda-event' or 'host'"),
    ],
)
def test_the_request_refuses_what_the_collector_would_refuse(collection, message):
    with pytest.raises(ValueError, match=message):
        CollectionSpec.model_validate(collection)


def test_a_saved_request_holds_a_power_setting_only_where_it_is_a_choice():
    # A request without the key, and a request of Dynamo's worker: False opts out of the power window, and the
    # saved form keeps it, as it did before the option existed.
    for collection in ({}, {"vllm_producer": "dynamo"}):
        saved = _request(**collection).model_dump(mode="json", exclude_none=True)["collection"]
        assert "measure_power" not in saved
        saved = _request(**collection, measure_power=False).model_dump(mode="json", exclude_none=True)["collection"]
        assert saved["measure_power"] is False

    # A request of AISim's launcher measures none, whether or not its input says so, and saves no setting.
    request = _request(vllm_producer="aisim", timing_source="cuda-event")
    stated = _request(vllm_producer="aisim", timing_source="cuda-event", measure_power=False)
    saved = request.model_dump(mode="json", exclude_none=True)
    assert request.collection.measure_power is False and stated.collection.measure_power is False
    assert "measure_power" not in saved["collection"]
    assert (saved["collection"]["vllm_producer"], saved["collection"]["timing_source"]) == ("aisim", "cuda-event")
    assert stated.model_dump(mode="json", exclude_none=True) == saved
    assert request_id(stated) == request_id(request)
    assert SupportRequest.model_validate(saved) == request


def test_a_new_request_edited_to_dynamos_worker_measures_power(tmp_path, capsys):
    # The documented way to change the producer of a saved request is to edit collection.vllm_producer.
    _request_of_init, saved = _saved(tmp_path, capsys)
    path = tmp_path / "request.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["collection"]["vllm_producer"] = "dynamo"
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    edited = SupportRequest.from_yaml(path)

    assert edited.collection.measure_power is True
    command = fpm_cli_args(edited, output_dir=tmp_path / "plan", plan_only=True)
    assert _flag(command, "--fpm-vllm-producer") == "dynamo" and "--no-fpm-measure-power" not in command
    # The edit gives the request that init writes for Dynamo's worker.
    other = tmp_path / "dynamo"
    other.mkdir()
    named, _ = _saved(other, capsys, "--vllm-producer", "dynamo")
    assert edited == named and request_id(edited) == request_id(named)


# ---------------------------------------------------------------------------------------------------------------
# Readiness
# ---------------------------------------------------------------------------------------------------------------


def _plan(producer: str, version: str):
    return SimpleNamespace(
        backend="vllm",
        runtime_instrumentation=None,
        runtime_backend_version=version,
        options=SimpleNamespace(vllm_producer=producer),
        cells=(),
    )


@pytest.mark.parametrize("producer", ["aisim", "dynamo"])
def test_rank_cpu_records_are_optional_only_where_no_observer_runs(producer):
    # Either producer stages the observers on an audited release, so their records are required there.
    assert not _missing_cpu_records_are_optional(_plan(producer, "0.33.0"))
    assert not _missing_cpu_records_are_optional(_plan(producer, "0.35.0"))
    assert _missing_cpu_records_are_optional(_plan(producer, "0.34.0"))


def _matching_plan(request: SupportRequest, **options):
    """A FAKE saved plan that holds exactly what the request asks for; ``options`` change single plan options."""
    from collector.fpm_forward.config import FPM_WARMUP_ITERATIONS

    scheduler = request.scheduler_limits()
    collection = request.collection
    values = {
        "vllm_max_model_len": request.search.context_length,
        "max_num_batched_tokens": scheduler["max_batched_tokens"],
        "max_num_seqs": scheduler["max_sequences"],
        "prefill_cudagraph_policy": collection.prefill_cudagraph_policy,
        "max_prefill_cudagraph_size": collection.max_prefill_cudagraph_size,
        "worker_type": request.worker_type,
        "cudagraph_mode": collection.cudagraph_mode,
        "cudagraph_capture_sizes": None,
        "max_cudagraph_capture_size": collection.max_cudagraph_capture_size,
        "gpu_memory_utilization": collection.memory_fraction,
        "measure_power": collection.measure_power,
        "vllm_producer": collection.producer,
        "timing_source": collection.timing_source or ("cuda-event" if collection.producer == "aisim" else None),
        "warmup_iterations": FPM_WARMUP_ITERATIONS,
    }
    return SimpleNamespace(
        model_path=request.identity.model,
        system=request.identity.gpu,
        backend=request.identity.framework,
        capability=SimpleNamespace(aic_database_version=request.identity.framework_version),
        runtime_backend_version="0.35.0",
        fpm_profile=request.fpm_profile,
        options=SimpleNamespace(**{**values, **options}),
        cells=(),
    )


def test_a_saved_campaign_matches_a_request_of_the_same_producer_only():
    aisim = _request(vllm_producer="aisim")
    dynamo = _request(vllm_producer="dynamo", measure_power=False)
    legacy = _request(measure_power=False)

    assert _matches_request(aisim, _matching_plan(aisim))
    assert _matches_request(dynamo, _matching_plan(dynamo))
    # A request without the key was planned for Dynamo's worker, and matches a campaign of that worker.
    assert _matches_request(legacy, _matching_plan(dynamo))
    assert _matches_request(legacy, _matching_plan(legacy))
    # The other producer's campaign of the same settings is not this request's evidence.
    assert not _matches_request(aisim, _matching_plan(aisim, vllm_producer="dynamo", timing_source=None))
    assert not _matches_request(dynamo, _matching_plan(dynamo, vllm_producer="aisim", timing_source="host"))
    assert not _matches_request(legacy, _matching_plan(legacy, vllm_producer="aisim", timing_source="host"))
    # The producer is compared by itself, also where a plan names no clock.
    assert not _matches_request(legacy, _matching_plan(legacy, vllm_producer="aisim"))


@pytest.mark.parametrize("named", [None, "auto"])
@pytest.mark.parametrize(("version", "derived"), [("0.35.0", "cuda-event"), ("0.35.0rc1", "host"), ("0.34.0", "host")])
def test_a_request_that_names_no_clock_matches_a_campaign_on_the_derived_one(named, version, derived):
    request = _request(vllm_producer="aisim", **({} if named is None else {"timing_source": named}))

    for source in ("cuda-event", "host"):
        plan = _matching_plan(request, timing_source=source)
        plan.runtime_backend_version = version
        assert _matches_request(request, plan) is (source == derived)


def test_a_request_that_names_a_clock_matches_a_campaign_on_that_clock_only():
    named = _request(vllm_producer="aisim", timing_source="host")

    assert _matches_request(named, _matching_plan(named))
    assert not _matches_request(named, _matching_plan(named, timing_source="cuda-event"))


# ---------------------------------------------------------------------------------------------------------------
# A profile with pending memory: either producer observes it on the releases that the observers are audited for
# ---------------------------------------------------------------------------------------------------------------

_DECLARE = (
    "Either declare the four non-KV memory values of the profile (weights_bytes, activations_bytes, "
    "runtime_overhead_bytes and comm_overhead_bytes) and plan again, or collect on an image of vLLM 0.33.0 or 0.35.0."
)
_STARTS_ON = "AISim's vLLM launcher starts on vLLM 0.33.0 or later"
_BASELINE = "Selected profile deployment; memory is pending and this collection does not observe it. "
_PERMITTED = "Collection is permitted; prediction, recommendation and replay require resolved memory."
# A data label that is no release number. Nothing is held against a first release by it.
_NO_RELEASE = "0.32.x"


def _unobserved_note(version: str, *, label: bool = False) -> str:
    """The note of a request whose image, or whose ``label`` while the image is unread, has no audited observers."""
    unread = "That version is the data label of the request; the version of the image decides once it is read. "
    return (
        f"The FPM profile has pending memory, and the memory observers are not audited for vLLM {version}: a "
        "collection of AISim's vLLM launcher (collection.vllm_producer: aisim) records no runtime memory there, so "
        f"onboard finalize cannot resolve the memory of this request. {unread if label else ''}Prediction, "
        f"recommendation and replay require resolved memory. {_DECLARE}"
    )


def _unstarted_note(version: str) -> str:
    """The note of a request whose label, while the image is unread, is a release too old for the launcher."""
    return (
        f"The FPM profile has pending memory. {_STARTS_ON}, so this request collects no timings and observes no "
        f"memory on an image of vLLM {version}. Collect with collection.vllm_producer: dynamo on a vLLM release that "
        "the memory observers are audited for, which needs a Dynamo vLLM runtime image whose worker has "
        "--benchmark-mode."
    )


def _expected(version: str, *, label: bool = False) -> tuple[str, str] | None:
    """The note and the baseline rule of a pending request of the launcher, or None where the launcher observes.

    For the releases of these tests: 0.33.0, 0.33.1 and 0.35.0 stand for the audited releases that the launcher
    starts on, 0.34.0 for one that is not audited, and 0.32.0 (audited) and 0.31.0 (not audited) are older than its
    first release, which only a label can say here: a request whose image runs such a release is refused.
    """
    if version != _NO_RELEASE:
        release = tuple(int(part) for part in version.split("."))
        if release < (0, 33, 0):
            assert label
            refused = f"The collector refuses this collection on an image of vLLM {version}: {_STARTS_ON}."
            return _unstarted_note(version), _BASELINE + refused
        if release != (0, 34, 0):
            return None
    return _unobserved_note(version, label=label), _BASELINE + _PERMITTED


def _profile_request(tmp_path, version: str | None, *flags: str, pending: bool = True) -> list[str]:
    """The ``onboard init`` command of a profile request; without activations_bytes its memory is pending.

    Without a version the request names none, and the image supplies it when the collection is executed.
    """
    overrides = {name: value for name, value in _OVERRIDES.items() if not pending or name != "activations_bytes"}
    source, resources = _files(tmp_path, overrides=overrides)
    # The collector plan of a preview reads the model config from this local checkpoint directory.
    model = tmp_path / "model-checkpoint"
    model.mkdir(exist_ok=True)
    (model / "config.json").write_bytes(source.read_bytes())
    path = tmp_path / "request.yaml"
    return [
        *_config_args(path, source, resources, framework_version=version, model=str(model), model_kind="dense"),
        *flags,
    ]


def _planned(tmp_path, capsys, version: str, *flags: str, pending: bool = True):
    """Init and plan a profile request: the request, the plan directory and what ``onboard plan`` wrote to stderr."""
    assert cli.main(_profile_request(tmp_path, version, *flags, pending=pending)) == 0
    capsys.readouterr()
    root = tmp_path / "plan"
    assert cli.main(["onboard", "plan", "--config", str(tmp_path / "request.yaml"), "--output-dir", str(root)]) == 0
    return SupportRequest.from_yaml(root / "request.yaml"), root, capsys.readouterr().err


@pytest.mark.parametrize(
    ("producer", "version"),
    [
        # The request form that was saved before the option existed first.
        ("no-key", "0.33.0"),
        ("no-key", "0.34.0"),
        ("dynamo", "0.33.0"),
        ("dynamo", "0.34.0"),
        ("aisim", "0.33.0"),
        ("aisim", "0.35.0"),
    ],
)
def test_a_pending_profile_that_its_producer_observes_gets_no_note(
    tmp_path, capsys, old_request_form, producer, version
):
    if producer == "no-key":
        old_request_form()
    request, root, stderr = _planned(
        tmp_path, capsys, version, *(("--vllm-producer", "dynamo") if producer == "dynamo" else ())
    )

    assert request.collection.vllm_producer == (None if producer == "no-key" else producer)
    assert request.profile_deployment().resources.memory_source == "pending"
    assert launcher_memory_note(request) is None and stderr == ""
    plan = json.loads((root / "support-plan.json").read_text())
    observed = version != "0.34.0"
    assert plan["fpm"]["scheduling_policy"] == (_SYNCHRONOUS_POLICY if observed else _NATIVE_TIMING_POLICY)
    assert plan["prerequisites"][0]["detail"] == (
        _OBSERVED_PENDING_MEMORY_DETAILS[version] if observed else _SAVED_PENDING_MEMORY_DETAIL
    )
    assert "finalize" in json.loads((root / "commands.json").read_text())


@pytest.mark.parametrize("version", ["0.34.0", "0.32.0", "0.31.0", "0.32.x"])
def test_a_pending_profile_that_the_launcher_cannot_observe_gets_a_note_and_is_not_refused(tmp_path, capsys, version):
    request, root, stderr = _planned(tmp_path, capsys, version)
    # The label stands for the release of the image until the image is read. On a release older than the first that
    # the launcher starts on, the note names the collector's refusal instead of promising timings.
    note, baseline = _expected(version, label=True)
    promised = version in ("0.34.0", _NO_RELEASE)

    assert request.collection.vllm_producer == "aisim"
    assert request.profile_deployment().resources.memory_source == "pending"
    assert request.identity.runtime_framework_version is None
    assert launcher_memory_note(request) == note
    assert stderr == note + "\n"
    # The plan says the same, and nothing that holds only for a collection that observes the memory.
    text = (root / "support-plan.json").read_text()
    plan = json.loads(text)
    assert plan["prerequisites"][0] == {
        "id": "model_integration",
        "status": "runtime_memory_pending",
        "detail": f"Identity, precision, topology and cache geometry are declared. {note}",
    }
    assert plan["fpm"]["scheduling_policy"] == _NATIVE_TIMING_POLICY
    assert plan["search"]["baseline_rule"] == baseline
    assert ("Collection is permitted" in text) is promised
    # Whether a decode row of the release can be used is not known here.
    assert "Timings can be collected" not in text
    for observed_only in ("Runtime memory is collected during worker initialization", "Run onboard finalize"):
        assert observed_only not in text
    commands = json.loads((root / "commands.json").read_text())
    assert "finalize" not in commands and "fpm_run_local" in commands
    check_plan(request, root)

    # A label alone refuses nothing: the preview waits for the image, and says the note too.
    assert cli.main(["onboard", "collect-fpm", "--config", str(root / "request.yaml"), "--output-dir", str(root)]) == 0
    captured = capsys.readouterr()
    assert captured.err == note + "\n"
    assert json.loads(captured.out)["status"] == "pending_runtime_version"


def _observed_plan(work, capsys, label: str, runtime: str, *, pending: bool = True):
    """Plan a profile request that holds the observed version of its image: the plan directory and the stderr."""
    work.mkdir(exist_ok=True)
    assert cli.main(_profile_request(work, label, pending=pending)) == 0
    path = work / "request.yaml"
    payload = yaml.safe_load(path.read_text())
    payload["identity"]["runtime_framework_version"] = runtime
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    root = work / "plan"
    capsys.readouterr()
    assert cli.main(["onboard", "plan", "--config", str(path), "--output-dir", str(root)]) == 0
    return root, capsys.readouterr().err


@pytest.mark.parametrize(
    ("label", "runtime"),
    [
        # The observed version of the image decides, whatever the label says.
        ("0.33.0", "0.33.0"),
        ("0.33.1", "0.33.1"),
        ("0.34.0", "0.33.0"),
        ("0.34.0", "0.35.0"),
        ("0.35.0", "0.35.0"),
        ("0.33.0", "0.34.0"),
        ("0.35.0", "0.34.0"),
        ("0.34.0", "0.34.0"),
        # A label older than the first release of the launcher, which says nothing once the image is read.
        ("0.32.0", "0.34.0"),
        ("0.32.0", "0.35.0"),
    ],
)
def test_the_memory_note_follows_the_image(tmp_path, capsys, label, runtime):
    root, stderr = _observed_plan(tmp_path, capsys, label, runtime)
    expected = _expected(runtime)
    assert stderr == ("" if expected is None else expected[0] + "\n")
    text = (root / "support-plan.json").read_text()
    plan = json.loads(text)
    if expected is not None:
        note, baseline = expected
        assert plan["prerequisites"][0]["detail"].endswith(f"are declared. {note}")
        assert plan["search"]["baseline_rule"] == baseline
    else:
        # The texts speak of the image too, whatever the label says.
        assert plan["fpm"]["scheduling_policy"] == _SYNCHRONOUS_POLICY
        assert f"initialization for vLLM {runtime} layouts" in plan["prerequisites"][0]["detail"].replace(
            "supported ", ""
        )
    assert ("finalize" in json.loads((root / "commands.json").read_text())) is (expected is None)
    check_plan(SupportRequest.from_yaml(root / "request.yaml"), root)

    # The collector plans the request.
    assert cli.main(["onboard", "collect-fpm", "--config", str(root / "request.yaml"), "--output-dir", str(root)]) == 0
    error = capsys.readouterr().err
    assert error == ("" if expected is None else note + "\n")

    # With declared memory there is nothing to say.
    declared, stderr = _observed_plan(tmp_path / "declared", capsys, label, runtime, pending=False)
    assert stderr == ""
    collect = ["onboard", "collect-fpm", "--config", str(declared / "request.yaml"), "--output-dir", str(declared)]
    assert cli.main(collect) == 0
    assert capsys.readouterr().err == ""


def test_an_external_system_request_of_aisims_launcher_gets_no_memory_note(tmp_path, capsys):
    # An external launcher collects the timings of such a request, so the launcher's note is not about it. The memory
    # observers are not audited for this release, which is what the note would say.
    system = tmp_path / "hardware.yaml"
    system.write_text("gpu: {sm_version: 99, mem_capacity: 85899345920}\nnode: {num_gpus_per_node: 2}\n")
    request, root, stderr = _planned(tmp_path, capsys, "0.34.0", "--system-spec", str(system))

    assert request.collection.vllm_producer == "aisim" and request.system_spec is not None
    assert request.profile_deployment().resources.memory_source == "pending"
    assert launcher_memory_note(request) is None and stderr == ""
    text = (root / "support-plan.json").read_text()
    plan = json.loads(text)
    assert "AISim's vLLM launcher" not in text
    assert plan["fpm"]["collection_execution"] == "external_launcher_required"
    assert plan["search"]["baseline_rule"] == "The selected profile still needs resolved memory for Replay."
    commands = json.loads((root / "commands.json").read_text())
    assert "fpm_run_local" not in commands and "finalize" not in commands
    assert cli.main(["onboard", "collect-fpm", "--config", str(root / "request.yaml"), "--output-dir", str(root)]) == 0
    error = capsys.readouterr().err
    assert "separately qualified launcher" in error and "pending memory" not in error


def test_a_declared_profile_of_aisims_launcher_gets_no_memory_note(tmp_path, capsys):
    request, root, stderr = _planned(tmp_path, capsys, "0.35.0", pending=False)

    assert request.collection.vllm_producer == "aisim"
    assert request.profile_deployment().resources.memory_source == "declared"
    assert launcher_memory_note(request) is None and stderr == ""
    assert "memory is pending" not in (root / "support-plan.json").read_text()
    assert cli.main(["onboard", "collect-fpm", "--config", str(root / "request.yaml"), "--output-dir", str(root)]) == 0
    assert "pending memory" not in capsys.readouterr().err


# The request form that was saved before the option existed first, then the two producers by name.
@pytest.mark.parametrize("producer", ["no-key", "dynamo", "aisim"])
@pytest.mark.parametrize("version", ["0.35.0", "0.34.0", "0.33.0", "0.32.0", "0.31.0"])
def test_the_profile_review_says_who_observes_pending_memory(
    tmp_path, capsys, monkeypatch, old_request_form, producer, version
):
    if producer == "no-key":
        old_request_form()
    _terminal(monkeypatch, ["accept"])
    flags = ("--interactive", *(("--vllm-producer", "dynamo") if producer == "dynamo" else ()))
    assert cli.main(_profile_request(tmp_path, version, *flags)) == 0
    review = capsys.readouterr().out.rsplit("Review FPM profile before saving:", 1)[1].splitlines()
    request = SupportRequest.from_yaml(tmp_path / "request.yaml")

    assert request.collection.vllm_producer == (None if producer == "no-key" else producer)
    assert "  Memory source: pending." in review
    # What the review says of the memory observation on this release.
    observed = (
        f"  Memory is observed during initialized vLLM {version} collection."
        if version in ("0.35.0", "0.33.0", "0.32.0")
        else "  Memory observation currently supports vLLM 0.27.0, 0.32.0, 0.33.0, 0.35.0; "
        "this version can collect timings only."
    )
    finalize = "  Displayed byte estimates are planning evidence. Finalize the collected memory before simulation."
    # The review prints the note that the plan of the request records.
    notes = [line for line in review if "pending memory" in line]
    expected = _expected(version, label=True) if producer == "aisim" else None
    if expected is not None:
        assert notes == [f"  {expected[0]}"]
        assert observed not in review and finalize not in review
    else:
        assert observed in review and finalize in review
        assert not notes


# The request form that was saved before the option existed first, then the two producers by name.
@pytest.mark.parametrize("producer", ["no-key", "dynamo", "aisim"])
def test_the_review_of_a_request_without_a_version_names_the_releases_that_its_producer_observes(
    tmp_path, capsys, monkeypatch, old_request_form, producer
):
    if producer == "no-key":
        old_request_form()
    _terminal(monkeypatch, ["accept"])
    flags = ("--interactive", *(("--vllm-producer", "dynamo") if producer == "dynamo" else ()))
    assert cli.main(_profile_request(tmp_path, None, *flags)) == 0
    review = capsys.readouterr().out.rsplit("Review FPM profile before saving:", 1)[1].splitlines()
    request = SupportRequest.from_yaml(tmp_path / "request.yaml")

    assert request.identity.framework_version is None
    assert request.collection.vllm_producer == (None if producer == "no-key" else producer)
    assert "  Memory source: pending." in review
    assert "  No activation or non-KV byte estimate is required." in review
    finalize = "  Displayed byte estimates are planning evidence. Finalize the collected memory before simulation."
    assert finalize in review
    releases = "0.33.0, 0.35.0" if producer == "aisim" else "0.27.0, 0.32.0, 0.33.0, 0.35.0"
    assert (
        f"  Memory is observed if the image runs vLLM {releases}; on another version the collection holds timings only."
        in review
    )


# ---------------------------------------------------------------------------------------------------------------
# The producer of a new request from init to the formal campaign, on a FAKE cluster
# ---------------------------------------------------------------------------------------------------------------

_VERSION = "0.35.0"
# A release that the launcher starts on and the memory observers are not audited for. It has no GPU iteration
# timing.
_UNOBSERVED_VERSION = "0.34.0"
# The first release that the launcher starts on. The observers are audited for it, and it has no GPU iteration timing.
_OLDEST_VERSION = "0.33.0"
_SIZES = ("sizes-profile",)
# What the FAKE cluster writes to stderr when a cell starts.
_CELL_STARTS = "FAKE cluster: a cell starts"


def _fake_cluster(monkeypatch, folder, launched: list, version: str) -> None:
    """Replace the cluster and the vLLM of its image, and nothing else of the collector or the guided route.

    A cell runs the real launcher with the FAKE vLLM of the host tests (collector/test_fpm_vllm_host_path.py), so its
    rank files are those that the launcher writes, with FAKE limits and times. ``launched`` gets the phase, the
    campaign (smoke or formal) and the staged file names of every cell that ran.
    """
    from collector.fpm_forward import planner, repeatability, runner

    from aisim.support import versioning

    from .collector import test_fpm_vllm_host_path as host
    from .collector._results_dir import redirect_results_dir

    results = folder / "results"
    redirect_results_dir(monkeypatch, results)
    monkeypatch.setattr(runner, "REMOTE_WORKDIR", str(folder / "fpm-bench"))

    class Pod(host._Pod):
        workdir = folder / "fpm-bench"

        def __init__(self, manifest, cell_dir, **settings):
            self.campaign = cell_dir.parent.parent
            # The guided route makes the plan itself, and the pod reads the one that it saved.
            self.plan = repeatability.load_repeatability_source(self.campaign)
            super().__init__(manifest, cell_dir, **settings)

        def execute(self, pods, *, timeout_seconds):
            print(_CELL_STARTS, file=sys.stderr)
            super().execute(pods, timeout_seconds=timeout_seconds)
            run = "smoke" if self.campaign.name == "smoke" else "formal"
            launched.append((self.cell.workload_kind, run, sorted(path.name for path in self.workdir.iterdir())))
            if "fpm_memory_vllmbench_scheduler.FpmResourceVllmBenchScheduler" in self.launched_with:
                self._observe_memory()

        def _observe_memory(self):
            """Write what the memory observers write in a pod of one rank."""
            from .test_onboard_finalization import _memory

            options = self.plan.options
            records = _memory(
                json.loads((results / "collector-provenance.json").read_text()),
                self.cell.workload_kind,
                self.plan.model_path,
                self.plan.fpm_profile.model_revision,
            )
            for record, name in zip(records, ("worker-dp0-tp0-pp0", "scheduler-dp0"), strict=True):
                config = record["resolved_config"]
                config["model_config"]["max_model_len"] = options.vllm_max_model_len
                config["scheduler_config"].update(
                    max_num_batched_tokens=options.max_num_batched_tokens, max_num_seqs=options.max_num_seqs
                )
                graph = json.loads((results / "benchmark.json").read_text())["engine"]["native"]["graph"]
                config["compilation_config"].update(
                    cudagraph_mode=graph["mode"],
                    cudagraph_capture_sizes=graph["capture_sizes"],
                    max_cudagraph_capture_size=graph["max_capture_size"],
                )
                for group in record["cache"]["groups"]:
                    # The pool of 900 blocks holds the 32,768 tokens of context of the request.
                    group["block_size_tokens"] = 64
                (results / f"fpm-memory-{name}.json").write_text(json.dumps(record))

    Pod.results, Pod.log = results, []
    # The checkpoint is a local folder, whose configuration comes from no commit.
    observe = host._observe_workers
    monkeypatch.setattr(host, "_observe_workers", lambda folder, _commit: observe(folder, None))
    monkeypatch.setattr(planner, "_git_revision", lambda: "test-source-revision")
    monkeypatch.setattr(runner, "KubernetesCellRunner", Pod)
    # The image is asked for its vLLM version once, before the first cell.
    monkeypatch.setattr(versioning, "detect_runtime_versions", lambda *_, **__: {"backend_version": version})


def _step(capsys, arguments: list[str]) -> SimpleNamespace:
    code = cli.main(arguments)
    captured = capsys.readouterr()
    return SimpleNamespace(code=code, out=captured.out, err=captured.err)


@pytest.fixture
def default_walk(request, tmp_path, monkeypatch, capsys):
    """Guided onboarding with the producer that a new request gets: init, plan, preview, smoke, a preview of the
    resolved request, formal, readiness.

    The parameter is the request: with a profile whose memory is declared (default) or pending, or without a profile.
    ``-no-version`` marks the request that names no vLLM version. The image of an ``observed-profile``, whose memory
    is pending too, runs _VERSION as that of every other request; the image of a ``pending-profile`` runs
    _UNOBSERVED_VERSION, and that of an ``oldest-profile`` _OLDEST_VERSION. A ``sizes-profile`` is an
    ``observed-profile`` of a decode role with a list of capture sizes.
    """
    kind = getattr(request, "param", "declared-profile")
    launched: list = []
    versions = {"pending": _UNOBSERVED_VERSION, "oldest": _OLDEST_VERSION}
    image_version = versions.get(kind.partition("-")[0], _VERSION)
    _fake_cluster(monkeypatch, tmp_path, launched, image_version)
    path = tmp_path / "request.yaml"
    if kind == "no-profile":
        model = tmp_path / "model-checkpoint"
        model.mkdir()
        (model / "config.json").write_text(json.dumps(_CONFIG))
        init = _init_args(path, model=str(model), framework_version=_VERSION, context_length=512)
        init += ["--tensor-parallel", "1", "--max-num-tokens", "128", "--max-batch-size", "16"]
        init += ["--input-tokens", "64", "--output-tokens", "16"]
    else:
        version = None if kind.endswith("-no-version") else image_version
        flags = ("--worker-type", "decode", "--cudagraph-capture-sizes", "1", "2", "32") if kind in _SIZES else ()
        init = _profile_request(tmp_path, version, *flags, pending=not kind.startswith("declared-profile"))
    assert cli.main(init) == 0
    capsys.readouterr()
    planned = tmp_path / "plan"
    plan = _step(capsys, ["onboard", "plan", "--config", str(path), "--output-dir", str(planned)])
    assert plan.code == 0

    def collect(root, *flags):
        return [
            "onboard",
            "collect-fpm",
            "--config",
            str(root / "request.yaml"),
            "--output-dir",
            str(root),
            "--image",
            f"vllm/vllm-openai:v{image_version}",
            *flags,
        ]

    preview = _step(capsys, collect(planned))
    smoke = _step(capsys, collect(planned, "--execute", "--smoke"))
    # The smoke run asked the image for its vLLM version and bound the request to it in a directory of its own.
    root = planned / "runtime-resolved"
    resolved = _step(capsys, collect(root))
    formal = _step(capsys, collect(root, "--execute"))
    readiness = _step(capsys, collect(root, "--check-readiness"))
    return SimpleNamespace(
        kind=kind,
        version=image_version,
        saved=yaml.safe_load(path.read_text())["collection"],
        planned=planned,
        root=root,
        plan=plan,
        preview=preview,
        smoke=smoke,
        resolved=resolved,
        formal=formal,
        readiness=readiness,
        launched=launched,
        collect=collect,
    )


@pytest.mark.parametrize(
    "default_walk",
    ["declared-profile", "observed-profile", "oldest-profile", "pending-profile", "no-profile"],
    indirect=True,
)
def test_a_new_request_runs_from_init_to_readiness_with_aisims_launcher(default_walk, monkeypatch, capsys):
    walk = default_walk
    pending = walk.kind == "pending-profile"
    gpu_clock = walk.version == _VERSION

    # The request names the launcher, and neither a power setting nor a clock of its own.
    assert walk.saved["vllm_producer"] == "aisim"
    assert "measure_power" not in walk.saved and "timing_source" not in walk.saved
    for step in (walk.preview, walk.smoke, walk.resolved, walk.formal, walk.readiness):
        assert step.code == 0, step.err
    # There is no command to preview before the image has said which vLLM it runs.
    preview = json.loads(walk.preview.out)
    assert preview["status"] == "pending_runtime_version"
    assert preview["next"] == (
        f"Use --execute --image IMAGE to detect the target runtime version. IMAGE is {LAUNCHER_IMAGE}."
    )
    command = shlex.split(walk.resolved.out)
    assert _flag(command, "--fpm-vllm-producer") == "aisim" and "--no-fpm-measure-power" in command
    assert _flag(command, "--fpm-runtime-backend-version") == walk.version
    assert f'K8sConfig.k8s_image="vllm/vllm-openai:v{walk.version}"' in command
    # A pending profile is collected on a release without audited observers, with the note on every step that reads
    # the request.
    for step in (walk.preview, walk.smoke, walk.resolved, walk.formal):
        # The preview has not read the image.
        assert (_unobserved_note(walk.version, label=step is walk.preview) in step.err) is pending

    # Both phases ran once in the smoke run and once in the formal run, from the files of the launcher.
    assert sorted(cell[:2] for cell in walk.launched) == [
        ("decode", "formal"),
        ("decode", "smoke"),
        ("prefill", "formal"),
        ("prefill", "smoke"),
    ]
    for _phase, _campaign_name, staged in walk.launched:
        assert "vllmbench_launcher.py" in staged and "vllmbench_scheduler.py" in staged
        # Not the preflight of Dynamo's runtime, and the observers of the workers on an audited release only. The
        # scheduler class of the memory observer is staged with the launcher, and only a launch that names it uses it.
        assert "preflight.py" not in staged
        scheduler = "fpm_memory_vllmbench_scheduler.py"
        assert [name for name in staged if name.startswith("fpm_memory")] == (
            [scheduler] if pending else ["fpm_memory_observer.py", scheduler, "fpm_memory_worker.py"]
        )
    (plan_path,) = (walk.root / "fpm-artifacts").glob("*/collection-plan.json")
    options = json.loads(plan_path.read_text())["options"]
    assert (options["vllm_producer"], options["timing_source"]) == (
        "aisim",
        "cuda-event" if gpu_clock else "host",
    )
    assert "measure_power" not in options

    # The formal run published a pair on the clock of the release, and the campaign is this request's readiness
    # evidence.
    (metadata,) = (walk.root / "systems/data").rglob("fpm_forward_perf.metadata.json")
    published = json.loads(metadata.read_text())
    assert published["measurement_policy"] == (
        "vllm_selfbench_ar_model_step_cuda_v1" if gpu_clock else "dynamo_native_single_sample_v1"
    )
    assert published["backend_version"] == walk.version
    for report in (json.loads((walk.root / "fpm-readiness.json").read_text()), json.loads(walk.readiness.out)):
        assert report["status"] == "ready" and report["ready_for_full_collection"]
        assert {item["cell"]["workload_kind"] for item in report["selected_cells"]} == {"prefill", "decode"}
        assert {(item["status"], item["campaign"]) for item in report["selected_cells"]} == {("ready", "formal")}

    # A resumed formal run of the complete campaign starts no cell.
    from collector.fpm_forward import runner

    monkeypatch.setattr(runner, "KubernetesCellRunner", lambda *_, **__: pytest.fail("a complete campaign ran a cell"))
    assert cli.main(walk.collect(walk.root, "--execute", "--resume")) == 0
    capsys.readouterr()
    assert len(walk.launched) == 4


def _finalize(root, target) -> list[str]:
    paths = ("--config", str(root / "request.yaml"), "--output-dir", str(root), "--resolved-output-dir", str(target))
    return ["onboard", "finalize", *paths]


@pytest.mark.parametrize(
    "default_walk", ["observed-profile", "observed-profile-no-version", "oldest-profile"], indirect=True
)
def test_finalize_resolves_the_pending_memory_of_a_launcher_campaign(default_walk, tmp_path, capsys):
    root, target = default_walk.root, tmp_path / "resolved"
    assert default_walk.formal.code == 0
    # The plan names the command, and nothing on the way says that the memory stays pending.
    planned = json.loads((root / "commands.json").read_text())["finalize"]
    assert planned == ["aisim", *_finalize(root, root.with_name(root.name + "-resolved"))]
    for step in (default_walk.plan, default_walk.preview, default_walk.smoke, default_walk.formal):
        assert "pending memory" not in step.err
    # Finalization refuses a cell that was scheduled asynchronously.
    scripts = list((root / "fpm-artifacts").glob("*/cells/*/run.sh"))
    assert len(scripts) == 2 and all(" --no-async-scheduling " in script.read_text() for script in scripts)

    assert cli.main(_finalize(root, target)) == 0
    capsys.readouterr()

    resources = SupportRequest.from_yaml(target / "request.yaml").profile_deployment().resources
    assert resources.memory_source == "runtime"
    # The smaller pool of the two phases, 900 blocks of 1,024 bytes, without its null block.
    assert resources.runtime_memory.kv_cache_bytes == 899 * 1024


@pytest.mark.parametrize("default_walk", ["sizes-profile"], indirect=True)
def test_finalize_takes_the_capture_size_that_vllm_adds_to_the_reviewed_list(default_walk, tmp_path, capsys):
    """vLLM 0.35.0 adds the limit of sequences to a list with a larger size, and every step accepts the one size."""
    root, target = default_walk.root, tmp_path / "resolved"
    assert json.loads((root / "fpm-readiness.json").read_text())["status"] == "ready"
    graphs = [
        json.loads(path.read_text())["resolved_config"]["compilation_config"]["cudagraph_capture_sizes"]
        for path in (root / "fpm-artifacts").rglob("fpm-memory-*.json")
    ]
    assert len(graphs) == 2 * len(default_walk.launched) and {tuple(sizes) for sizes in graphs} == {(1, 2, 8, 32)}

    assert cli.main(_finalize(root, target)) == 0
    capsys.readouterr()

    request = SupportRequest.from_yaml(target / "request.yaml")
    assert list(request.collection.cudagraph_capture_sizes) == [1, 2, 32]
    assert request.profile_deployment().resources.memory_source == "runtime"


def test_finalization_takes_the_clock_that_the_collector_froze_for_a_request_that_names_none(default_walk):
    from aisim.support import finalization

    root = default_walk.root
    request = SupportRequest.from_yaml(root / "request.yaml")
    (plan_path,) = (root / "fpm-artifacts").glob("*/collection-plan.json")
    assert request.collection.timing_source is None
    assert json.loads(plan_path.read_text())["options"]["timing_source"] == "cuda-event"

    # The saved options equal the reviewed ones with the derived clock, so the verification goes on to the cells,
    # where it asks for the memory records that a collection of a declared profile does not hold.
    with pytest.raises(ValueError, match="runtime memory worker rank evidence is incomplete"):
        finalization._verify_collection(request, root)

    # A request that names another clock than the campaign froze was not collected by this campaign.
    payload = request.model_dump(mode="json", exclude_none=True)
    payload["collection"]["timing_source"] = "host"
    with pytest.raises(ValueError, match="saved collection options differ from the reviewed runtime and collection"):
        finalization._verify_collection(SupportRequest.model_validate(payload), root)
    # Nor was a request that names no producer, which is one of Dynamo's worker.
    collection = payload["collection"]
    del collection["timing_source"], collection["vllm_producer"]
    collection["measure_power"] = False
    with pytest.raises(ValueError, match="saved collection options differ from the reviewed runtime and collection"):
        finalization._verify_collection(SupportRequest.model_validate(payload), root)


@pytest.mark.parametrize("default_walk", ["pending-profile-no-version"], indirect=True)
def test_a_request_without_a_version_gets_the_memory_note_with_its_first_execute(default_walk):
    walk = default_walk
    note = _unobserved_note(walk.version)
    request = SupportRequest.from_yaml(walk.planned / "request.yaml")

    # While the request names no version, nothing says what the image runs: no note, and a plan that waits for it.
    assert request.collection.vllm_producer == "aisim" and request.identity.framework_version is None
    assert request.profile_deployment().resources.memory_source == "pending"
    assert launcher_memory_note(request) is None and walk.plan.err == ""
    assert json.loads((walk.planned / "support-plan.json").read_text())["status"] == "pending_runtime_version"
    assert list(json.loads((walk.planned / "commands.json").read_text())) == ["fpm_run_local"]
    assert walk.preview.code == 0 and walk.preview.err == ""
    assert json.loads(walk.preview.out)["status"] == "pending_runtime_version"

    # The first execution reads the version of the image and says the note once, before a cell starts.
    assert walk.smoke.code == 0 and walk.smoke.err.count(note) == 1
    assert -1 < walk.smoke.err.index(note) < walk.smoke.err.index(_CELL_STARTS)
    resolved = SupportRequest.from_yaml(walk.root / "request.yaml")
    assert (resolved.identity.framework_version, resolved.identity.runtime_framework_version) == (
        walk.version,
        walk.version,
    )
    assert launcher_memory_note(resolved) == note
    # The plan of the resolved request is the plan of a request that names its version.
    assert "finalize" not in json.loads((walk.root / "commands.json").read_text())
    prerequisite = json.loads((walk.root / "support-plan.json").read_text())["prerequisites"][0]
    assert prerequisite["status"] == "runtime_memory_pending" and prerequisite["detail"].endswith(note)
    # The formal campaign of the resolved request says the note again and runs both phases.
    assert walk.formal.code == 0 and note in walk.formal.err
    assert sorted(cell[:2] for cell in walk.launched if cell[1] == "formal") == [
        ("decode", "formal"),
        ("prefill", "formal"),
    ]


@pytest.mark.parametrize("default_walk", ["pending-profile-no-version", "pending-profile"], indirect=True)
def test_finalize_answers_a_pending_launcher_campaign_with_the_memory_note(default_walk, tmp_path, capsys):
    root, target = default_walk.root, tmp_path / "resolved"
    assert default_walk.formal.code == 0 and "finalize" not in json.loads((root / "commands.json").read_text())

    with pytest.raises(SystemExit) as stopped:
        cli.main(_finalize(root, target))
    assert stopped.value.code == 2
    assert _unobserved_note(default_walk.version) in capsys.readouterr().err
    assert not target.exists()
