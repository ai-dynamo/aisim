# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the folder of a self-benchmark cell of a registry backend. No SGLang, no GPU, no pod.

``selfbench_host.render_cell`` writes the folder of a cell from the request of one attempt: the three files of
the Generator for the launch that the backend declares, the frozen request of the Generator, the environment of
the gate, the request file and the record of the launch. ``selfbench_host.operator_entries`` reads the entries
of the deployment inputs under the names that a request replaces; what each name is for a cell is held in
``test_fpm_selfbench_entries``. Every cell comes from a real collection plan of the backend ``sglang``, made by
the helpers of ``test_fpm_sglang_backend``: the models, the image name and the limits of an engine are FAKE
there, and named so.

Nothing of the launcher runs here. ``run.sh`` of a cell is run with a FAKE ``python3`` that writes down what it
was started with, and the two files that the gate sources are sourced by a shell.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from collector.fpm_forward import planner, runner, selfbench_host, selfbench_registry
from collector.fpm_forward.config import archive_generator_overrides, semantic_generator_overrides
from collector.fpm_forward.planner import BackendPolicy
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.selfbench_api import Launch
from collector.fpm_forward.types import ParallelTopology

from .test_fpm_selfbench_contract import RUNTIME
from .test_fpm_sglang_backend import (
    BACKEND,
    DEPLOYMENT,
    ENGINE,
    FAKE_IMAGE,
    LAUNCHER,
    REQUEST,
    TOKEN_BUDGET,
    _bare_environ,
    _cell,
    _changed,
    _dep_plan,
    _plan,
    _policy,
    _refusal,
    _request,
    _with_environment,
    _with_worker_environment,
    grid,
    launcher,
)

pytestmark = pytest.mark.unit

ATTEMPT = "attempt-1"
COMMAND_LINE_START = "engine_command=("
# The last line of every ``run.sh``: the command is started by path, as the leader of its own session, so that
# the gate can signal the process group of the engine.
EXEC_LINE = (
    "exec python3 -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \"${engine_command[@]}\""
)
# The files of the folder of a cell.
CELL_FILES = [
    "collector-runtime-env.sh",
    "fpm_env.sh",
    "generator-request.json",
    "k8s_deploy.yaml",
    "launch.json",
    "request.json",
    "run.sh",
]


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_retired_name_in_the_environment(monkeypatch):
    """Take the names that a request replaces out of the environment of a test. A plan of the Slurm executor is
    refused for such a name in the environment of the collector, so no test here depends on the shell that runs
    it."""
    for name in contract.RETIRED_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _derive(plan, cell, overrides, *, smoke: bool = False):
    """The entries and the request of the first attempt of ``cell``, as the cell loop of the runner derives them:
    the entries of the operator first, then the request values, then the request."""
    entries = selfbench_host.operator_entries(BACKEND, plan, cell, overrides, smoke=smoke)
    values = selfbench_host.request_values(
        plan, cell, entries.generator_overrides, smoke=smoke, entries=entries.request_values
    )
    return entries, selfbench_host.build_request(plan, cell, values, attempt_id=ATTEMPT)[0]


def _render(plan, cell, folder: Path, overrides=None, *, smoke: bool = False, **keywords) -> Launch:
    """Write the folder of ``cell`` into ``folder`` as the cell loop of the runner does."""
    folder.mkdir(parents=True, exist_ok=True)
    entries, request = _derive(plan, cell, DEPLOYMENT if overrides is None else overrides, smoke=smoke)
    return selfbench_host.render_cell(plan, cell, folder, request=request, entries=entries, smoke=smoke, **keywords)


def _planned_with(plan, overrides: dict):
    """``plan`` as a plan of the deployment inputs ``overrides``.

    The cell loop holds the inputs of a run to the digest of the inputs its plan was made with. A test that
    hands the cell loop an entry which its plan was made without gives the plan that digest, so the entry is
    read where a cell is derived and nowhere before.
    """
    digest = planner._canonical_hash(semantic_generator_overrides(overrides))
    return dataclasses.replace(plan, generator_config_sha256=digest)


def _render_vllm(plan, cell, folder: Path) -> None:
    """The folder of the same cell as a cell of Dynamo's vLLM worker, to compare with."""
    folder.mkdir(parents=True, exist_ok=True)
    runner._render_cell(dataclasses.replace(plan, backend="vllm"), cell, folder, DEPLOYMENT)


def _files(folder: Path) -> dict[str, str]:
    return {path.name: path.read_text() for path in sorted(folder.iterdir())}


def _command(folder: Path) -> list[str]:
    """The tokens of the one command line of the ``run.sh`` of a cell."""
    lines = [line for line in (folder / "run.sh").read_text().splitlines() if line.startswith(COMMAND_LINE_START)]
    assert len(lines) == 1
    assert lines[0].endswith(")")
    return shlex.split(lines[0][len(COMMAND_LINE_START) : -1])


def _exports(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("export ")]


def _source_as_the_gate(folder: Path, *names: str) -> list[str]:
    """Source the two files of ``folder`` in the order of the gate (runtime/fpm_exec.sh) and print the words of
    the preflight array, then the variables ``names``, one a line."""
    program = (
        'source "$1/fpm_env.sh"; source "$1/collector-runtime-env.sh"; shift; '
        'printf "%s\\n" "${fpm_preflight_command[@]}"; '
        'for name in "$@"; do printf "%s\\n" "${!name}"; done'
    )
    sourced = subprocess.run(
        ["bash", "-c", program, "bash", str(folder), *names],
        env={"PATH": os.environ["PATH"]},
        check=True,
        capture_output=True,
        text=True,
    )
    return sourced.stdout.splitlines()


def _start_run_script(tmp_path: Path, folder: Path, **environment: str) -> dict:
    """Run ``run.sh`` of ``folder`` and return what its command was started with.

    ``python3`` is a FAKE: it runs the ``-c`` program of the last line of run.sh with the real interpreter. That
    program calls setsid and starts ``python3`` again, which is this FAKE once more, with the words of the
    command after the program. It writes them down with its environment and ends; nothing of the launcher runs.
    The shell gets ``PATH``, what the dynamic loader reads and ``environment``, and no other variable of this
    session.
    """
    record = tmp_path / "started.json"
    recorder = tmp_path / "fake_python3.py"
    recorder.write_text(
        "import json, os, sys\n"
        "if sys.argv[1] == '-c':\n"
        "    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])\n"
        "started = {'argv': sys.argv[1:], 'session_leader': os.getsid(0) == os.getpid(), 'environ': dict(os.environ)}\n"
        f"with open({str(record)!r}, 'w') as handle:\n"
        "    json.dump(started, handle)\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    fake_python3 = bin_dir / "python3"
    fake_python3.write_text(
        f'#!/usr/bin/env bash\nexec {shlex.quote(sys.executable)} {shlex.quote(str(recorder))} "$@"\n'
    )
    fake_python3.chmod(0o755)
    completed = subprocess.run(
        ["bash", str(folder / "run.sh")],
        env={**_bare_environ(), "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", **environment},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(record.read_text())


# ---------------------------------------------------------------------------------------------------------------
# The folder of a cell
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("phase", "gate_wait"), [("prefill", 16980), ("decode", 15120)])
def test_the_folder_of_a_cell_is_that_of_a_vllm_cell_with_the_declared_launch(tmp_path, monkeypatch, phase, gate_wait):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, phase)
    _render_vllm(plan, cell, tmp_path / "vllm")

    launch = _render(plan, cell, tmp_path / "sglang")

    vllm, sglang = _files(tmp_path / "vllm"), _files(tmp_path / "sglang")
    assert list(sglang) == CELL_FILES
    assert [name for name in CELL_FILES if name not in vllm] == ["launch.json", "request.json"]
    # run.sh holds the command of the launch, token for token, and starts it as the last thing it does.
    assert tuple(_command(tmp_path / "sglang")) == launch.spec.engine_command
    budget = f" {TOKEN_BUDGET}" if phase == "prefill" else ""
    assert _command(tmp_path / "sglang") == f"{LAUNCHER} {REQUEST} {ENGINE}{budget}".split()
    sglang_lines, vllm_lines = sglang["run.sh"].splitlines(), vllm["run.sh"].splitlines()
    assert sglang_lines[-1] == vllm_lines[-1] == EXEC_LINE
    # Every other line of it is a line of the wrapper of the vLLM cell, in the same order. What the vLLM wrapper
    # holds beyond them is its own command with the code that completes it, and what it sets for an engine
    # that reads variables where a cell of the registry reads its request: the two warm-up switches, the
    # result file, the cache folder of the dataset with the block that finds one, and the label of the worker.
    remaining = iter(vllm_lines)
    assert all(line in remaining for line in sglang_lines if not line.startswith(COMMAND_LINE_START))
    only_vllm = [line.strip() for line in vllm_lines if line.strip().startswith("export ") and line not in sglang_lines]
    assert only_vllm == [
        "export DYN_BENCH_KV_WARMUP=on",
        "export DYN_BENCH_PREFILL_REAL_SEED=on",
        "export DYN_FPM_BENCHMARK_OUTPUT_PATH=/results/benchmark.json",
        "export DYN_BENCH_KV_WARMUP_CACHE_DIR",
        'export DYN_FPM_WORKER_ID="${DYN_FPM_WORKER_ID:-${FPM_RUN_ID:-fpm}-node${FPM_NODE_RANK}}"',
    ]
    # No file of the cell holds a retired name: the pod reads none, and a cell without entries of the operator
    # sets none.
    for name, text in sglang.items():
        assert not [retired for retired in contract.RETIRED_ENV_NAMES if re.search(rf"\b{retired}\b", text)], name
    # The hardware environment of the Generator stays.
    assert "export NCCL_CUMEM_ENABLE=1" in sglang_lines
    # fpm_env.sh differs in the wait of the gate, the version of the result file and the lifecycle of a declared
    # launch: the engine ends by itself and no etcd is started.
    declared = [line for line in sglang["fpm_env.sh"].splitlines() if line not in vllm["fpm_env.sh"].splitlines()]
    assert declared == [
        "# variables listed in fpm_contract.FPM_ENV_EXPORTED_VARS and FPM_LAUNCH_ENV_VARS.",
        f"export FPM_WAIT_TIMEOUT_SECONDS={gate_wait}",
        "export FPM_RESULT_SCHEMA_VERSION=4",
        "export FPM_EXITS_WHEN_DONE=1",
        "export FPM_DISCOVERY=none",
    ]
    # One value names the result file: the request, the launch and the gate hold it, and the path stands in
    # no other file of the cell.
    request = json.loads(sglang["request.json"])
    assert request["run"]["output_path"] == launch.spec.output_path == "/results/benchmark.json"
    assert "export FPM_BENCHMARK_OUTPUT_PATH=/results/benchmark.json" in sglang["fpm_env.sh"].splitlines()
    holders = [name for name, text in sglang.items() if "/results/benchmark.json" in text]
    assert holders == ["fpm_env.sh", "request.json"]
    for name in ("run.sh", "fpm_env.sh"):
        subprocess.run(["bash", "-n", str(tmp_path / "sglang" / name)], check=True)
    for name in vllm:
        assert (tmp_path / "sglang" / name).stat().st_mode == (tmp_path / "vllm" / name).stat().st_mode, name


def test_the_manifest_is_that_of_a_vllm_cell_without_its_working_directory(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    _render_vllm(plan, cell, tmp_path / "vllm")

    _render(plan, cell, tmp_path / "sglang")

    vllm_lines = (tmp_path / "vllm" / "k8s_deploy.yaml").read_text().splitlines(keepends=True)
    sglang_text = (tmp_path / "sglang" / "k8s_deploy.yaml").read_text()
    assert [line.strip() for line in vllm_lines if "workingDir" in line] == [
        "workingDir: /workspace/examples/backends/vllm"
    ]
    assert sglang_text == "".join(line for line in vllm_lines if "workingDir" not in line)
    pod = yaml.safe_load(sglang_text)
    assert pod["kind"] == "Pod"
    (container,) = pod["spec"]["containers"]
    assert "workingDir" not in container
    assert container["image"] == FAKE_IMAGE
    assert container["resources"]["limits"]["nvidia.com/gpu"] == "2"
    # The render got the hash of the SGLang plan, and the runner selects the pods of a cell by its label.
    labels = pod["metadata"]["labels"]
    assert labels["aiconfigurator.nvidia.com/plan"] == plan.sha256[:16]
    assert labels["aiconfigurator.nvidia.com/cell"] == cell.cell_id
    assert runner._expected_nodes(tmp_path / "sglang" / "k8s_deploy.yaml") == 1


def test_dep_cell_asks_the_gate_for_two_rank_files_and_the_pod_for_two_gpus(tmp_path, monkeypatch):
    plan = _dep_plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode", "dep")

    _render(plan, cell, tmp_path / "cell")

    # The gate waits for one rank file for each data-parallel rank of the one node.
    exports = _exports((tmp_path / "cell" / "fpm_env.sh").read_text())
    for line in ("export FPM_NODE_COUNT=1", "export FPM_DATA_PARALLEL_SIZE=2", "export FPM_LOCAL_DATA_PARALLEL_SIZE=2"):
        assert line in exports
    # The pod asks for one GPU for each rank.
    pod = yaml.safe_load((tmp_path / "cell" / "k8s_deploy.yaml").read_text())
    (container,) = pod["spec"]["containers"]
    assert container["resources"]["limits"]["nvidia.com/gpu"] == "2"
    assert "workingDir" not in container


def test_the_folder_holds_the_request_and_the_record_of_the_launch(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    folder = tmp_path / "cell"

    launch = _render(plan, cell, folder)

    # The request file holds the bytes of the launch, whose digest a result of the attempt echoes.
    text = (folder / "request.json").read_bytes()
    assert text == launch.request_text.encode("utf-8")
    assert hashlib.sha256(text).hexdigest() == launch.request_sha256
    request = json.loads(text)
    assert (request["run"]["cell_id"], request["run"]["attempt_id"]) == (cell.cell_id, ATTEMPT)
    # The record of the launch: the arguments of the engine, the whole command, what is staged, the preflight,
    # the wait of the gate, the wait of the host and the digest of the request.
    assert json.loads((folder / "launch.json").read_text()) == {
        "engine_argv": f"{ENGINE} {TOKEN_BUDGET}".split(),
        "engine_command": f"{LAUNCHER} {REQUEST} {ENGINE} {TOKEN_BUDGET}".split(),
        "staged_files": list(launch.staged_files),
        "preflight_command": ["python3", "/tmp/fpm-bench/sglbench_preflight.py"],
        "wait_timeout_seconds": 16980,
        "host_timeout_seconds": 20580,
        "request_sha256": launch.request_sha256,
    }
    # What the backend stages into the pod, as paths on the host: its files of the runtime folder, and the
    # request file of this folder.
    staged = selfbench_host.staged_files(launch, folder)
    assert [path.name for path in staged] == list(launch.staged_files)
    assert staged[-1] == folder / "request.json"
    assert {path.parent for path in staged[:-1]} == {RUNTIME}
    assert all(path.is_file() for path in staged)
    assert RUNTIME / "sglbench_launcher.py" in staged


def test_the_environment_of_the_gate_names_the_preflight_and_no_retired_name(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "decode")
    folder = tmp_path / "cell"

    _render(plan, cell, folder)

    text = (folder / "collector-runtime-env.sh").read_text()
    assert text.splitlines() == [
        "# Generated Collector deployment environment.",
        f"export FPM_RUN_ID={cell.cell_id}",
        "export FPM_READINESS_TIMEOUT_SECONDS=900",
        "fpm_preflight_command=(python3 /tmp/fpm-bench/sglbench_preflight.py)",
    ]
    assert not [name for name in contract.RETIRED_ENV_NAMES if name in text]
    # Sourced in the order of the gate, the two files give the preflight as an array of its words, the one
    # node, the readiness budget and the lifecycle of the declared launch.
    names = ("FPM_NODE_COUNT", "FPM_NODE_RANK", "FPM_READINESS_TIMEOUT_SECONDS", "FPM_EXITS_WHEN_DONE", "FPM_DISCOVERY")
    assert _source_as_the_gate(folder, *names) == [
        "python3",
        "/tmp/fpm-bench/sglbench_preflight.py",
        "1",
        "0",
        "900",
        "1",
        "none",
    ]
    # The array is not exported: a child of the gate does not inherit it.
    declared = subprocess.run(
        ["bash", "-c", 'source "$1/collector-runtime-env.sh"; declare -p fpm_preflight_command', "bash", str(folder)],
        env={"PATH": os.environ["PATH"]},
        check=True,
        capture_output=True,
        text=True,
    )
    assert declared.stdout.startswith("declare -a fpm_preflight_command=")


def test_a_public_control_of_the_operator_reaches_the_gate(tmp_path, monkeypatch):
    overrides = _with_environment(("DYN_FORWARDPASS_METRIC_PORT", "9123"), ("FPM_FINALIZATION_TIMEOUT_SECONDS", "77"))
    plan = _plan(tmp_path, monkeypatch, generator_overrides=overrides)
    cell = _cell(plan, "prefill")
    folder = tmp_path / "cell"

    _render(plan, cell, folder, overrides)

    # The port of the metrics endpoint is the one retired name that the file holds.
    assert (folder / "collector-runtime-env.sh").read_text().splitlines() == [
        "# Generated Collector deployment environment.",
        "export DYN_FORWARDPASS_METRIC_PORT=9123",
        "export FPM_FINALIZATION_TIMEOUT_SECONDS=77",
        f"export FPM_RUN_ID={cell.cell_id}",
        "export FPM_READINESS_TIMEOUT_SECONDS=900",
        "fpm_preflight_command=(python3 /tmp/fpm-bench/sglbench_preflight.py)",
    ]
    assert _source_as_the_gate(folder, "FPM_FINALIZATION_TIMEOUT_SECONDS", "DYN_FORWARDPASS_METRIC_PORT")[2:] == [
        "77",
        "9123",
    ]
    # Both are literals of the frozen request and exports of run.sh.
    frozen = json.loads((folder / "generator-request.json").read_text())["K8sConfig"]["extra_env"]
    assert frozen[:2] == [
        {"name": "DYN_FORWARDPASS_METRIC_PORT", "value": "9123"},
        {"name": "FPM_FINALIZATION_TIMEOUT_SECONDS", "value": "77"},
    ]
    script = (folder / "run.sh").read_text().splitlines()
    assert "export DYN_FORWARDPASS_METRIC_PORT=9123" in script
    assert "export FPM_FINALIZATION_TIMEOUT_SECONDS=77" in script


def test_a_preflight_word_with_a_blank_reaches_the_gate_as_one_word(tmp_path):
    words = ("python3", "/tmp/fpm bench/sglbench_preflight.py")
    # The gate sources fpm_env.sh before the file that names the preflight; an empty one stands for it here.
    (tmp_path / "fpm_env.sh").write_text("")

    selfbench_host._write_runtime_environment(tmp_path, [], words)

    assert _source_as_the_gate(tmp_path) == list(words)


def test_the_frozen_request_holds_what_the_generator_was_sent_without_the_warmup_defaults(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    folder = tmp_path / "cell"

    _render(plan, cell, folder)

    # The archive of the deployment inputs of a campaign declares the two warm-up switches for every backend.
    declared = [item["name"] for item in archive_generator_overrides(DEPLOYMENT)["K8sConfig"]["extra_env"]]
    assert declared == ["DYN_BENCH_KV_WARMUP", "DYN_BENCH_PREFILL_REAL_SEED"]
    # They are retired names that the pod of the cell does not read, and no file of the cell holds them as a
    # whole name.
    for name, text in _files(folder).items():
        assert not [switch for switch in declared if re.search(rf"\b{switch}\b", text)], name
    # The collector's own entry of the result file is a third retired name that the Generator is not sent: the
    # request and the launch carry the path. The frozen request holds the two entries that are left, and
    # neither the name of that entry nor the digest of its value.
    frozen = json.loads((folder / "generator-request.json").read_text())
    run_id = hashlib.sha256(cell.cell_id.encode()).hexdigest()
    assert frozen["K8sConfig"]["extra_env"] == [
        {"name": "FPM_RUN_ID", "value_from_env": "FPM_RUN_ID", "value_sha256": run_id},
        {"name": "FPM_READINESS_TIMEOUT_SECONDS", "value": "900"},
    ]
    text = (folder / "generator-request.json").read_text()
    assert "DYN_FPM_BENCHMARK_OUTPUT_PATH" not in text
    assert hashlib.sha256(b"/results/benchmark.json").hexdigest() not in text
    # The request of the cell names the result file, with the path the collector derives for the cell.
    assert json.loads((folder / "request.json").read_text())["run"]["output_path"] == "/results/benchmark.json"
    # The Generator is sent the deployment of the backend and no argument list: the launch is the whole command.
    assert frozen["backend"] == "sglang"
    assert frozen["params"]["agg"]["extra_cli_args"] == []
    # The limits of the engine are left to the image: the frozen request says so and holds no batch bound.
    assert frozen.get("preserve_engine_limits") is True
    assert '"max_batch_size"' not in (folder / "generator-request.json").read_text()


def test_the_environment_of_the_gate_is_derived_from_the_frozen_request_alone(tmp_path, monkeypatch):
    overrides = _with_environment(("FPM_FINALIZATION_TIMEOUT_SECONDS", "77"))
    plan = _plan(tmp_path, monkeypatch, generator_overrides=overrides)
    cell = _cell(plan, "prefill")
    folder = tmp_path / "cell"
    _render(plan, cell, folder, overrides)
    path = folder / "generator-request.json"
    frozen = json.loads(path.read_text())
    stored = frozen["K8sConfig"]["extra_env"]
    declared = {item["name"] for item in archive_generator_overrides(overrides)["K8sConfig"]["extra_env"]}

    def startup(expected, declared=declared):
        return selfbench_host._startup_environment(
            plan, cell, folder, expected_environment=expected, declared=declared, private=set(), smoke=False
        )

    # The result file of the cell is not among the entries: the frozen request does not hold it, and the gate
    # reads the path from fpm_env.sh.
    assert startup(stored) == [
        {"name": "FPM_FINALIZATION_TIMEOUT_SECONDS", "value": "77"},
        {"name": "FPM_RUN_ID", "value": cell.cell_id},
        {"name": "FPM_READINESS_TIMEOUT_SECONDS", "value": "900"},
    ]
    # A file that is not the one the render archived.
    with pytest.raises(ValueError, match="^public startup environment changed after the generator request was"):
        startup(stored[:-1])
    # A declared entry with a literal value that is no public control of the collector.
    edited = copy.deepcopy(frozen)
    edited["K8sConfig"]["extra_env"].append({"name": "SOME_SETTING", "value": "a-value"})
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="^public startup contains a private deployment input$"):
        startup(edited["K8sConfig"]["extra_env"], {*declared, "SOME_SETTING"})
    # An entry that the collector derives with another value than the file holds.
    edited = copy.deepcopy(frozen)
    edited["K8sConfig"]["extra_env"][-1]["value"] = "901"
    path.write_text(json.dumps(edited))
    with pytest.raises(
        ValueError, match="^public startup FPM_READINESS_TIMEOUT_SECONDS disagrees with the frozen generator request$"
    ):
        startup(edited["K8sConfig"]["extra_env"])


@pytest.mark.parametrize(
    ("options", "inputs"),
    [
        ({}, DEPLOYMENT),
        # Slurm takes no image from the deployment inputs, so the manifest names the default image of the
        # Generator, whose tag is a Dynamo release.
        ({"fpm_executor": "slurm", "fpm_slurm_container_image": FAKE_IMAGE}, {}),
    ],
    ids=["kubernetes", "slurm-without-an-image"],
)
def test_a_dynamo_release_among_the_deployment_inputs_reaches_no_rendered_file(tmp_path, monkeypatch, options, inputs):
    plan = _plan(tmp_path, monkeypatch, **options)
    cell = _cell(plan, "prefill")
    without, with_a_release = tmp_path / "without", tmp_path / "with"

    _render(plan, cell, without, inputs)
    _render(plan, cell, with_a_release, {**inputs, "generator_dynamo_version": "0.1.0"})

    # The two renders are of one attempt, so every file of the cell is the same, byte for byte: the frozen
    # request of the Generator among them, and the manifest with the image it names.
    of_the_cell = {name: (without / name).read_bytes() for name in CELL_FILES}
    assert {name: (with_a_release / name).read_bytes() for name in CELL_FILES} == of_the_cell


# ---------------------------------------------------------------------------------------------------------------
# Private entries of the deployment inputs
# ---------------------------------------------------------------------------------------------------------------


def test_a_private_entry_reaches_the_worker_environment_and_no_file_of_either_folder(tmp_path, monkeypatch):
    secret = "synthetic-private-setting"
    overrides = _with_environment(("SGLANG_PRIVATE_SETTING", secret))
    plan = _plan(tmp_path, monkeypatch, generator_overrides=overrides)
    cell = _cell(plan, "prefill")
    entries, request = _derive(plan, cell, overrides)
    retained, worker = tmp_path / "retained", tmp_path / "worker"

    # The two renders of a cell under private delivery: the retained folder without the values of the caller,
    # the folder of the worker with them. Both are written from the one request of the attempt.
    for folder, resolve in ((retained, False), (worker, True)):
        folder.mkdir()
        environment = {}
        selfbench_host.render_cell(
            plan,
            cell,
            folder,
            request=request,
            entries=entries,
            resolve_environment=resolve,
            worker_environment=environment,
        )
        assert environment == ({"SGLANG_PRIVATE_SETTING": secret} if resolve else {})
        for path in folder.rglob("*"):
            if path.is_file():
                assert secret.encode() not in path.read_bytes(), path.name
        assert "SGLANG_PRIVATE_SETTING" not in (folder / "collector-runtime-env.sh").read_text()
        assert "SGLANG_PRIVATE_SETTING" not in (folder / "run.sh").read_text()
        # The frozen request holds the entry in its place, as a reference with the digest of its value.
        frozen = json.loads((folder / "generator-request.json").read_text())["K8sConfig"]["extra_env"]
        assert frozen[0] == {
            "name": "SGLANG_PRIVATE_SETTING",
            "value_from_env": "SGLANG_PRIVATE_SETTING",
            "value_sha256": hashlib.sha256(secret.encode()).hexdigest(),
        }
    # Both folders hold the same files, byte for byte: the request file and the record of the launch among them.
    assert list(_files(retained)) == CELL_FILES
    assert _files(retained) == _files(worker)


def test_a_private_entry_given_as_a_reference_is_rendered_in_the_retained_folder_without_its_variable(
    tmp_path, monkeypatch
):
    secret = "synthetic-private-setting"
    # The entry as the archive of the deployment inputs holds it: the name of a variable of the caller and the
    # digest of its value.
    reference = {
        "name": "SGLANG_PRIVATE_SETTING",
        "value_from_env": "SGLANG_PRIVATE_SETTING",
        "value_sha256": hashlib.sha256(secret.encode()).hexdigest(),
    }
    overrides = {"K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": [reference]}}
    monkeypatch.delenv("SGLANG_PRIVATE_SETTING", raising=False)
    plan = _plan(tmp_path, monkeypatch, generator_overrides=overrides)
    cell = _cell(plan, "prefill")
    retained, worker = tmp_path / "retained", tmp_path / "worker"
    retained.mkdir()
    worker.mkdir()

    # With the variable unset the request of the cell is made and the retained folder is rendered: neither needs
    # a value of the caller.
    entries, request = _derive(plan, cell, overrides)
    selfbench_host.render_cell(plan, cell, retained, request=request, entries=entries, resolve_environment=False)
    # The folder of the worker is rendered with the value, and that render reads it from the variable.
    with pytest.raises(ValueError, match="^archived environment SGLANG_PRIVATE_SETTING requires the original value"):
        selfbench_host.render_cell(plan, cell, worker, request=request, entries=entries)
    assert list(worker.iterdir()) == []
    monkeypatch.setenv("SGLANG_PRIVATE_SETTING", secret)
    environment = {}
    selfbench_host.render_cell(plan, cell, worker, request=request, entries=entries, worker_environment=environment)

    assert environment == {"SGLANG_PRIVATE_SETTING": secret}
    # Both folders hold the same files, byte for byte, and the value is in none of them.
    assert list(_files(retained)) == CELL_FILES
    assert _files(retained) == _files(worker)
    assert not [name for name, text in _files(worker).items() if secret in text]


def test_a_private_entry_that_run_sh_would_overwrite_is_refused(tmp_path, monkeypatch):
    # run.sh sets this variable from the hardware of the cell, after the worker environment is applied.
    overrides = _with_environment(("NCCL_CUMEM_ENABLE", "0"))
    plan = _plan(tmp_path, monkeypatch, generator_overrides=overrides)
    cell = _cell(plan, "prefill")

    with pytest.raises(ValueError, match="^extra_env cannot override NCCL_CUMEM_ENABLE: the generated run.sh sets it"):
        _render(plan, cell, tmp_path / "cell", overrides)

    # The folder holds what the cell was refused for, and neither the request file nor the record of a launch.
    assert sorted(path.name for path in (tmp_path / "cell").iterdir()) == ["fpm_env.sh", "k8s_deploy.yaml", "run.sh"]


@pytest.mark.parametrize("name", ["FPM_EXITS_WHEN_DONE", "FPM_DISCOVERY", "FPM_RESULT_SCHEMA_VERSION"])
def test_a_name_that_the_launch_of_a_cell_sets_itself_is_reserved_in_the_pod_spec(tmp_path, monkeypatch, name):
    # The plan is made without the entry: a plan with it is refused when it is made
    # (selfbench_host.py ``check_plan_entries``). This is what the render does with such an entry.
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")

    # The Generator exports the names through fpm_env.sh, the two of the lifecycle for a declared launch, and
    # reserves them there.
    with pytest.raises(ValueError, match=f"^Environment variable {name} is a reserved FPM contract variable$"):
        _render(plan, cell, tmp_path / "pod-spec", _with_worker_environment((name, "0")))
    assert list((tmp_path / "pod-spec").iterdir()) == []

    # The same name in K8sConfig.extra_env is a private entry: it reaches the worker environment and no file,
    # and fpm_env.sh exports its own value after it.
    environment = {}
    _render(plan, cell, tmp_path / "extra-env", _with_environment((name, "0")), worker_environment=environment)
    assert environment == {name: "0"}
    assert name not in (tmp_path / "extra-env" / "run.sh").read_text()
    expected = {"FPM_EXITS_WHEN_DONE": "1", "FPM_DISCOVERY": "none", "FPM_RESULT_SCHEMA_VERSION": "4"}[name]
    assert f"export {name}={expected}" in (tmp_path / "extra-env" / "fpm_env.sh").read_text().splitlines()


# ---------------------------------------------------------------------------------------------------------------
# The rule on the entries of the operator
# ---------------------------------------------------------------------------------------------------------------


def test_the_cell_loop_holds_the_entries_to_the_rule_before_it_derives_anything_of_a_cell(tmp_path, monkeypatch):
    # The plan is made without the entry, and the cell loop is handed it.
    overrides = _with_worker_environment(("DYN_BENCH_PREFILL_CONTENT", "random"))
    plan = _planned_with(_plan(tmp_path, monkeypatch), overrides)

    def unreachable(*_arguments, **_keywords):
        raise AssertionError("a cell with a refused entry was rendered or started")

    monkeypatch.setattr(selfbench_host, "render_cell", unreachable)
    monkeypatch.setattr(runner, "KubernetesCellRunner", unreachable)
    errors = runner.run_collection(
        plan,
        generator_overrides=overrides,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        artifact_root=str(tmp_path / "artifacts"),
        resume=False,
        retry_failed=False,
        cell_limit=len(plan.cells),
        publish_database=False,
    )

    # Every cell fails with the refusal of the entry: the cell, the list of the pod spec and the name, and
    # never the value.
    assert [(error["cell_id"], error["error_type"]) for error in errors] == [
        (cell.cell_id, "ValueError") for cell in plan.cells
    ]
    refusal = (
        "K8sConfig.worker_extra_pod_spec.mainContainer.env sets DYN_BENCH_PREFILL_CONTENT: an SGLang cell takes "
        "no setting from the pod spec. Remove it; a setting that an SGLang cell takes is given as an entry of "
        "K8sConfig.extra_env or by --fpm-content, --fpm-content-seed or --fpm-state."
    )
    for cell, error in zip(plan.cells, errors, strict=True):
        assert error["error_message"] == f"cell {cell.cell_id}: {refusal}"
    # The record of a cell holds no sampling value: the entries are read before the sampling record is made.
    records = json.loads((tmp_path / "checkpoints" / "fpm_forward.json").read_text())["cells"]
    for cell in plan.cells:
        assert records[cell.cell_id]["status"] == "failed"
        assert not {"prefill_max_new_token_samples", "decode_radix_cache"} & set(records[cell.cell_id])


# ---------------------------------------------------------------------------------------------------------------
# The backend policy of a cell
# ---------------------------------------------------------------------------------------------------------------

# What a backend policy sets beyond its deployment block and its flag list, as the mapping of the policy and the
# keys its refusal names: the memory share, the KV-cache dtype, the served name, the model path, the tensor, data
# and expert sizes and the GPUs of a worker, each alone, and three keys beside the two that a policy may hold.
# Every value is FAKE, and none of them stands in a refusal.
POLICIES_NOT_TAKEN = {
    "memory-share": (
        {"params": {"agg": {"kv_cache_free_gpu_memory_fraction": 0.4321}}},
        "params.agg.kv_cache_free_gpu_memory_fraction",
    ),
    "kv-cache-dtype": ({"params": {"agg": {"kv_cache_dtype": "bfloat16"}}}, "params.agg.kv_cache_dtype"),
    "served-name": ({"ServiceConfig": {"served_model_name": "policy-served-name"}}, "ServiceConfig.served_model_name"),
    "model-path": ({"ServiceConfig": {"model_path": "/policy/model/path"}}, "ServiceConfig.model_path"),
    "tensor-size": ({"params": {"agg": {"tensor_parallel_size": 1}}}, "params.agg.tensor_parallel_size"),
    "data-size": ({"params": {"agg": {"data_parallel_size": 2}}}, "params.agg.data_parallel_size"),
    "expert-size": ({"params": {"agg": {"moe_expert_parallel_size": 2}}}, "params.agg.moe_expert_parallel_size"),
    "gpus-per-worker": ({"params": {"agg": {"gpus_per_worker": 1}}}, "params.agg.gpus_per_worker"),
    "several-keys": (
        {
            "params": {"agg": {"tensor_parallel_size": 1, "extra_cli_args": [], "gpus_per_worker": 1}},
            "WorkerConfig": {},
            "K8sConfig": {"k8s_image": FAKE_IMAGE},
            # A key that the walk of the mapping meets after the keys under ``params`` and that the order of the
            # dotted names puts before them.
            "params-agg": {},
        },
        "WorkerConfig, params-agg, params.agg.gpus_per_worker, params.agg.tensor_parallel_size",
    ),
}


@pytest.mark.parametrize(("of_the_policy", "keys"), POLICIES_NOT_TAKEN.values(), ids=POLICIES_NOT_TAKEN.keys())
def test_a_backend_policy_that_sets_what_the_request_does_not_take_is_refused_by_its_keys(
    tmp_path, monkeypatch, of_the_policy, keys
):
    plan = _plan(tmp_path, monkeypatch)
    planned = _cell(plan, "prefill")
    cell = dataclasses.replace(planned, backend_policy=BackendPolicy("custom", of_the_policy, {}))
    # The cell, the id of the policy and every key, in sorted order, and no value.
    refusal = (
        f"cell {cell.cell_id}: the backend policy custom sets {keys}. A self-benchmark cell of the backend sglang "
        "takes K8sConfig and params.agg.extra_cli_args from a backend policy and nothing else: the request of the "
        "cell holds what the plan and the cell give. Remove the key from the policy, and give the setting by an "
        "option of the collector where there is one"
    )

    with pytest.raises(ValueError) as refused:
        selfbench_host.request_values(plan, cell, DEPLOYMENT, smoke=False)
    assert str(refused.value) == refusal
    # The request of a cell is derived before its folder is written, so a render of the cell writes nothing.
    with pytest.raises(ValueError) as refused:
        _render(plan, cell, tmp_path / "cell")
    assert str(refused.value) == refusal
    assert list((tmp_path / "cell").iterdir()) == []

    # The policy that the planner gave the cell sets nothing, and the other policy a planner makes holds flags
    # alone: the request of either is made.
    assert planned.backend_policy.generator_overrides == {}
    assert selfbench_host.request_values(plan, planned, DEPLOYMENT, smoke=False)["run.cell_id"] == cell.cell_id
    flags_alone = dataclasses.replace(planned, backend_policy=_policy("--max-num-seqs", "64"))
    values = selfbench_host.request_values(plan, flags_alone, DEPLOYMENT, smoke=False)
    assert values["engine.limits.max_num_seqs"] == 64


# ---------------------------------------------------------------------------------------------------------------
# What a pod holds
# ---------------------------------------------------------------------------------------------------------------


def test_run_script_starts_the_launcher_by_path_in_its_own_session(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    launch = _render(plan, cell, tmp_path / "cell")

    started = _start_run_script(tmp_path, tmp_path / "cell")

    # The launcher is started by its path with the request file, the separator and the arguments of the engine.
    assert started["argv"] == list(launch.spec.engine_command[1:])
    assert started["argv"] == f"{LAUNCHER} {REQUEST} {ENGINE} {TOKEN_BUDGET}".split()[1:]
    assert started["session_leader"] is True
    environ = started["environ"]
    assert (environ["FPM_NODE_COUNT"], environ["FPM_NODE_RANK"]) == ("1", "0")
    assert (environ["FPM_EXITS_WHEN_DONE"], environ["FPM_DISCOVERY"]) == ("1", "none")
    # The launcher inherits neither a label nor a result file from run.sh. The request it is started with
    # holds both, and the gate waits for the result file of the request.
    assert "DYN_FPM_WORKER_ID" not in environ and "DYN_FPM_BENCHMARK_OUTPUT_PATH" not in environ
    request = json.loads((tmp_path / "cell" / "request.json").read_text())
    assert request["run"]["label"] == f"{cell.cell_id}-node0"
    assert request["run"]["output_path"] == environ["FPM_BENCHMARK_OUTPUT_PATH"] == "/results/benchmark.json"


@pytest.mark.parametrize(
    ("make_plan", "strategy"), [(_plan, "tp"), (_dep_plan, "dep")], ids=["a dense model", "a model with expert layers"]
)
@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_a_pod_without_entries_of_the_operator_holds_no_retired_name(tmp_path, monkeypatch, make_plan, strategy, phase):
    plan = make_plan(tmp_path, monkeypatch)
    folder = tmp_path / "cell"
    _render(plan, _cell(plan, phase, strategy), folder)
    request = json.loads((folder / "request.json").read_text())
    assert request["target"]["model"]["has_expert_layers"] is (strategy == "dep")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    cubins = str(tmp_path / "cubins")
    # What the three settings that a pod of Dynamo's vLLM worker is given as variables stand in for a cell of
    # the registry: the label and the result file in its request, and the cache folder of the dataset left to
    # the pod, which looks for one by itself (runtime/selfbench_content.py ``dataset_cache_folder``).
    assert (request["run"]["label"], request["run"]["output_path"]) == (
        f"{request['run']['cell_id']}-node0",
        "/results/benchmark.json",
    )
    assert request["content"]["dataset"] is None
    # The gate waits for the result file of the request.
    assert _source_as_the_gate(folder, "FPM_BENCHMARK_OUTPUT_PATH")[2:] == [request["run"]["output_path"]]

    # Without a model cache, the command of the cell inherits no retired name from run.sh.
    started = _start_run_script(tmp_path, folder)
    assert contract.retired_names_set(started["environ"]) == []

    # With a model cache: none either, and run.sh makes no folder for a dataset beside it.
    cache = tmp_path / "cache" / "hf"
    cache.mkdir(parents=True)
    started = _start_run_script(tmp_path, folder, HF_HOME=str(cache), FLASHINFER_CUBIN_DIR=cubins)
    assert contract.retired_names_set(started["environ"]) == []
    assert [path.name for path in (tmp_path / "cache").iterdir()] == ["hf"]

    # Where no folder can be made beside the model cache (its parent is a file here): none either, and run.sh
    # neither names a scratch folder for the dataset nor ends before it starts the command.
    blocked = tmp_path / "a-file"
    blocked.write_text("")
    started = _start_run_script(
        tmp_path, folder, HF_HOME=str(blocked / "hf"), FLASHINFER_CUBIN_DIR=cubins, TMPDIR=str(scratch)
    )
    assert contract.retired_names_set(started["environ"]) == []
    assert list(scratch.iterdir()) == []


def test_final_prefill_point_can_use_all_six_calls_before_the_gate(tmp_path, monkeypatch):
    from sglbench_content import parse_request_id

    from .test_fpm_sglbench_driver import TICKS_PER_SECOND, _assert_accepted, _start

    plan = _plan(tmp_path, monkeypatch)
    request = _request(plan, _cell(plan, "prefill"))
    launch = _render(plan, _cell(plan, "prefill"), tmp_path / "cell")
    soft_limit = request["run"]["time_budget_seconds"]
    hard_limit = launch.spec.wait_timeout_seconds
    assert (
        f"export FPM_WAIT_TIMEOUT_SECONDS={hard_limit}" in (tmp_path / "cell" / "fpm_env.sh").read_text().splitlines()
    )
    manifest = grid.parse_points_manifest(
        json.dumps(
            {
                "schema_version": 3,
                "prefill": [{"batch_size": 2, "total_prefill_tokens": 8, "total_kv_read_tokens": 16}],
                "decode": [],
            }
        )
    )
    fake = _start(tmp_path / "driver", "prefill", execute=False, timeout_seconds=soft_limit, manifest=manifest)
    final = fake.built.points[-1]
    assert final.cached_tokens > 0
    fake.engine.evictions[final.benchmark_id] = 1
    generate = fake.engine.generate
    started = fake.clock.read()
    stages = []

    def slow_final_point(prompts, rids, *args, **kwargs):
        part = parse_request_id(rids[0])
        if part["benchmark_id"] != final.benchmark_id:
            return generate(prompts, rids, *args, **kwargs)
        if not stages:
            fake.clock.advance(round((started + soft_limit - 1 - fake.clock.read()) * TICKS_PER_SECOND))
        stages.append((part["stage"], part["attempt"]))
        result = generate(prompts, rids, *args, **kwargs)
        seconds = launcher.ENGINE_CALL_TIMEOUT_SECONDS + launcher.driver.RunSettings.log_wait_seconds
        fake.clock.advance(round(seconds * TICKS_PER_SECOND))
        return result

    monkeypatch.setattr(fake.engine, "generate", slow_final_point)
    fake.execute()
    _assert_accepted(fake)
    assert stages == [(stage, attempt) for attempt in (0, 1) for stage in ("seed", "warm", "meas")]
    assert soft_limit < fake.clock.read() - started < hard_limit - launcher.FINAL_WAIT_SECONDS


# ---------------------------------------------------------------------------------------------------------------
# Refusals of the render
# ---------------------------------------------------------------------------------------------------------------


def test_missing_image_on_kubernetes_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)

    with _refusal("K8sConfig.k8s_image must name the SGLang image"):
        _render(plan, _cell(plan, "prefill"), tmp_path / "cell", {})

    assert list((tmp_path / "cell").iterdir()) == []


def test_image_of_the_backend_policy_is_the_image_of_the_pod(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = dataclasses.replace(_cell(plan, "decode"), backend_policy=_policy(k8s_image=FAKE_IMAGE))

    _render(plan, cell, tmp_path / "cell", {})

    pod = yaml.safe_load((tmp_path / "cell" / "k8s_deploy.yaml").read_text())
    assert pod["spec"]["containers"][0]["image"] == FAKE_IMAGE


def test_slurm_cell_is_rendered_without_a_kubernetes_image(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, fpm_executor="slurm", fpm_slurm_container_image=FAKE_IMAGE)

    _render(plan, _cell(plan, "decode"), tmp_path / "cell", {})

    assert list(_files(tmp_path / "cell")) == CELL_FILES
    assert _command(tmp_path / "cell") == f"{LAUNCHER} {REQUEST} {ENGINE}".split()


def test_cell_on_more_than_one_node_is_refused(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    # Sixteen GPUs are two nodes of this system.
    cell = dataclasses.replace(
        _cell(plan, "decode"), topology=ParallelTopology(tp=16, pp=1, dp=1, moe_tp=1, moe_ep=1, cp=1)
    )

    # The request and the launch of a cell name one node, and the Generator places a declared launch on one.
    with pytest.raises(ValueError, match="^FPM renders a declared launch on one node only: layout.nodes=1, worker"):
        _render(plan, cell, tmp_path / "cell")

    assert list((tmp_path / "cell").iterdir()) == []


@pytest.mark.parametrize(
    ("of_the_request", "field", "held", "given"),
    [
        # The request of the decode cell of the same plan.
        ("decode", "workload.phases", ["decode"], ["prefill"]),
        # The request of a smoke run of the same cell.
        ("smoke", "workload.points.caps.prefill_cached_token_samples", 2, 29),
        # The request of the cell itself with one field edited: the id of another cell, the hash of another plan,
        # another result file and another path of the model. What the settings of the cell give is what its own
        # request holds in the field, and None stands for that here.
        pytest.param("edited", "run.cell_id", "fpm-another-cell", None, id="edited-run.cell_id"),
        pytest.param("edited", "run.plan_sha256", "6" * 64, None, id="edited-run.plan_sha256"),
        pytest.param(
            "edited", "run.output_path", "/results/elsewhere/benchmark.json", None, id="edited-run.output_path"
        ),
        pytest.param("edited", "target.model.path", "/models/another", None, id="edited-target.model.path"),
    ],
)
def test_the_render_refuses_a_request_that_is_not_the_one_of_its_cell(
    tmp_path, monkeypatch, of_the_request, field, held, given
):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    folder = tmp_path / "cell"
    folder.mkdir()
    entries, request = _derive(plan, cell, DEPLOYMENT)
    if of_the_request == "edited":
        other, given = _changed(request, field, held), request
        for key in field.split("."):
            given = given[key]
    else:
        of_the_plan = {"decode": _request(plan, _cell(plan, "decode")), "smoke": _request(plan, cell, smoke=True)}
        other = of_the_plan[of_the_request]

    refusal = (
        f"cell {cell.cell_id}: the request handed to the render holds {field} = {held!r}, and the settings of the "
        f"cell give {given!r}"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        selfbench_host.render_cell(plan, cell, folder, request=other, entries=entries)
    assert list(folder.iterdir()) == []

    # The request of the cell is rendered, and the request of its smoke run where the render is one of a smoke run.
    selfbench_host.render_cell(plan, cell, folder, request=request, entries=entries)
    if of_the_request == "smoke":
        selfbench_host.render_cell(plan, cell, folder, request=other, entries=entries, smoke=True)


def test_each_render_refuses_the_plan_of_the_other(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    folder = tmp_path / "cell"
    folder.mkdir()
    entries, request = _derive(plan, cell, DEPLOYMENT)

    # The render of a cell of Dynamo's vLLM worker, for a plan of a backend of the registry.
    refusal = f"cell {cell.cell_id}: a cell of the backend sglang is rendered from its request"
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}"):
        runner._render_cell(plan, cell, folder, DEPLOYMENT)
    # The render from a request, for a plan of a backend outside the registry.
    with pytest.raises(ValueError, match="^a cell is rendered from its request for a backend of the self-benchmark"):
        selfbench_host.render_cell(
            dataclasses.replace(plan, backend="vllm"), cell, folder, request=request, entries=entries
        )

    assert list(folder.iterdir()) == []


# ---------------------------------------------------------------------------------------------------------------
# The sampling record of a cell
# ---------------------------------------------------------------------------------------------------------------


def test_the_sampling_record_of_a_generated_prefill_grid_holds_the_caps_of_the_request(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    prefill, decode = _cell(plan, "prefill"), _cell(plan, "decode")
    values = selfbench_host.request_values(plan, prefill, DEPLOYMENT, smoke=False)
    new_token_cap = "workload.points.caps.prefill_new_token_samples"
    cached_cap = "workload.points.caps.prefill_cached_token_samples"

    def record(cell, smoke=False, **keywords):
        return runner._configured_sampling_metadata(plan, cell, smoke=smoke, **keywords)

    of_the_request = {"prefill_max_new_token_samples": 8192, "prefill_max_kv_read_token_samples": 29}
    # What the request holds, and then what the backend says of its own way to sample.
    assert list(record(prefill, request_values=values).items()) == [
        *of_the_request.items(),
        ("prefill_new_token_axis_source", "sglang_engine_cuda_graph_sizes"),
    ]
    # The record names what the request holds: another cap among the values is the cap of the record.
    assert record(prefill, request_values={**values, new_token_cap: 7})["prefill_max_new_token_samples"] == 7
    assert record(prefill, request_values={**values, cached_cap: 7})["prefill_max_kv_read_token_samples"] == 7
    smoke_values = selfbench_host.request_values(plan, prefill, DEPLOYMENT, smoke=True)
    of_a_smoke_run = record(prefill, smoke=True, request_values=smoke_values)
    assert (of_a_smoke_run["prefill_max_new_token_samples"], of_a_smoke_run["prefill_max_kv_read_token_samples"]) == (
        2,
        2,
    )
    # A generated prefill grid has no record without the values; a decode cell needs none.
    with pytest.raises(ValueError, match="the sampling record of a generated prefill grid is read from the request"):
        record(prefill)
    assert record(decode) == {"decode_radix_cache": "enabled"}

    # The facts beyond the request are those of the backend of the plan: the collector writes none of its own
    # for a backend of the registry.
    class Other:
        """A backend whose record says another thing, and SGLang in everything else."""

        def __getattr__(self, name: str):
            return getattr(selfbench_registry.BACKENDS["sglang"], name)

        def sampling_facts(self, plan, cell, *, generated):
            # The plan is handed too: a backend may read a fact of its record from it.
            return {"FAKE_fact": f"{cell.workload_kind}, generated={generated}, of {plan.backend}"}

    monkeypatch.setitem(selfbench_registry.BACKENDS, "sglang", Other())
    assert record(prefill, request_values=values) == {
        **of_the_request,
        "FAKE_fact": "prefill, generated=True, of sglang",
    }
    assert record(decode) == {"FAKE_fact": "decode, generated=True, of sglang"}
