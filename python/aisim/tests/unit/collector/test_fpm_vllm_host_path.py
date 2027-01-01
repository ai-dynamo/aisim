# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A vLLM collection of AISim's producer from its plan to the published rows, on a FAKE cluster.

No vLLM, no GPU, no cluster and no network are involved.

- The plan is the planner's, from typed-in inputs and FAKE model configs. The cell loop of the runner renders every
  cell, asks a pod for its results, validates them, publishes the rows and reads them again on a resume.
- A pod (``_Pod``) keeps the files that the cell loop stages and runs the staged ``run.sh`` behind the two environment
  files, as ``runtime/fpm_exec.sh`` does. The command and the environment that the script gives its engine are those of
  the launch: the real ``vllmbench_launcher.py`` with the real driver. Its engine is the FAKE vLLM of
  ``_fake_vllm_engine.py``, so every limit and every time is FAKE.
- After the launcher a pod runs the result check of the gate on the rank files that the request names, and the FAKE
  observations of the model workers are written beside them.
- Two campaigns go through the real transports and the real gate script instead (``_Kubectl``, ``_Srun``): the commands
  of the cluster and the image are the only stand-ins there, and the launcher runs as a process of its own from the
  staged files alone.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
import yaml
from collector.fpm_forward import cli, repeatability, runner, selfbench_host, slurm
from collector.fpm_forward.config import FPMCollectionOptions
from collector.fpm_forward.entry import resolve_inputs
from collector.fpm_forward.native_artifact import COLLECTOR_PROVENANCE_FILENAME, plan_points_source
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.runtime import fpm_memory_observer as observer
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import vllmbench_rules
from collector.fpm_forward.runtime_memory import resolve_runtime_resources
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME
from collector.fpm_forward.selfbench_registry import plan_backend
from collector.model_cases import build_collection_case_plan

from aisim import fpm_contract
from aisim.support.collection_readiness import _cell_report

from . import _fake_vllm_engine as fake
from ._results_dir import redirect_results_dir
from .test_fpm_cpu_affinity import _snapshot
from .test_fpm_runtime_memory import _initialized_035
from .test_fpm_vllm_backend import (
    DENSE_CONFIG,
    MOE_CONFIG,
    POINTS,
    _config,
    _hermetic_plans,  # noqa: F401  (the fixture that every plan here needs)
)

# isort: split
import selfbench_driver as driver
import vllmbench_launcher as launcher

pytestmark = pytest.mark.unit

VERSION = "0.35.0"
SYSTEM = "h200_sxm"
POD = "pod-0"
# The forward passes of the FAKE warm-up in front of the points.
WARMUP_PASSES = 5
SECRET = "FAKE-token-of-the-operator"
# The limits of the FAKE engine, so that the grid of a run stays small.
LIMITS = {
    "fpm_max_model_len": 512,
    "fpm_max_num_batched_tokens": 128,
    "fpm_max_num_seqs": 8,
    "fpm_prefill_cudagraph_policy": "runtime",
}


# ---------------------------------------------------------------------------------------------------------------
# The launcher of a pod
# ---------------------------------------------------------------------------------------------------------------

# The variables that a launch reads beside what the pod gives it, and those that it sets in its process.
_OF_THE_LAUNCHER = (
    *vllmbench_rules.MEASUREMENT_ENV,
    "PYTHONPATH",
    "VLLM_NO_USAGE_STATS",
    "VLLM_WORKER_MULTIPROC_METHOD",
    "VLLM_ENABLE_STARTUP_PLAN",
    "VLLMBENCH_GC_POLICY",
    "VLLMBENCH_GC_FREEZE_INTERVAL_S",
)


@contextlib.contextmanager
def pod_process(environment: dict[str, str] | None = None):
    """The process of a pod, as far as a launch sees and changes it: yields what the fakes of the launch are put into,
    and puts everything back when the pod is gone."""
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    with pytest.MonkeyPatch.context() as process:
        for name in _OF_THE_LAUNCHER:
            # Set first, so that what the launch makes of it is taken back as well.
            process.setenv(name, "")
            process.delenv(name)
        for name, value in (environment or {}).items():
            process.setenv(name, value)
        process.setattr(sys, "path", list(sys.path))
        try:
            yield process
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def launch(process: pytest.MonkeyPatch, world: fake.World, request_file: Path, engine_argv: list[str]) -> int:
    """Run the real launcher against ``world`` in ``process`` and return its exit code."""
    step = launcher.VllmSession._step

    def counted(session) -> None:
        world.turns += 1
        step(session)

    fake.install(process, world)
    process.setattr(driver, "FINAL_WAIT_SECONDS", 0.0)
    process.setattr(launcher, "POLL_SECONDS", 0.0005)
    process.setattr(launcher, "GRACE_SECONDS", 0.05)
    process.setattr(launcher.VllmSession, "_step", counted)
    clock = SimpleNamespace(**{name: getattr(driver.time, name) for name in ("sleep", "strftime", "gmtime")})
    clock.monotonic = world.monotonic
    process.setattr(driver, "time", clock)
    return launcher.main(["--request", str(request_file), "--", *engine_argv])


def _kv_cache_group(version: str) -> dict:
    """The one KV cache group of a model whose every layer keeps the whole context, as vLLM of ``version`` has it."""
    if fake.vllmbench_timing.parse_version(version) < (0, 35, 0):
        return {
            "type": "FullAttentionSpec",
            "dtype": "bfloat16",
            "block_size": fake.BLOCK_TOKENS,
            "sliding_window": None,
            "attention_chunk_size": None,
            "non_causal": False,
        }
    return {
        "type": "AttentionSpec",
        "dtype": "bfloat16",
        "block_size": fake.BLOCK_TOKENS,
        "manager": "FullAttentionManager",
        "manager_params": {},
        "sliding_window_reach": 0,
    }


def _world(request: dict, config: dict) -> fake.World:
    """The FAKE vLLM that the image of a cell holds: the release of its plan, and an engine that says of the model and
    of its warm-up what the scheduler of a cell with the model config ``config`` says."""
    target = request["target"]
    world = fake.World(version=target["backend_version"], experts=target["model"]["has_expert_layers"])

    def facts(_rank: int, payload: dict) -> None:
        engine = payload["engine"]
        # A config without a model type has none in the engine either; the word is then FAKE.
        engine["model"] |= {
            "model_type": config.get("model_type", "FAKE"),
            "architectures": list(config["architectures"]),
        }
        engine["kv_cache"]["groups"] = [_kv_cache_group(world.version)]

    def end(_rank: int, payload: dict) -> None:
        payload["warmup_records"] = [
            {
                "kind": "global",
                "requested_shape": {"prompt_lengths": [256], "max_tokens": WARMUP_PASSES},
                "forward_index_start": 0,
                "forward_index_end": WARMUP_PASSES,
                "completed_points_before": 0,
                "status": "completed",
                "validation": {"status": "not_performed", "reason": None},
                "observed_forward_count": WARMUP_PASSES,
                "first_scheduled_requests": None,
                "last_scheduled_requests": None,
            }
        ]

    def warmup(core) -> None:
        core.forward = WARMUP_PASSES

    world.change |= {"facts": facts, "end": end}
    world.at["warmup"] = warmup
    return world


def _started_with(folder: Path) -> tuple[list[str], dict[str, str]]:
    """The command that ``run.sh`` of ``folder`` starts and the variables that it starts it with.

    The script runs for real behind the two files that the gate reads before it, with a stand-in for ``python3`` that
    writes down what it is given. The first ``python3`` of the script makes a process group of its own and then starts
    the command, so that one is passed on.
    """
    bin_dir = folder / "stand-ins"
    bin_dir.mkdir(exist_ok=True)
    report = folder / "started-with.json"
    program = "import json, os, sys; json.dump([sys.argv[2:], dict(os.environ)], open(sys.argv[1], 'w'))"
    (bin_dir / "python3").write_text(
        f'#!/bin/bash\nif [[ "$1" == -c ]]; then exec {sys.executable} "$@"; fi\n'
        f'exec {sys.executable} -I -c "{program}" {report} python3 "$@"\n'
    )
    (bin_dir / "python3").chmod(0o755)
    given = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(folder)}
    names = (fpm_contract.FPM_ENV_FILENAME, "collector-runtime-env.sh")
    script = "; ".join([*(f"source {folder / name}" for name in names), f"bash {folder / 'run.sh'}"])
    done = subprocess.run(["bash", "-c", f"set -eu; {script}"], env=given, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    command, environment = json.loads(report.read_text())
    left_out = {*given, "PWD", "OLDPWD", "SHLVL", "_", "LC_CTYPE"}
    return command, {name: value for name, value in environment.items() if name not in left_out}


def _gate_check(rank_paths, phase: str) -> subprocess.CompletedProcess:
    """The result check of the gate on ``rank_paths``, as ``fpm_exec.sh`` starts it for a cell of version 4."""
    command = [sys.executable, "-I", "-S", "-B", str(fake.RUNTIME / "selfbench_contract.py"), "check-results", "0"]
    command += [phase, str(contract.RESULT_SCHEMA_VERSION), *map(str, rank_paths)]
    return subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)


def _observe_workers(results: Path, commit: str | None) -> None:
    """Write what the model workers of a finished cell observe of themselves: FAKE, and what its arguments say.

    ``commit`` is the one that the config of their checkpoint was loaded at.
    """
    result = json.loads((results / "benchmark.json").read_text())
    if result["request"]["engine"]["options"]["vllm"].get("observer") is None:
        return
    engine, layout = result["engine"], result["engine"]["layout"]
    native, given = engine["native"], engine["argv"]
    graph = {
        "mode": "VLLM_COMPILE",
        "cudagraph_mode": native["graph"]["mode"],
        "cudagraph_capture_sizes": native["graph"]["capture_sizes"],
        "max_cudagraph_capture_size": native["graph"]["max_capture_size"],
    }
    config = {
        "model_config": {
            "model": given[given.index("--model") + 1],
            "revision": None,
            "loaded_config_commit_hash": commit,
            "dtype": "bfloat16",
            "quantization": None,
            "max_model_len": engine["limits"]["context_length"],
            "enforce_eager": False,
        },
        "cache_config": {
            "cache_dtype": given[given.index("--kv-cache-dtype") + 1],
            "gpu_memory_utilization": 0.9,
            "enable_prefix_caching": engine["kv_cache"]["prefix_cache"],
            "kv_cache_memory_bytes": None,
            "num_gpu_blocks_override": None,
        },
        "scheduler_config": {
            "max_num_batched_tokens": engine["limits"]["max_num_batched_tokens"],
            "max_num_seqs": engine["limits"]["max_num_seqs"],
            "async_scheduling": native["scheduler"]["async_scheduling"],
        },
        "parallel_config": {
            "tensor_parallel_size": layout["tp"],
            "pipeline_parallel_size": 1,
            "data_parallel_size": layout["dp"],
            "data_parallel_size_local": layout["dp"],
            "data_parallel_external_lb": False,
            "enable_expert_parallel": native["parallel"]["enable_expert_parallel"],
            "enable_eplb": False,
            "decode_context_parallel_size": 1,
            "prefill_context_parallel_size": 1,
        },
        "kernel_config": {"moe_backend": "auto"},
        "compilation_config": graph,
        "quantization_config": None,
    }
    for rank in range(layout["dp"]):
        for tp in range(layout["tp"]):
            worker = {
                "schema_name": "aisimulate_fpm_runtime_execution",
                "schema_version": 1,
                "collector_provenance": json.loads((results / COLLECTOR_PROVENANCE_FILENAME).read_text()),
                "backend_version": engine["version"],
                "dp_rank": rank,
                "tp_rank": tp,
                "pp_rank": 0,
                "status": "observed",
                "attention_groups": [
                    {"kv_cache_group_id": 0, "backend_class": "FAKE.Backend", "layer_names": ["layer.0"]}
                ],
                "graph_config": graph,
                "resolved_config": config,
            }
            (results / f"fpm-execution-worker-dp{rank}-tp{tp}-pp0.json").write_text(json.dumps(worker))


# ---------------------------------------------------------------------------------------------------------------
# The FAKE cluster
# ---------------------------------------------------------------------------------------------------------------


class _Pod:
    """A pod of the FAKE cluster, in the place of the Kubernetes runner of a cell. ``_cluster`` binds a class of it."""

    plan = None
    results: Path
    workdir: Path
    prepare = staticmethod(lambda world, cell: None)
    log: list

    def __init__(self, manifest: Path, cell_dir: Path, **_settings):
        assert manifest.is_file()
        # On Slurm the cell loop sets another folder for what it collects, when a value of the launch is private.
        self.cell_dir = self.output_dir = cell_dir
        self.cell = next(cell for cell in self.plan.cells if cell.cell_id == cell_dir.name)
        self.code = self.gate = self.launched_with = None
        self.environment: dict[str, str] = {}
        self.log.append(self)

    def cleanup(self):
        pass

    def apply(self):
        pass

    def wait_ready(self, expected_nodes):
        assert expected_nodes == 1
        return [POD]

    def stage(self, _pods, files):
        shutil.rmtree(self.workdir, ignore_errors=True)
        self.workdir.mkdir()
        assert len({path.name for path in files}) == len(files)
        for path in files:
            shutil.copyfile(path, self.workdir / path.name)

    def prepare_attempt(self, _pods, **keywords):
        shutil.rmtree(self.results, ignore_errors=True)
        self.results.mkdir()
        # The command is the one a pod runs, with the metadata of the package it asks for.
        packages = _packages(self.workdir.parent, self.plan.runtime_backend_version)
        command = runner._attempt_provenance_command(**keywords)
        environment = {**os.environ, "PYTHONPATH": packages}
        subprocess.run([sys.executable, *command[1:]], env=environment, check=True, timeout=60)

    def _exec_checked(self, _pod, command, *, timeout, worker_environment=None):
        assert worker_environment is None
        return subprocess.run([sys.executable, *command[1:]], check=True, timeout=timeout)

    def execute(self, _pods, *, timeout_seconds):
        self.timeout_seconds = timeout_seconds
        command, self.environment = _started_with(self.workdir)
        interpreter, program, flag, request_file, separator, *engine_argv = command
        assert (interpreter, flag, separator) == ("python3", "--request", "--")
        assert (Path(program), Path(request_file)) == (
            self.workdir / "vllmbench_launcher.py",
            self.workdir / REQUEST_FILENAME,
        )
        self.launched_with = engine_argv
        request = json.loads(Path(request_file).read_text())
        world = _world(request, self.plan.capability.model_config.payload)
        self.prepare(world, self.cell)
        with pod_process(self.environment) as process:
            self.code = launch(process, world, Path(request_file), engine_argv)
        named = contract.result_paths(request["run"]["output_path"], self.cell.topology.dp)
        self.gate = _gate_check(named["rank_paths"], self.cell.workload_kind)
        if self.code != 0 or self.gate.returncode != 0:
            raise RuntimeError(f"FAKE pod: the launcher ended with {self.code}, the gate said {self.gate.stderr}")
        profile = self.plan.fpm_profile
        _observe_workers(self.results, None if profile is None else profile.model_revision)

    def collect(self, _pods, *, require_benchmark=True):
        # The cell loop asks for the result files of a registry backend itself, by their names.
        assert require_benchmark is False
        shutil.copytree(self.results, self.output_dir / "raw" / POD, dirs_exist_ok=True)

    # What the salvage of a failed attempt asks a pod for.

    def pods(self):
        return [POD]

    def _remote_result_manifest(self, _pod):
        return sorted(path.name for path in self.results.iterdir())

    # What a test asks.

    def ranks(self) -> list[dict]:
        names = ["benchmark.json", *(f"benchmark_dp{rank}.json" for rank in range(1, self.cell.topology.dp))]
        return [json.loads((self.cell_dir / "raw" / POD / name).read_text()) for name in names]


def _packages(folder: Path, version: str) -> str:
    """A folder that says the distribution ``vllm`` of ``version`` is installed, for ``PYTHONPATH``."""
    metadata = folder / "distributions" / f"vllm-{version}.dist-info"
    metadata.mkdir(parents=True, exist_ok=True)
    (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: vllm\nVersion: {version}\n")
    return str(metadata.parent)


def _planned(folder: Path, deployment: dict, *, config=DENSE_CONFIG, system=SYSTEM, version=VERSION, **options):
    """A plan of AISim's producer, by default of a dense model on two GPUs of one node."""
    values = {"backend": "vllm", "fpm_vllm_producer": "aisim", "fpm_max_gpus": 2, "fpm_gpu_counts": [2]}
    return build_collection_plan(
        backend="vllm",
        model_path=f"private-org/{config['architectures'][0]}",
        model_architecture=config["architectures"][0],
        model_config_path=_config(folder, config),
        system=system,
        selected_ops={"attention_context", "attention_generation"},
        has_model_cases=False,
        options=FPMCollectionOptions.from_args(argparse.Namespace(**{**values, **LIMITS, **options})),
        collector_config={"runtime_backend_version": version, "aic_database_version": version},
        generator_overrides=deployment,
    )


def plan_of_command(arguments: list[str]):
    """The plan and the deployment inputs of the collector's command line with ``arguments``."""
    parsed = cli._parser().parse_args([*arguments, "--fpm-vllm-producer", "aisim"])
    cases = build_collection_case_plan(
        backend=parsed.backend,
        model_path=parsed.model_path,
        model_architecture=parsed.model_architecture,
        gpu_type=parsed.gpu,
        sm_version=parsed.sm,
        model_cases_path=parsed.model_cases,
    )
    return resolve_inputs(parsed, cases)


class Campaign:
    """A plan and the folders of its collection. ``arguments`` is a command line in the place of the typed inputs."""

    def __init__(self, folder: Path, monkeypatch, *, prepare=None, arguments: list[str] | None = None, **planned):
        self.folder = folder
        dataset = folder / "conversations.json"
        dataset.write_text(json.dumps([{"conversations": [{"value": "FAKE text " * 20}]}]))
        entries = {"DYN_BENCH_KV_WARMUP_DATASET": str(dataset), "HF_TOKEN": SECRET}
        self.deployment = {
            "K8sConfig": {
                "k8s_image": "example.invalid/vllm:test",
                "extra_env": [{"name": name, "value": value} for name, value in entries.items()],
            }
        }
        self.results, workdir = folder / "results", folder / "fpm-bench"
        # Named before anything is planned or rendered, so that no file of a cell is changed after its render.
        redirect_results_dir(monkeypatch, self.results)
        monkeypatch.setattr(runner, "REMOTE_WORKDIR", str(workdir))
        # Slurm hands the private values of a launch over in a folder that the nodes share.
        private = folder / "private"
        private.mkdir(mode=0o700, exist_ok=True)
        monkeypatch.setenv("AISIMULATE_PRIVATE_DELIVERY_ROOT", str(private))
        # The salvage of a failed attempt sleeps until the files of the pod stay the same.
        monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _seconds: None))
        if arguments is None:
            self.plan = _planned(folder, self.deployment, **planned)
        else:
            self.plan, self.deployment = plan_of_command(arguments)
        self.pods: list[_Pod] = []
        bound = {"plan": self.plan, "results": self.results, "workdir": workdir, "log": self.pods}
        if prepare is not None:
            bound["prepare"] = staticmethod(prepare)
        self.pod_class = type("Pod", (_Pod,), bound)
        monkeypatch.setattr(runner, "KubernetesCellRunner", self.pod_class)
        monkeypatch.setattr(slurm, "SlurmCellRunner", self.pod_class)

    def run(self, **settings) -> list[dict]:
        return runner.run_collection(
            self.plan,
            **{
                "resume": False,
                "generator_overrides": self.deployment,
                "checkpoint_dir": str(self.folder / "checkpoints"),
                "artifact_root": str(self.folder / "artifacts"),
                "retry_failed": False,
                "database_root": str(self.folder / "systems" / "data"),
                **settings,
            },
        )

    @property
    def checkpoint_path(self) -> Path:
        return self.folder / "checkpoints" / "fpm_forward.json"

    @property
    def checkpoint(self) -> dict:
        return json.loads(self.checkpoint_path.read_text())

    @property
    def root(self) -> Path:
        """The folder of the campaign, which holds the plan and the cells."""
        return self.pods[0].cell_dir.parent.parent

    def table(self) -> tuple[list[dict], dict]:
        """The published rows and the sidecar."""
        folder = self.folder / "systems" / "data" / self.plan.system / "vllm" / self.plan.runtime_backend_version
        sidecar = json.loads((folder / "fpm_forward_perf.metadata.json").read_text())
        return pq.read_table(folder / "fpm_forward_perf.parquet").to_pylist(), sidecar


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    return lambda **settings: Campaign(tmp_path, monkeypatch, **settings)


def _points_file(folder: Path) -> str:
    path = folder / "points.json"
    path.write_text(json.dumps(POINTS))
    return str(path)


# ---------------------------------------------------------------------------------------------------------------
# A collection
# ---------------------------------------------------------------------------------------------------------------

DENSE_SKIP = "skip:dense_model_content_insensitive"
GPU_POLICY = ("vllm_selfbench_ar_model_step_cuda_v1", "model_step_cuda")
HOST_POLICY = ("dynamo_native_single_sample_v1", None)
KINDS = {
    "dense": ({}, GPU_POLICY, {DENSE_SKIP}, {1}),
    "dense on one GPU": ({"fpm_max_gpus": 1, "fpm_gpu_counts": [1]}, GPU_POLICY, {DENSE_SKIP}, {1}),
    "points file": ({"points": True}, GPU_POLICY, {DENSE_SKIP}, {1}),
    "host clock": ({"fpm_timing_source": "host"}, HOST_POLICY, {DENSE_SKIP}, {None}),
    "release without GPU timing": ({"version": "0.34.0"}, HOST_POLICY, {DENSE_SKIP}, {None}),
    # The hardware facts of this system give the engine variables of vLLM.
    "GB200": ({"system": "gb200"}, GPU_POLICY, {DENSE_SKIP}, {1}),
    "Slurm": (
        {
            "fpm_executor": "slurm",
            "fpm_slurm_container_image": "example.invalid/vllm:test",
            "fpm_slurm_cpus_per_task": 8,
        },
        GPU_POLICY,
        {DENSE_SKIP},
        {1},
    ),
    "two ranks": ({"config": MOE_CONFIG, "fpm_parallel_presets": ["dep"]}, GPU_POLICY, {"real_kv"}, {3}),
    "two ranks, host clock": (
        {"config": MOE_CONFIG, "fpm_parallel_presets": ["dep"], "fpm_timing_source": "host"},
        HOST_POLICY,
        {"real_kv"},
        {None},
    ),
    "expert parallel": (
        {"config": MOE_CONFIG, "fpm_parallel_presets": ["tep"]},
        GPU_POLICY,
        {"real_kv", "fake_fallback"},
        {1, 3},
    ),
}


@pytest.mark.parametrize("kind", KINDS)
def test_a_collection_runs_from_its_plan_to_the_published_rows(tmp_path, campaign, kind):
    options, (policy, scope), regimes, counts = KINDS[kind]
    options = dict(options)
    if options.pop("points", False):
        options["fpm_benchmark_points_file"] = _points_file(tmp_path)
    run = campaign(**options)

    assert run.run() == []

    assert [pod.cell for pod in run.pods] == list(run.plan.cells)
    assert {cell.workload_kind for cell in run.plan.cells} == {"prefill", "decode"}
    checkpoint = run.checkpoint
    assert {entry["status"] for entry in checkpoint["cells"].values()} == {"passed"}
    assert checkpoint["database"]["status"] == "passed"
    rows, sidecar = run.table()
    assert (sidecar["measurement_policy"], sidecar.get("timing_scope")) == (policy, scope)
    assert sidecar["row_count"] == len(rows) == sum(len(pod.ranks()[0]["results"]) for pod in run.pods)
    time = "gpu_time" if scope else "wall_time"
    for pod in run.pods:
        # The pod ran the bytes and the arguments that the cell folder keeps.
        launched = json.loads((pod.cell_dir / selfbench_host.LAUNCH_FILENAME).read_text())
        assert pod.launched_with == launched["engine_argv"]
        assert pod.timeout_seconds == launched["host_timeout_seconds"]
        assert (pod.workdir / REQUEST_FILENAME).is_file()
        entry, ranks = checkpoint["cells"][pod.cell.cell_id], pod.ranks()
        assert (entry["measured_point_count"], entry["runtime_rank_count"]) == (
            len(ranks[0]["results"]),
            pod.cell.topology.dp,
        )
        assert "retired_names_reported" not in entry
        assert ranks[0]["environment"]["retired_set"] == []
        # Every variable of vLLM that the cell folder gives the pod is in the record of the run.
        given = {name for name in pod.environment if name.startswith("VLLM_")}
        assert given <= set(ranks[0]["environment"]["engine"])
        assert bool(given) is (kind == "GB200")
        assert {row["verdict"] for rank in ranks for row in rank["checks"]} == {"pass"}
        # A row holds the largest time of the ranks for its point.
        published = {
            (row["batch_size"], row["total_prefill_tokens"], row["total_kv_read_tokens"]): row
            for row in rows
            if row["cell_id"] == pod.cell.cell_id
        }
        assert len(published) == len(ranks[0]["results"])
        for index, measured in enumerate(ranks[0]["results"]):
            point = measured["point"]
            row = published[tuple(point[key] for key in ("batch_size", "total_prefill_tokens", "total_kv_read_tokens"))]
            assert row["latency_ms"] == max(rank["results"][index]["fpms"][0][time] for rank in ranks) * 1000.0
            assert row["runtime_run_id"] == ranks[0]["run"]["run_id"]
    decode = [row for row in rows if row["workload_kind"] == "decode"]
    assert {row["kv_seed_regime"] for row in decode} == regimes
    assert {row["kv_seed_regime"] for row in rows if row["workload_kind"] == "prefill"} == {"n/a"}
    assert {row.get("source_sample_count") for row in decode} == counts

    # Everything is read again from the files, and nothing runs a second time.
    assert run.run(resume=True) == []
    assert len(run.pods) == len(run.plan.cells)
    assert run.table() == (rows, sidecar)
    for path in tmp_path.joinpath("artifacts").rglob("*"):
        assert not path.is_file() or SECRET.encode() not in path.read_bytes(), path


MISTRAL_CONFIG = {**DENSE_CONFIG, "architectures": ["MistralForCausalLM"], "model_type": "mistral"}
DECLARED = {"is_causal": True, "layer_types": ["full_attention"] * DENSE_CONFIG["num_hidden_layers"]}
ONE_GPU = {"fpm_max_gpus": 1, "fpm_gpu_counts": [1]}


@pytest.mark.parametrize(
    ("planned", "regimes", "said"),
    [
        ({"version": "0.33.0"}, {DENSE_SKIP}, None),
        ({"version": "0.35.0+cu130"}, {"fake_fallback"}, "on vLLM 0.35.0+cu130 the collector cannot verify"),
        ({"version": "0.36.0"}, {"fake_fallback"}, "on vLLM 0.36.0 the collector cannot verify"),
        ({"config": MISTRAL_CONFIG}, {"fake_fallback"}, "on vLLM 0.35.0 the collector cannot verify"),
        ({"config": MISTRAL_CONFIG, "version": "0.34.0"}, {DENSE_SKIP}, None),
        ({"config": {**MISTRAL_CONFIG, **DECLARED}}, {DENSE_SKIP}, None),
        ({"config": MOE_CONFIG, **ONE_GPU}, {"fake_fallback"}, "on one GPU runs without prefix caching"),
    ],
    ids=["0.33", "local build", "0.36", "mistral", "mistral on 0.34", "declared", "experts on one GPU"],
)
def test_a_plan_says_beforehand_when_direct_timing_will_leave_out_its_decode_rows(
    campaign, caplog, planned, regimes, said
):
    run = campaign(**planned)

    warnings = [message for message in caplog.messages if "fake_fallback" in message]
    assert len(warnings) == (0 if said is None else 1)
    assert said is None or said in warnings[0]
    assert run.run() == []
    assert {row["kv_seed_regime"] for row in run.table()[0] if row["workload_kind"] == "decode"} == regimes
    # The readiness check of the guided route names the same cause. It reads the plan that the campaign saved.
    saved = repeatability.load_repeatability_source(run.root)
    cell = next(cell for cell in saved.cells if cell.workload_kind == "decode")
    report = _cell_report(saved, cell, run.root, run.checkpoint["cells"][cell.cell_id])
    blockers = [blocker for blocker in report["blockers"] if "no direct-eligible timing points" in blocker]
    assert len(blockers) == len(warnings)
    assert said is None or said in blockers[0]


def test_a_wider_plan_takes_the_published_cells_of_its_points_file(tmp_path, campaign):
    """The file has a decode entry below two tokens per request, whose row stands at the context its step measures."""
    points = {"fpm_benchmark_points_file": _points_file(tmp_path)}
    assert campaign(**points).run() == []
    wider = campaign(**points, fpm_gpu_counts=[1, 2])
    settings = {"checkpoint_dir": str(tmp_path / "wider")}

    assert wider.run(**settings) == []

    published = json.loads((tmp_path / "wider" / "fpm_forward.json").read_text())["database"]
    reused = {cell.cell_id for cell in wider.plan.cells if cell.topology.total_gpus == 2}
    assert (published["status"], set(published["skipped_first_publisher_wins"])) == ("passed", reused)
    rows, _sidecar = wider.table()
    assert {row["cell_id"] for row in rows} == {cell.cell_id for cell in wider.plan.cells}
    assert (4, 8) in {(row["batch_size"], row["total_kv_read_tokens"]) for row in rows}
    launched = len(wider.pods)
    assert wider.run(**settings, resume=True) == []
    assert len(wider.pods) == launched and wider.table()[0] == rows


def test_a_smoke_collection_passes_and_publishes_nothing(tmp_path, campaign):
    run = campaign()

    assert run.run(smoke=True) == []

    checkpoint = json.loads((tmp_path / "checkpoints" / "fpm_forward_smoke.json").read_text())
    assert checkpoint["smoke"]["status"] == "passed" and checkpoint["smoke"]["formal_database_written"] is False
    assert not (tmp_path / "systems").exists()
    # A smoke measures fewer points than the collection, and the same plan stands behind both.
    small = {pod.cell.cell_id: len(pod.ranks()[0]["results"]) for pod in run.pods}
    run.pods.clear()
    assert run.run() == []
    assert all(len(pod.ranks()[0]["results"]) > small[pod.cell.cell_id] for pod in run.pods)


def test_a_collection_that_observes_the_memory_runs_with_the_scheduler_class_of_the_observer(monkeypatch, campaign):
    # The plan of a guided route whose profile waits for the memory of its cells.
    monkeypatch.setattr(runner, "_observe_runtime_memory", lambda *_asked: True)
    run = campaign()

    assert run.run() == []

    classes = [
        *("--worker-cls", "fpm_memory_worker.FpmResourceWorker"),
        *("--scheduler-cls", "fpm_memory_vllmbench_scheduler.FpmResourceVllmBenchScheduler"),
    ]
    for pod in run.pods:
        (result,) = pod.ranks()
        start = pod.launched_with.index("--worker-cls")
        assert pod.launched_with[start : start + len(classes)] == classes
        native = result["engine"]["native"]
        assert native["launcher"]["scheduler_cls"] == classes[-1]
        # The observer needs the scheduler of one batch at a time, and the launcher holds the engine to it.
        assert native["scheduler"]["async_scheduling"] is False
        assert "scheduler.async_scheduling" in {row["rule"] for row in result["checks"]}
        for name in ("fpm_memory_observer.py", "fpm_memory_worker.py", "fpm_memory_vllmbench_scheduler.py"):
            assert (pod.workdir / name).is_file()
        assert not (pod.workdir / "fpm_memory_scheduler.py").exists()


# ---------------------------------------------------------------------------------------------------------------
# What a cell must not publish
# ---------------------------------------------------------------------------------------------------------------


def _without_warmed_contexts(world: fake.World, _cell) -> None:
    """An engine that computes no decode context, although the model has expert layers."""

    def planned(core) -> None:
        planning = core.planning

        def without() -> dict:
            block = planning()
            if "decode" in core.request["workload"]["phases"]:
                block["warmup"] = {"strategy": "none", "skip_reason": "prefix_caching_disabled"}
            return block

        core.planning = without

    world.at["planning"] = planned


def test_an_expert_parallel_decode_cell_without_computed_contexts_is_not_published(tmp_path, campaign):
    run = campaign(config=MOE_CONFIG, fpm_parallel_presets=["tep"], prepare=_without_warmed_contexts)

    (error,) = run.run()

    decode = next(pod for pod in run.pods if pod.cell.workload_kind == "decode")
    # The launch itself is a complete one, and its result says what it did.
    assert (decode.code, decode.gate.returncode) == (0, 0)
    context = json.loads((decode.cell_dir / "raw" / POD / "benchmark.json").read_text())["protocol"]["state"]
    assert context["decode_context"]["reason"] == "prefix_caching_disabled"
    assert error["cell_id"] == decode.cell.cell_id
    assert (
        "a decode cell of the strategy tep is published with a computed decode context, and the run resolved it to "
        "'synthetic' (reason: 'prefix_caching_disabled')"
    ) in error["error_message"]
    assert not (tmp_path / "systems").exists()


def test_a_run_that_fails_at_a_point_fails_its_cell_and_a_retry_collects_it(tmp_path, campaign):
    failures = []

    def fail_once(world, cell) -> None:
        if cell.workload_kind == "decode" and not failures:
            failures.append(cell)
            world.at["point:3"] = lambda core: core.fail("measured_kv_read_mismatch", benchmark_id=3, end=True)

    run = campaign(prepare=fail_once)

    (error,) = run.run()

    assert error["cell_id"] == failures[0].cell_id and "the launcher ended with 65" in error["error_message"]
    kept = json.loads((run.pods[-1].cell_dir / "raw" / POD / "benchmark.json").read_text())
    assert (kept["status"], kept["error"]["reason"]) == ("failed", "measured_kv_read_mismatch")
    assert run.checkpoint["cells"][error["cell_id"]]["status"] == "failed"
    assert not (tmp_path / "systems").exists()

    # A resume leaves the failed cell alone, and a retry runs it again and publishes both.
    assert [item["classification"] for item in run.run(resume=True)] == ["campaign_incomplete"]
    assert run.run(resume=True, retry_failed=True) == []
    assert [pod.cell.workload_kind for pod in run.pods] == ["prefill", "decode", "decode"]
    assert len(run.table()[0]) == sum(len(pod.ranks()[0]["results"]) for pod in (run.pods[0], run.pods[2]))


def test_a_collection_that_was_cut_off_is_recovered_from_its_files(campaign):
    run = campaign()
    assert run.run() == []
    rows, _sidecar = run.table()
    launched, checkpoint = len(run.pods), run.checkpoint
    # The process of the collector ended behind the second launch, before it wrote that the cell had passed.
    cell = run.plan.cells[1]
    entry = checkpoint["cells"][cell.cell_id]
    kept = ("started_at", "attempt_id", "total_gpus", "point_source", "global_warmup_iterations")
    checkpoint["cells"][cell.cell_id] = {"status": "running", **{key: entry[key] for key in kept}}
    del checkpoint["database"]
    run.checkpoint_path.write_text(json.dumps(checkpoint))
    shutil.rmtree(run.folder / "systems")

    assert run.run(resume=True) == []

    recovered = run.checkpoint["cells"][cell.cell_id]
    assert recovered["artifact_recovery"]["original_status"] == "running"
    assert recovered["measured_point_count"] == entry["measured_point_count"]
    assert run.table()[0] == rows
    # The pod of the cut-off launch was ended, and no cell ran again.
    assert [pod.launched_with for pod in run.pods[launched:]] == [None]


# ---------------------------------------------------------------------------------------------------------------
# The evidence and a repeat
# ---------------------------------------------------------------------------------------------------------------


FIXTURES = Path(__file__).parent / "fixtures"
RECORDED = FIXTURES / "vllmbench_qwen3_06b_vllm_0350"
# The command of a campaign whose plan pins the revision of its model by a profile.
PINNED = [
    *("--backend", "vllm", "--model-path", "Qwen/Qwen3-0.6B", "--model-architecture", "Qwen3ForCausalLM"),
    *("--fpm-model-config", str(FIXTURES / "vllmbench_published_rows" / "qwen3-config.json")),
    *("--gpu", "l40s", "--fpm-max-gpus", "1", "--fpm-gpu-counts", "1", "--fpm-parallel-presets", "tp"),
    *("--fpm-max-model-len", "1024", "--fpm-max-num-batched-tokens", "256", "--fpm-max-num-seqs", "16"),
    *("--fpm-max-prefill-isl", "256", "--fpm-max-prefill-batch-size", "16"),
    *("--fpm-backend-version", VERSION, "--fpm-runtime-backend-version", VERSION),
    *("--fpm-worker-type", "aggregated", "--fpm-prefill-cudagraph-policy", "runtime"),
    *("--fpm-weight-quantizations", "bfloat16", "--fpm-kv-cache-dtypes", "bfloat16"),
    *("--fpm-model-profile", str(RECORDED / "fpm-model-profile.json")),
    *("--fpm-benchmark-points-file", str(RECORDED / "benchmark-points.json")),
    *("--generator-set", "K8sConfig.k8s_image=example.invalid/vllm:test"),
]
UNPINNED = "source has no pinned model revision"


@pytest.mark.parametrize(
    ("settings", "missing", "status", "compared"),
    [
        ({"arguments": PINNED}, [], "passed", "comparable"),
        ({"config": MOE_CONFIG, "fpm_parallel_presets": ["dep"]}, [UNPINNED], "incomplete", "unestablished"),
    ],
    ids=["pinned", "two ranks without a pin"],
)
def test_a_collection_is_repeated_and_its_evidence_compared(
    tmp_path, monkeypatch, campaign, settings, missing, status, compared
):
    if "arguments" not in settings:
        settings = {**settings, "fpm_benchmark_points_file": _points_file(tmp_path)}
    run = campaign(**settings)
    assert run.run() == []
    backend = plan_backend(run.plan)
    for pod in run.pods:
        raw = pod.cell_dir / "raw"
        collection = selfbench_host.validate_collection(
            backend, pod.cell, raw, expected_plan_sha256=run.plan.sha256, expected_points=plan_points_source(run.plan)
        )
        execution = backend.execution_evidence(run.plan, pod.cell, raw, collection)
        assert (execution["failures"], execution["missing_evidence"]) == ([], missing)
        assert backend.measurement_evidence(pod.cell, raw, collection)["status"] == "recorded"
        # The guided route reads the same cell from the same files.
        report = _cell_report(run.plan, pod.cell, run.root, run.checkpoint["cells"][pod.cell.cell_id])
        assert (report["status"], report["blockers"]) == ("ready", [])
        assert report["execution"] == execution
        assert [item["verified"] for item in report["rank_diagnostics"]] == [True] * pod.cell.topology.dp

    # The archive of a campaign holds no value of an entry that may be private. A repeat asks for them again.
    for entry in run.deployment["K8sConfig"].get("extra_env", []):
        monkeypatch.setenv(entry["name"], entry["value"])
    launches = len(run.pods)
    report = repeatability.run_repeatability(
        run.plan,
        generator_overrides=repeatability.load_repeatability_deployment(run.root),
        source_campaign_dir=run.root,
        source_checkpoint_path=run.checkpoint_path,
        output_dir=tmp_path / "repeat",
        samples=2,
        # The FAKE times of a point are so short that the steps of the clock show in them.
        cv_threshold=1.0,
        source_agreement_threshold=1.0,
    )

    assert len(run.pods) - launches == 2 * len(run.plan.cells)
    assert report["status"] == status, report
    assert report["execution"]["source"] == "worker_observations"
    assert {point["comparability"]["status"] for point in report["points"]} == {compared}


@pytest.mark.parametrize("state", ["missing", "qualified", "failed"])
def test_a_slurm_cell_is_ready_when_its_processes_ran_on_the_cpus_of_the_plan(monkeypatch, campaign, state):
    run = campaign(**KINDS["Slurm"][0])
    assert run.run() == []

    for pod in run.pods:
        raw = pod.cell_dir / "raw" / POD
        policy = {"requested_cpus_per_task": 8, "cpu_bind": "cores", "local_gpu_count": 2}
        processes = [("launcher", policy), ("scheduler", {"dp_rank": 0})]
        processes += [("worker", {"dp_rank": 0, "tp_rank": rank, "pp_rank": 0}) for rank in range(2)]
        for index, (kind, settings) in enumerate(processes if state != "missing" else ()):
            # FAKE masks. The worker that failed ran on a CPU outside the pool of its launcher.
            cpus = [99] if state == "failed" and index == 3 else list(range(8))
            monkeypatch.setattr(
                observer, "cpu_affinity_snapshot", lambda pid=100 + index, cpus=cpus: _snapshot("node-a", pid, cpus)
            )
            observer.observe_cpu(kind, directory=raw, **settings)
        report = _cell_report(run.plan, pod.cell, run.root, run.checkpoint["cells"][pod.cell.cell_id])
        cpu = report["execution"]["cpu_affinity"]
        assert (cpu["status"], cpu["policy_required"]) == ({"missing": "incomplete"}.get(state, state), True)
        assert report["status"] == ("ready" if state == "qualified" else "blocked")
        assert all("CPU affinity: " in blocker for blocker in report["blockers"]), report["blockers"]


def test_the_memory_that_a_cell_observed_gives_the_resources_of_its_deployment(tmp_path, monkeypatch, campaign):
    monkeypatch.setattr(runner, "_observe_runtime_memory", lambda *_asked: True)
    limits = {"fpm_max_model_len": 4096, "fpm_max_num_batched_tokens": 1024, "fpm_max_num_seqs": 64}
    run = campaign(**limits, fpm_gpu_memory_utilization=0.9, fpm_benchmark_points_file=_points_file(tmp_path))
    assert run.run() == []

    asked = {"cudagraph_capture_sizes": [1, 2, 8, 128], "max_cudagraph_capture_size": 128}
    for pod in run.pods:
        raw = pod.cell_dir / "raw" / POD
        # What the observers of the worker and of the scheduler write in the pod, of a FAKE cache of 100 blocks.
        with monkeypatch.context() as image:
            image.setattr(observer, "RESULTS_DIR", raw)
            image.setattr(observer, "_offloader_type", lambda: "vllm.model_executor.offloader.base.NoopOffloader")
            image.setattr(observer.importlib.metadata, "version", lambda _name: VERSION)
            for rank in range(2):
                worker, scheduler, cache = _initialized_035()
                config = worker.vllm_config
                config.parallel_config.data_parallel_size = 1
                config.parallel_config.enable_expert_parallel = False
                config.model_config.quantization = config.quant_config = None
                # vLLM adds the limit of 64 sequences to a list with a larger size.
                config.compilation_config.cudagraph_capture_sizes = [1, 2, 8, 64, 128]
                config.compilation_config.max_cudagraph_capture_size = 128
                observer.observe("worker", worker, dp_rank=0, tp_rank=rank, pp_rank=0)
            observer.observe("scheduler", scheduler, dp_rank=0, cache_config=cache)
        resolve = functools.partial(
            resolve_runtime_resources,
            pod.cell,
            raw.parent,
            expected_plan_sha256=run.plan.sha256,
            expected_attempt_id=run.checkpoint["cells"][pod.cell.cell_id]["attempt_id"],
            expected_backend_version=VERSION,
            expected_context_length=4096,
            expected_max_num_tokens=1024,
            expected_max_batch_size=64,
            expected_gpu_memory_utilization=0.9,
        )
        for other in ([1, 2, 128], [1, 2, 4, 8, 128]):
            with pytest.raises(ValueError, match="initialized cudagraph_capture_sizes differs from the reviewed"):
                resolve(expected_compilation_config={**asked, "cudagraph_capture_sizes": other})
        found = resolve(expected_compilation_config=asked)
        # 98 of the 100 blocks are free, and a block holds 64 bytes of either layer.
        assert found["runtime_memory"]["kv_cache_bytes"] == 98 * 128
        source = json.loads(found["runtime_memory"]["provenance"])
        assert source["runtime_run_id"] == pod.ranks()[0]["run"]["run_id"]


# ---------------------------------------------------------------------------------------------------------------
# The transport and the gate
# ---------------------------------------------------------------------------------------------------------------

# The program that stands for vllmbench_launcher.py in the FAKE image: the launcher itself, loaded from the staging
# folder, with the FAKE vLLM of the file it is given installed. It starts nothing when a module came from anywhere else.
_LAUNCH_IN_THE_IMAGE = """
import importlib.util, json, os, sys
from types import SimpleNamespace

fake_file, program, *arguments = sys.argv[1:]
staging = os.path.dirname(program)
sys.path[0] = staging
spec = importlib.util.spec_from_file_location("fake_vllm_engine", fake_file)
fake = sys.modules["fake_vllm_engine"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fake)
import selfbench_driver, vllmbench_launcher

ours = [name for name in sys.modules if name.startswith(("selfbench_", "vllmbench_"))]
strays = [name for name in ours if os.path.dirname(sys.modules[name].__file__) != staging]
if strays:
    sys.exit(f"not among the staged files: {strays}")
# The file above adds the folder of the repository for the tests that run in it. A later import finds staged files only.
sys.path.remove(str(fake.RUNTIME))

with open(arguments[1]) as handle:
    target = json.load(handle)["target"]
world = fake.World(version=target["backend_version"], experts=target["model"]["has_expert_layers"])
fake.install(SimpleNamespace(setitem=lambda mapping, key, value: mapping.__setitem__(key, value)), world)
step = vllmbench_launcher.VllmSession._step


def counted(session):
    world.turns += 1
    step(session)


vllmbench_launcher.VllmSession._step = counted
vllmbench_launcher.POLL_SECONDS = 0.0005
sys.exit(vllmbench_launcher.main(arguments))
"""


class _Image:
    """The FAKE image of a cell for the real transports and the real gate: what a pod runs, run on this machine.

    ``python3`` of the image is a script. It hands the launcher to ``_LAUNCH_IN_THE_IMAGE``, notes the arguments of
    the preflight, which needs a real vLLM, and runs everything else with the interpreter of the test. ``installed``
    is the release of vLLM in the image, by default the one of the plan.
    """

    def __init__(self, folder: Path, plan, *, installed: str | None = None) -> None:
        self.folder, self.plan = folder, plan
        # What the gate printed, by cell.
        self.cell_output: list[str] = []
        self.preflights, bin_dir = folder / "preflights", folder / "image" / "bin"
        bin_dir.mkdir(parents=True)
        program = folder / "image" / "launch.py"
        program.write_text(_LAUNCH_IN_THE_IMAGE)
        (bin_dir / "python3").write_text(
            "#!/bin/bash\n"
            'case "$1" in\n'
            f'  */vllmbench_launcher.py) exec {sys.executable} -B {program} {Path(fake.__file__)} "$@" ;;\n'
            f"  */vllmbench_preflight.py) printf '%s\\n' \"$*\" >> {self.preflights}; exit 0 ;;\n"
            "esac\n"
            f'exec {sys.executable} -B "$@"\n'
        )
        (bin_dir / "python3").chmod(0o755)
        self.environment = {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(folder),
            "PYTHONPATH": _packages(folder, installed or plan.runtime_backend_version),
        }

    def run(self, command: list[str], *, stdin_text=None, timeout=None) -> subprocess.CompletedProcess:
        """Run ``command`` in the image. The one that names the gate runs the cell."""
        gate = self.folder / "fpm-bench" / "fpm_exec.sh"
        runs_the_cell = str(gate) in command[-1] and "hashlib" not in command[-1]
        if runs_the_cell:
            # The script names the two folders of a pod itself. This is its only change.
            text = gate.read_text()
            assert text.count("workdir=/tmp/fpm-bench\n") == 1
            text = text.replace("workdir=/tmp/fpm-bench\n", f"workdir={gate.parent}\n")
            for name in ("/results/engine.", 'Path("/results")'):
                text = text.replace(name, name.replace("/results", f"{self.folder}/results"))
            moved = self.folder / "image" / gate.name
            moved.write_text(text)
            command = [*command[:-1], command[-1].replace(str(gate), str(moved))]
        done = subprocess.run(
            command, env=self.environment, input=stdin_text, capture_output=True, text=True, timeout=timeout
        )
        if runs_the_cell:
            self.cell_output.append(done.stdout + done.stderr)
        return done


class _Kubectl(_Image):
    """A FAKE ``kubectl`` for the real Kubernetes runner: one ready pod, whose commands run in the FAKE image."""

    def __init__(self, folder: Path, plan) -> None:
        super().__init__(folder, plan)
        self.objects: dict[tuple[str, str], dict] = {}

    def __call__(self, runner_of_cell, *args, check=True, timeout=None, stdin_text=None):
        self.stdin_text = stdin_text
        done = getattr(self, f"_{args[0]}")(list(args[1:]), timeout)
        assert done.returncode == 0 or not check, done
        return done

    @staticmethod
    def _answer(stdout="", *, code=0, stderr="") -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(["kubectl"], code, stdout, stderr)

    def _apply(self, args, _timeout):
        documents = yaml.safe_load_all(Path(args[args.index("-f") + 1]).read_text())
        self.objects = {(item["kind"], item["metadata"]["name"]): item for item in documents if item}
        return self._answer()

    def _delete(self, _args, _timeout):
        self.objects = {}
        return self._answer()

    def _get(self, args, _timeout):
        if args[0] == "pods":
            ready = {"phase": "Running", "conditions": [{"type": "Ready", "status": "True"}]}
            items = [{"metadata": {"name": POD}, "status": ready}] if self.objects else []
            return self._answer(json.dumps({"items": items}))
        found = self.objects.get(tuple(args[0].split("/")))
        return self._answer(code=1, stderr="NotFound") if found is None else self._answer(json.dumps(found))

    def _logs(self, _args, _timeout):
        return self._answer()

    def _cp(self, args, _timeout):
        source, target = (Path(name.partition(":")[2] if f"/{POD}:" in name else name) for name in args)
        shutil.copyfile(source, target)
        return self._answer()

    def _exec(self, args, timeout):
        return self.run(["bash", "-c", args[-1]], stdin_text=self.stdin_text, timeout=timeout)


def test_a_collection_runs_through_the_transport_and_the_gate_from_the_staged_files_alone(
    tmp_path, monkeypatch, campaign
):
    transport = runner.KubernetesCellRunner
    # One cell on two data-parallel ranks: each staged file is copied and held by commands of its own.
    run = campaign(
        config=MOE_CONFIG,
        fpm_worker_type="decode",
        fpm_parallel_presets=["dep"],
        fpm_benchmark_points_file=_points_file(tmp_path),
    )
    kubectl = _Kubectl(tmp_path, run.plan)
    monkeypatch.setattr(runner, "KubernetesCellRunner", transport)
    monkeypatch.setattr(runner, "_kubectl_command", lambda: ["kubectl"])
    monkeypatch.setattr(transport, "_kubectl", lambda self, *args, **keywords: kubectl(self, *args, **keywords))

    assert run.run() == [], kubectl.cell_output

    rows, sidecar = run.table()
    assert sidecar["measurement_policy"] == GPU_POLICY[0]
    points = sorted((row["workload_kind"], row["batch_size"], row["total_kv_read_tokens"]) for row in rows)
    assert points == [("decode", 2, 64), ("decode", 4, 8)]
    assert {row["kv_seed_regime"] for row in rows} == {"real_kv"}
    # The gate knows that the launcher ends by itself, and it started the preflight of the backend once, with the
    # request of the launch.
    workdir = tmp_path / "fpm-bench"
    assert "export FPM_EXITS_WHEN_DONE=1" in (workdir / fpm_contract.FPM_ENV_FILENAME).read_text()
    assert kubectl.preflights.read_text().splitlines() == [
        f"{workdir / 'vllmbench_preflight.py'} --request {workdir / REQUEST_FILENAME}"
    ]
    (cell,) = run.plan.cells
    (folder,) = tmp_path.glob(f"artifacts/*/cells/{cell.cell_id}")
    raw = folder / "raw" / POD
    # What the cell loop keeps of a pod: the results, the reports behind them, and the output of the engine.
    run_id = json.loads((raw / "benchmark.json").read_text())["run"]["run_id"]
    reports = f"vllmbench-reports/{run_id}"
    assert {path.relative_to(raw).as_posix() for path in raw.rglob("*") if path.is_file()} == {
        "benchmark.json",
        "benchmark_dp1.json",
        "benchmark_merged.json",
        COLLECTOR_PROVENANCE_FILENAME,
        runner.POINTS_RECEIPT_FILENAME,
        f"{reports}/rank0.jsonl",
        f"{reports}/rank1.jsonl",
        f"{reports}/go.json",
        "engine.stderr.log",
    }
    assert "complete: wrote " in (raw / "engine.stderr.log").read_text()
    for path in tmp_path.joinpath("artifacts").rglob("*"):
        assert not path.is_file() or SECRET.encode() not in path.read_bytes(), path


class _Srun(_Image):
    """FAKE Slurm commands for the real Slurm runner: an allocation of one node, whose steps run in the FAKE image.

    A step finds the two folders that are mounted into its container under the names of the folders of a pod.
    """

    def __call__(self, args, *, check=True, timeout=None, stdin_text=None):
        if args[0] != "srun":
            answer = {"scontrol": "node-a", "squeue": ""}[args[0]]
            if "job" in args:
                answer = "JobId=1234 JobState=RUNNING NodeList=node-a"
            return subprocess.CompletedProcess(args, 0, stdout=answer, stderr="")
        (mounts,) = [word.partition("=")[2] for word in args if word.startswith("--container-mounts=")]
        mounted = dict(reversed(mount.rsplit(":", 1)) for mount in mounts.split(","))
        for name, folder in (("/tmp/fpm-bench", "fpm-bench"), ("/results", "results")):
            (self.folder / folder).unlink(missing_ok=True)
            (self.folder / folder).symlink_to(mounted[name])
        command = [
            word.replace("/tmp/fpm-bench", f"{self.folder}/fpm-bench") for word in args[args.index("/usr/bin/env") :]
        ]
        done = self.run(command, stdin_text=stdin_text, timeout=timeout)
        if check:
            done.check_returncode()
        return done


@pytest.mark.parametrize("installed", [VERSION, "0.36.0"])
def test_a_slurm_collection_launches_in_an_image_with_the_release_of_its_plan_alone(
    tmp_path, monkeypatch, campaign, installed
):
    transport = slurm.SlurmCellRunner
    # One CPU, so that the gate finds the pool of the plan on every machine.
    run = campaign(
        **{**KINDS["Slurm"][0], "fpm_slurm_cpus_per_task": 1},
        fpm_worker_type="decode",
        fpm_benchmark_points_file=_points_file(tmp_path),
    )
    image = _Srun(tmp_path, run.plan, installed=installed)
    monkeypatch.setattr(slurm, "SlurmCellRunner", transport)
    monkeypatch.setattr(slurm.shutil, "which", lambda name: f"/fake/{name}")
    monkeypatch.setattr(runner, "_run_command", image)
    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "1")

    errors = run.run()

    (cell,) = run.plan.cells
    (folder,) = tmp_path.glob(f"artifacts/*/cells/{cell.cell_id}")
    raw = folder / "raw" / "node0000"
    provenance = json.loads((raw / COLLECTOR_PROVENANCE_FILENAME).read_text())
    assert (provenance["plan_sha256"], provenance["runtime"]["backend_version"]) == (run.plan.sha256, installed)
    if installed == VERSION:
        assert errors == [], image.cell_output
        rows, sidecar = run.table()
        assert (sidecar["measurement_policy"], len(rows)) == (GPU_POLICY[0], 2)
        # The gate of a Slurm cell looks at its CPUs before it starts the launcher.
        observed = json.loads((raw / "fpm-cpu-launcher.json").read_text())
        policy = {"requested_cpus_per_task": 1, "cpu_bind": "cores", "local_gpu_count": 2}
        assert {name: observed[name] for name in policy} == policy
    else:
        assert [error["classification"] for error in errors] == ["campaign_cell_failed"]
        assert image.cell_output == [] and not (tmp_path / "systems").exists()
        (said,) = folder.glob("logs/transport-failures/*/stderr.log")
        assert "FPM observed runtime changed: actual='0.36.0', expected='0.35.0'" in said.read_text()
    for path in tmp_path.joinpath("artifacts").rglob("*"):
        assert not path.is_file() or SECRET.encode() not in path.read_bytes(), path
