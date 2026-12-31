# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An SGLang collection from its plan to the published rows, on a FAKE cluster whose pods run the real launcher.

No SGLang, no GPU, no cluster and no network are involved.

- The plan is the planner's, from typed-in inputs and a FAKE model config under pytest's temporary directory,
  without a git checkout and without a memory estimate (``_hermetic_plans``). Every cell is rendered by the
  render of the host with the Generator (``selfbench_host.render_cell``).
- The cluster is FAKE (``_cluster``): one pod for each cell. A pod keeps the files that the cell loop stages
  for it, writes the provenance file from the keywords of the cell loop and runs the one command of the
  staged ``run.sh``: ``launcher.main`` with ``--request``, the staged request file, the separator and
  SGLang's arguments. The launcher, the driver, the recorder, the grid, the content plan and the artifact
  module are the real ones. The engine is the FAKE ``sglang`` package of ``test_fpm_sglbench_launcher.py``,
  which follows SGLang's arguments alone, so every time in a result is FAKE.
- After the launcher a pod runs the result check of the gate on the rank files that the request names, as
  ``runtime/fpm_exec.sh`` starts it (``_gate`` of ``test_fpm_sglbench_artifact.py``).
- The results folder of a pod is one folder of the test. ``FPM_RESULTS_DIR`` of the runner and of
  ``aisim.fpm_contract`` name it before the first cell is rendered, so the request file, the record of the
  launch and the launcher agree on the output path, and no file of a cell is changed after its render.
- The dataset of a text run is FAKE (``_fake_dataset_records`` of the launcher test). It lies under the name
  of the default dataset in the cache folder that a pod reads without a dataset in its request, and its
  digest stands in for the pinned one.
- Everything on the host is real: the cell loop of the runner, its check for the result files
  (``selfbench_host.require_results``), the validation (``selfbench_host.validate_collection``), the writer
  of rows and the writer of the table.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import shlex
import shutil
import signal
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from collector.fpm_forward import planner, runner, selfbench_host
from collector.fpm_forward.config import FPMCollectionOptions
from collector.fpm_forward.planner import build_collection_plan
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME

from aisim import fpm_contract

from ._results_dir import redirect_results_dir
from .test_fpm_sglbench_artifact import GATE_ACCEPT, _gate
from .test_fpm_sglbench_launcher import (
    BLOCKER_ENV,
    RECORDER_ENV,
    _fake_dataset_records,
    _launch_rendered_cell,
    _process_state,  # noqa: F401
    contract,
    core_content,
    launcher,
)

pytestmark = pytest.mark.unit

# The inputs of a plan, as test_fpm_sglang_host.py types them for its plans.
MODEL = "private-org/dense-model"
MOE_MODEL = "private-org/moe-model"
SYSTEM = "h200_sxm"
RELEASE = "0.5.23"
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
# The deployment input a collection on Kubernetes cannot do without: the image of the pod.
DEPLOYMENT = {"K8sConfig": {"k8s_image": "example.invalid/sglang:test"}}

POD = "pod-0"
PROVENANCE_FILENAME = "collector-provenance.json"
COMMAND_LINE_START = "engine_command=("


@pytest.fixture(autouse=True)
def _hermetic_plans(monkeypatch):
    """Plan without a git checkout and without a memory estimate, so a plan hash depends on its inputs alone."""

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("memory estimate intentionally unavailable")

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")
    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)


def _options(**overrides) -> FPMCollectionOptions:
    # The backend is among the arguments, as on the command line: the default of the power option depends on it.
    values = {"backend": "sglang", "fpm_max_gpus": 2, "fpm_prefill_cudagraph_policy": "runtime", **overrides}
    return FPMCollectionOptions.from_args(argparse.Namespace(**values))


def _config(tmp_path: Path, document: dict = DENSE_CONFIG) -> str:
    """Write a model config and return its path, as --fpm-model-config takes it. One file per architecture."""
    path = tmp_path / f"{document['architectures'][0]}.json"
    path.write_text(json.dumps(document))
    return str(path)


def _plan_inputs(tmp_path: Path, **overrides) -> dict:
    """The inputs of a dense TP collection on one and two GPUs, with everything an SGLang plan must give."""
    inputs = {
        "backend": "sglang",
        "model_path": MODEL,
        "model_architecture": "Phi3ForCausalLM",
        "system": SYSTEM,
        "selected_ops": {"attention_context", "attention_generation"},
        "has_model_cases": False,
        "options": _options(),
        "model_config_path": _config(tmp_path),
        # --fpm-runtime-backend-version and --fpm-backend-version (entry.py, resolve_inputs).
        "collector_config": {"runtime_backend_version": RELEASE, "aic_database_version": RELEASE},
    }
    return {**inputs, **overrides}


def _moe_plan_inputs(tmp_path: Path, **overrides) -> dict:
    """The inputs of a collection of the FAKE MoE model on one and two GPUs, with the TEP preset."""
    inputs = {
        "model_path": MOE_MODEL,
        "model_architecture": "NewMoeDsaForCausalLM",
        "model_config_path": _config(tmp_path, MOE_CONFIG),
        # --fpm-parallel-presets tep. The default preset of a MoE model also plans DEP and pure TP cells.
        "options": _options(fpm_parallel_presets=["tep"]),
    }
    return _plan_inputs(tmp_path, **{**inputs, **overrides})


# ---------------------------------------------------------------------------------------------------------------
# The FAKE cluster
# ---------------------------------------------------------------------------------------------------------------


def _engine_command(run_script: Path) -> list[str]:
    """The words of the one command line of a rendered ``run.sh``."""
    (line,) = [line for line in run_script.read_text().splitlines() if line.startswith(COMMAND_LINE_START)]
    assert line.endswith(")")
    return shlex.split(line[len(COMMAND_LINE_START) : -1])


@contextlib.contextmanager
def _pod_process():
    """The process of a FAKE pod: yields what the fakes of its launch are put into.

    When the pod is gone, so are the fakes, the two variables that the launcher sets for the life of its
    process, and its handling of SIGTERM and SIGINT. The next pod starts as a process of its own does.
    """
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    with pytest.MonkeyPatch.context() as process:
        for name in (RECORDER_ENV, BLOCKER_ENV):
            process.setenv(name, "")
            process.delenv(name)
        try:
            yield process
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def _cluster(monkeypatch, plan, results: Path, prepare=None) -> list:
    """Put a FAKE cluster in the place of the Kubernetes runner. Returns the list it adds the pod of each cell to.

    ``results`` is the results folder of a pod, the one the cells are rendered for. ``prepare`` gets the FAKE
    world of a launch before the launcher starts: what the FAKE engine of the pod holds beyond its arguments.
    """
    cells = {cell.cell_id: cell for cell in plan.cells}
    pods = []

    class FakePod:
        def __init__(self, _manifest, cell_dir, **_settings):
            self.cell = cells[cell_dir.name]
            self.cell_dir = cell_dir
            # The files of the pod by their paths in it, each with the file of the host it was staged from.
            self.staged: dict[str, Path] = {}
            self.engine_argv: list[str] = []
            self.timeout_seconds = self.code = self.gate = None
            pods.append(self)

        def cleanup(self):
            pass

        def apply(self):
            pass

        def wait_ready(self, _expected_nodes):
            return [POD]

        def stage(self, _pods, files):
            self.staged = {f"{runner.REMOTE_WORKDIR}/{path.name}": path for path in files}

        def prepare_attempt(self, _pods, **keywords):
            # The Kubernetes runner empties the results folder of the pod and has the pod write this file there.
            # The release is the one the plan names, which is the release the FAKE ``sglang`` package reports.
            shutil.rmtree(results, ignore_errors=True)
            results.mkdir(parents=True)
            provenance = {
                "schema_name": "aic_fpm_collector_provenance",
                "schema_version": 1,
                "cell_id": keywords["cell_id"],
                "plan_sha256": keywords["plan_sha256"],
                "attempt_id": keywords["attempt_id"],
                "backend_version": keywords["expected_backend_version"],
                "runtime": {"backend": keywords["backend"], "backend_version": keywords["runtime_backend_version"]},
            }
            (results / PROVENANCE_FILENAME).write_text(json.dumps(provenance))

        def execute(self, _pods, *, timeout_seconds):
            self.timeout_seconds = timeout_seconds
            # The command of the staged script names the launcher and the request file by their paths in the pod.
            run_script = self.staged[f"{runner.REMOTE_WORKDIR}/{fpm_contract.FPM_RUN_SCRIPT_FILENAME}"]
            interpreter, program, flag, request_file, separator, *self.engine_argv = _engine_command(run_script)
            assert (interpreter, flag, separator) == ("python3", "--request", "--")
            assert self.staged[program].samefile(launcher.__file__)
            with _pod_process() as process:
                self.code, _world = _launch_rendered_cell(
                    process, self.staged[request_file], self.engine_argv, prepare=prepare
                )
            # The gate checks the rank files that follow from the output path of the request.
            request = json.loads(self.staged[request_file].read_text(encoding="utf-8"))
            named = contract.result_paths(request["run"]["output_path"], self.cell.topology.dp)
            self.gate = _gate(named["rank_paths"], self.cell.workload_kind)
            if self.code != 0 or self.gate.returncode != GATE_ACCEPT:
                raise RuntimeError(
                    f"FAKE pod of {self.cell.cell_id}: the launcher ended with {self.code} and the result check "
                    f"of the gate with {self.gate.returncode}: {self.gate.stderr}"
                )

        def collect(self, _pods, *, require_benchmark=True):
            # The cell loop asks for the result files of a registry backend itself, by their names.
            assert require_benchmark is False
            shutil.copytree(results, self.cell_dir / "raw" / POD, dirs_exist_ok=True)

    monkeypatch.setattr(runner, "KubernetesCellRunner", FakePod)
    return pods


# ---------------------------------------------------------------------------------------------------------------
# A collection
# ---------------------------------------------------------------------------------------------------------------


def _collect(tmp_path: Path, monkeypatch, inputs, prepare=None):
    """Plan a collection from ``inputs``, run its cells on the FAKE cluster and publish its table under
    ``tmp_path``. Returns the plan, the results folder of a pod, the errors of the run and the pods."""
    # The results folder of a pod is a folder of the test before anything is rendered, so a request names the
    # path its launcher writes to and nothing of a cell folder is rewritten afterwards.
    results = tmp_path / "results"
    redirect_results_dir(monkeypatch, results)
    plan = build_collection_plan(**inputs(tmp_path, generator_overrides=DEPLOYMENT))
    pods = _cluster(monkeypatch, plan, results, prepare)
    errors = runner.run_collection(
        plan,
        resume=False,
        generator_overrides=DEPLOYMENT,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        artifact_root=str(tmp_path / "artifacts"),
        retry_failed=False,
        database_root=str(tmp_path / "systems"),
    )
    return plan, results, errors, pods


def _rank_file(pod) -> dict:
    """The result of rank 0 as the cell loop collected it from ``pod``."""
    return json.loads((pod.cell_dir / "raw" / POD / "benchmark.json").read_text(encoding="utf-8"))


def _measured(pod) -> list[tuple]:
    """The points the launcher of ``pod`` measured, each with the time of its slowest rank in milliseconds."""
    return sorted(
        (
            row["point"]["batch_size"],
            row["point"]["total_prefill_tokens"],
            row["point"]["total_kv_read_tokens"],
            max(fpm["wall_time"] for fpm in row["fpms"]) * 1000.0,
        )
        for row in _rank_file(pod)["results"]
    )


def _assert_collected_and_published(tmp_path: Path, plan, results: Path, errors: list, pods: list) -> None:
    """Every cell of ``plan`` ran on a pod of its own and passed, and the published table holds the points
    its launcher measured, with their times."""
    assert errors == []
    assert [pod.cell for pod in pods] == list(plan.cells)
    checkpoint = json.loads((tmp_path / "checkpoints" / "fpm_forward.json").read_text())
    assert {record["status"] for record in checkpoint["cells"].values()} == {"passed"}
    for pod in pods:
        # The pod ran the request file and the arguments that its cell folder keeps, for as long as the launch
        # lets the host wait, and wrote where the request says.
        request = json.loads((pod.cell_dir / REQUEST_FILENAME).read_text(encoding="utf-8"))
        launch = json.loads((pod.cell_dir / selfbench_host.LAUNCH_FILENAME).read_text(encoding="utf-8"))
        assert request["run"]["cell_id"] == pod.cell.cell_id
        assert request["run"]["output_path"] == str(results / "benchmark.json")
        assert (
            pod.staged[f"{runner.REMOTE_WORKDIR}/{REQUEST_FILENAME}"].read_bytes()
            == (pod.cell_dir / REQUEST_FILENAME).read_bytes()
        )
        assert (pod.engine_argv, pod.timeout_seconds) == (launch["engine_argv"], launch["host_timeout_seconds"])
        assert (pod.code, pod.gate.returncode) == (0, GATE_ACCEPT)
        on_disk = _rank_file(pod)
        assert (on_disk["status"], on_disk["valid"], on_disk["request"]) == ("complete", True, request)
        assert on_disk["coverage"]["completed_points"] == on_disk["coverage"]["expected_points"] > 1
        assert checkpoint["cells"][pod.cell.cell_id]["measured_point_count"] == len(on_disk["results"])
    # The table lies under the data label of the plan, and its rows are the measured points of every cell.
    assert checkpoint["database"]["status"] == "passed"
    table = tmp_path / "systems" / SYSTEM / "sglang" / RELEASE
    metadata = json.loads((table / "fpm_forward_perf.metadata.json").read_text())
    assert (metadata["backend"], metadata["backend_version"]) == ("sglang", RELEASE)
    rows = pq.read_table(table / "fpm_forward_perf.parquet").to_pylist()
    assert metadata["row_count"] == len(rows) == sum(len(_measured(pod)) for pod in pods)
    for pod in pods:
        published = sorted(
            (row["batch_size"], row["total_prefill_tokens"], row["total_kv_read_tokens"], row["latency_ms"])
            for row in rows
            if row["cell_id"] == pod.cell.cell_id
        )
        assert published == _measured(pod)
        assert {
            (row["workload_kind"], row["tp"], row["moe_ep"]) for row in rows if row["cell_id"] == pod.cell.cell_id
        } == {(pod.cell.workload_kind, pod.cell.topology.tp, pod.cell.topology.moe_ep)}


def test_a_dense_collection_runs_through_the_launcher_to_the_published_rows(tmp_path, monkeypatch):
    plan, results, errors, pods = _collect(tmp_path, monkeypatch, _plan_inputs)

    _assert_collected_and_published(tmp_path, plan, results, errors, pods)
    # One and two GPUs for each phase, and the content the backend chooses for a dense model: seeded ids.
    assert [(pod.cell.workload_kind, pod.cell.parallel_strategy, pod.cell.topology.tp) for pod in pods] == [
        ("prefill", "single", 1),
        ("prefill", "tp", 2),
        ("decode", "single", 1),
        ("decode", "tp", 2),
    ]
    for pod in pods:
        on_disk = _rank_file(pod)
        asked = on_disk["request"]["content"]
        assert (asked["source"], asked["dataset"]) == ("auto", None)
        recorded = on_disk["protocol"]["content"]
        assert (recorded["source"], recorded["dataset"]) == ("seeded_token_ids", None)


def test_a_moe_collection_reads_the_default_dataset_from_the_cache_folder_of_the_pod(tmp_path, monkeypatch):
    # The request of a plan names no dataset, so a pod reads the default one from its cache folder, which a
    # fixture of the launcher test points into the temporary directory. A FAKE file lies there under the name
    # of the default dataset, and its digest stands in for the pinned one.
    cached = Path(core_content.DEFAULT_DATASET_CACHE_DIR) / core_content.DEFAULT_DATASET_URI.rpartition("/")[2]
    # The file is written below, so its folder is held to lie in the temporary directory before anything is
    # created: the cache folder that the launcher names for a pod is a folder of the machine.
    assert tmp_path in cached.parents
    data = json.dumps(_fake_dataset_records()).encode()
    digest = hashlib.sha256(data).hexdigest()
    cached.parent.mkdir()
    cached.write_bytes(data)
    monkeypatch.setattr(core_content, "DEFAULT_DATASET_SHA256", digest)

    def prepare(world):
        # The FAKE engine of a pod loads a model whose config has the expert key of the plan's model.
        world.experts = {"n_routed_experts": MOE_CONFIG["n_routed_experts"]}

    plan, results, errors, pods = _collect(tmp_path, monkeypatch, _moe_plan_inputs, prepare)

    _assert_collected_and_published(tmp_path, plan, results, errors, pods)
    # One GPU and the tensor- and expert-parallel layout on two for each phase, and the content the backend
    # chooses for a model with expert layers: the texts of the dataset, which nothing fetched.
    assert [(pod.cell.workload_kind, pod.cell.parallel_strategy, pod.cell.topology.moe_ep) for pod in pods] == [
        ("prefill", "single", 1),
        ("prefill", "tep", 2),
        ("decode", "single", 1),
        ("decode", "tep", 2),
    ]
    for pod in pods:
        on_disk = _rank_file(pod)
        asked = on_disk["request"]["content"]
        assert (asked["source"], asked["dataset"]) == ("auto", None)
        assert on_disk["request"]["target"]["model"]["has_expert_layers"] is True
        recorded = on_disk["protocol"]["content"]
        assert recorded["source"] == "dataset_text"
        assert (recorded["dataset"]["path"], recorded["dataset"]["sha256"]) == (str(cached), digest)
        assert recorded["dataset"]["downloaded"] is False
