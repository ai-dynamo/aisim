# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Generator FPM target with a launch description.

A self-benchmark backend that declares its launch (``aisim.fpm_contract.FpmLaunchSpec``) gets the
infrastructure of its own worker and its own command in ``run.sh``; the target reads no engine flag. These
tests render an SGLang cell in each layout the SGLang launcher supports and exercise each refusal of the
declared path. Cells without a description are covered by ``test_fpm_artifacts.py``.
"""

from __future__ import annotations

import copy
import shlex
import subprocess
from dataclasses import replace

import pytest

from aisim.fpm_contract import (
    FPM_BARRIER_TIMEOUT_ENV,
    FPM_ENGINE_BENCHMARK_OUTPUT_ENV,
    FPM_ENV_EXPORTED_VARS,
    FPM_ENV_FILENAME,
    FPM_LAUNCH_ENV_VARS,
    FPM_MANIFEST_FILENAME,
    FPM_RUN_ID_ENV,
    FPM_RUN_SCRIPT_FILENAME,
    FpmLaunchSpec,
    FpmLayout,
)
from aisim.generator import api
from aisim.generator.rendering.engine import render_backend_templates
from aisim.generator.request import from_legacy_params

from .test_fpm_artifacts import (
    _ARTIFACT_TRIO,
    _FOREGROUND_EXEC_LINE,
    _clean_env,
    _consumed_fpm_variables,
    _export_assignments,
    _export_value,
    _main_container,
    _params,
    _pod,
    _write_runtime,
)
from .test_fpm_artifacts import _render as _render_from_argv

pytestmark = pytest.mark.unit

_SGLANG_VERSION = "0.5.11"
_IMAGE = "example.invalid/sglang:test"
# The two variables that run.sh of the argv path sets for its engine beside the engine-side name of the output
# path (``FPM_ENGINE_BENCHMARK_OUTPUT_ENV``): the cache folder of the KV warm-up dataset and the worker id.
_DATASET_CACHE_ENV = "DYN_BENCH_KV_WARMUP_CACHE_DIR"
_WORKER_ID_ENV = "DYN_FPM_WORKER_ID"
# What a backend declares: its own launcher with its own flags. The Generator reads none of them, also not the
# two that the argv path parses.
_COMMAND = (
    "python3",
    "/tmp/fpm-bench/sglbench_launcher.py",
    "--model-path",
    "/workspace/model_cache/GLM-5",
    "--tp-size",
    "4",
    "--benchmark-mode",
    "prefill",
    "--benchmark-output-path",
    "/results/benchmark.json",
)


def _layout(**sizes: int) -> FpmLayout:
    return FpmLayout(**{"tp": 1, "pp": 1, "dp": 1, "cp": 1, "moe_tp": 1, "moe_ep": 1, "nodes": 1, **sizes})


def _launch(layout: FpmLayout | None = None, **fields) -> FpmLaunchSpec:
    values = {
        "backend": "sglang",
        "phase": "prefill",
        "output_path": "/results/benchmark.json",
        "wait_timeout_seconds": 16980,
        "layout": layout or _layout(tp=4),
        "engine_command": _COMMAND,
        "exits_when_done": True,
        "discovery": "none",
        "result_schema_versions": (2,),
        **fields,
    }
    return FpmLaunchSpec(**values)


def _sglang_params(*, is_moe: bool = False, gpus: int = 4, **sizes: int) -> dict:
    """The request of an SGLang cell: the fixture of the vLLM tests with an SGLang image and no vLLM flags."""
    params = _params()
    params["K8sConfig"]["k8s_image"] = _IMAGE
    params["WorkerConfig"]["agg_gpus_per_worker"] = gpus
    params["ModelConfig"]["is_moe"] = is_moe
    role = params["params"]["agg"]
    role["extra_cli_args"] = []
    role.update({"tensor_parallel_size": 1, "data_parallel_size": 1, "gpus_per_worker": gpus, **sizes})
    return params


def _without_engine_output_path(params: dict) -> None:
    """Take the engine-side name of the output path out of the worker's environment of ``params``."""
    extra_env = params["K8sConfig"]["extra_env"]
    extra_env[:] = [entry for entry in extra_env if entry["name"] != FPM_ENGINE_BENCHMARK_OUTPUT_ENV]


def _render(params: dict | None = None, launch: FpmLaunchSpec | None = None, backend: str = "sglang") -> dict:
    return render_backend_templates(
        copy.deepcopy(params or _sglang_params(tensor_parallel_size=4)),
        backend,
        version=_SGLANG_VERSION,
        deployment_target="fpm",
        fpm_launch=launch or _launch(),
    )


def _exported(env_script: str) -> set[str]:
    return {assignment.split("=", 1)[0] for assignment in _export_assignments(env_script)}


def _vllm_cell(*, is_moe: bool, gpus: int, data_parallel_size: int) -> dict:
    """The artifacts of the vLLM cell with the same deployment, image and GPUs."""
    params = _params()
    params["K8sConfig"]["k8s_image"] = _IMAGE
    params["WorkerConfig"]["agg_gpus_per_worker"] = gpus
    params["ModelConfig"]["is_moe"] = is_moe
    sizes = {"tensor_parallel_size": gpus // data_parallel_size, "data_parallel_size": data_parallel_size}
    params["params"]["agg"].update({**sizes, "gpus_per_worker": gpus})
    return _render_from_argv(params)


def _without_working_dir(manifest: str) -> str:
    lines = manifest.splitlines(keepends=True)
    kept = [line for line in lines if not line.lstrip().startswith("workingDir:")]
    assert len(lines) - len(kept) == 1
    return "".join(kept)


def _wrapper_lines(run_script: str) -> list[str]:
    """The lines of run.sh that belong to neither the worker's environment nor the engine command."""
    return [line for line in run_script.splitlines() if not line.startswith(("export ", "engine_command=("))]


def _is_with_one_run_of_lines_taken_out(shorter: list[str], longer: list[str]) -> bool:
    head = 0
    while head < len(shorter) and shorter[head] == longer[head]:
        head += 1
    return shorter[head:] == longer[len(longer) - (len(shorter) - head) :]


# The four layouts of the SGLang launcher, as the request states them and as the backend declares them. The
# SGLang rule folds the MoE widths into the worker's GPU limit, which the declared layout must equal.
_LAYOUTS = [
    pytest.param(False, {"tensor_parallel_size": 4}, {"tp": 4}, 4, id="dense-tp"),
    pytest.param(
        True,
        {"tensor_parallel_size": 4, "moe_tensor_parallel_size": 1, "moe_expert_parallel_size": 4},
        {"tp": 4, "moe_ep": 4},
        4,
        id="moe-tep",
    ),
    pytest.param(
        True,
        {"tensor_parallel_size": 4, "moe_tensor_parallel_size": 4, "moe_expert_parallel_size": 1},
        {"tp": 4, "moe_tp": 4},
        4,
        id="moe-pure-tp",
    ),
    pytest.param(
        True,
        {
            "tensor_parallel_size": 1,
            "data_parallel_size": 2,
            "moe_tensor_parallel_size": 1,
            "moe_expert_parallel_size": 2,
        },
        {"dp": 2, "moe_ep": 2},
        2,
        id="moe-dep",
    ),
]


@pytest.mark.parametrize(("is_moe", "sizes", "layout", "gpus"), _LAYOUTS)
def test_declared_sglang_cell_renders_in_each_launcher_layout(is_moe, sizes, layout, gpus):
    launch = _launch(_layout(**layout))

    artifacts = _render(_sglang_params(is_moe=is_moe, gpus=gpus, **sizes), launch)

    assert set(artifacts) == _ARTIFACT_TRIO

    # The resource Pod is the SGLang worker's infrastructure without its command and its working directory,
    # and that infrastructure is the vLLM worker's: the collection runtime finds the same Pod under both.
    container = _main_container(_pod(artifacts))
    assert container["resources"]["limits"]["nvidia.com/gpu"] == str(gpus)
    assert "workingDir" not in container
    vllm_cell = _vllm_cell(is_moe=is_moe, gpus=gpus, data_parallel_size=layout.get("dp", 1))
    assert artifacts[FPM_MANIFEST_FILENAME] == _without_working_dir(vllm_cell[FPM_MANIFEST_FILENAME])

    # fpm_env.sh holds the declared values, and the lifecycle of the launch beside the contract's names.
    env_script = artifacts[FPM_ENV_FILENAME]
    assert _exported(env_script) == set(FPM_ENV_EXPORTED_VARS) | set(FPM_LAUNCH_ENV_VARS)
    data_parallel_ranks = str(layout.get("dp", 1))
    assert {name: _export_value(env_script, name) for name in sorted(_exported(env_script))} == {
        "FPM_BENCHMARK_MODE": "prefill",
        "FPM_BENCHMARK_OUTPUT_PATH": "/results/benchmark.json",
        "FPM_DATA_PARALLEL_SIZE": data_parallel_ranks,
        "FPM_DISCOVERY": "none",
        "FPM_EXITS_WHEN_DONE": "1",
        "FPM_LOCAL_DATA_PARALLEL_SIZE": data_parallel_ranks,
        "FPM_MASTER_ADDR": "$fpm_master_addr",
        "FPM_NODE_COUNT": "1",
        "FPM_NODE_RANK": "$fpm_node_rank",
        "FPM_RESULT_SCHEMA_VERSION": "2",
        "FPM_WAIT_TIMEOUT_SECONDS": "16980",
    }

    # run.sh holds the declared command and nothing that would change it.
    run_script = artifacts[FPM_RUN_SCRIPT_FILENAME]
    lines = run_script.splitlines()
    assert [line for line in lines if "engine_command" in line] == [
        f"engine_command=({shlex.join(_COMMAND)})",
        _FOREGROUND_EXEC_LINE,
    ]
    assert lines[-1] == _FOREGROUND_EXEC_LINE
    assert _consumed_fpm_variables(run_script) <= set(FPM_ENV_EXPORTED_VARS) | {FPM_RUN_ID_ENV}
    # The rest of the wrapper is the vLLM cell's, less one run of lines: the cache folder of the dataset and
    # what changes the command.
    assert _is_with_one_run_of_lines_taken_out(
        _wrapper_lines(run_script), _wrapper_lines(vllm_cell[FPM_RUN_SCRIPT_FILENAME])
    )
    for name in (FPM_ENV_FILENAME, FPM_RUN_SCRIPT_FILENAME):
        syntax = subprocess.run(["bash", "-n"], input=artifacts[name], text=True, capture_output=True, check=False)
        assert syntax.returncode == 0, f"{name}: {syntax.stderr}"


def test_declared_values_reach_fpm_env():
    launch = _launch(
        phase="decode",
        output_path="/results/run1/benchmark.json",
        wait_timeout_seconds=15120,
        exits_when_done=False,
        discovery="etcd",
        result_schema_versions=(4, 2),
    )
    params = _sglang_params(tensor_parallel_size=4)
    _without_engine_output_path(params)
    params["K8sConfig"]["extra_env"].append({"name": FPM_BARRIER_TIMEOUT_ENV, "value": "45"})

    artifacts = _render(params, launch)
    env_script = artifacts[FPM_ENV_FILENAME]

    assert _exported(env_script) == set(FPM_ENV_EXPORTED_VARS) | set(FPM_LAUNCH_ENV_VARS) | {FPM_BARRIER_TIMEOUT_ENV}
    assert _export_value(env_script, "FPM_BENCHMARK_MODE") == "decode"
    assert _export_value(env_script, "FPM_BENCHMARK_OUTPUT_PATH") == "/results/run1/benchmark.json"
    assert _export_value(env_script, "FPM_WAIT_TIMEOUT_SECONDS") == "15120"
    assert _export_value(env_script, "FPM_RESULT_SCHEMA_VERSION") == "2,4"
    assert _export_value(env_script, "FPM_EXITS_WHEN_DONE") == "0"
    assert _export_value(env_script, "FPM_DISCOVERY") == "etcd"
    assert _export_value(env_script, FPM_BARRIER_TIMEOUT_ENV) == "45"
    # The engine-side name of the output path is not added when the request has none: the declared command
    # carries the path.
    run_script = artifacts[FPM_RUN_SCRIPT_FILENAME]
    assert FPM_ENGINE_BENCHMARK_OUTPUT_ENV not in run_script
    assert FPM_BARRIER_TIMEOUT_ENV not in run_script
    # A request that has the name with the declared path keeps its entry.
    params["K8sConfig"]["extra_env"].append(
        {"name": FPM_ENGINE_BENCHMARK_OUTPUT_ENV, "value": "/results/run1/benchmark.json"}
    )
    sent = _render(params, launch)[FPM_RUN_SCRIPT_FILENAME]
    assert _export_value(sent, FPM_ENGINE_BENCHMARK_OUTPUT_ENV) == "/results/run1/benchmark.json"


def test_declared_run_script_starts_the_declared_command_token_for_token(tmp_path):
    # Nothing but run.sh and the process it starts reads a declared cell's command. The tokens are ones a shell
    # or the argv path would change: an empty one, spaces, a quote, an expansion, and the placeholder that the
    # argv path replaces with the node rank. The stand-in also prints what it inherits, and "unset" for a name
    # it does not inherit: the lifecycle of the launch and the worker's own environment, and no worker id,
    # which run.sh sets for the engine of the argv path alone.
    tokens = ("--flag", "", "two words", "it's", "$HOME", "__FPM_NODE_RANK__")
    inherited = ("FPM_EXITS_WHEN_DONE", "FPM_DISCOVERY", _WORKER_ID_ENV, "NCCL_DEBUG", "HF_HOME")
    printed = " ".join(f'"${{{name}-unset}}"' for name in inherited)
    stand_in = f'printf "%s\\n" {printed} "$@"; exit 23'
    launch = _launch(engine_command=("bash", "-c", stand_in, "argv0", *tokens))
    # The model cache is a folder of this test, so that run.sh makes the folder of the FlashInfer cubins there.
    model_cache = tmp_path / "models"
    model_cache.mkdir()
    params = _sglang_params(tensor_parallel_size=4)
    params["K8sConfig"].update({"k8s_pvc_mount_path": str(model_cache), "k8s_hf_home": f"{model_cache}/GLM-5"})
    script_path = _write_runtime(tmp_path, _render(params, launch))
    # The shell of the test may hold a worker id of its own; run.sh is started without one.
    environment = _clean_env(TMPDIR=str(tmp_path))
    environment.pop(_WORKER_ID_ENV, None)

    completed = subprocess.run(
        ["bash", str(script_path)],
        text=True,
        capture_output=True,
        env=environment,
        timeout=8,
        check=False,
    )

    assert completed.returncode == 23, completed.stderr
    assert completed.stdout.splitlines() == ["1", "none", "unset", "INFO", f"{model_cache}/GLM-5", *tokens]
    # run.sh made the cubin folder under HF_HOME and no folder for a dataset beside it.
    assert sorted(path.relative_to(model_cache).as_posix() for path in model_cache.rglob("*")) == [
        "GLM-5",
        "GLM-5/flashinfer-cubins",
    ]


def test_declared_run_script_sets_none_of_the_engine_variables_of_the_argv_path():
    # One deployment for both paths: the image, the GPUs and a worker's environment without the engine-side
    # name of the output path.
    declared_params = _sglang_params(tensor_parallel_size=4)
    argv_params = _params()
    argv_params["K8sConfig"]["k8s_image"] = _IMAGE
    argv_params["ModelConfig"]["is_moe"] = False
    for params in (declared_params, argv_params):
        _without_engine_output_path(params)
    assert declared_params["K8sConfig"] == argv_params["K8sConfig"]

    declared = _render(declared_params)[FPM_RUN_SCRIPT_FILENAME].splitlines()
    from_argv = _render_from_argv(argv_params)[FPM_RUN_SCRIPT_FILENAME].splitlines()

    # The argv path sets three variables for its engine beside the worker's environment: the output path, the
    # cache folder of the KV warm-up dataset and the worker id. A declared command gets none of them from run.sh.
    names = (FPM_ENGINE_BENCHMARK_OUTPUT_ENV, _DATASET_CACHE_ENV, _WORKER_ID_ENV)
    assert names == ("DYN_FPM_BENCHMARK_OUTPUT_PATH", "DYN_BENCH_KV_WARMUP_CACHE_DIR", "DYN_FPM_WORKER_ID")
    for name in names:
        assert [line for line in from_argv if name in line], name
        assert not [line for line in declared if name in line], name
    assert f"export {FPM_ENGINE_BENCHMARK_OUTPUT_ENV}=/results/benchmark.json" in from_argv
    # The cache folder comes with a block that looks for a folder it can write, between the block of the
    # FlashInfer cubins and the export of the worker id. The declared script holds no line of it but the last
    # three, which close a block of any kind and leave a line empty.
    first = from_argv.index("# The engine caches the decode KV warm-up dataset in")
    last = next(index for index, line in enumerate(from_argv) if line.startswith(f"export {_WORKER_ID_ENV}="))
    cache_block = from_argv[first:last]
    assert any("_fpm_scratch_dir fpm_datasets" in line for line in cache_block)
    assert cache_block[-3:] == ["  fi", "fi", ""]
    assert not [line for line in cache_block[:-3] if line in declared]
    assert not [line for line in declared if "fpm_datasets" in line]
    # The block of the FlashInfer cubins and the two shell functions it is written with stay for both paths.
    for line in (
        "_fpm_writable_dir() {",
        "_fpm_scratch_dir() {",
        '    export FLASHINFER_CUBIN_DIR="${HF_HOME}/flashinfer-cubins"',
    ):
        assert line in declared and line in from_argv, line


def test_declared_launch_travels_in_the_typed_request(tmp_path):
    launch = _launch()
    request = from_legacy_params(_sglang_params(tensor_parallel_size=4), "sglang")
    request = replace(
        request,
        backend=replace(request.backend, generated_config_version=_SGLANG_VERSION),
        emit=replace(request.emit, deployment_target="fpm", fpm_launch=launch),
    )

    assert request.validate() == []
    artifacts = api.generate_from_request(request, output_dir=str(tmp_path))

    assert artifacts == _render(launch=launch)
    assert (tmp_path / FPM_RUN_SCRIPT_FILENAME).read_text() == artifacts[FPM_RUN_SCRIPT_FILENAME]

    (other_target,) = replace(request, emit=replace(request.emit, deployment_target="dynamo-j2")).validate()
    assert "emit.fpm_launch" in other_target and "deployment_target" in other_target
    (other_backend,) = replace(request, backend=replace(request.backend, name="vllm")).validate()
    assert "emit.fpm_launch" in other_backend and "backend.name" in other_backend


def test_vllm_cell_keeps_the_names_a_declared_cell_reserves():
    # The lifecycle names are reserved in extra_env for a declared cell only: a vLLM cell refuses nothing new.
    params = _params()
    params["K8sConfig"]["extra_env"] += [
        {"name": "FPM_EXITS_WHEN_DONE", "value": "1"},
        {"name": "FPM_DISCOVERY", "value": "none"},
    ]

    artifacts = _render_from_argv(params)

    assert _exported(artifacts[FPM_ENV_FILENAME]) == set(FPM_ENV_EXPORTED_VARS)
    assert _export_value(artifacts[FPM_RUN_SCRIPT_FILENAME], "FPM_EXITS_WHEN_DONE") == "1"
    assert _export_value(artifacts[FPM_RUN_SCRIPT_FILENAME], "FPM_DISCOVERY") == "none"


def _with_encode_worker(params: dict) -> None:
    params["params"]["encode"] = {"gpus_per_worker": 1}
    params["WorkerConfig"].update({"encode_workers": 1, "encode_gpus_per_worker": 1})


def test_vllm_cell_with_a_second_worker_keeps_its_refusal():
    params = _params()
    _with_encode_worker(params)
    with pytest.raises(ValueError, match="FPM V1 requires exactly one aggregated VllmWorker"):
        _render_from_argv(params)


@pytest.mark.parametrize(("backend", "version"), [("sglang", _SGLANG_VERSION), ("trtllm", "1.3.0rc23")])
def test_backends_other_than_vllm_stay_refused_without_a_launch_description(backend, version):
    params = _sglang_params(tensor_parallel_size=4)
    with pytest.raises(ValueError, match="FPM V1 supports only the vllm backend"):
        render_backend_templates(params, backend, version=version, deployment_target="fpm")


def test_launch_description_is_refused_on_other_targets():
    with pytest.raises(ValueError, match="accepted for deployment_target 'fpm' only"):
        render_backend_templates(
            _sglang_params(tensor_parallel_size=4),
            "sglang",
            version=_SGLANG_VERSION,
            deployment_target="dynamo-j2",
            fpm_launch=_launch(),
        )


@pytest.mark.parametrize(
    ("backend", "version", "reason"),
    [
        pytest.param("vllm", "0.20.1", "a vLLM cell is rendered from the worker's argv", id="vllm"),
        pytest.param("trtllm", "1.3.0rc23", "takes its engine configuration from a YAML file", id="trtllm"),
    ],
)
def test_other_backends_take_no_launch_description(backend, version, reason):
    # A vLLM cell cannot enter the declared path, and TRT-LLM stays refused with its reason.
    with pytest.raises(ValueError, match=f"is for backend 'sglang', not for '{backend}': .*{reason}"):
        render_backend_templates(_params(), backend, version=version, deployment_target="fpm", fpm_launch=_launch())


def test_launch_must_be_a_launch_description():
    with pytest.raises(TypeError, match="FpmLaunchSpec"):
        _render(launch={"backend": "sglang"})


def _with_extra_cli_args(params: dict) -> None:
    params["params"]["agg"]["extra_cli_args"] = ["--benchmark-mode", "prefill"]


def _with_moe_sizes_left_out(params: dict) -> None:
    # The SGLang rule folds the width of a MoE model to moe_tp * moe_ep, so this worker gets one GPU.
    params["ModelConfig"]["is_moe"] = True
    params["params"]["agg"].update({"moe_tensor_parallel_size": 1, "moe_expert_parallel_size": 1})


def _with_two_nodes(params: dict) -> None:
    params["WorkerConfig"]["agg_gpus_per_worker"] = 16
    params["params"]["agg"].update({"tensor_parallel_size": 16, "gpus_per_worker": 16})


def _with_extra_env(name: str):
    def change(params: dict) -> None:
        params["K8sConfig"]["extra_env"].append({"name": name, "value": "1"})

    return change


def _with_other_engine_output_path(params: dict) -> None:
    for entry in params["K8sConfig"]["extra_env"]:
        if entry["name"] == FPM_ENGINE_BENCHMARK_OUTPUT_ENV:
            entry["value"] = "/results/other/benchmark.json"


def _with_two_replicas(params: dict) -> None:
    params["WorkerConfig"]["agg_workers"] = 2


def _with_router(params: dict) -> None:
    # The SGLang rule switches the router on for a model with a prefix cache.
    params["ModelConfig"]["prefix"] = 1


@pytest.mark.parametrize(
    ("change", "launch_fields", "message"),
    [
        pytest.param(_with_extra_cli_args, {}, "extra_cli_args is not accepted", id="extra-cli-args"),
        pytest.param(
            _with_moe_sizes_left_out, {}, r"tp\(4\) \* pp\(1\) \* dp\(1\) \* cp\(1\) != gpus\(1\)", id="layout"
        ),
        pytest.param(lambda params: None, {"layout": {"tp": 2}}, r"tp\(2\) .* != gpus\(4\)", id="layout-smaller"),
        pytest.param(_with_two_nodes, {"layout": {"tp": 16}}, "on one node only", id="worker-on-two-nodes"),
        pytest.param(
            lambda params: None,
            {"layout": {"tp": 4, "nodes": 2}, "discovery": "etcd"},
            "on one node only",
            id="layout-nodes",
        ),
        # Reserved for a declared cell: the two lifecycle names and the names every cell exports.
        *(
            pytest.param(_with_extra_env(name), {}, f"{name} is a reserved FPM contract variable", id=name)
            for name in ("FPM_DISCOVERY", "FPM_EXITS_WHEN_DONE", "FPM_NODE_RANK")
        ),
        pytest.param(_with_other_engine_output_path, {}, "must be the same path", id="engine-output-path"),
        pytest.param(_with_encode_worker, {}, "exactly one aggregated worker", id="second-worker"),
        pytest.param(_with_two_replicas, {}, "replicas=1", id="replicas"),
        pytest.param(_with_router, {}, "router or planner", id="router"),
    ],
)
def test_declared_path_refuses(change, launch_fields, message):
    params = _sglang_params(tensor_parallel_size=4)
    change(params)
    layout = _layout(**launch_fields.get("layout", {"tp": 4}))

    with pytest.raises(ValueError, match=message):
        _render(params, _launch(**{**launch_fields, "layout": layout}))
