# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the request and the launch of an SGLang self-benchmark cell. No SGLang, no GPU, no pod.

The request of a cell is made by ``selfbench_host.request_values`` and ``selfbench_host.build_request``, and
``SglangBackend.render`` makes the launch of the cell from it: the launcher's command with SGLang's arguments,
and what the gate and the host need. Every cell comes from a real collection plan of the backend ``sglang``:
one dense model on two GPUs, or one MoE model with the TEP or the DEP preset on one and two GPUs, or with the
pure TP and the TEP preset on two.

What is FAKE is named so: the models (configs typed in here, no checkpoint), the image name, and the limits of
an engine that the grids are built from. Nothing of the launcher runs in a pod here; what the tests show is the
request and the launch of a cell, that the launcher's own readers take the request file and the command, and
that the capability table accepts the request as the pod asks it.

The tests that read SGLang's source need a local checkout of SGLang for each release the launcher accepts.
``AISIM_SGLBENCH_SGLANG_SOURCES`` names a folder that holds them as ``v<version>``, the variable and the layout
of ``test_fpm_sglbench_preflight.py``; without it those tests are skipped.
"""

from __future__ import annotations

import argparse
import ast
import copy
import dataclasses
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import pytest
from collector.fpm_forward import config, planner, runner, selfbench_host, sglang_backend
from collector.fpm_forward.config import FPMCollectionOptions
from collector.fpm_forward.planner import BackendPolicy, FPMCell, FPMCollectionPlan, build_collection_plan
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import sglbench_rules as rules
from collector.fpm_forward.selfbench_api import REQUEST_FILENAME, Infrastructure, Launch
from collector.fpm_forward.selfbench_registry import selfbench_backend
from collector.fpm_forward.types import ParallelTopology

from aisim.fpm_contract import FPM_POWER_WINDOW_FLAG, FpmLaunchSpec, FpmLayout

from ._results_dir import redirect_results_dir
from .test_fpm_selfbench_contract import RUNTIME
from .test_fpm_selfbench_registry import _loaded_by

# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import selfbench_driver as core_driver
import sglbench_launcher as launcher

pytestmark = pytest.mark.unit

grid = rules.sglbench_grid
BACKEND = selfbench_backend("sglang")
RELEASE = "0.5.23"

SOURCES_ENV = "AISIM_SGLBENCH_SGLANG_SOURCES"

MODEL = "private-org/dense-model"
FAKE_MODEL_CONFIG = {
    "architectures": ["PrivateDenseForCausalLM"],
    "hidden_size": 3072,
    "intermediate_size": 8192,
    "num_hidden_layers": 32,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "vocab_size": 200064,
}
MOE_MODEL = "private-org/moe-model"
FAKE_MOE_MODEL_CONFIG = {
    "architectures": ["PrivateMoeForCausalLM"],
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_hidden_layers": 48,
    "num_attention_heads": 32,
    "num_key_value_heads": 4,
    "vocab_size": 151936,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 768,
}
FAKE_IMAGE = "example.invalid/sglang:test"
DEPLOYMENT = {"K8sConfig": {"k8s_image": FAKE_IMAGE}}

# The expected commands are typed as text; no token of them holds a blank, so ``split`` gives the token list.
LAUNCHER = "python3 /tmp/fpm-bench/sglbench_launcher.py"
# What stands between the launcher and SGLang's arguments: the request file of the cell and the separator.
REQUEST = "--request /tmp/fpm-bench/request.json --"
# What a cell of the dense plan below passes to SGLang's parser.
ENGINE = f"--model-path {MODEL} --served-model-name {MODEL} --tp-size 2 --kv-cache-dtype fp8_e4m3"
TOKEN_BUDGET = "--chunked-prefill-size 8192 --max-prefill-tokens 8192"
MOE_ENGINE = f"--model-path {MOE_MODEL} --served-model-name {MOE_MODEL} --tp-size {{sizes}} --kv-cache-dtype fp8_e4m3"
# The DEP cell of two GPUs. SGLang's --tp-size and --ep-size count the ranks of both data-parallel ranks, and
# --attn-dp-size makes the two ranks attention-DP ranks. SGLang divides the chunk size by the number of those
# ranks, so the cell writes twice the token budget for it and each rank gets the budget; the other token bound
# and the cap of the new-token axis stay the budget.
DEP_SIZES = "2 --ep-size 2 --attn-dp-size 2"
DEP_TOKEN_BUDGET = "--chunked-prefill-size 16384 --max-prefill-tokens 8192"

# Every flag the engine arguments of a cell can hold.
SGLANG_FLAGS = {
    "--model-path",
    "--served-model-name",
    "--tp-size",
    "--attn-dp-size",
    "--ep-size",
    "--kv-cache-dtype",
    "--mem-fraction-static",
    "--context-length",
    "--chunked-prefill-size",
    "--max-prefill-tokens",
    "--max-running-requests",
    "--disable-cuda-graph",
}
# The flag of a cell whose request asks for a power window, which runs without graphs.
POWER_FLAGS = {"--disable-cuda-graph"}
# What the launcher refuses when it is switched on or is not 1 (sglbench_launcher.py ``_RESOLVED_CHECKS``; the
# overlap schedule is refused from the recorder headers, sglbench_driver.py), with SGLang's aliases.
REFUSED_BY_THE_LAUNCHER = {
    "--disable-overlap-schedule",
    "--disable-radix-cache",
    "--enable-mixed-chunk",
    "--skip-tokenizer-init",
    "--dp-size",
    "--data-parallel-size",
    "--pp-size",
    "--pipeline-parallel-size",
}
# The other spellings of the attention-DP size, which a cell does not write: SGLang's alias of --attn-dp-size,
# and the deprecated switch that makes an attention-DP size of --dp-size.
OTHER_ATTENTION_DP_SPELLINGS = {"--attention-data-parallel-size", "--enable-dp-attention"}

# The caps of the generated grid that a request holds when nothing sets one: the defaults of the launcher's grid.
DEFAULT_CAPS = {
    "prefill_new_token_samples": 64,
    "prefill_cached_token_samples": 16,
    "prefill_batch_size_samples": 3,
    "decode_context_token_samples": 128,
    "decode_batch_size_samples": 128,
    "decode_max_batch_size": None,
}
# The caps of a cell of the default plans, by (smoke, phase). The prefill cell of a formal run gets the token
# budget as the cap of its new-token axis and the collector's cap of the cached axis; a smoke cell keeps the
# collector's own small caps.
CELL_CAPS = {
    (False, "prefill"): {**DEFAULT_CAPS, "prefill_new_token_samples": 8192, "prefill_cached_token_samples": 29},
    (False, "decode"): DEFAULT_CAPS,
    (True, "prefill"): {
        **DEFAULT_CAPS,
        "prefill_new_token_samples": 2,
        "prefill_cached_token_samples": 2,
        "prefill_batch_size_samples": 1,
    },
    (True, "decode"): {**DEFAULT_CAPS, "decode_context_token_samples": 2, "decode_batch_size_samples": 2},
}
# FAKE limits of one rank, typed in, under SGLang's names: more prefill graph sizes than the default cap of the
# new-token axis, so that a cap which does not reach the grid moves it.
ENGINE_LIMITS = {
    "page_size": 1,
    "max_req_input_len": 32762,
    "max_total_num_tokens": 400000,
    "max_running_requests": 256,
    "max_prefill_tokens": 8192,
    "chunked_prefill_size": 8192,
    "decode_graph_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256],
    "prefill_graph_sizes": list(range(64, 8193, 64)),
}
# The grid of those limits under the caps of ``CELL_CAPS``: its digest and the number of its points.
GRIDS = {
    (False, "prefill"): ("bc25d344458aef0db98f743aab94ad165c5a42e720b25798c219e52808359a68", 10907),
    (False, "decode"): ("186429235e3019bc97ae141bb18e7b3080916f3fa89d32736f049ecf6eda991a", 208),
    (True, "prefill"): ("2eb4d46f1b089d6c245151940e3b950ceb80496f3161690d204d3c64ac129cf5", 10),
    (True, "decode"): ("24b1d09f4186a0fffded67568bd145cc7d3072738c238a8b3d7924bf27edbd88", 4),
}

# A points file with one point for each phase.
POINTS = {
    "schema_version": 1,
    "prefill": [{"batch_size": 1, "total_prefill_tokens": 64, "total_kv_read_tokens": 0}],
    "decode": [{"batch_size": 1, "total_kv_read_tokens": 64}],
}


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


def _sglang_plan(
    tmp_path: Path, monkeypatch, model: str, config: dict, *, generator_overrides=None, **options
) -> FPMCollectionPlan:
    """An SGLang plan of a FAKE model on one node.

    The defaults are what an SGLang plan must give: the engine's own graph policy, and the release of the image
    with the label of its data. ``options`` are attributes of the parsed ``--fpm-*`` arguments.
    """
    monkeypatch.setattr(planner, "_git_revision", lambda: "test-revision")

    def unavailable(*_args, **_kwargs):
        raise RuntimeError("a unit test has no checkpoint")

    monkeypatch.setattr("collector.fpm_forward.memory_admission.KVCacheEstimator.from_request", unavailable)
    config_dir = tmp_path / f"model-config-{config['architectures'][0]}"
    config_dir.mkdir(exist_ok=True)
    (config_dir / "config.json").write_text(json.dumps(config))
    arguments = {
        # The backend is among the arguments, as on the command line: the power option is off by default for it.
        "backend": "sglang",
        "fpm_max_gpus": 2,
        "fpm_kv_cache_dtypes": ["fp8"],
        "fpm_prefill_cudagraph_policy": "runtime",
        **options,
    }
    return build_collection_plan(
        backend="sglang",
        model_path=model,
        model_architecture=config["architectures"][0],
        system="h200_sxm",
        selected_ops={"attention_context", "attention_generation"},
        has_model_cases=False,
        options=FPMCollectionOptions.from_args(argparse.Namespace(**arguments)),
        collector_config={"runtime_backend_version": RELEASE, "aic_database_version": RELEASE},
        model_config_path=str(config_dir),
        generator_overrides=generator_overrides,
    )


def _plan(tmp_path: Path, monkeypatch, **options) -> FPMCollectionPlan:
    """An SGLang plan of the FAKE dense model on two GPUs of one node: one prefill and one decode cell at TP 2."""
    plan = _sglang_plan(tmp_path, monkeypatch, MODEL, FAKE_MODEL_CONFIG, **{"fpm_gpu_counts": [2], **options})
    assert [(cell.workload_kind, cell.parallel_strategy, cell.topology.tp) for cell in plan.cells] == [
        ("prefill", "tp", 2),
        ("decode", "tp", 2),
    ]
    return plan


def _moe_plan(tmp_path: Path, monkeypatch, **options) -> FPMCollectionPlan:
    """An SGLang plan of the FAKE MoE model with the TEP preset: per phase a one-GPU cell and a TEP cell at TP 2."""
    presets = {"fpm_gpu_counts": [1, 2], "fpm_parallel_presets": ["tep"]}
    plan = _sglang_plan(tmp_path, monkeypatch, MOE_MODEL, FAKE_MOE_MODEL_CONFIG, **{**presets, **options})
    assert [
        (cell.workload_kind, cell.parallel_strategy, cell.topology.tp, cell.topology.moe_ep) for cell in plan.cells
    ] == [
        ("prefill", "single", 1, 1),
        ("prefill", "tep", 2, 2),
        ("decode", "single", 1, 1),
        ("decode", "tep", 2, 2),
    ]
    return plan


def _pure_tp_plan(tmp_path: Path, monkeypatch, **options) -> FPMCollectionPlan:
    """An SGLang plan of the FAKE MoE model on two GPUs with the pure TP and the TEP preset: both cells per phase."""
    presets = {"fpm_gpu_counts": [2], "fpm_parallel_presets": ["pure_tp", "tep"]}
    plan = _sglang_plan(tmp_path, monkeypatch, MOE_MODEL, FAKE_MOE_MODEL_CONFIG, **{**presets, **options})
    assert sorted({cell.parallel_strategy for cell in plan.cells}) == ["pure_tp", "tep"]
    return plan


def _dep_plan(tmp_path: Path, monkeypatch, **options) -> FPMCollectionPlan:
    """An SGLang plan of the FAKE MoE model with the DEP preset: per phase a one-GPU and a two-rank DEP cell."""
    presets = {"fpm_gpu_counts": [1, 2], "fpm_parallel_presets": ["dep"]}
    plan = _sglang_plan(tmp_path, monkeypatch, MOE_MODEL, FAKE_MOE_MODEL_CONFIG, **{**presets, **options})
    assert [
        (cell.workload_kind, cell.parallel_strategy, cell.topology.tp, cell.topology.dp, cell.topology.moe_ep)
        for cell in plan.cells
    ] == [
        ("prefill", "single", 1, 1, 1),
        ("prefill", "dep", 1, 2, 2),
        ("decode", "single", 1, 1, 1),
        ("decode", "dep", 1, 2, 2),
    ]
    return plan


def _cell(plan: FPMCollectionPlan, phase: str, strategy: str | None = None) -> FPMCell:
    """The cell of ``phase``; ``strategy`` picks one where the plan has several per phase."""
    return next(
        cell
        for cell in plan.cells
        if cell.workload_kind == phase and (strategy is None or cell.parallel_strategy == strategy)
    )


def _bare_environ() -> dict[str, str]:
    """The environment of a child that must not read this session's variables: ``PATH``, and what the dynamic
    loader reads. A Python built with a shared library (the one a CI runner installs) finds ``libpython``
    through ``LD_LIBRARY_PATH`` and does not start without it."""
    loader = {name: os.environ[name] for name in ("LD_LIBRARY_PATH",) if name in os.environ}
    return {"PATH": os.environ.get("PATH", ""), **loader}


def _policy(*extra_cli_args: str, **deployment) -> BackendPolicy:
    overrides: dict = {"params": {"agg": {"extra_cli_args": list(extra_cli_args)}}}
    if deployment:
        overrides["K8sConfig"] = deployment
    return BackendPolicy("custom", overrides, {})


def _with_environment(*entries: tuple[str, str]) -> dict:
    return {
        "K8sConfig": {"k8s_image": FAKE_IMAGE, "extra_env": [{"name": name, "value": value} for name, value in entries]}
    }


def _with_worker_environment(*entries: tuple[str, str]) -> dict:
    """Deployment inputs that name variables in the worker's pod spec, and none in ``K8sConfig.extra_env``."""
    overrides = _with_environment()
    overrides["K8sConfig"]["worker_extra_pod_spec"] = {
        "mainContainer": {"env": [{"name": name, "value": value} for name, value in entries]}
    }
    return overrides


def _vllm(*flags: str) -> list[str]:
    return ["python3", "-m", "dynamo.vllm", *flags]


def _refusal(text: str):
    return pytest.raises(ValueError, match=re.escape(f"SGLang self-benchmark cell refused: {text}"))


def _sizes(tp: int, dp: int = 1, moe_tp: int = 1, moe_ep: int = 1) -> dict[str, int]:
    """``target.layout`` of a cell on one node, without pipeline and context parallelism."""
    return {"tp": tp, "pp": 1, "dp": dp, "cp": 1, "moe_tp": moe_tp, "moe_ep": moe_ep, "nodes": 1}


def _infrastructure(layout: FpmLayout, executor: str = "kubernetes") -> Infrastructure:
    return Infrastructure(staging_dir=runner.REMOTE_WORKDIR, layout=layout, executor=executor)


def _request(plan, cell, overrides=None, *, smoke: bool = False, entries=None) -> dict:
    """The request document of the first attempt of ``cell``."""
    inputs = DEPLOYMENT if overrides is None else overrides
    values = selfbench_host.request_values(plan, cell, inputs, smoke=smoke, entries=entries)
    return selfbench_host.build_request(plan, cell, values, attempt_id="attempt-1")[0]


def _launch(document: dict, layout: FpmLayout | None = None) -> Launch:
    """The launch of a request. The Generator places the layout of the request unless ``layout`` is given."""
    placed = FpmLayout(**document["target"]["layout"]) if layout is None else layout
    return BACKEND.render(document, _infrastructure(placed))


def _changed(document: dict, field: str, value) -> dict:
    """A copy of ``document`` in which the field at the dotted path ``field`` holds ``value``."""
    changed = copy.deepcopy(document)
    *blocks, key = field.split(".")
    block = changed
    for name in blocks:
        block = block[name]
    block[key] = value
    return changed


def _with_ranks(document: dict, ranks: int) -> dict:
    """A copy of the request of a DEP cell with ``ranks`` data-parallel ranks of one GPU each.

    One rank is the one-GPU cell: no expert parallelism, and no input blocker in the environment, which the
    capability table demands of several ranks and refuses for one.
    """
    changed = copy.deepcopy(document)
    changed["target"]["layout"].update(tp=1, dp=ranks, moe_tp=1, moe_ep=ranks)
    changed["engine"]["environment"] = {rules.INPUT_BLOCKER_VARIABLE: "1"} if ranks > 1 else {}
    return changed


def _resolved_sizes(argv: list[str], expert_layers: bool) -> dict:
    """The sizes an engine started with ``argv`` resolves, under SGLang's names. FAKE: read off the words, with
    SGLang's default of 1 for a size that is not written."""

    def size(flag: str) -> int:
        return int(argv[argv.index(flag) + 1]) if flag in argv else 1

    moe = {"ep_size": size("--ep-size")} if expert_layers else None
    return {"tp_size": size("--tp-size"), "attn_dp_size": size("--attn-dp-size"), "moe": moe}


def _flags(argv) -> list[str]:
    return [word for word in argv if word.startswith("--")]


# ---------------------------------------------------------------------------------------------------------------
# The cells of a formal run
# ---------------------------------------------------------------------------------------------------------------

# The cells of the default plans: the plan, the strategy, SGLang's arguments without the token budget, the
# token budget of the prefill cell and the layout of the request.
REFERENCE_CELLS = {
    "tp": (_plan, "tp", ENGINE, TOKEN_BUDGET, _sizes(tp=2)),
    # One expert-parallel rank per tensor-parallel rank, written right after --tp-size.
    "tep": (_moe_plan, "tep", MOE_ENGINE.format(sizes="2 --ep-size 2"), TOKEN_BUDGET, _sizes(tp=2, moe_ep=2)),
    # The one-GPU cell of the same preset: no size is written after --tp-size, so SGLang's default of 1 applies.
    "single": (_moe_plan, "single", MOE_ENGINE.format(sizes="1"), TOKEN_BUDGET, _sizes(tp=1)),
    # The tensor-parallel size above 1 and no expert-parallel size after it: SGLang's default of one
    # expert-parallel rank applies and every rank holds a slice of every expert.
    "pure_tp": (_pure_tp_plan, "pure_tp", MOE_ENGINE.format(sizes="2"), TOKEN_BUDGET, _sizes(tp=2, moe_tp=2)),
    "dep": (_dep_plan, "dep", MOE_ENGINE.format(sizes=DEP_SIZES), DEP_TOKEN_BUDGET, _sizes(tp=1, dp=2, moe_ep=2)),
}


def _reference_request(plan, cell, *, model: str, layout: dict, expert_layers: bool) -> dict:
    """The request of a cell of a default plan, typed out: every field of a request with its value."""
    prefill = cell.workload_kind == "prefill"
    return {
        "schema": "aisim.selfbench.request",
        "schema_version": 1,
        "run": {
            "cell_id": cell.cell_id,
            "plan_sha256": plan.sha256,
            "attempt_id": "attempt-1",
            "output_path": "/results/benchmark.json",
            "time_budget_seconds": 10200,
            "stop_grace_seconds": 30,
            "label": f"{cell.cell_id}-node0",
        },
        "target": {
            "backend": "sglang",
            "backend_version": RELEASE,
            "model": {"path": model, "served_name": model, "revision": None, "has_expert_layers": expert_layers},
            "layout": layout,
        },
        "engine": {
            # The token budget of one rank, which the collector gives a prefill cell.
            "limits": {
                "max_num_batched_tokens": 8192 if prefill else None,
                "max_num_seqs": None,
                "context_length": None,
            },
            "memory_fraction": None,
            "kv_cache_dtype": "fp8",
            # A cell with attention-DP ranks declares SGLang's input blocker.
            "environment": {"SGLANG_ENABLE_COLOCATED_BATCH_GEN": "1"} if layout["dp"] > 1 else {},
            "prefix_cache": True,
            "graphs": {"policy": "engine", "decode_batch_sizes": None, "prefill_token_sizes": None},
            "options": {"sglang": {}},
        },
        "workload": {
            "phases": [cell.workload_kind],
            "points": {
                "source": "generated",
                "manifest": None,
                "sha256": None,
                "caps": CELL_CAPS[(False, cell.workload_kind)],
            },
            "imbalanced": False,
        },
        "content": {"source": "auto", "seed": "0", "dataset": None},
        "state": {"prefill_prefix": "auto", "decode_context": "auto"},
        "measurement": {
            "warmup_iterations": 5,
            "decode_repeats": None,
            "power_window_seconds": None,
            "gc_policy": "default",
            "clock": "host",
            "point_timeout_seconds": None,
            "on_point_failure": "stop",
            "agreement": {"tolerance": None, "max_repeats": 0},
        },
    }


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("name", list(REFERENCE_CELLS))
def test_reference_cell_request_and_launch(tmp_path, monkeypatch, name, phase):
    make_plan, strategy, engine, token_budget, layout = REFERENCE_CELLS[name]
    # The dense model, in which SGLang's rule finds no expert layers, or the MoE model.
    model, expert_layers = (MODEL, False) if make_plan is _plan else (MOE_MODEL, True)
    plan = make_plan(tmp_path, monkeypatch)
    cell = _cell(plan, phase, strategy)
    assert cell.topology == ParallelTopology(**{size: value for size, value in layout.items() if size != "nodes"})

    values = selfbench_host.request_values(plan, cell, DEPLOYMENT, smoke=False)
    document, text, digest = selfbench_host.build_request(plan, cell, values, attempt_id="attempt-1")
    launch = BACKEND.render(document, _infrastructure(FpmLayout(**layout)))

    assert document == _reference_request(plan, cell, model=model, layout=layout, expert_layers=expert_layers)
    # The reader of a request file takes the text, with the digest of its bytes. Every default is written into
    # the document: the reader adds only the three fields of the dataset record.
    read = contract.parse_request(text)
    assert (read["document"], read["sha256"]) == (document, digest)
    assert digest == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert read["request"] == _changed(document, "content.dataset", {"uri": None, "sha256": None, "cache_dir": None})
    # The capability table accepts the request, as the pod asks it before it builds the engine.
    assert contract.request_refusals(BACKEND.capabilities(RELEASE), document) == []
    assert (launch.request_text, launch.request_sha256) == (text, digest)

    argv = f"{engine} {token_budget}".split() if phase == "prefill" else engine.split()
    command = (*LAUNCHER.split(), *REQUEST.split(), *argv)
    assert launch.engine_argv == tuple(argv)
    assert set(_flags(argv)) <= SGLANG_FLAGS - POWER_FLAGS
    # The launcher's own reader of its command line takes the command and hands SGLang's parser the arguments.
    read = core_driver.read_command_line(list(command[2:]), launcher.USAGE)
    assert read == (f"/tmp/fpm-bench/{REQUEST_FILENAME}", argv)
    # The gate waits for the time budget of the request, the headroom and the last point with a full retry.
    wait = {"prefill": 16980, "decode": 15120}[phase]
    assert launch.spec == FpmLaunchSpec(
        backend="sglang",
        phase=phase,
        output_path="/results/benchmark.json",
        wait_timeout_seconds=wait,
        layout=FpmLayout(**layout),
        engine_command=command,
        exits_when_done=True,
        discovery="none",
        result_schema_versions=(4,),
    )
    assert launch.host_timeout_seconds == wait + 3600
    # The sizes an engine resolves from these arguments are the layout of the request, by the rule that holds a
    # result to it and by the one that writes ``engine.layout`` of a result.
    resolved = _resolved_sizes(argv, expert_layers)
    assert rules.layout_check(document["target"]["layout"], resolved, expert_layers)["verdict"] == contract.VERDICT_PASS
    in_neutral_terms = rules.neutral_layout(resolved, expert_layers)
    assert in_neutral_terms == {size: value for size, value in layout.items() if size != "nodes"}


def test_launch_names_the_files_of_the_cell_in_the_staging_folder(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    document = _request(plan, _cell(plan, "decode"))

    launch = _launch(document)

    # The staged files are the contract module, then the launcher's modules, then the request file of the cell.
    # The two patterns are written out here and not read from the backend, which would compare its constant
    # with itself.
    patterns = ("selfbench_*.py", "sglbench_*.py")
    runtime = [path.name for pattern in patterns for path in sorted(RUNTIME.glob(pattern))]
    assert launch.staged_files == (*runtime, REQUEST_FILENAME)
    assert "selfbench_contract.py" in runtime and REQUEST_FILENAME == "request.json"
    # The command and the preflight name three of them, by path in the staging folder.
    program, launcher_path, _flag, request_path = launch.spec.engine_command[:4]
    assert program == "python3"
    assert launcher_path == f"{runner.REMOTE_WORKDIR}/sglbench_launcher.py"
    assert request_path == f"{runner.REMOTE_WORKDIR}/{REQUEST_FILENAME}"
    assert launch.preflight_command == ("python3", f"{runner.REMOTE_WORKDIR}/sglbench_preflight.py")
    for path in (launcher_path, request_path, launch.preflight_command[1]):
        assert Path(path).name in launch.staged_files
    # The output path of the launch is the one of the request, and the launcher writes the dump of SGLang's
    # resolved arguments beside it, where the contract names it: the command names neither.
    assert launch.spec.output_path == document["run"]["output_path"] == "/results/benchmark.json"
    assert contract.resolved_arguments_path(launch.spec.output_path) == "/results/resolved-config-node0.json"
    assert not {"/results/benchmark.json", "/results/resolved-config-node0.json"} & set(launch.spec.engine_command)
    # A request with another output path gives a launch with that path, and the dump lies in its folder.
    elsewhere = _launch(_changed(document, "run.output_path", "/results/node-a/benchmark.json"))
    assert elsewhere.spec.output_path == "/results/node-a/benchmark.json"
    assert contract.resolved_arguments_path(elsewhere.spec.output_path) == "/results/node-a/resolved-config-node0.json"
    assert elsewhere.spec.engine_command == launch.spec.engine_command


@pytest.mark.parametrize(("phase", "calls"), [("prefill", 6), ("decode", 4)])
def test_gate_allows_the_last_point_to_finish_after_a_full_retry(tmp_path, monkeypatch, phase, calls):
    plan = _plan(tmp_path, monkeypatch)
    document = _request(plan, _cell(plan, phase))

    gate_deadline = _launch(document).spec.wait_timeout_seconds

    launcher_deadline = document["run"]["time_budget_seconds"]
    assert launcher_deadline == 10200
    # Start just before admission closes. Each call may wait for the engine and then the recorder.
    one_call = launcher.ENGINE_CALL_TIMEOUT_SECONDS + launcher.driver.RunSettings.log_wait_seconds
    final_point_end = launcher_deadline - 1 + calls * one_call
    assert final_point_end + launcher.FINAL_WAIT_SECONDS + 60 < gate_deadline
    # The two bounds of one call and the calls of the last point are the launcher's and the driver's.
    assert (one_call, calls) == (sglang_backend._STAGE_BUDGET_SECONDS, sglang_backend._FINAL_POINT_CALLS[phase])


def test_the_waits_follow_the_time_budget_of_the_request(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, fpm_time_budget=600)
    prefill, decode = (_request(plan, _cell(plan, phase)) for phase in ("prefill", "decode"))
    assert prefill["run"]["time_budget_seconds"] == decode["run"]["time_budget_seconds"] == 600

    # 600 s, 1,200 s of headroom and six or four calls of 930 s. The host never gives a cell less than four hours.
    assert _launch(prefill).spec.wait_timeout_seconds == 7380
    assert _launch(decode).spec.wait_timeout_seconds == 5520
    assert _launch(prefill).host_timeout_seconds == _launch(decode).host_timeout_seconds == 4 * 3600
    # The smallest budget is the one of the capability table, and the render has no floor of its own beside it.
    table = BACKEND.capabilities(RELEASE)
    assert contract.capability_refusal(table, "run.time_budget_seconds", 60) is None
    assert _launch(_changed(decode, "run.time_budget_seconds", 60)).spec.wait_timeout_seconds == 4980
    with pytest.raises(ValueError) as refused:
        _launch(_changed(decode, "run.time_budget_seconds", 59))
    assert str(refused.value) == contract.capability_refusal(table, "run.time_budget_seconds", 59)
    assert str(refused.value).startswith("run.time_budget_seconds = 59 is not supported: ")


# ---------------------------------------------------------------------------------------------------------------
# Other cells
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_smoke_cell_keeps_its_own_caps(tmp_path, monkeypatch, phase):
    plan = _plan(tmp_path, monkeypatch)

    document = _request(plan, _cell(plan, phase), smoke=True)

    assert document["workload"]["points"]["caps"] == CELL_CAPS[(True, phase)]
    # A smoke prefill cell has no token budget and no need of one: its cap of 2 is already there.
    assert document["engine"]["limits"] == {
        "max_num_batched_tokens": None,
        "max_num_seqs": None,
        "context_length": None,
    }
    assert _launch(document).engine_argv == tuple(ENGINE.split())


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("smoke", [False, True], ids=["formal", "smoke"])
@pytest.mark.parametrize("make_plan", [_plan, _dep_plan], ids=["tp", "dep"])
def test_the_caps_of_a_request_give_the_grid_of_the_collectors_caps(tmp_path, monkeypatch, make_plan, smoke, phase):
    plan = make_plan(tmp_path, monkeypatch)
    cell = _cell(plan, phase, "dep" if make_plan is _dep_plan else None)

    document = _request(plan, cell, smoke=smoke)

    caps = CELL_CAPS[(smoke, phase)]
    assert document["workload"]["points"]["caps"] == caps
    # The grid the pod plans from the request and the limits of a rank, and the launcher's grid under the same
    # caps: one grid, pinned by its digest.
    of_the_request = rules.grid(rules.grid_inputs(document, ENGINE_LIMITS))
    assert (of_the_request["digest"], of_the_request["expected_points"]) == GRIDS[(smoke, phase)]
    limits = grid.Limits.from_mapping(ENGINE_LIMITS)
    sample_caps = grid.SampleCaps(**{rules.CAP_FIELDS[name]: value for name, value in caps.items()})
    assert grid.build_grid(phase, limits, sample_caps).digest == of_the_request["digest"]
    if phase == "prefill" and not smoke:
        # Without the cap of the cell the launcher's default would cut the new-token axis of these limits.
        assert grid.build_grid(phase, limits).digest != of_the_request["digest"]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_points_file_cell_carries_the_text_the_runner_stages_and_gets_no_new_token_cap(tmp_path, monkeypatch, phase):
    points = tmp_path / "points.json"
    points.write_text(json.dumps(POINTS))
    plan = _plan(tmp_path, monkeypatch, fpm_benchmark_points_file=str(points))
    cell = _cell(plan, phase)

    document = _request(plan, cell)

    block = document["workload"]["points"]
    assert block["source"] == "manifest"
    # The request holds the bytes of the points file that the runner stages for the cell, and their digest.
    (staged,) = runner._stage_points_file(plan, tmp_path, cell=cell)
    assert staged.name == runner.POINTS_FILENAME
    assert block["manifest"].encode("utf-8") == staged.read_bytes()
    assert block["sha256"] == hashlib.sha256(staged.read_bytes()).hexdigest() == plan.options.benchmark_points_sha256
    assert json.loads(block["manifest"])[phase] == POINTS[phase]
    # A manifest replaces the generated grid, so no cap is taken from the token budget; the budget itself stays.
    expected_caps = {**DEFAULT_CAPS, "prefill_cached_token_samples": 29} if phase == "prefill" else DEFAULT_CAPS
    assert block["caps"] == expected_caps
    assert _launch(document).engine_argv == tuple(
        (f"{ENGINE} {TOKEN_BUDGET}" if phase == "prefill" else ENGINE).split()
    )
    assert contract.request_refusals(BACKEND.capabilities(RELEASE), document) == []
    # What the collector refuses for the cell is raised as it is.
    with pytest.raises(ValueError, match="--fpm-benchmark-points-file cannot be combined with --smoke"):
        selfbench_host.request_values(plan, cell, DEPLOYMENT, smoke=True)


def test_context_length_memory_fraction_and_request_cap(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, fpm_max_model_len=32768, fpm_gpu_memory_utilization=0.85, fpm_max_num_seqs=64)

    prefill, decode = (_request(plan, _cell(plan, phase)) for phase in ("prefill", "decode"))

    assert prefill["engine"]["limits"] == {"max_num_batched_tokens": 8192, "max_num_seqs": 64, "context_length": 32768}
    assert decode["engine"]["limits"] == {"max_num_batched_tokens": None, "max_num_seqs": 64, "context_length": 32768}
    assert prefill["engine"]["memory_fraction"] == decode["engine"]["memory_fraction"] == 0.85
    engine = ENGINE.replace("--kv-cache-dtype", "--mem-fraction-static 0.85 --kv-cache-dtype")
    limits = "--context-length 32768 {budget}--max-running-requests 64"
    assert _launch(prefill).engine_argv == tuple(f"{engine} {limits.format(budget=TOKEN_BUDGET + ' ')}".split())
    assert _launch(decode).engine_argv == tuple(f"{engine} {limits.format(budget='')}".split())


def test_decode_batch_bound_is_the_request_cap_of_the_decode_cell_alone(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, fpm_max_decode_batch_size=64)

    prefill, decode = (_request(plan, _cell(plan, phase)) for phase in ("prefill", "decode"))

    assert (prefill["engine"]["limits"]["max_num_seqs"], decode["engine"]["limits"]["max_num_seqs"]) == (None, 64)
    assert _launch(prefill).engine_argv == tuple(f"{ENGINE} {TOKEN_BUDGET}".split())
    assert _launch(decode).engine_argv == tuple(f"{ENGINE} --max-running-requests 64".split())


@pytest.mark.parametrize(
    ("make_plan", "strategy", "fraction", "written"),
    [(_plan, "tp", 0.85, "0.85"), (_moe_plan, "tep", 1, "1"), (_plan, "tp", 1.0, "1.0")],
    ids=["0.85", "1", "1.0"],
)
def test_memory_fraction_is_written_as_the_plan_gives_it(tmp_path, monkeypatch, make_plan, strategy, fraction, written):
    plan = make_plan(tmp_path, monkeypatch, fpm_gpu_memory_utilization=fraction)

    document = _request(plan, _cell(plan, "decode", strategy))

    held = document["engine"]["memory_fraction"]
    assert (held, type(held)) == (fraction, type(fraction))
    argv = list(_launch(document).engine_argv)
    # The share stands before the KV-cache dtype, behind the sizes.
    position = argv.index("--mem-fraction-static")
    assert argv[position + 1 : position + 3] == [written, "--kv-cache-dtype"]


@pytest.mark.parametrize(("cell_dtype", "sglang_dtype"), [("fp8", "fp8_e4m3"), ("bfloat16", "auto")])
def test_kv_cache_dtype_is_sent_as_the_generator_does_for_sglang(tmp_path, monkeypatch, cell_dtype, sglang_dtype):
    plan = _plan(tmp_path, monkeypatch)
    cell = dataclasses.replace(_cell(plan, "decode"), kv_cache_dtype=cell_dtype)

    document = _request(plan, cell)

    assert document["engine"]["kv_cache_dtype"] == cell_dtype
    argv = list(_launch(document).engine_argv)
    assert argv[argv.index("--kv-cache-dtype") + 1] == sglang_dtype


@pytest.mark.parametrize("label", ["auto", "nvfp4", "float16"])
def test_kv_cache_label_the_capability_table_refuses_is_refused_at_render(tmp_path, monkeypatch, label):
    plan = _plan(tmp_path, monkeypatch)
    # No plan holds such a cell: the planner refuses the label for the backend.
    cell = dataclasses.replace(_cell(plan, "decode"), kv_cache_dtype=label)
    document = _request(plan, cell)

    with pytest.raises(ValueError) as refused:
        _launch(document)

    of_the_table = contract.capability_refusal(BACKEND.capabilities(RELEASE), "engine.kv_cache_dtype", label)
    assert of_the_table is not None and str(refused.value) == of_the_table


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_dep_cell_holds_the_limits_of_one_rank_and_writes_them_for_the_engine(tmp_path, monkeypatch, phase):
    plan = _dep_plan(tmp_path, monkeypatch, fpm_max_num_seqs=48, fpm_max_num_batched_tokens=4096)

    document = _request(plan, _cell(plan, phase, "dep"))

    # The request holds the token budget and the request cap of one data-parallel rank, as the plan gives them.
    assert document["engine"]["limits"] == {"max_num_batched_tokens": 4096, "max_num_seqs": 48, "context_length": None}
    if phase == "prefill":
        assert document["workload"]["points"]["caps"]["prefill_new_token_samples"] == 4096
    # SGLang halves the chunk size and the request cap for a rank, so twice each is written. SGLang does not
    # divide the other token bound.
    limits = "--chunked-prefill-size 8192 --max-prefill-tokens 4096 --max-running-requests 96"
    assert _launch(document).engine_argv == tuple(f"{MOE_ENGINE.format(sizes=DEP_SIZES)} {limits}".split())


@pytest.mark.parametrize("ranks", [1, 2, 4, 16])
def test_each_rank_of_a_dep_cell_gets_the_whole_token_budget_and_request_cap(tmp_path, monkeypatch, ranks):
    plan = _dep_plan(tmp_path, monkeypatch, fpm_max_num_seqs=64)
    document = _with_ranks(_request(plan, _cell(plan, "prefill", "dep")), ranks)
    assert document["engine"]["limits"] == {"max_num_batched_tokens": 8192, "max_num_seqs": 64, "context_length": None}

    argv = list(_launch(document).engine_argv)

    # What SGLang gives one rank is the written number divided by the attention-DP size, rounded down
    # (``test_sglang_divides_the_chunk_size_and_the_request_cap_of_a_rank_at_each_tested_release``). For the
    # request cap that is what the rank asks for: SGLang lowers it to half the tokens of the rank's KV pool
    # when that is smaller.
    assert argv[argv.index("--chunked-prefill-size") + 1] == str(8192 * ranks)
    assert argv[argv.index("--max-running-requests") + 1] == str(64 * ranks)
    # SGLang does not divide the new tokens of one prefill batch.
    assert argv[argv.index("--max-prefill-tokens") + 1] == "8192"
    # SGLang's --tp-size counts the ranks of every attention-DP rank. With one rank the arguments are those of
    # a cell without data-parallel ranks.
    assert argv[argv.index("--tp-size") + 1] == str(ranks)
    assert ("--attn-dp-size" in argv) is ("--ep-size" in argv) is (ranks > 1)
    if ranks > 1:
        assert argv[argv.index("--attn-dp-size") + 1] == argv[argv.index("--ep-size") + 1] == str(ranks)


# ---------------------------------------------------------------------------------------------------------------
# The collector's argument list of a cell
# ---------------------------------------------------------------------------------------------------------------

# What every list gives a request: the phase of the cell and where its points come from.
PREFILL = {"workload.phases": ["prefill"], "workload.points.source": "generated"}
DECODE = {"workload.phases": ["decode"], "workload.points.source": "generated"}
NEW_TOKEN_CAP = "workload.points.caps.prefill_new_token_samples"
TOKEN_BUDGET_FIELD = "engine.limits.max_num_batched_tokens"


def test_the_table_of_the_collectors_flags_is_closed_over_eighteen_flags():
    table = sglang_backend._COLLECTOR_FLAGS

    to_a_field = {flag: row.field for flag, row in table.items() if row.field is not None}
    assert to_a_field == {
        "--benchmark-mode": "workload.phases",
        "--benchmark-warmup-iterations": "measurement.warmup_iterations",
        "--max-model-len": "engine.limits.context_length",
        "--benchmark-points-file": "workload.points.source",
        "--enforce-eager": "engine.graphs.policy",
        "--prefill-max-new-token-samples": NEW_TOKEN_CAP,
        "--prefill-max-kv-read-token-samples": "workload.points.caps.prefill_cached_token_samples",
        "--prefix-max-batch-size-samples": "workload.points.caps.prefill_batch_size_samples",
        "--decode-max-kv-read-token-samples": "workload.points.caps.decode_context_token_samples",
        "--decode-max-batch-size-samples": "workload.points.caps.decode_batch_size_samples",
        "--max-num-batched-tokens": TOKEN_BUDGET_FIELD,
        "--max-num-seqs": "engine.limits.max_num_seqs",
    }
    assert set(to_a_field.values()) <= set(contract.REQUEST_FIELDS)
    # One switch gives the request a word: a plan without graphs.
    with_a_word = {flag: row.constant for flag, row in table.items() if row.field is not None and not row.takes_value}
    assert with_a_word == {"--enforce-eager": "disabled"}
    # The power window of a cell is no flag of the table: the host takes it out of the list before the
    # backend reads it.
    assert FPM_POWER_WINDOW_FLAG not in table
    # The flags that give a request nothing: the collector's deadline, whose value is held, and what starts
    # vLLM's workers, logs its requests and switches its scheduling and its prefix cache.
    with_a_value = {flag for flag, row in table.items() if row.field is None and row.takes_value}
    assert with_a_value == {"--benchmark-timeout", "--distributed-executor-backend", "--distributed-timeout-seconds"}
    switches = {flag for flag, row in table.items() if row.field is None and not row.takes_value}
    assert switches == {"--no-enable-log-requests", "--no-async-scheduling", "--no-enable-prefix-caching"}
    assert len(table) == len(to_a_field) + len(with_a_value) + len(switches) == 18
    # Only the deadline is checked without a field.
    assert [flag for flag in with_a_value if table[flag].value is not None] == ["--benchmark-timeout"]


def test_every_row_of_the_table_in_one_list():
    values = {
        "--benchmark-mode": "decode",
        "--benchmark-timeout": str(runner.DEFAULT_BENCHMARK_TIMEOUT_SECONDS),
        "--max-model-len": "4096",
        "--max-num-batched-tokens": "2048",
        "--benchmark-points-file": "/tmp/fpm-bench/benchmark-points.json",
    }
    tokens = []
    for flag, row in sglang_backend._COLLECTOR_FLAGS.items():
        tokens.extend([flag, values.get(flag, "7")] if row.takes_value else [flag])

    assert BACKEND.read_collector_flags(tokens) == {
        "workload.phases": ["decode"],
        "measurement.warmup_iterations": 7,
        "engine.limits.context_length": 4096,
        # The list holds a points file, so the points of the cell are those of the file.
        "workload.points.source": "manifest",
        # The list holds the switch of a plan without graphs.
        "engine.graphs.policy": "disabled",
        NEW_TOKEN_CAP: 7,
        "workload.points.caps.prefill_cached_token_samples": 7,
        "workload.points.caps.prefill_batch_size_samples": 7,
        "workload.points.caps.decode_context_token_samples": 7,
        "workload.points.caps.decode_batch_size_samples": 7,
        TOKEN_BUDGET_FIELD: 2048,
        "engine.limits.max_num_seqs": 7,
    }


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        # A value may follow its flag after ``=``. The collector's own deadline gives the request nothing.
        ("--benchmark-mode=decode --benchmark-timeout=10800", DECODE),
        # vLLM's auto-fit of the context: the request holds no context length.
        ("--benchmark-mode decode --max-model-len -1", {**DECODE, "engine.limits.context_length": None}),
        ("--benchmark-mode decode --max-model-len=4096", {**DECODE, "engine.limits.context_length": 4096}),
        ("--benchmark-mode decode --benchmark-warmup-iterations 0", {**DECODE, "measurement.warmup_iterations": 0}),
        # The token budget of a prefill cell is the cap of its new-token axis, and a cap is at least 2
        # (sglbench_grid.py ``SampleCaps``).
        (
            "--benchmark-mode prefill --max-num-batched-tokens 4096",
            {**PREFILL, TOKEN_BUDGET_FIELD: 4096, NEW_TOKEN_CAP: 4096},
        ),
        ("--benchmark-mode prefill --max-num-batched-tokens 1", {**PREFILL, TOKEN_BUDGET_FIELD: 1, NEW_TOKEN_CAP: 2}),
        # A cap that is already there stays, and then no token budget is needed.
        ("--benchmark-mode prefill --prefill-max-new-token-samples 7", {**PREFILL, NEW_TOKEN_CAP: 7}),
        (
            "--max-num-batched-tokens 4096 --prefill-max-new-token-samples 7 --benchmark-mode prefill",
            {**PREFILL, TOKEN_BUDGET_FIELD: 4096, NEW_TOKEN_CAP: 7},
        ),
        # The points of a file replace the generated grid: no cap is taken from the token budget, and a prefill
        # cell needs none.
        (
            "--benchmark-mode prefill --benchmark-points-file=/tmp/fpm-bench/benchmark-points.json"
            " --max-num-batched-tokens 4096",
            {**PREFILL, "workload.points.source": "manifest", TOKEN_BUDGET_FIELD: 4096},
        ),
        (
            "--benchmark-mode prefill --benchmark-points-file /tmp/fpm-bench/benchmark-points.json",
            {**PREFILL, "workload.points.source": "manifest"},
        ),
        # A decode cell takes no cap from a token budget.
        (
            "--benchmark-mode decode --max-num-batched-tokens 4096 --max-num-seqs 48",
            {**DECODE, TOKEN_BUDGET_FIELD: 4096, "engine.limits.max_num_seqs": 48},
        ),
        # What starts vLLM's workers, logs its requests and switches its scheduling and its prefix cache.
        (
            "--distributed-executor-backend mp --distributed-timeout-seconds 600 --no-enable-log-requests"
            " --no-async-scheduling --no-enable-prefix-caching --benchmark-mode decode",
            DECODE,
        ),
    ],
)
def test_reading_of_single_flags(flags, expected):
    assert BACKEND.read_collector_flags(flags.split()) == expected


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ("--benchmark-mode agg", "--benchmark-mode agg: a cell measures prefill or decode"),
        ("--max-num-seqs 8", "the command has no --benchmark-mode"),
        (
            "--benchmark-mode prefill",
            "a prefill cell without --prefill-max-new-token-samples needs --max-num-batched-tokens, which bounds its "
            "new-token axis",
        ),
        ("--benchmark-mode decode --max-num-seqs 8 --max-num-seqs=16", "--max-num-seqs is given twice"),
        ("--benchmark-mode", "--benchmark-mode has no value"),
        ("--max-num-seqs --benchmark-mode decode", "--max-num-seqs has no value"),
        ("--no-async-scheduling=true", "--no-async-scheduling takes no value, got 'true'"),
        ("--max-model-len 0", "--max-model-len 0: a positive integer is required"),
        ("--max-model-len -2", "--max-model-len -2: a positive integer is required"),
        ("--max-num-batched-tokens 0", "--max-num-batched-tokens 0: a positive integer is required"),
        ("--prefill-max-new-token-samples 1.5", "--prefill-max-new-token-samples 1.5: a positive integer is required"),
        (
            "--benchmark-warmup-iterations -1",
            "--benchmark-warmup-iterations -1: a whole number of at least 0 is required",
        ),
        # The deadline of Dynamo's vLLM benchmark: a text that is no number, and a number that is not the
        # collector's own, which a backend policy put into the list.
        ("--benchmark-timeout soon", "--benchmark-timeout soon: a positive integer is required"),
        ("--benchmark-timeout 7200", "the vLLM flag --benchmark-timeout has no SGLang translation"),
        # What the runner adds for a vLLM cell with memory or execution observation, or with a runtime probe.
        ("--worker-cls fpm_memory_worker.FpmExecutionWorker", "the vLLM flag --worker-cls has no SGLang translation"),
        # An explicit capture list: the launcher has nothing to answer it with. The switch of a plan without
        # graphs takes no value.
        ("--compilation-config {}", "the vLLM flag --compilation-config has no SGLang translation"),
        ("--enforce-eager=1", "--enforce-eager takes no value, got '1'"),
        # The power window is no flag a backend reads: a list that still holds it is refused by its name.
        (f"{FPM_POWER_WINDOW_FLAG} 2.0", f"the vLLM flag {FPM_POWER_WINDOW_FLAG} has no SGLang translation"),
        # The MoE flags of a vLLM cell.
        ("--kernel-config {}", "the vLLM flag --kernel-config has no SGLang translation"),
        ("--enable-eplb", "the vLLM flag --enable-eplb has no SGLang translation"),
        # What the runner adds for a model of the architecture GlmMoeDsaForCausalLM: its cells are refused.
        ("--trust-remote-code", "the vLLM flag --trust-remote-code has no SGLang translation"),
        ("--reasoning-parser=glm45", "the vLLM flag --reasoning-parser has no SGLang translation"),
        # The list never holds what the Generator writes for a vLLM cell from its own parameters; a policy that
        # adds such a flag is refused like any flag without a row.
        ("--tensor-parallel-size 2", "the vLLM flag --tensor-parallel-size has no SGLang translation"),
        ("--kv-cache-dtype fp8", "the vLLM flag --kv-cache-dtype has no SGLang translation"),
        ("--gpu-memory-utilization 0.9", "the vLLM flag --gpu-memory-utilization has no SGLang translation"),
    ],
)
def test_collector_flag_refusals(flags, message):
    with _refusal(message):
        BACKEND.read_collector_flags(flags.split())


def test_unknown_flag_of_a_backend_policy_refuses_the_request_of_the_cell(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = dataclasses.replace(_cell(plan, "prefill"), backend_policy=_policy("--enable-something"))

    with _refusal("the vLLM flag --enable-something has no SGLang translation"):
        selfbench_host.request_values(plan, cell, DEPLOYMENT, smoke=False)


def test_the_cap_taken_from_the_token_budget_is_at_least_the_floor_of_the_grid_and_of_the_table():
    floor = sglang_backend._MIN_SAMPLE_CAP
    assert floor == 2
    with pytest.raises(ValueError, match="prefill_max_new_token_samples"):
        grid.SampleCaps(prefill_max_new_token_samples=floor - 1)
    table = BACKEND.capabilities(RELEASE)
    assert contract.capability_refusal(table, NEW_TOKEN_CAP, floor) is None
    assert contract.capability_refusal(table, NEW_TOKEN_CAP, floor - 1) is not None


@pytest.mark.parametrize("ranks", [1, 2])
@pytest.mark.parametrize(
    ("graph_sizes", "low_end"),
    [
        # The longest axis there can be: a graph for every token count up to the budget. One token has a graph
        # of its own, so no batch runs without one and the low end is the 1 that is a graph size.
        (tuple(range(1, 513)), [1]),
        # Graph sizes above the budget add nothing below it. The smallest size, 256, is at most twice the tokens
        # of a batch from 128 tokens on.
        ((256, 1024, 4096), [1, 127, 128]),
    ],
)
def test_token_budget_as_the_cap_never_cuts_the_new_token_axis(tmp_path, monkeypatch, ranks, graph_sizes, low_end):
    budget = 512
    of_the_list = BACKEND.read_collector_flags(["--benchmark-mode", "prefill", "--max-num-batched-tokens", str(budget)])
    cap = of_the_list[NEW_TOKEN_CAP]
    plan = _dep_plan(tmp_path, monkeypatch)
    document = _with_ranks(_request(plan, _cell(plan, "prefill", "dep")), ranks)
    document = _changed(_changed(document, TOKEN_BUDGET_FIELD, budget), NEW_TOKEN_CAP, cap)
    argv = list(_launch(document).engine_argv)
    # What an engine started with the cell's two token flags reports, with FAKE sizes for the rest. Under DP
    # attention a scheduler reports the written chunk size divided by the number of ranks.
    limits = grid.Limits(
        page_size=1,
        max_req_input_len=131072,
        max_total_num_tokens=1048576,
        max_running_requests=64,
        max_prefill_tokens=int(argv[argv.index("--max-prefill-tokens") + 1]),
        chunked_prefill_size=int(argv[argv.index("--chunked-prefill-size") + 1]) // ranks,
        prefill_graph_sizes=graph_sizes,
    )

    axis = grid.prefill_new_token_axis(limits, grid.SampleCaps(prefill_max_new_token_samples=cap))

    n_limit = grid.largest_prefill_new_tokens(limits)
    uncut = grid.core_grid.graph_axis(graph_sizes, n_limit)
    # The cap of the cell cuts nothing: the axis is the whole graph axis with the low end, which is put on the
    # axis after the cut and does not count against the cap.
    assert axis == sorted({*uncut, *low_end})
    assert len(uncut) <= budget == cap
    if len(uncut) > grid.SampleCaps().prefill_max_new_token_samples:
        # Without the cap of the cell the launcher's default would cut this axis.
        assert len(grid.prefill_new_token_axis(limits, grid.SampleCaps())) < len(axis)


# ---------------------------------------------------------------------------------------------------------------
# The engine arguments and SGLang's own flags
# ---------------------------------------------------------------------------------------------------------------


def test_engine_arguments_hold_flags_of_sglang_only(tmp_path, monkeypatch):
    # A cell that writes every word a cell can write: a DEP cell with a memory share, a context length and a
    # request cap.
    plan = _dep_plan(
        tmp_path, monkeypatch, fpm_gpu_memory_utilization=0.9, fpm_max_model_len=16384, fpm_max_num_seqs=48
    )

    launch = _launch(_request(plan, _cell(plan, "prefill", "dep")))

    sizes = f"{DEP_SIZES} --mem-fraction-static 0.9"
    limits = f"--context-length 16384 {DEP_TOKEN_BUDGET} --max-running-requests 96"
    assert launch.engine_argv == tuple(f"{MOE_ENGINE.format(sizes=sizes)} {limits}".split())
    # Every flag of a cell, each once, and none of the launcher's: in front of the separator stand the request
    # flag and the request file, and nothing else.
    flags = _flags(launch.engine_argv)
    written = set(flags)
    assert written == SGLANG_FLAGS - POWER_FLAGS and len(flags) == len(written)
    assert launch.spec.engine_command[2:5] == (launcher.REQUEST_FLAG, "/tmp/fpm-bench/request.json", "--")
    assert (sglang_backend._REQUEST_FLAG, sglang_backend._ARGUMENT_SEPARATOR) == (
        launcher.REQUEST_FLAG,
        launcher.ARGUMENT_SEPARATOR,
    )
    assert launcher.USAGE == "usage: sglbench_launcher.py --request <request file> -- <SGLang arguments>"
    # Nothing the launcher refuses is among them, and no other spelling of the attention-DP size.
    assert written.isdisjoint(REFUSED_BY_THE_LAUNCHER)
    assert written.isdisjoint(OTHER_ATTENTION_DP_SPELLINGS)
    # The launcher adds the streaming flag itself, after it has recorded the arguments it was given.
    assert launcher.STREAMING_FLAG not in written


def _sglang_field_files(version: str) -> list[Path]:
    """The field files of one SGLang release in a local checkout. Skips the test when the variable is unset."""
    base = os.environ.get(SOURCES_ENV)
    if not base:
        pytest.skip(f"{SOURCES_ENV} is not set; it names a folder with one SGLang checkout per tested release")
    files = sorted((Path(base) / f"v{version}" / "python/sglang/srt/arg_groups/fields").glob("*.py"))
    # A variable that is set and wrong is a mistake to show, not a reason to skip.
    assert files, f"{SOURCES_ENV} holds no checkout of SGLang {version}"
    return files


def _declared_arguments(files: list[Path]) -> dict[str, ast.Call | None]:
    """Every flag the field files declare, with the ``Arg(...)`` call of its field when it has one.

    A field ``name: A[type, "help"]`` or ``name: A[type, Arg(...)]`` is the flag ``--name`` with dashes, or the
    ``cli_name`` of its ``Arg``, plus its ``aliases``; a field with ``no_cli=True`` is none
    (srt/arg_groups/arg_utils.py ``add_cli_args_from_dataclass``).
    """
    declared: dict[str, ast.Call | None] = {}
    for path in files:
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
                continue
            annotation = node.annotation
            if not isinstance(annotation, ast.Subscript) or not isinstance(annotation.slice, ast.Tuple):
                continue
            # The first metadata entry that is an ``Arg`` or a help text counts; other calls are skipped.
            metadata = next(
                (
                    entry
                    for entry in annotation.slice.elts[1:]
                    if not isinstance(entry, ast.Call) or getattr(entry.func, "id", None) == "Arg"
                ),
                None,
            )
            if metadata is None:
                continue
            arg = metadata if isinstance(metadata, ast.Call) else None
            keywords = {keyword.arg: keyword.value for keyword in arg.keywords} if arg is not None else {}
            if "no_cli" in keywords and ast.literal_eval(keywords["no_cli"]):
                continue
            names = [ast.literal_eval(keywords["cli_name"])] if "cli_name" in keywords else []
            names = names or ["--" + node.target.id.replace("_", "-")]
            names.extend(ast.literal_eval(keywords["aliases"]) if "aliases" in keywords else [])
            for name in names:
                declared[name] = arg
    return declared


@pytest.mark.parametrize("version", rules.TESTED_RELEASES)
def test_sglang_flags_are_declared_at_each_tested_release(version):
    files = _sglang_field_files(version)
    declared = _declared_arguments(files)

    assert sorted(SGLANG_FLAGS - POWER_FLAGS - set(declared)) == []
    # The flag of a run without graphs is no field of the field files: the parser registers it by name
    # (srt/server_args.py), and its field has no flag of its own.
    assert "--disable-cuda-graph" not in declared
    parser = ast.parse((files[0].parents[2] / "server_args.py").read_text())
    registered = {
        node.args[0].value
        for node in ast.walk(parser)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "add_argument"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    }
    assert sorted(POWER_FLAGS - registered) == []
    # What the launcher refuses is a real flag of that release, so leaving it out is a choice and no accident.
    assert sorted(REFUSED_BY_THE_LAUNCHER - set(declared)) == []


@pytest.mark.parametrize("version", rules.TESTED_RELEASES)
def test_sglang_divides_the_chunk_size_and_the_request_cap_of_a_rank_at_each_tested_release(version):
    # What the note on the limits of one rank in ``SglangBackend.render`` says SGLang does with the two numbers
    # of a DEP cell, which is why the cell writes them multiplied by the attention-DP size.
    srt = _sglang_field_files(version)[0].parents[2]
    hook = ast.parse((srt / "arg_groups" / "parallel_hook.py").read_text())
    (data_parallelism,) = [
        node for node in ast.walk(hook) if isinstance(node, ast.FunctionDef) and node.name == "handle_data_parallelism"
    ]
    source = ast.unparse(data_parallelism)
    assert "chunked_prefill_size=cfg.chunked_prefill_size // cfg.attn_dp_size" in source
    assert "assert cfg.tp_size % cfg.attn_dp_size == 0" in source
    # The new tokens of one prefill batch are not divided there.
    assert "max_prefill_tokens" not in source

    configurator = ast.parse((srt / "mem_cache" / "kv_cache_configurator.py").read_text())
    (per_rank_requests,) = [
        node
        for node in ast.walk(configurator)
        if isinstance(node, ast.FunctionDef) and node.name == "resolve_max_num_reqs"
    ]
    division = "max_num_reqs // self.attn_dp_size"
    assert division in ast.unparse(per_rank_requests)
    # Only the later release keeps at least one request for a rank.
    assert (f"max(1, {division})" in ast.unparse(per_rank_requests)) is (version == "0.5.23")


@pytest.mark.parametrize("version", rules.TESTED_RELEASES)
def test_kv_cache_dtypes_are_sglangs_choices_at_each_tested_release(version):
    kv_cache_dtype = _declared_arguments(_sglang_field_files(version))["--kv-cache-dtype"]

    choices = {keyword.arg: keyword.value for keyword in kv_cache_dtype.keywords}["choices"]
    assert tuple(ast.literal_eval(choices)) == rules.KV_ARGUMENT_CHOICES
    assert set(rules.KV_ARGUMENTS.values()) <= set(rules.KV_ARGUMENT_CHOICES)


# ---------------------------------------------------------------------------------------------------------------
# What the render refuses
# ---------------------------------------------------------------------------------------------------------------


def test_render_refuses_a_request_of_both_phases(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    document = _changed(_request(plan, _cell(plan, "prefill")), "workload.phases", ["prefill", "decode"])
    assert contract.request_refusals(BACKEND.capabilities(RELEASE), document) == []

    with _refusal("workload.phases prefill and decode: a cell measures prefill or decode"):
        _launch(document)


def test_render_refuses_a_layout_that_is_no_cell_of_the_launcher(tmp_path, monkeypatch):
    dep = _dep_plan(tmp_path, monkeypatch)
    replicas = _changed(_request(dep, _cell(dep, "decode", "dep")), "target.layout.moe_ep", 1)
    tep = _moe_plan(tmp_path, monkeypatch)
    between = _request(tep, _cell(tep, "decode", "tep"))
    between["target"]["layout"].update(tp=4, moe_tp=2, moe_ep=2)
    for document in (replicas, between):
        assert contract.request_refusals(BACKEND.capabilities(RELEASE), document) == []

    # Data-parallel ranks without expert parallelism are whole replicas of the model.
    with _refusal(
        "target.layout.dp 2 with target.layout.moe_ep 1: the launcher runs data-parallel ranks only as DP attention "
        "with one expert-parallel rank on each"
    ):
        _launch(replicas)
    # The experts are spread over every rank of the engine or over none.
    with _refusal(
        "target.layout.moe_ep 2: the expert-parallel size of a cell is 1 or the number of its ranks, 4 (tp 4 times "
        "dp 1)"
    ):
        _launch(between)


def test_render_wants_the_layout_the_generator_places_to_be_the_one_of_the_request(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    document = _request(plan, _cell(plan, "decode"))

    with pytest.raises(ValueError) as refused:
        _launch(document, FpmLayout(**_sizes(tp=4)))

    assert str(refused.value) == (
        f"the layout of the infrastructure, {_sizes(tp=4)}, is not target.layout of the request, {_sizes(tp=2)}"
    )


@pytest.mark.parametrize(
    ("field", "value", "start"),
    [
        ("engine.graphs.policy", "disabled", "SGLang FPM eager collection is supported only with "),
        ("measurement.power_window_seconds", 2.0, "SGLang FPM power requires --fpm-enforce-eager and an explicit "),
        ("engine.graphs.policy", "explicit", "SGLang FPM collection requires --fpm-prefill-cudagraph-policy runtime: "),
        (
            "workload.points.caps.prefill_new_token_samples",
            1,
            "sample caps: prefill_max_new_token_samples must be >= 2",
        ),
        ("target.layout.nodes", 2, "more than one node is not supported (nnodes=2)"),
        ("target.layout.pp", 2, "pipeline parallelism is not supported (pp_size=2)"),
        ("engine.environment", {rules.INPUT_BLOCKER_VARIABLE: "1"}, f"{rules.INPUT_BLOCKER_VARIABLE} must be unset"),
    ],
    ids=[
        "no-graphs",
        "power-with-graphs",
        "explicit-graphs",
        "cap-below-the-floor",
        "two-nodes",
        "pipeline",
        "blocker-with-one-rank",
    ],
)
def test_render_refuses_what_the_capability_table_refuses_with_the_text_of_the_table(
    tmp_path, monkeypatch, field, value, start
):
    plan = _plan(tmp_path, monkeypatch)
    document = _changed(_request(plan, _cell(plan, "prefill")), field, value)

    with pytest.raises(ValueError) as refused:
        _launch(document)

    # The text is the first refusal of the table, which is what the pod ends such a request with.
    (first, *_others) = contract.request_refusals(BACKEND.capabilities(RELEASE), document)
    assert str(refused.value) == first["message"]
    # A request with a power window is refused for the first field that is not what a window is measured for.
    assert first["field"] == ("engine.graphs.policy" if field.startswith("measurement.power") else field)
    assert first["message"].startswith(start)


# ---------------------------------------------------------------------------------------------------------------
# The deployment inputs of a cell
# ---------------------------------------------------------------------------------------------------------------


def test_missing_image_on_kubernetes_is_refused(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")

    with _refusal(
        "K8sConfig.k8s_image must name the SGLang image; the Generator's default is a runtime image of Dynamo"
    ):
        BACKEND.check_deployment(plan, cell, {})

    assert BACKEND.check_deployment(plan, cell, DEPLOYMENT) is None


def test_slurm_cell_needs_no_kubernetes_image(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, fpm_executor="slurm", fpm_slurm_container_image=FAKE_IMAGE)
    cell = _cell(plan, "decode")

    assert BACKEND.check_deployment(plan, cell, {}) is None

    # The command of a cell is the same on both executors.
    layout = FpmLayout(**_sizes(tp=2))
    launch = BACKEND.render(_request(plan, cell, {}), _infrastructure(layout, "slurm"))
    assert launch.spec.engine_command == (*LAUNCHER.split(), *REQUEST.split(), *ENGINE.split())


def test_image_of_the_backend_policy_counts(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    cell = dataclasses.replace(_cell(plan, "decode"), backend_policy=BackendPolicy("custom", DEPLOYMENT, {}))

    assert BACKEND.check_deployment(plan, cell, {}) is None


def test_model_in_a_volume_is_loaded_from_its_path_and_served_under_the_name_of_the_plan(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    volume = {"k8s_image": FAKE_IMAGE, "k8s_pvc_mount_path": "/models", "k8s_model_path_in_pvc": "private/dense"}

    document = _request(plan, _cell(plan, "decode"), {"K8sConfig": volume})

    model = document["target"]["model"]
    assert (model["path"], model["served_name"]) == ("/models/private/dense", MODEL)
    assert _launch(document).engine_argv == tuple(ENGINE.replace(MODEL, "/models/private/dense", 1).split())


def test_request_values_need_no_private_value_of_the_deployment_inputs(tmp_path, monkeypatch):
    private = _with_environment(("PRIVATE_TOKEN", "a-private-value"))
    plan = _plan(tmp_path, monkeypatch)
    cell = _cell(plan, "prefill")
    handed = []
    derive = runner._cell_generator_overrides

    def recording(asked_plan, asked_cell, base, **keywords):
        handed.append(copy.deepcopy(base))
        return derive(asked_plan, asked_cell, base, **keywords)

    with monkeypatch.context() as recorded:
        recorded.setattr(runner, "_cell_generator_overrides", recording)
        values = selfbench_host.request_values(plan, cell, private, smoke=False)

    # The values are those of inputs without the entry, and its value is in none of them.
    assert values == selfbench_host.request_values(plan, cell, DEPLOYMENT, smoke=False)
    assert "a-private-value" not in json.dumps(values)
    # The base of the collector's call holds the entry as the runner's render without the caller's environment
    # holds it: under a placeholder made of its name and the digest of its value.
    base = selfbench_host._placeholder_base(private)
    digest = hashlib.sha256(b"a-private-value").hexdigest()
    placeholder = {"name": "PRIVATE_TOKEN", "value": f"/__aisimulate_environment_reference__/PRIVATE_TOKEN/{digest}"}
    assert placeholder in base["K8sConfig"]["extra_env"]
    assert "a-private-value" not in json.dumps(base)
    # That base, and not the inputs with the value, is what the collector was handed for the values above, in
    # its one call.
    assert handed == [base]
    # What a request reads of the overrides of the cell is the same from that base and from the inputs with
    # the caller's value bound: the argument list, the service and the result file.
    as_vllm = dataclasses.replace(plan, backend="vllm")
    bound = runner._cell_generator_overrides(
        as_vllm, cell, config.resolve_archived_generator_overrides(private), smoke=False
    )
    unbound = runner._cell_generator_overrides(as_vllm, cell, base, smoke=False)
    assert bound["params"]["agg"]["extra_cli_args"] == unbound["params"]["agg"]["extra_cli_args"]
    assert bound["ServiceConfig"] == unbound["ServiceConfig"]
    assert selfbench_host._output_path(bound) == selfbench_host._output_path(unbound) == "/results/benchmark.json"
    assert bound["K8sConfig"]["extra_env"] != unbound["K8sConfig"]["extra_env"]


def test_the_result_file_of_a_request_is_the_one_the_collector_names_for_the_cell(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    # Another results folder of a pod than the one the default output path of the contract lies in.
    results = tmp_path / "results"
    redirect_results_dir(monkeypatch, results)

    values = selfbench_host.request_values(plan, _cell(plan, "decode"), DEPLOYMENT, smoke=False)

    # The collector names the result file of a cell in the results folder (runner.py
    # ``_cell_generator_overrides``), and the request holds that name.
    assert values["run.output_path"] == f"{results}/benchmark.json" != contract.DEFAULT_OUTPUT_PATH


def test_the_settings_of_a_cell_are_asked_of_the_collector_as_those_of_a_vllm_cell(tmp_path, monkeypatch):
    points = tmp_path / "points.json"
    points.write_text(json.dumps(POINTS))
    plan = _plan(tmp_path, monkeypatch, fpm_benchmark_points_file=str(points))
    cell = _cell(plan, "decode")
    asked = []

    def recording(name):
        function = getattr(runner, name)

        def call(asked_plan, *args, **kwargs):
            asked.append((name, asked_plan.backend))
            return function(asked_plan, *args, **kwargs)

        return call

    monkeypatch.setattr(runner, "_cell_generator_overrides", recording("_cell_generator_overrides"))
    monkeypatch.setattr(runner, "_cell_points", recording("_cell_points"))

    values = selfbench_host.request_values(plan, cell, DEPLOYMENT, smoke=False)

    # The collector derives the settings of a cell as flags of Dynamo's vLLM worker: both of its functions get
    # the plan with the backend ``vllm``. The plan keeps its backend, and the values hold it.
    assert {name for name, _backend in asked} == {"_cell_generator_overrides", "_cell_points"}
    assert {backend for _name, backend in asked} == {"vllm"}
    assert (plan.backend, values["target.backend"]) == ("sglang", "sglang")
    assert values["workload.points.source"] == "manifest"

    # The argument list of the cell and the points the runner stages for it must say one thing about where the
    # points come from.
    read = sglang_backend.SglangBackend.read_collector_flags
    monkeypatch.setattr(
        sglang_backend.SglangBackend,
        "read_collector_flags",
        lambda self, cli_args: {**read(self, cli_args), "workload.points.source": "generated"},
    )
    with pytest.raises(ValueError, match=f"^cell {cell.cell_id}: the argument list of the cell and its points file"):
        selfbench_host.request_values(plan, cell, DEPLOYMENT, smoke=False)


# ---------------------------------------------------------------------------------------------------------------
# The values of a request and its document
# ---------------------------------------------------------------------------------------------------------------


def test_entries_stand_between_the_options_of_the_plan_and_the_defaults(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch, fpm_time_budget=600)
    cell = _cell(plan, "decode")
    plain = selfbench_host.request_values(plan, cell, DEPLOYMENT, smoke=False)
    # An option of the plan stands over the default of the request.
    assert plain["run.time_budget_seconds"] == 600

    def changed_by(entries: dict) -> dict:
        values = selfbench_host.request_values(plan, cell, DEPLOYMENT, smoke=False, entries=entries)
        return {field: value for field, value in values.items() if value != plain[field]}

    # No entries and an empty mapping are the same.
    assert changed_by({}) == {}
    # An entry sets a field that nothing else sets, a cap without a flag of the collector among them.
    assert changed_by({"content.seed": "7"}) == {"content.seed": "7"}
    cap = {"workload.points.caps.decode_max_batch_size": 32}
    assert changed_by(cap) == cap
    # Where the collector's list or the backend itself gives the value, the entry is not read.
    decided = {
        "measurement.warmup_iterations": 9,
        "workload.phases": ["prefill"],
        "target.model.has_expert_layers": True,
    }
    assert changed_by(decided) == {}
    # An option of the plan and an entry may say the same; two values are refused by the name of the option.
    assert changed_by({"run.time_budget_seconds": 600}) == {}
    with pytest.raises(ValueError) as refused:
        changed_by({"run.time_budget_seconds": 900})
    assert str(refused.value) == (
        f"cell {cell.cell_id}: --fpm-time-budget and an entry of the deployment inputs both set "
        "run.time_budget_seconds of the request, and the two values differ"
    )
    with pytest.raises(ValueError) as refused:
        changed_by({"no.such.field": 1})
    assert str(refused.value) == (
        "the entries of the deployment inputs name what is no field of the request values: no.such.field"
    )


def test_options_of_the_plan_set_the_fields_of_the_request_they_stand_for(tmp_path, monkeypatch):
    asked = {
        "fpm_content": "dataset_text",
        "fpm_content_seed": "s1",
        "fpm_state": "real",
        "fpm_time_budget": 600,
        "fpm_engine_option": ["local_control_broadcast=false"],
    }
    plan = _plan(tmp_path, monkeypatch, **asked)
    cell = _cell(plan, "decode")

    document = _request(plan, cell)

    # The request of the cell without the options, with the five fields the options stand for. The engine
    # options stand under the name of the backend.
    expected = _reference_request(plan, cell, model=MODEL, layout=_sizes(tp=2), expert_layers=False)
    expected["run"]["time_budget_seconds"] = 600
    expected["engine"]["options"] = {"sglang": {"local_control_broadcast": False}}
    expected["content"].update(source="dataset_text", seed="s1")
    expected["state"] = {"prefill_prefix": "real", "decode_context": "real"}
    assert document == expected
    assert contract.request_refusals(BACKEND.capabilities(RELEASE), document) == []
    # None of them is an argument of the engine.
    assert _launch(document).engine_argv == tuple(ENGINE.split())


def test_request_is_built_for_the_cell_and_the_plan_of_its_values(tmp_path, monkeypatch):
    plan = _plan(tmp_path, monkeypatch)
    prefill, decode = _cell(plan, "prefill"), _cell(plan, "decode")
    values = selfbench_host.request_values(plan, decode, DEPLOYMENT, smoke=False)
    # The values hold every field of a request below its blocks but the attempt: no attempt is needed for them.
    fields = set(contract.REQUEST_FIELDS)
    blocks = {field.rpartition(".")[0] for field in fields}
    leaves = {field for field in fields if field not in blocks} | {"content.dataset"}
    assert set(values) == leaves - {
        "run.attempt_id",
        "content.dataset.uri",
        "content.dataset.sha256",
        "content.dataset.cache_dir",
    }

    document, text, digest = selfbench_host.build_request(plan, decode, values, attempt_id="attempt-7")

    assert document["run"]["attempt_id"] == "attempt-7"
    assert (document["schema"], document["schema_version"]) == (
        contract.REQUEST_SCHEMA,
        contract.REQUEST_SCHEMA_VERSION,
    )
    # One text and one digest for the same values and the same attempt, by the contract's two functions.
    assert (text, digest) == (contract.request_text(document), contract.request_sha256(text))
    assert selfbench_host.build_request(plan, decode, values, attempt_id="attempt-7") == (document, text, digest)
    assert selfbench_host.build_request(plan, decode, values, attempt_id="attempt-8")[2] != digest
    # The document shares nothing with the values.
    document["workload"]["phases"].append("prefill")
    assert values["workload.phases"] == ["decode"]
    with pytest.raises(ValueError) as refused:
        selfbench_host.build_request(plan, prefill, values, attempt_id="attempt-7")
    assert str(refused.value) == (
        f"the request values are those of cell {decode.cell_id} of plan {plan.sha256}, not of cell {prefill.cell_id} "
        f"of plan {plan.sha256}"
    )
    with pytest.raises(ValueError, match="for a backend of the self-benchmark registry, not 'vllm'"):
        selfbench_host.request_values(dataclasses.replace(plan, backend="vllm"), decode, DEPLOYMENT, smoke=False)


def test_the_host_module_loads_with_the_registry_and_the_contract_alone():
    package = "collector.fpm_forward."
    # -S: no site-packages, so the SDK, yaml and every installed package are out of reach.
    loaded = _loaded_by(package + "selfbench_host", "-S")

    assert all(name == "collector" or name.startswith("collector.") for name in loaded)
    # Beside the modules of ``runtime/`` and the options module, which the package itself imports: the modules
    # of the registry. The planner and the runner are loaded when a request is asked for.
    on_the_host = [name.removeprefix(package) for name in loaded if name.startswith(package)]
    assert [name for name in on_the_host if not name.startswith("runtime")] == [
        "config",
        "selfbench_api",
        "selfbench_host",
        "selfbench_registry",
        "sglang_backend",
    ]


@pytest.mark.parametrize(
    ("options", "word"),
    [
        ({}, "explicit"),
        ({"fpm_prefill_cudagraph_policy": "explicit"}, "explicit"),
        ({"fpm_prefill_cudagraph_policy": "runtime"}, "engine"),
        # A run without graphs comes first, whatever the policy field holds.
        ({"fpm_enforce_eager": True}, "disabled"),
        ({"fpm_prefill_cudagraph_policy": "runtime", "fpm_enforce_eager": True}, "disabled"),
    ],
    ids=["default", "explicit", "runtime", "eager", "eager-beside-runtime"],
)
def test_graph_policy_word_of_the_options_is_a_word_of_the_request(options, word):
    made = FPMCollectionOptions.from_args(argparse.Namespace(fpm_max_gpus=2, **options))

    assert config.graph_policy_word(made) == word
    assert word in contract.GRAPH_POLICIES


# ---------------------------------------------------------------------------------------------------------------
# The two readings of expert layers
# ---------------------------------------------------------------------------------------------------------------

# The decoder parts of the two FAKE models, for a config that nests them.
_DENSE_DECODER = {key: value for key, value in FAKE_MODEL_CONFIG.items() if key != "architectures"}
_MOE_DECODER = {key: value for key, value in FAKE_MOE_MODEL_CONFIG.items() if key != "architectures"}
_TEP = {"fpm_gpu_counts": [1, 2], "fpm_parallel_presets": ["tep"]}


def test_model_with_expert_layers_for_the_planner_alone_is_refused_when_the_plan_is_made(tmp_path, monkeypatch):
    # The planner reads the decoder under ``text_config``, where the expert count stands. SGLang reads the one
    # under ``language_config``, which comes first in its order, and finds no key there or on top.
    nested = {
        "architectures": ["PrivateWrapperForCausalLM"],
        "language_config": _DENSE_DECODER,
        "text_config": _MOE_DECODER,
    }
    assert not rules.has_expert_layers(nested)

    with pytest.raises(ValueError) as refused:
        _sglang_plan(tmp_path, monkeypatch, MOE_MODEL, nested, **_TEP)

    assert str(refused.value) == (
        "SGLang FPM collection does not support a model that the planner takes for one with expert layers and in "
        "which SGLang finds none: the planner found an expert count above 1 in the decoder configuration it "
        "resolved, or the DSA operators among the selected ones, and SGLang's rule finds a value for none of "
        "num_local_experts, num_experts, n_routed_experts, moe_num_experts, num_experts_per_tok, "
        "moe_intermediate_size in the configuration of the model"
    )


def test_model_with_expert_layers_for_sglang_alone_is_planned_and_its_request_says_so(tmp_path, monkeypatch):
    # The other way round: the planner plans a dense model, and SGLang's rule finds the expert keys.
    nested = {
        "architectures": ["PrivateOtherWrapperForCausalLM"],
        "language_config": _MOE_DECODER,
        "text_config": _DENSE_DECODER,
    }

    plan = _sglang_plan(tmp_path, monkeypatch, MODEL, nested, fpm_gpu_counts=[2])

    assert not plan.capability.is_moe
    assert {cell.parallel_strategy for cell in plan.cells} == {"tp"}
    # The request holds SGLang's own answer, and its cells are tensor-parallel cells.
    document = _request(plan, _cell(plan, "decode"))
    assert document["target"]["model"]["has_expert_layers"] is True
    assert document["target"]["layout"] == _sizes(tp=2)
    assert _launch(document).engine_argv == tuple(ENGINE.split())
