# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the public command line makes of a vLLM campaign of AISim's producer. No vLLM, no GPU and no pod.

Every campaign here goes through ``python -m collector.fpm_forward``: its words are parsed, planned, rendered and staged
by the real code, on a FAKE cluster that keeps what a cell is given and stops the cell where its engine would start. The
model configurations are typed in and their sizes are FAKE; the model names are real where the Generator's facts hold
defaults for them.

Order: vLLM's arguments of each kind of cell, as literals; the same campaign with Dynamo's vLLM worker, whose cells must
run the same engine on the same points; the refusals of a plan, each with the option or the entry to change; the clock.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from collector.fpm_forward import cli, database, runner, slurm
from collector.fpm_forward.runtime import selfbench_contract as contract
from collector.fpm_forward.runtime import vllmbench_rules
from collector.fpm_forward.selfbench_registry import BACKENDS

from .test_fpm_vllm_backend import (
    DENSE_CONFIG,
    MOE_CONFIG,
    _config,
    _hermetic_plans,  # noqa: F401  (the fixture that every plan here needs)
)

pytestmark = pytest.mark.unit

# What the planner and the Generator read of a model with a sparse attention index.
INDEXED = {
    **MOE_CONFIG,
    "q_lora_rank": 256,
    "qk_nope_head_dim": 64,
    "v_head_dim": 64,
    "index_head_dim": 64,
    "index_n_heads": 32,
    "index_topk": 64,
}
CONFIGS = {
    "dense": DENSE_CONFIG,
    "moe": MOE_CONFIG,
    "deepseek-v4": {
        "architectures": ["DeepseekV4ForCausalLM"],
        "hidden_size": 2048,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "head_dim": 64,
        "vocab_size": 32000,
        "n_routed_experts": 8,
        "n_shared_experts": 1,
        "qk_rope_head_dim": 32,
        "q_lora_rank": 256,
        "o_lora_rank": 256,
        "o_groups": 8,
        "index_head_dim": 64,
        "index_n_heads": 32,
        "index_topk": 64,
        "hc_eps": 1e-06,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "num_hash_layers": 1,
        "sliding_window": 128,
        "compress_rope_theta": 160000,
        "compress_ratios": [0, 4, 128, 0],
    },
    "deepseek-v3.2": {**INDEXED, "architectures": ["DeepseekV32ForCausalLM"]},
    "glm-5.2": {**INDEXED, "architectures": ["GlmMoeDsaForCausalLM"]},
    "minimax-m3": {
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        "text_config": {
            "architectures": ["MiniMaxM3SparseForCausalLM"],
            "hidden_size": 2048,
            "intermediate_size": 1024,
            "num_hidden_layers": 4,
            "vocab_size": 32000,
            "num_local_experts": 8,
        },
    },
}
MODEL, MOE_MODEL = "private-org/dense-model", "private-org/moe-model"
IMAGE = "example.invalid/vllm:test"
VOLUME = ("--model-cache", "models:/models:hub/checkpoint")
RUNTIME_GRAPHS = ("--fpm-prefill-cudagraph-policy", "runtime")
SLURM = ("--fpm-executor", "slurm", "--fpm-slurm-container-image", "example/vllm:test")
POINTS = {
    "schema_version": 2,
    "prefill": [{"batch_size": 2, "total_prefill_tokens": 64, "total_kv_read_tokens": 32}],
    # The second point leaves less than two tokens to a request.
    "decode": [{"batch_size": 2, "total_kv_read_tokens": 64}, {"batch_size": 4, "total_kv_read_tokens": 5}],
}
STAGING = "/tmp/fpm-bench"
USE_DYNAMO = "--fpm-vllm-producer dynamo"


# ---------------------------------------------------------------------------------------------------------------
# The command line and the FAKE cluster
# ---------------------------------------------------------------------------------------------------------------


class _EngineStart(Exception):
    """Where a cell of the FAKE cluster ends."""


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    # The command line writes the model of its case plan into the environment.
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", "")


def _points_file(tmp_path: Path, document: dict = POINTS) -> tuple[str, str]:
    path = tmp_path / "points.json"
    path.write_text(json.dumps(document))
    return ("--fpm-benchmark-points-file", str(path))


def _words(
    tmp_path: Path,
    config: str | dict = "dense",
    *more: str,
    model: str = MODEL,
    system: str = "h200_sxm",
    gpus: int = 2,
    release: str | None = "0.35.0",
    producer: str = "aisim",
    image: str | None = IMAGE,
) -> list[str]:
    """The words of a command for a campaign on ``gpus`` GPUs of one node."""
    document = CONFIGS[config] if isinstance(config, str) else config
    return [
        *("--backend", "vllm", "--fpm-vllm-producer", producer, "--model-path", model),
        *("--model-architecture", document["architectures"][0], "--fpm-model-config", _config(tmp_path, document)),
        *("--gpu", system, "--fpm-max-gpus", str(gpus), "--fpm-gpu-counts", str(gpus)),
        *(() if release is None else ("--fpm-runtime-backend-version", release)),
        *("--fpm-backend-version", "0.35.0"),
        *(() if image is None else ("--generator-set", f"K8sConfig.k8s_image={image}")),
        *more,
    ]


def _entries(**values: str) -> tuple[str, str]:
    """Variables of the cells as the command line takes them."""
    return (
        "--generator-set",
        "K8sConfig.extra_env=" + json.dumps([{"name": n, "value": v} for n, v in values.items()]),
    )


def _plan(capsys, words: list[str]) -> dict[str, Any]:
    """The plan document that the command prints."""
    capsys.readouterr()
    assert cli.main([*words, "--plan-only"]) == 0
    return json.loads(capsys.readouterr().out)


def _refusal(capsys, words: list[str]) -> str:
    """What the command says about a campaign that it does not plan."""
    capsys.readouterr()
    with pytest.raises(SystemExit) as ended:
        cli.main([*words, "--plan-only"])
    assert ended.value.code == 2
    return capsys.readouterr().err.split(": error: ", 1)[1].strip()


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Run a command; returns what each cell was given, by phase and strategy."""

    def command(words: list[str]) -> dict[str, SimpleNamespace]:
        given: dict[str, SimpleNamespace] = {}

        class Cluster:
            def __init__(self, manifest, cell_dir, **_settings):
                self.cell, self.folder = json.loads((cell_dir / "cell.json").read_text()), Path(manifest).parent

            def cleanup(self):
                pass

            apply = cleanup

            def wait_ready(self, _nodes):
                return ["pod-0"]

            def stage(self, _pods, files):
                self.files = {path.name: path.read_text() for path in files}
                assert len(self.files) == len(files)

            def prepare_attempt(self, _pods, **_record):
                pass

            def execute(self, _pods, *, timeout_seconds=None):
                texts = {path.name: path.read_text() for path in self.folder.iterdir() if path.is_file()}
                key = f"{self.cell['workload_kind']} {self.cell['parallel_strategy']}"
                assert key not in given
                given[key] = SimpleNamespace(
                    id=self.cell["cell_id"], files=self.files, texts=texts, timeout=timeout_seconds
                )
                raise _EngineStart("the engine of the cell would start here")

        root = tmp_path / f"campaign-{len(list(tmp_path.iterdir()))}"
        monkeypatch.setattr(runner, "KubernetesCellRunner", Cluster)
        monkeypatch.setattr(slurm, "SlurmCellRunner", Cluster)
        monkeypatch.setattr(runner, "_salvage_artifacts", lambda *_cell: None)
        monkeypatch.setattr(runner, "_record_points_receipts", lambda *_cell, **_phase: None)
        places = ("--checkpoint-dir", str(root / "checkpoint"), "--fpm-artifact-root", str(root / "artifacts"))
        capsys.readouterr()
        assert cli.main([*words, *places, "--fpm-database-root", str(root / "database")]) == 1
        text = capsys.readouterr().err
        errors = json.loads(text[text.index("[") :]) if "[\n" in text else []
        assert {error["error_type"] for error in errors} == {"_EngineStart"}, text[-2000:]
        assert len(errors) == len(given)
        return given

    return command


def _command(cell: SimpleNamespace) -> list[str]:
    """The words of the one command line of the ``run.sh`` of a cell."""
    start = "engine_command=("
    (line,) = [line for line in cell.files["run.sh"].splitlines() if line.startswith(start)]
    return shlex.split(line[len(start) : -1])


def _engine_arguments(cell: SimpleNamespace) -> list[str]:
    words = _command(cell)
    start = ["python3", f"{STAGING}/vllmbench_launcher.py", "--request", f"{STAGING}/request.json", "--"]
    assert words[: len(start)] == start
    return words[len(start) :]


def _flags(words: list[str], last_one_counts: tuple[str, ...] = ()) -> dict[str, Any]:
    """The flags of an argument list, each with its value, or None for one without. A flag is given once, but for those
    of ``last_one_counts``."""
    flags: dict[str, Any] = {}
    for word in words:
        name, joined, value = word.partition("=")
        if word.startswith("--"):
            assert name not in flags or name in last_one_counts, name
            flags[name] = value if joined else None
            last = name
        else:
            flags[last] = json.loads(word) if last == "--compilation-config" else word
    return flags


# ---------------------------------------------------------------------------------------------------------------
# vLLM's arguments of each kind of cell
# ---------------------------------------------------------------------------------------------------------------

# The list of capture sizes that a plan gives its prefill cells where the command names none.
_SIZES = [1, 2, 4, *range(8, 257, 8), *range(272, 513, 16), *range(544, 2049, 32)]
SIZES = f'{{"cudagraph_capture_sizes":{json.dumps(_SIZES, separators=(",", ":"))},"max_cudagraph_capture_size":2048}}'
# The settings that the Generator's facts give DeepSeek-V4 on GB200. The list of a prefill cell replaces them whole.
V4_GB200 = (
    '{"cudagraph_mode":"FULL_AND_PIECEWISE","custom_ops":["all"],"mode":3,"pass_config":{"fuse_allreduce_rms":true}}'
)

# What every cell has in the middle of its arguments, and what the observers of an audited release add. A prefill cell
# of a formal campaign has a token budget, and every prefill cell runs synchronously.
START = "--distributed-executor-backend mp --distributed-timeout-seconds 1800 --no-enable-log-requests"
PREFILL = f"{START} --max-model-len -1 --max-num-batched-tokens 8192 --no-async-scheduling"
OBSERVED = (
    "--worker-cls fpm_memory_worker.FpmExecutionWorker "
    "--scheduler-cls fpm_memory_vllmbench_scheduler.FpmExecutionVllmBenchScheduler"
)
V4, M3, GLM, V32 = (
    *("deepseek-ai/DeepSeek-V4-Flash", "MiniMaxAI/MiniMax-M3", "zai-org/GLM-5.2"),
    "deepseek-ai/DeepSeek-V3.2",
)
V4_FLAGS = "--trust-remote-code --block-size 256"
DENSE_TP = f"--model {MODEL} --served-model-name {MODEL} --tensor-parallel-size 2 --kv-cache-dtype bfloat16"
MOE_START = f"--model {MOE_MODEL} --served-model-name {MOE_MODEL}"
TEP = "--enable-expert-parallel"
DEP = f"--data-parallel-backend mp {TEP}"


def _named(model: str, config: str, *more: str, system: str = "h200_sxm", gpus: int = 8):
    return lambda tmp: _words(tmp, config, *more, model=model, system=system, gpus=gpus)


def _without_literal(*cells: str) -> dict[str, None]:
    return dict.fromkeys(cells)


# Campaigns by name: the words of the command, and vLLM's arguments of every cell of the plan, where the words SIZES and
# V4_GB200 stand for the two objects above. None stands for a cell without a literal, whose arguments are held by the
# next test alone, against those of Dynamo's worker.
LITERALS: dict[str, tuple[Any, dict[str, str | None]]] = {
    "dense": (
        lambda tmp: _words(tmp),
        {
            "prefill tp": f"{DENSE_TP} {PREFILL} --compilation-config SIZES {OBSERVED}",
            "decode tp": f"{DENSE_TP} {START} --max-model-len -1 --no-enable-prefix-caching {OBSERVED}",
        },
    ),
    "one-gpu": (
        lambda tmp: _words(tmp, "dense", *RUNTIME_GRAPHS, gpus=1),
        {
            "prefill single": f"--model {MODEL} --served-model-name {MODEL} --tensor-parallel-size 1 "
            f"--kv-cache-dtype bfloat16 {PREFILL} {OBSERVED}",
            "decode single": f"--model {MODEL} --served-model-name {MODEL} --tensor-parallel-size 1 "
            f"--kv-cache-dtype bfloat16 {START} --max-model-len -1 --no-enable-prefix-caching {OBSERVED}",
        },
    ),
    "smoke": (
        lambda tmp: _words(tmp, "dense", "--smoke", "--limit", "2"),
        {
            "prefill tp": f"{DENSE_TP} {START} --max-model-len -1 --no-async-scheduling --compilation-config SIZES "
            f"{OBSERVED}",
            "decode tp": f"{DENSE_TP} {START} --max-model-len -1 --no-enable-prefix-caching {OBSERVED}",
        },
    ),
    "points-file": (
        lambda tmp: _words(tmp, "dense", *RUNTIME_GRAPHS, *_points_file(tmp)),
        {
            "prefill tp": f"{DENSE_TP} {PREFILL} {OBSERVED}",
            "decode tp": f"{DENSE_TP} {START} --max-model-len -1 --no-enable-prefix-caching {OBSERVED}",
        },
    ),
    "volume": (
        lambda tmp: _words(tmp, "dense", *RUNTIME_GRAPHS, *VOLUME),
        {
            "prefill tp": f"--model /models/hub/checkpoint --served-model-name {MODEL} --tensor-parallel-size 2 "
            f"--kv-cache-dtype bfloat16 {PREFILL} {OBSERVED}",
            "decode tp": f"--model /models/hub/checkpoint --served-model-name {MODEL} --tensor-parallel-size 2 "
            f"--kv-cache-dtype bfloat16 {START} --max-model-len -1 --no-enable-prefix-caching {OBSERVED}",
        },
    ),
    # A release that the observers are not audited for.
    "0.34.0": (
        lambda tmp: _words(tmp, release="0.34.0"),
        {
            "prefill tp": f"{DENSE_TP} {PREFILL} --compilation-config SIZES",
            "decode tp": f"{DENSE_TP} {START} --max-model-len -1 --no-enable-prefix-caching",
        },
    ),
    "limits": (
        lambda tmp: _words(
            tmp,
            "dense",
            *RUNTIME_GRAPHS,
            *("--fpm-max-model-len", "8192", "--fpm-max-num-batched-tokens", "4096", "--fpm-max-num-seqs", "64"),
            *("--fpm-gpu-memory-utilization", "0.8", "--fpm-worker-type", "decode"),
        ),
        {
            "decode tp": f"{DENSE_TP} --gpu-memory-utilization 0.8 {START} --max-model-len 8192 "
            f"--max-num-batched-tokens 4096 --max-num-seqs 64 --no-enable-prefix-caching {OBSERVED}",
        },
    ),
    "moe": (
        lambda tmp: _words(tmp, "moe", *RUNTIME_GRAPHS, model=MOE_MODEL),
        {
            "prefill tep": f"{MOE_START} --tensor-parallel-size 2 {TEP} --kv-cache-dtype bfloat16 {PREFILL} {OBSERVED}",
            "decode tep": f"{MOE_START} --tensor-parallel-size 2 {TEP} --kv-cache-dtype bfloat16 {START} "
            f"--max-model-len -1 {OBSERVED}",
            "prefill dep": f"{MOE_START} --tensor-parallel-size 1 --data-parallel-size 2 {DEP} "
            f"--kv-cache-dtype bfloat16 {PREFILL} {OBSERVED}",
            "decode dep": f"{MOE_START} --tensor-parallel-size 1 --data-parallel-size 2 {DEP} "
            f"--kv-cache-dtype bfloat16 {START} --max-model-len -1 {OBSERVED}",
            "prefill pure_tp": f"{MOE_START} --tensor-parallel-size 2 --kv-cache-dtype bfloat16 {PREFILL} {OBSERVED}",
            "decode pure_tp": f"{MOE_START} --tensor-parallel-size 2 --kv-cache-dtype bfloat16 {START} "
            f"--max-model-len -1 {OBSERVED}",
        },
    ),
    "deepseek-v4": (
        _named(V4, "deepseek-v4"),
        {
            "prefill tep": f"--model {V4} --served-model-name {V4} --tensor-parallel-size 8 {TEP} "
            f"--kv-cache-dtype fp8 {PREFILL} --compilation-config SIZES {OBSERVED} {V4_FLAGS} "
            "--no-enable-flashinfer-autotune",
            "decode dep": f"--model {V4} --served-model-name {V4} --tensor-parallel-size 1 --data-parallel-size 8 "
            f"{DEP} --kv-cache-dtype fp8 {START} --max-model-len -1 {OBSERVED} {V4_FLAGS} "
            "--no-enable-flashinfer-autotune",
            **_without_literal("decode tep", "prefill dep", "prefill pure_tp", "decode pure_tp"),
        },
    ),
    "deepseek-v4-gb200": (
        _named(V4, "deepseek-v4", system="gb200", gpus=4),
        {
            "prefill dep": f"--model {V4} --served-model-name {V4} --tensor-parallel-size 1 --data-parallel-size 4 "
            f"{DEP} --kv-cache-dtype fp8 {PREFILL} --compilation-config SIZES {OBSERVED} {V4_FLAGS} "
            "--moe-backend deep_gemm_mega_moe --no-enable-flashinfer-autotune",
            "decode tep": f"--model {V4} --served-model-name {V4} --tensor-parallel-size 4 {TEP} --kv-cache-dtype fp8 "
            f"{START} --max-model-len -1 --compilation-config V4_GB200 {OBSERVED} {V4_FLAGS} "
            "--moe-backend deep_gemm_mega_moe --no-enable-flashinfer-autotune",
            **_without_literal("prefill tep", "decode dep", "prefill pure_tp", "decode pure_tp"),
        },
    ),
    # The defaults come with the name of the model, also where the engine is given a path.
    "deepseek-v4-gb200-volume": (
        _named(V4, "deepseek-v4", *VOLUME, system="gb200", gpus=4),
        {
            "decode pure_tp": f"--model /models/hub/checkpoint --served-model-name {V4} --tensor-parallel-size 4 "
            f"--kv-cache-dtype fp8 {START} --max-model-len -1 --compilation-config V4_GB200 {OBSERVED} {V4_FLAGS} "
            "--moe-backend deep_gemm_mega_moe --no-enable-flashinfer-autotune",
            **_without_literal("prefill tep", "decode tep", "prefill dep", "decode dep", "prefill pure_tp"),
        },
    ),
    # Two systems without hardware facts of the Generator: one that AISim knows and one that it does not.
    "deepseek-v4-a100": (
        _named(V4, "deepseek-v4", system="a100_sxm"),
        {
            "decode tep": f"--model {V4} --served-model-name {V4} --tensor-parallel-size 8 {TEP} --kv-cache-dtype fp8 "
            f"{START} --max-model-len -1 {OBSERVED} {V4_FLAGS} --no-enable-flashinfer-autotune",
            **_without_literal("prefill tep", "prefill dep", "decode dep", "prefill pure_tp", "decode pure_tp"),
        },
    ),
    "minimax-m3-unknown-system": (
        _named(M3, "minimax-m3", system="no-such-system"),
        {
            "decode tep": f"--model {M3} --served-model-name {M3} --tensor-parallel-size 8 {TEP} "
            f"--kv-cache-dtype bfloat16 {START} --max-model-len -1 {OBSERVED} --block-size 128",
            **_without_literal("prefill tep", "prefill dep", "decode dep", "prefill pure_tp", "decode pure_tp"),
        },
    ),
    "minimax-m3": (
        _named(M3, "minimax-m3"),
        {
            "prefill pure_tp": f"--model {M3} --served-model-name {M3} --tensor-parallel-size 8 "
            f"--kv-cache-dtype bfloat16 {PREFILL} --compilation-config SIZES {OBSERVED} --block-size 128",
            **_without_literal("prefill tep", "decode tep", "prefill dep", "decode dep", "decode pure_tp"),
        },
    ),
    # The collector gives every cell of the architecture two arguments of its own.
    "glm-5.2": (
        _named(GLM, "glm-5.2"),
        {
            "prefill tep": f"--model {GLM} --served-model-name {GLM} --tensor-parallel-size 8 {TEP} "
            f"--kv-cache-dtype bfloat16 {PREFILL} --compilation-config SIZES {OBSERVED} --trust-remote-code "
            "--reasoning-parser glm45",
            **_without_literal("decode tep", "prefill dep", "decode dep", "prefill pure_tp", "decode pure_tp"),
        },
    ),
    # The label of the cell is given as it is. vLLM rewrites it for this model, and the pod reads the command.
    "deepseek-v3.2": (
        _named(V32, "deepseek-v3.2", "--fpm-kv-cache-dtypes", "fp8"),
        {
            "decode dep": f"--model {V32} --served-model-name {V32} --tensor-parallel-size 1 --data-parallel-size 8 "
            f"{DEP} --kv-cache-dtype fp8 {START} --max-model-len -1 {OBSERVED}",
            **_without_literal("prefill tep", "decode tep", "prefill dep", "prefill pure_tp", "decode pure_tp"),
        },
    ),
}


@pytest.mark.parametrize("name", LITERALS)
def test_the_arguments_of_every_kind_of_cell(tmp_path, run, name):
    words, expected = LITERALS[name]

    cells = run(words(tmp_path))

    assert set(cells) == set(expected)
    objects = {"SIZES": SIZES, "V4_GB200": V4_GB200}
    for key, cell in cells.items():
        found = _engine_arguments(cell)
        if expected[key] is not None:
            assert found == [objects.get(word, word) for word in expected[key].split()], key
        # One order for every cell (vllm_backend.py ``_engine_argv``), whichever source a flag came from.
        assert [flag for flag in ORDER if flag in found] == list(_flags(found))
        # The record of the launch, by which the results of the cell are held, says the same.
        assert json.loads(cell.texts["launch.json"])["engine_argv"] == found
        assert (cell.timeout, json.loads(cell.files["request.json"])["run"]["time_budget_seconds"]) == (16_200, 11_400)


ORDER = (
    *("--model", "--served-model-name", "--tensor-parallel-size", "--data-parallel-size", "--data-parallel-backend"),
    *("--enable-expert-parallel", "--kv-cache-dtype", "--gpu-memory-utilization", "--distributed-executor-backend"),
    *("--distributed-timeout-seconds", "--no-enable-log-requests", "--max-model-len", "--max-num-batched-tokens"),
    *("--max-num-seqs", "--no-enable-prefix-caching", "--no-async-scheduling", "--compilation-config", "--worker-cls"),
    *("--scheduler-cls", "--trust-remote-code", "--reasoning-parser", "--block-size", "--moe-backend"),
    "--no-enable-flashinfer-autotune",
)


# ---------------------------------------------------------------------------------------------------------------
# The same campaign with Dynamo's vLLM worker
# ---------------------------------------------------------------------------------------------------------------

# The flags of Dynamo's worker that no engine argument of vLLM stands for. The request holds the settings of the
# benchmark, and the launcher dumps no resolved configuration.
_BENCHMARK_FLAGS = ("--benchmark-", "--prefill-max-", "--prefix-max-", "--decode-max-", "--dump-config-to")
# The caps of a generated grid: the field of the request, the flag of Dynamo's worker and the worker's default.
_CAPS = {
    "prefill_new_token_samples": ("--prefill-max-new-token-samples", 64),
    "prefill_cached_token_samples": ("--prefill-max-kv-read-token-samples", 16),
    "prefill_batch_size_samples": ("--prefix-max-batch-size-samples", 3),
    "decode_context_token_samples": ("--decode-max-kv-read-token-samples", 128),
    "decode_batch_size_samples": ("--decode-max-batch-size-samples", 128),
}
# The variables that say how a cell is run, and not what its engine measures.
_OF_THE_GATE = {
    *("FPM_WAIT_TIMEOUT_SECONDS", "FPM_RESULT_SCHEMA_VERSION", "FPM_EXITS_WHEN_DONE", "FPM_DISCOVERY"),
}
# What Dynamo's cell does not get and this producer's does: the Generator looks up the defaults of a model by the path
# that the engine is given, and gives none on a system without hardware facts.
_V4_DEFAULTS = {"--trust-remote-code": None, "--block-size": "256", "--no-enable-flashinfer-autotune": None}
_GAINED = {
    "deepseek-v4-gb200-volume": {**_V4_DEFAULTS, "--moe-backend": "deep_gemm_mega_moe"},
    "deepseek-v4-a100": _V4_DEFAULTS,
    "minimax-m3-unknown-system": {"--block-size": "128"},
}


def _exports(cell: SimpleNamespace) -> dict[str, str]:
    """What the scripts of a cell export, without the variables of the other producer and of the gate."""
    found: dict[str, str] = {}
    for name in ("fpm_env.sh", "collector-runtime-env.sh", "run.sh"):
        for line in cell.files[name].splitlines():
            if line.startswith("export "):
                key, _equals, value = line.removeprefix("export ").partition("=")
                found[f"{name} {key}"] = value.replace(cell.id, "CELL")
    return {
        key: value
        for key, value in found.items()
        if key.split()[1] not in _OF_THE_GATE and not key.split()[1].startswith("DYN_")
    }


def _pod(cell: SimpleNamespace) -> dict[str, Any]:
    """The pod of a cell without what names the cell and its plan."""
    pod = yaml.safe_load(cell.texts["k8s_deploy.yaml"].replace(cell.id, "CELL"))
    for name in list(pod["metadata"]["labels"]):
        if name.endswith("/plan"):
            del pod["metadata"]["labels"][name]
    return pod


@pytest.mark.parametrize("name", LITERALS)
def test_a_cell_runs_the_engine_and_the_points_of_dynamos_worker(tmp_path, run, name):
    """One configuration, both producers: the same arguments of vLLM but for the listed differences, the same
    hardware environment, the same pod and the same grid. A flag that the collector or the Generator gives a cell of
    Dynamo's worker in future fails here until this producer's cells have it."""
    words = LITERALS[name][0](tmp_path)
    # Dynamo's worker measures the GPU power of a point by default, after its latency, and this producer never does.
    of_dynamo = [*(("dynamo" if word == "aisim" else word) for word in words), "--no-fpm-measure-power"]

    own, other = run(words), run(of_dynamo)

    assert set(own) == set(other)
    for key, cell in own.items():
        twin = other[key]
        assert cell.id != twin.id
        command = _command(twin)
        assert command[:3] == ["python3", "-m", "dynamo.vllm"]
        # The collector's list follows the defaults of a model there, and vLLM's parser takes the last object whole.
        flags = _flags(command[3:], last_one_counts=("--compilation-config",))
        benchmark = {flag: flags.pop(flag) for flag in list(flags) if flag.startswith(_BENCHMARK_FLAGS)}
        # vLLM's own default, which Dynamo's command spells out.
        assert flags.pop("--pipeline-parallel-size") == "1"
        if flags["--data-parallel-size"] == "1":
            del flags["--data-parallel-size"]
        if "--scheduler-cls" in flags:
            assert flags["--scheduler-cls"] == "fpm_memory_scheduler.FpmExecutionInstrumentedScheduler"
            flags["--scheduler-cls"] = "fpm_memory_vllmbench_scheduler.FpmExecutionVllmBenchScheduler"
        gained = dict(_GAINED.get(name, {}))
        if name == "deepseek-v4-gb200-volume" and key.startswith("decode"):
            gained["--compilation-config"] = json.loads(V4_GB200)
        assert not set(gained) & set(flags)
        assert _flags(_engine_arguments(cell)) == {**flags, **gained}, key

        assert _exports(cell) == _exports(twin)
        pod, other_pod = _pod(cell), _pod(twin)
        # The folder of Dynamo's examples, which a stock image does not have.
        assert other_pod["spec"]["containers"][0].pop("workingDir")
        assert pod == other_pod

        request = json.loads(cell.files["request.json"])
        assert request["workload"]["phases"] == [benchmark["--benchmark-mode"]]
        caps = {field: int(benchmark.get(flag, default)) for field, (flag, default) in _CAPS.items()}
        assert request["workload"]["points"]["caps"] == {**caps, "decode_max_batch_size": None}
        assert request["measurement"]["warmup_iterations"] == int(benchmark["--benchmark-warmup-iterations"])
        if "--benchmark-points-file" in benchmark:
            assert request["workload"]["points"]["manifest"] == twin.files["benchmark-points.json"]
        else:
            assert request["workload"]["points"]["source"] == "generated"


def test_a_cell_stages_its_own_files_and_none_of_dynamos_worker(tmp_path, run):
    own, other = run(_words(tmp_path)), run(_words(tmp_path, producer="dynamo"))
    runtime = Path(runner.__file__).parent / "runtime"
    modules = [path.name for pattern in ("selfbench_*.py", "vllmbench_*.py") for path in runtime.glob(pattern)]
    shared = {"run.sh", "fpm_env.sh", "collector-runtime-env.sh", "fpm_exec.sh"}
    observers = {"fpm_memory_observer.py", "fpm_memory_worker.py"}
    for cell in own.values():
        assert set(cell.files) == {
            *shared,
            *observers,
            *modules,
            "fpm_memory_vllmbench_scheduler.py",
            "request.json",
        }
    for cell in other.values():
        assert set(cell.files) == {*shared, *observers, "fpm_memory_scheduler.py", "preflight.py"}


@pytest.mark.parametrize("image", ["example/vllm:test", "/images/vllm 0.35.sqsh", "docker://registry#org/vllm:v1"])
def test_the_pod_of_a_slurm_cell_names_the_image_that_it_runs_in(tmp_path, run, image):
    """The manifest of such a cell is not applied. It is kept with the launch, where the Generator's default, a Dynamo
    vLLM image, or the image of the deployment inputs would be taken for the one that ran."""
    slurm_words = ("--fpm-executor", "slurm", "--fpm-slurm-container-image", image)
    for named in (None, IMAGE):
        for cell in run(_words(tmp_path, "dense", *slurm_words, image=named)).values():
            assert _pod(cell)["spec"]["containers"][0]["image"] == image
            assert json.loads(cell.texts["generator-request.json"])["K8sConfig"]["k8s_image"] == image
    # Dynamo's cell keeps the manifest that it had.
    for cell in run(_words(tmp_path, "dense", *slurm_words, producer="dynamo")).values():
        assert _pod(cell)["spec"]["containers"][0]["image"] == IMAGE


# ---------------------------------------------------------------------------------------------------------------
# The refusals of a plan
# ---------------------------------------------------------------------------------------------------------------

AISIM = "is not supported with --fpm-vllm-producer aisim: "
PREFILL_POINT = {"batch_size": 1, "total_prefill_tokens": 64, "total_kv_read_tokens": 0}
DECODE_POINT = {"batch_size": 2, "total_kv_read_tokens": 128}


def _with_points(tmp_path: Path, prefill: list, decode: list, version: int = 2) -> list[str]:
    document = {"schema_version": version, "prefill": prefill, "decode": decode}
    return _words(tmp_path, "dense", *_points_file(tmp_path, document))


def _of(config: dict, **changes) -> dict:
    return {**config, **changes}


# Each refusal by a name: the words of the command, and what the text says. The first part names what to change.
REFUSALS: dict[str, tuple[Any, tuple[str, ...]]] = {
    # The release of the image.
    "no-release": (
        lambda tmp: _words(tmp, release=None),
        ("--fpm-vllm-producer aisim requires --fpm-runtime-backend-version, the vLLM release of the image (0.33.0 ",),
    ),
    "old-release": (
        lambda tmp: _words(tmp, release="0.32.0"),
        (f"vLLM 0.32.0 {AISIM}", "starts on vLLM 0.33.0 or later", f"collect an older release with {USE_DYNAMO}"),
    ),
    "no-vllm-release": (lambda tmp: _words(tmp, release="nightly"), ("--fpm-runtime-backend-version: ", "= nightly")),
    # What Dynamo's worker alone serves.
    "power": (lambda tmp: _words(tmp, "dense", "--fpm-measure-power"), (f"--fpm-measure-power {AISIM}", USE_DYNAMO)),
    "eager": (lambda tmp: _words(tmp, "dense", "--fpm-enforce-eager"), (f"--fpm-enforce-eager {AISIM}", USE_DYNAMO)),
    "graphs-off": (
        lambda tmp: _words(tmp, "dense", "--fpm-graph-policy", "disabled"),
        ("leave the option out, or --fpm-graph-policy disabled", USE_DYNAMO),
    ),
    "replay": (lambda tmp: _words(tmp, "dense", "--fpm-decoder-replay"), (f"--fpm-decoder-replay {AISIM}", USE_DYNAMO)),
    "moe-backend": (
        lambda tmp: _words(tmp, "moe", "--fpm-moe-backend", "flashinfer_cutlass"),
        (f"--fpm-moe-backend {AISIM}", USE_DYNAMO),
    ),
    "eplb": (lambda tmp: _words(tmp, "moe", "--fpm-enable-eplb", "true"), (f"--fpm-enable-eplb {AISIM}", USE_DYNAMO)),
    "attention-backend": (
        lambda tmp: _words(tmp, "moe", "--fpm-attention-backend", "flashmla"),
        (f"--fpm-attention-backend {AISIM}", USE_DYNAMO),
    ),
    "wide-ep": (lambda tmp: _words(tmp, "moe", "--fpm-enable-wideep", "true"), ("--fpm-enable-wideep is not ",)),
    "instrumentation": (
        lambda tmp: _words(
            tmp,
            "dense",
            *("--fpm-runtime-instrumentation", "bundle/manifest.json", "--fpm-runtime-launch", "launch.json"),
            *("--fpm-runtime-configuration", "tp2"),
        ),
        (f"--fpm-runtime-instrumentation {AISIM}", USE_DYNAMO),
    ),
    # The points file.
    "one-coordinate-twice": (
        lambda tmp: _with_points(
            tmp, [PREFILL_POINT], [{"batch_size": 4, "total_kv_read_tokens": total} for total in (5, 8)]
        ),
        ("--fpm-benchmark-points-file cannot run on vLLM: decode[1]: measures the same coordinate as decode[0]",),
    ),
    "phase-without-a-point": (
        lambda tmp: _with_points(tmp, [PREFILL_POINT], []),
        ("--fpm-benchmark-points-file cannot run on vLLM: decode: the points file holds no point for this phase",),
    ),
    "partition": (
        lambda tmp: _with_points(tmp, [{**PREFILL_POINT, "partition": "balanced_v1"}], [DECODE_POINT]),
        ("--fpm-benchmark-points-file cannot run on vLLM: prefill[0]: partition is not supported",),
    ),
    "uneven-cached-tokens": (
        lambda tmp: _with_points(
            tmp, [{"batch_size": 4, "total_prefill_tokens": 64, "total_kv_read_tokens": 2}], [DECODE_POINT]
        ),
        ("--fpm-benchmark-points-file cannot run on vLLM: prefill[0]: total_kv_read_tokens must be 0 or at least ",),
    ),
    # The model.
    "deepseek-v4.1": (
        lambda tmp: _words(tmp, _of(MOE_CONFIG, architectures=["DeepseekV41ForCausalLM"])),
        (f"DeepseekV41ForCausalLM FPM collection {AISIM}", f"collect with {USE_DYNAMO}"),
    ),
    "glm-5.3-flash": (
        lambda tmp: _words(tmp, _of(MOE_CONFIG, architectures=["Glm5NextForConditionalGeneration"])),
        (f"Glm5NextForConditionalGeneration FPM collection {AISIM}", f"collect with {USE_DYNAMO}"),
    ),
    "kimi-k3.1": (
        lambda tmp: _words(tmp, _of(MOE_CONFIG, architectures=["KimiK31ForConditionalGeneration"])),
        (f"Kimi K3.1 FPM collection {AISIM}", f"collect with {USE_DYNAMO}"),
    ),
    "experts-that-the-planner-does-not-see": (
        lambda tmp: _words(tmp, _of(DENSE_CONFIG, moe_num_experts=8)),
        ("does not support the topology {'tp': 2", "vLLM finds them", "(--fpm-gpu-counts 1)"),
    ),
    "experts-that-vllm-does-not-see": (
        lambda tmp: _words(
            tmp,
            _of(DENSE_CONFIG, architectures=["DeepseekV32ForCausalLM"]),
            *("--model-cases", str(Path(cli.__file__).parents[1] / "cases/models/DeepseekV32ForCausalLM_cases.yaml")),
        ),
        ("(--model-cases), and in which vLLM finds none",),
    ),
    # The deployment.
    "several-nodes": (
        lambda tmp: _words(tmp, system="gb200", gpus=8),
        ("a cell of more than one node (8 GPUs on gb200", "--fpm-max-gpus 4, or --fpm-gpu-counts", USE_DYNAMO),
    ),
    # What the options ask of the request.
    "real-context-of-a-dense-model": (
        lambda tmp: _words(tmp, "dense", "--fpm-state", "real"),
        ("--fpm-state real is refused for this plan", "a dense model", "Leave the option out: cached prefixes are"),
    ),
    "real-context-without-a-prefix-cache": (
        lambda tmp: _words(tmp, "moe", "--fpm-state", "real", gpus=1),
        ("--fpm-state real is refused for this plan", "on one GPU runs without prefix caching", "--fpm-gpu-counts"),
    ),
    "synthetic-context-of-an-moe-model": (
        lambda tmp: _words(tmp, "moe", "--fpm-state", "synthetic"),
        ("--fpm-state synthetic is refused for this plan", "routing of its tokens", "Leave the option out"),
    ),
    "synthetic-state-of-an-unknown-cache": (
        lambda tmp: _words(
            tmp,
            _of(
                DENSE_CONFIG,
                architectures=["NewHybridForCausalLM"],
                model_type="new",
                layer_types=["mamba", "attention"] * 2,
            ),
            *("--fpm-state", "synthetic"),
        ),
        ("--fpm-state synthetic is refused for this plan", "config.json does not describe the cache"),
    ),
    "fabricated-prefix-of-an-unknown-cache": (
        lambda tmp: _words(
            tmp,
            _of(
                DENSE_CONFIG,
                architectures=["NewHybridForCausalLM"],
                model_type="new",
                layer_types=["mamba", "attention"] * 2,
            ),
            *("--fpm-state", "auto"),
        ),
        ("--fpm-state auto is refused for this plan", "config.json does not describe the cache"),
    ),
    "seeded-context-of-an-moe-model": (
        lambda tmp: _words(tmp, "moe", "--fpm-content", "seeded_token_ids"),
        ("(the field is set by --fpm-content)", "content.source = seeded_token_ids cannot give the real decode"),
    ),
    "option-of-the-collector": (
        lambda tmp: _words(tmp, "dense", "--fpm-engine-option", "observer=execution"),
        (f"--fpm-engine-option observer {AISIM}", "the collector sets it from the plan and the model"),
    ),
    "random-recurrent-state": (
        lambda tmp: _words(tmp, "dense", "--fpm-engine-option", "recurrent_state=random"),
        (f"--fpm-engine-option recurrent_state {AISIM}", "repeat_threshold_tokens and gc_freeze_interval_seconds"),
    ),
    "unknown-option": (
        lambda tmp: _words(tmp, "dense", "--fpm-engine-option", "tokenizer_mode=slow"),
        (f"--fpm-engine-option tokenizer_mode {AISIM}", "the launcher has no such option"),
    ),
    "value-of-an-option": (
        lambda tmp: _words(tmp, "dense", "--fpm-engine-option", "repeat_threshold_tokens=-1"),
        ("(the field is set by --fpm-engine-option)", "repeat_threshold_tokens must be a whole number of at least 0"),
    ),
    "interval-without-its-policy": (
        lambda tmp: _words(tmp, "dense", "--fpm-engine-option", "gc_freeze_interval_seconds=5"),
        ("--fpm-engine-option gc_freeze_interval_seconds is read only", "DYN_FPM_GC_POLICY=freeze of K8sConfig."),
    ),
    # The command in the pod spec.
    **{
        f"pod-{key}": (
            lambda tmp, key=key: _words(
                tmp,
                "dense",
                "--generator-set",
                f'K8sConfig.worker_extra_pod_spec={{"mainContainer": {{"{key}": ["--max-num-seqs=4"]}}}}',
            ),
            (f"K8sConfig.worker_extra_pod_spec.mainContainer sets {key}: ", "Remove it; "),
        )
        for key in ("args", "command")
    },
    # An option of one producer with the other.
    "clock-of-dynamos-worker": (
        lambda tmp: _words(tmp, "dense", "--fpm-timing-source", "host", producer="dynamo"),
        ("--fpm-timing-source selects the clock of AISim's vLLM producer and requires --fpm-vllm-producer aisim",),
    ),
    "request-of-dynamos-worker": (
        lambda tmp: _words(tmp, "dense", "--fpm-content", "dataset_text", producer="dynamo"),
        ("--fpm-content is not supported with --backend vllm and ", "(sglang, vllm with --fpm-vllm-producer aisim)"),
    ),
    "producer-of-sglang": (
        lambda tmp: [("sglang" if word == "vllm" else word) for word in _words(tmp)],
        ("--fpm-vllm-producer is an option of the vLLM backend and is not supported with --backend sglang",),
    ),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_a_plan_is_refused_with_the_option_to_change(tmp_path, monkeypatch, capsys, name):
    # The launch of a runtime probe is read before the plan is made. Nothing of it matters here.
    monkeypatch.setattr(
        "collector.fpm_forward.runtime_probe.load_collection_probe_context", lambda *_asked: {"identity": {}}
    )
    words, parts = REFUSALS[name]
    text = _refusal(capsys, words(tmp_path))
    for part in parts:
        assert part in text
    # A text that sends its reader to the other producer says what that producer needs, and no other text does.
    sends = any(USE_DYNAMO in part for part in parts)
    assert text.endswith("needs a Dynamo vLLM runtime image whose worker has --benchmark-mode") is sends


# The names that a request replaces and that refuse a plan, each with a value and what the text says to do instead. The
# other names of the contract are taken into the request or have no effect (test_fpm_vllm_entries.py).
REFUSED_ENTRIES = {
    "DYN_BENCHMARK_POINTS_FILE": ("/points.json", "give the file by --fpm-benchmark-points-file"),
    **dict.fromkeys(
        (
            "DYN_BENCHMARK_PREFILL_GRANULARITY",
            "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY",
            "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY",
            "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY",
            "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY",
        ),
        ("8", "Remove it."),
    ),
    **dict.fromkeys(
        (
            "DYN_BENCHMARK_COLLECT_IMBALANCED",
            "DYN_FPM_BENCH_COLLECT_IMBALANCED",
            "DYN_BENCHMARK_RANDOMIZE_KDA_STATE",
            "DYN_BENCHMARK_HYBRID_LIVE_STATE",
        ),
        ("true", "Remove it, or set it to 0."),
    ),
    "DYN_FPM_BENCHMARK_OUTPUT_PATH": ("/elsewhere.json", "Remove it; the collector names the result file"),
    "DYN_BENCHMARK_POWER_WINDOW_S": ("2.0", "--fpm-measure-power"),
    "DYN_BENCH_POOL_TAG": ("tag", "Remove it."),
    "DYN_BENCH_GIANT_KV_THRESHOLD": ("1000", "give --fpm-engine-option repeat_threshold_tokens"),
    "DYN_FPM_GC_FREEZE_INTERVAL_S": ("5", "give --fpm-engine-option gc_freeze_interval_seconds"),
    # A window over one flat pool of text. The chains of conversations keep their word.
    "DYN_BENCH_PREFILL_CONTENT": ("sharegpt", "Give one of the two words, or --fpm-content."),
}


@pytest.mark.parametrize("name", REFUSED_ENTRIES)
def test_an_entry_that_no_cell_reads_refuses_the_plan(tmp_path, capsys, name):
    value, way = REFUSED_ENTRIES[name]
    text = _refusal(capsys, _words(tmp_path, "dense", *_entries(**{name: value})))
    assert text.startswith(f"K8sConfig.extra_env sets {name}: ") and way in text


def test_a_context_that_a_cell_must_compute_cannot_be_switched_off_by_an_entry(tmp_path, run, capsys):
    off = _entries(DYN_BENCH_KV_WARMUP="off")
    text = _refusal(capsys, _words(tmp_path, "moe", *off))
    assert text.startswith("K8sConfig.extra_env sets DYN_BENCH_KV_WARMUP: a decode cell of a model with expert layers ")
    assert text.endswith("Remove it, or set it to on.")
    # Where a synthetic context is published, the entry asks for one.
    cells = run(_words(tmp_path, "dense", *off))
    assert json.loads(cells["decode tp"].files["request.json"])["state"]["decode_context"] == "synthetic"


def test_the_pod_spec_holds_none_of_the_names(tmp_path, capsys):
    env = [{"name": name, "value": "1"} for name in contract.RETIRED_ENV_NAMES]
    spec = f"K8sConfig.worker_extra_pod_spec={json.dumps({'mainContainer': {'env': env}})}"
    text = _refusal(capsys, _words(tmp_path, "dense", "--generator-set", spec))
    for name in contract.RETIRED_ENV_NAMES:
        assert f"K8sConfig.worker_extra_pod_spec.mainContainer.env sets {name}: " in text
    assert "as an entry of K8sConfig.extra_env" in text


def test_the_shell_of_a_slurm_campaign_holds_none_of_the_names(tmp_path, monkeypatch, capsys):
    for name in contract.RETIRED_ENV_NAMES:
        monkeypatch.setenv(name, "1")
    # On Kubernetes no cell inherits the environment of the collector.
    assert _plan(capsys, _words(tmp_path))["cells"]
    text = _refusal(capsys, _words(tmp_path, "dense", *SLURM))
    refused = re.findall(r"the environment of the collector sets (\w+): ", text)
    assert len(refused) == len(set(refused)) == 28
    assert text.count("Unset it before the collector is started") == 28
    for name in refused:
        monkeypatch.delenv(name)
    assert _plan(capsys, _words(tmp_path, "dense", *SLURM))["cells"]


def test_a_cell_off_slurm_names_its_image(tmp_path, monkeypatch, capsys):
    """Held when a cell is rendered, before anything of it is scheduled."""
    monkeypatch.setattr(runner, "_cell_runner", None)
    places = ("--checkpoint-dir", str(tmp_path / "checkpoint"), "--fpm-artifact-root", str(tmp_path / "artifacts"))
    assert cli.main([*_words(tmp_path, image=None), *places]) == 1
    text = capsys.readouterr().err
    assert "K8sConfig.k8s_image must name the vLLM image of the cell" in text and "--generator-set" in text


# ---------------------------------------------------------------------------------------------------------------
# The clock
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("release", "given", "word"),
    [
        ("0.33.0", None, "host"),
        ("0.34.0", None, "host"),
        ("0.34.0", "auto", "host"),
        ("0.34.0", "host", "host"),
        # A pre-release of the first release with the timing does not count as that release.
        ("0.35.0rc1", "auto", "host"),
        ("0.35.0", None, "cuda-event"),
        ("0.35.0", "auto", "cuda-event"),
        ("0.35.0", "cuda-event", "cuda-event"),
        ("0.35.0", "host", "host"),
        ("0.36.0", "auto", "cuda-event"),
    ],
)
def test_the_clock_of_a_plan_is_the_one_of_its_requests_and_of_its_rows(tmp_path, run, capsys, release, given, word):
    option = () if given is None else ("--fpm-timing-source", given)
    words = _words(tmp_path, "dense", *option, release=release)

    document = _plan(capsys, words)
    clocks = {json.loads(cell.files["request.json"])["measurement"]["clock"] for cell in run(words).values()}

    assert document["options"]["timing_source"] == word
    clock = {"host": "host", "cuda-event": "gpu"}[word]
    assert clocks == {clock}
    # The pod turns the word of the request back into the one of vLLM's timing.
    assert vllmbench_rules.CLOCK_WORDS[clock] == word
    # The rows that this clock gives carry the one policy that the plan admits in a published pair.
    metric = {"host": "wall_time", "gpu": "gpu_time"}[clock]
    published = BACKENDS["vllm"].published_measurement(SimpleNamespace(measurement_metric=metric))
    assert published.metric == metric
    policies = {"host": "dynamo_native_single_sample_v1", "gpu": "vllm_selfbench_ar_model_step_cuda_v1"}
    assert published.measurement_policy == policies[clock]
    plan = SimpleNamespace(options=SimpleNamespace(timing_source=document["options"]["timing_source"]))
    for name, policy in policies.items():
        if name == clock:
            database._validate_committed_clock({"measurement_policy": policy}, plan)
        else:
            with pytest.raises(ValueError, match=rf"which freezes '{word}' \(--fpm-timing-source\)"):
                database._validate_committed_clock({"measurement_policy": policy}, plan)


@pytest.mark.parametrize("release", ["0.33.0", "0.34.0", "0.35.0rc1"])
def test_the_gpu_clock_is_refused_on_a_release_without_it(tmp_path, capsys, release):
    words = _words(tmp_path, "dense", "--fpm-timing-source", "cuda-event", release=release)
    assert _refusal(capsys, words) == (
        f"--fpm-timing-source cuda-event is not supported on vLLM {release}: vLLM's GPU iteration timing starts with "
        "release 0.35.0, so every cell of the plan would fail in its pod; leave --fpm-timing-source out, or give "
        "--fpm-timing-source host"
    )


def test_the_clock_is_part_of_the_identity_of_a_plan_and_of_no_cell(tmp_path, capsys):
    plans = {
        given: _plan(capsys, _words(tmp_path, "dense", "--fpm-timing-source", given))
        for given in ("auto", "cuda-event", "host")
    }
    assert plans["auto"]["sha256"] == plans["cuda-event"]["sha256"] != plans["host"]["sha256"]
    assert plans["auto"]["cells"] == plans["host"]["cells"]
