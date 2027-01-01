# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/benchmark_points.py at 77723136624bbcb3270725443f9026dcd6f45d27 (the constants of the
# random recurrent state), and components/src/dynamo/vllm/benchmark_additional_config.py at
# 53aada6332a98ca895dee588ca115710dc834f0e (class ``BenchmarkAdditionalConfig`` and function
# ``get_benchmark_config``). See THIRD_PARTY_NOTICES.md.

"""Shared constants and the config carrier of AISim's vLLM self-benchmark.

This module runs inside the vLLM pod, where AISim is not installed: standard library only, and no import of vLLM
or of another ``vllmbench_*`` module, so the launcher reads the constants before any engine process exists.
"""

from __future__ import annotations

from typing import Any

# Class paths vLLM resolves by qualified name in the EngineCore and worker processes it spawns. The runtime
# files lie flat in one directory there, so the module part is the bare file name. They are literals, not
# imports: importing ``vllmbench_worker`` starts the GC policy in the importing process when ``ENV_GC_POLICY``
# asks for it.
BENCHMARK_SCHEDULER = "vllmbench_scheduler.VllmBenchScheduler"
BENCHMARK_WORKER_EXTENSION = "vllmbench_worker.FpmBenchmarkWorkerExtension"

# The GC policy of the model workers, which the launcher sets for the processes vLLM starts: ``default`` or
# ``freeze``, and for ``freeze`` the seconds between two ticks. The names are the benchmark's own and stay outside
# vLLM's ``VLLM_`` prefix.
ENV_GC_POLICY = "VLLMBENCH_GC_POLICY"
ENV_GC_FREEZE_INTERVAL = "VLLMBENCH_GC_FREEZE_INTERVAL_S"

# The prompt length of the global warm-up, which runs before the first point.
GLOBAL_WARMUP_PROMPT_TOKENS = 256

RANDOM_KDA_REQUEST_PREFIX = "__bench_random_kda_"
RANDOM_KDA_WORKER = "vllmbench_worker.BenchmarkWorker"
RANDOM_KDA_BOUND = 0.01
RANDOM_KDA_POLICY = "uniform-request-layer-rank-v1"


class BenchmarkAdditionalConfig(dict[str, Any]):
    """vLLM's ``additional_config`` with the benchmark config beside its entries, not among them.

    vLLM keys its compile cache and its FlashInfer autotune cache by the entries. The benchmark config holds the
    request and the report folder of a run: as an entry it would make vLLM compile the engine again for every run.
    The attribute reaches the scheduler in EngineCore, which gets a pickled copy of the config. A copy that vLLM
    builds with ``replace()`` has the entries alone.
    """

    def __init__(self, additional_config: dict[str, Any], benchmark: dict[str, Any]) -> None:
        super().__init__(additional_config)
        self.pop("benchmark", None)
        self.benchmark = benchmark


def get_benchmark_config(additional_config: dict[str, Any]) -> Any:
    """The benchmark config that ``additional_config`` carries, or None. A plain dict holds it as an entry."""
    if isinstance(additional_config, BenchmarkAdditionalConfig):
        return additional_config.benchmark
    return additional_config.get("benchmark")
