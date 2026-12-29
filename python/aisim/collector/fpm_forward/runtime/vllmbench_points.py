# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/benchmark_points.py at 77723136624bbcb3270725443f9026dcd6f45d27, and
# components/src/dynamo/vllm/benchmark_additional_config.py at 53aada6332a98ca895dee588ca115710dc834f0e (class
# ``BenchmarkAdditionalConfig`` and function ``get_benchmark_config``). See THIRD_PARTY_NOTICES.md.

"""Point schema, shared constants and the config carrier of AISim's vLLM self-benchmark.

This module runs inside the vLLM pod, where AISim is not installed: standard library and ``pydantic`` only, and
no import of vLLM or of another ``vllmbench_*`` module, so the launcher can read the constants and validate a
points manifest before any engine process exists.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

BenchmarkMode = Literal["prefill", "decode", "agg"]
BENCHMARK_MODES: tuple[BenchmarkMode, ...] = ("prefill", "decode", "agg")

# Clock of the measured iteration time: vLLM's CUDA-event iteration timing when it is available (``auto``), that
# timing or a failed run (``cuda-event``), or the host clock of the scheduler process (``host``).
BenchmarkTimingSource = Literal["auto", "cuda-event", "host"]
BENCHMARK_TIMING_SOURCES: tuple[BenchmarkTimingSource, ...] = ("auto", "cuda-event", "host")

# Class paths vLLM resolves by qualified name in the EngineCore and worker processes it spawns. The runtime
# files lie flat in one directory there, so the module part is the bare file name. They are literals, not
# imports: importing ``vllmbench_worker`` starts the GC policy in the importing process when DYN_FPM_GC_POLICY
# is set.
BENCHMARK_SCHEDULER = "vllmbench_scheduler.VllmBenchScheduler"
BENCHMARK_WORKER_EXTENSION = "vllmbench_worker.FpmBenchmarkWorkerExtension"
GC_WORKER_EXTENSION = "vllmbench_worker.FpmGcWorkerExtension"

RANDOM_KDA_REQUEST_PREFIX = "__bench_random_kda_"
RANDOM_KDA_WORKER = "vllmbench_worker.BenchmarkWorker"
RANDOM_KDA_BOUND = 0.01
RANDOM_KDA_POLICY = "uniform-request-layer-rank-v1"


class BenchmarkAdditionalConfig(dict[str, Any]):
    """vLLM's ``additional_config`` with the benchmark config beside its entries, not among them.

    vLLM keys its compile cache and its FlashInfer autotune cache by the entries. The benchmark config holds the
    output path and the points of a run: as an entry it made vLLM compile the same engine again for every run.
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


class _PointCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    batch_size: int = Field(gt=0)


class PartitionSpec(BaseModel):
    """How a point's totals are spread across its requests.

    The default -- omitting the field entirely -- is the historical equal
    split. A rung instead raises ``high_count`` requests by ``fraction`` and
    lets the rest absorb the deficit, holding the totals exactly fixed.

    Which axis is perturbed matters: ``axis="new"`` varies the freshly
    computed tokens at a fixed KV read, ``axis="kv"`` does the reverse. Work
    models whose per-request cost is linear along the untouched axis see that
    axis's contribution cancel, which is what makes a single rung solve a
    single coefficient.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    # "both" perturbs the new-token and KV axes together, which is what
    # real traffic does; the single-axis values exist to isolate one work
    # term at a time during calibration.
    axis: Literal["new", "kv", "both"]
    high_count: int = Field(gt=0)
    fraction: float = Field(gt=0.0, lt=1.0)


class PrefillPointCandidate(_PointCandidate):
    total_prefill_tokens: int = Field(gt=0)
    total_kv_read_tokens: int = Field(ge=0)
    # None means the equal split; schema_version 1 manifests never set it.
    partition: PartitionSpec | None = None
    # Explicit ``(new_tokens, kv_read_tokens)`` per request, in order.
    #
    # A PartitionSpec describes a spread by its shape, which is enough when the
    # spread is the point. It is not enough for regime calibration: those rows
    # are solved from an inequality on every request -- one group pinned exactly
    # at ``topk + 1`` or at a launch-bound floor, the integer remainder placed on
    # whichever side the regime leaves headroom on -- and a fraction cannot
    # express any of that. Rounding it into a fraction moves a row across the
    # bound and silently changes which kernel the batch measures.
    # ``list[list[int]]`` rather than tuples: the model is strict and JSON has
    # no tuple, so a tuple annotation would reject every real manifest.
    rows: list[list[int]] | None = None

    @model_validator(mode="after")
    def validate_totals(self) -> PrefillPointCandidate:
        if self.total_prefill_tokens < self.batch_size:
            raise ValueError("total_prefill_tokens must be at least batch_size")
        if self.rows is None and 0 < self.total_kv_read_tokens < self.batch_size:
            raise ValueError("total_kv_read_tokens must be zero or at least batch_size")
        if self.rows is not None:
            if self.partition is not None:
                raise ValueError("rows and partition are mutually exclusive")
            if any(len(row) != 2 for row in self.rows):
                raise ValueError("every row must be [new_tokens, kv_read_tokens], two entries")
            if len(self.rows) != self.batch_size:
                raise ValueError(f"rows has {len(self.rows)} entries, batch_size is {self.batch_size}")
            if any(new_tokens < 1 for new_tokens, _ in self.rows):
                raise ValueError("every row must carry at least one new token")
            if any(kv_read < 0 for _, kv_read in self.rows):
                raise ValueError("kv read tokens cannot be negative")
            # The label is a difference against the equal-length batch with the
            # SAME totals, so a manifest whose rows drift from its own totals
            # would be measuring the extra tokens as well as the spread.
            new_total = sum(new_tokens for new_tokens, _ in self.rows)
            kv_total = sum(kv_read for _, kv_read in self.rows)
            if new_total != self.total_prefill_tokens:
                raise ValueError(
                    f"rows sum to {new_total} new tokens, total_prefill_tokens is {self.total_prefill_tokens}"
                )
            if kv_total != self.total_kv_read_tokens:
                raise ValueError(
                    f"rows sum to {kv_total} kv read tokens, total_kv_read_tokens is {self.total_kv_read_tokens}"
                )
        if self.partition is not None:
            if self.batch_size < 2:
                raise ValueError("partition requires batch_size >= 2")
            if self.partition.high_count >= self.batch_size:
                raise ValueError("partition.high_count must be less than batch_size")
            if self.partition.axis in ("kv", "both") and self.total_kv_read_tokens == 0:
                raise ValueError(f'partition axis "{self.partition.axis}" requires total_kv_read_tokens > 0')
        return self


class DecodePointCandidate(_PointCandidate):
    total_kv_read_tokens: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_totals(self) -> DecodePointCandidate:
        if self.total_kv_read_tokens < self.batch_size:
            raise ValueError("total_kv_read_tokens must be at least batch_size")
        return self


class BenchmarkPoints(BaseModel):
    """Versioned, ordered benchmark-point manifest."""

    model_config = ConfigDict(extra="forbid", strict=True)

    # v1: totals only, always split evenly.
    # v2: prefill points may carry an explicit PartitionSpec.
    # v3: prefill points may carry explicit per-request rows.
    schema_version: int = Field(strict=True, ge=1, le=3)
    prefill: list[PrefillPointCandidate]
    decode: list[DecodePointCandidate]

    @model_validator(mode="after")
    def validate_schema_version(self) -> BenchmarkPoints:
        if self.schema_version < 2 and any(point.partition is not None for point in self.prefill):
            raise ValueError("partition requires schema_version >= 2")
        if self.schema_version < 3 and any(point.rows is not None for point in self.prefill):
            raise ValueError("rows requires schema_version >= 3")
        return self


def load_benchmark_points_file(path: str) -> BenchmarkPoints:
    """Load and validate a benchmark manifest before workers start."""

    try:
        return BenchmarkPoints.model_validate_json(Path(path).read_bytes())
    except Exception as error:
        raise ValueError(f"--benchmark-points-file {path!r}: {error}") from error
