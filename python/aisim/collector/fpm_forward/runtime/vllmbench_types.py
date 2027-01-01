# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/instrumented_scheduler.py at 77723136624bbcb3270725443f9026dcd6f45d27:
# the reason stamps, the KV-manager helpers and the benchmark dataclasses. ``BenchmarkConfig`` is new. See
# THIRD_PARTY_NOTICES.md.

"""Dataclasses and KV-manager helpers of AISim's vLLM self-benchmark scheduler.

This module runs inside the vLLM pod, in the EngineCore process, where AISim is not installed: standard library,
the contract module and the sibling modules ``vllmbench_fpm`` and ``vllmbench_kv_groups`` by flat name, and vLLM.
``vllmbench_scheduler`` and ``vllmbench_sync`` import their shared names from here.

Contents
    - KV-manager helpers that work on both vLLM KV APIs;
    - ``BenchmarkConfig``, the object the launcher hands to the scheduler;
    - ``BenchmarkPoint``, one planned point, with its content key and its digest;
    - the warm-up record, the results of the attention-DP rounds and the attention-DP capacity envelope.
"""

from __future__ import annotations

import enum
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import msgspec
import selfbench_contract as contract
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

try:
    # vLLM <= 0.34.0rc1.dev5xx: one spec class per attention allocation policy.
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
except ImportError:
    # Newer vLLM: the allocation policy moved from the spec class to the group's
    # manager (KVCacheGroup.manager_cls / manager_config), and a group holds a
    # per-layer spec dict instead of one kv_cache_spec.
    FullAttentionSpec = SlidingWindowSpec = None

from vllmbench_fpm import ScheduledRequestMetrics
from vllmbench_kv_groups import kv_group_is_state as _kv_group_is_state
from vllmbench_kv_groups import kv_group_specs as _kv_group_specs


def _kv_group_policy(group: Any) -> str:
    """'full', 'window' (a finite window), 'state' or 'other' for one group."""
    if _kv_group_is_state(group):
        return "state"
    spec = getattr(group, "kv_cache_spec", None)
    if spec is not None and FullAttentionSpec is not None:
        if isinstance(spec, SlidingWindowSpec):
            return "window" if spec.sliding_window > 0 else "other"
        return "full" if isinstance(spec, FullAttentionSpec) else "other"
    if getattr(group, "sliding_window_reach", 0) > 0:
        # Only SlidingWindowManager and its subclasses report a reach.
        return "window"
    manager_cls = getattr(group, "manager_cls", None)
    if isinstance(manager_cls, type) and issubclass(manager_cls, FullAttentionManager):
        # Subclasses (RSWAManager, SinkFullAttentionManager) count as full, as
        # their FullAttentionSpec subclasses did on older vLLM.
        return "full"
    return "other"


def _kv_manager_group(manager: Any, kv_cache_config: Any) -> Any:
    """The KV cache group a single-type manager allocates for (newer vLLM)."""
    group_id = getattr(manager, "kv_cache_group_id", None)
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
    if isinstance(group_id, int) and 0 <= group_id < len(groups):
        return groups[group_id]
    return None


def _kv_manager_specs(manager: Any, kv_cache_config: Any) -> list[Any]:
    """The layer specs a single-type manager allocates for, on either vLLM KV API:
    older managers hold one kv_cache_spec, newer ones a kv_cache_group_id."""
    spec = getattr(manager, "kv_cache_spec", None)
    if spec is not None:
        return [spec]
    group = _kv_manager_group(manager, kv_cache_config)
    return _kv_group_specs(group) if group is not None else []


def _kv_manager_checkpoint_blocks(manager: Any) -> int:
    """Mamba prefill checkpoint blocks: on the spec in older vLLM, in the manager's
    policy params in newer vLLM."""
    spec = getattr(manager, "kv_cache_spec", None)
    if spec is not None:
        return getattr(spec, "num_prefill_checkpoint_blocks", 0)
    params = getattr(getattr(manager, "manager_config", None), "params", None)
    return getattr(params, "num_prefill_checkpoint_blocks", 0)


def _kv_manager_mamba_cache_mode(manager: Any) -> str | None:
    """Resolve Mamba prefix-caching mode across vLLM 0.34 (mamba_cache_mode) and 0.35+ (manager_config.params)."""
    mode = getattr(manager, "mamba_cache_mode", None)
    if mode is not None or getattr(manager, "kv_cache_spec", None) is not None:
        return mode
    params = getattr(getattr(manager, "manager_config", None), "params", None)
    caching = getattr(params, "enable_prefix_caching", None)
    if isinstance(caching, bool):
        return "align" if caching else "none"
    return None


def recurrent_shadow_range(context: int, headroom: int, block_size: int) -> tuple[int, int]:
    """State-table positions read/written by admission and its steady steps.

    Keep the state preceding the first query as well as every write position.
    Earlier entries are null placeholders, not allocated token-history pages.
    """
    first = max(0, (context - 1) // block_size)
    end = (context + 1 + headroom + block_size - 1) // block_size
    return first, end


# ---------------------------------------------------------------------------
# Benchmark mode dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkConfig:
    """What the launcher hands to the scheduler of every rank: the attribute ``benchmark`` of
    ``vllmbench_points.BenchmarkAdditionalConfig``."""

    # The id of the run, which the driver made.
    run_id: str
    # The request of the run with every default filled in.
    request: dict[str, Any]
    # When the time budget ends, in CLOCK_MONOTONIC seconds.
    deadline: float
    # The folder of the reports, an absolute path.
    reports: str
    # The timing source, a word of ``vllmbench_timing``.
    clock: str
    # Why the launcher took the host clock, or None. The text replaces the scheduler's own reason.
    clock_reason: str | None
    # The dataset file the launcher resolved (path, sha256, url, downloaded, cache_dir), or None.
    dataset: dict[str, Any] | None
    # ``{"reason", "text"}`` of a dataset that could not be had. It ends a run that needs the dataset.
    dataset_problem: dict[str, Any] | None
    # The endpoint of the attention-DP synchronizer, or None for one rank.
    sync_endpoint: str | None
    # ``{"policy", "freeze_interval_seconds"}`` for the EngineCore process.
    gc: dict[str, Any]

    @classmethod
    def from_dict(cls, benchmark: object) -> BenchmarkConfig:
        """The config of a ``benchmark`` object. A key that is missing or unknown raises ``ValueError``."""
        if not isinstance(benchmark, Mapping):
            raise ValueError(f"benchmark: must be an object, is {type(benchmark).__name__}")
        names = [member.name for member in fields(cls)]
        unknown = sorted(str(key) for key in benchmark if key not in names)
        missing = [name for name in names if name not in benchmark]
        if unknown or missing:
            raise ValueError(f"benchmark: must have exactly the keys {names}; missing {missing}, unknown {unknown}")
        return cls(**benchmark)


class _BenchPhase(enum.Enum):
    IDLE = "idle"
    # The plan is reported and the launcher has not released the run yet.
    HOLD = "hold"
    WARMUP = "warmup"
    PREFILL_SWEEP = "prefill_sweep"
    DECODE_SWEEP = "decode_sweep"
    DONE = "done"


EAGER_WARMUP_REASON = "eager_warmup"
# Prefill provenance stamps: how a point that reads past KV got that KV.
PREFILL_REAL_SEED_REASON = contract.REAL_STATE_STAMPS[contract.PHASE_PREFILL]
PREFILL_FAKE_PREFIX_REASON = contract.SYNTHETIC_STATE_STAMPS[contract.PHASE_PREFILL]


@dataclass
class BenchmarkPoint:
    """A point as the plan holds it, in the plan's key order. ``asdict`` gives the planned dict back."""

    point_type: str  # "prefill" or "decode"
    benchmark_id: int = 0
    batch_size: int = 1
    total_prefill_tokens: int = 0
    total_kv_read_tokens: int = 0
    sample_reasons: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, planned: Mapping[str, Any]) -> BenchmarkPoint:
        """The point of a planned dict. Its reasons are a copy: the scheduler appends the stamp to them."""
        return cls(**{**planned, "sample_reasons": list(planned["sample_reasons"])})


_POINT_KEYS = tuple(member.name for member in fields(BenchmarkPoint))


def benchmark_content_point_key(point: Mapping[str, Any]) -> str:
    """Content coordinates, independent of grid numbering and provenance labels."""
    payload = {
        "point_type": point["point_type"],
        "batch_size": point["batch_size"],
        "total_prefill_tokens": point["total_prefill_tokens"],
        "total_kv_read_tokens": point["total_kv_read_tokens"],
        # Always null: every point splits its totals evenly. The keys stay, because the digest chooses the
        # prompts of a point, and with other prompts its times could not be compared with those of older runs.
        "partition": None,
        "rows": None,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass
class _BenchmarkWarmupEvidence:
    kind: str
    requested_shape: dict
    forward_index_start: int | None
    completed_points_before: int
    status: str = "running"
    validation: dict = field(default_factory=lambda: {"status": "not_performed", "reason": None})
    forward_index_end: int | None = None
    observed_forward_count: int = 0
    first_scheduled_requests: ScheduledRequestMetrics | None = None
    last_scheduled_requests: ScheduledRequestMetrics | None = None

    def as_dict(self) -> dict[str, Any]:
        """The record as JSON data, for ``warmup_records`` of the ``end`` payload."""
        return msgspec.to_builtins(asdict(self))


def _bench_observed_cudagraph(stats: Any | None) -> dict[str, Any] | None:
    """The graph dispatch vLLM reported for a pass, in the form of ``vllmbench_record.pass_record``, or None.

    It is copied and never inferred from the point: a vLLM that exposes only a part of the structure does not
    establish which graph ran.
    """
    try:
        return {
            "mode": stats.runtime_mode,
            "unpadded_tokens": stats.num_unpadded_tokens,
            "padded_tokens": stats.num_padded_tokens,
            "paddings": stats.num_paddings,
        }
    except AttributeError:
        return None


@dataclass
class _BenchmarkGroupResult:
    rank_results: list[dict]
    stop_requested: bool
    # Why GPU iteration timing is invalid on some rank of the group, with that rank named, or None.
    gpu_timing_invalid: str | None = None


@dataclass
class _BenchmarkStageRound:
    """Group view of one warm-up stage round (``_BenchmarkSynchronizer.stage_round``).

    ``all_done`` once every rank has closed its build for the rung; ``ok`` is
    then the group verdict (every rank's local outcome ok), else None.
    """

    all_done: bool
    ok: bool | None


@dataclass(frozen=True)
class _BenchmarkCapacityEnvelope:
    """Rank-local limits that affect synthetic benchmark grid feasibility."""

    max_model_len: int
    max_num_scheduled_tokens: int
    max_num_running_reqs: int
    usable_blocks_without_watermark: int
    usable_blocks_with_watermark: int
    grid_invariants_digest: str
    # Whether this rank times its steps with vLLM's GPU iteration records. Each rank decides that from its own
    # vLLM and engine config, and a rank that does takes flush steps that a rank on the host clock does not
    # take, so a group times on the GPU only when every rank does.
    gpu_timing_enabled: bool
    # In the common envelope: the lowest rank without GPU timing, or None. A rank that had GPU timing names
    # it when it gives GPU timing up for the group.
    gpu_timing_off_rank: int | None = None

    @classmethod
    def from_dict(cls, payload: object) -> _BenchmarkCapacityEnvelope:
        if not isinstance(payload, dict):
            raise RuntimeError("attention-DP benchmark capacity must be an object")
        positive_fields = (
            "max_model_len",
            "max_num_scheduled_tokens",
            "max_num_running_reqs",
        )
        nonnegative_fields = (
            "usable_blocks_without_watermark",
            "usable_blocks_with_watermark",
        )
        values: dict[str, int] = {}
        for name in positive_fields:
            value = payload.get(name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise RuntimeError(f"attention-DP benchmark capacity has invalid {name}={value!r}")
            values[name] = value
        for name in nonnegative_fields:
            value = payload.get(name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise RuntimeError(f"attention-DP benchmark capacity has invalid {name}={value!r}")
            values[name] = value
        digest = payload.get("grid_invariants_digest")
        if not isinstance(digest, str) or len(digest) != 64:
            raise RuntimeError("attention-DP benchmark capacity has invalid grid invariants digest")
        gpu_timing_enabled = payload.get("gpu_timing_enabled")
        if not isinstance(gpu_timing_enabled, bool):
            raise RuntimeError(f"attention-DP benchmark capacity has invalid gpu_timing_enabled={gpu_timing_enabled!r}")
        off_rank = payload.get("gpu_timing_off_rank")
        if off_rank is not None and (not isinstance(off_rank, int) or isinstance(off_rank, bool) or off_rank < 0):
            raise RuntimeError(f"attention-DP benchmark capacity has invalid gpu_timing_off_rank={off_rank!r}")
        return cls(
            max_model_len=values["max_model_len"],
            max_num_scheduled_tokens=values["max_num_scheduled_tokens"],
            max_num_running_reqs=values["max_num_running_reqs"],
            usable_blocks_without_watermark=values["usable_blocks_without_watermark"],
            usable_blocks_with_watermark=values["usable_blocks_with_watermark"],
            grid_invariants_digest=digest,
            gpu_timing_enabled=gpu_timing_enabled,
            gpu_timing_off_rank=off_rank,
        )

    @classmethod
    def common(cls, capacities: Sequence[_BenchmarkCapacityEnvelope]) -> _BenchmarkCapacityEnvelope:
        """The envelope every rank of the group can run. ``capacities`` stand in rank order.

        Ranks that differ in GPU timing would fall out of step at the first flush step and end in a
        synchronization timeout that says nothing about the clock. Such a group runs on the host clock: the
        common envelope says that GPU timing is off and names the lowest rank without it, and every rank that
        had GPU timing gives it up before the first step (``VllmBenchScheduler._bench_gpu_follow_group``), or
        fails there when the run requires it.
        """
        if not capacities:
            raise RuntimeError("attention-DP benchmark has no capacity reports")
        gpu_timing = [capacity.gpu_timing_enabled for capacity in capacities]
        invariant_digests = {capacity.grid_invariants_digest for capacity in capacities}
        if len(invariant_digests) != 1:
            raise RuntimeError("attention-DP benchmark grid invariants differ across ranks")
        return cls(
            max_model_len=min(capacity.max_model_len for capacity in capacities),
            max_num_scheduled_tokens=min(capacity.max_num_scheduled_tokens for capacity in capacities),
            max_num_running_reqs=min(capacity.max_num_running_reqs for capacity in capacities),
            usable_blocks_without_watermark=min(capacity.usable_blocks_without_watermark for capacity in capacities),
            usable_blocks_with_watermark=min(capacity.usable_blocks_with_watermark for capacity in capacities),
            grid_invariants_digest=capacities[0].grid_invariants_digest,
            gpu_timing_enabled=all(gpu_timing),
            gpu_timing_off_rank=None if all(gpu_timing) else gpu_timing.index(False),
        )


def _benchmark_point_digest(point: Mapping[str, Any]) -> str:
    """The digest that attention-DP ranks compare, over the six keys of the planned point.

    The stamp the scheduler adds to ``sample_reasons`` stays out, so the digest of a point is the same before and
    after its cached state was prepared.
    """
    planned = {name: point[name] for name in _POINT_KEYS}
    planned["sample_reasons"] = [name for name in point["sample_reasons"] if name not in contract.STATE_STAMPS]
    return hashlib.sha256(json.dumps(planned, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
