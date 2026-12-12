# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/instrumented_scheduler.py at 77723136624bbcb3270725443f9026dcd6f45d27:
# the constants, the engine provenance helpers, the benchmark dataclasses and the grid axis helpers. The
# serving FPM publisher and the power window are removed. See THIRD_PARTY_NOTICES.md.

"""Constants, dataclasses and helpers of AISim's vLLM self-benchmark scheduler.

This module runs inside the vLLM pod, in the EngineCore process, where AISim is not installed: standard library,
the sibling modules ``vllmbench_artifact``, ``vllmbench_fpm``, ``vllmbench_points`` and ``vllmbench_kv_groups`` by
flat name, and what a stock vLLM image has. ``vllmbench_scheduler`` and ``vllmbench_sync`` import their shared
names from here.

Contents
    - the environment variable names the scheduler reads, and the identity of this producer (``PRODUCER_NAME``,
      ``TESTED_VERSIONS``, ``bench_producer_block``);
    - engine provenance for the rank artifact (``_bench_capture_engine`` and its helpers), read from the vLLM
      config in the EngineCore process;
    - KV-manager helpers that work on both vLLM KV APIs;
    - the benchmark dataclasses: ``BenchmarkConfig``, ``BenchmarkPoint``, the point results, the warm-up record
      and the attention-DP capacity envelope;
    - the partition and grid-axis helpers.
"""

from __future__ import annotations

import enum
import hashlib
import json
import logging
import platform
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import vllm
import vllm.envs as vllm_envs
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

try:
    # vLLM <= 0.34.0rc1.dev5xx: one spec class per attention allocation policy.
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
except ImportError:
    # Newer vLLM: the allocation policy moved from the spec class to the group's
    # manager (KVCacheGroup.manager_cls / manager_config), and a group holds a
    # per-layer spec dict instead of one kv_cache_spec.
    FullAttentionSpec = SlidingWindowSpec = None

from vllmbench_artifact import (  # noqa: F401  (re-exported: the scheduler and the tests read them from here)
    ARTIFACT_FORMAT,
    ENV_FPM_BENCHMARK_OUTPUT_PATH,
    PRODUCER_NAME,
    TESTED_VERSIONS,
)
from vllmbench_fpm import ScheduledRequestMetrics
from vllmbench_kv_groups import kv_group_is_state as _kv_group_is_state
from vllmbench_kv_groups import kv_group_specs as _kv_group_specs
from vllmbench_points import BENCHMARK_SCHEDULER, BenchmarkMode, BenchmarkTimingSource, PrefillPointCandidate

# A child of vLLM's logger. vLLM configures only its own logger tree in the EngineCore and worker processes, so a
# logger outside that tree would drop every INFO line of the benchmark there.
logger = logging.getLogger(f"vllm.{__name__}")

DEFAULT_FPM_PORT = 20380
ENV_FPM_PORT = "DYN_FORWARDPASS_METRIC_PORT"
ENV_FPM_BENCH_COLLECT_IMBALANCED = "DYN_FPM_BENCH_COLLECT_IMBALANCED"
ENV_BENCH_CONTENT_SEED = "DYN_BENCH_CONTENT_SEED"
EPHEMERAL_PORT_RANGE_PATH = "/proc/sys/net/ipv4/ip_local_port_range"

# Rank artifact schema.
BENCHMARK_RESULT_SCHEMA_VERSION = 2

# ``PRODUCER_NAME``, ``ARTIFACT_FORMAT``, ``TESTED_VERSIONS`` and ``ENV_FPM_BENCHMARK_OUTPUT_PATH`` have their
# one definition in ``vllmbench_artifact``, which the launcher reads too.


def _utc_now_rfc3339() -> str:
    # ``datetime.UTC`` needs Python 3.11; a vLLM image may run 3.10.
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")  # noqa: UP017


# ---------------------------------------------------------------------------
# Engine provenance for the self-benchmark artifact
# ---------------------------------------------------------------------------

# Default substituted for indexer_kv_dtype="auto" by the DeepSeek sparse
# indexer (vllm/v1/attention/backends/mla/indexer.py: dsa_indexer_uses_fp4
# calls resolve_indexer_kv_dtype("fp8")). MiniMax M3 uses "bf16"; recording
# the DeepSeek default is the useful case and the raw field is recorded too.
_INDEXER_KV_DTYPE_DEFAULT = "fp8"

# Sparse-indexer topology, read off hf_config when the model has an indexer.
_INDEXER_FIELDS = ("index_topk", "index_n_heads", "index_head_dim")

# JSON-safe scalars of vllm_config.speculative_config. The nested
# *_model_config / *_parallel_config attributes must never be serialised.
_SPECULATIVE_FIELDS = (
    "method",
    "model",
    "num_speculative_tokens",
    "draft_tensor_parallel_size",
)


def _json_safe(value: Any) -> Any:
    """Coerce a vLLM config value into something ``json.dump`` accepts.

    Enums become ``.name``: a plain ``Enum`` is not serialisable at all
    (``AttentionBackendEnum``, ``CUDAGraphMode``) and an ``IntEnum`` would
    silently become a bare integer (``KVQuantMode``). Dataclasses become
    dicts, ``torch`` dtypes become their short name (vLLM's own convention).
    Sets/frozensets become sorted lists -- hash order is per-process, and
    the cross-rank merge needs a deterministic order, not hash order --
    falling back to sorting by ``str()`` when the elements are not mutually
    comparable. numpy/torch scalars go through ``.item()`` before the
    ``str()`` fallback, and anything else falls back to ``str()``.
    """
    if isinstance(value, enum.Enum):
        return value.name
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        safe_items = [_json_safe(item) for item in value]
        try:
            return sorted(safe_items)
        except TypeError:
            return sorted(safe_items, key=str)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {member.name: _json_safe(getattr(value, member.name, None)) for member in fields(value)}
    to_scalar = getattr(value, "item", None)
    if callable(to_scalar):
        try:
            return _json_safe(to_scalar())
        except Exception:
            logger.debug("Could not convert value via .item()", exc_info=True)
    return str(value).removeprefix("torch.")


def _bench_engine_attention(attention_config: Any, hf_config: Any) -> dict[str, Any]:
    """Attention facts the engine-core process can read.

    Only *requested* values exist here: vLLM resolves the attention backend
    inside the model workers and never writes it back into the config, so the
    ``*_resolved`` fields stay None in the artifact; the launcher's worker
    probe records the resolved values in a sidecar file instead.
    """
    indexer = {
        name: _json_safe(getattr(hf_config, name, None))
        for name in _INDEXER_FIELDS
        if getattr(hf_config, name, None) is not None
    }
    indexer_kv_dtype = None
    resolve = getattr(attention_config, "resolve_indexer_kv_dtype", None)
    if indexer and callable(resolve):
        try:
            indexer_kv_dtype = _json_safe(resolve(_INDEXER_KV_DTYPE_DEFAULT))
        except Exception:
            indexer_kv_dtype = None
            logger.debug(
                "Could not resolve indexer_kv_dtype for engine provenance",
                exc_info=True,
            )
    per_kind = getattr(attention_config, "backend_per_kind", None) or {}
    block: dict[str, Any] = {
        "backend_requested": _json_safe(getattr(attention_config, "backend", None)),
        "backend_per_kind": {str(kind): _json_safe(backend) for kind, backend in per_kind.items()},
        "mla_prefill_backend_requested": _json_safe(getattr(attention_config, "mla_prefill_backend", None)),
        "flash_attn_version": _json_safe(getattr(attention_config, "flash_attn_version", None)),
        "use_trtllm_attention": _json_safe(getattr(attention_config, "use_trtllm_attention", None)),
        "indexer_kv_dtype": indexer_kv_dtype,
        "indexer_kv_dtype_configured": _json_safe(getattr(attention_config, "indexer_kv_dtype", None)),
        "backend_resolved": None,
        "mla_prefill_backend_resolved": None,
        "resolution": "pending_worker_probe",
    }
    if indexer:
        block["indexer"] = indexer
    return block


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


def _bench_engine_kv_cache_spec(spec: Any) -> dict[str, Any]:
    """One kv_cache_spec's identity, geometry and observed attention retention."""
    entry: dict[str, Any] = {
        "type": type(spec).__name__,
        "dtype": _json_safe(getattr(spec, "dtype", None)),
        "head_size": _json_safe(getattr(spec, "head_size", None)),
        "num_kv_heads": _json_safe(getattr(spec, "num_kv_heads", None)),
        "block_size": _json_safe(getattr(spec, "block_size", None)),
    }
    kv_quant_mode = getattr(spec, "kv_quant_mode", None)
    if kv_quant_mode is not None:
        entry["kv_quant_mode"] = _json_safe(kv_quant_mode)
    # FullAttentionSpec can retain a sliding/chunked window when the hybrid
    # allocator is disabled. Missing attributes must stay distinct from None.
    missing = object()
    for name in ("sliding_window", "attention_chunk_size", "non_causal"):
        value = getattr(spec, name, missing)
        if value is not missing:
            entry[name] = _json_safe(value)
    return entry


def _bench_engine_kv_cache(cache_config: Any, kv_cache_config: Any) -> dict[str, Any]:
    """KV-cache facts, including the per-group specs the workers reported.

    ``num_gpu_blocks`` is deliberately NOT recorded here: vLLM writes it
    per engine-core process after profiling with no cross-DP-rank reduction,
    so it is rank-varying data, not engine identity. It is already recorded
    per-rank at ``limits.num_gpu_blocks``.
    """
    groups: list[dict[str, Any]] = []
    for group in getattr(kv_cache_config, "kv_cache_groups", None) or []:
        specs = _kv_group_specs(group)
        if not specs:
            continue
        spec = specs[0] if len(specs) == 1 else SimpleNamespace(kv_cache_specs={str(i): s for i, s in enumerate(specs)})
        entry = _bench_engine_kv_cache_spec(spec)
        if getattr(group, "kv_cache_spec", None) is None:
            # Newer vLLM keeps retention on the group's manager policy, not the spec.
            manager_cls = getattr(group, "manager_cls", None)
            if manager_cls is not None:
                entry["manager"] = manager_cls.__name__
            params = getattr(getattr(group, "manager_config", None), "params", None)
            if params is not None:
                entry["manager_params"] = _json_safe(
                    {name: getattr(params, name) for name in getattr(params, "__dataclass_fields__", {})}
                )
            try:
                entry["sliding_window_reach"] = _json_safe(group.sliding_window_reach)
            except Exception:  # not every policy defines a reach
                pass
        # vLLM's UniformTypeKVCacheSpecs wraps several same-kind specs that
        # differ in per-layer attributes; its own dtype/head_size/
        # num_kv_heads are always None, so fan out the wrapped specs too.
        wrapped_specs = getattr(spec, "kv_cache_specs", None)
        if isinstance(wrapped_specs, dict):
            entry["specs"] = [_bench_engine_kv_cache_spec(wrapped) for wrapped in wrapped_specs.values()]
        groups.append(entry)
    block: dict[str, Any] = {
        "cache_dtype": _json_safe(getattr(cache_config, "cache_dtype", None)),
        "block_size": _json_safe(getattr(cache_config, "block_size", None)),
        "enable_prefix_caching": _json_safe(getattr(cache_config, "enable_prefix_caching", None)),
        "groups": groups,
    }
    layout = getattr(kv_cache_config, "kv_cache_layout", None)
    if layout is not None:
        block["kv_cache_layout"] = _json_safe(layout)
    return block


def _bench_engine_quantization(vllm_config: Any, model_config: Any) -> dict[str, Any]:
    """Quantization as declared by the checkpoint and as resolved by vLLM.

    ``model_config.quantization_config`` is deliberately NOT read: it is the
    user-facing *online*-quantization spec, not the checkpoint dict. The
    normalised checkpoint dict lives on ``model_arch_config``.
    """
    arch_config = getattr(model_config, "model_arch_config", None)
    checkpoint_config = getattr(arch_config, "quantization_config", None)
    quant_config = getattr(vllm_config, "quant_config", None)
    return {
        "method": _json_safe(getattr(model_config, "quantization", None)),
        "checkpoint_config": (_json_safe(checkpoint_config) if isinstance(checkpoint_config, dict) else None),
        "quant_config_class": (type(quant_config).__name__ if quant_config is not None else None),
    }


def _bench_engine_versions() -> dict[str, Any]:
    """Engine and runtime versions; every lookup is best-effort."""
    try:
        vllm_version = getattr(vllm, "__version__", None)
    except Exception:
        vllm_version = None
        logger.debug("Could not determine vllm version", exc_info=True)
    try:
        build_commit = getattr(vllm_envs, "VLLM_BUILD_COMMIT", None)
    except Exception:
        build_commit = None
        logger.debug("Could not determine vllm build commit", exc_info=True)
    return {
        "vllm": _json_safe(vllm_version),
        "vllm_build_commit": _json_safe(build_commit),
        "python": platform.python_version(),
    }


def bench_producer_block() -> dict[str, Any]:
    """The ``producer`` block of a rank artifact: which program wrote it, and on which vLLM.

    ``written_by`` tells a rank file of the scheduler from a file the launcher wrote in its place.
    ``vllm_version_tested`` says whether the running vLLM is one of ``TESTED_VERSIONS``. The block holds
    no rank-specific value, so every rank of a run writes the same one.
    """
    vllm_version = _json_safe(getattr(vllm, "__version__", None))
    return {
        "name": PRODUCER_NAME,
        "artifact_format": ARTIFACT_FORMAT,
        "written_by": "scheduler",
        "scheduler": BENCHMARK_SCHEDULER,
        "vllm_version": vllm_version,
        "tested_versions": list(TESTED_VERSIONS),
        "vllm_version_tested": vllm_version in TESTED_VERSIONS,
    }


def _bench_capture_engine(
    vllm_config: Any,
    kv_cache_config: Any,
    *,
    cudagraph_mode: str,
    cudagraph_capture_sizes: list[int],
    dp_rank: int | None,
) -> dict[str, Any]:
    """One-shot engine provenance for the self-benchmark artifact.

    Every field is read defensively; a missing attribute becomes None and any
    unexpected failure is recorded under ``capture_error``. A provenance gap
    must never cost a collection its measurements. ``cudagraph_mode`` and
    ``cudagraph_capture_sizes`` are the values ``_bench_init`` already
    normalised from ``compilation_config`` for the ``cudagraph`` block in
    ``_bench_write_results``; recording the same values here instead of
    re-deriving them keeps a single source of truth. ``dp_rank`` is likewise
    passed in rather than read from ``parallel_config.data_parallel_rank``:
    see the comment on ``engine["parallel"]["data_parallel_rank"]`` below.
    """
    engine: dict[str, Any] = {}
    try:
        model_config = getattr(vllm_config, "model_config", None)
        cache_config = getattr(vllm_config, "cache_config", None)
        attention_config = getattr(vllm_config, "attention_config", None)
        scheduler_config = getattr(vllm_config, "scheduler_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        speculative_config = getattr(vllm_config, "speculative_config", None)
        hf_config = getattr(model_config, "hf_config", None)

        engine["attention"] = _bench_engine_attention(attention_config, hf_config)
        engine["kv_cache"] = _bench_engine_kv_cache(cache_config, kv_cache_config)
        engine["kv_cache"]["num_hash_lookahead_tokens"] = _json_safe(
            getattr(vllm_config, "num_hash_lookahead_tokens", 0)
        )
        engine["quantization"] = _bench_engine_quantization(vllm_config, model_config)
        engine["scheduler"] = {
            "max_num_batched_tokens": _json_safe(getattr(scheduler_config, "max_num_batched_tokens", None)),
            "max_num_seqs": _json_safe(getattr(scheduler_config, "max_num_seqs", None)),
            "async_scheduling": _json_safe(getattr(scheduler_config, "async_scheduling", None)),
            "enable_chunked_prefill": _json_safe(getattr(scheduler_config, "enable_chunked_prefill", None)),
            "long_prefill_token_threshold": _json_safe(getattr(scheduler_config, "long_prefill_token_threshold", None)),
        }
        engine["model"] = {
            # max_model_len is deliberately NOT recorded here: vLLM's
            # ``--max-model-len -1`` auto-fit lets each engine-core process
            # resolve it from its own workers' available GPU memory, so it
            # is rank-varying data, not engine identity -- the same
            # reasoning that excludes kv_cache's num_gpu_blocks above. It is
            # already recorded per rank at ``limits.max_model_len``.
            "dtype": _json_safe(getattr(model_config, "dtype", None)),
            "model_type": _json_safe(getattr(hf_config, "model_type", None)),
            "architectures": _json_safe(getattr(model_config, "architectures", None) or []),
            "model": _json_safe(getattr(model_config, "model", None)),
        }
        engine["parallel"] = {
            "data_parallel_size": _json_safe(getattr(parallel_config, "data_parallel_size", None)),
            # The one field that legitimately differs per rank; the merge
            # excludes it from the identical-across-ranks check. Sourced
            # from the resolved dp_rank (self._fpm_dp_rank, computed by
            # _resolve_dp_rank), NOT parallel_config.data_parallel_rank
            # directly: vLLM zeroes that field on every child process for
            # dense (non-MoE) models under external DP (see
            # _resolve_dp_rank's comment), which would silently disagree
            # with this artifact's own ``dp.rank``.
            "data_parallel_rank": _json_safe(dp_rank),
            "tensor_parallel_size": _json_safe(getattr(parallel_config, "tensor_parallel_size", None)),
            "pipeline_parallel_size": _json_safe(getattr(parallel_config, "pipeline_parallel_size", None)),
            "prefill_context_parallel_size": _json_safe(
                getattr(parallel_config, "prefill_context_parallel_size", None)
            ),
            "decode_context_parallel_size": _json_safe(getattr(parallel_config, "decode_context_parallel_size", None)),
            "enable_expert_parallel": _json_safe(getattr(parallel_config, "enable_expert_parallel", None)),
            "enable_eplb": _json_safe(getattr(parallel_config, "enable_eplb", None)),
            "all2all_backend": _json_safe(getattr(parallel_config, "all2all_backend", None)),
            "eplb_config": _json_safe(getattr(parallel_config, "eplb_config", None)),
        }
        engine["speculative"] = (
            {name: _json_safe(getattr(speculative_config, name, None)) for name in _SPECULATIVE_FIELDS}
            if speculative_config is not None
            else None
        )
        engine["graph"] = {
            "cudagraph_mode": cudagraph_mode,
            "cudagraph_capture_sizes": cudagraph_capture_sizes,
            # The worker calls resolve_cudagraph_mode_and_sizes() and rewrites
            # both fields; under a multiproc executor this copy never sees it.
            "resolution": "pre_resolution",
        }
        engine["versions"] = _bench_engine_versions()
        engine["resolved"] = None
        engine["resolution"] = "pending_worker_probe"
    except Exception as error:
        logger.warning("Engine provenance capture failed: %s", error, exc_info=True)
        engine["capture_error"] = str(error)
    return engine


def _ephemeral_port_range(
    path: str = EPHEMERAL_PORT_RANGE_PATH,
) -> tuple[int, int] | None:
    """The kernel's ephemeral port range, or None when it cannot be read.

    Absent on non-Linux hosts, where there is nothing to warn about.
    """
    try:
        with open(path) as f:
            low_text, high_text = f.read().split()[:2]
        low, high = int(low_text), int(high_text)
    except Exception:
        logger.debug("Could not read the ephemeral port range", exc_info=True)
        return None
    return (low, high) if low <= high else None


def _warn_if_sync_port_ephemeral(port: int, path: str = EPHEMERAL_PORT_RANGE_PATH) -> str | None:
    """Warn when the attention-DP synchronizer port sits inside the ephemeral range.

    Rank 0 of an attention-DP benchmark binds ``port`` (``DYN_FORWARDPASS_METRIC_PORT + dp_size``) for
    the benchmark synchronizer; nothing is bound at ``dp_size <= 1``. If the port lies in the range the
    kernel hands out for outbound connections, an unrelated connection can take it first and the bind
    fails with "Address already in use" -- intermittently, and only under load.
    """
    port_range = _ephemeral_port_range(path)
    if port_range is None:
        return None
    try:
        low, high = port_range
        port = int(port)
        if port < low or port > high:
            return None
        message = (
            f"Benchmark synchronizer port {port} lies in this host's ephemeral port range "
            f"{low}-{high}; an outbound connection can take it first and "
            f"the synchronizer bind then fails intermittently. Set "
            f"{ENV_FPM_PORT} to a base that keeps the port below {low}."
        )
        logger.warning(message)
        return message
    except Exception:
        logger.debug("Could not evaluate the benchmark synchronizer port", exc_info=True)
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


@dataclass
class BenchmarkConfig:
    mode: BenchmarkMode = "agg"
    randomize_kda_state: bool = False
    hybrid_live_state: bool = False
    warmup_iterations: int = 5
    output_path: str = "/tmp/benchmark_results.json"
    timeout: int = 900
    prefill_max_new_token_samples: int = 64
    prefill_max_kv_read_token_samples: int = 16
    decode_max_kv_read_token_samples: int = 128
    decode_max_batch_size_samples: int = 128
    prefix_max_batch_size_samples: int = 3
    # Cap on the decode batch-size axis, independent of the engine's own
    # max_num_running_reqs: points above the cap are never generated. None
    # keeps the historical behavior (axis runs to the engine limit).
    max_batch_size: int | None = None
    # Measure the manifest's imbalanced prefill points (explicit rows, or a
    # partition) as well as its uniform ones. Those points come from an
    # explicit points manifest. Off by default: an imbalanced point costs a
    # forward pass but only pays off for work-delta calibration, and its
    # manifest is an ordinary sweep without them.
    collect_imbalanced: bool = False
    # Requested timing source, one of ``vllmbench_points.BENCHMARK_TIMING_SOURCES``. The scheduler validates and
    # keeps it; the samples it records carry host-clock times.
    timing_source: BenchmarkTimingSource = "auto"


def _bench_point_is_imbalanced(candidate: PrefillPointCandidate) -> bool:
    """Whether this point spreads work unevenly across the batch.

    Carrying explicit rows is not the test: a work-delta manifest writes the
    uniform reference batch as rows too, and that batch is the subtrahend every
    imbalanced label is measured against. Dropping it would leave the spread
    points with nothing to be a difference from.
    """
    if candidate.partition is not None:
        return True
    if candidate.rows is None:
        return False
    return len({tuple(row) for row in candidate.rows}) > 1


def _bench_origin_reason(generated: bool) -> str:
    """The sample reason that records where a manifest point came from.

    ``explicit`` is load-bearing downstream: it means the operator asked for
    this exact point, so an infeasible one is an error and a run-time failure
    aborts rather than skips. A point this class planned itself carries no such
    request and must not borrow that promise.
    """
    return "imbalance" if generated else "explicit"


class _BenchPhase(enum.Enum):
    IDLE = "idle"
    WARMUP = "warmup"
    PREFILL_SWEEP = "prefill_sweep"
    DECODE_SWEEP = "decode_sweep"
    DONE = "done"


EAGER_WARMUP_REASON = "eager_warmup"
# Prefill provenance stamps: how a point that reads past KV got that KV.
PREFILL_REAL_SEED_REASON = "prefill_real_seed"
PREFILL_FAKE_PREFIX_REASON = "prefill_fake_prefix"


@dataclass
class BenchmarkPoint:
    point_type: str  # "prefill" or "decode"
    benchmark_id: int = 0
    total_prefill_tokens: int = 0
    total_kv_read_tokens: int = 0
    batch_size: int = 1
    expected_cudagraph_mode: str = "NONE"
    expected_capture_size: int | None = None
    padding_tokens: int | None = None
    sample_reasons: list[str] = field(default_factory=list)
    # None -> equal split (the historical behaviour). Set only by explicit
    # schema-v2 manifests; the generated grid never populates it.
    partition: dict | None = None
    # Explicit per-request ``[new_tokens, kv_read_tokens]``, from a schema-v3
    # manifest. Takes precedence over ``partition``: regime calibration solves
    # its rows from an inequality on every request and no shape parameter can
    # reproduce them.
    rows: list[list[int]] | None = None


def benchmark_content_point_key(point: dict) -> str:
    """Content coordinates, independent of grid numbering and provenance labels."""
    payload = {
        "point_type": point["point_type"],
        "batch_size": point["batch_size"],
        "total_prefill_tokens": point.get("total_prefill_tokens", 0),
        "total_kv_read_tokens": point.get("total_kv_read_tokens", 0),
        "partition": point.get("partition"),
        "rows": point.get("rows"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass
class BenchmarkPointResult:
    point: BenchmarkPoint
    fpms: list = field(default_factory=list)


@dataclass
class SkippedBenchmarkPoint:
    point: BenchmarkPoint
    reason: str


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


def _bench_observed_cudagraph(stats: Any | None) -> dict:
    """Copy optional CPU dispatch metadata, never infer mode from a point."""
    if stats is not None:
        try:
            return {
                "status": "observed",
                "runtime_mode": stats.runtime_mode,
                "num_unpadded_tokens": stats.num_unpadded_tokens,
                "num_padded_tokens": stats.num_padded_tokens,
                "num_paddings": stats.num_paddings,
            }
        except AttributeError:
            # A runtime exposing only part of the optional structure does not
            # establish which graph executed. Keep the collection usable.
            pass
    return {
        "status": "unavailable",
        "runtime_mode": None,
        "num_unpadded_tokens": None,
        "num_padded_tokens": None,
        "num_paddings": None,
    }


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
    # KV warm-up eligibility is host-local (dataset availability, model
    # layout); folding it into the negotiated envelope makes every rank take
    # the same real/fake plan before the grid digest is synchronized.
    kvwarm_eligible: bool = True
    # Whether this rank times its steps with vLLM's GPU iteration records. Each rank decides that from its own
    # vLLM and engine config, and a rank that does takes flush steps that a rank on the host clock does not
    # take, so a group times on the GPU only when no rank says False: the common value is False as soon as one
    # rank says so. ``None`` is a rank that does not say.
    gpu_timing_enabled: bool | None = None
    # In the common envelope: the lowest rank that said False above, or None. A rank that had GPU timing names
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
        eligible = payload.get("kvwarm_eligible", True)
        if not isinstance(eligible, bool):
            raise RuntimeError(f"attention-DP benchmark capacity has invalid kvwarm_eligible={eligible!r}")
        gpu_timing_enabled = payload.get("gpu_timing_enabled")
        if gpu_timing_enabled is not None and not isinstance(gpu_timing_enabled, bool):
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
            kvwarm_eligible=eligible,
            gpu_timing_enabled=gpu_timing_enabled,
            gpu_timing_off_rank=off_rank,
        )

    @classmethod
    def common(
        cls, capacities: Sequence[_BenchmarkCapacityEnvelope], *, require_gpu_timing: bool = False
    ) -> _BenchmarkCapacityEnvelope:
        """The envelope every rank of the group can run. ``capacities`` stand in rank order.

        Ranks that differ in GPU timing would fall out of step at the first flush step and end in a
        synchronization timeout that says nothing about the clock. Such a group runs on the host clock: the
        common envelope says that GPU timing is off and names the lowest rank without it, and every rank that
        had GPU timing gives it up before the first step (``VllmBenchScheduler._bench_gpu_follow_group``).
        ``require_gpu_timing`` is for a group that must not end on the host clock (``cuda-event``): it is
        refused here, by name, before any point runs.
        """
        if not capacities:
            raise RuntimeError("attention-DP benchmark has no capacity reports")
        gpu_timing = [capacity.gpu_timing_enabled for capacity in capacities]
        if require_gpu_timing and True in gpu_timing and False in gpu_timing:
            # A guard: a rank that requires GPU timing and has none fails when its scheduler is built and
            # reports no capacity, so a rank can say False here only when it was asked for another timing
            # source than the rank that requires GPU timing.
            raise RuntimeError(
                "attention-DP benchmark ranks disagree on the timing source: GPU iteration timing is enabled on "
                f"{gpu_timing.count(True)} of {len(gpu_timing)} ranks and unavailable on {gpu_timing.count(False)}; "
                "every rank of a group must run on the same clock (the log of each rank names its timing source)"
            )
        invariant_digests = {capacity.grid_invariants_digest for capacity in capacities}
        if len(invariant_digests) != 1:
            raise RuntimeError("attention-DP benchmark grid invariants differ across ranks")
        return cls(
            max_model_len=min(capacity.max_model_len for capacity in capacities),
            max_num_scheduled_tokens=min(capacity.max_num_scheduled_tokens for capacity in capacities),
            max_num_running_reqs=min(capacity.max_num_running_reqs for capacity in capacities),
            usable_blocks_without_watermark=min(capacity.usable_blocks_without_watermark for capacity in capacities),
            kvwarm_eligible=all(capacity.kvwarm_eligible for capacity in capacities),
            usable_blocks_with_watermark=min(capacity.usable_blocks_with_watermark for capacity in capacities),
            grid_invariants_digest=capacities[0].grid_invariants_digest,
            gpu_timing_enabled=(
                False if False in gpu_timing else next((value for value in gpu_timing if value is not None), None)
            ),
            gpu_timing_off_rank=gpu_timing.index(False) if False in gpu_timing else None,
        )


def _benchmark_point_digest(point: BenchmarkPoint) -> str:
    payload = json.dumps(
        asdict(point),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _balanced_partition(
    total: int,
    count: int,
    *,
    unit: int = 1,
    minimum_units: int = 0,
) -> list[int]:
    """Split an exact total as evenly as possible in ``unit`` increments."""
    if count < 1:
        raise ValueError("count must be positive")
    if unit < 1:
        raise ValueError("unit must be positive")
    if total < 0 or total % unit != 0:
        raise ValueError("total must be a non-negative multiple of unit")

    total_units = total // unit
    required_units = count * minimum_units
    if total_units < required_units:
        raise ValueError("total is too small for the requested minimum")

    quotient, remainder = divmod(total_units - required_units, count)
    return [(minimum_units + quotient + int(index < remainder)) * unit for index in range(count)]


def _imbalanced_partition(
    total: int,
    count: int,
    *,
    unit: int = 1,
    minimum_units: int = 0,
    high_count: int,
    fraction: float,
) -> list[int]:
    """Split an exact total UNEVENLY, conserving the total exactly.

    ``_balanced_partition``'s counterpart. ``high_count`` requests are raised
    to ``mean * (1 + fraction)`` and the remainder absorb the deficit, so the
    sum is bit-for-bit the same as the balanced split of the same total. That
    exactness is the point: intra-batch work-delta modelling subtracts the
    equal-length batch with the SAME totals, and any drift in the conserved
    sum would show up as signal.

    ``unit`` and ``minimum_units`` carry the same meaning as in
    ``_balanced_partition`` -- KV read lengths must stay block-aligned for the
    prefix cache to hit, so the perturbation is applied in whole units.

    Raises ValueError when the requested split cannot be realised (fraction
    too large for the mean, or the low group would fall below the minimum).
    """
    if count < 1:
        raise ValueError("count must be positive")
    if unit < 1:
        raise ValueError("unit must be positive")
    if total < 0 or total % unit != 0:
        raise ValueError("total must be a non-negative multiple of unit")
    if not 0 < high_count < count:
        raise ValueError("high_count must be strictly between 0 and count")
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must lie in (0, 1)")

    total_units = total // unit
    low_count = count - high_count
    if total_units < count * minimum_units:
        raise ValueError("total is too small for the requested minimum")

    mean_units = total_units / count
    high_units = round(mean_units * (1.0 + fraction))
    high_units = max(high_units, minimum_units)
    # Conservation fixes the low group once the high group is chosen.
    low_total_units = total_units - high_units * high_count
    if low_total_units < low_count * minimum_units:
        raise ValueError("fraction too large: low group would fall below the minimum")

    quotient, remainder = divmod(low_total_units, low_count)
    if quotient < minimum_units:
        raise ValueError("fraction too large: low group would fall below the minimum")

    units = [high_units] * high_count
    units.extend(quotient + int(index < remainder) for index in range(low_count))
    if sum(units) != total_units:
        raise ValueError("imbalanced partition failed to conserve the total")
    return [value * unit for value in units]


def _powers_of_two_up_to(limit: int) -> list[int]:
    if limit < 1:
        return []
    values: list[int] = []
    value = 1
    while value <= limit:
        values.append(value)
        value *= 2
    return values


def _uniformly_limit_axis(values: Sequence[int], max_samples: int) -> list[int]:
    """Uniformly select at most ``max_samples``, retaining both endpoints."""
    if max_samples < 2:
        raise ValueError("uniform axis sample limits must be at least 2")
    if len(values) <= max_samples:
        return list(values)

    last_index = len(values) - 1
    intervals = max_samples - 1
    return [values[(sample * last_index + intervals // 2) // intervals] for sample in range(max_samples)]


def _limit_cudagraph_axis(
    values: Sequence[int],
    capture_sizes: Sequence[int],
    max_samples: int,
) -> list[int]:
    """Limit a graph-aware axis while preserving a small eager tail.

    Values above the largest configured CUDA Graph capture size run eagerly.
    When those eager-tail values are at most 20% of all candidates, retain the
    complete tail and spend the remaining sample budget on the graph-covered
    prefix. If the tail is larger, use the existing uniform whole-axis limit.
    """
    if max_samples < 2:
        raise ValueError("uniform axis sample limits must be at least 2")

    candidates = list(values)
    if len(candidates) <= max_samples:
        return candidates

    captures = [int(size) for size in capture_sizes if int(size) >= 1]
    if not captures:
        return _uniformly_limit_axis(candidates, max_samples)

    max_capture_size = max(captures)
    graph_points = [value for value in candidates if value <= max_capture_size]
    eager_tail = [value for value in candidates if value > max_capture_size]

    # Compare as integers so the inclusive 20% boundary is exact.
    protect_eager_tail = bool(eager_tail) and len(eager_tail) * 5 <= len(candidates)
    graph_budget = max_samples - len(eager_tail)
    if not protect_eager_tail or not graph_points or graph_budget < 1:
        return _uniformly_limit_axis(candidates, max_samples)

    if graph_budget == 1:
        limited_graph_points = [graph_points[0]]
    else:
        limited_graph_points = _uniformly_limit_axis(graph_points, graph_budget)
    return limited_graph_points + eager_tail


def _cudagraph_axis_points(
    capture_sizes: Sequence[int],
    limit: int,
) -> list[int]:
    """Return all ``{C, C+1}`` boundaries plus a geometric eager tail."""
    if limit < 1:
        return []

    configured_captures = sorted({int(size) for size in capture_sizes if int(size) >= 1})
    if not configured_captures:
        return sorted(set(_powers_of_two_up_to(limit) + [limit]))
    captures = [size for size in configured_captures if size <= limit]

    points: set[int] = set()
    for capture_size in captures:
        points.add(capture_size)
        if capture_size < limit:
            points.add(capture_size + 1)

    if configured_captures[-1] <= limit:
        tail: list[int] = []
        value = configured_captures[-1] * 2
        while value < limit:
            tail.append(value)
            value *= 2
        points.update(tail)
    points.add(limit)
    return sorted(points)
