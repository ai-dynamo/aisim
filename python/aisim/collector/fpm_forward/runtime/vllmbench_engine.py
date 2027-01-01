# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo) at
# 77723136624bbcb3270725443f9026dcd6f45d27: components/src/dynamo/vllm/instrumented_scheduler.py (what the
# EngineCore process reads of the vLLM config: ``snapshot`` and its helpers, ``graph_block``) and
# components/src/dynamo/vllm/worker_factory.py (the checks of the workers' answers and what they say about the
# attention backend). The block of a result file is new. See THIRD_PARTY_NOTICES.md.

"""The ``engine`` block of AISim's vLLM self-benchmark: what vLLM resolved for a run.

This module runs inside the vLLM pod, where AISim is not installed. Loading it needs the standard library and the
rules module only; ``snapshot`` imports vLLM when it is called.

    snapshot, graph_block,       the EngineCore process of each rank reads its vLLM config once, at the end of its
    recurrent_state_block        start, and reports it (``facts``, ``vllmbench_reports``)
    worker_answers               the launcher checks what the model workers answered to ``fpm_engine_probe``
    partial_block                the launcher, before the engine exists: the part the vLLM config gives
    build_block                  the launcher, from the facts of all ranks and the answers of the workers
    with_planning, with_end      the launcher adds what the run fixes later; both return a new block

A value that cannot be read raises, because a row is published under what the block says. The blocks are JSON data.
"""

from __future__ import annotations

import enum
import logging
import platform
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from types import SimpleNamespace
from typing import Any

_SIBLINGS = ("vllmbench_points", "vllmbench_rules")
try:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import vllmbench_points as points
    import vllmbench_rules as rules
except ModuleNotFoundError as error:
    # On the host this file is a module of a package. Only a sibling that is not found by its bare name leads
    # here; an import that fails inside a sibling is raised as it is.
    if not __package__ or error.name not in _SIBLINGS:
        raise
    from . import vllmbench_points as points
    from . import vllmbench_rules as rules

# A child of vLLM's logger, the only tree vLLM configures.
logger = logging.getLogger(f"vllm.{__name__}")

# The part of ``engine.native`` that every rank reads for itself.
SNAPSHOT_KEYS = (
    "scheduler",
    "parallel",
    "attention",
    "quantization",
    "kv_cache",
    "model",
    "graph",
    "speculative",
    "recurrent_state",
    "versions",
)
# The payload of the ``end`` report, which is ``ranks[].end``.
END_KEYS = ("timing", "warmup_records", "kvwarm", "elapsed_seconds")
# The keys of ``workers[]``, those of an answer to ``fpm_engine_probe``.
WORKER_KEYS = (
    "dp_rank",
    "worker_rank",
    "tp_rank",
    "pp_rank",
    "pcp_rank",
    "attention_backends",
    "mla_prefill_backend",
    "cudagraph_mode_resolved",
    "cudagraph_capture_sizes_resolved",
    "capture_errors",
    "host",
)
_HOST_KEYS = ("gpu_model", "torch", "cuda")

# How the attention backend of a run was found.
RESOLUTION_PENDING = "pending_worker_probe"
RESOLUTION_COMPLETE = "worker_probe"
RESOLUTION_MIXED = "worker_probe_mixed"
RESOLUTION_PARTIAL = "worker_probe_partial"

# Default substituted for indexer_kv_dtype="auto" by the DeepSeek sparse
# indexer (vllm/v1/attention/backends/mla/indexer.py: dsa_indexer_uses_fp4
# calls resolve_indexer_kv_dtype("fp8")). MiniMax M3 uses "bf16"; recording
# the DeepSeek default is the useful case and the raw field is recorded too.
_INDEXER_KV_DTYPE_DEFAULT = "fp8"

# Sparse-indexer topology, read off hf_config when the model has an indexer.
_INDEXER_FIELDS = ("index_topk", "index_n_heads", "index_head_dim")

_SCHEDULER_FIELDS = (
    "max_num_batched_tokens",
    "max_num_seqs",
    "async_scheduling",
    "enable_chunked_prefill",
    "long_prefill_token_threshold",
)

# The data-parallel rank stays out: the block is that of all ranks.
_PARALLEL_FIELDS = (
    "data_parallel_size",
    "tensor_parallel_size",
    "pipeline_parallel_size",
    "prefill_context_parallel_size",
    "decode_context_parallel_size",
    "enable_expert_parallel",
    "enable_eplb",
    "all2all_backend",
    "eplb_config",
)

# JSON-safe scalars of vllm_config.speculative_config. The nested
# *_model_config / *_parallel_config attributes must never be serialised.
_SPECULATIVE_FIELDS = (
    "method",
    "model",
    "num_speculative_tokens",
    "draft_tensor_parallel_size",
)


class RankMismatch(ValueError):
    """The ranks of a run resolved different engines. ``reason`` is the reason word of the failed run."""

    reason = rules.REASON_RANK_GRID_MISMATCH


# ---------------------------------------------------------------------------------------------------------------
# What the EngineCore process reads
# ---------------------------------------------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """Coerce a vLLM config value into something ``json.dump`` accepts.

    Enums become ``.name``: a plain ``Enum`` is not serialisable at all
    (``AttentionBackendEnum``, ``CUDAGraphMode``) and an ``IntEnum`` would
    silently become a bare integer (``KVQuantMode``). Dataclasses become
    dicts, ``torch`` dtypes become their short name (vLLM's own convention).
    Sets/frozensets become sorted lists -- hash order is per-process, and
    the comparison of the ranks needs a deterministic order, not hash order --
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
        except (RuntimeError, TypeError, ValueError):
            # An array of more than one element has no scalar; its text is recorded below.
            pass
    return str(value).removeprefix("torch.")


def _picked(config: Any, names: Sequence[str]) -> dict[str, Any]:
    return {name: _json_safe(getattr(config, name)) for name in names}


def _sizes(values: Any) -> list[int]:
    return sorted({int(size) for size in values or () if int(size) > 0})


def graph_block(compilation_config: Any) -> dict[str, Any]:
    """The CUDA graphs vLLM is configured with, before a model worker resolves the mode for its model.

    From 0.34.0 on vLLM holds one list of token counts and one of request counts. ``cudagraph_capture_sizes``, all
    that 0.33 has, is then the union of both (``capture_sizes``). Decode batches run on the graphs of the request
    counts only under a mode with a decode part of its own; one mode for every step runs them on the token counts.

    ``decode_capture_sizes`` holds every configured size here. ``build_block`` cuts them to those that a batch of
    the run can use.
    """
    mode = compilation_config.cudagraph_mode
    name = "NONE" if mode is None else mode.name
    prefill_mode = "NONE" if mode is None else mode.mixed_mode().name
    decode_mode = "NONE" if mode is None else mode.decode_mode().name
    sizes = _sizes(compilation_config.cudagraph_capture_sizes)
    tokens = getattr(compilation_config, "prefill_cudagraph_capture_token_sizes", None)
    requests = getattr(compilation_config, "decode_cudagraph_capture_request_sizes", None)
    prefill_sizes = sizes if tokens is None else _sizes(tokens)
    decode_sizes = prefill_sizes if decode_mode == name else sizes if requests is None else _sizes(requests)
    return {
        "mode": name,
        "prefill_mode": prefill_mode,
        "decode_mode": decode_mode,
        "max_capture_size": int(compilation_config.max_cudagraph_capture_size or (sizes[-1] if sizes else 0)),
        "capture_sizes": sizes,
        "prefill_capture_sizes": list(prefill_sizes) if prefill_mode != "NONE" else [],
        "decode_capture_sizes": list(decode_sizes) if decode_mode != "NONE" else [],
        # The worker calls resolve_cudagraph_mode_and_sizes() and rewrites its own copy of the config; under
        # the multiprocess executor this copy never sees it. ``workers[]`` holds what each worker resolved.
        "resolution": "pre_resolution",
    }


def recurrent_state_block(word: str) -> dict[str, Any]:
    """How the recurrent states of decode requests come to exist. ``word`` is what took effect, not the option."""
    if word == rules.STATE_RANDOM:
        return {
            "initialization": word,
            "policy": points.RANDOM_KDA_POLICY,
            "uniform_bound": points.RANDOM_KDA_BOUND,
        }
    if word not in (rules.STATE_NATIVE, rules.STATE_HYBRID_LIVE):
        words = f"{rules.STATE_NATIVE}, {rules.STATE_RANDOM}, {rules.STATE_HYBRID_LIVE}"
        raise ValueError(f"recurrent state: {word!r} is not one of {words}")
    initialization = "unchanged" if word == rules.STATE_NATIVE else word
    return {"initialization": initialization, "policy": None, "uniform_bound": None}


def _attention(attention_config: Any, hf_config: Any) -> dict[str, Any]:
    """Attention facts the engine-core process can read.

    Only *requested* values exist here: vLLM resolves the attention backend
    inside the model workers and never writes it back into the config, so
    ``build_block`` fills in the ``*_resolved`` fields from their answers.
    """
    indexer = {
        name: _json_safe(getattr(hf_config, name))
        for name in _INDEXER_FIELDS
        if getattr(hf_config, name, None) is not None
    }
    block: dict[str, Any] = {
        "backend_requested": _json_safe(attention_config.backend),
        "backend_per_kind": {
            str(kind): _json_safe(backend) for kind, backend in (attention_config.backend_per_kind or {}).items()
        },
        "mla_prefill_backend_requested": _json_safe(attention_config.mla_prefill_backend),
        "flash_attn_version": _json_safe(attention_config.flash_attn_version),
        "use_trtllm_attention": _json_safe(attention_config.use_trtllm_attention),
        "indexer_kv_dtype": (
            _json_safe(attention_config.resolve_indexer_kv_dtype(_INDEXER_KV_DTYPE_DEFAULT)) if indexer else None
        ),
        "indexer_kv_dtype_configured": _json_safe(attention_config.indexer_kv_dtype),
        "backend_resolved": None,
        "mla_prefill_backend_resolved": None,
        "resolution": RESOLUTION_PENDING,
    }
    if indexer:
        block["indexer"] = indexer
    return block


def _kv_cache_spec(spec: Any) -> dict[str, Any]:
    """One kv_cache_spec's identity, geometry and observed attention retention.

    The fields differ from spec to spec: a recurrent state has no ``head_size``, for one.
    """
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


def _kv_cache(vllm_config: Any, kv_cache_config: Any) -> dict[str, Any]:
    """KV-cache facts, including the per-group specs the workers reported.

    ``num_gpu_blocks`` is deliberately NOT recorded here: vLLM writes it
    per engine-core process after profiling with no cross-DP-rank reduction,
    so it is rank-varying data, not engine identity. It is recorded per rank
    at ``ranks[].limits.num_gpu_blocks``.
    """
    # The module imports vLLM, which the host of a collection does not have.
    from vllmbench_kv_groups import kv_group_specs

    groups: list[dict[str, Any]] = []
    for group in kv_cache_config.kv_cache_groups:
        specs = kv_group_specs(group)
        if not specs:
            continue
        spec = specs[0] if len(specs) == 1 else SimpleNamespace(kv_cache_specs={str(i): s for i, s in enumerate(specs)})
        entry = _kv_cache_spec(spec)
        if getattr(group, "kv_cache_spec", None) is None:
            # Newer vLLM keeps retention on the group's manager policy, not the spec.
            entry["manager"] = group.manager_cls.__name__
            params = group.manager_config.params
            if params is not None:
                entry["manager_params"] = _json_safe(
                    {name: getattr(params, name) for name in getattr(params, "__dataclass_fields__", {})}
                )
            entry["sliding_window_reach"] = _json_safe(group.sliding_window_reach)
        # vLLM's UniformTypeKVCacheSpecs wraps several same-kind specs that
        # differ in per-layer attributes; its own dtype/head_size/
        # num_kv_heads are always None, so fan out the wrapped specs too.
        wrapped_specs = getattr(spec, "kv_cache_specs", None)
        if isinstance(wrapped_specs, dict):
            entry["specs"] = [_kv_cache_spec(wrapped) for wrapped in wrapped_specs.values()]
        groups.append(entry)
    block = _picked(vllm_config.cache_config, ("cache_dtype", "block_size", "enable_prefix_caching"))
    block["groups"] = groups
    # vLLM 0.33 and later hash the drafter's lookahead tokens too.
    block["num_hash_lookahead_tokens"] = _json_safe(getattr(vllm_config, "num_hash_lookahead_tokens", 0))
    layout = getattr(kv_cache_config, "kv_cache_layout", None)
    if layout is not None:
        block["kv_cache_layout"] = _json_safe(layout)
    return block


def _quantization(vllm_config: Any) -> dict[str, Any]:
    """Quantization as declared by the checkpoint and as resolved by vLLM.

    ``model_config.quantization_config`` is deliberately NOT read: it is the
    user-facing *online*-quantization spec, not the checkpoint dict. The
    normalised checkpoint dict lives on ``model_arch_config``.
    """
    model_config = vllm_config.model_config
    checkpoint_config = getattr(model_config.model_arch_config, "quantization_config", None)
    quant_config = vllm_config.quant_config
    return {
        "method": _json_safe(model_config.quantization),
        "checkpoint_config": _json_safe(checkpoint_config) if isinstance(checkpoint_config, dict) else None,
        "quant_config_class": None if quant_config is None else type(quant_config).__name__,
    }


def _versions() -> dict[str, Any]:
    import vllm
    import vllm.envs

    return {
        "vllm": str(vllm.__version__),
        "vllm_build_commit": _json_safe(vllm.envs.VLLM_BUILD_COMMIT),
        "python": platform.python_version(),
    }


def snapshot(
    vllm_config: Any,
    kv_cache_config: Any,
    *,
    graph: Mapping[str, Any],
    recurrent_state: Mapping[str, Any],
    has_expert_layers: bool,
    has_state_layers: bool,
) -> dict[str, Any]:
    """What this rank's engine was built with, with ``SNAPSHOT_KEYS``. It holds no value that differs by rank.

    ``graph`` is what ``graph_block`` returned and ``recurrent_state`` what ``recurrent_state_block`` returned; the
    scheduler works with the same two. Any error leaves the function: the scheduler refuses the run then.
    """
    model_config = vllm_config.model_config
    hf_config = model_config.hf_config
    speculative_config = vllm_config.speculative_config
    return {
        "scheduler": _picked(vllm_config.scheduler_config, _SCHEDULER_FIELDS),
        "parallel": _picked(vllm_config.parallel_config, _PARALLEL_FIELDS),
        "attention": _attention(vllm_config.attention_config, hf_config),
        "quantization": _quantization(vllm_config),
        "kv_cache": _kv_cache(vllm_config, kv_cache_config),
        "model": {
            # max_model_len is deliberately NOT recorded here: vLLM's
            # ``--max-model-len -1`` auto-fit lets each engine-core process
            # resolve it from its own workers' available GPU memory, so it
            # is rank-varying data, not engine identity -- the same
            # reasoning that excludes kv_cache's num_gpu_blocks above.
            "model": _json_safe(model_config.model),
            "model_type": _json_safe(getattr(hf_config, "model_type", None)),
            "architectures": _json_safe(model_config.architectures or []),
            "dtype": _json_safe(model_config.dtype),
            "has_expert_layers": has_expert_layers,
            "has_state_layers": has_state_layers,
        },
        "graph": dict(graph),
        "speculative": None if speculative_config is None else _picked(speculative_config, _SPECULATIVE_FIELDS),
        "recurrent_state": dict(recurrent_state),
        "versions": _versions(),
    }


# ---------------------------------------------------------------------------------------------------------------
# What the model workers answer
# ---------------------------------------------------------------------------------------------------------------


def _is_index(value: Any, below: int | None = None) -> bool:
    return type(value) is int and value >= 0 and (below is None or value < below)


def _is_text_map(value: Any) -> bool:
    return isinstance(value, dict) and all(type(text) is str and text for item in value.items() for text in item)


def _answer_problem(answer: Any, ranks: int, per_rank: int) -> str | None:
    """Why an answer to the probe is no evidence, or None."""
    if not isinstance(answer, dict) or set(answer) != set(WORKER_KEYS):
        return f"it does not have the keys {list(WORKER_KEYS)}"
    if not _is_index(answer["dp_rank"], ranks):
        return f"dp_rank is {answer['dp_rank']!r}, the run has {ranks} data-parallel ranks"
    if not _is_index(answer["worker_rank"], per_rank):
        return f"worker_rank is {answer['worker_rank']!r}, a data-parallel rank has {per_rank} workers"
    for name in ("tp_rank", "pp_rank", "pcp_rank"):
        if not _is_index(answer[name]):
            return f"{name} is {answer[name]!r}"
    for name in ("attention_backends", "capture_errors"):
        if not _is_text_map(answer[name]):
            return f"{name} is no object of texts"
    for name in ("mla_prefill_backend", "cudagraph_mode_resolved"):
        if answer[name] is not None and type(answer[name]) is not str:
            return f"{name} is {answer[name]!r}"
    sizes = answer["cudagraph_capture_sizes_resolved"]
    if not isinstance(sizes, list) or any(type(size) is not int or size < 1 for size in sizes):
        return "cudagraph_capture_sizes_resolved is no list of sizes"
    host = answer["host"]
    if not isinstance(host, dict) or set(host) != set(_HOST_KEYS):
        return f"host does not have the keys {list(_HOST_KEYS)}"
    if any(value is not None and type(value) is not str for value in host.values()):
        return "a value of host is no text"
    return None


def worker_answers(per_engine: Sequence[Any], *, ranks: int, per_rank: int) -> tuple[list[dict[str, Any]], list[int]]:
    """The valid answers to ``fpm_engine_probe``, and the data-parallel ranks without a full set of them.

    ``per_engine`` is what ``call_utility_all_async("collective_rpc", "fpm_engine_probe", ...)`` returned: for each
    data-parallel engine the answers of its workers. ``per_rank`` is the number of workers of one engine. An
    answer that is malformed, or that two workers gave under one identity, is logged and left out: a worker that
    did not answer is unobserved and never inferred from another one.
    """
    valid = []
    for engine, answers in enumerate(per_engine):
        for answer in answers if isinstance(answers, (list, tuple)) else [answers]:
            problem = _answer_problem(answer, ranks, per_rank)
            if problem is None:
                valid.append({key: answer[key] for key in WORKER_KEYS})
            else:
                logger.warning("An answer of engine %d to the worker probe is left out: %s", engine, problem)
    given = Counter((answer["dp_rank"], answer["worker_rank"]) for answer in valid)
    for identity in sorted(identity for identity, count in given.items() if count > 1):
        logger.warning("%d workers answered as (dp_rank, worker_rank) %s: all left out", given[identity], identity)
    workers = sorted(
        (answer for answer in valid if given[answer["dp_rank"], answer["worker_rank"]] == 1),
        key=lambda answer: (answer["dp_rank"], answer["worker_rank"]),
    )
    return workers, _unobserved(workers, ranks, per_rank)


def _unobserved(workers: Sequence[Mapping[str, Any]], ranks: int, per_rank: int) -> list[int]:
    seen = Counter(worker["dp_rank"] for worker in workers)
    return [rank for rank in range(ranks) if seen[rank] < per_rank]


def _on_topology(worker: Mapping[str, Any], parallel: Mapping[str, Any]) -> bool:
    """Whether the ranks of a worker are those of its place: vLLM orders workers as PP x PCP x TP."""
    tp, pcp, pp = (parallel[f"{name}_parallel_size"] for name in ("tensor", "prefill_context", "pipeline"))
    place = worker["worker_rank"]
    expected = (place % tp, (place // tp) % pcp, (place // (tp * pcp)) % pp)
    return (worker["tp_rank"], worker["pcp_rank"], worker["pp_rank"]) == expected


def _resolved_attention(
    requested: Mapping[str, Any], workers: Sequence[Mapping[str, Any]], complete: bool
) -> dict[str, Any]:
    """The attention facts with what the workers resolved. A choice the workers do not share stays null."""
    layers: dict[str, set[str]] = {}
    for worker in workers:
        for layer, name in worker["attention_backends"].items():
            layers.setdefault(layer, set()).add(name)
    names = set().union(*layers.values())
    prefill = {worker["mla_prefill_backend"] for worker in workers}
    # A pipeline stage without an MLA layer has no prefill backend, which is no disagreement.
    differs = len(names) > 1 or any(
        len({str(worker[key]) for worker in workers if worker[key] is not None}) > 1
        for key in ("mla_prefill_backend", "cudagraph_mode_resolved", "cudagraph_capture_sizes_resolved")
    )
    if differs:
        resolution = RESOLUTION_MIXED
    elif complete and not any(worker["capture_errors"] for worker in workers):
        resolution = RESOLUTION_COMPLETE
    else:
        resolution = RESOLUTION_PARTIAL
    return {
        **requested,
        "backend_resolved": next(iter(names)) if len(names) == 1 else None,
        "mla_prefill_backend_resolved": next(iter(prefill)) if len(prefill) == 1 else None,
        "resolution": resolution,
    }


# ---------------------------------------------------------------------------------------------------------------
# The block of a result
# ---------------------------------------------------------------------------------------------------------------


def _layout(parallel: Mapping[str, Any], has_expert_layers: bool) -> dict[str, int]:
    return {**rules.neutral_layout(parallel, has_expert_layers), "dp_size": parallel["data_parallel_size"]}


def _graph_sizes(graph: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "prefill_token_sizes": list(graph["prefill_capture_sizes"]),
        "decode_batch_sizes": list(graph["decode_capture_sizes"]),
        "resolution": "configured",
    }


def _kv_cache_argument(argv: Sequence[str]) -> str:
    """The KV cache dtype that vLLM was given.

    vLLM's config may hold another word for the same storage: for DeepSeek-V3.2 it turns ``bfloat16`` into ``auto``.
    That word stays in ``native.kv_cache``.
    """
    argument = "auto"
    for index, token in enumerate(argv):
        flag, joined, text = token.partition("=")
        if flag.replace("_", "-") == "--kv-cache-dtype":
            argument = text if joined else "".join(argv[index + 1 : index + 2])
    return argument


def partial_block(
    request: Mapping[str, Any], vllm_config: Any, version: str, argv: Sequence[str], launcher: Mapping[str, Any]
) -> dict[str, Any]:
    """The part of the block that the vLLM config gives before the engine exists. Any other key is absent.

    ``vllm_config`` is the config the launcher builds the engine from. The engine may still lower the context
    length (automatic fit), so the facts are checked again when it stands. Everything that ``snapshot`` reads of the
    config alone is read here too: a vLLM that has renamed a part of it is then found before the model is loaded.
    """
    model_config, cache_config = vllm_config.model_config, vllm_config.cache_config
    scheduler = _picked(vllm_config.scheduler_config, _SCHEDULER_FIELDS)
    parallel = _picked(vllm_config.parallel_config, _PARALLEL_FIELDS)
    graph = rules.cut_decode_sizes(graph_block(vllm_config.compilation_config), scheduler["max_num_seqs"])
    has_expert_layers = rules.has_expert_layers(model_config.hf_config, model_config.hf_text_config)
    return {
        "name": rules.BACKEND,
        "version": version,
        "argv": list(argv),
        "layout": _layout(parallel, has_expert_layers),
        "limits": {
            "max_num_batched_tokens": scheduler["max_num_batched_tokens"],
            "max_num_seqs": scheduler["max_num_seqs"],
            "context_length": _json_safe(model_config.max_model_len),
        },
        "graphs": _graph_sizes(graph),
        "kv_cache": {
            "dtype": request["engine"]["kv_cache_dtype"],
            "argument": _kv_cache_argument(argv),
            "prefix_cache": bool(cache_config.enable_prefix_caching),
        },
        "model": {
            "path": _json_safe(model_config.model),
            "architectures": _json_safe(model_config.architectures or []),
            "dtype": _json_safe(model_config.dtype),
            "has_expert_layers": has_expert_layers,
        },
        "native": {
            "scheduler": scheduler,
            "parallel": parallel,
            "attention": _attention(vllm_config.attention_config, model_config.hf_config),
            "quantization": _quantization(vllm_config),
            "graph": graph,
            "versions": _versions(),
            "launcher": dict(launcher),
        },
    }


def _hold_ranks_equal(facts: Sequence[Mapping[str, Any]]) -> None:
    first = facts[0]
    for report in facts[1:]:
        differing = [f"engine.{key}" for key in SNAPSHOT_KEYS if report["engine"][key] != first["engine"][key]]
        differing += [key for key in ("block_tokens", "vocab_size") if report[key] != first[key]]
        if differing:
            raise RankMismatch(
                f"rank {report['rank']} resolved another engine than rank {first['rank']}: {', '.join(differing)}"
            )


def _timing(request: Mapping[str, Any], facts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The clock of the run. It is the GPU's only when every rank has it, and one reason stands for all ranks."""
    without = [report for report in facts if not report["timing"]["enabled"]]
    reason = None
    if without:
        reasons = {report["timing"]["reason"] for report in without}
        shared = len(without) == len(facts) and len(reasons) == 1
        reason = reasons.pop() if shared else f"rank {without[0]['rank']}: gpu_timing_unavailable"
    return {
        "requested": request["measurement"]["clock"],
        "enabled": not without,
        "reason": reason,
        **{key: None if without else word for key, word in rules.TIMING_IDENTITY.items()},
    }


def _stored_dtype(groups: Sequence[Mapping[str, Any]]) -> str | None:
    """The one dtype of the attention groups, or None when they differ. Recurrent states are not among them."""
    found = {spec["dtype"] for group in groups for spec in group.get("specs") or [group] if "Mamba" not in spec["type"]}
    return found.pop() if len(found) == 1 else None


def build_block(
    request: Mapping[str, Any],
    facts: Sequence[Mapping[str, Any]],
    answers: tuple[Sequence[Mapping[str, Any]], Sequence[int]],
    *,
    argv: Sequence[str],
    launcher: Mapping[str, Any],
) -> dict[str, Any]:
    """The ``engine`` block of a run whose engine stands. ``planning`` and every ``ranks[].end`` are null in it.

    ``facts`` are the ``facts`` reports of all ranks in rank order, and ``answers`` is what ``worker_answers``
    returned. Ranks that resolved different engines raise ``RankMismatch``.
    """
    if not facts or [report["rank"] for report in facts] != list(range(len(facts))):
        raise ValueError(f"facts: must hold every rank once, in order; got {[report['rank'] for report in facts]}")
    _hold_ranks_equal(facts)
    engine, block_tokens = facts[0]["engine"], facts[0]["block_tokens"]
    parallel, model, kv_cache = engine["parallel"], engine["model"], engine["kv_cache"]
    if parallel["data_parallel_size"] != len(facts):
        raise ValueError(f"facts: {len(facts)} ranks reported, the engine has {parallel['data_parallel_size']}")

    def common(limit: str) -> int:
        return min(report["limits"][limit] for report in facts)

    workers = [dict(worker) for worker in answers[0] if _on_topology(worker, parallel)]
    misplaced = {worker["dp_rank"] for worker in answers[0] if not _on_topology(worker, parallel)}
    if misplaced:
        logger.warning("Workers of the ranks %s answered with ranks that do not fit the layout", sorted(misplaced))
    unobserved = sorted(misplaced.union(answers[1]))
    graph = rules.cut_decode_sizes(engine["graph"], common("max_num_running_reqs"))
    timing = _timing(request, facts)
    host = workers[0]["host"] if workers else dict.fromkeys(_HOST_KEYS)
    return {
        "name": rules.BACKEND,
        "version": engine["versions"]["vllm"],
        "build": engine["versions"]["vllm_build_commit"],
        "argv": list(argv),
        "layout": _layout(parallel, model["has_expert_layers"]),
        "limits": {
            "max_num_batched_tokens": common("max_num_scheduled_tokens"),
            "max_num_seqs": common("max_num_running_reqs"),
            "context_length": common("max_model_len"),
            # Several KV groups draw their blocks from one pool, and then no product of the two is its capacity.
            "max_kv_tokens": common("num_gpu_blocks") * block_tokens if len(kv_cache["groups"]) == 1 else None,
            "kv_block_tokens": block_tokens,
            "scope": "common_minimum" if len(facts) > 1 else "identical",
        },
        "graphs": _graph_sizes(graph),
        "kv_cache": {
            "dtype": request["engine"]["kv_cache_dtype"],
            "stored_dtype": _stored_dtype(kv_cache["groups"]),
            "argument": _kv_cache_argument(argv),
            "prefix_cache": kv_cache["enable_prefix_caching"],
        },
        "model": {
            "path": model["model"],
            "architectures": list(model["architectures"]),
            "dtype": model["dtype"],
            "has_expert_layers": model["has_expert_layers"],
        },
        "host": {
            "gpu_model": host["gpu_model"],
            "gpu_count": len(workers) or None,
            "torch": host["torch"],
            "cuda": host["cuda"],
        },
        "native": {
            **{key: engine[key] for key in SNAPSHOT_KEYS},
            "attention": _resolved_attention(engine["attention"], workers, not unobserved),
            "graph": graph,
            "timing": timing,
            "launcher": dict(launcher),
            "planning": None,
            "ranks": [
                {
                    "dp_rank": report["rank"],
                    "limits": dict(report["limits"]),
                    "timing": dict(report["timing"]),
                    "end": None,
                }
                for report in facts
            ],
            "workers": workers,
            "unobserved_ranks": unobserved,
        },
    }


def with_planning(block: Mapping[str, Any], planning: Mapping[str, Any]) -> dict[str, Any]:
    """The block with the planning inputs that all ranks reported."""
    return {**block, "native": {**block["native"], "planning": dict(planning)}}


def with_end(block: Mapping[str, Any], reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The block with ``ranks[].end`` from the reports that carry it: ``end`` itself, ``failed`` or ``aborted``.

    A report without a payload changes nothing. The last payload of a rank counts.
    """
    ends = {}
    for report in reports:
        end = {key: report[key] for key in END_KEYS} if report["kind"] == "end" else report["end"]
        if end is not None:
            ends[report["rank"]] = end
    ranks = [{**entry, "end": ends.get(entry["dp_rank"], entry["end"])} for entry in block["native"]["ranks"]]
    return {**block, "native": {**block["native"], "ranks": ranks}}
