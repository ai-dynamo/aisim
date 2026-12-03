# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Qwen3.8-Flash-Next (models/qwen4_exp.py) landed in SGLang v0.5.23. One release
# per file; earlier code is `git log -- <this file>` away.
__compat__ = "sglang==0.5.23"

"""
Qwen3.8-Flash-Next module collector for SGLang: the QSA attention module and the
per-layer embedding (PLE), one ``qwen38_module_perf`` table keyed by ``component``.

Every module is built through SGLang's own ServerArgs -> ModelRunner (dummy
weights) -> ScheduleBatch -> ForwardBatch pipeline from the pinned checkpoint's
config (collector/sglang/qwen38_checkpoints.py), with the decoder stack truncated
after the first QSA layer (and the PLE layer); the scheduler and forward-batch code build every piece
of attention, mamba, PLE and KV metadata. Unless noted, SGLang citations are
@v0.5.23 and relative to python/sglang/srt (kernel paths start at python/sglang/kernels).

Components and measurement boundaries:
  * ``qsa``: one ``Qwen4ExpAttentionDecoderLayer.self_attention`` call
    (models/qwen4_exp.py:1912-1974): qkv_proj with the output gate, the fused q/k
    norm and partial RoPE, the QSA indexer (index projection, compressed-key update
    and top-k block selection), sparse attention, the sigmoid gate and o_proj.
    o_proj is built with reduce_results=False (models/qwen3_5.py:1342-1350), so the
    attention-TP all-reduce is outside the call, and so are the hyper-connection
    mix and combine around it (qwen4_exp.py:1976-1995; those are mhc_module rows).
    The truncated stack keeps the checkpoint's layer indices (layers 0-2 GDN, layer
    3 the first QSA layer), so the checkpoint's per-layer quantization skip lists
    name the timed layer as serving loads it (BF16 attention in every artifact).
    Phases: ``context`` (prefill), ``generation`` (decode) and ``verify``: the MTP
    target verify, one TARGET_VERIFY call per point in which each of ``batch_size``
    requests runs ``seq_len`` = q_len draft tokens over ``prefix`` = x - q_len cached
    ones, so its last query token attends ``x`` KV entries (_run_qsa_verify_point).
    collector/skips.py leaves the verify cases out of the plan; see the entry's reason.
  * ``qsa_indexer`` (phase ``generation``): the QSA indexer's score kernel alone, the
    TileLang decode MQA kernel (``kernel_kernel``) one ``qsa_mqa_decode`` call launches
    (layers/attention/qsa/mqa.py:662-683, from QSAIndexer.select_decode_tokens,
    qsa_indexer.py:538-563), on ``batch_size`` query rows laid out as MTP target verify
    scores them: 4 rows per request, one request at absolute KV length ``x`` and the
    others at ``prefix`` (_qsa_indexer_layout). No module is built: the kernel runs on
    synthetic keys (deviation note at _run_qsa_indexer_point). Top-k, the indexer and
    QKV GEMMs, KV preparation, sparse attention and metadata are outside the boundary.
    For this component ``batch_size`` is the query rows, ``prefix`` the short requests'
    length and ``x`` the long request's. Rows carry the indexer geometry, no attention
    head counts, serving's KV-cache dtype and attention TP size as labels (the kernel
    reads no KV cache and is replicated across attention TP) and
    ``seq_len`` 4 (query rows per request); the kernel source names the CTAs per row
    the kernel ran with (``ctas16``, ``ctas256``).
  * ``ple``: ``Qwen4ExpPLELayer.forward`` on its consume path
    (qwen4_exp.py:1326-1436): rows already gathered to the device by start_prefetch
    are scaled, projected to key and value, normalized per stream, gated and run
    through the dilated short convolution with each request's state, on the native
    ``_prepare_ple_batch`` layout (qwen4_exp.py:246-407).
  * ``ple_gather``: the PLE table gather alone, the
    ``Qwen4ExpPinnedHostEmbedding.gather`` start_prefetch issues
    (qwen4_exp.py:994-1030, 1288-1324) from the table in serving's placement:
    pinned host memory read over UVA (the qwen4_exp model override turns
    ple_offload_embedding on for CUDA BF16 models, arg_groups/model_overrides/
    qwen4_exp.py:42-48). These rows are evidence for the overlap the consumer
    assumes, not a stage of the layer's critical path.
  * ``gdn_gated_norm``: the GDN layer's gated RMSNorm on its attention output and
    gate, SGLang's RMSNormGated (``_layer_norm_fwd_1pass``) built as
    Qwen3_5GatedDeltaNet builds it, once per GDN layer, on the rank's value heads
    (_run_gdn_gated_norm_point). No module is built. Token-major like PLE; the
    kernel source names the gate layout (strided in prefill, contiguous elsewhere).

Rows carry measurement_scope=local_compute: one rank's work, no collective, and
``seq_len``, the query tokens per request (gdn_perf and kda_perf carry the verify
draft width in the same column): x for context rows, 1 for generation rows, q_len for
verify rows, 4 for qsa_indexer rows (gdn_gated_norm rows: x for context, 1 for
generation, as PLE). A table written before the column reads x
(context) and 1 (generation).

Verify rows also carry two sub-times of the timed call, in milliseconds per call like
``latency``: ``indexer_latency``, the indexer's TileLang decode MQA scoring kernel
(``kernel_kernel``), and ``topk_latency``, its block top-k (``fast_topk_kernel``)
(_profile_qsa_sub_times). The rest of the call is ``latency - indexer_latency -
topk_latency``, so the three parts add up to the row's ``latency`` by construction, and
the collector refuses a row whose two sub-times exceed it (_latency_columns). In the
call the indexer follows the batch's longest request while the rest follows its mean
context, so a consumer can price each part at its own context. Every other row leaves
both columns empty; finalization stores them as float64 measurements (not identity),
null where unmeasured, and gives a table written before them null columns when it
merges (helper._qwen38_sub_time_columns).

Not collected: the MTP draft's QSA decode (role mtp_draft), which reuses the
draft-extend's top-k and skips the indexer (qwen4_exp.py:1863-1882). That path runs
only when the QSA backend holds the speculative worker's shared-index state
(qwen_sparse_attn_backend.py:1211-1220, QSAMTPSharedSparseIndices :159-215), which
the MTP draft worker creates and the target's draft-extend fills; a single
ModelRunner cannot reach it without fabricating that state.

Usage (inside the pinned SGLang image, collector/framework_manifest.yaml):
    python3 -m collector.sglang.collect_qwen38_module --component qsa --phase generation

The CLI selects plan rows (main, _cli_rows), so it runs no case collector/skips.py
leaves out, the verify cases included. Without --points it is a collection, and
collector/collect.py runs it (_collect_command): the one executor plans the
selected rows, runs them through run_qwen38_module_worker on the GPUs
CUDA_VISIBLE_DEVICES exposes and writes every table's record into --output-path
(errors_*.json, the finalized parquet and collection_meta.yaml with the collector
hash, the runtime and the case-plan hash). The path must hold no earlier results,
and the CLI exits non-zero unless every selected row was collected; it does not
resume (run the collect.py command it prints with --resume for that). With
--points it is a smoke or diagnosis on one plan row's build: explicit points are
not plan cases, so, like a collect.py failure replay (--cases-from), it needs an
output path without earlier results, keeps its rows in qwen38_module_points.csv
(a name collect.py never finalizes), and writes a diagnosis record,
collector_points.json (_run_points), instead of a collection record.
"""

import argparse
import gc
import glob
import json
import os
import shlex
import subprocess
import sys
import tempfile
import traceback
from array import array
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from importlib.metadata import version as get_version
from typing import NamedTuple

import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from collector.helper import (
    TRACE_CHILD_DIR_ENV,
    PhaseClock,
    benchmark_with_power,
    get_sm_version,
    log_perf,
    render_phase_totals,
    run_measurement_subprocess,
    stale_output_artifacts,
)
from collector.op_plans import plan, plan_cases
from collector.sglang.qwen38_checkpoints import (
    QWEN4EXP_ARCHITECTURE,
    checkpoint_config,
    pinned_revision,
    text_config,
    write_patched_checkpoint_dir,
)
from collector.sglang.runtime_compat import resolved_arg
from collector.sglang.runtime_limits import (
    KERNEL_LIMIT,
    kernel_limit_error,
    kv_pool_capacity_tokens,
    kv_pool_page_size,
    over_chunk,
    over_kv_pool,
    refusal_summary,
    refuse,
    required_kv_alloc_tokens,
    runtime_chunk_size,
    serving_memory_defaults,
    temporarily_chunked_alloc_extend,
)

# ═══════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════

# Perf-database dtype strings → SGLang ServerArgs values (--kv-cache-dtype,
# --qsa-indexer-dtype; mem_cache/qsa_kv_pool.py:36-44 resolves the latter).
SGLANG_KV_DTYPE = {"bfloat16": "bfloat16", "fp8": "fp8_e4m3"}
SGLANG_INDEXER_DTYPE = {"bfloat16": "bfloat16", "fp8_e4m3": "fp8_e4m3"}
MEASUREMENT_SCOPE = "local_compute"
_NONE = "none"
PERF_BASENAME = "qwen38_module_perf.txt"

# The ``ple`` (consume path) build shrinks ngram_vocab_size_base to this: see the
# deviation note at _ple_overrides.
_PLE_CONSUME_VOCAB_BASE = 1 << 16

_POINT_PHASE_TOTALS: dict[str, float] = {}


class PerfLogWriteError(RuntimeError):
    """Fail the subprocess when a measured row was not durably persisted."""


def get_qwen38_module_test_cases():
    return plan_cases("qwen38_module", "sglang", get_sm_version())


# ═══════════════════════════════════════════════════════════════════════
# Model geometry and surgery
# ═══════════════════════════════════════════════════════════════════════


def _declared_row(model_path: str) -> dict:
    """The model row of the plan (model_case_values.qwen38_module) for this checkpoint."""
    from collector.case_generator import _model_case_values

    for row in _model_case_values("qwen38_module", apply_model_filter=False):
        if row.get("model_path") == model_path or model_path in (row.get("model_aliases") or []):
            return row
    raise ValueError(f"no model_case_values.qwen38_module row declares {model_path!r}")


_GEOMETRY_FIELDS = (
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "indexer_n_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
    "max_position_embeddings",
)


def _checked_text_config(model_path: str) -> dict:
    """The pinned checkpoint's text config, failing loudly when it disagrees with the declared row."""
    config = text_config(checkpoint_config(model_path))
    declared = _declared_row(model_path)
    mismatched = {
        field: (declared.get(field), config.get(field))
        for field in _GEOMETRY_FIELDS
        if int(declared[field]) != int(config[field])
    }
    if mismatched:
        raise ValueError(f"{model_path}@{pinned_revision(model_path)} disagrees with its declared row: {mismatched}")
    return config


def _qsa_overrides(config: dict, tp_size: int) -> tuple[int, dict]:
    """The first QSA layer's index and the text-config surgery emulating one attention-TP rank.

    Serving shards query heads by attention TP and keeps max(1, kv // tp) KV heads,
    replicated when TP exceeds them (models/qwen3_5.py:1286-1304); the QSA indexer is
    a ReplicatedLinear with unsharded heads (layers/attention/qsa/qsa_indexer.py:
    81-87). The single-GPU build emulates a rank by shrinking the two attention head
    counts. The stack ends at the first full-attention layer, keeping its index, and
    builds no PLE (the timed call never reads it).
    """
    layer_types = list(config["layer_types"])
    qsa_layer = layer_types.index("full_attention")
    native_q, native_kv = int(config["num_attention_heads"]), int(config["num_key_value_heads"])
    if native_q % tp_size:
        raise ValueError(f"num_attention_heads={native_q} does not shard over attention TP {tp_size}")
    if (native_kv >= tp_size and native_kv % tp_size) or (native_kv < tp_size and tp_size % native_kv):
        raise ValueError(f"num_key_value_heads={native_kv} does not shard over attention TP {tp_size}")
    return qsa_layer, {
        "num_hidden_layers": qsa_layer + 1,
        "layer_types": layer_types[: qsa_layer + 1],
        "num_attention_heads": native_q // tp_size,
        "num_key_value_heads": max(1, native_kv // tp_size),
        "ple_layer_ids": [],
    }


def _ple_overrides(config: dict, component: str) -> tuple[int, dict]:
    """The PLE layer's index and the text-config surgery that truncates the stack.

    The stack keeps the checkpoint's layers through the PLE layer and the first QSA
    layer, whichever comes later, so the hybrid KV pool and the QSA attention backend
    are built for a full-attention layer as in every serving stack
    (mem_cache/kv_cache_configurator.py:2660-2700, attention_registry.py:483-493).

    PLE compute is replicated across attention TP (key/value projections are
    ReplicatedLinear and the norms and convolution span all hc streams,
    qwen4_exp.py:1059-1105); only the table is vocabulary-sharded, with an
    all-reduce of the gathered rows (:1032-1037). Every build is therefore TP 1.

    Deviation (component ``ple``, every SM): the build shrinks ngram_vocab_size_base
    to _PLE_CONSUME_VOCAB_BASE, which only sizes the n-gram table
    (qwen4_exp.py:590-650, 683-695). The timed consume path never reads the table:
    it starts from the rows start_prefetch already gathered and reads only the
    table's one-element weight_scale (qwen4_exp.py:1326-1342, 1344-1436), so the
    timed kernels and shapes are those of the full table, whose 47.7 GiB host
    allocation and dummy fill would otherwise gate these rows on host memory. The
    hashed ids index a smaller vocabulary, which the consume path does not see.
    ``ple_gather`` rows build the full table. Retire with a loader that can skip
    the table.
    """
    ple_ids = sorted(int(layer_id) for layer_id in config["ple_layer_ids"])
    if not ple_ids:
        raise ValueError("the checkpoint declares no PLE layer")
    ple_layer = ple_ids[0] - 1  # ple_layer_ids are 1-based (qwen4_exp.py:1461-1462)
    layer_types = list(config["layer_types"])
    num_layers = max(ple_layer, layer_types.index("full_attention")) + 1
    overrides = {
        "num_hidden_layers": num_layers,
        "layer_types": layer_types[:num_layers],
        "ple_layer_ids": [ple_ids[0]],
    }
    if component == "ple":
        overrides["ngram_vocab_size_base"] = _PLE_CONSUME_VOCAB_BASE
    return ple_layer, overrides


def _ple_table_bytes(config: dict) -> int:
    """A lower bound of the full PLE table: heads x per-head prime vocabulary (each >= the base) x row bytes.

    The rows of all (ngram_size - 1) * heads_per_ngram heads are ple_embed_dim / heads
    wide, one byte each in FP8 (qwen4_exp.py:575-650).
    """
    heads = (int(config["ngram_size"]) - 1) * int(config["heads_per_ngram"])
    row = int(config.get("ple_embed_dim") or config["hidden_size"]) // heads
    return heads * int(config["ngram_vocab_size_base"]) * row


# The cgroup v2 unified mount, then the v1 memory controller mount: (version, mount,
# limit file, usage file, memory.stat keys: page cache, its shared-memory part, dirty
# and under-writeback pages).
_CGROUP_MOUNTS = (
    ("v2", "/sys/fs/cgroup", "memory.max", "memory.current", ("file", "shmem", "file_dirty", "file_writeback")),
    (
        "v1",
        "/sys/fs/cgroup/memory",
        "memory.limit_in_bytes",
        "memory.usage_in_bytes",
        ("total_cache", "total_shmem", "total_dirty", "total_writeback"),
    ),
)
_PROC_SELF_CGROUP = "/proc/self/cgroup"


def _read_text(path: str) -> str | None:
    try:
        with open(path) as handle:
            return handle.read()
    except OSError:
        return None


def _own_cgroup_paths() -> dict[str, str]:
    """This process's cgroup path per hierarchy: ``"v2"`` from the ``0::<path>`` line,
    ``"v1"`` from the line whose controllers include ``memory``."""
    paths: dict[str, str] = {}
    for line in (_read_text(_PROC_SELF_CGROUP) or "").splitlines():
        hierarchy, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        if hierarchy == "0" and controllers == "":
            paths["v2"] = path
        elif "memory" in controllers.split(","):
            paths["v1"] = path
    return paths


def _cgroup_memory_headroom() -> float:
    """Bytes this process's memory cgroups can still charge (a Slurm --mem limit), or
    infinity when none limits it.

    The limit can sit on any ancestor of the process's own cgroup (Slurm puts it on
    the job or step cgroup), so every level from the process's cgroup up to the mount
    root is read and the smallest ``limit - (usage - reclaimable page cache)`` wins (the
    clean page cache: minus shared memory, dirty and writeback pages; pinned host
    buffers are anonymous). A stat without the shared-memory key discounts nothing. A
    level without a limit (``max``, an unlimited v1 value, or no file) does not bound
    it. Inside a container with its own cgroup namespace the path is ``/`` and only
    the container root is read.
    """
    own = _own_cgroup_paths()
    headroom = float("inf")
    for version, mount, limit_name, usage_name, stat_keys in _CGROUP_MOUNTS:
        path = own.get(version)
        if path is None or not os.path.isdir(mount):
            continue
        level = os.path.normpath(os.path.join(mount, path.lstrip("/")))
        while True:
            limit, usage = _read_text(os.path.join(level, limit_name)), _read_text(os.path.join(level, usage_name))
            if limit is not None and usage is not None and limit.strip().isdigit() and usage.strip().isdigit():
                stat = _read_text(os.path.join(level, "memory.stat")) or ""
                fields = {k: v for k, _, v in (line.partition(" ") for line in stat.splitlines())}
                # Clean page cache other than shared memory is reclaimable: earlier
                # rows' image and checkpoint reads must not count against the table.
                # Without the shared-memory key tmpfs cannot be told apart, so
                # nothing is discounted.
                reclaimable = 0
                if stat_keys[0] in fields and stat_keys[1] in fields:
                    cache, shmem, dirty, writeback = (int(fields.get(key, "0") or 0) for key in stat_keys)
                    reclaimable = max(0, cache - shmem - dirty - writeback)
                charged = max(0, int(usage) - reclaimable)
                # v1 reports "no limit" as a page-rounded huge value.
                if int(limit) < 2**62:
                    headroom = min(headroom, max(0.0, float(int(limit) - charged)))
            if os.path.normpath(level) == os.path.normpath(mount):
                break
            level = os.path.dirname(level)
    return headroom


_PROC_MEMINFO = "/proc/meminfo"


def _host_available_bytes() -> float:
    """The host's MemAvailable (free plus reclaimable page cache), not MemFree: a
    busy node's page cache would otherwise read as used."""
    for line in (_read_text(_PROC_MEMINFO) or "").splitlines():
        key, _, value = line.partition(":")
        if key == "MemAvailable":
            amount, _, unit = value.strip().partition(" ")
            if amount.isdigit():
                return float(int(amount) * (1024 if unit.strip() == "kB" else 1))
    return float(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))


def _refuse_host_table(config: dict) -> None:
    """Refuse a full-table build the host cannot hold, before allocating it.

    The pinned table (allocate_ple_host_table, models/qwen4_exp_ple_table.py:225-244)
    is filled by the dummy loader through an fp16 copy and an fp8 conversion
    (model_loader/weight_utils.py:1758-1776): about four table sizes at peak.
    """
    needed = 4 * _ple_table_bytes(config)
    available = min(_host_available_bytes(), _cgroup_memory_headroom())
    if needed > available:
        raise RuntimeError(
            f"{KERNEL_LIMIT}: does not fit: the full PLE table build needs ~{needed / 2**30:.1f} GiB of host "
            f"memory, {available / 2**30:.1f} GiB is available"
        )


def cleanup_distributed():
    import sglang.srt.distributed.parallel_state as parallel_state

    try:
        parallel_state.destroy_model_parallel()
    except Exception:
        pass


def load_model_runner(
    model_path: str,
    text_overrides: dict,
    tag: str,
    kv_cache_dtype: str,
    indexer_dtype: str,
    max_total_tokens: int | None,
    max_running_requests: int | None,
    device: str = "cuda:0",
):
    """Load an SGLang ModelRunner for the truncated Qwen4-Exp stack (dummy weights).

    Serving-selected defaults are not overridden: the attention backend and page
    size resolve through the qwen4_exp model override (page 64 for compressed QSA,
    arg_groups/model_overrides/qwen4_exp.py:57-96) and the QSA full-attention
    backend is SGLang's own for every hybrid GDN model with a QSA profile
    (layers/attention/attention_registry.py:483-493). ``kv_cache_dtype`` and
    ``indexer_dtype`` are the deployment's --kv-cache-dtype and --qsa-indexer-dtype
    (the latter needs SM90/SM100, qwen4_exp.py override :78-88; collector/skips.py
    leaves the other SMs out). max_running_requests / max_total_tokens /
    mem_fraction_static are harness resource knobs; chunked_prefill_size is left to
    SGLang's device-memory default, as serving derives it.
    """
    from collector.sglang.runtime_compat import free_local_port, init_runtime_config
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils import suppress_other_loggers

    suppress_other_loggers()
    device_str = str(device)
    gpu_id = int(device_str.split(":")[-1]) if ":" in device_str else 0
    local_dir = write_patched_checkpoint_dir(model_path, text_overrides, tag)

    server_args = ServerArgs(
        model_path=local_dir,
        dtype="auto",
        device="cuda",
        load_format="dummy",
        tp_size=1,
        trust_remote_code=True,
        disable_radix_cache=True,
        kv_cache_dtype=SGLANG_KV_DTYPE.get(kv_cache_dtype, "auto"),
        qsa_indexer_dtype=SGLANG_INDEXER_DTYPE.get(indexer_dtype, "auto"),
        attention_backend=None,
        max_total_tokens=max_total_tokens,
        chunked_prefill_size=None,
        mem_fraction_static=0.80,
        max_running_requests=max_running_requests,
    )
    _set_envs_and_config(server_args)
    model_config = ModelConfig.from_server_args(server_args)
    architecture = (model_config.hf_config.architectures or [None])[0]
    if architecture != QWEN4EXP_ARCHITECTURE:
        raise RuntimeError(f"SGLang loaded architecture={architecture!r}, expected {QWEN4EXP_ARCHITECTURE!r}")

    nccl_port = free_local_port()
    parallel_kwargs = init_runtime_config(server_args, gpu_id, nccl_port=nccl_port, model_config=model_config)
    model_runner = ModelRunner(
        model_config=model_config,
        mem_fraction_static=server_args.mem_fraction_static,
        gpu_id=gpu_id,
        nccl_port=nccl_port,
        **parallel_kwargs,
        server_args=server_args,
    )
    model_runner.alloc_memory_pool()
    model_runner.init_attention_backends()
    print(
        f"SGLang resolved: attention_backend={resolved_arg(server_args, 'attention_backend')}, "
        f"backend={type(model_runner.attn_backend).__name__}, "
        f"page_size={kv_pool_page_size(model_runner)}, kv={kv_cache_dtype}, indexer={indexer_dtype}, "
        f"chunked_prefill_size={resolved_arg(server_args, 'chunked_prefill_size')}, "
        f"ple_offload_embedding={resolved_arg(server_args, 'ple_offload_embedding')}"
    )
    return model_runner


def _text_model(model_runner):
    return model_runner.model.model


def _validate_qsa_layer(model_runner, layer, config: dict, tp_size: int) -> None:
    """The timed layer is a QSA attention layer emulating one rank of attention TP ``tp_size``."""
    from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend

    num_q = int(config["num_attention_heads"]) // tp_size
    num_kv = max(1, int(config["num_key_value_heads"]) // tp_size)
    if not getattr(layer, "is_qsa", False):
        raise RuntimeError("the timed layer built no QSA indexer")
    for name, actual, expected in (
        ("num_heads", layer.num_heads, num_q),
        ("num_kv_heads", layer.num_kv_heads, num_kv),
        ("head_dim", layer.head_dim, int(config["head_dim"])),
        ("indexer.index_n_heads", layer.indexer.index_n_heads, int(config["indexer_n_heads"])),
        ("indexer.index_head_dim", layer.indexer.index_head_dim, int(config["indexer_head_dim"])),
        ("indexer.token_topk", layer.indexer.token_topk, int(config["indexer_budget"])),
        ("indexer.compress_ratio", layer.indexer.compress_ratio, int(config["indexer_compress_ratio"])),
    ):
        if int(actual) != int(expected):
            raise RuntimeError(f"timed QSA layer {name}={actual}, expected {expected}")
    sparse = resolve_qsa_sparse_backend(model_runner.attn_backend)
    if type(sparse).__name__ != "QwenSparseAttnBackend":
        raise RuntimeError(f"full attention resolved to {type(sparse).__name__}, not QwenSparseAttnBackend")


# ═══════════════════════════════════════════════════════════════════════
# Batches
# ═══════════════════════════════════════════════════════════════════════


def _forward_ctx(model_runner, forward_batch):
    """SGLang's per-forward control context, as serving publishes it around every model
    forward (model_executor/forward_context.py; same use as collect_msa_module._forward_ctx)."""
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

    return forward_context(ForwardContext(attn_backend=model_runner.attn_backend), forward_batch=forward_batch)


def _make_reqs(batch_size: int, full_length: int):
    """Requests with a full_length-token prompt, as SGLang's offline batch builder makes
    them (benchmark/one_batch.py; collect_msa_module._make_reqs). Token ids feed the PLE
    n-gram hash only; any in-vocabulary id is a valid prompt."""
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    reqs = []
    for i in range(batch_size):
        prompt = array("q")
        prompt.frombytes(torch.randint(0, 10000, (full_length,), dtype=torch.int64).numpy().tobytes())
        req = Req(
            rid=str(i),
            origin_input_text="",
            origin_input_ids=prompt,
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.full_untruncated_fill_ids = array("q", prompt)
        req.logprob_start_len = 0
        req.extend_end = full_length
        reqs.append(req)
    return reqs


def _radix_disabled_tree_cache(model_runner):
    """The prefix cache of a --disable-radix-cache hybrid-SSM server: a disabled
    UnifiedRadixCache with the FULL and MAMBA components (mem_cache/registry.py:
    88-98 -> create_unified_radix_cache :149-191; CacheInitParams as
    mem_cache/kv_cache_builder.py:389-402 builds it). It matches, inserts and evicts
    nothing."""
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.unified_cache.components import ComponentType
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    return UnifiedRadixCache(
        CacheInitParams(
            disable=True,
            req_to_token_pool=model_runner.req_to_token_pool,
            token_to_kv_pool_allocator=model_runner.token_to_kv_pool_allocator,
            page_size=model_runner.token_to_kv_pool_allocator.page_size,
            tree_components=(ComponentType.FULL, ComponentType.MAMBA),
        )
    )


def _extend_round(model_runner, reqs, tree_cache, end: int):
    """One extend ScheduleBatch over [each request's cached prefix, end).

    Built as the scheduler builds a chunked-prefill round (ScheduleBatch.init_new +
    prepare_for_extend, managers/schedule_batch.py), non-overlap and
    non-speculative; the previous round's checkpoint (mem_cache/common.py
    checkpoint_kv_cache) made the earlier tokens its prefix. Prefill ids reach the
    forward stream as SGLang's offline builder hands them over (benchmark/one_batch.py).
    """
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    for req in reqs:
        req.extend_end = end
    batch = ScheduleBatch.init_new(
        reqs=reqs,
        req_to_token_pool=model_runner.req_to_token_pool,
        token_to_kv_pool_allocator=model_runner.token_to_kv_pool_allocator,
        tree_cache=tree_cache,
        model_config=model_runner.model_config,
        enable_overlap=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    new_tokens = sum(end - req.prefix_len for req in reqs)
    with temporarily_chunked_alloc_extend(model_runner, new_tokens):
        batch.prepare_for_extend()
    batch.input_ids = batch.prefill_input_ids_cpu.to(batch.device, non_blocking=True)
    batch.prefill_input_ids_cpu = None
    return batch


def _checkpoint(reqs, tree_cache) -> None:
    from sglang.srt.mem_cache.common import checkpoint_kv_cache

    for req in reqs:
        checkpoint_kv_cache(req, tree_cache)


def _forward_batch(model_runner, batch):
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    # return_hidden_states_before_norm=False mirrors the serving worker (managers/tp_worker.py).
    return ForwardBatch.init_new(batch, model_runner, return_hidden_states_before_norm=False)


def _positions(model_runner, forward_batch):
    """The positions the layer stack receives: the M-RoPE positions for an M-RoPE model
    (models/qwen3_vl.py:1630-1633; Qwen4-Exp enables it, qwen4_exp.py:2240-2245), else
    the 1-D ones; both are built by ForwardBatch.init_new."""
    if getattr(model_runner.model, "is_mrope_enabled", False):
        return forward_batch.mrope_positions
    return forward_batch.positions


def _hidden(num_tokens: int, width: int):
    """Seeded N(0, 1) bf16 activations standing in for the layer input (no checkpoint distribution)."""
    return torch.randn(num_tokens, width, dtype=torch.bfloat16, device="cuda")


def _history_round_tokens(model_runner, batch_size: int) -> int:
    """Tokens per request per history round: one serving prefill chunk shared by the batch, page-aligned."""
    page = kv_pool_page_size(model_runner)
    chunk = runtime_chunk_size(model_runner)
    return max(page, (chunk // max(batch_size, 1)) // page * page)


def _fill_qsa_history(model_runner, layer, reqs, tree_cache, history: int, hidden_size: int):
    """Write ``history`` cached tokens per request by running the layer's own prefill over them.

    Serving fills the KV cache, the indexer's compressed keys and its pending ring by
    the prefill forwards of the history (qsa_indexer.py update_key_state_and_compress
    :297-377; QSA backend forward_extend :1459-1564), chunk by chunk. The collector
    runs the same self_attention over each chunk of seeded activations, eagerly and
    outside the measurement, so the timed point reads a populated, untied cache.
    Returns the last round's ScheduleBatch (None without history).
    """
    batch = None
    start = 0
    step = _history_round_tokens(model_runner, len(reqs))
    while start < history:
        end = min(history, start + step)
        batch = _extend_round(model_runner, reqs, tree_cache, end)
        forward_batch = _forward_batch(model_runner, batch)
        with _forward_ctx(model_runner, forward_batch):
            model_runner.attn_backend.init_forward_metadata(forward_batch)
            layer.self_attention(
                positions=_positions(model_runner, forward_batch),
                hidden_states=_hidden(int(forward_batch.input_ids.shape[0]), hidden_size),
                forward_batch=forward_batch,
            )
        _checkpoint(reqs, tree_cache)
        start = end
    torch.cuda.synchronize()
    return batch


# ═══════════════════════════════════════════════════════════════════════
# Kernel identity
# ═══════════════════════════════════════════════════════════════════════


class _QsaKernelSpy:
    """Record which sparse-attention kernels one QSA call runs, without changing them.

    Wraps the QSA backend module's kernel entry points and the backend instance's
    trtllm-gen sparse method for one probe call, outside the measurement; the
    timed calls run unwrapped. Names follow the branch that ran
    (qwen_sparse_attn_backend.py:1392-1564 extend, :1890-2026 decode).

    With ``record_ctas`` it also records the CTAs per query row the indexer's TileLang
    decode MQA kernel was launched with: the level SGLang's own _decode_ctas_per_row
    returns for the rows actually passed to the kernel (qsa/mqa.py:549-554, called at
    :618 with q.shape[0]; the indexer scores decode, target-verify and draft-extend
    rows there, qsa/qsa_indexer.py:538-581, 775-788). The spy reads the value the
    kernel received instead of re-deriving it from the SM count.
    """

    def __init__(self, sparse_backend, *, record_ctas: bool = False):
        import sglang.srt.layers.attention.qwen_sparse_attn_backend as module

        self.module = module
        self.sparse_backend = sparse_backend
        self.ran: list[str] = []
        self.ctas: list[int] = []
        self._record_ctas = record_ctas
        self._saved: list[tuple[object, str, object]] = []

    def _patch(self, owner, name, wrapper):
        self._saved.append((owner, name, owner.__dict__.get(name, getattr(owner, name))))
        setattr(owner, name, wrapper)

    def __enter__(self):
        module, ran = self.module, self.ran

        def recording(label, fn):
            def wrapped(*args, **kwargs):
                ran.append(label)
                return fn(*args, **kwargs)

            return wrapped

        for name, label in (
            ("sparse_gqa_fwd_interface_triton", "triton_sparse_gqa"),
            ("sparse_gqa_fwd_interface_triton_ck", "triton_sparse_gqa_prefix"),
            ("sparse_gqa_packed_decode_triton", "triton_sparse_gqa_packed_decode"),
        ):
            if hasattr(module, name):
                self._patch(module, name, recording(label, getattr(module, name)))
        resolve_varlen = module._resolve_flash_attn_varlen_func

        def resolve_recorded():
            fn = resolve_varlen()
            return recording(f"varlen[{getattr(fn, '__module__', '?')}]", fn)

        self._patch(module, "_resolve_flash_attn_varlen_func", resolve_recorded)
        trtllm = self.sparse_backend._forward_trtllm_sparse

        def trtllm_recorded(*args, **kwargs):
            ran.append("trtllm_sparse_fused_kv" if kwargs.get("new_kv") is not None else "trtllm_sparse")
            return trtllm(*args, **kwargs)

        self._patch(self.sparse_backend, "_forward_trtllm_sparse", trtllm_recorded)
        if self._record_ctas:
            import sglang.srt.layers.attention.qsa.mqa as mqa

            choose_ctas = mqa._decode_ctas_per_row
            levels = self.ctas

            def ctas_recorded(*args, **kwargs):
                level = choose_ctas(*args, **kwargs)
                levels.append(int(level))
                return level

            self._patch(mqa, "_decode_ctas_per_row", ctas_recorded)
        return self

    def __exit__(self, *exc):
        for owner, name, value in reversed(self._saved):
            if owner is self.sparse_backend:
                delattr(owner, name)
            else:
                setattr(owner, name, value)
        return False

    def label(self) -> str:
        if not self.ran:
            raise RuntimeError("the QSA probe call ran no recognized sparse-attention kernel")
        return "+".join(dict.fromkeys(self.ran))

    def ctas_label(self) -> str:
        return _ctas_label(self.ctas)


def _ctas_label(levels) -> str:
    """The kernel_source token for the CTAs per query row the indexer's decode MQA kernel
    ran with (``ctas256``, ``ctas16`` or ``ctas1``), so a row shows which side of the
    indexer's CTA switch it timed."""
    if not levels:
        raise RuntimeError(
            "the QSA probe call ran no TileLang decode MQA kernel (qsa/mqa.py tilelang_qsa_mqa_decode); "
            "the indexer took another scoring path"
        )
    return "+".join(f"ctas{int(level)}" for level in dict.fromkeys(levels))


def _indexer_overlap(layer, num_tokens: int, capture_mode: bool) -> bool:
    """Whether self_attention runs the indexer on its alternate stream: only while capturing a
    graph outside a breakable graph, below _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD tokens
    (qwen4_exp.py:110, 1918-1926)."""
    from sglang.srt.models.qwen4_exp import _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD

    return (
        layer.is_qsa
        and layer.alt_stream is not None
        and capture_mode
        and num_tokens < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
    )


# The verify call's indexer and top-k kernels, as CUPTI names them. The indexer scores the
# query rows with the TileLang decode MQA kernel, whose prim_func ``kernel``
# (qsa/mqa.py:306-383) compiles to ``kernel_kernel``, launched by tilelang_qsa_mqa_decode
# (:614-628) through qsa_mqa_decode (:662-683) from QSAIndexer.select_decode_tokens
# (qsa/qsa_indexer.py:556-563), which _forward_impl calls for target verify (:775-788).
# The block top-k (block_topk 512, qsa_indexer.py:549-555) is the JIT fast_topk
# (qsa_indexer.py:567-574; kernels/ops/attention/fast_topk.py:38-70), whose
# FastTopKKernel::run launches sglang::fast_topk_detail::fast_topk_kernel<512, PDL>
# (kernels/jit/csrc/elementwise/fast_topk.cuh:214-245). The profiler demangles the
# template; the mangled form is matched too.
_QSA_INDEXER_KERNEL = "kernel_kernel"
_QSA_TOPK_KERNEL_TAGS = ("fast_topk_detail::fast_topk_kernel", "16fast_topk_detail16fast_topk_kernel")
# Replays of the call the sub-time profile averages, after its warm-up replays (the
# whole-call latency averages benchmark_with_power's 10 timed runs).
_SUB_TIME_WARMUPS = 3
_SUB_TIME_REPLAYS = 10


def _qsa_sub_kernel_times(trace_events, calls: int, device: int | None) -> tuple[float, float]:
    """Mean indexer and top-k kernel time (ms) per call, from the chrome-trace events of a
    torch-profiler run of ``calls`` QSA calls on ``device``.

    Each call launches the indexer kernel and the top-k kernel exactly once
    (_QSA_INDEXER_KERNEL, _QSA_TOPK_KERNEL_TAGS); any other count means the names do
    not identify the call's kernels, and the sub-times are refused.
    """
    durations: dict[str, list[float]] = {"indexer": [], "top-k": []}
    kernels = 0
    for event in trace_events:
        if event.get("cat") != "kernel":
            continue
        args = event.get("args") or {}
        if device is not None and args.get("device") is not None and int(args["device"]) != device:
            continue
        kernels += 1
        name = str(event.get("name", ""))
        if name == _QSA_INDEXER_KERNEL:
            durations["indexer"].append(float(event["dur"]))
        elif any(tag in name for tag in _QSA_TOPK_KERNEL_TAGS):
            durations["top-k"].append(float(event["dur"]))
    if not kernels:
        raise RuntimeError(
            "the QSA sub-time profile recorded no CUDA kernel: the torch profiler's CUPTI kernel tracing "
            "returned no kernel activity in this process, so the indexer and top-k times cannot be measured"
        )
    for part, values in durations.items():
        if len(values) != calls:
            raise RuntimeError(
                f"the QSA sub-time profile recorded {len(values)} {part} kernels over {calls} calls, "
                "not one per call; the kernel names do not identify the call's indexer and top-k"
            )
    # Chrome-trace durations are microseconds.
    return sum(durations["indexer"]) / calls / 1e3, sum(durations["top-k"]) / calls / 1e3


def _sub_time_profile_blocked() -> str | None:
    """Why the sub-time profile cannot run in this process, or None when it can. Under
    probe.trace_case (TRACE_CHILD_DIR_ENV) the measurement child already runs inside a torch
    profiler (probes/_traced_child.py), and a second one raises "Profiler is already
    enabled"; trace_case discards the child's rows."""
    if os.environ.get(TRACE_CHILD_DIR_ENV):
        return f"{TRACE_CHILD_DIR_ENV} is set (probe.trace_case)"
    profiler_enabled = getattr(getattr(torch, "autograd", None), "_profiler_enabled", None)
    if profiler_enabled is not None and profiler_enabled():
        return "a torch profiler is already active"
    return None


def _profile_qsa_sub_times(kernel_func, *, use_graph: bool) -> tuple[float, float] | None:
    """The indexer and top-k kernel times (ms) of one QSA call: (indexer, top-k), or None
    when another profiler already runs in this process (_sub_time_profile_blocked): that
    run's rows are discarded, and only then does _latency_columns take a verify row
    without sub-times.

    Measured on the built layer, inputs and metadata the whole-call latency was timed on,
    in the same execution mode: the caller runs this inside the same
    model_capture_mode(), and the call is captured into its own CUDA graph exactly as
    benchmark_with_power captures it (eagerly when that ran eagerly). After warm-up
    replays, the torch profiler (CUPTI kernel records) runs _SUB_TIME_REPLAYS replays,
    and each sub-time is the mean duration of its kernel per call
    (_qsa_sub_kernel_times). The kernels run where serving runs them: with the
    indexer overlap (qwen4_exp.py:1912-1947) the indexer chain runs on the layer's
    alternate stream beside qkv_proj and the q/k norm and RoPE, so a duration includes
    any contention with that overlap, as in serving's graph. The overlap also means a
    sub-time is on the call's critical path only while the alternate-stream chain is the
    longer one; the rest of the call (latency minus both sub-times) absorbs the
    difference.

    The profile replays a second capture of the call, not benchmark_with_power's
    graph, which that helper owns. A profile that records no kernel fails the point
    (_qsa_sub_kernel_times), after the whole call was timed. One possible cause is
    another CUPTI client: SGLang's own kernel benchmark (utils/bench_utils.py
    bench_kineto) skips its profiler under Nsight Systems for that reason.
    """
    blocked = _sub_time_profile_blocked()
    if blocked is not None:
        print(f"  [qwen38] QSA verify sub-times not profiled: {blocked}; this run's rows carry none")
        return None
    events = _profiled_kernel_events(
        kernel_func, use_graph=use_graph, warmups=_SUB_TIME_WARMUPS, replays=_SUB_TIME_REPLAYS
    )
    return _qsa_sub_kernel_times(events, _SUB_TIME_REPLAYS, torch.cuda.current_device())


def _profiled_kernel_events(kernel_func, *, use_graph: bool, warmups: int, replays: int) -> list[dict]:
    """The chrome-trace events of ``replays`` profiled runs of one call, after ``warmups``
    unprofiled ones: the call captured into its own CUDA graph and replayed when
    ``use_graph``, run eagerly otherwise, under the torch profiler (CUPTI kernel records)."""
    from torch.profiler import ProfilerActivity, profile

    graph = None
    run = kernel_func
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            kernel_func()
        run = graph.replay
    try:
        for _ in range(warmups):
            run()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as profiler:
            for _ in range(replays):
                run()
            torch.cuda.synchronize()
        fd, path = tempfile.mkstemp(prefix="qwen38-kernel-times-", suffix=".json")
        os.close(fd)
        try:
            profiler.export_chrome_trace(path)
            with open(path) as trace:
                return json.load(trace).get("traceEvents", [])
        finally:
            os.unlink(path)
    finally:
        del graph, run


# ═══════════════════════════════════════════════════════════════════════
# QSA points
# ═══════════════════════════════════════════════════════════════════════


def _serving_decode_graph_batch(model_runner, batch_size: int, target_tp_size: int) -> int | None:
    """The captured batch serving replays this decode batch on, or None when decode runs eagerly.

    DecodeCudaGraphRunner pads a batch to the next captured size
    (model_executor/runner/decode_cuda_graph_runner.py); the sizes come from
    generate_decode_cuda_graph_batch_sizes over the decode max_bs
    (arg_groups/cuda_graph_hook.py:500-532), which serving derives from device memory
    and its TP size (runtime_limits.serving_memory_defaults). Same as
    collect_msa_module._serving_decode_graph_batch.
    """
    decode_cfg = resolved_arg(model_runner.server_args, "cuda_graph_config").decode
    if decode_cfg.backend == "disabled":
        return None
    from sglang.srt.arg_groups.cuda_graph_hook import generate_decode_cuda_graph_batch_sizes

    capture_bs = generate_decode_cuda_graph_batch_sizes(
        model_runner.server_args, serving_memory_defaults(target_tp_size)[1]
    )
    return next((int(bs) for bs in sorted(capture_bs) if int(bs) >= batch_size), None)


def _run_qsa_context_point(model_runner, layer, config, batch_size, prefix, x, *, device):
    """Time one QSA prefill point eagerly; returns (latency_ms, power_stats, kernel_source, used_cuda_graph).

    Deviation (every SM): serving runs prefill under the breakable prefill CUDA graph
    (model_executor/cuda_graph_config.py default_prefill_backend): the indexer runs in
    an eager break (_breakable_qsa_indexer, qwen4_exp.py:131-149, 1838-1861) and the
    sparse attention eagerly between segments (layers/radix_attention.py
    _eager_attention), on the same kernels and metadata as here, while qkv_proj, the
    q/k norm and RoPE, the gate and o_proj replay from captured segments at the token
    count padded to the capture bucket. This collector launches them eagerly at the
    real token count: launch overhead reads high for short prefills, bucket padding
    makes serving's GEMMs larger than timed; neither is measured. Same deviation as
    the DSA and MSA prefill tables (collect_msa_module._run_prefill_point).
    """
    from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend

    clock = PhaseClock()
    model_runner.req_to_token_pool.clear()
    model_runner.token_to_kv_pool_allocator.clear()
    hidden_size = int(config["hidden_size"])
    try:
        reqs = _make_reqs(batch_size, prefix + x)
        tree_cache = _radix_disabled_tree_cache(model_runner)
        _fill_qsa_history(model_runner, layer, reqs, tree_cache, prefix, hidden_size)
        clock.mark("history")
        batch = _extend_round(model_runner, reqs, tree_cache, prefix + x)
        forward_batch = _forward_batch(model_runner, batch)
        with _forward_ctx(model_runner, forward_batch):
            model_runner.attn_backend.init_forward_metadata(forward_batch)
        positions = _positions(model_runner, forward_batch)
        hidden_states = _hidden(batch_size * x, hidden_size)
        clock.mark("inputs")

        def kernel_func():
            with _forward_ctx(model_runner, forward_batch):
                return layer.self_attention(
                    positions=positions, hidden_states=hidden_states, forward_batch=forward_batch
                )

        with _QsaKernelSpy(resolve_qsa_sparse_backend(model_runner.attn_backend)) as spy:
            kernel_func()
        torch.cuda.synchronize()
        overlap = _indexer_overlap(layer, batch_size * x, capture_mode=False)
        with benchmark_with_power(
            device=torch.device(device),
            kernel_func=kernel_func,
            num_warmups=8,
            num_runs=10,
            repeat_n=1,
            allow_graph_fail=False,
            use_cuda_graph=False,
        ) as results:
            pass
        clock.mark("bench")
        source = f"sglang_qsa_context[{spy.label()}{',indexer_overlap' if overlap else ''}]"
        return results["latency_ms"], results["power_stats"], source, False
    finally:
        model_runner.req_to_token_pool.clear()
        model_runner.token_to_kv_pool_allocator.clear()
        torch.cuda.empty_cache()
        clock.add_to(_POINT_PHASE_TOTALS)
        print(f"  [qwen38 point timing] qsa context b={batch_size}, prefix={prefix}, x={x}: {clock.render()}")


def _run_qsa_decode_point(model_runner, layer, config, batch_size, x, target_tp_size, graph_state, *, device):
    """Time one QSA decode point at absolute KV length ``x``; returns
    (latency_ms, power_stats, kernel_source, used_cuda_graph).

    The requests cache x - 1 tokens (written by the layer's own prefill, see
    _fill_qsa_history) and decode one, so the step attends x KV entries. The call is
    timed under a captured CUDA graph exactly where serving replays one
    (_serving_decode_graph_batch), in the sequence DecodeCudaGraphRunner runs:
    init_cuda_graph_state once per runner (decode_cuda_graph_runner.py:429), capture
    metadata with init_forward_metadata_out_graph(in_capture=True) (:1400), the
    replay refresh init_forward_metadata_out_graph before replays (:1812) — for the
    QSA backend that refresh fills the compressed page table, write slots and ring
    state the captured kernels read (qwen_sparse_attn_backend.py:1001-1203) — and the
    capture inside model_capture_mode() (:599), the mode the indexer's alt-stream
    overlap keys on (qwen4_exp.py:1918-1926).
    """
    from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend
    from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode

    clock = PhaseClock()
    model_runner.req_to_token_pool.clear()
    model_runner.token_to_kv_pool_allocator.clear()
    hidden_size = int(config["hidden_size"])
    graph_batch = _serving_decode_graph_batch(model_runner, batch_size, target_tp_size)
    if graph_batch is not None and graph_batch != batch_size:
        raise RuntimeError(
            f"decode batch {batch_size} replays on serving's padded graph batch {graph_batch}; "
            "the collector times captured batch sizes only"
        )
    use_graph = graph_batch is not None
    try:
        reqs = _make_reqs(batch_size, x - 1)
        tree_cache = _radix_disabled_tree_cache(model_runner)
        batch = _fill_qsa_history(model_runner, layer, reqs, tree_cache, x - 1, hidden_size)
        if batch is None:
            raise ValueError(f"a decode point needs cached history; x={x}")
        clock.mark("history")
        # The sampled token of the previous step (benchmark/one_batch.py); prepare_for_decode
        # allocates its slot and advances seq_lens to x (managers/schedule_batch.py).
        for req in reqs:
            req.output_ids.append(0)
        batch.input_ids = torch.zeros(batch_size, dtype=torch.int64, device=batch.device)
        batch.prepare_for_decode()
        forward_batch = _forward_batch(model_runner, batch)
        backend = model_runner.attn_backend
        with _forward_ctx(model_runner, forward_batch):
            if use_graph:
                if not graph_state:
                    max_bs = int(serving_memory_defaults(target_tp_size)[1])
                    backend.init_cuda_graph_state(max_bs, max_bs)
                    graph_state["max_bs"] = max_bs
                backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
                backend.init_forward_metadata_out_graph(forward_batch)
            else:
                backend.init_forward_metadata(forward_batch)
        positions = _positions(model_runner, forward_batch)
        hidden_states = _hidden(batch_size, hidden_size)
        clock.mark("inputs")

        def kernel_func():
            with _forward_ctx(model_runner, forward_batch):
                return layer.self_attention(
                    positions=positions, hidden_states=hidden_states, forward_batch=forward_batch
                )

        with model_capture_mode() if use_graph else nullcontext():
            with _QsaKernelSpy(resolve_qsa_sparse_backend(backend)) as spy:
                kernel_func()
            torch.cuda.synchronize()
            with benchmark_with_power(
                device=torch.device(device),
                kernel_func=kernel_func,
                num_warmups=8,
                num_runs=10,
                repeat_n=1,
                allow_graph_fail=False,
                use_cuda_graph=use_graph,
            ) as results:
                pass
        clock.mark("bench")
        overlap = _indexer_overlap(layer, batch_size, capture_mode=use_graph)
        source = f"sglang_qsa_decode[{spy.label()}{',indexer_overlap' if overlap else ''}]"
        used_graph = bool(results.get("used_cuda_graph", use_graph))
        return results["latency_ms"], results["power_stats"], source, used_graph
    finally:
        model_runner.req_to_token_pool.clear()
        model_runner.token_to_kv_pool_allocator.clear()
        torch.cuda.empty_cache()
        clock.add_to(_POINT_PHASE_TOTALS)
        print(f"  [qwen38 point timing] qsa decode b={batch_size}, x={x}: {clock.render()}")


def _verify_forward_batch(model_runner, reqs, tree_cache, cached: int, q_len: int):
    """The TARGET_VERIFY ForwardBatch of ``q_len`` chain draft tokens per request after
    ``cached`` committed ones, as eagle_prepare_for_verify builds it
    (speculative/eagle_utils.py:305-414) for --speculative-algorithm NEXTN, an EAGLE
    alias (speculative/spec_registry.py:183, spec_info.py:50-61), with
    --speculative-eagle-topk 1 (the only QSA verify, qwen_sparse_attn_backend.py:284-300).

    Each input and its serving population site:
      * draft KV slots: serving reserves them in the decode step before the draft, with
        the paged extend allocator continuing each request's last page
        (eagle_prepare_for_decode -> alloc_for_spec_decode, eagle_utils.py:857-921,
        mem_cache/allocation.py:780-855), and verify writes the q_len slots after the
        committed length (assign_extend_cache_locs_uniform_func, eagle_utils.py:357-364).
        One extend round over [cached, cached + q_len) allocates and maps those slots
        with the same allocator; serving's further reserve is never read by verify.
      * seq_lens: the committed length, verify's start offset (eagle_utils.py:360).
      * input_ids: the draft tokens (eagle_utils.py:343); the round's in-vocabulary ids.
      * positions: committed length plus draft depth, cached .. cached + q_len - 1 for a
        topk-1 chain (build_tree_kernel_efficient, eagle_utils.py:207-226), read from
        spec_info by ForwardBatch.init_new (model_executor/forward_batch_info.py:1218-1223),
        which derives the M-RoPE positions from them (:1270-1275, 1519-1538).
      * spec_info: EagleVerifyInput as the target verify graph runner captures it
        (model_executor/runner/decode_cuda_graph_runner.py:2085-2099): topk 1,
        draft_token_num q_len, spec_steps q_len - 1, no tree links; the QSA kernels read
        no custom mask (they mask causally by position).
      * capture_hidden_mode FULL (eagle_utils.py:385-396).
    """
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode
    from sglang.srt.speculative.eagle_info import EagleVerifyInput
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    batch = _extend_round(model_runner, reqs, tree_cache, cached + q_len)
    batch.seq_lens = batch.seq_lens - q_len
    batch.seq_lens_cpu = batch.seq_lens_cpu - q_len
    if batch.orig_seq_lens is not None:
        batch.orig_seq_lens = batch.orig_seq_lens - q_len
    batch.seq_lens_sum = None
    depth = torch.arange(q_len, dtype=torch.int64, device=batch.seq_lens.device)
    positions = (batch.seq_lens.to(torch.int64)[:, None] + depth).flatten()
    batch.spec_algorithm = SpeculativeAlgorithm.EAGLE
    batch.spec_info = EagleVerifyInput(
        draft_token=batch.input_ids,
        custom_mask=None,
        positions=positions,
        retrieve_index=None,
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_cum_len=None,
        spec_steps=q_len - 1,
        topk=1,
        draft_token_num=q_len,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        seq_lens_sum=int(batch.seq_lens_cpu.sum()),
        seq_lens_cpu=batch.seq_lens_cpu,
    )
    batch.forward_mode = ForwardMode.TARGET_VERIFY
    return ForwardBatch.init_new(
        batch, model_runner, capture_hidden_mode=CaptureHiddenMode.FULL, return_hidden_states_before_norm=False
    )


def _decode_graphs_enabled(model_runner) -> bool:
    """Whether serving captures the decode-family CUDA graphs; with speculative decoding
    the same switch governs the target verify graph (model_runner_components/
    cuda_graph_setup.py:731-734, 751-759)."""
    return resolved_arg(model_runner.server_args, "cuda_graph_config").decode.backend != "disabled"


def _run_qsa_verify_point(model_runner, layer, config, batch_size, prefix, x, target_tp_size, graph_state, *, device):
    """Time one QSA target-verify point; returns (latency_ms, power_stats, kernel_source, used_cuda_graph,
    (indexer_ms, topk_ms)).

    Each request caches ``prefix`` = x - q_len tokens (written by the layer's own
    prefill, see _fill_qsa_history) and verifies q_len draft tokens (_verify_forward_batch),
    so its last query token attends x KV entries. Serving runs MTP verify under the
    target verify CUDA graph (log "Capture target verify CUDA graph ...
    num_tokens_per_req=4", cuda_graph_setup.py:751-759): DecodeCudaGraphRunner in
    TARGET_VERIFY mode (model_executor/runner/decode_cuda_graph_runner.py:360-367) with
    q_len tokens per request (:357-359). The call is timed under a captured CUDA graph
    in the sequence that runner runs: init_cuda_graph_state(max_bs, max_bs * q_len) once
    per runner (:424-429), capture metadata with init_forward_metadata_out_graph(
    in_capture=True) (:1400), the replay refresh init_forward_metadata_out_graph before
    replays (:1812) — for the QSA backend the refresh lays out the q_len rows of each
    request and fills their compressed page table, write slots and ring state
    (qwen_sparse_attn_backend.py:385-477, 1001-1145) — and the capture inside
    model_capture_mode() (:599), which the indexer's alt-stream overlap keys on
    (qwen4_exp.py:1912-1926). The runner calls these on the hybrid backend, which runs
    them on the QSA and GDN backends (hybrid_linear_attn_backend.py:1257-1265,
    1361-1363); only the QSA metadata is read by the timed layer. Serving's QSA verify
    mask buffer (qwen_sparse_attn_backend.py:840-847) is never read by the QSA kernels
    (is_read=False, verify_mask.py:57-81); this non-speculative runner allocates none.

    The kernel source names the sparse-attention kernel, the indexer overlap and the
    CTAs per query row of the indexer's decode MQA kernel (_QsaKernelSpy). After the
    whole call is timed, the indexer and top-k kernel times of the same call are
    profiled in the same capture mode (_profile_qsa_sub_times).

    Deviation (every SM): serving pads a verify batch to the next batch of the
    deployment's captured verify graph list (DecodeCudaGraphRunner.load_batch,
    :1628; the list from runner/base_cuda_graph_runner.py get_batch_sizes_to_capture and
    arg_groups/cuda_graph_hook.py:500 generate_decode_cuda_graph_batch_sizes under the
    deployment's --cuda-graph-max-bs, so it differs per deployment) and replays that
    graph, padding rows included; the indexer's CTA level is chosen from the padded row count. This
    collector times every batch at exactly that batch under a graph captured for it, so
    the row at a batch serving pads is a lower bound for serving at that batch. The
    consumer reads the row at the deployment's padded batch; every batch to 16 is a
    planned row, so no padded batch is interpolated. Retire only if the consumer
    cannot pad.
    """
    from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend
    from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode

    q_len = x - prefix
    if prefix < 1 or q_len < 1:
        raise ValueError(f"a verify point caches at least one token and verifies at least one; prefix={prefix}, x={x}")
    clock = PhaseClock()
    model_runner.req_to_token_pool.clear()
    model_runner.token_to_kv_pool_allocator.clear()
    hidden_size = int(config["hidden_size"])
    use_graph = _decode_graphs_enabled(model_runner)
    try:
        reqs = _make_reqs(batch_size, x)
        tree_cache = _radix_disabled_tree_cache(model_runner)
        _fill_qsa_history(model_runner, layer, reqs, tree_cache, prefix, hidden_size)
        clock.mark("history")
        forward_batch = _verify_forward_batch(model_runner, reqs, tree_cache, prefix, q_len)
        backend = model_runner.attn_backend
        with _forward_ctx(model_runner, forward_batch):
            if use_graph:
                if not graph_state:
                    max_bs = int(serving_memory_defaults(target_tp_size)[1])
                    backend.init_cuda_graph_state(max_bs, max_bs * q_len)
                    graph_state.update(max_bs=max_bs, q_len=q_len)
                if graph_state["q_len"] != q_len or batch_size > graph_state["max_bs"]:
                    raise RuntimeError(
                        f"verify batch {batch_size} x {q_len} tokens does not fit the CUDA-graph state "
                        f"(max_bs={graph_state['max_bs']}, q_len={graph_state['q_len']})"
                    )
                backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
                backend.init_forward_metadata_out_graph(forward_batch)
            else:
                backend.init_forward_metadata(forward_batch)
        positions = _positions(model_runner, forward_batch)
        hidden_states = _hidden(batch_size * q_len, hidden_size)
        clock.mark("inputs")

        def kernel_func():
            with _forward_ctx(model_runner, forward_batch):
                return layer.self_attention(
                    positions=positions, hidden_states=hidden_states, forward_batch=forward_batch
                )

        with model_capture_mode() if use_graph else nullcontext():
            with _QsaKernelSpy(resolve_qsa_sparse_backend(backend), record_ctas=True) as spy:
                kernel_func()
            torch.cuda.synchronize()
            with benchmark_with_power(
                device=torch.device(device),
                kernel_func=kernel_func,
                num_warmups=8,
                num_runs=10,
                repeat_n=1,
                allow_graph_fail=False,
                use_cuda_graph=use_graph,
            ) as results:
                pass
            clock.mark("bench")
            sub_times = _profile_qsa_sub_times(kernel_func, use_graph=use_graph)
        clock.mark("sub_times")
        overlap = _indexer_overlap(layer, batch_size * q_len, capture_mode=use_graph)
        source = f"sglang_qsa_verify[{spy.label()}{',indexer_overlap' if overlap else ''},{spy.ctas_label()}]"
        used_graph = bool(results.get("used_cuda_graph", use_graph))
        return results["latency_ms"], results["power_stats"], source, used_graph, sub_times
    finally:
        model_runner.req_to_token_pool.clear()
        model_runner.token_to_kv_pool_allocator.clear()
        torch.cuda.empty_cache()
        clock.add_to(_POINT_PHASE_TOTALS)
        print(f"  [qwen38 point timing] qsa verify b={batch_size}, q_len={q_len}, x={x}: {clock.render()}")


# ═══════════════════════════════════════════════════════════════════════
# QSA indexer points (component qsa_indexer)
# ═══════════════════════════════════════════════════════════════════════

# Query rows per request: MTP target verify (--speculative-algorithm NEXTN,
# --speculative-num-steps 3) scores --speculative-num-draft-tokens = 4 rows per request,
# each at its own length (qwen_sparse_attn_backend.py _graph_speculative_layout :385-477).
QSA_INDEXER_ROWS_PER_REQUEST = 4
# Full-KV tokens per page for compressed QSA (arg_groups/model_overrides/qwen4_exp.py:89-96).
_QSA_PAGE_TOKENS = 64
# Each point is timed on two seeded N(0, 1) key fills (the key-content independence
# check), with these profiled replays per fill after its warm-up replays.
_QSA_INDEXER_KEY_SEEDS = (0, 1)
_QSA_INDEXER_QUERY_SEED = 2
_QSA_INDEXER_WARMUPS = 5
_QSA_INDEXER_REPLAYS = 20


class _QsaIndexerLayout(NamedTuple):
    """The decode MQA inputs of one qsa_indexer point, as host values (no device memory)."""

    rows: int
    query_heads: int  # indexer heads padded to the kernel's multiple of 8
    head_dim: int
    compressed_page: int  # compressed keys per full-KV page
    pages: int  # pages of the synthetic compressed cache, the reserved page 0 included
    max_pages: int  # the CUDA-graph page-table width
    page_table: list  # one row per query row: its request's page ids, then zeros
    context_lens: list  # compressed keys each query row reads
    min_scored_len: int


def _qsa_indexer_layout(config: dict, rows: int, l_short: int, l_long: int) -> _QsaIndexerLayout:
    """The serving-like decode MQA inputs of ``rows`` query rows: one request at absolute
    KV length ``l_long``, the other rows / 4 - 1 at ``l_short``, the long request first.

    Each input and its serving population site:
      * rows: target verify scores 4 query rows per request, request i's rows at the
        sequence lengths L - 3 .. L (_graph_speculative_layout,
        qwen_sparse_attn_backend.py:385-477, row_lengths prefix_len + 1 .. seq_len). The
        kernel's grid runs every row's first CTA before any row's second (mqa.py:336,
        T.Kernel(batch, ctas_per_row)), so where the long request sits among the rows
        changes only the order within one CTA slice.
      * context_lens: each row's compressed length, floor(row length / compress_ratio)
        (_update_qsa_cuda_graph_metadata :1159-1161; compressed_decode_view,
        qsa/metadata.py:298-324).
      * page_table: each row holds its request's full-KV page ids
        (_update_qsa_cuda_graph_metadata :1194-1203, one row per query row :455-457), in
        the graph-wide table of width ceil(ceil(max_context_len / ratio) / compressed page)
        (init_cuda_graph_state :850-875); max_context_len is the model's context length
        (:237), the checkpoint's max_position_embeddings without --context-length. The
        kernel reads page id p as compressed slots p * compressed_page + block
        (metadata.py:307-311), so the synthetic cache holds one compressed page per
        full-KV page. Pages are handed out in request order from page 1, never the
        pool's reserved page 0.
      * query heads: the indexer's q is padded to a multiple of 8 heads for the decode MQA
        kernel (qsa_indexer.py:760-765, padded by the fused prep :200-214).
      * min_scored_len: block_topk (indexer_budget / compress_ratio, qsa_indexer.py:73) on
        the fast_topk path, which CUDA takes when block_topk is 512 (:551-563); else 0. A
        row whose compressed length is at most it is not scored (mqa.py:347).
    """
    per_request = QSA_INDEXER_ROWS_PER_REQUEST
    ratio = int(config["indexer_compress_ratio"])
    compressed_page = _QSA_PAGE_TOKENS // ratio
    max_context_len = int(config["max_position_embeddings"])
    if l_long > max_context_len:
        raise ValueError(f"L_long={l_long} exceeds the model's context length {max_context_len}")
    max_blocks = -(-max_context_len // ratio)
    max_pages = max(1, -(-max_blocks // compressed_page))
    block_topk = int(config["indexer_budget"]) // ratio
    page_table, context_lens = [], []
    next_page = 1
    for length in [l_long] + [l_short] * (rows // per_request - 1):
        count = -(-length // _QSA_PAGE_TOKENS)
        table = list(range(next_page, next_page + count)) + [0] * (max_pages - count)
        next_page += count
        for row_length in range(length - per_request + 1, length + 1):
            page_table.append(table)
            context_lens.append(row_length // ratio)
    return _QsaIndexerLayout(
        rows=rows,
        query_heads=-(-int(config["indexer_n_heads"]) // 8) * 8,
        head_dim=int(config["indexer_head_dim"]),
        compressed_page=compressed_page,
        pages=next_page,
        max_pages=max_pages,
        page_table=page_table,
        context_lens=context_lens,
        min_scored_len=block_topk if block_topk == 512 else 0,
    )


def _qsa_indexer_bytes(layout: _QsaIndexerLayout) -> int:
    """Device bytes a point allocates: the bfloat16 compressed cache and query, the int32
    page table and context lengths, and one float32 logits buffer (rows x max_model_len).
    The captured graphs' own logits (at most 134 MB at 512 rows) fall inside the 10 %
    margin _qsa_indexer_refusal keeps."""
    max_model_len = layout.max_pages * layout.compressed_page
    return (
        layout.pages * layout.compressed_page * layout.head_dim * 2
        + layout.rows * layout.query_heads * layout.head_dim * 2
        + layout.rows * (layout.max_pages + 1) * 4
        + layout.rows * max_model_len * 4
    )


def _qsa_indexer_refusal(config: dict, shape, free_bytes: int) -> str | None:
    """Why the device cannot hold a qsa_indexer point's inputs, refused before allocating them."""
    rows, l_short, l_long = shape
    needed = _qsa_indexer_bytes(_qsa_indexer_layout(config, rows, l_short, l_long))
    if needed > 0.9 * free_bytes:
        return (
            f"{KERNEL_LIMIT}: does not fit: the decode MQA inputs need {needed / 2**30:.1f} GiB of device "
            f"memory, {free_bytes / 2**30:.1f} GiB is free"
        )
    return None


def _decode_mqa_kernel_durations(trace_events, replays: int, device: int | None) -> list[float]:
    """Per-call durations (ms) of the indexer's decode MQA kernel from the chrome-trace
    events of ``replays`` profiled replays of one qsa_mqa_decode call on ``device``.

    The call launches that kernel (_QSA_INDEXER_KERNEL) and nothing else: the inputs are
    already in the kernel's dtypes, layout and head padding, and the logits are allocated
    unfilled (min_scored_len > 0, mqa.py:583-593). Another kernel, or another count, means
    the call did not run as serving's does, and the durations are refused."""
    durations = []
    kernels = 0
    for event in trace_events:
        if event.get("cat") != "kernel":
            continue
        args = event.get("args") or {}
        if device is not None and args.get("device") is not None and int(args["device"]) != device:
            continue
        kernels += 1
        if str(event.get("name", "")) == _QSA_INDEXER_KERNEL:
            durations.append(float(event["dur"]) / 1e3)
    if not kernels:
        raise RuntimeError(
            "the QSA indexer profile recorded no CUDA kernel: the torch profiler's CUPTI kernel tracing "
            "returned no kernel activity in this process"
        )
    if len(durations) != replays or kernels != replays:
        raise RuntimeError(
            f"the QSA indexer profile recorded {len(durations)} decode MQA kernels and {kernels} kernels in all "
            f"over {replays} calls, not the one kernel per call qsa_mqa_decode launches in serving"
        )
    return durations


@contextmanager
def _recorded_cta_levels(mqa, levels: list):
    """Record the CTAs per query row SGLang's _decode_ctas_per_row hands the decode MQA
    kernel (qsa/mqa.py:549-554, called at :618 with q.shape[0]) during one probe call;
    the value the kernel received, not one re-derived from the SM count."""
    choose = mqa._decode_ctas_per_row

    def recorded(*args, **kwargs):
        level = choose(*args, **kwargs)
        levels.append(int(level))
        return level

    mqa._decode_ctas_per_row = recorded
    try:
        yield
    finally:
        mqa._decode_ctas_per_row = choose


def _run_qsa_indexer_point(config, rows, l_short, l_long, *, device):
    """Time the QSA indexer's score kernel alone at one point; returns
    (latency_ms, power_stats, kernel_source, used_cuda_graph).

    The call is SGLang's own qsa_mqa_decode (qsa/mqa.py:662-683), as select_decode_tokens
    makes it for decode, target verify and draft extend (qsa_indexer.py:538-563,
    775-788), on the inputs _qsa_indexer_layout builds. It is captured in a CUDA graph,
    as serving's verify graph holds it, and the row's latency is the kernel's own device
    time per call: the median of its CUPTI durations over _QSA_INDEXER_REPLAYS profiled
    replays on each of the two key fills, each after _QSA_INDEXER_WARMUPS warm-up replays.
    The replays run back to back, so the cache is warm, as for the other qwen38_module rows.
    Every point prints both fills' medians, their difference and a verdict, the
    key-content independence check (_qsa_indexer_latency).

    Deviation (every SM): kernel alone, synthetic keys. The compressed keys and the query
    are seeded N(0, 1) values, not keys the indexer wrote from real activations; serving
    writes them in the prefill forwards of the history (the qsa rows run those,
    _fill_qsa_history), which at 512 rows of 131,072 tokens would be about 16.6 million
    prefill tokens per point. The kernel's time depends on context_lens and the CTAs per
    row, not on the key contents: it reads every key of a scored row and runs the same
    GEMM, ReLU and sum whatever the values (qsa/mqa.py:326-383). Three differences from
    serving remain, each likely to make these rows read low:
      * Contention: serving's verify graph runs the indexer chain on the layer's alternate
        stream beside qkv_proj, the q/k norm and RoPE below 1024 tokens
        (qwen4_exp.py:110, 1918-1947), every row count here; this kernel runs alone.
      * Cache: back-to-back replays keep the keys in L2 when they fit. At L_short 2048
        only the long request is scored (the short rows' 511-512 compressed keys are at or
        below min_scored_len), so at most 16 MiB is read and stays cached; small batches
        at L_short 32768 (about 34 MiB at 40 rows) likely fit too. In serving the other
        layers' kernels run between two calls of this layer.
      * Layout: the pages are contiguous per request, where serving's allocator may
        scatter them.
    The serving smoke check (one point near R 48, 108k / 187k tokens, against serving's
    per-call kernel time) bounds the first two there; the small-key region above is not
    covered by it. Retire if a module build can reach these contexts at these row counts.

    The kernel source names the kernel and the CTAs per row it ran with
    (_recorded_cta_levels, _ctas_label), read from the probe call before anything is
    timed, so a host whose qsa_mqa_decode takes another path fails the point there. The
    power stats, and a CUDA-event time per graph
    replay that is printed and not persisted, come from benchmark_with_power on the first
    fill, so the staging schema matches the other rows' (log_perf fixes it at the first
    row). Under another profiler (probe.trace_case, whose rows are discarded) the kernel
    cannot be profiled and the row takes that graph replay time.
    """
    from sglang.srt.layers.attention.qsa import mqa

    clock = PhaseClock()
    layout = _qsa_indexer_layout(config, rows, l_short, l_long)
    torch_device = torch.device(device)
    try:
        generator = torch.Generator(device=torch_device)
        q = torch.zeros(rows, layout.query_heads, layout.head_dim, dtype=torch.bfloat16, device=torch_device)
        q[:, : int(config["indexer_n_heads"])].normal_(generator=generator.manual_seed(_QSA_INDEXER_QUERY_SEED))
        k_cache = torch.empty(
            layout.pages, layout.compressed_page, 1, layout.head_dim, dtype=torch.bfloat16, device=torch_device
        )
        page_table = torch.tensor(layout.page_table, dtype=torch.int32, device=torch_device)
        context_lens = torch.tensor(layout.context_lens, dtype=torch.int32, device=torch_device)
        max_model_len = layout.max_pages * layout.compressed_page
        clock.mark("inputs")

        def kernel_func():
            return mqa.qsa_mqa_decode(
                q, k_cache, page_table, context_lens, max_model_len, min_scored_len=layout.min_scored_len
            )

        levels: list[int] = []
        fills: list[list[float] | None] = []
        results = None
        source = None
        for seed in _QSA_INDEXER_KEY_SEEDS:
            k_cache.normal_(generator=generator.manual_seed(seed))
            if results is None:
                with _recorded_cta_levels(mqa, levels):
                    kernel_func()
                torch.cuda.synchronize()
                source = f"sglang_qsa_indexer[tilelang_qsa_mqa_decode,{_ctas_label(levels)}]"
                with benchmark_with_power(
                    device=torch_device,
                    kernel_func=kernel_func,
                    num_warmups=8,
                    num_runs=10,
                    repeat_n=1,
                    allow_graph_fail=False,
                    use_cuda_graph=True,
                ) as results:
                    pass
            blocked = _sub_time_profile_blocked()
            if blocked is not None:
                print(f"  [qwen38] QSA indexer kernel not profiled: {blocked}; the row takes the graph replay time")
                fills.append(None)
                continue
            events = _profiled_kernel_events(
                kernel_func, use_graph=True, warmups=_QSA_INDEXER_WARMUPS, replays=_QSA_INDEXER_REPLAYS
            )
            fills.append(_decode_mqa_kernel_durations(events, _QSA_INDEXER_REPLAYS, torch.cuda.current_device()))
        clock.mark("bench")
        latency, parts = _qsa_indexer_latency(fills, results["latency_ms"])
        print(f"  [qwen38 qsa_indexer] R={rows} L_short={l_short} L_long={l_long} {source}: {parts}")
        return latency, results["power_stats"], source, bool(results.get("used_cuda_graph", True))
    finally:
        torch.cuda.empty_cache()
        clock.add_to(_POINT_PHASE_TOTALS)
        print(f"  [qwen38 point timing] qsa_indexer R={rows}, L_short={l_short}, L_long={l_long}: {clock.render()}")


def _qsa_indexer_latency(fills, replay_ms: float) -> tuple[float, str]:
    """A qsa_indexer row's latency (ms) and its log line: the median of every profiled
    kernel duration over the key fills, each fill's median, min, max and count, the
    second fill's median against the first's, and the key-content verdict. The verdict is
    an observation for the run's reviewer, never a refusal: the fills agree when each
    fill's median lies within the other fill's min-max spread. Without any profiled fill
    (another profiler), the graph replay time."""
    import statistics

    parts = []
    for seed, durations in zip(_QSA_INDEXER_KEY_SEEDS, fills, strict=True):
        if durations is not None:
            parts.append(
                f"key fill {seed} median {statistics.median(durations):.4f} ms "
                f"(min {min(durations):.4f}, max {max(durations):.4f}, n={len(durations)})"
            )
    measured = [durations for durations in fills if durations is not None]
    if len(measured) == len(_QSA_INDEXER_KEY_SEEDS) == 2:
        first, second = (statistics.median(durations) for durations in measured)
        seed_a, seed_b = _QSA_INDEXER_KEY_SEEDS
        parts.append(f"fill {seed_b} vs fill {seed_a} {100 * (second / first - 1):+.2f} %")
        agree = min(measured[1]) <= first <= max(measured[1]) and min(measured[0]) <= second <= max(measured[0])
        parts.append("key fills agree within their spread" if agree else "KEY FILLS DIFFER beyond their spread")
    parts.append(f"graph replay {replay_ms:.4f} ms per call")
    if not measured:
        return replay_ms, "; ".join(parts)
    return statistics.median([value for durations in measured for value in durations]), "; ".join(parts)


# ═══════════════════════════════════════════════════════════════════════
# PLE points
# ═══════════════════════════════════════════════════════════════════════


def _ple_batch_for(model_runner, phase: str, batch_size: int, x: int):
    """A forward batch and its native _PLEBatch: context is one request of x new tokens,
    generation batch_size requests decoding one token after a short prompt.

    The prompt of a decode request holds ngram_size tokens, enough n-gram history for
    the hash window (qwen4_exp.py:376-389); its prefill is scheduled, not run: the
    PLE decode kernels read the per-request state slots whatever they hold.
    """
    from sglang.srt.models.qwen4_exp import _prepare_ple_batch

    text_model = _text_model(model_runner)
    tree_cache = _radix_disabled_tree_cache(model_runner)
    if phase == "context":
        reqs = _make_reqs(1, x)
        batch = _extend_round(model_runner, reqs, tree_cache, x)
    else:
        prompt = max(1, int(text_model.ple_ngram_size))
        reqs = _make_reqs(batch_size, prompt)
        batch = _extend_round(model_runner, reqs, tree_cache, prompt)
        for req in reqs:
            req.output_ids.append(0)
        batch.input_ids = torch.zeros(batch_size, dtype=torch.int64, device=batch.device)
        batch.prepare_for_decode()
    forward_batch = _forward_batch(model_runner, batch)
    # Serving prepares the PLE batch inside the model forward, under the forward
    # context ModelRunner._forward_raw installs from its attn_backend and this
    # forward batch (model_executor/model_runner.py:1973-1981; Qwen4ExpModel.forward,
    # qwen4_exp.py:2084-2100);
    # _prepare_ple_batch reads the request pool through it (get_req_to_token_pool,
    # qwen4_exp.py:267 -> model_executor/forward_context.py:66).
    with _forward_ctx(model_runner, forward_batch):
        ple_batch = _prepare_ple_batch(
            input_ids=forward_batch.input_ids,
            forward_batch=forward_batch,
            ngram_size=text_model.ple_ngram_size,
            ngram_eos_token_id=text_model.ple_ngram_eos_token_id,
        )
    return forward_batch, ple_batch


def _run_ple_point(model_runner, ple, config, component, phase, batch_size, x, target_tp_size, *, device):
    """Time one PLE point; returns (latency_ms, power_stats, kernel_source, used_cuda_graph).

    Decode is timed under a captured CUDA graph where serving replays one (the PLE runs
    inside the decode graph, qwen4_exp.py:2080-2147); prefill eagerly, as serving runs
    the PLE inside eager breaks of the breakable prefill graph
    (_breakable_ple_prefetch / _breakable_ple_forward, qwen4_exp.py:210-236, 1680-1688).
    """
    tokens = x if phase == "context" else batch_size
    graph_batch = None
    if phase == "generation":
        graph_batch = _serving_decode_graph_batch(model_runner, batch_size, target_tp_size)
        if graph_batch is not None and graph_batch != batch_size:
            raise RuntimeError(f"decode batch {batch_size} replays on serving's padded graph batch {graph_batch}")
    use_graph = graph_batch is not None
    clock = PhaseClock()
    model_runner.req_to_token_pool.clear()
    model_runner.token_to_kv_pool_allocator.clear()
    try:
        forward_batch, ple_batch = _ple_batch_for(model_runner, phase, batch_size, x)
        # The residual streams the PLE adds to: [tokens, hc_count * hidden] bf16 (qwen4_exp.py:1680-1699).
        hidden_states = _hidden(tokens, int(config["hc_count"]) * int(config["hidden_size"]))
        embedding = ple.ple_embedding.ngram_embedding
        if not hasattr(embedding, "gather"):
            raise RuntimeError("the PLE table is not host-offloaded; serving's placement is pinned host memory")
        clock.mark("batch")

        if component == "ple_gather":
            # start_prefetch's lookup (qwen4_exp.py:1304-1322): the hashed ids, then the gather
            # into a bf16 [tokens, ngram_heads, row] buffer.
            # Deviation (ple_gather rows, every SM): serving issues this gather on the PLE
            # prefetch stream while the preceding decoder layer runs (qwen4_exp.py:1288-1324,
            # 2105-2116); the row times it alone on the current stream, its standalone cost,
            # without the contention of the overlapped layer. Neither component times the
            # n-gram hash start_prefetch runs on the main stream before the gather
            # (compute_ngram_ids, qwen4_exp.py:845-865). Retire by timing the gather under
            # the overlapped layer once the consumer prices that overlap.
            with _forward_ctx(model_runner, forward_batch):
                ngram_ids = ple.ple_embedding.compute_ngram_ids(ple_batch)
                lookup_ids, _semantic = ple.ple_embedding._prepare_embedding_lookup(
                    ngram_ids, forward_batch, ple_batch.physical_tokens
                )
            output = embedding.allocate_output((lookup_ids.shape[0], ple.ple_embed_dim), lookup_ids.device)
            output_view = output.view(lookup_ids.shape[0], ple.ple_embedding.ngram_heads, -1)

            def kernel_func():
                return embedding.gather(lookup_ids, out=output_view)

            source = f"sglang_ple_gather[pinned_host_uva,{embedding.weight.dtype}]".replace("torch.", "")
        else:
            with _forward_ctx(model_runner, forward_batch):
                ple.start_prefetch(batch=ple_batch, forward_batch=forward_batch)
            torch.cuda.synchronize()
            prefetched = ple._prefetch_state
            if prefetched is None:
                raise RuntimeError("start_prefetch left no prefetched rows; the consume path would not run")
            ple._prefetch_state = None

            def kernel_func():
                # Fork the prefetch stream as start_prefetch does (qwen4_exp.py:1318) so the
                # consume join (:1333) joins a stream the graph forked; the gather itself is
                # the ple_gather rows'.
                ple._prefetch_stream.wait_stream(torch.cuda.current_stream())
                ple._prefetch_state = prefetched
                with _forward_ctx(model_runner, forward_batch):
                    return ple(hidden_states, forward_batch, ple_batch)

            fast = "decode_fast_path" if ple_batch.use_decode_fast_path else "general"
            source = f"sglang_ple_consume[{fast}]"
        clock.mark("inputs")

        from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode

        with (
            model_capture_mode() if use_graph else nullcontext(),
            benchmark_with_power(
                device=torch.device(device),
                kernel_func=kernel_func,
                num_warmups=8,
                num_runs=10,
                repeat_n=1,
                allow_graph_fail=False,
                use_cuda_graph=use_graph,
            ) as results,
        ):
            pass
        clock.mark("bench")
        used_graph = bool(results.get("used_cuda_graph", use_graph))
        return results["latency_ms"], results["power_stats"], source, used_graph
    finally:
        ple._prefetch_state = None
        model_runner.req_to_token_pool.clear()
        model_runner.token_to_kv_pool_allocator.clear()
        torch.cuda.empty_cache()
        clock.add_to(_POINT_PHASE_TOTALS)
        print(f"  [qwen38 point timing] {component} {phase} b={batch_size}, x={x}: {clock.render()}")


# ═══════════════════════════════════════════════════════════════════════
# Rows
# ═══════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════
# GDN gated RMSNorm points (component gdn_gated_norm)
# ═══════════════════════════════════════════════════════════════════════


# Timings of a gdn_gated_norm row (collect_mhc_module.CHAIN_TIMINGS): "chained", the
# plan's, and "l2evict", run only from the CLI (--points --timing l2evict).
GATED_NORM_TIMINGS = ("chained", "l2evict")


def _gdn_rank_heads(config: dict, tp_size: int) -> tuple[int, int]:
    """The (key, value) GDN heads one attention-TP rank holds: Qwen3_5GatedDeltaNet shards
    both over the linear-attention TP group (models/qwen3_5.py:1028-1032, triton.cdiv on CUDA)."""
    num_k, num_v = int(config["linear_num_key_heads"]), int(config["linear_num_value_heads"])
    if num_k % tp_size or num_v % tp_size:
        raise ValueError(f"GDN heads (key {num_k}, value {num_v}) do not shard over attention TP {tp_size}")
    return num_k // tp_size, num_v // tp_size


def _run_gdn_gated_norm_point(
    config: dict, phase: str, tokens: int, tp_size: int, *, device: str, timing: str = "chained"
):
    """Time the GDN layer's gated RMSNorm at ``tokens`` tokens on one TP rank, with
    ``timing`` "chained" (variant A, the plan's) or "l2evict" (variant B, generation rows
    only: time_chained_calls with the L2-evicting stand-in between the calls).

    Serving runs ``self.norm(core_attn_out, z)`` once per GDN layer
    (models/qwen3_5.py:1105-1112), on the rank's value heads as rows: the attention
    output [tokens * value heads, head dim] and its output gate z. ``self.norm`` is
    layernorm_gated.RMSNorm(head_v_dim, eps=rms_norm_eps, group_size=None,
    norm_before_gate=True, activation=output_gate_type) in the model dtype
    (qwen3_5.py:507-518), which runs ``_layer_norm_fwd_1pass_kernel``. The gate's
    layout follows serving's forward mode: a prefill (extend without speculation, on
    CUDA, with this model's 3 value heads per key head among _GDN_FUSED_QKVZBA_RATIOS)
    reads z as a strided view of the qkvz projection
    (qwen3_5_gdn_prefill_projection_views, qwen3_5.py:1034-1052); decode, MTP verify
    and draft runs read a contiguous z (the fused projection and Conv1D path or the
    contiguous unpack). The FP8-output variant (``_fp8_tuple_input``, qwen3_5.py:316-331,
    used at :1097-1104) is never taken on CUDA: it needs ROCm's aiter and a Quark W8A8
    per-token scheme on out_proj.

    The row is time_chained_calls' median per-call time of the norm chained on its own
    output (call i normalizes call i-1's output under the same gate). Deviation (every
    row, every SM): serving's input comes from the GDN kernel and its gate from the
    projection, after the recurrent kernel's own traffic; here both stay in L2 across
    the chain, so the rows likely read low, like the chained mHC rows (the deviation
    note at collect_mhc_module.time_chained_calls). Context rows are captured calls
    too: on CUDA serving runs prefill in its breakable CUDA graph by default
    (model_executor/cuda_graph_config.py default_prefill_backend), where only the
    linear attention itself runs eagerly (radix_linear_attention.py @eager_on_graph)
    and the norm is captured with the segment after it; a prefill larger than the
    captured sizes runs it eagerly. Retire by timing the norm inside a GDN layer's own
    graph.
    """
    from collector.sglang.collect_mhc_module import l2_evicting_stand_in, time_chained_calls
    from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import qwen3_5_gdn_prefill_projection_views

    if phase not in ("context", "generation"):
        raise ValueError(f"GDN gated RMSNorm rows are context or generation rows, not {phase!r}")
    if timing not in GATED_NORM_TIMINGS:
        raise ValueError(f"unknown gated-norm timing {timing!r}; expected one of {GATED_NORM_TIMINGS}")
    if timing == "l2evict" and phase != "generation":
        raise ValueError("the l2evict timing times generation rows only; prefill rows stay chained")
    heads_k, heads_v = _gdn_rank_heads(config, tp_size)
    head_k, head_v = int(config["linear_key_head_dim"]), int(config["linear_value_head_dim"])
    gate = config.get("output_gate_type")
    norm = RMSNormGated(
        head_v,
        eps=float(config["rms_norm_eps"]),
        group_size=None,
        norm_before_gate=True,
        device=device,
        dtype=torch.bfloat16,
        **({"activation": gate} if gate is not None else {}),
    )
    rows = tokens * heads_v
    first = torch.randn(rows, head_v, dtype=torch.bfloat16, device=device)
    if phase == "context":
        # The prefill projection [q | k | v | z] and [b | a] as serving splits them.
        qkv_dim = heads_k * head_k * 2 + heads_v * head_v
        mixed_qkvz = torch.randn(tokens, qkv_dim + heads_v * head_v, dtype=torch.bfloat16, device=device)
        mixed_ba = torch.randn(tokens, 2 * heads_v, dtype=torch.bfloat16, device=device)
        _qkv, z, _b, _a = qwen3_5_gdn_prefill_projection_views(mixed_qkvz, mixed_ba, heads_k, heads_v, head_k, head_v)
        layout = "strided"
    else:
        z = torch.randn(rows, head_v, dtype=torch.bfloat16, device=device)
        layout = "contiguous"
    state = {"x": first}

    def step():
        state["x"] = norm(state["x"], z)
        return state["x"]

    def restart():
        state["x"] = first

    step.restart = restart
    stand_in = l2_evicting_stand_in(device) if timing == "l2evict" else None
    result = time_chained_calls(device=device, step=step, num_warmup=5, num_iterations=20, stand_in=stand_in)
    source = f"sglang.layernorm_gated._layer_norm_fwd_1pass[z={layout},activation={norm.activation}]"
    return float(result["latency_ms"]), result["power_stats"], source, bool(result["used_cuda_graph"])


def _query_tokens_per_request(phase: str, prefix: int, x: int) -> int:
    """A row's ``seq_len``: query tokens per request, the column gdn_perf and kda_perf
    verify rows carry their draft width in. Context rows extend x new tokens, generation
    rows decode one, verify rows run x - prefix draft tokens after prefix cached ones.
    Rows written before the column read as x (context) and 1 (generation)."""
    if phase == "context":
        return x
    if phase == "generation":
        return 1
    if phase == "verify":
        return x - prefix
    raise ValueError(f"unknown qwen38_module phase {phase!r}")


def _latency_columns(component: str, phase: str, latency_ms: float, sub_times) -> dict[str, str]:
    """A row's measured columns as persisted: ``latency`` and, on a QSA verify row, the
    ``indexer_latency`` and ``topk_latency`` of the same call (ms, 4 decimals; a
    gdn_gated_norm row's latency 9 significant digits); every other row leaves the two
    sub-times empty.

    The rest of a verify call is ``latency - indexer_latency - topk_latency`` of the
    persisted values, so the three parts add up to ``latency`` by construction. The two
    kernels run inside the call, so their sum cannot exceed it; a row where it does
    timed something other than its call and is refused. A verify row without sub-times
    is refused too, except in a run under another profiler (probe.trace_case), which
    cannot profile them and whose rows are discarded (_sub_time_profile_blocked).
    """
    # A GDN gated RMSNorm call is 1-2 us, where 4 decimals of a millisecond step 5-7 %:
    # its rows keep 9 significant digits.
    columns = {"latency": f"{latency_ms:.9g}" if component == "gdn_gated_norm" else f"{latency_ms:.4f}"}
    if (component, phase) != ("qsa", "verify"):
        if sub_times is not None:
            raise ValueError(f"only QSA verify rows carry indexer and top-k sub-times, not {component} {phase}")
        return {**columns, "indexer_latency": "", "topk_latency": ""}
    if sub_times is None:
        if _sub_time_profile_blocked() is not None:
            # A run under another profiler (probe.trace_case), whose rows are discarded.
            return {**columns, "indexer_latency": "", "topk_latency": ""}
        raise ValueError("a QSA verify row carries its indexer and top-k sub-times")
    indexer, topk = (f"{float(value):.4f}" for value in sub_times)
    if Decimal(indexer) <= 0 or Decimal(topk) <= 0 or Decimal(indexer) + Decimal(topk) > Decimal(columns["latency"]):
        raise RuntimeError(
            f"QSA verify sub-times do not fit the call: indexer {indexer} ms + top-k {topk} ms against "
            f"the whole call's {columns['latency']} ms; refusing the row"
        )
    return {**columns, "indexer_latency": indexer, "topk_latency": topk}


def _log_row(
    *,
    perf_filename: str,
    model_path: str,
    config: dict,
    component: str,
    phase: str,
    role: str,
    tp_size: int,
    kv_cache_dtype: str,
    indexer_dtype: str,
    ple_table_dtype: str,
    batch_size: int,
    prefix: int,
    x: int,
    used_cuda_graph: bool,
    latency_ms: float,
    kernel_source: str,
    device_name: str,
    power_stats,
    sub_times: tuple[float, float] | None = None,
):
    qsa = component == "qsa"
    indexer = component in ("qsa", "qsa_indexer")
    gated_norm = component == "gdn_gated_norm"
    measured = _latency_columns(component, phase, latency_ms, sub_times)
    query_rows = (
        QSA_INDEXER_ROWS_PER_REQUEST if component == "qsa_indexer" else _query_tokens_per_request(phase, prefix, x)
    )
    if not log_perf(
        item_list=[
            {
                "model": model_path,
                "architecture": QWEN4EXP_ARCHITECTURE,
                "component": component,
                "phase": phase,
                "role": role,
                "tp_size": tp_size,
                "hidden_size": int(config["hidden_size"]),
                # Global (unsharded) head counts; the rank holds num_heads / tp_size. A GDN
                # gated RMSNorm row carries the GDN value heads and their head dim.
                "num_heads": (
                    int(config["num_attention_heads"])
                    if qsa
                    else int(config["linear_num_value_heads"])
                    if gated_norm
                    else 0
                ),
                "num_kv_heads": int(config["num_key_value_heads"]) if qsa else 0,
                "head_dim": (
                    int(config["head_dim"]) if qsa else int(config["linear_value_head_dim"]) if gated_norm else 0
                ),
                "indexer_n_heads": int(config["indexer_n_heads"]) if indexer else 0,
                "indexer_head_dim": int(config["indexer_head_dim"]) if indexer else 0,
                "indexer_budget": int(config["indexer_budget"]) if indexer else 0,
                "indexer_compress_ratio": int(config["indexer_compress_ratio"]) if indexer else 0,
                "kv_cache_dtype": kv_cache_dtype,
                "indexer_dtype": indexer_dtype,
                "ple_table_dtype": ple_table_dtype,
                "batch_size": batch_size,
                "prefix": prefix,
                "x": x,
                "seq_len": query_rows,
                "used_cuda_graph": bool(used_cuda_graph),
                "measurement_scope": MEASUREMENT_SCOPE,
                **measured,
            }
        ],
        framework="SGLang",
        version=get_version("sglang"),
        device_name=device_name,
        op_name="qwen38_module",
        kernel_source=kernel_source,
        perf_filename=perf_filename,
        power_stats=power_stats,
    ):
        raise PerfLogWriteError(f"failed to persist Qwen3.8 module row to {perf_filename}")


def _check_row_dtypes(component, kv_cache_dtype, indexer_dtype, ple_table_dtype) -> None:
    if component == "qsa":
        if kv_cache_dtype not in SGLANG_KV_DTYPE or indexer_dtype not in SGLANG_INDEXER_DTYPE:
            raise ValueError(f"unsupported QSA dtypes kv={kv_cache_dtype!r}, indexer={indexer_dtype!r}")
        if ple_table_dtype != _NONE:
            raise ValueError("QSA rows carry no PLE table dtype")
    elif component == "qsa_indexer":
        # The KV-cache dtype only labels the row (the kernel reads no KV cache); the inputs
        # are built in bfloat16 only (_run_qsa_indexer_point).
        if kv_cache_dtype not in SGLANG_KV_DTYPE or (indexer_dtype, ple_table_dtype) != ("bfloat16", _NONE):
            raise ValueError(
                "QSA indexer rows carry a serving KV-cache dtype, the indexer dtype bfloat16 and no PLE table "
                f"dtype, got kv={kv_cache_dtype!r}, indexer={indexer_dtype!r}, ple_table={ple_table_dtype!r}"
            )
    elif component in ("ple", "ple_gather"):
        if (kv_cache_dtype, indexer_dtype) != (_NONE, _NONE):
            raise ValueError("PLE rows carry no attention dtypes")
    elif component == "gdn_gated_norm":
        if (kv_cache_dtype, indexer_dtype, ple_table_dtype) != (_NONE, _NONE, _NONE):
            raise ValueError("GDN gated RMSNorm rows carry no attention or PLE table dtypes")
    else:
        raise ValueError(f"unknown qwen38_module component {component!r}")


def _check_points(component: str, phase: str, shapes) -> None:
    """Points as op_plans._qwen38_qsa_points and _qwen38_indexer_points write them,
    [batch, prefix, x]; explicit points (main --points) are held to the same form."""
    if component == "gdn_gated_norm":
        # Token-major like PLE: one prefill of x tokens, or batch_size query tokens.
        if phase == "context" and any((b, p) != (1, 0) or x < 1 for (b, p, x) in shapes):
            raise ValueError("GDN gated RMSNorm context points are [1, 0, tokens]")
        if phase == "generation" and any(b < 1 or (p, x) != (0, 1) for (b, p, x) in shapes):
            raise ValueError("GDN gated RMSNorm generation points are [tokens, 0, 1]")
        if phase not in ("context", "generation"):
            raise ValueError(f"GDN gated RMSNorm rows are context or generation rows, not {phase!r}")
    elif component == "qsa_indexer":
        per_request = QSA_INDEXER_ROWS_PER_REQUEST
        if phase != "generation":
            raise ValueError(f"QSA indexer rows are generation rows, not {phase!r}")
        if any(rows < per_request or rows % per_request for (rows, _s, _l) in shapes):
            raise ValueError(f"QSA indexer points are [rows, L_short, L_long] with {per_request} rows per request")
        if any(not per_request <= short <= long for (_r, short, long) in shapes):
            raise ValueError(f"QSA indexer points need {per_request} <= L_short <= L_long")
    elif phase == "verify":
        if component != "qsa":
            raise ValueError(f"only the QSA module has a verify phase, not {component!r}")
        if any(p < 1 or x <= p for (_b, p, x) in shapes):
            raise ValueError("verify points are [batch, x - q_len, x] with at least one cached and one draft token")
        widths = sorted({x - p for (_b, p, x) in shapes})
        if len(widths) != 1:
            # One CUDA-graph state per build is sized by the draft width (op_plans._sglang_qwen38_rows).
            raise ValueError(f"a verify row times one draft width, got q_len {widths}")
    elif phase == "generation":
        if any(p != 0 for (_b, p, _x) in shapes):
            raise ValueError("generation points use prefix 0 (QSA: absolute KV length x)")
    elif phase != "context":
        raise ValueError(f"unknown qwen38_module phase {phase!r}")


def _qsa_kv_request(phase: str, shape) -> tuple[tuple[int, int, int], bool]:
    """The (batch, seq_len, prefix_len) KV request of a QSA point and whether it is
    counted as a prefill, for runtime_limits.required_kv_alloc_tokens / over_kv_pool:
    a prefill's x new tokens over its prefix; a verify point's x - q_len cached plus
    q_len draft slots, x per request; a decode point's x - 1 cached tokens (the
    decoded token is added as a decode)."""
    batch, prefix, x = shape
    if phase == "context":
        return (batch, x, prefix), True
    if phase == "verify":
        return (batch, x, 0), True
    return (batch, x - 1, 0), False


# ═══════════════════════════════════════════════════════════════════════
# Subprocess body
# ═══════════════════════════════════════════════════════════════════════


def run_qwen38_module(
    component: str,
    phase: str,
    role: str,
    tp_size: int,
    kv_cache_dtype: str,
    indexer_dtype: str,
    ple_table_dtype: str,
    model_path: str,
    points,
    gpu_id: int,
    output_path: str | None = None,
    *,
    perf_basename: str = PERF_BASENAME,
    timing: str = "chained",
):
    """Run one plan row's points on one module build — called inside a subprocess.
    ``timing`` other than "chained" applies to gdn_gated_norm rows only (CLI --timing).

    ``points`` are the plan's [batch_size, prefix, x] points; the worker refuses a
    point the device cannot run, with its reason, and never re-derives the grid.
    """
    device = f"cuda:{gpu_id}"
    if timing != "chained" and component != "gdn_gated_norm":
        raise ValueError(f"timing {timing!r} applies to gdn_gated_norm rows only, not {component!r}")
    torch.cuda.set_device(device)
    _check_row_dtypes(component, kv_cache_dtype, indexer_dtype, ple_table_dtype)
    if role != "target":
        raise ValueError(f"role {role!r} has no native path in this collector (see the module docstring)")
    shapes = [tuple(int(v) for v in point) for point in points]
    if not shapes:
        raise RuntimeError(f"qwen38_module {component} {phase} row has no points")
    _check_points(component, phase, shapes)
    config = _checked_text_config(model_path)
    is_prefill = phase == "context"
    is_verify = phase == "verify"

    def kv_alloc_tokens(shape) -> int:
        # Page 64 is the compressed-QSA page (qwen4_exp model override :89-96).
        request, counted_as_prefill = _qsa_kv_request(phase, shape)
        return required_kv_alloc_tokens(*request, 64, is_prefill=counted_as_prefill)

    refused: dict[tuple, str] = {}
    if component == "qsa":
        layer_id, overrides = _qsa_overrides(config, tp_size)
        if is_prefill:
            # SGLang derives its prefill chunk from device memory (arg_groups/memory_hook.py);
            # serving chunks a longer prefill. Shapes here are (batch, x, prefix).
            chunk = int(serving_memory_defaults(tp_size=1)[0])
            refuse(shapes, refused, lambda s: over_chunk((s[0], s[2], s[1]), chunk))
        runnable = [s for s in shapes if s not in refused]
        if not runnable:
            raise RuntimeError(refusal_summary({(b, x, p): r for (b, p, x), r in refused.items()}, len(shapes)))
        max_total_tokens = max(kv_alloc_tokens(s) for s in runnable)
        max_total_tokens += max(1024, max_total_tokens // 20)
        max_running_requests = max(b for (b, _p, _x) in runnable)
    elif component == "qsa_indexer":
        # No module build: the kernel runs alone on synthetic inputs (_run_qsa_indexer_point).
        # The indexer is replicated across attention TP (qsa_indexer.py:82-88), so every
        # rank runs these inputs; tp_size labels the row with the rank it times.
        context = int(config["max_position_embeddings"])
        if any(long > context for (_rows, _short, long) in shapes):
            raise ValueError(f"QSA indexer points need L_long <= the model's context length {context}")
    elif component == "gdn_gated_norm":
        # No module build: the norm runs alone on synthetic inputs (_run_gdn_gated_norm_point).
        _gdn_rank_heads(config, tp_size)
    else:
        layer_id, overrides = _ple_overrides(config, component)
        if component == "ple_gather":
            _refuse_host_table(config)
        # Every request takes whole 64-token compressed-QSA pages (qwen4_exp model
        # override :89-96): a context point is one x-token request; a decode point
        # is b requests with an ngram_size-token prompt plus the decoded token
        # (_ple_batch_for).
        prompt = int(config["ngram_size"])
        max_total_tokens = max(
            required_kv_alloc_tokens(1, x, 0, 64, is_prefill=True)
            if is_prefill
            else required_kv_alloc_tokens(b, prompt, 0, 64, is_prefill=False)
            for (b, _p, x) in shapes
        )
        max_total_tokens += max(1024, max_total_tokens // 20)
        max_running_requests = max(b for (b, _p, _x) in shapes)

    print(
        f"\n{'=' * 60}\nQwen3.8 module {component} {phase}: model={model_path}@{pinned_revision(model_path)}, "
        f"tp={tp_size}, kv={kv_cache_dtype}, indexer={indexer_dtype}, ple_table={ple_table_dtype}, "
        f"points={len(shapes)}, GPU={gpu_id}\n{'=' * 60}"
    )
    cleanup_distributed()
    torch.cuda.empty_cache()
    ok = 0
    failures: list[str] = []
    try:
        if component == "qsa_indexer":
            free_bytes = int(torch.cuda.mem_get_info(device)[0])
            refuse(shapes, refused, lambda s: _qsa_indexer_refusal(config, s, free_bytes))
        elif component == "gdn_gated_norm":
            pass
        else:
            model_runner = load_model_runner(
                model_path,
                overrides,
                f"{component}_tp{tp_size}",
                kv_cache_dtype,
                indexer_dtype,
                max_total_tokens,
                max_running_requests,
                device=device,
            )
            layer = _text_model(model_runner).layers[layer_id]
        if component == "qsa":
            _validate_qsa_layer(model_runner, layer, config, tp_size)
            capacity = kv_pool_capacity_tokens(model_runner)
            if is_prefill:
                runtime_chunk = runtime_chunk_size(model_runner)
                refuse(shapes, refused, lambda s: over_chunk((s[0], s[2], s[1]), runtime_chunk))
            if capacity is not None:
                page = kv_pool_page_size(model_runner)

                def over_pool(shape):
                    request, counted_as_prefill = _qsa_kv_request(phase, shape)
                    return over_kv_pool(request, page, capacity, counted_as_prefill)

                refuse(shapes, refused, over_pool)
        elif component not in ("qsa_indexer", "gdn_gated_norm"):
            if layer.ple is None:
                raise RuntimeError(f"layer {layer_id} built no PLE")
            table_dtype = layer.ple.ple_embedding.ngram_embedding.weight.dtype
            if str(table_dtype) != f"torch.{ple_table_dtype}":
                raise RuntimeError(f"PLE table dtype {table_dtype} is not the row's {ple_table_dtype}")
        runnable = [s for s in shapes if s not in refused]
        if not runnable:
            raise RuntimeError(refusal_summary({(b, x, p): r for (b, p, x), r in refused.items()}, len(shapes)))

        device_name = torch.cuda.get_device_name(device)
        perf_filename = _resolve_perf_path(output_path, perf_basename)
        graph_state: dict = {}
        for i, (b, p, x) in enumerate(runnable):
            label = f"b={b}, prefix={p}, x={x}"
            print(f"[{i + 1}/{len(runnable)}] {component} {phase} {label}")
            sub_times = None
            try:
                if component == "qsa" and is_prefill:
                    latency, power, source, used_graph = _run_qsa_context_point(
                        model_runner, layer, config, b, p, x, device=device
                    )
                elif component == "qsa" and is_verify:
                    latency, power, source, used_graph, sub_times = _run_qsa_verify_point(
                        model_runner, layer, config, b, p, x, tp_size, graph_state, device=device
                    )
                elif component == "qsa":
                    latency, power, source, used_graph = _run_qsa_decode_point(
                        model_runner, layer, config, b, x, tp_size, graph_state, device=device
                    )
                elif component == "qsa_indexer":
                    latency, power, source, used_graph = _run_qsa_indexer_point(config, b, p, x, device=device)
                elif component == "gdn_gated_norm":
                    latency, power, source, used_graph = _run_gdn_gated_norm_point(
                        config, phase, b if phase == "generation" else x, tp_size, device=device, timing=timing
                    )
                else:
                    latency, power, source, used_graph = _run_ple_point(
                        model_runner, layer.ple, config, component, phase, b, x, tp_size, device=device
                    )
                _log_row(
                    perf_filename=perf_filename,
                    model_path=model_path,
                    config=config,
                    component=component,
                    phase=phase,
                    role=role,
                    tp_size=tp_size,
                    kv_cache_dtype=kv_cache_dtype,
                    indexer_dtype=indexer_dtype,
                    ple_table_dtype=ple_table_dtype,
                    batch_size=b,
                    prefix=p,
                    x=x,
                    used_cuda_graph=used_graph,
                    latency_ms=latency,
                    kernel_source=source,
                    device_name=device_name,
                    power_stats=power,
                    sub_times=sub_times,
                )
                parts = "" if sub_times is None else f" (indexer {sub_times[0]:.4f}, top-k {sub_times[1]:.4f})"
                print(f"  {label}: {latency:.4f} ms{parts} [{source}] graph={used_graph}")
                ok += 1
            except PerfLogWriteError:
                raise
            except (torch.cuda.OutOfMemoryError, torch.OutOfMemoryError) as e:
                print(f"  OOM at {label}: {e}")
                failures.append(f"{label}: OOM: {e}")
                torch.cuda.empty_cache()
            except Exception as e:
                traceback.print_exc()
                error_str = str(e).lower()
                if "cuda" in error_str and "illegal" in error_str:
                    failures.append(f"{label}: CUDA illegal access: {e}")
                    raise RuntimeError(
                        f"CUDA illegal access at {label}; aborting subprocess. "
                        f"progress ok={ok} failed={len(failures)} total={len(runnable)}"
                    ) from e
                failures.append(f"{label}: {type(e).__name__}: {e}")

        summary = f"ok={ok} error={len(failures)} refused={len(refused)} total={len(shapes)}"
        print(f"[qwen38] {component} {phase} {summary}")
        print(f"[qwen38 timing] {component} {phase}: {render_phase_totals(_POINT_PHASE_TOTALS)}")
        if ok == 0:
            raise RuntimeError(f"qwen38_module {component} {phase} persisted no rows; {summary}")
        if failures:
            details = "\n- ".join(failures)
            raise RuntimeError(f"qwen38_module {component} {phase} failed strict completeness: {summary}:\n- {details}")
        if refused:
            raise RuntimeError(refusal_summary({(b, x, p): r for (b, p, x), r in refused.items()}, len(shapes)))
    finally:
        cleanup_distributed()
        torch.cuda.empty_cache()
        gc.collect()


def _resolve_perf_path(output_path: str | None, basename: str = PERF_BASENAME) -> str:
    if output_path is not None:
        return os.path.join(output_path, basename)
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), basename)


# ═══════════════════════════════════════════════════════════════════════
# Worker (collect.py entry point)
# ═══════════════════════════════════════════════════════════════════════


def _child_visible_device(gpu_id: int, inherited: str | None) -> str:
    """The measurement subprocess's CUDA_VISIBLE_DEVICES: the device ``gpu_id`` names among the
    GPUs this process sees. collect.py numbers its workers' devices from 0 over the visible
    GPUs, so under a restricted CUDA_VISIBLE_DEVICES ("3,5") device 1 is the entry "5", not
    physical GPU 1."""
    if inherited is None:
        return str(gpu_id)
    visible = [entry.strip() for entry in inherited.split(",") if entry.strip()]
    if not 0 <= gpu_id < len(visible):
        raise RuntimeError(f"device index {gpu_id} is not among CUDA_VISIBLE_DEVICES={inherited!r}")
    return visible[gpu_id]


def run_qwen38_module_worker(
    component: str,
    phase: str,
    role: str,
    tp_size: int,
    kv_cache_dtype: str,
    indexer_dtype: str,
    ple_table_dtype: str,
    model_path: str,
    points=(),
    *,
    perf_filename: str,
    device: str = "cuda:0",
):
    """Worker-compatible wrapper used by collector/collect.py: one plan row
    (op_plans._sglang_qwen38_rows) in a CUDA_VISIBLE_DEVICES-isolated subprocess, as
    collect_msa_module does (SGLang's ModelRunner/NCCL state cannot be re-initialized
    in-process). The subprocess sees the worker's device only (_child_visible_device)."""
    device_str = str(device)
    gpu_id = int(device_str.split(":")[-1]) if ":" in device_str else 0
    output_path = os.path.dirname(perf_filename) or os.getcwd()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = _child_visible_device(gpu_id, os.environ.get("CUDA_VISIBLE_DEVICES"))
    args = (
        component,
        phase,
        role,
        int(tp_size),
        kv_cache_dtype,
        indexer_dtype,
        ple_table_dtype,
        model_path,
        [list(point) for point in points],
        0,
        output_path,
    )
    code = (
        f'import sys; sys.path.insert(0, "{_REPO_ROOT}")\n'
        "from collector.sglang.collect_qwen38_module import run_qwen38_module\n"
        f"run_qwen38_module(*{args!r})\n"
    )
    timeout_env = os.environ.get("AIC_MLA_MODULE_SUBPROCESS_TIMEOUT_SEC")
    timeout = int(timeout_env) if timeout_env else None
    try:
        returncode, stdout = run_measurement_subprocess(
            [sys.executable, "-c", code],
            env=env,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            timeout=timeout,
        )
        if stdout:
            print(stdout.decode("utf-8", errors="replace"))
    except subprocess.TimeoutExpired as exc:
        if exc.output:
            print(exc.output.decode("utf-8", errors="replace"))
        raise RuntimeError(f"qwen38_module {component} {phase} subprocess timed out after {timeout}s") from exc
    if returncode != 0:
        lines = stdout.decode("utf-8", errors="replace").strip().splitlines() if stdout else []
        error = kernel_limit_error(lines)
        if error is not None:
            raise RuntimeError(error)
        tail = "\n".join(lines[-30:])
        raise RuntimeError(
            f"qwen38_module {component} {phase} subprocess failed (exit code {returncode})\n"
            f"--- subprocess output (last 30 lines) ---\n{tail}"
        )


def _parse_points(values) -> list[list[int]]:
    """``BATCH,PREFIX,X`` triples, the plan's [batch, prefix, x] point form."""
    points = []
    for value in values:
        fields = value.split(",")
        if len(fields) != 3 or not all(field.strip().isdigit() for field in fields):
            raise ValueError(f"a point is BATCH,PREFIX,X (non-negative integers), got {value!r}")
        points.append([int(field) for field in fields])
    return points


def _cli_rows(rows, args) -> list:
    """The plan rows a CLI run selects; with explicit points, one row on the selection's
    single module key, which the worker builds for those points."""
    model = _declared_row(args.model)["model_path"]
    selected = [
        row
        for row in rows
        if (row[0], row[1], row[7]) == (args.component, args.phase, model)
        and args.tp_size in (None, row[3])
        and args.kv_cache_dtype in (None, row[4])
        and args.indexer_dtype in (None, row[5])
    ]
    if not selected:
        raise ValueError(
            f"no {args.component} {args.phase} plan row matches; collector/skips.py may leave the cases out "
            "(the QSA verify cases are), and a run selects from the plan"
        )
    if args.points is None:
        return selected
    # One module key may span rows (the regular and wide QSA decode builds); the worker
    # sizes a build from the points it is given, so the key alone picks the build.
    keys = {tuple(row[:8]) for row in selected}
    if len(keys) != 1:
        raise ValueError(
            f"--points runs on one plan row's module build; {len(keys)} module keys match "
            "(narrow with --tp-size, --kv-cache-dtype and --indexer-dtype)"
        )
    return [[*selected[0][:8], _parse_points(args.points)]]


# A --points run's diagnosis record and its rows, never named *_perf.txt, so collect.py's
# finalization (helper.find_perf_csv_outputs) never takes them for a table's staging.
POINTS_RECORD = "collector_points.json"
POINTS_ROWS = "qwen38_module_points.csv"


def _collect_command(rows) -> list[str]:
    """The collect.py command that collects these plan rows. collect.py plans qwen38_module
    with the full model-case plan and keeps the rows each --case-filter names: the row's
    string form up to its points, a prefix only the rows of that module key share
    (case_authoring.md, "Running subsets"). It runs them through run_qwen38_module_worker and
    writes the collection record into its working directory."""
    command = [
        sys.executable,
        os.path.join(_REPO_ROOT, "collector", "collect.py"),
        "--backend",
        "sglang",
        "--model-cases-full",
        "--ops",
        "qwen38_module",
    ]
    for fragment in sorted({str(list(row[:8]))[:-1] + ", [" for row in rows}):
        command += ["--case-filter", fragment]
    return command


def _earlier_results(output_root: str) -> list[str]:
    """What an earlier run left in ``output_root``: a collection's staging, tables, record or
    errors (helper.stale_output_artifacts), any other table's staging or parquet, or a
    --points diagnosis. A run in a directory holding them would append to them, and a
    collection would finalize them under its own record.

    An earlier run's log directory (``<scope>_<timestamp>/``, with its run summary and
    failure records) is not among them: collect.py finds staging only directly under the
    root, so it finalizes nothing from there, and a rerun after a run whose every row
    failed (which leaves only that directory) may use the same root. Its summary is not
    this run's; _collection_shortfall reads only the summaries the run wrote."""
    names = set(stale_output_artifacts(output_root, PERF_BASENAME))
    names.update(name for name in os.listdir(output_root) if name.endswith(("_perf.txt", ".parquet")))
    names.update(name for name in (POINTS_RECORD, POINTS_ROWS) if os.path.exists(os.path.join(output_root, name)))
    return sorted(names)


def _collection_summaries(output_root: str) -> dict[str, tuple[int, int]]:
    """Each collect.py run summary in ``output_root``'s log directories, with its
    modification time and size, which tell a summary a later run wrote or rewrote."""
    root = os.path.abspath(output_root)
    summaries = {}
    for path in glob.glob(os.path.join(root, "*", "collection_summary_sglang.json")):
        stat = os.stat(path)
        summaries[path] = (stat.st_mtime_ns, stat.st_size)
    return summaries


def _collection_shortfall(output_root: str, earlier_summaries: dict[str, tuple[int, int]]) -> str | None:
    """Why a collect.py run that exited 0 did not collect every selected row, or None.

    collect.py records a failed row and still exits 0 (the failure is data), and it
    finalizes nothing when no row produced one. ``earlier_summaries`` is
    _collection_summaries before the run: the run's summaries are the ones it created or
    rewrote, so an earlier run's failures in the same root never count. The root held no
    earlier table or record (_earlier_results), so its record is this run's."""
    import yaml

    root = os.path.abspath(output_root)
    summaries = sorted(
        path for path, stamp in _collection_summaries(root).items() if earlier_summaries.get(path) != stamp
    )
    if not summaries:
        return "collect.py wrote no collection summary"
    failures = 0
    for path in summaries:
        with open(path) as handle:
            failures += int(json.load(handle)["summary"]["total_errors"])
    if failures:
        return f"{failures} failure record(s); see {', '.join(summaries)}"
    meta = os.path.join(root, "collection_meta.yaml")
    if not os.path.exists(os.path.join(root, "qwen38_module_perf.parquet")) or not os.path.exists(meta):
        return "collect.py finalized no qwen38_module_perf table"
    with open(meta) as handle:
        tables = (yaml.safe_load(handle) or {}).get("tables", {})
    if "qwen38_module_perf" not in tables:
        return "collection_meta.yaml records no qwen38_module_perf table"
    return None


def _collect_rows(rows, output_path: str | None) -> int:
    """Collect the selected plan rows through collect.py in ``output_path`` (the working
    directory by default); returns non-zero unless every selected row was collected.

    The path must hold no earlier results. Resume is not supported here: to resume an
    interrupted collection, run the printed collect.py command with --resume in that path."""
    output_root = output_path or os.getcwd()
    os.makedirs(output_root, exist_ok=True)
    earlier = _earlier_results(output_root)
    if earlier:
        raise SystemExit(
            f"{output_root} holds an earlier run's results ({', '.join(earlier)}); collect into a directory "
            "without them, or resume an interrupted collection with collect.py --resume"
        )
    command = _collect_command(rows)
    # Shell-quoted: the --case-filter values hold spaces, quotes and brackets.
    print(f"[qwen38] collect.py command: cd {shlex.quote(output_root)} && {shlex.join(command)}")
    earlier_summaries = _collection_summaries(output_root)
    returncode = subprocess.run(command, cwd=output_root, check=False).returncode
    if returncode:
        return returncode
    shortfall = _collection_shortfall(output_root, earlier_summaries)
    if shortfall:
        print(f"[qwen38] collection incomplete: {shortfall}", file=sys.stderr)
        return 1
    return 0


def _stand_in_record(device: str, timing: str) -> dict | None:
    """The record's statement of a timing's stand-in (collect_mhc_module.stand_in_record)."""
    from collector.sglang.collect_mhc_module import stand_in_record

    return stand_in_record(device, timing)


def _run_points(row, gpu_id: int, output_path: str | None, timing: str = "chained") -> None:
    """Time a row's explicit points on its build as a diagnosis, never a dataset.

    Explicit points are not plan cases, so collect.py cannot run them. As collect.py does for
    a failure replay, the run needs an output path without earlier results, finalizes
    nothing and keeps its rows in POINTS_ROWS, a name collect.py's finalization never
    takes for staging; it writes POINTS_RECORD (the collector hash and reference, the
    runtime, the row and its points, and the outcome with the failure)."""
    from collector.provenance import collector_hash, collector_ref

    output_root = output_path or os.getcwd()
    os.makedirs(output_root, exist_ok=True)
    earlier = _earlier_results(output_root)
    if earlier:
        raise SystemExit(
            f"--points: {output_root} holds an earlier run's results ({', '.join(earlier)}); run a diagnosis "
            "in a directory without them, so its rows can never replace or extend a table"
        )
    record = {
        "diagnosis": "explicit --points run on one plan row's build; its rows are a diagnosis, never a table",
        "rows": POINTS_ROWS,
        "collector_hash": collector_hash(_REPO_ROOT),
        "collector_ref": collector_ref(_REPO_ROOT),
        "framework": "SGLang",
        "version": get_version("sglang"),
        "row": list(row[:8]),
        "points": [list(point) for point in row[8]],
        "timing": timing,
        "stand_in": None if timing == "chained" else _stand_in_record(f"cuda:{gpu_id}", timing),
        "result": "ok",
        "error": None,
    }
    try:
        run_qwen38_module(*row, gpu_id, output_root, perf_basename=POINTS_ROWS, timing=timing)
    except BaseException as error:
        record.update(result="failed", error=str(error))
        raise
    finally:
        with open(os.path.join(output_root, POINTS_RECORD), "w") as handle:
            json.dump(record, handle, indent=1)
            handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Qwen3.8-Flash-Next QSA/PLE module collector for SGLang")
    parser.add_argument(
        "--component", choices=["qsa", "qsa_indexer", "ple", "ple_gather", "gdn_gated_norm"], required=True
    )
    parser.add_argument("--phase", choices=["context", "generation", "verify"], required=True)
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3.8-Flash-Next-FP8",
        help="a declared checkpoint or one of its aliases (the module rows run on the declared path)",
    )
    parser.add_argument("--tp-size", type=int, default=None)
    parser.add_argument("--kv-cache-dtype", default=None, help="plan rows with this KV dtype only")
    parser.add_argument("--indexer-dtype", default=None, help="plan rows with this indexer dtype only")
    parser.add_argument(
        "--points",
        nargs="+",
        default=None,
        metavar="BATCH,PREFIX,X",
        help=(
            "smoke or diagnosis: time these points instead of the row's planned ones, on the build of the "
            "one plan row the other flags select (verify: PREFIX = X - q_len; generation: PREFIX = 0; "
            "qsa_indexer: ROWS,L_SHORT,L_LONG)"
        ),
    )
    parser.add_argument(
        "--timing",
        choices=GATED_NORM_TIMINGS,
        default="chained",
        help=(
            "--points runs of gdn_gated_norm generation rows only: chained calls (the plan's timing) or with "
            "the L2-evicting stand-in between them (collect_mhc_module.time_chained_calls)"
        ),
    )
    parser.add_argument("--output-path", default=None)
    parser.add_argument(
        "--device",
        default=None,
        help="--points runs only (default cuda:0); a collection runs on the GPUs CUDA_VISIBLE_DEVICES exposes",
    )
    args = parser.parse_args()
    if args.points is None and args.device is not None:
        parser.error(
            "--device applies to --points runs; a collection runs on the GPUs CUDA_VISIBLE_DEVICES exposes (collect.py)"
        )
    if args.timing != "chained" and (
        args.points is None or (args.component, args.phase) != ("gdn_gated_norm", "generation")
    ):
        parser.error("--timing l2evict applies to --points runs of gdn_gated_norm generation rows only")
    rows = _cli_rows(plan("qwen38_module", "sglang", get_sm_version()).rows, args)
    if args.points is None:
        # A collection: collect.py runs the selected rows and writes their record.
        sys.exit(_collect_rows(rows, args.output_path))
    device = args.device or "cuda:0"
    gpu_id = int(device.split(":")[-1]) if ":" in device else 0
    (row,) = rows
    _run_points(row, gpu_id, args.output_path, args.timing)


if __name__ == "__main__":
    main()
