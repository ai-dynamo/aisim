# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
# Copyright contributors to the vLLM project. Modified for collector execution.

"""Nemotron shortcut SDSA attention in vLLM (vllm/models/nemotron_shortcut/nvidia/sdsa/).

The rows time ``SdsaAttention.forward`` (sdsa/attention.py:262-281), the boundary of the TRT-LLM NVSA rows: the
indexer (cache the step's index keys, score, Top-K), then the core's BF16 K/V cache write and sparse attention. The
layer, caches and metadata are vLLM's own, with the buffers of a 1M-context deployment (``_SERVING_*``). A generation
case of verify width w runs with w - 1 speculative tokens (sdsa/prefill.py:SdsaConfig.decode).

One TP rank runs, the busiest. Serving splits the one-head indexer over the TP ranks and all-gathers the selections
(attention.py:403-445, prefill.py:754-761 and 930-946), so a step waits for the rank with the most work: rank 0 in
generation (the first cdiv(requests, TP) requests), and in context the rank whose query tiles hold the most key tiles.

Deviations: the all-gathers are not timed. Before timing, every rank runs its own share of the step once, and the
timed rank's all-gathers then return all the ranks' selections in rank order, as serving's do; the collective is priced
with the communication ops. The indexer is BF16 for every case, without reading the checkpoint's quantization; a
checkpoint with a quantized indexer k_proj serves another indexer format.
"""

__compat__ = "vllm==0.35.0"

import contextlib
import gc
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
from collector.helper import _resolve_local_model_path, benchmark_with_power, get_sm_version, log_perf
from collector.op_plans import plan_cases
from collector.vllm.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
    enable_engine_fused_ops,
    setup_distributed,
)
from vllm.config import CompilationMode, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.workspace import init_workspace_manager
from vllm.version import __version__ as vllm_version

# --max-model-len, --max-num-seqs and --max-num-batched-tokens of a 1M-context deployment; prefill steps longer than
# the token budget are raised to their rows (serving would chunk them).
_SERVING_MAX_MODEL_LEN = 1047552
_SERVING_MAX_NUM_SEQS = 256
_SERVING_MAX_NUM_BATCHED_TOKENS = 8192
_LAYER_PREFIX = "model.language_model.layers.0.mixer.attn"


def get_nvsa_context_module_test_cases():
    return plan_cases("nvsa_context_module", "vllm", get_sm_version())


def get_nvsa_generation_module_test_cases():
    return plan_cases("nvsa_generation_module", "vllm", get_sm_version())


class _OneRank:
    """One rank of a TP group of ``world_size``, for the SDSA code that splits the indexer across the group.

    Its all-gathers return ``gathered``: one list of buffers per all-gather of a step, shared by the group's ranks,
    with the ranks' parts in rank order. With ``fill``, a rank first copies its own part in at its offset, as serving's
    all-gather lays the ranks out, so once every rank has run its share of the step, the buffers hold all the ranks'
    selections. The timed rank does not fill: no copy is timed, and a captured decode graph holds no gather.
    """

    def __init__(self, world_size: int, rank: int, gathered: list, fill: bool) -> None:
        self.world_size = world_size
        self.rank_in_group = rank
        self._gathered = gathered
        self._fill = fill
        self._calls = 0

    def all_gatherv(self, tensors, sizes):
        # Like GroupCoordinator.all_gatherv: a tensor or a list of tensors in, the same out (prefill.py:940, 945).
        return self._exchange(tensors, int(sum(sizes)), int(sum(sizes[: self.rank_in_group])))

    def sp_all_gather(self, tensor):
        # Each rank sends the rows of cdiv(requests, TP) requests, the last rank's padded (attention.py:414-445).
        rows = tensor.shape[0]
        return self._exchange(tensor, self.world_size * rows, self.rank_in_group * rows)

    def _exchange(self, tensors, rows, offset):
        single = isinstance(tensors, torch.Tensor)
        parts = [tensors] if single else list(tensors)
        # A step's all-gathers come in the same order every time: the selections, then the union core's masks.
        call = self._calls
        self._calls += 1
        if self._fill and call == len(self._gathered):
            self._gathered.append([part.new_zeros((rows, *part.shape[1:])) for part in parts])
        gathered = self._gathered[call % len(self._gathered)]
        if [part.shape[0] for part in gathered] != [rows] * len(parts):
            raise RuntimeError(f"all-gather {call} gathers {rows} rows, not {[part.shape[0] for part in gathered]}")
        if self._fill:
            for whole, part in zip(gathered, parts, strict=True):
                whole[offset : offset + part.shape[0]] = part
        return gathered[0] if single else gathered


def _kernel_source(core, indexer_dtype):
    """The row's label: the core vLLM selected for the step (prefill.py:SdsaConfig.prefill and decode; backend.py:
    SdsaAttentionImpl: "token" is FlashInfer trtllm-gen, "fa4" and "union" are FlashAttention 4) and the indexer."""
    return f"vllm_sdsa_{core}_index_{indexer_dtype}"


def _prefill_tile_runs(query_lens, context_lens, world_size):
    """vLLM's split of a prefill step's query tiles over the TP ranks, and each rank's key tiles (prefill.py:715-722,
    754-761): rank r takes tiles runs[r]:runs[r + 1]."""
    query = np.asarray(query_lens)
    context = np.asarray(context_lens)
    tiles = (query + 127) // 128
    tile_request = np.repeat(np.arange(len(query)), tiles)
    tile_start = 128 * (np.arange(tile_request.size) - np.repeat(np.cumsum(tiles) - tiles, tiles))
    rows = np.minimum(128, query[tile_request] - tile_start)
    last_end = (context - query)[tile_request] + tile_start + rows  # ends.max(1): the tile's last row's causal end
    work = np.cumsum((last_end + 127) // 128)
    shares = work[-1] * np.arange(1, world_size) / world_size
    runs = np.r_[0, np.searchsorted(work, shares), len(work)]
    done = np.r_[0, work]
    return runs, done[runs[1:]] - done[runs[:-1]]


@contextlib.contextmanager
def _one_tp_rank(group: _OneRank):
    from vllm.models.nemotron_shortcut.nvidia.sdsa import attention as sdsa_attention
    from vllm.models.nemotron_shortcut.nvidia.sdsa import prefill as sdsa_prefill

    saved = (sdsa_attention.get_tp_group, sdsa_attention.sp_all_gather, sdsa_prefill.get_tp_group)
    sdsa_attention.get_tp_group = sdsa_prefill.get_tp_group = lambda: group
    sdsa_attention.sp_all_gather = group.sp_all_gather
    try:
        yield
    finally:
        sdsa_attention.get_tp_group, sdsa_attention.sp_all_gather, sdsa_prefill.get_tp_group = saved


def run_nvsa_module_worker(
    phase,
    architecture,
    kv_cache_dtype,
    fmha_quant_mode,
    num_heads,
    num_kv_heads,
    head_dim,
    index_n_heads,
    index_kv_heads,
    index_head_dim,
    index_topk,
    verify_width,
    batch_size,
    seq_len,
    prefix,
    model_name,
    *,
    perf_filename,
    device="cuda:0",
):
    from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import SdsaAttention, allocate_sdsa_buffers
    from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import (
        SDSA_CORE_HEAD_SIZE,
        SdsaAttentionBackend,
        SdsaIndexerBackend,
    )
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import INDEXER_FORMATS, PAGE, SdsaConfig

    if phase not in ("context", "generation"):
        raise ValueError(f"unknown NVSA phase {phase!r}")
    if (kv_cache_dtype, fmha_quant_mode) != ("bfloat16", "bfloat16"):
        raise ValueError(f"the vLLM NVSA collector builds BF16 K/V, not {kv_cache_dtype!r} in {fmha_quant_mode!r}")
    if (num_kv_heads, head_dim, index_n_heads, index_kv_heads, index_head_dim) != (1, SDSA_CORE_HEAD_SIZE, 1, 1, 128):
        raise ValueError("SDSA serves one KV head of 256 and a one-head indexer of 128 (backend.py:481-484)")
    if index_topk not in (512, 2048):
        raise ValueError("SDSA serves index_topk 512 or 2048 (prefill.py:get_sdsa_config)")
    ctx = phase == "context"
    total = seq_len + prefix if ctx else seq_len
    new = seq_len if ctx else verify_width
    if total < new or total > _SERVING_MAX_MODEL_LEN or (not ctx and batch_size > _SERVING_MAX_NUM_SEQS):
        raise ValueError("the step does not fit the serving settings or is shorter than its new tokens")
    rows = batch_size * new
    indexer_dtype = "bf16"
    model_dir = _resolve_local_model_path(model_name)
    with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
        config = json.load(f)
    total_heads = config.get("text_config", config)["num_attention_heads"]
    if total_heads % num_heads:
        raise ValueError(f"{num_heads} heads is no TP rank's share of {total_heads}")
    tp = total_heads // num_heads
    if ctx:  # the busiest rank (most key tiles); argmax takes the first of a tie
        tile_runs, rank_work = _prefill_tile_runs([new] * batch_size, [total] * batch_size, tp)
        rank = int(np.argmax(rank_work))
    else:
        rank = 0  # the first cdiv(requests, TP) requests: the largest share

    torch_device = torch.device(device)
    pages_per_request = cdiv(total, PAGE)
    num_pages = 1 + batch_size * pages_per_request  # page 0 is the null block
    index_bytes = sum(INDEXER_FORMATS[indexer_dtype][1:])
    decode_rows = 1 if ctx else verify_width
    minimum = (
        num_pages * PAGE * (2 * head_dim * 2 + index_bytes)
        + rows * ((num_heads + 2) * head_dim * 2 * 2 + 2 * index_head_dim * 2 + index_topk * 4 * 2)
        + cdiv(_SERVING_MAX_NUM_SEQS, tp) * decode_rows * _SERVING_MAX_MODEL_LEN * 4
        + (128 << 20)
    )
    # mem_get_info counts torch's cached blocks as used: release an earlier case's first.
    gc.collect()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(torch_device)
    if minimum >= free:
        raise RuntimeError(f"FIXME(kernel-limit): does not fit: at least {minimum} bytes, {free} free")

    # The 1M-context settings may exceed the checkpoint's max_position_embeddings; no row depends on it.
    os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"
    setup_distributed(torch_device)
    torch.cuda.set_device(torch_device)
    enable_engine_fused_ops()
    init_workspace_manager(torch_device)

    vllm_config = create_vllm_config(
        model_name=model_dir,
        tensor_parallel_size=1,
        max_model_len=_SERVING_MAX_MODEL_LEN,
        block_size=PAGE,
        max_num_seqs=_SERVING_MAX_NUM_SEQS,
        max_num_batched_tokens=max(_SERVING_MAX_NUM_BATCHED_TOKENS, rows),
        trust_remote_code=True,
        # The checkpoint config has no SDSA fields; public vLLM then runs full attention (model.py:594-605).
        # One rank's heads, as the cases give them; TP stays 1 in the config (one physical rank).
        hf_overrides={
            "text_config": {
                "index_topk": index_topk,
                "index_head_dim": index_head_dim,
                "num_attention_heads": num_heads,
            }
        },
    )
    # Eager module forwards; the decode rows capture their own graph (benchmark_with_power).
    vllm_config.compilation_config.mode = CompilationMode.NONE
    if not ctx and verify_width > 1:
        vllm_config.speculative_config = SimpleNamespace(
            num_speculative_tokens=verify_width - 1, max_num_new_slots_for_drafting=0
        )

    with contextlib.ExitStack() as stack:
        # The layer sizes its buffers by the TP group's size (attention.py:151-233).
        gathered = []
        stack.enter_context(_one_tp_rank(_OneRank(tp, rank, gathered, fill=False)))
        stack.enter_context(set_current_vllm_config(vllm_config))
        with torch.device(torch_device):
            sdsa_config = SdsaConfig(top_k=index_topk, indexer_dtype=indexer_dtype)
            layer = SdsaAttention(
                num_heads=num_heads,
                sdsa_config=sdsa_config,
                buffers=allocate_sdsa_buffers(vllm_config, index_topk),
                cache_config=vllm_config.cache_config,
                prefix=_LAYER_PREFIX,
            )
            layer.load_weights([])
            layer.core.process_weights_after_loading()
        core = layer.core
        if core.impl.fp8_kv:
            raise RuntimeError(f"the core was built for {core.kv_cache_dtype} K/V, not bfloat16")

        # The caches as vLLM views them for one layer: the core's [pages, 1, PAGE, K | V] and the indexer's
        # [pages, PAGE, key bytes]. N(0, 1) history keeps the Top-K off ties; the timed forward writes its own
        # tokens over its slots, as in serving.
        core_cache = torch.empty(num_pages, 1, PAGE, 2 * head_dim, dtype=torch.bfloat16, device=torch_device).normal_()
        index_cache = torch.empty(num_pages, PAGE, index_bytes, dtype=torch.uint8, device=torch_device)
        index_cache.view(torch.bfloat16).normal_()
        core.kv_cache = core_cache
        layer.indexer_cache.kv_cache = index_cache

        # Serving's block table and slots (v1/worker/gpu/block_table.py: BlockTables, compute_slot_mappings):
        # max_model_len / PAGE pages wide, each request's pages consecutive after the null page, and the slots of the
        # step's new tokens (its last `new` positions).
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=[total] * batch_size, query_lens=[new] * batch_size),
            PAGE,
            torch_device,
            arange_block_indices=True,
        )
        width = cdiv(_SERVING_MAX_MODEL_LEN, PAGE)
        table = torch.zeros(batch_size, width, dtype=torch.int32, device=torch_device)
        table[:, :pages_per_request] = 1 + torch.arange(
            batch_size * pages_per_request, dtype=torch.int32, device=torch_device
        ).view(batch_size, pages_per_request)
        positions = torch.arange(total - new, total, device=torch_device)
        slots = (table[:, positions // PAGE].long() * PAGE + positions % PAGE).reshape(-1)
        common.block_table_tensor = table
        common.slot_mapping = slots

        core_name, index_name = core.layer_name, layer.indexer_cache.prefix
        core_spec = core.get_kv_cache_config(vllm_config).spec
        index_spec = layer.indexer_cache.get_kv_cache_config(vllm_config).spec
        core_metadata = SdsaAttentionBackend.get_builder_cls()(core_spec, [core_name], vllm_config, torch_device).build(
            0, common
        )
        # Each rank builds its own indexer metadata: its query tiles (prefill) or requests (decode).
        index_builder = SdsaIndexerBackend.get_builder_cls()(
            index_spec, [index_name], vllm_config, torch_device, block_table_width=width
        )

        def forward_context(index_metadata):
            return set_forward_context(
                {core_name: core_metadata, index_name: index_metadata},
                vllm_config,
                slot_mapping={core_name: slots, index_name: slots},
            )

        inputs = (
            torch.randn(rows, index_head_dim, device=torch_device, dtype=torch.bfloat16),  # indexer query
            torch.randn(rows, index_head_dim, device=torch_device, dtype=torch.bfloat16),  # indexer key
            torch.randn(rows, num_heads * head_dim, device=torch_device, dtype=torch.bfloat16),  # query
            torch.randn(rows, head_dim, device=torch_device, dtype=torch.bfloat16),  # key
            torch.randn(rows, head_dim, device=torch_device, dtype=torch.bfloat16),  # value
        )
        # Every rank's selections, untimed: each rank runs its share of the same step once and fills its part of the
        # gathered buffers; the timed rank goes first, so vLLM's workspace is sized before a rank without query tiles.
        for other in [rank, *(r for r in range(tp) if r != rank)]:
            group = _OneRank(tp, other, gathered, fill=True)
            with _one_tp_rank(group), forward_context(index_builder.build(0, common)), torch.inference_mode():
                layer(*inputs)
        stack.enter_context(_one_tp_rank(_OneRank(tp, rank, gathered, fill=False)))

        index_metadata = index_builder.build(0, common)
        attend = index_metadata.prefill.core if index_metadata.prefill is not None else core.impl.decode_core
        if ctx != (index_metadata.prefill is not None) or (not ctx and index_metadata.num_decodes != batch_size):
            raise RuntimeError(f"vLLM split the step as {index_metadata.num_decodes} decodes, not a {phase} step")
        if ctx and not np.array_equal(index_metadata.prefill.tile_runs, tile_runs):
            raise RuntimeError(f"vLLM split the tiles as {index_metadata.prefill.tile_runs}, not {tile_runs}")
        stack.enter_context(forward_context(index_metadata))

        kernel = lambda: layer(*inputs)

        with torch.inference_mode():
            kernel()
        torch.cuda.synchronize(torch_device)
        print(f"[vLLM NVSA] {phase} tp={tp} rank={rank} b={batch_size} s={seq_len} w={verify_width} core={attend}")
        # Generation replays one CUDA graph, as a pure-decode step is a FULL graph (SdsaPagesMetadataBuilder:
        # UNIFORM_BATCH); prefill runs eagerly, the indexer op splitting the piecewise graph. Same as the TRT-LLM rows.
        with benchmark_with_power(torch_device, kernel, use_cuda_graph=not ctx) as results:
            pass
        log_perf(
            item_list=[
                {
                    "architecture": architecture,
                    "kv_cache_dtype": kv_cache_dtype,
                    "fmha_quant_mode": fmha_quant_mode,
                    "num_heads": num_heads,
                    "num_kv_heads": num_kv_heads,
                    "head_dim": head_dim,
                    "index_n_heads": index_n_heads,
                    "index_kv_heads": index_kv_heads,
                    "index_head_dim": index_head_dim,
                    "verify_width": verify_width,
                    "index_topk": index_topk,
                    "batch_size": batch_size,
                    "seq_len": seq_len,
                    "prefix": prefix,
                    "latency": results["latency_ms"],
                }
            ],
            framework="vLLM",
            version=vllm_version,
            device_name=torch.cuda.get_device_name(torch_device),
            op_name=f"nvsa_{phase}_module",
            kernel_source=_kernel_source(attend, indexer_dtype),
            perf_filename=perf_filename,
            power_stats=results["power_stats"],
        )
