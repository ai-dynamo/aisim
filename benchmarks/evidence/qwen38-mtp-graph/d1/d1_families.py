#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Map the GPU kernels of one SGLang v0.5.23 Qwen3.8-Flash-Next forward pass to AISim operation families.

Families (AISim op-latency data families plus the two D1 residuals): gemm, moe, linear_attention, mhc, qwen38, comm,
other, host_gap. ``qwen38`` is the QSA attention module (qkv projection with gate, q/k norm and RoPE, QSA indexer, sparse
attention, o_proj) and the per-layer embedding (PLE), as the collector measures them (collect_qwen38_module.py).

The same rules name the op model's operations (``op_family``), so a measured family and a predicted family cover the same
work:  *_gemm -> gemm (router, shared expert, GDN in/out projections, logits, MTP fc);  *_moe, *_moe_overlap -> moe;
*_gdn_conv1d, *_gdn_scan, *_gdn_recurrence -> linear_attention;  *_hc_* -> mhc;  *_qsa, *_ple* -> qwen38;  *_ar, *_p2p,
*_moe_post_dispatch -> comm;  embeddings, shared_act_gate, shared_merge, pre_fc_norm_* -> other.

Kernel names alone cannot tell a GDN layer's projection GEMM from a QSA layer's (both nvjet / TgvGemm), so a layer is read as
chunks delimited by the mHC combine kernels: a chunk with QSA kernels is a QSA mixer (its GEMMs belong to qwen38), a chunk with
routing or bmm_E2m1 kernels is a MoE block (its GEMMs are the router and shared expert: gemm), any other chunk is a GDN mixer
(its GEMMs are in_proj and out_proj: gemm).

Exclusive time: the rows of a window are swept in time. An instant covered by several kernels goes to one of them (compute
beats comm, then the earliest-started); an instant with no kernel is ``host_gap``. The family totals add up to the window.
"""

import re
from collections import defaultdict

FAMILIES = ("gemm", "moe", "linear_attention", "mhc", "qwen38", "comm", "other", "host_gap")

# ---------------------------------------------------------------------------------------------- op model names
_OP_PREFIX = re.compile(r"^(context|generation|draft_mtp_decode|draft_mtp_extend|draft_mtp_prefill)_")


def op_family(op_name):
    """AISim family of one operation of ``estimate_forward_pass_detailed``."""
    base = _OP_PREFIX.sub("", op_name)
    if base.endswith("_ar") or base == "p2p" or base.endswith("moe_post_dispatch"):
        return "comm"
    if "ple" in base.split("_") or base.endswith("qsa"):
        return "qwen38"
    if base.startswith("hc_"):
        return "mhc"
    if base.endswith("moe") or base.endswith("moe_overlap"):
        return "moe"
    if re.search(r"gdn_(conv1d|scan|recurrence)$", base):
        return "linear_attention"
    if base.endswith("gemm"):
        return "gemm"
    return "other"  # embedding, shared_act_gate, shared_merge, pre_fc_norm_*


# ---------------------------------------------------------------------------------------------- kernel names
_COMM = re.compile(r"allreduce|nccl|oneshot|twoshot|multimem|all_to_all|alltoall|all_gather|allgather|reduce_scatter|"
                   r"dispatch|combine_kernel_ep|deepep|mnnvl", re.I)
_MHC = re.compile(r"hc_combine|grouped_gemma_rmsnorm|sglangkernelsopsgemmdense_bf16_gemm_sm100_splitk|hc_mix|mhc|"
                  r"triton_poi_fused_(div_silu|mean_mul_sigmoid)")
_MOE = re.compile(r"^bmm_|moe::dev::(routing|finalize)|NVFP4Quantize|nvfp4_quantize|fp4_quant|moe_align|moe_sum|topk_softmax|"
                  r"cutlass_fused_moe|fused_moe|grouped_gemm(?!a)")
_QSA = re.compile(r"qsa_|_qsa_|fmha|_sparse_gqa|fast_topk|^kernel_kernel$|fused_qk_rmsnorm_rope|_pack_qsa|_fused_sigmoid_mul_kernel|"
                  r"flash_attn|FlashAttn|extend_attention|decode_attention|_compact_kv|store_kvcache")
_PLE = re.compile(r"ple|ngram_hash")
_GDN = re.compile(r"gdn|gated_delta|chunked_?gated|causal_conv1d|fused_qkvzba|_layer_norm_fwd_1pass|fused_sigmoid_gating|"
                  r"l2norm|_fused_recurrent|mamba|replay_state|_qwen4_verify_conv|conv_depthwise2d|_qwen4_gate_reduce")
_GEMM_LIKE = re.compile(r"nvjet|TgvGemm|splitKreduce|cublas|gemv|dense_bf16_gemm|^bmm_Bfloat16|cutlass_kernel_.*gemm|Gemm")


def _unambiguous(name):
    if _COMM.search(name):
        return "comm"
    if _MHC.search(name):
        return "mhc"
    if _MOE.search(name):
        return "moe"
    if _PLE.search(name):
        return "qwen38"
    if _GDN.search(name):
        return "linear_attention"
    if _QSA.search(name):
        return "qwen38"
    return None


_PLE_MARK = re.compile(r"_qwen4_(verify_conv|gate_reduce|extend_conv)|conv_depthwise2d|ple_|gather_ple")
_QSA_MARK = re.compile(r"qsa_|fast_topk|fmha|_sparse_gqa|^kernel_kernel$|_compact_kv")  # _compact_kv: H200 QSA (flash_attn sm90)
_MIX_GEMM = re.compile(r"sglangkernelsopsgemmdense_bf16_gemm_sm100_splitk")


_MIX_END = re.compile(r"triton_poi_fused_mean_mul_sigmoid_view")


def _mix_chains(rows, order):
    """``[(first, last)]`` positions (in ``order``) of each mHC mix chain.

    A decode graph mixes with a grouped_gemma_rmsnorm and two SGLang split-K GEMMs (H200 draft: one
    _hc_mix_persistent_kernel; a one-row draft decode on SM100+ fuses the previous combine with the norm into
    hc_combine_norm_decode_kernel, which then starts the chain); a prefill mixes with a
    grouped_gemma_rmsnorm, cuBLAS GEMMs and two Triton pointwise kernels, the last of them mean_mul_sigmoid.
    """
    chains = []
    for k, i in enumerate(order):
        if not re.search(r"grouped_gemma_rmsnorm|hc_combine_norm_decode", rows[i]["name"]):
            continue
        ahead = [rows[order[k + j]]["name"] for j in range(1, 9) if k + j < len(order)]
        if len(ahead) >= 2 and all(_MIX_GEMM.search(n) for n in ahead[:2]):
            chains.append((k, k + 2))
            continue
        if ahead and "_hc_mix_persistent_kernel" in ahead[0]:  # H200 decode graphs mix with one persistent Triton kernel
            chains.append((k, k + 1))
            continue
        for j, n in enumerate(ahead):
            if "grouped_gemma_rmsnorm" in n:
                break
            if _MIX_END.search(n):
                chains.append((k, k + 1 + j))
                break
    return chains


def classify_rows(rows, decode=False):
    """Family of each row of one forward pass, same order as ``rows`` (rows carry ``name`` and ``start``).

    ``decode`` is true for the graph stages of a decode round (verify, draft, draft_extend): the op model prices the MoE
    block there as one overlapped op (``*_moe_overlap``: router, shared expert and routed experts), so those kernels are moe;
    a prefill prices the router and the shared expert GEMMs as ``gemm`` and the shared activation as ``other``.

    Rows are read in start order and cut where an mHC mix begins. Each part holds a layer block (mix, mixer or MoE kernels,
    combine) and what follows its last ``hc_combine_apply`` (the per-layer embedding block, or the output head). A GEMM-like
    kernel is qwen38 in a QSA mixer or in the per-layer embedding block, gemm elsewhere (GDN mixer, MoE block, head).
    """
    order = sorted(range(len(rows)), key=lambda i: rows[i]["start"])
    chains = _mix_chains(rows, order)
    in_chain = {order[k] for first, last in chains for k in range(first, last + 1)}
    cuts = [first for first, _ in chains]
    bounds = list(zip([0, *cuts], [*cuts, len(order)], strict=True))
    out = [None] * len(rows)
    for lo, hi in bounds:
        part = order[lo:hi]
        if not part:
            continue
        names = [rows[i]["name"] for i in part]
        last_combine = max((k for k, n in enumerate(names) if re.search(r"hc_combine_(apply|kernel)", n)), default=-1)
        head, tail = part[: last_combine + 1], part[last_combine + 1 :]
        for group, is_tail in ((head, False), (tail, True)):
            group_names = [rows[i]["name"] for i in group]
            has_moe = any(re.search(r"^bmm_E2m1|moe::dev::routing|fused_moe_kernel|moe_align_block_size", n) for n in group_names)
            has_qsa = any(_QSA_MARK.search(n) for n in group_names)
            has_ple = any(_PLE_MARK.search(n) for n in group_names) or (
                is_tail and sum("grouped_gemma_rmsnorm" in n for n in group_names) >= 2
            )
            qwen_gemm = (has_qsa and not has_moe) or has_ple
            for i in group:
                name = rows[i]["name"]
                family = "mhc" if i in in_chain else _unambiguous(name)
                if family is None:
                    if name.startswith("[CUDA"):
                        family = "other"
                    elif has_moe and "per_token_group_quant" in name:
                        family = "moe"  # FP8 activation quantization of the MoE input
                    elif has_moe and "_router_triton_kernel" in name:
                        family = "moe" if decode else "gemm"  # router: inside the overlapped MoE op in decode, own gemm in prefill
                    elif decode and has_moe and (_GEMM_LIKE.search(name) or "act_and_mul" in name):
                        family = "moe"
                    elif "per_token_group_quant" in name or _GEMM_LIKE.search(name):
                        family = "qwen38" if qwen_gemm else "gemm"
                    else:
                        family = "other"
                out[i] = family
            if decode and has_moe:
                # kernels between the MoE block's first and last MoE kernel (TopK-path torch elementwise, sort, the
                # trtllm-gen activation) belong to the MoE op, whose collector row times them
                pos = [k for k, i in enumerate(group) if out[i] == "moe"]
                for i in group[pos[0] : pos[-1] + 1] if pos else []:
                    if out[i] == "other" and not rows[i]["name"].startswith("[CUDA"):
                        out[i] = "moe"
    return out


# ---------------------------------------------------------------------------------------------- exclusive time
def exclusive_ms(rows, families, window=None):
    """``{family: ms}`` that adds up to the window; rows are dicts with ``start`` and ``dur`` (ns) and ``strm``.

    ``window`` is ``(start_ns, end_ns)`` and defaults to the first kernel start and last kernel end.
    """
    events = []
    for index, row in enumerate(rows):
        start, end = row["start"], row["start"] + row["dur"]
        if window:
            start, end = max(start, window[0]), min(end, window[1])
        if end > start:
            events.append((start, end, index))
    if not events:
        return {f: 0.0 for f in FAMILIES}
    lo, hi = window if window else (min(e[0] for e in events), max(e[1] for e in events))
    points = sorted({lo, hi, *[e[0] for e in events], *[e[1] for e in events]})
    totals = defaultdict(float)
    active = set()
    by_start = defaultdict(list)
    by_end = defaultdict(list)
    for s, e, i in events:
        by_start[s].append(i)
        by_end[e].append(i)
    for t, nxt in zip(points, points[1:], strict=False):
        active.difference_update(by_end.get(t, []))
        active.update(by_start.get(t, []))
        span = nxt - t
        if not active:
            totals["host_gap"] += span
            continue
        compute = [i for i in active if families[i] != "comm"] or list(active)
        winner = min(compute, key=lambda i: (rows[i]["start"], i))
        totals[families[winner]] += span
    return {f: totals.get(f, 0.0) / 1e6 for f in FAMILIES}
