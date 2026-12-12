# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
GDN (Gated DeltaNet) Collector for AIConfigurator — SGLang backend.

SGLang ships its own vendored Triton FLA implementation for GDN ops in
Qwen3.5 linear_attention layers. Profiling the SGLang-bundled kernels
ensures the collected data reflects SGLang's actual runtime performance.

Context (prefill) phase:
    - causal_conv1d_fn: Causal 1D convolution over packed Q+K+V channels
    - chunk_gated_delta_rule: GDN chunked scan (Q, K, V, g, beta)

Generation (decode) phase:
    - causal_conv1d_update: Single-step conv state update
    - fused_recurrent_gated_delta_rule_packed_decode: Packed GDN recurrence
      (the fla/triton lane, SGLang's default decode backend)
    - flashinfer_gated_delta_rule_decode: FlashInfer GDN decode, on two lanes
      serving runs:
        * SM100/103 with a bfloat16 state: the state-pool path of
          FlashInferGDNKernel.decode via
          flashinfer.gdn_decode.gated_delta_rule_decode_pretranspose
          (is_sm100_supported() is capability major EXACTLY 10, so sm 100/103
          yes, sm 120 no; sglang serving auto-selects this decode kernel when
          mamba_ssm_dtype is bfloat16 — arg_groups/attention_hook.py:288-307);
        * SM90 with a float32 state under an explicit
          --linear-attn-decode-backend flashinfer: FlashInferGDNKernel.decode's
          gather/scatter path (linear/kernels/gdn_flashinfer.py:207, 387-480),
          an additional op-plan dispatch next to the default Triton row
          (op_plans._sglang_gdn_dispatch).

Context prefill runs serving's default lane (FlashInfer only within its chunk
bound, see _resolve_flashinfer_gdn_prefill: Triton FLA on SM100/103 at the default
16384-token chunk) and, on SM100/103 with a bfloat16 state, an additional dispatch
for an explicit --linear-attn-prefill-backend flashinfer.

Verify (speculative target-verify, TARGET_VERIFY forward mode) phase: R requests
of T draft tokens each (batch_size = R, seq_len = T, num_tokens = R*T), one row
per serving kernel, per layer (see run_gdn_verify_benchmark):
    - fused_qkvzba_split_reshape_cat_contiguous: the projection split the model
      runs in verify instead of the fused decode conv (models/qwen3_5.py
      :1005-1064; fix_query_key_value_ordering for head ratios outside the fused
      kernel's set)
    - causal_conv1d_update: the T-token conv update that writes the per-draft
      intermediate conv windows (linear/gdn_backend.py:1041-1060)
    - the recurrence of the verify lane the op plan dispatches
      (op_plans._sglang_gdn_dispatch): gdn_replayssm_spec_decode
      (--enable-linear-replayssm-spec), flashinfer_gated_delta_rule_mtp
      (FlashInferGDNKernel.target_verify) or fused_sigmoid_gating_delta_rule_update
      (TritonGDNKernel.target_verify)
    - fused_qkv_split_gdn_prefill: the post-conv q/k/v split, only on the FlashInfer
      lane at a packed width <= 8192 (the lanes that take strided q/k/v skip it,
      gdn_backend.py:1078-1102)
The ReplaySSM state commit (gdn_replayssm_compact_commit_kernel) runs after the
verify forward, once per step over every GDN layer (gdn_replayssm_spec_decode.py
commit_gdn_replayssm_circular): for every committing request with a bfloat16
state (fold_every_commit, spec_utils.py:1121), only for requests whose ring is
full with a float32 state. It is outside the verify forward and has no
per-layer verify row.

Every row records its SSM state dtype (column mamba_ssm_dtype, float32 or
bfloat16): the state dtype is part of the case identity and the persisted key.

The in_proj and out_proj GEMMs are standard linear layers modeled by the
existing GEMM infrastructure. This collector focuses on the unique GDN ops.

GDN Layer Flow:
    in_proj (GEMM) → [verify: split →] Conv1D (packed QKV) → GDN Scan/Update → out_proj (GEMM)
    ^^^^^^^^^^^^^    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^    ^^^^^^^^^^^^^^^^
    Use GEMM model                    Benchmarked here                          Use GEMM model

Usage:
    python collect_gdn.py

Output:
    gdn_perf.txt - Performance data for GDN Conv1D + scan operations
"""

# Verified against the sglang v0.5.14 and v0.5.17 tags (source clones).
# Compatible unchanged: chunk_gated_delta_rule and
# fused_recurrent_gated_delta_rule_packed_decode signatures/bodies
# byte-identical; causal_conv1d_fn path and dispatch unchanged;
# causal_conv1d_update signature byte-identical; the FlashInfer lane's serving
# call site (FlashInferGDNKernel.decode's use_state_pool=True branch,
# gdn_flashinfer.py:180-193 -> :236-249) is 100% identical
# text, same argument list this collector mirrors; server_args.py's SM100+
# auto-flip to flashinfer + bf16 hard-requirement moved :4884 -> :6027
# (function grew from unrelated features) but is unchanged in content, now
# at :6034-6047/:6071-6081; SM90 no-auto-flip follows unchanged; the
# causal_conv1d int32 offset-overflow guard is at the same line, 375, both
# versions; qwen3_5.py's dt_bias construction moved :237-239 -> :320-322
# (file grew above it) but is unchanged, and the load-and-upcast site
# (fused_sigmoid_gating_recurrent.py, itself relocated the same way as the
# fla imports below) is unchanged content, now at :176-182; gdn_backend.py's
# import/rebind pattern (actual path srt/layers/attention/linear/
# gdn_backend.py, not .../mamba/ as this file's own comment below implies --
# pre-existing, not introduced here) is unchanged, now at :6-8/:38-43 (was
# :13-16/:34-39). Residual gap, pre-existing at 0.5.14 too: flashinfer's own
# gated_delta_rule_decode_pretranspose signature is verified only indirectly
# (sglang's dependency pin moved flashinfer_python 0.6.12->0.6.15.post1, but
# its call site above is unchanged) -- flashinfer itself isn't installed in
# this venv to check directly. THREE incompatible import paths found and
# fixed below: chunk_gated_delta_rule, fused_recurrent_gated_delta_rule_
# packed_decode, and causal_conv1d_update all relocated from
# sglang.srt.layers.attention.* to the new top-level sglang.kernels.ops.*
# package as part of a 0.5.17 kernel reorg (causal_conv1d_fn's path is
# unaffected) -- cosmetic relocations (signatures independently re-diffed
# byte-identical at both locations), fixed with version-conditional imports
# mirroring collect_gemm.py's established try/except-import pattern (this
# file had none of its own before this bump).
# 0.5.21 (H20/sm90 collector port: op_smoke + path gates in the v0.5.21 image;
# findings hopper_sglang_collector_port_0514_to_0521_2026_10_01).
# One release per file; earlier code is `git log -- <this file>` away.
__compat__ = "sglang==0.5.23"

import gc
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # These names are otherwise only bound dynamically (globals().update(...)
    # in run_gdn_torch() below) after a version-conditional import, so a
    # static type checker needs its own declaration to resolve the call
    # sites elsewhere in this file. Pointed at the >=0.5.17 paths (MINOR 4,
    # code review): the old sglang.srt.layers.attention.fla.*/
    # sglang.srt.layers.attention.mamba.causal_conv1d_triton paths this block
    # used before this bump no longer exist at 0.5.17, which would leave
    # type-checking broken on a 0.5.17-only environment. causal_conv1d_fn's
    # path is unaffected by the reorg (same at both versions).
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
    from sglang.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn

import torch

try:
    from collector.helper import (
        WORKER_RESTART,
        benchmark_with_power,
        get_sm_version,
        log_perf,
    )
except ModuleNotFoundError:
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from helper import (
        WORKER_RESTART,
        benchmark_with_power,
        get_sm_version,
        log_perf,
    )

from collector.case_generator import GDN_SSM_STATE_DTYPES
from collector.op_plans import plan_cases
from collector.sglang.runtime_limits import serving_memory_defaults


class SGLangGdnKernelLimit(ValueError):
    """A cell the pinned causal_conv1d Triton kernel cannot run without corrupting memory.

    ``FIXME(kernel-limit)`` evidence (layer_permissions.md "Evidence-backed
    guards"): the kernel's token-offset arithmetic overflows int32 once the
    packed convolution offset total_tokens * conv_channels reaches 2**31
    (causal_conv1d_triton.py:373-379). Silicon evidence: RTX 6000 Pro memcheck
    2026-07-06 pinned the invalid global write at 262,144 tokens for the
    Qwen3.5 conv widths (10,240 and 12,288) while the 131,072-token cells
    pass, and the 0.5.21 H20 smoke (facts/upgrade_rc29, sgl_smoke_r6) still
    faults with cudaErrorIllegalAddress in that envelope even though the
    sequence offsets are cast to tl.int64. The per-cell guard raises this
    before launching, so the offending cell is recorded as a kernel limit
    instead of poisoning the CUDA context for the rest of the sweep.
    """


aic_debug = int(os.getenv("aic_gdn_debug", "0"))  # noqa: SIM112


def get_gdn_test_cases():
    return plan_cases("gdn", "sglang", get_sm_version())


def _gdn_state_dtype(mamba_ssm_dtype: str):
    """The torch dtype of the temporal state serving's mamba pool holds for ``mamba_ssm_dtype``.

    Serving population: configs/qwen3_next.py builds Mamba2CacheParams with
    configs/mamba_utils.py's resolved dtype; mem_cache/memory_pool.py MambaPool
    allocates the temporal state in it, and the GDN kernels consume it unchanged.
    """
    try:
        return {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[mamba_ssm_dtype]
    except KeyError as error:
        raise ValueError(f"Unsupported mamba_ssm_dtype for SGLang GDN: {mamba_ssm_dtype!r}") from error


def _resolve_explicit_flashinfer_gdn_decode_sm90(mamba_ssm_dtype: str):
    """Build serving's FlashInfer GDN decode kernel for an explicit SM90 flashinfer decode backend.

    A server launched with ``--linear-attn-decode-backend flashinfer`` builds
    GDNKernelDispatcher's decode kernel as FlashInferGDNKernel()
    (linear/gdn_backend.py:282-290). On SM90 its use_state_pool is False
    (linear/kernels/gdn_flashinfer.py:206-207), so decode gathers the request
    rows of the float32 pool, runs gated_delta_rule_decode_pretranspose on them
    and scatters the new state back (:458-475). The plan dispatches this lane
    for SM90 float32 cases only (op_plans._sglang_gdn_dispatch).

    Returns ``(kernel, None)`` or ``(None, classified_message)`` when the kernel
    cannot be built: serving fails the same way at startup, so the case raises
    instead of timing another kernel.
    """
    sm_version = get_sm_version()
    if sm_version // 10 != 9 or mamba_ssm_dtype != "float32":
        raise ValueError(
            "the explicit FlashInfer GDN decode lane is planned for SM90 with a float32 state only; "
            f"got SM{sm_version}, mamba_ssm_dtype={mamba_ssm_dtype!r} (op_plans._sglang_gdn_dispatch)"
        )
    try:
        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import FlashInferGDNKernel

        kernel = FlashInferGDNKernel()
    except (ImportError, OSError, RuntimeError) as e:
        message = (
            f"SM{sm_version}: FlashInfer GDN decode kernel unavailable "
            f"({type(e).__name__}: {e}); a server with --linear-attn-decode-backend flashinfer "
            "fails the same way (linear/kernels/gdn_flashinfer.py:189-226) -- a collection "
            "environment gap, not a skip."
        )
        print(f"  {message}")
        return None, message
    if kernel.use_state_pool:
        raise RuntimeError("FlashInferGDNKernel took the state-pool path on SM90; expected gather/scatter")
    return kernel, None


def run_gdn_context_benchmark(
    d_model: int,
    d_conv: int,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    batch_size_list: list[int],
    seq_len_list: list[int],
    model_name: str,
    perf_filename: str,
    sglang_version: str,
    device: str = "cuda:0",
    mamba_ssm_dtype: str = "float32",
    prefill_backend: str | None = None,
):
    """
    Benchmark GDN operations for context (prefill) phase using SGLang's Triton FLA kernels.

    Benchmarks:
    1. causal_conv1d_fn  — Conv1D over packed Q+K+V channels
    2. chunk_gated_delta_rule — GDN scan (Q, K, V, g, beta) via SGLang's vendored FLA,
       or flashinfer_chunk_gated_delta_rule when serving's default prefill backend
       resolves to FlashInfer for the case, or under an explicit
       --linear-attn-prefill-backend flashinfer (see _resolve_flashinfer_gdn_prefill)

    ``prefill_backend`` is the op plan's dispatch: None is serving's default lane,
    "flashinfer" the explicit one (op_plans._sglang_gdn_dispatch plans it where the
    default is Triton). The explicit lane does not time the Conv1D again: serving runs
    the same causal_conv1d_fn before either scan (linear/gdn_backend.py forward_extend
    :948-1228), and the case's default dispatch writes that row.

    The temporal state is allocated in the case's SSM state dtype: serving's mamba
    pool holds it in mamba_ssm_dtype (configs/mamba_utils.py, mem_cache/memory_pool.py
    MambaPool) and both scan lanes read the pool rows in place.
    """
    device = torch.device(device)
    torch.cuda.set_device(device)
    torch.set_default_device(device)

    dtype = torch.bfloat16
    state_dtype = _gdn_state_dtype(mamba_ssm_dtype)

    qk_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    conv_channels = 2 * qk_dim + value_dim

    if aic_debug:
        print(
            f"GDN Context: d_model={d_model}, num_k_heads={num_k_heads}, head_k_dim={head_k_dim}, "
            f"num_v_heads={num_v_heads}, head_v_dim={head_v_dim}, d_conv={d_conv}"
        )

    conv_weight = torch.randn(conv_channels, d_conv, dtype=dtype, device=device)
    flashinfer_prefill = _resolve_flashinfer_gdn_prefill(head_k_dim, head_v_dim, mamba_ssm_dtype)
    explicit_lane = prefill_backend == "flashinfer"
    if explicit_lane:
        if flashinfer_prefill is not None:
            raise ValueError(
                "the explicit FlashInfer GDN prefill dispatch would repeat the default lane, which already "
                "resolves to FlashInfer on this device (op_plans._sglang_gdn_dispatch)"
            )
        flashinfer_prefill = _resolve_flashinfer_gdn_prefill(head_k_dim, head_v_dim, mamba_ssm_dtype, "flashinfer")
    elif prefill_backend is not None:
        raise ValueError(f"unknown GDN prefill backend {prefill_backend!r}")
    successful_points = 0
    failed_points = 0
    kernel_limit_points = 0
    kernel_limit_cells = []
    total_points = len(batch_size_list) * len(seq_len_list)

    for batch_size in batch_size_list:
        for seq_len in seq_len_list:
            total_tokens = batch_size * seq_len
            if aic_debug:
                print(f"  Benchmarking batch_size={batch_size}, seq_len={seq_len}")

            beta = conv_input = conv_state = cu_seqlens = g = has_initial_state = None
            k = mixed_qkv = q = recurrent_state = seq_lens_cpu = state_indices = v = None
            try:
                # Stock SGLang 0.5.14 _causal_conv1d_fwd_kernel computes its
                # token-major I/O offsets in int32 ("(sequence_start_index +
                # token_offset + idx_token) * stride_o_token",
                # causal_conv1d_triton.py:398-405 at image source 49e384ce), so
                # a cell whose packed-conv offset total_tokens * conv_channels
                # reaches 2**31 elements wraps negative and corrupts device
                # memory. RTX 6000 Pro memcheck pinned the invalid
                # global write to that store at 262,144 tokens for both Qwen3.5
                # conv widths (10,240 and 12,288); the 131,072-token cells
                # pass. Same defect class as the ledger's
                # DSA-FUSED-KS-4G-OFFSET row. Raise instead of launching the
                # corrupting kernel: the async illegal access otherwise poisons
                # the CUDA context and aborts every remaining sweep cell.
                # NOT relaxed for sglang 0.5.21: its causal_conv1d_triton casts the sequence
                # offsets to tl.int64 (:95,:185), yet the >=2**31 cells still fault with
                # cudaErrorIllegalAddress on H20 (0.5.21 smoke, facts/upgrade_rc29/
                # sgl_smoke_r6) — silicon evidence keeps the guard; the int32 arithmetic is
                # elsewhere in the kernel's per-block view strides.
                if total_tokens * conv_channels >= 2**31:
                    raise SGLangGdnKernelLimit(
                        "FIXME(kernel-limit): SGLang causal_conv1d Triton kernel int32 token-offset overflow: "
                        f"total_tokens={total_tokens} * conv_channels={conv_channels} >= 2**31 "
                        "(causal_conv1d_triton.py:373-379)"
                    )
                num_warmups = 3
                num_runs = 10
                cu_seqlens = torch.arange(
                    0,
                    total_tokens + 1,
                    seq_len,
                    dtype=torch.int32,
                    device=device,
                )
                seq_lens_cpu = [seq_len] * batch_size
                state_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
                has_initial_state = torch.zeros(batch_size, dtype=torch.bool, device=device)
                conv_state = torch.zeros(
                    batch_size,
                    conv_channels,
                    d_conv - 1,
                    dtype=dtype,
                    device=device,
                )
                recurrent_state = torch.zeros(
                    batch_size,
                    num_v_heads,
                    head_v_dim,
                    head_k_dim,
                    dtype=state_dtype,
                    device=device,
                )

                # SGLang flattens continuous-batching requests, then
                # transposes packed QKV before the varlen convolution.
                mixed_qkv = torch.randn(total_tokens, conv_channels, dtype=dtype, device=device)
                conv_input = mixed_qkv.transpose(0, 1)
                q = torch.randn(1, total_tokens, num_k_heads, head_k_dim, dtype=dtype, device=device)
                k = torch.randn(1, total_tokens, num_k_heads, head_k_dim, dtype=dtype, device=device)
                v = torch.randn(1, total_tokens, num_v_heads, head_v_dim, dtype=dtype, device=device)
                g = torch.nn.functional.logsigmoid(
                    torch.randn(1, total_tokens, num_v_heads, dtype=torch.float32, device=device)
                )
                beta = torch.sigmoid(torch.randn(1, total_tokens, num_v_heads, dtype=torch.float32, device=device))

                common_log_data = {
                    "phase": "context",
                    "batch_size": batch_size,
                    "seq_len": seq_len,
                    "num_tokens": total_tokens,
                    "d_model": d_model,
                    "d_conv": d_conv,
                    "num_k_heads": num_k_heads,
                    "head_k_dim": head_k_dim,
                    "num_v_heads": num_v_heads,
                    "head_v_dim": head_v_dim,
                    "model_name": model_name,
                    "mamba_ssm_dtype": mamba_ssm_dtype,
                }

                def run_conv1d():
                    causal_conv1d_fn(
                        conv_input,
                        conv_weight,
                        None,
                        query_start_loc=cu_seqlens,
                        cache_indices=state_indices,
                        has_initial_state=has_initial_state,
                        conv_states=conv_state,
                        activation="silu",
                        seq_lens_cpu=seq_lens_cpu,
                    )

                if not explicit_lane:
                    with benchmark_with_power(
                        device=device,
                        kernel_func=run_conv1d,
                        num_warmups=num_warmups,
                        num_runs=num_runs,
                        repeat_n=10,
                    ) as results:
                        if not log_perf(
                            item_list=[{**common_log_data, "latency": results["latency_ms"]}],
                            framework="SGLang",
                            version=sglang_version,
                            device_name=torch.cuda.get_device_name(device),
                            op_name="gdn",
                            kernel_source="causal_conv1d_fn",
                            perf_filename=perf_filename,
                            power_stats=results["power_stats"],
                        ):
                            raise RuntimeError(f"failed to persist SGLang GDN context row to {perf_filename}")

                if flashinfer_prefill is None:
                    scan_kernel_source = "chunk_gated_delta_rule"

                    def run_gdn_scan():
                        chunk_gated_delta_rule(
                            q,
                            k,
                            v,
                            g,
                            beta,
                            initial_state=recurrent_state,
                            initial_state_indices=state_indices,
                            cu_seqlens=cu_seqlens,
                            head_first=False,
                            use_qk_l2norm_in_kernel=True,
                        )

                else:
                    # FlashInferGDNKernel.extend (kernels/gdn_flashinfer.py:481-597):
                    # l2norm/layout prepare, exp(g) and beta as fp32, the state rows gathered
                    # and written back with index_copy_, int64 cu_seqlens,
                    # use_qk_l2norm_in_kernel=False because the prepare already normalized.
                    # The gather keeps the pool dtype on SM100 (use_state_pool, bf16 pool)
                    # and converts to fp32 on SM90 (:535-555); the FlashInfer prefill lane
                    # is SM90 fp32 or SM100 bf16 only (_resolve_flashinfer_gdn_prefill).
                    scan_kernel_source = "flashinfer_chunk_gated_delta_rule"
                    prefill_fn, qkv_prepare = flashinfer_prefill
                    cu_seqlens_i64 = cu_seqlens.to(torch.int64)
                    state_rows = state_indices.to(torch.int64)
                    gather_keeps_pool_dtype = get_sm_version() // 10 == 10

                    def run_gdn_scan():
                        # gather + output buffer per call, as extend does (:535-557)
                        initial_state_fi = (
                            recurrent_state[state_rows].contiguous()
                            if gather_keeps_pool_dtype
                            else recurrent_state[state_rows].to(torch.float32)
                        )
                        output_state_fi = torch.empty_like(initial_state_fi)
                        q_fi, k_fi, v_fi = qkv_prepare(q[0], k[0], v[0])
                        prefill_fn(
                            q=q_fi,
                            k=k_fi,
                            v=v_fi,
                            g=torch.exp(g[0].to(torch.float32)),
                            beta=beta[0].to(torch.float32),
                            scale=None,
                            initial_state=initial_state_fi,
                            output_final_state=True,
                            cu_seqlens=cu_seqlens_i64,
                            use_qk_l2norm_in_kernel=False,
                            output=None,
                            output_state=output_state_fi,
                        )
                        recurrent_state.index_copy_(0, state_rows, output_state_fi.to(recurrent_state.dtype))

                with benchmark_with_power(
                    device=device,
                    kernel_func=run_gdn_scan,
                    num_warmups=num_warmups,
                    num_runs=num_runs,
                    repeat_n=10,
                ) as results:
                    if not log_perf(
                        item_list=[{**common_log_data, "latency": results["latency_ms"]}],
                        framework="SGLang",
                        version=sglang_version,
                        device_name=torch.cuda.get_device_name(device),
                        op_name="gdn",
                        kernel_source=scan_kernel_source,
                        perf_filename=perf_filename,
                        power_stats=results["power_stats"],
                    ):
                        raise RuntimeError(f"failed to persist SGLang GDN context row to {perf_filename}")
                successful_points += 1

            except SGLangGdnKernelLimit as e:
                # Verified kernel limit, not a collector failure: counted and
                # reported separately so the case lands in the failure log as
                # kernel_limit instead of an unexpected error.
                kernel_limit_points += 1
                kernel_limit_cells.append(f"batch_size={batch_size}/seq_len={seq_len}")
                print(f"  Kernel limit at batch_size={batch_size}, seq_len={seq_len}: {e}")
                continue
            except Exception as e:
                failed_points += 1
                print(f"  Error at batch_size={batch_size}, seq_len={seq_len}: {e}")
                continue
            finally:
                beta = conv_input = conv_state = cu_seqlens = g = has_initial_state = None
                k = mixed_qkv = q = recurrent_state = seq_lens_cpu = state_indices = v = None
                cleanup_errors = []
                for cleanup_name, cleanup_fn in (
                    ("gc.collect", gc.collect),
                    ("torch.cuda.empty_cache", torch.cuda.empty_cache),
                ):
                    try:
                        cleanup_fn()
                    except Exception as cleanup_error:
                        cleanup_errors.append(f"{cleanup_name}: {type(cleanup_error).__name__}: {cleanup_error}")
                if cleanup_errors:
                    raise RuntimeError(f"SGLang GDN context cleanup failed: {'; '.join(cleanup_errors)}")

    summary = _gdn_context_summary(successful_points, failed_points, kernel_limit_points)
    print(f"GDN context summary: {summary}")
    error = _gdn_context_incomplete_error(
        successful_points=successful_points,
        failed_points=failed_points,
        kernel_limit_points=kernel_limit_points,
        total_points=total_points,
        kernel_limit_cells=kernel_limit_cells,
    )
    if error is not None:
        raise error


def _gdn_context_summary(successful_points: int, failed_points: int, kernel_limit_points: int) -> str:
    """Per-case completeness line; kernel-limit cells are counted apart from failures."""
    return f"ok={successful_points} error={failed_points} kernel_limit={kernel_limit_points} skip=0"


def _gdn_context_incomplete_error(
    *,
    successful_points: int,
    failed_points: int,
    kernel_limit_points: int,
    total_points: int,
    kernel_limit_cells: list[str],
) -> RuntimeError | None:
    """The error a context case should raise, or None when it is complete.

    A genuine failure always wins: it means the collector is wrong or the combo
    is unverified. Kernel-limit-only incompleteness is still an error — the
    case did not measure every cell — but its message starts with
    ``FIXME(kernel-limit)`` so ``collect._classify_exception`` records it as a
    cited kernel limit instead of an unexpected collector error
    (failure_handling.md), and the cells the pinned kernel cannot run are named.
    """
    summary = _gdn_context_summary(successful_points, failed_points, kernel_limit_points)
    if failed_points:
        return RuntimeError(f"SGLang GDN context collection failed strict completeness: {summary}")
    if kernel_limit_points:
        return RuntimeError(
            f"FIXME(kernel-limit): SGLang GDN context measured {successful_points}/{total_points} cells; "
            f"{kernel_limit_points} cell(s) exceed the causal_conv1d int32 envelope "
            "(total_tokens * conv_channels >= 2**31, causal_conv1d_triton.py:373-379): "
            f"{'; '.join(kernel_limit_cells)}"
        )
    if successful_points == 0:
        return RuntimeError(f"SGLang GDN context collection failed strict completeness: {summary}")
    return None


def _resolve_flashinfer_gdn_decode(mamba_ssm_dtype: str = "float32"):
    """
    Resolve the FlashInfer bf16-state GDN decode kernel for the SM-major-10 lane.

    ``mamba_ssm_dtype`` is the case's model-config SSM state dtype (serving
    default "float32" — configs/mamba_utils.py). Serving's own
    predicate for auto-selecting this backend is ``is_sm100_supported()``
    (capability major EXACTLY 10 — sm 100/103 yes, sm 120 NO) AND
    ``mamba_ssm_dtype == "bfloat16"`` (server_args.py's
    _handle_linear_attn_backend, :4884-4915; it hard-errors a
    non-bf16 state on that backend).

    Returns a ``(kernel_fn, classified_error)`` pair, at most one of which is
    not None:
    - SM major != 10, or state dtype != ``bfloat16``: ``(None, None)``.
      Serving never selects this backend for the case.
    - SM major 10, bf16 state, flashinfer importable: ``(kernel_fn, None)``.
    - SM major 10, bf16 state, flashinfer NOT importable:
      ``(None, message)``. Serving MANDATES this kernel for the case's model
      there, so a missing import is a collection-environment gap, not a
      legitimate skip: the caller raises this message as a classified failure
      (layer_permissions.md: "execute it, or raise") without invoking or
      logging the non-serving FLA decode lane.

    The lazy import mirrors sglang's own guard for this kernel
    (gdn_flashinfer.py:34-56, _get_flashinfer_gdn_kernels ->
    gated_delta_rule_decode_pretranspose).
    """
    sm_version = get_sm_version()
    if not (100 <= sm_version < 110 and mamba_ssm_dtype == "bfloat16"):
        print(
            f"  SM{sm_version}, mamba_ssm_dtype={mamba_ssm_dtype!r}: "
            "FlashInfer GDN decode not selected; sglang 0.5.14 requires "
            "capability major exactly 10 and bfloat16 state "
            "(arg_groups/attention_hook.py:281-345)."
        )
        return None, None
    try:
        from flashinfer.gdn_decode import gated_delta_rule_decode_pretranspose
    except (ImportError, OSError, RuntimeError) as e:
        message = (
            f"SM{sm_version}: FlashInfer bf16 GDN decode lane required but unavailable "
            f"(flashinfer.gdn_decode import failed: {type(e).__name__}: {e}); SM100 "
            "sglang serving mandates this kernel for GDN decode when mamba_ssm_dtype "
            "== 'bfloat16' (arg_groups/attention_hook.py:281-345 @0.5.14) -- this is a "
            "collection environment gap, not a skip."
        )
        print(f"  {message}")
        return None, message
    return gated_delta_rule_decode_pretranspose, None


def _sglang_gdn_lanes_0521():
    """Feature-probe the sglang>=0.5.21 GDN lane surface (None on older runtimes).

    0.5.21 moved the GDN backend to srt/layers/attention/linear/gdn_backend.py and
    changed what serving runs inside the GDN role (H20 serving golden,
    results/pathdiff/sm90/sglang-0.5.21/gdn_{ctx,gen}_Qwen3.5-0.8B.json):
      * prefill: attention_registry.py:452-458 asks flashinfer_gdn_prefill_default
        (gdn_backend.py:191-236) and, when it answers "flashinfer", the extend path
        runs FlashInferGDNKernel.extend (kernels/gdn_flashinfer.py:481-597):
        gdn_prefill_qkv_prepare_fwd + flashinfer.gdn_prefill.chunk_gated_delta_rule
        instead of the vendored FLA chunk_gated_delta_rule;
      * decode: Qwen3.5 hands the backend the projected (qkvz, ba) pair
        (models/qwen3_5.py:184-186, 940-953; SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV
        defaults True, environ.py:2131) and forward_decode runs
        fused_qkvzba_causal_conv1d_update_contiguous (gdn_backend.py:668-760) in place
        of the split + causal_conv1d_update.
    """
    try:
        from sglang.kernels.ops.attention.fla.l2norm import gdn_prefill_qkv_prepare_fwd
        from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
            can_use_fused_qkvzba_causal_conv1d_update_contiguous,
            fused_qkvzba_causal_conv1d_update_contiguous,
        )
        from sglang.srt import environ as _environ
        from sglang.srt.layers.attention.linear.gdn_backend import (  # noqa: F401 — lane marker
            flashinfer_gdn_prefill_default,
        )
        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
            _get_flashinfer_gdn_kernels,
            is_flashinfer_gdn_prefill_available,
        )
    except ImportError:
        return None
    return {
        "qkv_prepare": gdn_prefill_qkv_prepare_fwd,
        "fused_conv_eligible": can_use_fused_qkvzba_causal_conv1d_update_contiguous,
        "fused_conv": fused_qkvzba_causal_conv1d_update_contiguous,
        "fused_conv_enabled": bool(_environ.envs.SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV.get()),
        "flashinfer_prefill_available": is_flashinfer_gdn_prefill_available,
        "flashinfer_kernels": _get_flashinfer_gdn_kernels,
    }


def _resolve_flashinfer_gdn_prefill(
    head_k_dim: int, head_v_dim: int, mamba_ssm_dtype: str, prefill_backend: str | None = None
):
    """The FlashInfer GDN prefill lane serving runs for the case, or None for Triton FLA.

    ``prefill_backend`` None mirrors serving's default (no --linear-attn-prefill-backend):
    gdn_backend.py:191-236 flashinfer_gdn_prefill_default picks FlashInfer only when
    linear_attn_backend == triton, no deterministic mode, SM major 9 or 10 (SM100
    additionally CUDA >= 13 and a bf16 state pool; SM90 an fp32 state pool), key/value
    head dim 128, dynamic chunking off, a static chunked_prefill_size with
    1 <= chunk <= 8192 on SM100 or <= 32768 on SM90 (:205-221), and the FlashInfer
    prefill kernels importable. The chunk is the one serving derives from device
    memory (arg_groups/memory_hook.py:89-180, runtime_limits.serving_memory_defaults):
    16384 on GPUs of 160 GB or more, so the default lane on B200/B300/GB200/GB300 is
    Triton, and at most 16384 everywhere, so SM90's default is FlashInfer. FlashInfer
    missing is serving's own Triton fallback (:230-231), not an error.

    ``prefill_backend="flashinfer"`` is an explicit --linear-attn-prefill-backend
    flashinfer, which wins over the default whatever the chunk
    (layers/attention/linear/utils.py:81-94 resolve_linear_attn_backends) and builds
    FlashInferGDNKernel for the extend (linear/gdn_backend.py:327-339). Serving refuses
    it on SM100+ below CUDA 13 (arg_groups/attention_hook.py:379-393), and a missing
    kernel fails its startup, so those raise here (a classified failure, no Triton row).

    Returns ``(prefill_fn, qkv_prepare)`` or ``None`` (FLA lane).
    """
    explicit = prefill_backend == "flashinfer"
    if prefill_backend not in (None, "flashinfer"):
        raise ValueError(f"unknown GDN prefill backend {prefill_backend!r}")
    lanes = _sglang_gdn_lanes_0521()
    sm_version = get_sm_version()
    sm_major = sm_version // 10
    if lanes is None:
        if explicit:
            raise RuntimeError("this SGLang runtime has no FlashInfer GDN prefill lane")
        return None
    cuda_major = int(torch.version.cuda.split(".", 1)[0]) if torch.version.cuda else 0
    if explicit:
        if sm_major >= 10 and cuda_major < 13:
            raise RuntimeError(
                f"SM{sm_version}: --linear-attn-prefill-backend flashinfer needs CUDA 13+ "
                f"(cuda={torch.version.cuda}); serving refuses it (arg_groups/attention_hook.py:379-393)"
            )
        if not lanes["flashinfer_prefill_available"]():
            raise RuntimeError(
                f"SM{sm_version}: FlashInfer GDN prefill kernels unavailable; a server with "
                "--linear-attn-prefill-backend flashinfer fails the same way -- a collection environment gap"
            )
        _available, prefill_fn, *_rest = lanes["flashinfer_kernels"]()
        return prefill_fn, lanes["qkv_prepare"]
    if sm_major not in (9, 10):
        print(f"  SM{sm_version}: sglang>=0.5.21 keeps Triton FLA GDN prefill (flashinfer default is SM90/SM100 only).")
        return None
    if sm_major == 10:
        max_chunk = 8192
        if cuda_major < 13 or mamba_ssm_dtype != "bfloat16":
            print(
                f"  SM{sm_version}, cuda={torch.version.cuda}, mamba_ssm_dtype={mamba_ssm_dtype!r}: "
                "sglang>=0.5.21 FlashInfer GDN prefill needs CUDA>=13 and a bf16 state pool on SM100; Triton FLA."
            )
            return None
    else:
        max_chunk = 32768
        if mamba_ssm_dtype != "float32":
            print(
                f"  SM{sm_version}, mamba_ssm_dtype={mamba_ssm_dtype!r}: "
                "FlashInfer GDN prefill needs an fp32 state pool on SM90; Triton FLA."
            )
            return None
    if head_k_dim != 128 or head_v_dim != 128:
        print(
            f"  head_k_dim={head_k_dim}, head_v_dim={head_v_dim}: FlashInfer GDN prefill is 128/128 only; Triton FLA."
        )
        return None
    chunk = int(serving_memory_defaults(tp_size=1)[0])
    if not 1 <= chunk <= max_chunk:
        print(
            f"  SM{sm_version}: serving's default chunked_prefill_size={chunk} exceeds the FlashInfer GDN "
            f"prefill bound {max_chunk}; the default prefill lane is Triton FLA."
        )
        return None
    if not lanes["flashinfer_prefill_available"]():
        print(
            "  FlashInfer GDN prefill kernels unavailable in this runtime: "
            "serving falls back to Triton FLA, so does this lane."
        )
        return None
    _available, prefill_fn, *_rest = lanes["flashinfer_kernels"]()
    return prefill_fn, lanes["qkv_prepare"]


def _resolve_fused_gdn_decode_conv():
    """sglang>=0.5.21 decode conv lane: the fused qkvz/ba unpack + indexed Conv1D
    update (gdn_backend.py:668-760), on by default (environ.py:2131). Returns
    ``(fused_fn, eligibility_fn)`` or ``None`` for the split + causal_conv1d_update
    lane. When the fused kernel's own eligibility check refuses a shape, serving
    logs and falls back to the unfused pair (gdn_backend.py:829-851), which the
    caller mirrors and kernel_source records."""
    lanes = _sglang_gdn_lanes_0521()
    if lanes is None or not lanes["fused_conv_enabled"]:
        return None
    return lanes["fused_conv"], lanes["fused_conv_eligible"]


def run_gdn_generation_benchmark(
    d_model: int,
    d_conv: int,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    batch_size_list: list[int],
    model_name: str,
    perf_filename: str,
    sglang_version: str,
    device: str = "cuda:0",
    mamba_ssm_dtype: str = "float32",
    decode_backend: str | None = None,
):
    """
    Benchmark GDN operations for generation (decode) phase using SGLang's Triton FLA kernels.

    Benchmarks:
    1. causal_conv1d_update  — Single-step conv state update
    2. fused_recurrent_gated_delta_rule_packed_decode — Packed GDN recurrence
       (fla/triton lane unless serving selects FlashInfer)
    3. flashinfer_gated_delta_rule_decode — FlashInfer decode: the bf16 state-pool
       lane SGLang selects by default when the SM major is 10 and the state is
       bf16, or (``decode_backend="flashinfer"`` on SM90, float32 state) the
       gather/scatter lane of an explicit --linear-attn-decode-backend flashinfer;
       unavailable kernels raise a classified failure

    ``decode_backend`` is the op plan's dispatch: None resolves serving's default
    for the SM and state, "triton" or "flashinfer" names the decode backend. On the
    explicit SM90 FlashInfer lane the conv update is not timed again: it is the same
    kernel serving runs before either decode backend (linear/gdn_backend.py:706-862),
    and the case's Triton dispatch writes that row.
    """
    device = torch.device(device)
    torch.cuda.set_device(device)
    torch.set_default_device(device)

    dtype = torch.bfloat16
    # Serving population: configs/qwen3_next.py:294-305 builds
    # Mamba2CacheParams with configs/mamba_utils.py:63-67,70-107's resolved
    # dtype; mem_cache/memory_pool.py:342-344,390-394 allocates the temporal
    # state in it, and linear/kernels/gdn_triton.py:81-92 consumes it unchanged.
    recurrent_state_dtype = _gdn_state_dtype(mamba_ssm_dtype)
    qk_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    conv_channels = 2 * qk_dim + value_dim

    if aic_debug:
        print(
            f"GDN Generation: d_model={d_model}, num_k_heads={num_k_heads}, head_k_dim={head_k_dim}, "
            f"num_v_heads={num_v_heads}, head_v_dim={head_v_dim}, d_conv={d_conv}"
        )

    conv_weight = torch.randn(conv_channels, d_conv, dtype=dtype, device=device)
    # Resolve serving's exact decode dispatch: SM-major 10 + bf16 uses FI by
    # default; FP32 stays on FLA, and a required-but-missing FI raises.
    flashinfer_gdn_decode_fn, flashinfer_gdn_decode_error = _resolve_flashinfer_gdn_decode(mamba_ssm_dtype)
    default_is_flashinfer = flashinfer_gdn_decode_fn is not None or flashinfer_gdn_decode_error is not None
    explicit_flashinfer = None
    if decode_backend == "flashinfer" and not default_is_flashinfer:
        # The plan's additional SM90 dispatch: an explicit --linear-attn-decode-backend flashinfer.
        explicit_flashinfer, flashinfer_gdn_decode_error = _resolve_explicit_flashinfer_gdn_decode_sm90(mamba_ssm_dtype)
    elif decode_backend == "triton" and default_is_flashinfer:
        raise ValueError(
            f"decode_backend='triton' with mamba_ssm_dtype={mamba_ssm_dtype!r} on SM{get_sm_version()}: "
            "serving's default decode backend there is FlashInfer (arg_groups/attention_hook.py:288-307); "
            "the plan's dispatch does not match this device"
        )
    elif decode_backend not in (None, "triton", "flashinfer"):
        raise ValueError(f"unknown GDN decode_backend {decode_backend!r}")
    explicit_lane = decode_backend == "flashinfer" and not default_is_flashinfer
    fused_decode_conv = _resolve_fused_gdn_decode_conv()
    successful_points = 0
    failed_points = 0
    failures = []

    for batch_size in batch_size_list:
        if aic_debug:
            print(f"  Benchmarking batch_size={batch_size}")

        a = a_log = b = conv_state = dt_bias = mixed_qkv = None
        output = recurrent_state = state_indices = flashinfer_recurrent_state = None
        try:
            num_warmups = 3
            num_runs = 10
            mixed_qkv = torch.randn(batch_size, conv_channels, dtype=dtype, device=device)
            conv_state = torch.zeros(
                batch_size,
                conv_channels,
                d_conv - 1,
                dtype=dtype,
                device=device,
            )
            state_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
            a = torch.randn(batch_size, num_v_heads, dtype=dtype, device=device)
            b = torch.randn(batch_size, num_v_heads, dtype=dtype, device=device)
            a_log = torch.zeros(num_v_heads, dtype=torch.float32, device=device)
            # qwen3_5.py:473-475 creates dt_bias with no explicit dtype
            # (model dtype); the kernel upcasts it on load
            # (fused_sigmoid_gating_recurrent.py:154-160).
            dt_bias = torch.ones(num_v_heads, dtype=dtype, device=device)
            output = torch.empty(
                batch_size,
                1,
                num_v_heads,
                head_v_dim,
                dtype=dtype,
                device=device,
            )

            common_log_data = {
                "phase": "generation",
                "batch_size": batch_size,
                "seq_len": 1,
                "num_tokens": batch_size,
                "d_model": d_model,
                "d_conv": d_conv,
                "num_k_heads": num_k_heads,
                "head_k_dim": head_k_dim,
                "num_v_heads": num_v_heads,
                "head_v_dim": head_v_dim,
                "model_name": model_name,
                "mamba_ssm_dtype": mamba_ssm_dtype,
            }

            conv_kernel_source = "causal_conv1d_update"
            fused_conv_args = None
            if fused_decode_conv is not None:
                # Serving input: the projection outputs as laid out by Qwen3.5
                # (qwen3_5.py:1012-1027) — [Q|K|V|Z] of width qkv_dim + v_dim and [B|A] of
                # width 2*num_v_heads, both model dtype; the kernel unpacks and runs the
                # indexed Conv1D update in one launch (gdn_backend.py:788-800).
                projected_qkvz = torch.randn(batch_size, conv_channels + value_dim, dtype=dtype, device=device)
                projected_ba = torch.randn(batch_size, 2 * num_v_heads, dtype=dtype, device=device)
                fused_conv_fn, fused_conv_eligible = fused_decode_conv
                fused_conv_args = (projected_qkvz, projected_ba, conv_state, conv_weight, None, state_indices)
                fused_conv_kwargs = dict(
                    qkv_dim=conv_channels,
                    v_dim=value_dim,
                    num_v_heads=num_v_heads,
                    activation="silu",
                )
                # the eligibility check takes the tensors and the activation only
                # (gdn_backend.py:721-729); the kernel call takes the full set
                eligible, reason = fused_conv_eligible(*fused_conv_args[:5], activation="silu")
                if eligible:
                    conv_kernel_source = "fused_qkvzba_causal_conv1d_update_contiguous"
                else:
                    # gdn_backend.py:829-851: serving logs the reason and runs the unfused
                    # split + causal_conv1d_update for this shape.
                    print(f"  fused GDN decode conv ineligible ({reason}); serving falls back to causal_conv1d_update")
                    fused_conv_args = None

            def run_conv1d_update():
                if fused_conv_args is not None:
                    fused_conv_fn(*fused_conv_args, head_v_dim=head_v_dim, **fused_conv_kwargs)
                    return
                causal_conv1d_update(
                    mixed_qkv,
                    conv_state,
                    conv_weight,
                    None,
                    activation="silu",
                    conv_state_indices=state_indices,
                )

            if not explicit_lane:
                with benchmark_with_power(
                    device=device,
                    kernel_func=run_conv1d_update,
                    num_warmups=num_warmups,
                    num_runs=num_runs,
                    repeat_n=10,
                ) as results:
                    if not log_perf(
                        item_list=[{**common_log_data, "latency": results["latency_ms"]}],
                        framework="SGLang",
                        version=sglang_version,
                        device_name=torch.cuda.get_device_name(device),
                        op_name="gdn",
                        kernel_source=conv_kernel_source,
                        perf_filename=perf_filename,
                        power_stats=results["power_stats"],
                    ):
                        raise RuntimeError(f"failed to persist SGLang GDN generation row to {perf_filename}")

            if flashinfer_gdn_decode_error is not None:
                raise RuntimeError(flashinfer_gdn_decode_error)

            if explicit_flashinfer is not None:
                # GDNAttnBackend.forward_decode with a FlashInfer decode kernel (no packed
                # decode): q/k/v are split views of the post-conv mixed_qkv, reshaped to
                # [1, bs, heads, dim] (linear/gdn_backend.py:889-911); A_log is the
                # float32 parameter and dt_bias the model-dtype one (models/qwen3_5.py:473-478).
                # FlashInferGDNKernel.decode falls back to Triton when the mutable state
                # pool is not 32-byte aligned (linear/kernels/gdn_flashinfer.py:33,
                # 335-354, 402-415); refuse instead of timing that fallback.
                recurrent_state = torch.zeros(
                    batch_size,
                    num_v_heads,
                    head_v_dim,
                    head_k_dim,
                    dtype=recurrent_state_dtype,
                    device=device,
                )
                if recurrent_state.data_ptr() % 32:
                    raise RuntimeError("GDN state pool is not 32-byte aligned; FlashInfer decode would run Triton")
                explicit_query, explicit_key, explicit_value = torch.split(
                    mixed_qkv, [qk_dim, qk_dim, value_dim], dim=-1
                )
                explicit_query = explicit_query.view(1, batch_size, num_k_heads, head_k_dim)
                explicit_key = explicit_key.view(1, batch_size, num_k_heads, head_k_dim)
                explicit_value = explicit_value.view(1, batch_size, num_v_heads, head_v_dim)
                query_start_loc = torch.arange(batch_size + 1, dtype=torch.int32, device=device)

                def run_gdn_update_explicit_flashinfer():
                    explicit_flashinfer.decode(
                        explicit_query,
                        explicit_key,
                        explicit_value,
                        a,
                        b,
                        A_log=a_log,
                        dt_bias=dt_bias,
                        ssm_states=recurrent_state,
                        cache_indices=state_indices,
                        query_start_loc=query_start_loc,
                    )

                with benchmark_with_power(
                    device=device,
                    kernel_func=run_gdn_update_explicit_flashinfer,
                    num_warmups=num_warmups,
                    num_runs=num_runs,
                    repeat_n=10,
                ) as results:
                    if not log_perf(
                        item_list=[{**common_log_data, "latency": results["latency_ms"]}],
                        framework="SGLang",
                        version=sglang_version,
                        device_name=torch.cuda.get_device_name(device),
                        op_name="gdn",
                        kernel_source="flashinfer_gated_delta_rule_decode",
                        perf_filename=perf_filename,
                        power_stats=results["power_stats"],
                    ):
                        raise RuntimeError(f"failed to persist SGLang GDN generation row to {perf_filename}")

            elif flashinfer_gdn_decode_fn is None:
                recurrent_state = torch.zeros(
                    batch_size,
                    num_v_heads,
                    head_v_dim,
                    head_k_dim,
                    dtype=recurrent_state_dtype,
                    device=device,
                )

                def run_gdn_update():
                    fused_recurrent_gated_delta_rule_packed_decode(
                        mixed_qkv=mixed_qkv,
                        a=a,
                        b=b,
                        A_log=a_log,
                        dt_bias=dt_bias,
                        scale=head_k_dim**-0.5,
                        initial_state=recurrent_state,
                        out=output,
                        ssm_state_indices=state_indices,
                        use_qk_l2norm_in_kernel=True,
                    )

                with benchmark_with_power(
                    device=device,
                    kernel_func=run_gdn_update,
                    num_warmups=num_warmups,
                    num_runs=num_runs,
                    repeat_n=10,
                ) as results:
                    if not log_perf(
                        item_list=[{**common_log_data, "latency": results["latency_ms"]}],
                        framework="SGLang",
                        version=sglang_version,
                        device_name=torch.cuda.get_device_name(device),
                        op_name="gdn",
                        kernel_source="fused_recurrent_gated_delta_rule_packed_decode",
                        perf_filename=perf_filename,
                        power_stats=results["power_stats"],
                    ):
                        raise RuntimeError(f"failed to persist SGLang GDN generation row to {perf_filename}")

            else:
                # Mirrors FlashInferGDNKernel.decode's
                # use_state_pool=True branch argument-for-argument
                # (gdn_flashinfer.py:180-193 — serving selects this
                # backend only on capability major 10, where use_state_pool =
                # sm_major >= 10 takes this branch), which is fed
                # q/k/v split+reshaped from mixed_qkv exactly as
                # GDNAttnBackend.forward_decode does (gdn_backend.py:348-357)
                # before calling the kernel_dispatcher. The state
                # pool is bf16 here, independent of the FLA lane's case dtype,
                # because arg_groups/attention_hook.py:281-345 hard-requires bf16 state on
                # this capability-major-10 backend.
                flashinfer_query, flashinfer_key, flashinfer_value = torch.split(
                    mixed_qkv, [qk_dim, qk_dim, value_dim], dim=-1
                )
                flashinfer_query = flashinfer_query.view(batch_size, 1, num_k_heads, head_k_dim)
                flashinfer_key = flashinfer_key.view(batch_size, 1, num_k_heads, head_k_dim)
                flashinfer_value = flashinfer_value.view(batch_size, 1, num_v_heads, head_v_dim)
                flashinfer_a = a.view(batch_size, 1, num_v_heads)
                flashinfer_b = b.view(batch_size, 1, num_v_heads)
                flashinfer_recurrent_state = torch.zeros(
                    batch_size,
                    num_v_heads,
                    head_v_dim,
                    head_k_dim,
                    dtype=torch.bfloat16,
                    device=device,
                )

                def run_gdn_update_flashinfer():
                    flashinfer_gdn_decode_fn(
                        q=flashinfer_query,
                        k=flashinfer_key,
                        v=flashinfer_value,
                        state=None,
                        A_log=a_log.detach().float(),
                        a=flashinfer_a,
                        dt_bias=dt_bias.detach(),
                        b=flashinfer_b,
                        use_qk_l2norm=True,
                        initial_state=flashinfer_recurrent_state,
                        initial_state_indices=state_indices,
                    )

                with benchmark_with_power(
                    device=device,
                    kernel_func=run_gdn_update_flashinfer,
                    num_warmups=num_warmups,
                    num_runs=num_runs,
                    repeat_n=10,
                ) as results:
                    if not log_perf(
                        item_list=[{**common_log_data, "latency": results["latency_ms"]}],
                        framework="SGLang",
                        version=sglang_version,
                        device_name=torch.cuda.get_device_name(device),
                        op_name="gdn",
                        kernel_source="flashinfer_gated_delta_rule_decode",
                        perf_filename=perf_filename,
                        power_stats=results["power_stats"],
                    ):
                        raise RuntimeError(f"failed to persist SGLang GDN generation row to {perf_filename}")
            successful_points += 1

        except Exception as e:
            failed_points += 1
            failures.append(f"batch_size={batch_size}: {type(e).__name__}: {e}")
            print(f"  Error at batch_size={batch_size}: {e}")
            continue
        finally:
            a = a_log = b = conv_state = dt_bias = mixed_qkv = None
            output = recurrent_state = state_indices = flashinfer_recurrent_state = None
            cleanup_errors = []
            for cleanup_name, cleanup_fn in (
                ("gc.collect", gc.collect),
                ("torch.cuda.empty_cache", torch.cuda.empty_cache),
            ):
                try:
                    cleanup_fn()
                except Exception as cleanup_error:
                    cleanup_errors.append(f"{cleanup_name}: {type(cleanup_error).__name__}: {cleanup_error}")
            if cleanup_errors:
                raise RuntimeError(f"SGLang GDN generation cleanup failed: {'; '.join(cleanup_errors)}")

    summary = f"ok={successful_points} error={failed_points} skip=0"
    print(f"GDN generation summary: {summary}")
    if failed_points or successful_points == 0:
        raise RuntimeError(
            f"SGLang GDN generation collection failed strict completeness: {summary}; "
            f"failed cells: {'; '.join(failures)}"
        )


# --- verify (speculative target-verify) ---------------------------------------

# The verify recurrence lanes the op plan dispatches (op_plans._sglang_gdn_dispatch).
GDN_VERIFY_LANES = ("triton", "flashinfer", "replayssm")

# Head ratios (num_v_heads // num_k_heads) whose verify split runs the fused contiguous
# kernel on CUDA (models/qwen3_5.py:197-199 _GDN_FUSED_QKVZBA_RATIOS, used at :1018-1052);
# any other ratio runs fix_query_key_value_ordering and torch.cat (:675-695, :1053-1064).
_FUSED_QKVZBA_RATIOS_CUDA = (1, 2, 3, 4)

# The ReplaySSM ring length L: --linear-replayssm-cache-len, default 16
# (arg_groups/fields/exec_.py:582-585), which sizes the GDN spec rings
# (mem_cache/memory_pool.py:765, 787-813, 849-862).
_REPLAYSSM_CACHE_LEN = 16


def _gdn_verify_default_lane(mamba_ssm_dtype: str) -> str:
    """The verify lane of a server without verify flags.

    On SM100/103 a bfloat16 state flips the decode backend to FlashInfer
    (arg_groups/attention_hook.py:288-307) and an unset verify backend follows the
    decode backend (layers/attention/linear/utils.py:96-99), so verify runs
    FlashInferGDNKernel.target_verify; everywhere else it resolves to Triton
    (GDNKernelDispatcher, linear/gdn_backend.py:347-362).
    """
    return "flashinfer" if get_sm_version() // 10 == 10 and mamba_ssm_dtype == "bfloat16" else "triton"


def _check_gdn_verify_lane(mamba_ssm_dtype: str, verify_backend: str | None) -> bool:
    """Refuse a verify lane serving cannot select on this device; return whether it is the default lane.

    The default lane also times the projection split and the Conv1D update: every
    lane runs them the same way (linear/gdn_backend.py:1041-1060; the ReplaySSM
    spec pool keeps the per-draft conv windows, mem_cache/memory_pool.py:871-872),
    so the other lanes do not time them again.
    """
    if verify_backend not in GDN_VERIFY_LANES:
        raise ValueError(f"GDN verify needs a verify lane in {list(GDN_VERIFY_LANES)}, got {verify_backend!r}")
    sm_version = get_sm_version()
    default_lane = _gdn_verify_default_lane(mamba_ssm_dtype)
    if verify_backend == "flashinfer":
        # FlashInfer verifies on SM 9 and 10 only (kernels/gdn_flashinfer.py:211); SM100+
        # refuses a non-bfloat16 state for it (attention_hook.py:367-377) and its SM90 MTP
        # path keeps a float32 pool (gdn_flashinfer.py:1-9, gdn_backend.py:347-351).
        major = sm_version // 10
        if not ((major == 10 and mamba_ssm_dtype == "bfloat16") or (major == 9 and mamba_ssm_dtype == "float32")):
            raise ValueError(
                f"verify lane 'flashinfer' with mamba_ssm_dtype={mamba_ssm_dtype!r} on SM{sm_version}: serving "
                "runs FlashInfer verify on SM100/103 with a bfloat16 state or SM90 with a float32 state only "
                "(op_plans._sglang_gdn_dispatch)"
            )
    elif verify_backend == "triton" and default_lane != "triton":
        raise ValueError(
            f"verify lane 'triton' with mamba_ssm_dtype={mamba_ssm_dtype!r} on SM{sm_version}: serving's default "
            "verify lane there is FlashInfer; the plan's dispatch does not match this device"
        )
    return verify_backend == default_lane


def _gdn_verify_split(num_k_heads: int, head_k_dim: int, num_v_heads: int, head_v_dim: int, fused_split):
    """The projection split the model runs before the verify Conv1D: ``(kernel_source, split)``.

    In TARGET_VERIFY mode Qwen3_5GatedDeltaNet.forward does not hand the projected
    pair to the fused decode conv (``packed_verify`` reads the backend's
    supports_packed_verify, which GDNAttnBackend does not define,
    models/qwen3_5.py:1005-1017), and the strided prefill views are for
    non-speculative extend only (:1035-1040), so the fused contiguous kernel splits
    [q|k|v|z] / [b|a] into mixed_qkv, z, b, a (:1018-1052). Other head ratios run
    fix_query_key_value_ordering, two .contiguous() copies and torch.cat (:1053-1064).
    ``split(projected_qkvz, projected_ba)`` returns ``(mixed_qkv, z, b, a)``.
    """
    if num_v_heads // num_k_heads in _FUSED_QKVZBA_RATIOS_CUDA:

        def fused(projected_qkvz, projected_ba):
            return fused_split(projected_qkvz, projected_ba, num_k_heads, num_v_heads, head_k_dim, head_v_dim)

        return "fused_qkvzba_split_reshape_cat_contiguous", fused

    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim

    def unfused(projected_qkvz, projected_ba):
        # models/qwen3_5.py:675-695 (TP-local widths) and :1053-1064.
        query, key, value, z = projected_qkvz.split([key_dim, key_dim, value_dim, value_dim], dim=-1)
        b, a = projected_ba.split([num_v_heads, num_v_heads], dim=-1)
        value = value.reshape(value.size(0), -1, head_v_dim)
        z = z.reshape(z.size(0), -1, head_v_dim)
        b = b.contiguous()
        a = a.contiguous()
        query, key, value = (x.reshape(x.shape[0], -1) for x in (query, key, value))
        return torch.cat((query, key, value), dim=-1), z, b, a

    return "fix_query_key_value_ordering", unfused


def _build_flashinfer_gdn_verify_kernel():
    """Serving's FlashInfer verify kernel.

    GDNKernelDispatcher builds FlashInferGDNKernel() for a FlashInfer decode or
    prefill backend and verifies on it when the verify backend is not Triton and
    the kernel supports target verify (linear/gdn_backend.py:282-290, 330-339, 347-362).
    Returns ``(kernel, None)`` or ``(None, classified_message)`` when it cannot be
    built: a server whose verify resolves to FlashInfer fails at startup the same
    way (kernels/gdn_flashinfer.py:189-226), so the case raises instead of timing
    another kernel.
    """
    sm_version = get_sm_version()
    try:
        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import FlashInferGDNKernel

        kernel = FlashInferGDNKernel()
    except (ImportError, OSError, RuntimeError) as e:
        message = (
            f"SM{sm_version}: FlashInfer GDN verify kernel unavailable ({type(e).__name__}: {e}); a server "
            "whose verify backend resolves to flashinfer fails the same way (linear/kernels/gdn_flashinfer.py:"
            "189-226) -- a collection environment gap, not a skip."
        )
        print(f"  {message}")
        return None, message
    if not kernel.supports_target_verify:
        raise RuntimeError(
            f"FlashInferGDNKernel does not verify on SM{sm_version}; serving's dispatcher would run Triton "
            "(linear/gdn_backend.py:355-362)"
        )
    return kernel, None


def run_gdn_verify_benchmark(
    d_model: int,
    d_conv: int,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    batch_size_list: list[int],
    draft_token_list: list[int],
    model_name: str,
    perf_filename: str,
    sglang_version: str,
    device: str = "cuda:0",
    mamba_ssm_dtype: str = "float32",
    verify_backend: str | None = None,
):
    """
    Benchmark the GDN layer's speculative target-verify kernels (TARGET_VERIFY forward).

    One point is R requests (``batch_size_list``) of T draft tokens each
    (``draft_token_list``, the verify width); the rows record batch_size=R,
    seq_len=T, num_tokens=R*T and a per-layer latency timed under a CUDA graph,
    as serving replays its verify graph. Serving path: Qwen3_5GatedDeltaNet.forward
    (models/qwen3_5.py:1005-1072) -> GDNAttnBackend.forward_extend
    (linear/gdn_backend.py:948-1228). Rows:

    1. the projection split (_gdn_verify_split) and
    2. causal_conv1d_update over the T tokens of each request, writing the
       per-draft intermediate conv windows (gdn_backend.py:1041-1060), both on
       the default lane only (_check_gdn_verify_lane);
    3. the recurrence of ``verify_backend``, the op plan's dispatch:
       * "replayssm": gdn_replayssm_spec_decode(launch_mode="verify")
         (_replayssm_target_verify, gdn_backend.py:1441-1527);
       * "flashinfer": FlashInferGDNKernel.target_verify (gated_delta_rule_mtp,
         kernels/gdn_flashinfer.py:600-730), label flashinfer_gated_delta_rule_mtp;
       * "triton": TritonGDNKernel.target_verify
         (fused_sigmoid_gating_delta_rule_update with per-draft intermediate
         states, kernels/gdn_triton.py:217-257);
    4. fused_qkv_split_gdn_prefill on the FlashInfer lane when the packed q/k/v
       width is at most MAX_FUSED_QKV_SPLIT_DIM: FlashInfer declares no strided
       target-verify input (kernels/kernel_backend.py:15-16), so serving copies
       q/k/v out of the conv output; the Triton (gdn_triton.py:44) and ReplaySSM
       (gdn_backend.py:660-676) lanes take strided views (gdn_backend.py:1078-1102).

    Not timed: the gated RMSNorm after the recurrence (a separate norm kernel), the
    per-layer ``cache_indices >= 0`` compare (gdn_backend.py:993-998) and the
    ReplaySSM commit after the verify forward (see the module docstring).
    """
    times_shared_rows = _check_gdn_verify_lane(mamba_ssm_dtype, verify_backend)
    device = torch.device(device)
    torch.cuda.set_device(device)
    torch.set_default_device(device)

    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkv_split_gdn_prefill,
        fused_qkvzba_split_reshape_cat_contiguous,
    )
    from sglang.srt.layers.attention.linear.gdn_backend import MAX_FUSED_QKV_SPLIT_DIM

    dtype = torch.bfloat16
    state_dtype = _gdn_state_dtype(mamba_ssm_dtype)
    qk_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    conv_channels = 2 * qk_dim + value_dim

    if aic_debug:
        print(
            f"GDN Verify ({verify_backend}): d_model={d_model}, num_k_heads={num_k_heads}, head_k_dim={head_k_dim}, "
            f"num_v_heads={num_v_heads}, head_v_dim={head_v_dim}, d_conv={d_conv}"
        )

    split_kernel_source, split_projection = _gdn_verify_split(
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, fused_qkvzba_split_reshape_cat_contiguous
    )
    verify_kernel = verify_kernel_error = replayssm_verify = None
    if verify_backend == "triton":
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

        verify_kernel = TritonGDNKernel()
        recurrence_kernel_source = "fused_sigmoid_gating_delta_rule_update"
    elif verify_backend == "flashinfer":
        verify_kernel, verify_kernel_error = _build_flashinfer_gdn_verify_kernel()
        recurrence_kernel_source = "flashinfer_gated_delta_rule_mtp"
    else:
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import gdn_replayssm_spec_decode

        replayssm_verify = gdn_replayssm_spec_decode
        recurrence_kernel_source = "gdn_replayssm_spec_decode"
    fused_qkv_split = verify_backend == "flashinfer" and conv_channels <= MAX_FUSED_QKV_SPLIT_DIM

    # Model parameters (models/qwen3_5.py:395-406, 473-478): the conv1d weight
    # [conv_dim, d_conv] and dt_bias in the model dtype, A_log float32; no conv bias.
    conv_weight = torch.randn(conv_channels, d_conv, dtype=dtype, device=device)
    a_log = torch.zeros(num_v_heads, dtype=torch.float32, device=device)
    dt_bias = torch.ones(num_v_heads, dtype=dtype, device=device)
    successful_points = 0
    failed_points = 0
    failures = []

    for batch_size in batch_size_list:
        for draft_tokens in draft_token_list:
            total_tokens = batch_size * draft_tokens
            if aic_debug:
                print(f"  Benchmarking batch_size={batch_size}, draft_tokens={draft_tokens}")

            a = b = cache_indices = conv_pool = conv_windows = intermediate_state_indices = None
            intermediate_states = key = mixed_qkv = post_conv = projected_ba = projected_qkvz = None
            query = query_start_loc = replay_buffers = replay_indices = ssm_pool = value = window_phys = None
            a_tokens = b_tokens = key_tokens = query_tokens = value_tokens = None
            try:
                common_log_data = {
                    "phase": "verify",
                    "batch_size": batch_size,
                    "seq_len": draft_tokens,
                    "num_tokens": total_tokens,
                    "d_model": d_model,
                    "d_conv": d_conv,
                    "num_k_heads": num_k_heads,
                    "head_k_dim": head_k_dim,
                    "num_v_heads": num_v_heads,
                    "head_v_dim": head_v_dim,
                    "model_name": model_name,
                    "mamba_ssm_dtype": mamba_ssm_dtype,
                }

                def log_row(kernel_func, kernel_source, row_data=common_log_data):
                    with benchmark_with_power(
                        device=device,
                        kernel_func=kernel_func,
                        num_warmups=3,
                        num_runs=10,
                        repeat_n=10,
                    ) as results:
                        if not log_perf(
                            item_list=[{**row_data, "latency": results["latency_ms"]}],
                            framework="SGLang",
                            version=sglang_version,
                            device_name=torch.cuda.get_device_name(device),
                            op_name="gdn",
                            kernel_source=kernel_source,
                            perf_filename=perf_filename,
                            power_stats=results["power_stats"],
                        ):
                            raise RuntimeError(f"failed to persist SGLang GDN verify row to {perf_filename}")

                # Serving input: the in_proj outputs per token, [q|k|v|z] and [b|a] in the
                # model dtype (models/qwen3_5.py:990-992, 1041-1052), TP-local widths.
                projected_qkvz = torch.randn(total_tokens, conv_channels + value_dim, dtype=dtype, device=device)
                projected_ba = torch.randn(total_tokens, 2 * num_v_heads, dtype=dtype, device=device)
                mixed_qkv, _, b, a = split_projection(projected_qkvz, projected_ba)

                # The per-layer MambaPool conv state [slots, conv_dim, d_conv - 1]
                # (mem_cache/memory_pool.py:722-729; shape configs/mamba_utils.py:222-225) and
                # the per-draft conv windows: the CUDA linear-chain pool deduplicates them into
                # [slots, conv_dim, T + d_conv - 2] behind an overlapping
                # [slots, T, conv_dim, d_conv - 1] view (memory_pool.py:135-150, 598-636, 916-938).
                # Slots: one per request plus the pool's padding row (:724, :886).
                conv_pool = torch.zeros(batch_size + 1, conv_channels, d_conv - 1, dtype=dtype, device=device)
                window_phys = torch.zeros(
                    batch_size + 1, conv_channels, draft_tokens + d_conv - 2, dtype=dtype, device=device
                )
                conv_windows = window_phys.as_strided(
                    (batch_size + 1, draft_tokens, conv_channels, d_conv - 1),
                    (window_phys.stride(0), 1, window_phys.stride(1), 1),
                )
                # forward_metadata.mamba_cache_indices: one int32 mamba slot per request
                # (layers/attention/hybrid_linear_attn_backend.py:626-629); the verify scratch
                # row table is arange(pool size), request slot i owning row i
                # (layers/attention/linear/utils.py:111-150, gdn_backend.py:541-546, 993-998).
                cache_indices = torch.arange(batch_size, dtype=torch.int32, device=device)
                intermediate_state_indices = torch.arange(batch_size + 1, dtype=torch.int32, device=device)
                # TARGET_VERIFY query_start_loc: every request holds draft_token_num tokens
                # (hybrid_linear_attn_backend.py:285-296).
                query_start_loc = torch.arange(0, total_tokens + 1, draft_tokens, dtype=torch.int32, device=device)

                def run_conv1d_update():
                    # gdn_backend.py:1041-1060; retrieve_* are None for a linear draft chain
                    # (topk 1, hybrid_linear_attn_backend.py:298-305).
                    processed = causal_conv1d_update(
                        mixed_qkv.view(batch_size, draft_tokens, -1).transpose(1, 2),
                        conv_pool,
                        conv_weight,
                        None,
                        "silu",
                        conv_state_indices=cache_indices[:batch_size],
                        intermediate_conv_window=conv_windows,
                        intermediate_state_indices=intermediate_state_indices[:batch_size],
                    )
                    return processed.transpose(1, 2).view(total_tokens, -1)

                if times_shared_rows:
                    log_row(lambda: split_projection(projected_qkvz, projected_ba), split_kernel_source)
                    log_row(run_conv1d_update, "causal_conv1d_update")

                if verify_kernel_error is not None:
                    raise RuntimeError(verify_kernel_error)

                post_conv = run_conv1d_update()
                if fused_qkv_split:

                    def run_qkv_split():
                        return fused_qkv_split_gdn_prefill(
                            post_conv, num_k_heads, num_k_heads, num_v_heads, head_k_dim, head_k_dim, head_v_dim
                        )

                    log_row(run_qkv_split, "fused_qkv_split_gdn_prefill")
                    query, key, value = run_qkv_split()
                else:
                    query, key, value = torch.split(post_conv, [qk_dim, qk_dim, value_dim], dim=-1)
                    query = query.view(1, total_tokens, num_k_heads, head_k_dim)
                    key = key.view(1, total_tokens, num_k_heads, head_k_dim)
                    value = value.view(1, total_tokens, num_v_heads, head_v_dim)

                if replayssm_verify is not None:
                    # _replayssm_target_verify (gdn_backend.py:1441-1527) over the spec pool's
                    # per-layer rings (mem_cache/memory_pool.py:760-862): checkpoint = temporal
                    # [slots, HV, V, K] in the state dtype; d/k rings in the activation (conv)
                    # dtype, [slots, HV, L, V] and [slots, H, L, K] with H the TP-local key heads
                    # (configs/mamba_utils.py:184-187, 211-215); g ring float32 [slots, HV, L];
                    # the bf16 low parts rawv/rawk, and no beta ring (:849-862).
                    ring_len = _REPLAYSSM_CACHE_LEN
                    if 2 * draft_tokens > ring_len:
                        raise ValueError(
                            f"ReplaySSM verify needs --linear-replayssm-cache-len >= 2 * draft tokens "
                            f"({ring_len} < {2 * draft_tokens}; gdn_replayssm_spec_decode.py:850-862)"
                        )
                    slots = batch_size + 1
                    # Cursors (memory_pool.py:1039-1053): commit_gdn_replayssm_spec advances
                    # write_pos by the accepted count and flags the requests to fold;
                    # commit_gdn_replayssm_circular folds them and clears write_pos and
                    # is_flush (gdn_replayssm_spec_decode.py:773-810, :1269-1371). A
                    # non-float32 state folds on every commit (spec_utils.py:1121
                    # fold_every_commit; :865-866 flags every row with new_wp > 0), so its
                    # verify always sees write_pos 0. A float32 state folds only when
                    # write_pos + 2 * T > L (:867-868), so its verify sees write_pos in
                    # [0, L - 2*T]; those rows take the midpoint. is_flush is 0 for both.
                    write_pos = 0 if state_dtype != torch.float32 else (ring_len - 2 * draft_tokens) // 2
                    replay_buffers = {
                        "checkpoint_state": torch.zeros(
                            slots, num_v_heads, head_v_dim, head_k_dim, dtype=state_dtype, device=device
                        ),
                        "d_cache": torch.zeros(slots, num_v_heads, ring_len, head_v_dim, dtype=dtype, device=device),
                        "k_cache": torch.zeros(slots, num_k_heads, ring_len, head_k_dim, dtype=dtype, device=device),
                        "g_cache": torch.zeros(slots, num_v_heads, ring_len, dtype=torch.float32, device=device),
                        "rawv_cache": torch.zeros(slots, num_v_heads, ring_len, head_v_dim, dtype=dtype, device=device),
                        "rawk_cache": torch.zeros(slots, num_k_heads, ring_len, head_k_dim, dtype=dtype, device=device),
                        "write_pos": torch.full((slots,), write_pos, dtype=torch.int32, device=device),
                        "cache_base": torch.zeros(slots, dtype=torch.int32, device=device),
                        "is_flush": torch.zeros(slots, dtype=torch.int8, device=device),
                    }
                    # replay_indices = forward_batch.req_pool_indices (int64,
                    # managers/schedule_batch.py:3609); q/k/v/a/b flattened per token as
                    # _replayssm_target_verify does (gdn_backend.py:1478-1483).
                    replay_indices = torch.arange(batch_size, dtype=torch.int64, device=device)
                    query_tokens = query.reshape(total_tokens, num_k_heads, head_k_dim)
                    key_tokens = key.reshape(total_tokens, num_k_heads, head_k_dim)
                    value_tokens = value.reshape(total_tokens, num_v_heads, head_v_dim)
                    a_tokens = a.reshape(total_tokens, num_v_heads)
                    b_tokens = b.reshape(total_tokens, num_v_heads)

                    def run_recurrence():
                        out = query_tokens.new_empty(total_tokens, num_v_heads, head_v_dim)
                        replayssm_verify(
                            q=query_tokens,
                            k=key_tokens,
                            v=value_tokens,
                            a=a_tokens,
                            b=b_tokens,
                            A_log=a_log,
                            dt_bias=dt_bias,
                            beta_cache=None,
                            out=out,
                            query_start_loc=query_start_loc,
                            ssm_state_indices=cache_indices,
                            replay_indices=replay_indices,
                            max_cache_len=ring_len,
                            max_spec_len=draft_tokens,
                            scale=head_k_dim**-0.5,
                            use_qk_l2norm_in_kernel=True,
                            null_block_id=-1,
                            launch_mode="verify",
                            **replay_buffers,
                        )

                else:
                    # The pool's temporal state [slots, HV, V, K] in the state dtype and the
                    # per-draft state scratch [slots, T, HV, V, K] (mem_cache/memory_pool.py
                    # :749-753, 883-894), passed whole as serving does (gdn_backend.py:1147-1163).
                    ssm_pool = torch.zeros(
                        batch_size + 1, num_v_heads, head_v_dim, head_k_dim, dtype=state_dtype, device=device
                    )
                    intermediate_states = torch.zeros(
                        batch_size + 1,
                        draft_tokens,
                        num_v_heads,
                        head_v_dim,
                        head_k_dim,
                        dtype=state_dtype,
                        device=device,
                    )
                    # FlashInferGDNKernel.target_verify falls back to Triton for a mutable buffer
                    # not 32-byte aligned (kernels/gdn_flashinfer.py:33, 335-351, 655-675);
                    # refuse instead of timing that fallback.
                    misaligned = ssm_pool.data_ptr() % 32 or intermediate_states.data_ptr() % 32
                    if verify_backend == "flashinfer" and misaligned:
                        raise RuntimeError(
                            "GDN verify state buffers are not 32-byte aligned; FlashInfer verify would run Triton"
                        )

                    def run_recurrence():
                        verify_kernel.target_verify(
                            A_log=a_log,
                            dt_bias=dt_bias,
                            q=query,
                            k=key,
                            v=value,
                            a=a,
                            b=b,
                            ssm_states=ssm_pool,
                            cache_indices=cache_indices,
                            query_start_loc=query_start_loc,
                            intermediate_states_buffer=intermediate_states,
                            intermediate_state_indices=intermediate_state_indices,
                            cache_steps=draft_tokens,
                            retrieve_parent_token=None,
                            stable_rows=False,
                        )

                log_row(run_recurrence, recurrence_kernel_source)
                successful_points += 1

            except Exception as e:
                failed_points += 1
                failures.append(f"batch_size={batch_size} draft_tokens={draft_tokens}: {type(e).__name__}: {e}")
                print(f"  Error at batch_size={batch_size}, draft_tokens={draft_tokens}: {e}")
                continue
            finally:
                a = b = cache_indices = conv_pool = conv_windows = intermediate_state_indices = None
                intermediate_states = key = mixed_qkv = post_conv = projected_ba = projected_qkvz = None
                query = query_start_loc = replay_buffers = replay_indices = ssm_pool = value = window_phys = None
                a_tokens = b_tokens = key_tokens = query_tokens = value_tokens = None
                cleanup_errors = []
                for cleanup_name, cleanup_fn in (
                    ("gc.collect", gc.collect),
                    ("torch.cuda.empty_cache", torch.cuda.empty_cache),
                ):
                    try:
                        cleanup_fn()
                    except Exception as cleanup_error:
                        cleanup_errors.append(f"{cleanup_name}: {type(cleanup_error).__name__}: {cleanup_error}")
                if cleanup_errors:
                    raise RuntimeError(f"SGLang GDN verify cleanup failed: {'; '.join(cleanup_errors)}")

    summary = f"ok={successful_points} error={failed_points} skip=0"
    print(f"GDN verify summary: {summary}")
    if failed_points or successful_points == 0:
        raise RuntimeError(
            f"SGLang GDN verify collection failed strict completeness: {summary}; failed cells: {'; '.join(failures)}"
        )


def run_gdn_torch(
    phase: str,
    d_model: int,
    d_conv: int,
    num_k_heads: int,
    head_k_dim: int,
    num_v_heads: int,
    head_v_dim: int,
    batch_size_list: list[int],
    seq_len_list: list[int] | None,
    model_name: str,
    mamba_ssm_dtype: str = "float32",
    kernel_backend: str | None = None,
    *,
    perf_filename: str,
    device: str = "cuda:0",
):
    """
    Main entry point for GDN benchmarking using SGLang's Triton FLA kernels.

    Routes to appropriate benchmark function based on phase.
    Imports the target SGLang kernels at runtime. ``mamba_ssm_dtype`` is the
    case's SSM state dtype (float32 or bfloat16, persisted in every row);
    ``kernel_backend`` is the op plan's dispatch (op_plans._sglang_gdn_dispatch):
    the prefill backend of a context case, the decode backend of a generation
    case, the verify lane (triton, flashinfer or replayssm) of a verify case;
    None is serving's default lane. A verify case's ``seq_len_list`` holds its
    draft tokens per request.
    """
    if mamba_ssm_dtype not in GDN_SSM_STATE_DTYPES:
        raise ValueError(
            f"SGLang GDN collection supports mamba_ssm_dtype in {list(GDN_SSM_STATE_DTYPES)}, got {mamba_ssm_dtype!r}"
        )

    import contextlib

    with (
        open(os.devnull, "w") as _devnull_file,
        contextlib.redirect_stdout(_devnull_file),
        contextlib.redirect_stderr(_devnull_file),
    ):
        # sglang 0.5.17 relocated these two from
        # sglang.srt.layers.attention.fla.* to the new top-level
        # sglang.kernels.ops.attention.fla.* package; both function bodies
        # are byte-identical at the new location (verified against the
        # v0.5.14/v0.5.17 tags directly). Try the new
        # (>=0.5.17) location first since that's where sglang's own code
        # now imports them from.
        try:
            from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
            from sglang.kernels.ops.attention.fla.fused_recurrent import (
                fused_recurrent_gated_delta_rule_packed_decode,
            )
        except ImportError:
            from sglang.srt.layers.attention.fla.chunk import chunk_gated_delta_rule
            from sglang.srt.layers.attention.fla.fused_recurrent import (
                fused_recurrent_gated_delta_rule_packed_decode,
            )

        # gdn_backend.py:13-16 imports both conv entry points from
        # causal_conv1d_triton and rebinds only causal_conv1d_fn to the CUDA
        # wrapper (:34-39) — GDN decode keeps the Triton update kernel.
        # Re-verified at v0.5.17: same pattern, now at
        # gdn_backend.py:6-8 (import) / :38-43 (rebind). causal_conv1d_fn's
        # own module path is unaffected by the 0.5.17 kernel reorg;
        # causal_conv1d_update moved the same way as the two fla imports
        # above (sglang.srt.layers.attention.mamba.causal_conv1d_triton ->
        # sglang.kernels.ops.mamba.causal_conv1d_triton), byte-identical
        # signature (independently re-diffed).
        from sglang.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn

        try:
            from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
        except ImportError:
            from sglang.srt.layers.attention.mamba.causal_conv1d_triton import causal_conv1d_update

    from importlib.metadata import version as _get_version

    sglang_version = _get_version("sglang")

    globals().update(
        {
            "causal_conv1d_fn": causal_conv1d_fn,
            "causal_conv1d_update": causal_conv1d_update,
            "chunk_gated_delta_rule": chunk_gated_delta_rule,
            "fused_recurrent_gated_delta_rule_packed_decode": fused_recurrent_gated_delta_rule_packed_decode,
        }
    )

    if phase == "context":
        run_gdn_context_benchmark(
            d_model=d_model,
            d_conv=d_conv,
            num_k_heads=num_k_heads,
            head_k_dim=head_k_dim,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            batch_size_list=batch_size_list,
            seq_len_list=seq_len_list,
            model_name=model_name,
            perf_filename=perf_filename,
            sglang_version=sglang_version,
            device=device,
            mamba_ssm_dtype=mamba_ssm_dtype,
            prefill_backend=kernel_backend,
        )
    elif phase == "generation":
        run_gdn_generation_benchmark(
            d_model=d_model,
            d_conv=d_conv,
            num_k_heads=num_k_heads,
            head_k_dim=head_k_dim,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            batch_size_list=batch_size_list,
            model_name=model_name,
            perf_filename=perf_filename,
            sglang_version=sglang_version,
            device=device,
            mamba_ssm_dtype=mamba_ssm_dtype,
            decode_backend=kernel_backend,
        )
    elif phase == "verify":
        run_gdn_verify_benchmark(
            d_model=d_model,
            d_conv=d_conv,
            num_k_heads=num_k_heads,
            head_k_dim=head_k_dim,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            batch_size_list=batch_size_list,
            draft_token_list=seq_len_list,
            model_name=model_name,
            perf_filename=perf_filename,
            sglang_version=sglang_version,
            device=device,
            mamba_ssm_dtype=mamba_ssm_dtype,
            verify_backend=kernel_backend,
        )
    else:
        raise ValueError(f"Unknown phase: {phase}")

    # Return EXIT_CODE_RESTART to signal that a process restart would be
    # desirable for GPU memory cleanup.  collect.py's orchestrator previously
    # relied on this function calling sys.exit(EXIT_CODE_RESTART) directly,
    # which killed the worker process after each task so the OS reclaimed GPU
    # memory before the next task started.  That also prevented the __main__
    # for-loop from completing more than one case when run standalone.
    #
    # The sys.exit has been moved outside the loop in __main__ so that all
    # test cases run in sequence.  When invoked via collect.py, the worker
    # honors this returned sentinel (collect.py raises SystemExit on it after
    # marking the task done), so per-task process recycling still happens on
    # that path.
    return WORKER_RESTART


if __name__ == "__main__":
    import sys
    from importlib.metadata import version as _get_ver

    from collector.registry_types import PerfFile

    print(f"GDN Collector - SGLang {_get_ver('sglang')}")
    print(f"SM Version: {get_sm_version()}")
    print(f"Device: {torch.cuda.get_device_name()}")
    print()

    test_cases = get_gdn_test_cases()
    print(f"Total test cases: {len(test_cases)}")

    last_exit_code = 0
    for i, test_case in enumerate(test_cases):
        (
            phase,
            d_model,
            d_conv,
            num_k_heads,
            head_k_dim,
            num_v_heads,
            head_v_dim,
            batch_size_list,
            seq_len_list,
            model_name,
            mamba_ssm_dtype,
            kernel_backend,
        ) = test_case

        print(f"\n[{i + 1}/{len(test_cases)}] {model_name} - {phase}")
        print(
            f"  d_model={d_model}, num_k_heads={num_k_heads}, head_k_dim={head_k_dim}, "
            f"num_v_heads={num_v_heads}, head_v_dim={head_v_dim}, d_conv={d_conv}"
        )

        if phase == "context":
            print(f"  batch_sizes={batch_size_list}")
            print(f"  seq_lens={seq_len_list}")
        elif phase == "verify":
            print(f"  batch_sizes={batch_size_list}, draft_tokens={seq_len_list}, lane={kernel_backend}")
        else:
            print(f"  batch_sizes={batch_size_list}")

        last_exit_code = run_gdn_torch(
            phase=phase,
            d_model=d_model,
            d_conv=d_conv,
            num_k_heads=num_k_heads,
            head_k_dim=head_k_dim,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            batch_size_list=batch_size_list,
            seq_len_list=seq_len_list,
            model_name=model_name,
            mamba_ssm_dtype=mamba_ssm_dtype,
            kernel_backend=kernel_backend,
            perf_filename=PerfFile.GDN,
        )

    sys.exit(last_exit_code)
