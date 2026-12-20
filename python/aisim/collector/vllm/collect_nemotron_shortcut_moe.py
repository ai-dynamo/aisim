# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
# Copyright contributors to the vLLM project. Modified for collector execution.

"""Nemotron shortcut BF16 routed experts in vLLM (vllm/models/nemotron_shortcut/nvidia/moe/).

The experts are built as NemotronShortcutMoE builds them (moe/layer.py), on one rank of the EP or TP group, and the
rows time their quant method's ``apply`` on precomputed top-k ids (moe/experts.py:apply_moe_kernel), the boundary of
the TRT-LLM rows. Not timed, as there: the router, latent projections, shared experts and EP collectives. EP is
allgather_reducescatter (experts.py:686-697), so ``num_tokens`` is the tokens every EP rank runs.
"""

__compat__ = "vllm==0.35.0"

import contextlib
import gc
from types import SimpleNamespace

import torch
from collector.helper import (
    FIRST_POINT_WARMUP_SECONDS,
    MOE_WEIGHT_MATRIX_SUFFIXES,
    balanced_logits,
    benchmark_with_power,
    fill_dense_weight_,
    flashinfer_autotuned,
    flashinfer_tuning_bucket,
    get_sm_version,
    log_perf,
    power_law_logits_v3,
)
from collector.op_plans import plan_cases
from vllm.version import __version__ as vllm_version

# The BF16 experts NemotronShortcutMoEMethod selects (moe/flashinfer.py). Like FlashInferExperts, they leave
# tune_max_num_tokens at FlashInfer's default.
_EXPERTS = "NemotronShortcutFlashInferExperts"
_TUNE_MAX_NUM_TOKENS = 8192


def get_nemotron_shortcut_moe_test_cases():
    return plan_cases("nemotron_shortcut_moe", "vllm", get_sm_version())


def run_nemotron_shortcut_moe(
    moe_dtype,
    token_counts,
    hidden_size,
    inter_size,
    topk,
    num_experts,
    moe_tp_size,
    moe_ep_size,
    distribution,
    power_law_alpha,
    model_name,
    kernel_source,
    *,
    perf_filename,
    device="cuda:0",
):
    from collector.trtllm.module_series import run_points
    from collector.vllm.utils import setup_distributed
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
    from vllm.models.nemotron_shortcut.nvidia.moe.config import NemotronShortcutMoEConfig
    from vllm.models.nemotron_shortcut.nvidia.moe.experts import NemotronShortcutRoutedExperts
    from vllm.v1.worker.workspace import init_workspace_manager

    if (moe_dtype, kernel_source) != ("bfloat16", "vllm_flashinfer_cutlass_bf16"):
        raise ValueError(f"this collector builds BF16 experts, not {moe_dtype!r} on {kernel_source!r}")
    device = torch.device(device)
    setup_distributed(device)
    torch.cuda.set_device(device)
    init_workspace_manager(device)

    experts, inter = num_experts // moe_ep_size, inter_size // moe_tp_size
    if inter % 128 or hidden_size % 128:
        # flashinfer.py:_check_aligned: the FlashInfer grouped GEMMs tile K and N by 128.
        raise ValueError(
            "FIXME(kernel-limit): Shortcut expert hidden and per-rank intermediate sizes must be multiples of 128"
        )
    weights = 4 * experts * hidden_size * inter
    # mem_get_info counts torch's cached blocks as used: release an earlier case's first.
    gc.collect()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    if weights >= free:
        raise RuntimeError(f"FIXME(kernel-limit): does not fit: expert weights need {weights:g} bytes, {free} free")

    vllm_config = VllmConfig()
    # The model-config fields FusedMoE reads, as collect_moe.py sets them.
    vllm_config.model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(model_type=""),
        model="collector_dummy",
        quantization_config=None,
    )
    vllm_config.scheduler_config.max_num_batched_tokens = max(token_counts)
    # Serving's EP for this model: linear placement, all-gather/reduce-scatter (experts.py:686-697).
    vllm_config.parallel_config.enable_expert_parallel = moe_ep_size > 1
    vllm_config.parallel_config.all2all_backend = "allgather_reducescatter"
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with set_current_vllm_config(vllm_config):
            moe_module = FusedMoEFactory(
                num_experts=num_experts,
                top_k=topk,
                hidden_size=hidden_size,
                intermediate_size=inter_size,
                params_dtype=torch.bfloat16,
                renormalize=topk > 1,
                quant_config=None,
                # One physical rank; the logical size gives the local experts and rank 0's expert interval.
                tp_size=moe_ep_size if moe_ep_size > 1 else moe_tp_size,
                dp_size=1,
                pcp_size=1,
                prefix="model.layers.0.moe.experts",
                activation="relu2_no_mul",
                scoring_func="sigmoid",
                e_score_correction_bias=torch.zeros(num_experts, dtype=torch.float32, device=device),
                router_logits_dtype=torch.float32,
                ckpt_names=("up_proj", "down_proj", None),
                moe_config_cls=NemotronShortcutMoEConfig,
                routed_experts_cls=NemotronShortcutRoutedExperts,
                # The clamp NemotronShortcutMoE passes from the config's activation_clamp_value (moe/layer.py).
                routed_experts_args={"activation_clamp_value": 16.0},
            )
            moe_module.to(device)
            moe_module.eval()
            moe_module.requires_grad_(False)
            routed_experts = moe_module.routed_experts
            # Dense, checkpoint-like weight bits, as collect_moe.py fills them.
            with torch.no_grad():
                for name, parameter in routed_experts.named_parameters(recurse=False):
                    if "scale" not in name and name.endswith(MOE_WEIGHT_MATRIX_SUFFIXES):
                        fill_dense_weight_(parameter.data)
                    elif parameter.dtype == torch.uint8:
                        parameter.fill_(127)
                    elif parameter.is_floating_point():
                        parameter.fill_(1.0 if "scale" in name else 0.01)
                    else:
                        parameter.zero_()
            quant_method = routed_experts.quant_method
            quant_method.process_weights_after_loading(routed_experts)
    finally:
        torch.set_default_dtype(previous_dtype)

    leaf_experts = quant_method.moe_kernel.fused_experts
    if type(leaf_experts).__name__ != _EXPERTS:
        # NemotronShortcutMoEMethod falls back to Triton where FlashInfer lacks the clamp.
        raise RuntimeError(f"vLLM selected {type(leaf_experts).__name__}, not {_EXPERTS}")
    # Serving autotunes FlashInfer's MoE ops at warm-up (collect_moe.py, flashinfer_autotuned).
    max_tuned_tokens = vllm_config.scheduler_config.max_num_batched_tokens

    def run_point(num_tokens, _prefix, _dry_run):
        need = num_tokens * (hidden_size + topk * (hidden_size + inter)) * 2
        free, _ = torch.cuda.mem_get_info(device)
        if need >= free:
            raise RuntimeError(f"FIXME(kernel-limit): does not fit: activations need {need} bytes, {free} free")
        if distribution == "balanced":
            logits = balanced_logits(num_tokens, num_experts, topk)
        elif distribution == "power_law":
            logits = power_law_logits_v3(num_tokens, num_experts, topk, moe_ep_size, power_law_alpha)
        else:
            raise ValueError(f"unknown expert distribution {distribution!r}")
        ids = torch.topk(logits.float(), topk, dim=-1, sorted=False).indices.to(device=device, dtype=torch.int32)
        scores = torch.full((num_tokens, topk), 1.0 / topk, device=device, dtype=torch.float32)
        x = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)

        def kernel():
            quant_method.apply(routed_experts, x, scores, ids, None, None)

        tune_tokens = flashinfer_tuning_bucket(num_tokens, max_tuned_tokens, tune_max_num_tokens=_TUNE_MAX_NUM_TOKENS)
        with (
            set_current_vllm_config(vllm_config),
            set_forward_context({}, vllm_config),
            flashinfer_autotuned(tune_tokens, kernel, label=kernel_source)
            if tune_tokens is not None
            else contextlib.nullcontext(),
            benchmark_with_power(
                device,
                kernel,
                min_warmup_seconds=FIRST_POINT_WARMUP_SECONDS if num_tokens == max(token_counts) else 0.0,
            ) as results,
        ):
            pass
        label = f"power_law_{power_law_alpha}" if distribution == "power_law" else distribution
        log_perf(
            item_list=[
                {
                    "moe_dtype": moe_dtype,
                    "num_tokens": num_tokens,
                    "hidden_size": hidden_size,
                    "inter_size": inter_size,
                    "topk": topk,
                    "num_experts": num_experts,
                    "moe_tp_size": moe_tp_size,
                    "moe_ep_size": moe_ep_size,
                    "distribution": label,
                    "default_eligible": False,
                    "latency": results["latency_ms"],
                }
            ],
            framework="VLLM",
            version=vllm_version,
            device_name=torch.cuda.get_device_name(device),
            op_name="moe",
            kernel_source=kernel_source,
            perf_filename=perf_filename,
            power_stats=results["power_stats"],
        )
        return results["latency_ms"]

    return run_points(((num_tokens, 0) for num_tokens in token_counts), run_point, label="Nemotron Shortcut MoE")
