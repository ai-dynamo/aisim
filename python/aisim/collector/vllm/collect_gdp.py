# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from vLLM v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914).
# Copyright contributors to the vLLM project. Modified for collector execution.

"""Nemotron shortcut GDP mixer kernels in vLLM (vllm/models/nemotron_shortcut/nvidia/gdp.py).

The rows time ``NemotronShortcutGDPMixer._forward`` in the four kernel roles of the TRT-LLM GDP rows
(op_plans._gdp_dispatch; kernel_source_backends.yaml cites each role's vLLM code). The mixer's own methods run
(``_split_heads``, ``gdp_prefill``) on a stand-in ``self`` with one TP rank's sizes, as the cases give them.

Deviations:
- TRT-LLM's ``gdp_recurrent`` row times its recurrent kernel alone. vLLM runs the q/k L2 norms, gates and state
  gather and scatter as separate kernels in the op (gdp.py:696-721), and the GdpOp graph has no other row for them,
  so this row holds them.
- The prefill roles run eagerly, ten calls per timed run, where TRT-LLM's rows replay a graph: serving runs them
  eagerly (the op splits the piecewise graph), and the region holds host work a graph would hide.
- The conv window has verify_width - 1 extra columns on verify rows only; a server with MTP has them on every row,
  which changes the slot stride and nothing the kernels compute.
"""

__compat__ = "vllm==0.35.0"

import gc
from types import SimpleNamespace

import torch
from collector.helper import benchmark_with_power, get_sm_version, log_perf
from collector.op_plans import plan_cases
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from vllm.models.nemotron_shortcut.nvidia.gdp import NemotronShortcutGDPMixer, gdp_prefill
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import compute_causal_conv1d_metadata
from vllm.version import __version__ as vllm_version


def get_gdp_test_cases():
    return plan_cases("gdp", "vllm", get_sm_version())


def _mixer(num_heads, num_groups, head_v_dim, head_k_dim, num_householder, device):
    """The attributes of one rank's NemotronShortcutGDPMixer that its branches read (gdp.py:244-308)."""
    value_dim = num_heads * head_v_dim
    key_dim = num_groups * head_k_dim
    # Serving loads A_log and dt_bias as fp32 parameters (gdp.py:301-306); these are the scale of trained values.
    return SimpleNamespace(
        activation="silu",
        num_heads=num_heads,
        num_groups=num_groups,
        head_dim=head_v_dim,
        key_head_dim=head_k_dim,
        num_householder=num_householder,
        value_dim=value_dim,
        key_dim=key_dim,
        conv_dim=num_householder * value_dim + (num_householder + 1) * key_dim,
        A_log=torch.empty(num_heads, device=device, dtype=torch.float32).uniform_(-1.0, 1.0),
        dt_bias=torch.empty(num_heads, device=device, dtype=torch.float32).uniform_(-4.0, 0.0),
    )


def _minimum_bytes(kernel_source, mixer, tokens, batch_size, width, d_conv):
    """The bytes this row allocates, which must fit before anything is allocated."""
    heads, v_dim, k_dim, n = mixer.num_heads, mixer.head_dim, mixer.key_head_dim, mixer.num_householder
    state_rows = 1 + batch_size * width
    state_len = d_conv - 1 + width - 1
    projected = tokens * (mixer.value_dim + mixer.conv_dim + n * heads + heads) * 2
    conv_state = state_rows * mixer.conv_dim * state_len * 2
    ssm_state = state_rows * heads * v_dim * k_dim * 4
    out = tokens * heads * v_dim * 2
    minimum = projected + out + mixer.conv_dim * d_conv * 2
    if kernel_source == "causal_conv1d_fwd":
        return minimum + conv_state + tokens * mixer.conv_dim * 2
    if kernel_source == "gdp_recurrent":
        # contiguous v, L2-normed k and q, fp32 decay and beta, gathered initial and final states
        glue = tokens * (mixer.value_dim * n + mixer.key_dim * (n + 1)) * 2 + tokens * heads * (1 + n) * 4 * 2
        return minimum + glue + ssm_state + 2 * batch_size * heads * v_dim * k_dim * 4
    if kernel_source == "causal_conv1d_update":
        return minimum + conv_state
    return minimum + ssm_state


def run_gdp_torch(
    phase,
    batch_size,
    seq_len,
    verify_width,
    write_intermediate_state,
    d_model,
    d_conv,
    num_heads,
    num_groups,
    head_v_dim,
    head_k_dim,
    num_householder,
    model_name,
    kernel_source,
    *,
    perf_filename,
    device="cuda:0",
):
    device = torch.device(device)
    torch.cuda.set_device(device)
    roles = ("causal_conv1d_fwd", "gdp_recurrent") if phase == "context" else ("causal_conv1d_update", "gdp_decode")
    if phase not in ("context", "generation", "verify") or kernel_source not in roles:
        raise ValueError(f"vLLM runs no GDP kernel {kernel_source!r} in phase {phase!r}")
    if write_intermediate_state != (phase == "verify"):
        raise ValueError("GDP verify writes every step's state; context and generation do not")
    if num_groups != num_heads:
        # gdp.py:234-237
        raise ValueError("FIXME(kernel-limit): vLLM's GDP mixer needs gdp_num_groups == gdp_num_heads")
    tokens = batch_size * seq_len
    width = verify_width if phase == "verify" else 1
    mixer = _mixer(num_heads, num_groups, head_v_dim, head_k_dim, num_householder, device)
    minimum = _minimum_bytes(kernel_source, mixer, tokens, batch_size, width, d_conv)
    # mem_get_info counts torch's cached blocks as used: release an earlier case's first, or a worker that ran a
    # large case refuses the smaller ones after it.
    gc.collect()
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    if minimum >= free:
        raise RuntimeError(f"FIXME(kernel-limit): does not fit: at least {minimum} bytes, {free} bytes free")

    heads, n = num_heads, num_householder
    # One [tokens, in_proj] row per token, split as forward_projected splits it (gdp.py:371-379): the conv input
    # and the gates are strided views of the projection, as the custom op receives them; b and a are the copies
    # forward_projected hands it (gdp.py:394-397).
    projected = torch.randn(
        tokens, mixer.value_dim + mixer.conv_dim + n * heads + heads, device=device, dtype=torch.bfloat16
    )
    _, mixed_vkq, b, a = projected.split([mixer.value_dim, mixer.conv_dim, n * heads, heads], dim=-1)
    b, a = b.clone(), a.clone()
    # Small weights keep the in-place conv's repeated replays finite.
    conv_weights = torch.empty(mixer.conv_dim, d_conv, device=device, dtype=torch.bfloat16).normal_(0.0, 0.02)
    core_out = torch.zeros(tokens, heads, head_v_dim, device=device, dtype=torch.bfloat16)

    # The cache pools as vLLM allocates them (gdp_state_shape, gdp.py:60-90), the conv state in serving's default
    # SD layout (mamba_utils.get_conv_state_layout) and the recurrent state in fp32. Slot 0 is the null block; each
    # request owns `width` slots, one per verify step (spec_state_indices_tensor), and resumes from its first.
    state_len = d_conv - 1 + width - 1
    state_rows = 1 + batch_size * width
    conv_state = torch.zeros(state_rows, state_len, mixer.conv_dim, device=device, dtype=torch.bfloat16)
    conv_state = conv_state.transpose(-1, -2)
    ssm_state = torch.zeros(state_rows, heads, head_v_dim, head_k_dim, device=device, dtype=torch.float32)
    slots = torch.arange(1, state_rows, device=device, dtype=torch.int32).view(batch_size, width)
    state_indices = slots[:, 0]

    if phase == "context":
        query_start_loc_cpu = torch.arange(0, tokens + 1, seq_len, dtype=torch.int32)
        query_start_loc = query_start_loc_cpu.to(device)
        # The metadata GDNAttentionMetadataBuilder.build gives an all-prefill step (gdn_attn.py), conv metadata
        # included; without it the conv takes a non-serving branch that reads the lengths on the host.
        nums_dict, batch_ptr, token_chunk_offset_ptr = compute_causal_conv1d_metadata(
            query_start_loc_cpu, device=device
        )
        # Fresh prompts: no initial state, as the TRT-LLM rows.
        has_initial_state = torch.zeros(batch_size, device=device, dtype=torch.bool)
        metadata = GDNAttentionMetadata(
            num_prefills=batch_size,
            num_prefill_tokens=tokens,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=tokens,
            has_initial_state=has_initial_state,
            non_spec_query_start_loc=query_start_loc,
            non_spec_state_indices_tensor=state_indices,
            nums_dict=nums_dict,
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=token_chunk_offset_ptr,
        )

        def conv():
            return causal_conv1d_fn(
                mixed_vkq.transpose(0, 1),
                conv_weights,
                None,
                activation=mixer.activation,
                conv_states=conv_state,
                has_initial_state=has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start_loc,
                metadata=metadata,
            ).transpose(0, 1)

        if kernel_source == "causal_conv1d_fwd":
            kernel = conv
        else:
            conv_out = conv()

            def kernel():
                value, key, query = NemotronShortcutGDPMixer._split_heads(mixer, conv_out, l2norm_qk=True)
                decay = -mixer.A_log.float().exp() * torch.nn.functional.softplus(a.float() + mixer.dt_bias.float())
                beta = b.reshape(tokens, n, heads).sigmoid()
                initial_state = ssm_state[state_indices].contiguous()
                initial_state[~has_initial_state] = 0
                _, last_state = gdp_prefill(query, key, value, decay, beta, initial_state, query_start_loc, core_out)
                ssm_state[state_indices] = last_state.to(ssm_state.dtype)

    else:
        # One window of `width` tokens per request, every window full: the rectangular case (gdp.py:592-601). The
        # slot tensors depend only on the step's metadata, so the first GDP layer builds them and the others reuse
        # them (gdp.py:580-624): they are built here, outside the measurement.
        if kernel_source == "causal_conv1d_update":
            # The decode conv (gdp.py:685-693), or the verify conv with num_accepted_tokens (gdp.py:568-579).
            spec = {"validate_data": phase == "generation"}
            if phase == "verify":
                spec.update(
                    num_accepted_tokens=torch.ones(batch_size, device=device, dtype=torch.int32),
                    query_start_loc=torch.arange(0, tokens + 1, width, device=device, dtype=torch.int32),
                    max_query_len=width,
                )

            def kernel():
                causal_conv1d_update(
                    mixed_vkq,
                    conv_state,
                    conv_weights,
                    None,
                    mixer.activation,
                    conv_state_indices=state_indices,
                    **spec,
                )

        else:
            from flashinfer.cake_gdp import cake_gated_delta_product_mtp

            # q/k/v are strided views of the conv output (gdp.py:696-698); each step's state is written
            # (gdp.py:631-651, 727-747).
            value, key, query = NemotronShortcutGDPMixer._split_heads(mixer, mixed_vkq, l2norm_qk=False)
            first = state_indices.contiguous()

            def kernel():
                cake_gated_delta_product_mtp(
                    q=query.reshape(batch_size, width, num_groups, head_k_dim),
                    k=key.reshape(batch_size, width, n, num_groups, head_k_dim),
                    v=value.reshape(batch_size, width, n, heads, head_v_dim),
                    initial_state=ssm_state,
                    initial_state_indices=first,
                    A_log=mixer.A_log,
                    a=a.reshape(batch_size, width, heads),
                    dt_bias=mixer.dt_bias,
                    b=b.reshape(batch_size, width, n, heads),
                    ssm_state_indices=slots,
                    disable_state_update=False,
                    use_qk_l2norm=True,
                    output=core_out.view(batch_size, width, heads, head_v_dim),
                )

    # Generation and verify replay one CUDA graph, as a pure-decode step replays the whole op in a FULL graph
    # (GDNAttentionMetadataBuilder supports UNIFORM_BATCH); prefill runs eagerly (module docstring).
    context = phase == "context"
    with benchmark_with_power(device, kernel, repeat_n=10 if context else 1, use_cuda_graph=not context) as results:
        pass
    log_perf(
        item_list=[
            {
                "phase": phase,
                "batch_size": batch_size,
                "seq_len": seq_len,
                "verify_width": verify_width,
                "write_intermediate_state": write_intermediate_state,
                "d_model": d_model,
                "d_conv": d_conv,
                "num_heads": num_heads,
                "num_groups": num_groups,
                "head_v_dim": head_v_dim,
                "head_k_dim": head_k_dim,
                "num_householder": num_householder,
                "model_name": model_name,
                "latency": results["latency_ms"],
            }
        ],
        framework="vLLM",
        version=vllm_version,
        device_name=torch.cuda.get_device_name(device),
        op_name="gdp",
        kernel_source=kernel_source,
        perf_filename=perf_filename,
        power_stats=results["power_stats"],
    )
