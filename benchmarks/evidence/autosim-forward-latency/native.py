# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel


def build(mode, systems, identity):
    config = ForwardPassPerfModelConfig(
        model=identity["model_path"],
        system=identity["system"],
        backend=identity["backend"],
        backend_version=identity["backend_version"],
        worker_type="aggregated",
        tp=identity["tp"],
        pp=identity["pp"],
        attention_dp=identity["dp"],
        moe_tp_size=identity["moe_tp"],
        moe_ep_size=identity["moe_ep"],
        gemm_quant_mode=identity["gemm_quant_mode"],
        moe_quant_mode=identity["moe_quant_mode"],
        fmha_quant_mode=identity["fmha_quant_mode"],
        kvcache_quant_mode=identity["kv_cache_dtype"],
        comm_quant_mode=identity["comm_quant_mode"],
        enable_shared_layer=False,
        estimation_mode="fpm_interpolation" if mode == "FPM" else "op_level",
        database_mode="HYBRID" if mode == "Hybrid" else "SILICON",
        estimator_config={"correction": {"enabled": False}},
        systems_paths=(str(Path(systems).resolve()),),
        fallback_policy="deny",
    )
    return RustForwardPassPerfModel.best_available(config)


def predict(model, row):
    batch, query, kv = (
        row[k] for k in ("batch_size", "total_prefill_tokens", "total_kv_read_tokens")
    )
    scheduled = (
        {
            "num_prefill_requests": batch,
            "sum_prefill_tokens": query,
            "sum_prefill_kv_tokens": kv,
        }
        if query
        else {"num_decode_requests": batch, "sum_decode_kv_tokens": kv}
    )
    return model.estimate_forward_pass_time_ms(
        [{"version": 1, "scheduled_requests": scheduled}]
    )
