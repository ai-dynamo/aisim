# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Price the Qwen3.8 GDN input projections around SGLang's fused-GEMM switch (B200 TP2, CPU only).

Queries the operation-level estimator for a one-request prefill of 1023-1026 tokens and reports
``context_gdn_in_proj_gemm``, the ``TokenSwitch`` that prices one merged BF16 GEMM up to 1024 tokens and the
two separate GEMMs above. A second estimator of the same deployment, built with the switch turned off,
prices the two separate GEMMs (``context_gdn_in_proj_gemm`` + ``context_gdn_in_proj_ba_gemm``) at every
count, which is what SGLang's switch implies the merged GEMM costs at 1024 tokens. Latencies are per
forward (all GDN layers). Nothing in the code is changed: the switch is turned off only inside this
process.

The deployment is the B200 TP2 seed-7 scoring cell (point 447676): SGLang 0.5.23, TP2, MoE TP2, MTP
nextn 3, BF16 KV cache, FlashInfer prefill. The op data is the build's pinned revision
(``aisim_core/data/op_latency_pin.json``).

Usage: switch_step.py MODEL
  MODEL  checkpoint directory holding config.json (and hf_quant_config.json) of
         RadixArk/Qwen3.8-Flash-Next-NVFP4 at 7b719225242aacd3dbd3f9407468c2ee9a9d2594, with
         text_config.mamba_ssm_dtype set to bfloat16 as served. Only its config files are read.
Run with the Python of the AISim build's virtual environment.
"""

import hashlib
import json
import os
import subprocess
import sys
from importlib import resources
from pathlib import Path

os.environ.setdefault("AIC_ALLOW_UNLISTED_VERSIONS", "1")

import aisim_core
from aisim_core.sdk.models.qwen38_flash import Qwen38FlashModel
from aisim_core.sdk.rust_engine_step import RustForwardPassPerfModel

TOKENS = (1023, 1024, 1025, 1026)
FUSED, BA = "context_gdn_in_proj_gemm", "context_gdn_in_proj_ba_gemm"


def timing(model):
    return {
        "model": str(model),
        "system": "b200_sxm",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "worker_type": "aggregated",
        "tp": 2,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp_size": 2,
        "moe_ep_size": 1,
        "kvcache_quant_mode": "bfloat16",
        "nextn": 3,
        "kv_block_size": 64,
        "decoder_replay": False,
        "estimation_mode": "op_level",
        "database_mode": "SILICON",
        "fallback_policy": "deny",
        "estimator_config": {"correction": {"enabled": False}},
        "strict_provenance": False,
        "linear_attention_prefill_backend": "flashinfer",
    }


def prefill(tokens):
    return {
        "version": 1,
        "scheduled_requests": {
            "num_prefill_requests": 1,
            "sum_prefill_tokens": tokens,
            "var_prefill_length": 0.0,
            "sum_prefill_kv_tokens": 0,
            "num_decode_requests": 0,
            "sum_decode_kv_tokens": 0,
            "var_decode_kv_tokens": 0.0,
        },
    }


def price(config):
    """Latency (ms per forward) and source of the GDN input-projection ops at each token count."""
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        out = {}
        for tokens in TOKENS:
            detail = estimator.estimate_forward_pass_detailed([prefill(tokens)])
            ops = detail["ranks"][detail["max_rank"]]["operations"]
            out[tokens] = {o["name"]: (o["latency_ms"], o["source"]) for o in ops if o["name"] in (FUSED, BA)}
        return out
    finally:
        estimator.close()


def build_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(aisim_core.__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    model = Path(sys.argv[1])
    config = timing(model)
    pin = json.loads(resources.files("aisim_core.data").joinpath("op_latency_pin.json").read_text())
    print(f"build {build_commit()}  op data {pin['repo_id']}@{pin['revision']}")
    for name in ("config.json", "hf_quant_config.json"):
        if (model / name).exists():
            print(f"{name} sha256 {hashlib.sha256((model / name).read_bytes()).hexdigest()}")
    print("deployment " + json.dumps({k: v for k, v in config.items() if k != "model"}, sort_keys=True))

    switched = price(config)
    original = Qwen38FlashModel._fuses_gdn_in_proj
    Qwen38FlashModel._fuses_gdn_in_proj = lambda self: False
    try:
        separate = price(config)
    finally:
        Qwen38FlashModel._fuses_gdn_in_proj = original

    print()
    print("| Tokens | Priced op (switch on) | ms per forward | Two GEMMs (switch off): qkvz + ba = sum, ms | Ratio |")
    print("| --- | --- | --- | --- | --- |")
    for tokens in TOKENS:
        assert set(switched[tokens]) == {FUSED}, switched[tokens]
        ms, source = switched[tokens][FUSED]
        qkvz, ba = separate[tokens][FUSED][0], separate[tokens][BA][0]
        branch = "merged GEMM" if tokens <= 1024 else "two GEMMs"
        print(
            f"| {tokens} | {branch} ({source}) | {ms:.4f} | {qkvz:.4f} + {ba:.4f} = {qkvz + ba:.4f} | "
            f"{ms / (qkvz + ba):.3f} |"
        )
    print()
    at, above = switched[1024][FUSED][0], switched[1025][FUSED][0]
    two = sum(v[0] for v in separate[1024].values())
    print(
        f"1024 tokens: {at:.2f} ms (merged GEMM); the two GEMMs would be {two:.2f} ms; "
        f"1025 tokens: {above:.2f} ms (two GEMMs); step up at 1025 {above / at - 1:+.1%}"
    )


if __name__ == "__main__":
    main()
