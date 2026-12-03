# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AISim's priced mHC (hyper-connection, `generation_*_hc_*`) ops of one MTP verify forward (nextn 3, HYBRID) per cell
and batch, in us. The checkpoints are the synthetic configs of test_qwen38_flash.py (published geometry; NVFP4 on
Blackwell, FP8 on H200), written to a temporary directory.
Usage, from the AISim checkout root in its environment:
  python benchmarks/evidence/qwen38-mtp-graph/mhc-offsets/aisim_hc.py > benchmarks/evidence/qwen38-mtp-graph/mhc-offsets/aisim_hc.txt"""
import importlib.util
import json
import os
import tempfile
from pathlib import Path

from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("tq", ROOT / "python/aisim/tests/unit/sdk/models/test_qwen38_flash.py")
tq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tq)
CKPT = tempfile.mkdtemp()


def checkpoint(name, quant):
    path = os.path.join(CKPT, name)
    os.makedirs(path, exist_ok=True)
    config = {"architectures": ["Qwen4ExpForConditionalGeneration"], "model_type": "qwen4_exp",
              "text_config": tq._text_config(), "vision_config": tq.VISION, "quantization_config": quant}
    Path(path, "config.json").write_text(json.dumps(config))
    return path


# (system, tp, ep, checkpoint quantization, verify batches with serving captures)
CELLS = [("b200_sxm", 1, 1, tq.NVFP4_NVIDIA_QUANT, [3, 4, 6, 7, 8, 9]), ("b200_sxm", 2, 1, tq.NVFP4_NVIDIA_QUANT, [2, 3, 4]),
         ("gb300", 1, 1, tq.NVFP4_NVIDIA_QUANT, [2]), ("b300_sxm", 1, 1, tq.NVFP4_NVIDIA_QUANT, [9, 10, 11, 12]),
         ("b300_sxm", 4, 4, tq.NVFP4_NVIDIA_QUANT, [1]), ("h200_sxm", 2, 2, tq.FP8_QUANT, [7, 8, 9, 10, 11, 14]),
         ("h200_sxm", 4, 4, tq.FP8_QUANT, [7, 8, 9, 10])]
for system, tp, ep, quant, batches in CELLS:
    cfg = ForwardPassPerfModelConfig(model=checkpoint(f"{system}-{tp}", quant), system=system, backend="sglang",
                                     backend_version="0.5.23", worker_type="aggregated", tp=tp, moe_tp_size=tp // ep,
                                     moe_ep_size=ep, nextn=3, database_mode="HYBRID", estimation_mode="op_level",
                                     fallback_policy="deny")
    est = RustForwardPassPerfModel.best_available(cfg)
    try:
        for b in batches:
            step = {"version": 1, "scheduled_requests": {"num_prefill_requests": 0, "sum_prefill_tokens": 0,
                    "var_prefill_length": 0.0, "num_decode_requests": 4 * b, "sum_decode_kv_tokens": 4 * b * 4096,
                    "var_decode_kv_tokens": 0.0}}
            d = est.estimate_forward_pass_detailed([step])
            ops = d["ranks"][d["max_rank"]]["operations"]
            hc = {o["name"]: o["latency_ms"] * 1e3 for o in ops if "_hc_" in o["name"] and o["name"].startswith("generation_")}
            parts = ", ".join(f"{k.removeprefix('generation_')} {v:.1f}" for k, v in hc.items())
            print(f"{system} tp{tp} verify|{b} hc_total {sum(hc.values()):.1f} | {parts}")
    finally:
        est.close()
