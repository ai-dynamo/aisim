# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time one vLLM MoE lane with the collector's run_moe_torch (collector/vllm/collect_moe.py).

Evidence helper, not part of the collector. It adds two switches the collector
does not expose and changes nothing else (weights, routing, timing, labels):

  MOE_BACKEND=marlin  sets VllmConfig.kernel_config.moe_backend, the knob behind
                      `vllm serve --moe-backend` in vLLM 0.32.0.
  QUANT=mxfp8         builds ModelOptMxFp8Config (the class vLLM loads for a
                      `quant_method: mxfp8` checkpoint) where the collector
                      builds Fp8Config. Rows keep the case label fp8_block.

  AISIM_PY=python/aisim CASES='[["w4a16_mxfp4", 2880, 2880, 4, 128, 2, 1,
      "openai/gpt-oss-120b", "power_law", 1.01]]' MOE_BACKEND=marlin OUT=moe.csv python collect_lane.py

Each CASES entry is (moe_type, hidden, inter, topk, experts, moe_tp, moe_ep,
model, distribution, alpha) and must exist in the collector's own plan.
"""

import json
import os
import sys

sys.path.insert(0, os.environ["AISIM_PY"])
import vllm.config as vllm_config

backend = os.environ.get("MOE_BACKEND")
if backend:
    _init = vllm_config.VllmConfig.__init__

    def _with_moe_backend(self, *args, **kwargs):
        _init(self, *args, **kwargs)
        self.kernel_config.moe_backend = backend

    vllm_config.VllmConfig.__init__ = _with_moe_backend

if os.environ.get("QUANT") == "mxfp8":
    import vllm.model_executor.layers.quantization.fp8 as fp8
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config

    fp8.Fp8Config = lambda **_: ModelOptMxFp8Config(
        is_checkpoint_mxfp8_serialized=True, kv_cache_quant_algo=None, exclude_modules=[]
    )

from collector.helper import get_sm_version
from collector.op_plans import plan_cases
from collector.vllm.collect_moe import run_moe_torch


def main():
    plan = plan_cases("moe", "vllm", get_sm_version())
    for moe_type, *shape, distribution, alpha in json.loads(os.environ["CASES"]):
        hits = [
            case
            for case in plan
            if tuple(case[2:9]) == tuple(shape) and case[9] == distribution and float(case[10]) == float(alpha)
        ]
        if not hits:
            raise SystemExit(f"case not in the collector plan: {shape} {distribution} {alpha}")
        case = [moe_type, *hits[0][1:]]
        print("RUN", case, flush=True)
        run_moe_torch(*case, perf_filename=os.environ["OUT"])


if __name__ == "__main__":
    main()
