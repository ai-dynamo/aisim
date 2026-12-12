# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Log the Triton fused-MoE config that SGLang v0.5.23 selects (opt in with MOE_DIAG_OUT=<dir>).

``try_get_optimal_moe_config`` (sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config) decides the Triton
BLOCK_SIZE_M/N/K, GROUP_SIZE_M, num_warps and num_stages of every fused_moe_kernel launch from a tuned JSON
(``get_config_file_name``) or ``get_default_config``. This post-import hook wraps it, in every interpreter that has this
directory on PYTHONPATH (the spawned scheduler included), and appends one JSON line per distinct call signature to
``$MOE_DIAG_OUT/triton_config_<MOE_DIAG_LABEL>_<pid>.jsonl``: M, the weight shapes, dtype, block shape, the returned
config(s), whether a tuned file existed and its name. It changes nothing SGLang selects; any failure leaves SGLang stock.
"""

import importlib.abc
import importlib.util
import json
import os
import sys

_TARGET = "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config"


def _patch(module):
    out = os.environ["MOE_DIAG_OUT"]
    label = os.environ.get("MOE_DIAG_LABEL", "run")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"triton_config_{label}_{os.getpid()}.jsonl")
    seen = set()
    original = module.try_get_optimal_moe_config

    def wrapped(w1_shape, w2_shape, top_k, dtype, M, *args, **kwargs):
        result = original(w1_shape, w2_shape, top_k, dtype, M, *args, **kwargs)
        try:
            block_shape = kwargs.get("block_shape", args[1] if len(args) > 1 else None)
            per_channel = kwargs.get("per_channel_quant", args[2] if len(args) > 2 else False)
            down = kwargs.get("return_down_config", args[3] if len(args) > 3 else False)
            key = (int(M), tuple(w1_shape), tuple(w2_shape), top_k, str(dtype), str(block_shape), bool(down))
            if key in seen:
                return result
            seen.add(key)
            E, _, N = w2_shape
            block_n = block_shape[0] if block_shape else 0
            block_k = block_shape[1] if block_shape else 0
            tuned = module.get_moe_configs(E, N, dtype, block_n, block_k, per_channel_quant=per_channel, down_moe=False)
            record = {
                "M": int(M), "w1_shape": list(w1_shape), "w2_shape": list(w2_shape), "top_k": top_k, "dtype": str(dtype),
                "block_shape": block_shape, "per_channel_quant": bool(per_channel), "return_down_config": bool(down),
                "tuned_file_found": bool(tuned),
                "tuned_file_name": module.get_config_file_name(E, N, dtype, block_shape, per_channel, False),
                "tuned_down_file_name": module.get_config_file_name(E, N, dtype, block_shape, per_channel, True),
                "config": result[0] if isinstance(result, tuple) else result,
                "down_config": result[1][0] if isinstance(result, tuple) else None,
                "pid": os.getpid(),
            }
            with open(path, "a") as stream:
                stream.write(json.dumps(record, default=str) + "\n")
        except Exception as exc:  # stock SGLang beats a broken hook
            print(f"moe_diag hook: logging failed: {exc!r}", file=sys.stderr, flush=True)
        return result

    module.try_get_optimal_moe_config = wrapped
    print(f"moe_diag hook: try_get_optimal_moe_config logged to {path} (pid {os.getpid()})", file=sys.stderr, flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    busy = False

    def find_spec(self, name, path, target=None):
        if name != _TARGET or self.busy:
            return None
        self.busy = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy = False
        if spec is None or spec.loader is None:
            return None
        original = spec.loader.exec_module

        def exec_module(module):
            original(module)
            try:
                _patch(module)
            except Exception as exc:
                print(f"moe_diag hook: patch failed: {exc!r}", file=sys.stderr, flush=True)

        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("MOE_DIAG_OUT"):
    sys.meta_path.insert(0, _Finder())
