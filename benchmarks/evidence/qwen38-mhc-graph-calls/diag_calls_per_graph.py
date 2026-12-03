# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Diagnose the TPOT 5 mHC large-token rise: calls per captured graph, or sustained load?

Collector dac9aa5d8 captured 32 calls per CUDA graph in place of 1 (since reverted). Its
rows above 4096 tokens moved: mix and mix_prenormed +6 to +22 %, combine -3 to +9 %.
This script times the same Qwen3.8 GatedResidual calls the collector times, through
helper.benchmark_with_power, under five conditions:

  A   1 call per graph,  20 replays   (the old rows' method)
  B   1 call per graph, 640 replays   (old graph, the new method's number of calls and load time)
  C  32 calls per graph, 20 replays   (the new rows' method)
  A2  A again, right after C          (order effect)
  C2  C again after 3 s idle

If B ~ C > A, the rise comes from sustained load (clocks settle below boost), not from the
graph holding 32 calls. If B ~ A < C, it comes from the graph structure (for example, per-call
buffers). Peak allocated memory per condition tests the distinct-buffer idea directly.

Run it in the pinned SGLang v0.5.23 image, from python/aisim of a checkout of this repository:
  python3 ../../benchmarks/evidence/qwen38-mhc-graph-calls/diag_calls_per_graph.py \
      --model Qwen/Qwen3.8-Flash-Next-FP8 --out <file.json>
One GPU; about a minute of GPU time.
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "collector"))

from collector.sglang.collect_mhc_module import _qwen4exp_hyper_connections, _qwen4exp_kernel

from helper import benchmark_with_power

CONDITIONS = (("A", 1, 20), ("C", 32, 20), ("B", 1, 640), ("A2", 1, 20), ("C2", 32, 20))


def nvml_handle():
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml, pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
    except Exception:
        return None, None


def clocks(nvml, handle):
    if nvml is None:
        return None
    try:
        return {
            "sm_mhz": nvml.nvmlDeviceGetClockInfo(handle, nvml.NVML_CLOCK_SM),
            "power_w": nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0,
            "temp_c": nvml.nvmlDeviceGetTemperature(handle, nvml.NVML_TEMPERATURE_GPU),
        }
    except Exception:
        return None


def measure(kernel, repeat_n, num_runs, nvml, handle):
    def timed():
        with torch.no_grad():
            return kernel()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    before = clocks(nvml, handle)
    start = time.perf_counter()
    with benchmark_with_power(
        device=torch.device("cuda:0"),
        kernel_func=timed,
        num_warmups=5,
        num_runs=num_runs,
        repeat_n=repeat_n,
        allow_graph_fail=False,
        use_cuda_graph=True,
        measure_power=False,
    ) as result:
        after = clocks(nvml, handle)
    torch.cuda.synchronize()
    return {
        "latency_us": result["latency_ms"] * 1000.0,
        "runs": result["num_runs_executed"],
        "used_cuda_graph": result["used_cuda_graph"],
        "wall_s": time.perf_counter() - start,
        "peak_extra_gib": (torch.cuda.max_memory_allocated() - base) / 2**30,
        "before": before,
        "after": after,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen3.8-Flash-Next-FP8")
    parser.add_argument("--tokens", default="8192,65536")
    parser.add_argument("--ops", default="mix_prenormed,mix,combine")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    device = "cuda:0"
    torch.cuda.set_device(device)
    nvml, handle = nvml_handle()
    attn, ffn = _qwen4exp_hyper_connections(args.model, device)
    hc_count, hidden = int(attn.hc_count), int(attn.hidden_size)
    rows = []
    for tokens in (int(t) for t in args.tokens.split(",")):
        hyper_input = torch.randn(tokens, hc_count * hidden, dtype=torch.bfloat16, device=device)
        block_output = torch.randn(tokens, hidden, dtype=torch.bfloat16, device=device)
        for op in args.ops.split(","):
            kernel = _qwen4exp_kernel(attn, ffn, op, hyper_input, block_output)
            for label, repeat_n, num_runs in CONDITIONS:
                if label == "C2":
                    time.sleep(3.0)
                row = {"op": op, "tokens": tokens, "condition": label, "repeat_n": repeat_n}
                row.update(measure(kernel, repeat_n, num_runs, nvml, handle))
                rows.append(row)
                print(
                    f"{op:14s} T={tokens:6d} {label:2s} repeat_n={repeat_n:2d} runs={row['runs']:4d} "
                    f"{row['latency_us']:9.1f} us/call wall={row['wall_s']:.2f}s "
                    f"peak+={row['peak_extra_gib']:.2f}GiB clocks {row['before']} -> {row['after']}",
                    flush=True,
                )
            torch.cuda.empty_cache()
        del hyper_input, block_output
        torch.cuda.empty_cache()
    meta = {
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "model": args.model,
        "conditions": CONDITIONS,
    }
    with open(args.out, "w") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
