#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ride-along measurement (not collector code): split one SGLang MoE row into TopK + routing and fused_moe.

Runs the collector's own run_moe_torch (collector fef9c9b4, unchanged) on the fp8_block tp1/ep2 zipf_1.04 Qwen3.8 case, with
collect_moe.benchmark_with_power wrapped. For every token point the wrapper lets the collector time the row as usual, then times on
the same built layer, with the same graph protocol (benchmark_with_power, 1 warm-up, 1 run, 5 router draws, per-layer = latency / 5):
  total       the row's own kernel (TopK then FusedMoE per draw)           [measured again, REPS times]
  topk_only   TopK + routing of the 5 draws                                  [REPS times]
  fused_only  FusedMoE forward of the 5 precomputed TopK outputs             [REPS times]
and records the distinct experts each draw routes to the local EP rank (ids < num_experts / ep). At --profile-tokens it also
sums per-kernel GPU time (torch.profiler, eager) of the three paths.
Env: OUT (output dir), CODE (python/aisim of the collector tree), TOKENS (optional comma list to restrict timed points),
     PROFILE_TOKENS (default 32), REPS (default 3).
"""
import contextlib
import json
import os
import statistics
import sys
import traceback
from pathlib import Path

OUT = Path(os.environ["OUT"])
OUT.mkdir(parents=True, exist_ok=True)
REPS = int(os.environ.get("REPS", "3"))
PROFILE_TOKENS = {int(x) for x in os.environ.get("PROFILE_TOKENS", "32").split(",") if x}
ONLY_TOKENS = {int(x) for x in os.environ.get("TOKENS", "").split(",") if x}

CODE = os.environ["CODE"]   # python/aisim of the collector tree; collect.py runs with the collector dir first on sys.path
for _p in (f"{CODE}/collector", CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
from collector.collect import _collector_model_path  # noqa: E402
from collector.sglang import collect_moe  # noqa: E402

MODEL = "Qwen/Qwen3.8-Flash-Next-FP8"
FRAGMENT = "512, 1, 2, 'Qwen/Qwen3.8-Flash-Next-FP8', 'zipf', 1.04"
orig = collect_moe.benchmark_with_power
RECORDS: list[dict] = []
state = {"point": 0}


def parts(kernel_func):
    fv = dict(zip(kernel_func.__code__.co_freevars, [c.cell_contents for c in kernel_func.__closure__]))
    hidden, logits = kernel_func.__defaults__
    return fv["moe_layer"], fv["topk_layer"], hidden, logits


def kernel_table(fn, iters=3, top=14):
    """Per-layer GPU time by kernel name (us), summed over `iters` eager calls of fn (5 draws each)."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    rows = []
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0.0)
        if t and e.count:
            rows.append((t, e.count, e.key))
    total = sum(t for t, _, _ in rows)
    rows.sort(reverse=True)
    n_draws = None
    return {
        "sum_kernel_us_per_layer": total / iters,
        "top": [{"us_per_call_set": round(t / iters, 3), "count_per_call_set": c / iters, "kernel": k[:110]} for t, c, k in rows[:top]],
    }


def measure_split(kw, results):
    kernel_func = kw["kernel_func"]
    moe_layer, topk_layer, hidden, logits = parts(kernel_func)
    n = len(logits)
    tokens = hidden.shape[0]
    point = state["point"]
    state["point"] += 1
    rec = {"point": point, "num_tokens": tokens, "draws": n, "row_total_us": results["latency_ms"] / n * 1e3,
           "used_cuda_graph": results.get("used_cuda_graph")}
    if ONLY_TOKENS and tokens not in ONLY_TOKENS:
        RECORDS.append(rec)
        return

    def bench(fn):
        k = dict(kw)
        k["kernel_func"] = fn
        k["min_warmup_seconds"] = 0.0
        with orig(**k) as r:
            return r["latency_ms"] / n * 1e3

    # TopK outputs for the fused-only path, built eagerly once; ids are compared after to prove FusedMoE leaves them alone
    outs = [topk_layer(hidden, rl) for rl in logits]
    torch.cuda.synchronize()
    ids0 = [getattr(o, "topk_ids", o[1]).clone() for o in outs]
    local_experts = moe_layer.num_experts if hasattr(moe_layer, "num_experts") else None

    def f_topk():
        for rl in logits:
            topk_layer(hidden, rl)

    def f_fused():
        for o in outs:
            moe_layer(hidden, o)

    rec["total_again_us"] = [bench(kernel_func) for _ in range(REPS)]
    rec["topk_only_us"] = [bench(f_topk) for _ in range(REPS)]
    rec["fused_only_us"] = [bench(f_fused) for _ in range(REPS)]
    rec["ids_unchanged_after_fused"] = all(bool((getattr(o, "topk_ids", o[1]) == i0).all()) for o, i0 in zip(outs, ids0))
    # distinct experts per draw on the local EP rank (rank 0 holds ids < num_experts / ep after the collector's busiest-rank swap)
    num_experts = int(moe_layer.num_experts) if hasattr(moe_layer, "num_experts") else 512
    ep = 2
    per_rank = (num_experts) // ep
    d_local, d_other, slots_local = [], [], []
    for i0 in ids0:
        flat = i0.flatten()
        loc = flat[(flat >= 0) & (flat < per_rank)]
        oth = flat[flat >= per_rank]
        d_local.append(int(torch.unique(loc).numel()))
        d_other.append(int(torch.unique(oth).numel()))
        slots_local.append(int(loc.numel()))
    rec["distinct_local_per_draw"] = d_local
    rec["distinct_other_rank_per_draw"] = d_other
    rec["slots_local_per_draw"] = slots_local
    rec["moe_layer_num_experts_attr"] = local_experts
    med = statistics.median
    rec["median_us"] = {"total": med(rec["total_again_us"]), "topk_only": med(rec["topk_only_us"]), "fused_only": med(rec["fused_only_us"])}
    rec["median_us"]["topk_plus_fused"] = rec["median_us"]["topk_only"] + rec["median_us"]["fused_only"]
    if tokens in PROFILE_TOKENS:
        rec["kernels_total"] = kernel_table(kernel_func)
        rec["kernels_topk_only"] = kernel_table(f_topk)
        rec["kernels_fused_only"] = kernel_table(f_fused)
    RECORDS.append(rec)
    print("SPLIT", json.dumps({k: rec[k] for k in ("num_tokens", "row_total_us", "median_us", "distinct_local_per_draw")}), flush=True)


@contextlib.contextmanager
def wrapped(**kw):
    with orig(**kw) as results:
        yield results
    try:
        measure_split(kw, results)
    except Exception:  # the collector's own measurement stands; the split of this point is lost
        traceback.print_exc()
        RECORDS.append({"point": state["point"], "error": traceback.format_exc()[-1500:]})
        state["point"] += 1


collect_moe.benchmark_with_power = wrapped

with _collector_model_path(MODEL):
    cases = collect_moe.get_moe_test_cases()
case = [c for c in cases if FRAGMENT in str(c)]
assert len(case) == 1, f"expected 1 zipf case, found {len(case)}"
print("case", str(case[0])[:200], flush=True)
rc = collect_moe.run_moe_torch(*case[0], perf_filename=str(OUT / "moe_perf.txt"))
json.dump({"case": str(case[0]), "reps": REPS, "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "records": RECORDS},
          open(OUT / "split.json", "w"), indent=1)
print("done rc", rc, "records", len(RECORDS), flush=True)
