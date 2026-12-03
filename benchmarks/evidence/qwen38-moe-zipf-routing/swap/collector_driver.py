# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the SGLang MoE collector case of the H200 TP2/EP2 FP8-block verify diagnostic, unchanged.

Usage (inside the SGLang v0.5.23 image, PYTHONPATH holds <aisim>/python/aisim and swap/hooks; step_swap.sh runs it):
  collector_driver.py run  --out DIR [--tokens 28,32,36]            # the collector case as planned, NVTX range per point
  collector_driver.py swap --out DIR --draws draws.json [--tokens 32] # the same case, router input replaced by recorded draws

The case is picked from the collector's own plan (``get_moe_test_cases``): fp8_block, hidden 2560, inter 640, topk 10,
512 experts, moe_tp 1, moe_ep 2, power_law alpha 1.2. Only the token list is replaced. Nothing of the collector is patched
except (a) an NVTX range around each timed point and (b) in ``swap`` the router-logit generator, which returns the
recorded routing in the collector's own one-hot/softmax form. Latencies are the collector's persisted rows.
"""

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def pick_case(cm):
    for case in cm.get_moe_test_cases():
        c = list(case)
        if (c[0], c[2], c[3], c[4], c[5], c[6], c[7], c[9], c[10]) == ("fp8_block", 2560, 640, 10, 512, 1, 2, "power_law", 1.2):
            return c
    raise SystemExit("no fp8_block 2560/640 top-10/512 moe_tp 1 moe_ep 2 power_law 1.2 case in the collector plan")


def draws_to_logits(draws, device):
    """Collector form: softmax of the bf16 one-hot sum of each token's chosen experts."""
    out = []
    for draw in draws:
        ids = torch.tensor(draw, dtype=torch.int64)
        expert_map = F.one_hot(ids, num_classes=512).sum(1)
        out.append(F.softmax(expert_map.bfloat16(), dim=1).to(device=device, dtype=torch.float32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("run", "swap"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tokens", default="28,32,36")
    ap.add_argument("--draws", type=Path)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # import after the hook dir is on PYTHONPATH: the config module is patched when SGLang first imports it
    import collector.sglang.collect_moe as cm
    from collector.registry_types import PerfFile  # noqa: F401  (imported for the collector's own file naming)

    case = pick_case(cm)
    tokens = [int(t) for t in args.tokens.split(",")]
    case[1] = tokens
    meta = {"case": [str(x) for x in case], "tokens": tokens, "mode": args.mode, "label": args.label,
            "device": torch.cuda.get_device_name(0), "torch": torch.__version__}
    perf = args.out / f"moe_perf_{args.mode}{args.label}.txt"

    sequence = iter(tokens)
    real_bench = cm.benchmark_with_power

    @contextlib.contextmanager
    def ranged(**kwargs):
        n = next(sequence)
        torch.cuda.nvtx.range_push(f"moe_point_{n}")
        try:
            with real_bench(**kwargs) as results:
                yield results
        finally:
            torch.cuda.nvtx.range_pop()

    cm.benchmark_with_power = ranged

    # Log the routing of every draw the collector uses (the experts its router kernel ranks first), so a launch of the trace can
    # be tied to its draw. Called outside the timed region; the real function runs unchanged.
    logged = []
    generator = cm.power_law_logits_v3

    def logging_generator(*a, **k):
        out = generator(*a, **k)
        logged.append({"num_tokens": int(out.shape[0]), "ids": out.float().topk(int(a[2]), dim=1).indices.tolist()})
        return out

    cm.power_law_logits_v3 = logging_generator

    if args.mode == "swap":
        draws = json.loads(args.draws.read_text())
        logits = draws_to_logits(draws, "cuda:0")
        real_logits = generator
        used = []

        def recorded(num_tokens, num_experts, topk, ep, alpha, *a, **k):
            if num_tokens != len(draws[0]):
                return real_logits(num_tokens, num_experts, topk, ep, alpha, *a, **k)
            index = len(used) % len(logits)
            used.append(index)
            out = logits[index].cpu()
            logged.append({"num_tokens": int(out.shape[0]), "draw_index": index, "ids": draws[index]})
            return out

        cm.power_law_logits_v3 = recorded
        meta["draws"] = len(draws)

    cm.run_moe_torch(*case, perf_filename=str(perf))
    (args.out / f"draws_used_{args.mode}{args.label}.json").write_text(json.dumps(logged))
    meta["perf_file"] = perf.name
    (args.out / f"driver_{args.mode}{args.label}.json").write_text(json.dumps(meta, indent=1))
    print("driver done", json.dumps(meta)[:300], file=sys.stderr)


if __name__ == "__main__":
    main()
