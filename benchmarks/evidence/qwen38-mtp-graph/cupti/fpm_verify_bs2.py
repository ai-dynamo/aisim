# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tracer-free target-verify time of GB300 TP1 (point 447622) at batch 2, from its published FPM step capture.

For each concurrency tier of the seed-42 step capture, takes the decode-only steps with exactly 2 requests that
report a ``target_verify`` device time (``scheduled_requests.device_time_s_by_category``) and prints their count,
median and nearest-rank quartiles (sorted[n // 4], sorted[3n // 4]) in us, with the median mean context per request.
The CUPTI (job 2513385) and nsys (capture 2484192) verify windows at batch 2 are read from the committed medians
``gb300-tp1-2513385/verify.json`` and ``../verify/447622.json`` for comparison.

Usage: fpm_verify_bs2.py SEED42_DIR
  SEED42_DIR  step-capture/seed42 of
              data/fpm/nvidia--Qwen3.8-Flash-Next-NVFP4/gb300/sglang/0.5.23/native-tp1-mtp3-c8 in the Hugging Face
              dataset ai-dynamo/aisim-data at revision 2315f83569123b038bdefae5450ddc977c74d822 (holds
              c1/profiling.jsonl.gz and c8/profiling.jsonl.gz, concurrency 1 and 8). The shards are not copied into this
              repository; the output records their sha256.
"""

import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify_bs2(path):
    times, contexts = [], []
    with gzip.open(path, "rt") as stream:
        for line in stream:
            s = json.loads(line)["fpm"]["scheduled_requests"]
            if s["num_prefill_requests"] or s["num_decode_requests"] != 2:
                continue
            by_category = s.get("device_time_s_by_category") or {}
            if "target_verify" in by_category:
                times.append(by_category["target_verify"] * 1e6)
                contexts.append(sum(s["past_kv_lengths"]) / 2)
    return times, contexts


def main():
    root = Path(sys.argv[1])
    shards = sorted(root.glob("c*/profiling.jsonl.gz"))
    if not shards:
        sys.exit(f"no c*/profiling.jsonl.gz under {root}")
    print("| Tier | Shard sha256 | Bytes | Passes | Median, us | p25, us | p75, us | Median context per request |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for shard in shards:
        digest = hashlib.sha256(shard.read_bytes()).hexdigest()
        times, contexts = verify_bs2(shard)
        q = sorted(times)
        print(
            f"| {shard.parent.name} | `{digest}` | {shard.stat().st_size} | {len(q)} | {statistics.median(q):.1f} | "
            f"{q[len(q) // 4]:.1f} | {q[3 * len(q) // 4]:.1f} | {statistics.median(contexts):.0f} |"
        )
    cupti = json.loads((HERE / "gb300-tp1-2513385" / "verify.json").read_text())["verify|2"]["window"]
    nsys = json.loads((HERE.parent / "verify" / "447622.json").read_text())["verify|2"]["window"]
    print()
    print(f"CUPTI verify window at batch 2 (job 2513385): {cupti:.1f} us")
    print(f"nsys verify window at batch 2 (capture 2484192): {nsys:.1f} us")


if __name__ == "__main__":
    main()
