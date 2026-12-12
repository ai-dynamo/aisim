# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Count serving prefill forwards by request count in the AgentX seed-7 step captures.

Usage: count_request_mix.py [--fetch] [--with-c1-captures] DATA_DIR

Reads the seed-7 profiling FPM shard of each Qwen3.8-Flash-Next SGLang v0.5.23
serving point below from ai-dynamo/aisim-data. DATA_DIR holds one local copy
of the dataset per revision, DATA_DIR/<revision>/<dataset path>; --fetch
downloads the missing shards with huggingface_hub (needs read access to the
dataset). Counts forwards of DP rank 0 that prefill without decode requests,
by their number of prefill requests. --with-c1-captures adds the concurrency-1
captures stored beside two points' own captures, which the scorer also reads.
"""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

REPO = "ai-dynamo/aisim-data"
R2315 = "2315f83569123b038bdefae5450ddc977c74d822"
RD3CB = "d3cb6256c506d660621df2f6eaebf90164c9d2a8"
R2B50 = "2b50e8844f77f88fa94636822d01f76a54909804"
B200 = "data/fpm/RadixArk--Qwen3.8-Flash-Next-NVFP4/b200-sxm/sglang/0.5.23"
B300 = "data/fpm/nvidia--Qwen3.8-Flash-Next-NVFP4/b300-sxm/sglang/0.5.23"
GB300 = "data/fpm/nvidia--Qwen3.8-Flash-Next-NVFP4/gb300/sglang/0.5.23"
H200 = "data/fpm/Qwen--Qwen3.8-Flash-Next-FP8/h200-sxm/sglang/0.5.23"
# (point, serving configuration, concurrency, aisim-data revision): the 18
# held-out points the SGLang step scorer scores; 447135, 447137 and 447623 use
# their recaptured -v0523 configurations, as the scorer does.
POINTS = [
    ("447675", f"{B200}/native-tp1-mtp3-c8", 8, R2315),
    ("447676", f"{B200}/native-tp2-mtp3-c8", 8, R2315),
    ("447135", f"{B300}/native-tp1-mtp3-c1-v0523", 1, R2B50),
    ("447137", f"{B300}/native-tp1-mtp3-c2-v0523", 2, R2B50),
    ("447134", f"{B300}/native-tp1-mtp3-c12", 12, R2315),
    ("447136", f"{B300}/native-tp1-mtp3-c24", 24, R2315),
    ("447140", f"{B300}/native-tp4-ep4-mtp3-c1", 1, R2315),
    ("447141", f"{B300}/native-tp4-ep4-mtp3-c2", 2, R2315),
    ("447622", f"{GB300}/native-tp1-mtp3-c8", 8, R2315),
    ("447618", f"{GB300}/native-tp1-mtp3-c20", 20, R2315),
    ("447623", f"{GB300}/native-tp4-ep4-mtp3-c3-v0523", 3, R2B50),
    ("447793", f"{H200}/native-tp2-ep2-mtp3-c1", 1, R2315),
    ("447794", f"{H200}/native-tp2-ep2-mtp3-c8", 8, R2315),
    ("447790", f"{H200}/native-tp2-ep2-mtp3-c12", 12, RD3CB),
    ("447791", f"{H200}/native-tp2-ep2-mtp3-c14", 14, RD3CB),
    ("447792", f"{H200}/native-tp2-ep2-mtp3-c16", 16, R2315),
    ("447795", f"{H200}/native-tp4-ep4-mtp3-c1", 1, R2315),
    ("447796", f"{H200}/native-tp4-ep4-mtp3-c8", 8, R2315),
]
# Concurrency-1 captures inside the configurations of 447675 and 447622.
C1_CAPTURES = [
    ("447675", f"{B200}/native-tp1-mtp3-c8", 1, R2315),
    ("447622", f"{GB300}/native-tp1-mtp3-c8", 1, R2315),
]


def shard(config: str, concurrency: int) -> str:
    return f"{config}/step-capture/seed7/c{concurrency}/profiling.jsonl.gz"


def count(path: Path) -> tuple[Counter, int]:
    """Prefill-only forwards of DP rank 0 by request count, and mixed forwards."""
    prefill, mixed = Counter(), 0
    with gzip.open(path, "rt") as f:
        for line in f:
            fpm = json.loads(line)["fpm"]
            if fpm["dp_rank"] != 0:
                continue
            s = fpm["scheduled_requests"]
            if s["num_prefill_requests"] == 0:
                continue
            if s["num_decode_requests"] == 0:
                prefill[s["num_prefill_requests"]] += 1
            else:
                mixed += 1
    return prefill, mixed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--fetch", action="store_true", help="download missing shards from the dataset")
    parser.add_argument("--with-c1-captures", action="store_true", help="also count the concurrency-1 captures")
    args = parser.parse_args()
    points = POINTS + (C1_CAPTURES if args.with_c1_captures else [])
    total, total_mixed = Counter(), 0
    for point, config, concurrency, revision in points:
        rel = shard(config, concurrency)
        path = args.data_dir / revision / rel
        if not path.exists() and args.fetch:
            from huggingface_hub import hf_hub_download

            hf_hub_download(REPO, rel, repo_type="dataset", revision=revision, local_dir=args.data_dir / revision)
        prefill, mixed = count(path)
        total += prefill
        total_mixed += mixed
        n = sum(prefill.values())
        mix = " ".join(f"{k}:{v}" for k, v in sorted(prefill.items()))
        print(f"{point} {revision[:8]} {rel.split('/', 3)[3]}: {n} prefill-only forwards ({mix}), {mixed} mixed")
    n = sum(total.values())
    print(f"\nall {len(points)} captures: {n} prefill-only forwards, {total_mixed} mixed")
    for k, v in sorted(total.items()):
        print(f"  {k} request{'s' if k > 1 else ''}: {v} ({100 * v / n:.1f} %)")


if __name__ == "__main__":
    main()
