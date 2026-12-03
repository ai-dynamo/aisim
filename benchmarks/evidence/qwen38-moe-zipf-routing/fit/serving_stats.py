# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-token-count routing statistics of the serving window (expert-distribution recorder, rank 0 = global counts)."""
import json
import numpy as np

counts = np.load("counts.npy", mmap_mode="r")            # [records, 48, 512] int16
tot = counts.sum(2)
active = (tot > 0).sum(1)
T = tot.max(1) // 10
rows = {}
for t in range(4, 68, 4):
    idx = np.where((active >= 40) & (T == t))[0]
    if len(idx) == 0:
        continue
    c = np.asarray(counts[idx]).reshape(-1, 512).astype(np.int32)     # [(forward, layer), 512]
    layer = np.tile(np.arange(48), len(idx))
    ok = c.sum(1) == 10 * t
    c, layer = c[ok], layer[ok]
    local2, rank1 = c[:, :256], c[:, 256:]
    local4 = c[:, :128]
    # layer decomposition of the distinct count: mean per layer, then sd between layers and within a layer
    d2 = (local2 > 0).sum(1)
    per_layer = np.array([d2[layer == l].mean() for l in range(48)])
    within = np.mean([d2[layer == l].std() for l in range(48)])
    rows[t] = {
        "forwards": int(len(idx)), "samples": int(len(c)),
        "distinct_all": float((c > 0).sum(1).mean()),
        "distinct_rank0_ep2": float(d2.mean()), "sd": float(d2.std()),
        "distinct_rank1_ep2": float((rank1 > 0).sum(1).mean()),
        "distinct_rank0_ep4": float((local4 > 0).sum(1).mean()),
        "pairs_share_rank0_ep2": float(local2.sum(1).mean() / (10 * t)),
        "pairs_share_rank0_ep4": float(local4.sum(1).mean() / (10 * t)),
        "max_per_expert": float(c.max(1).mean()), "max_per_expert_rank0": float(local2.max(1).mean()),
        "layer_mean_min": float(per_layer.min()), "layer_mean_max": float(per_layer.max()), "layer_sd_between": float(per_layer.std()), "within_layer_sd": float(within),
    }
json.dump(rows, open("serving_stats.json", "w"), indent=1)
print("T  bs fwd  samples  d_all  d_ep2r0  d_ep2r1  d_ep4r0  share2  share4  max  maxr0 | layer-mean range, sd between, sd within")
for t, r in rows.items():
    print(f"{t:2d} {t//4:2d} {r['forwards']:5d} {r['samples']:6d} {r['distinct_all']:6.1f} {r['distinct_rank0_ep2']:6.1f} {r['distinct_rank1_ep2']:6.1f} {r['distinct_rank0_ep4']:6.1f} {r['pairs_share_rank0_ep2']:.3f} {r['pairs_share_rank0_ep4']:.3f} {r['max_per_expert']:5.2f} {r['max_per_expert_rank0']:5.2f} | {r['layer_mean_min']:.1f}-{r['layer_mean_max']:.1f} {r['layer_sd_between']:.1f} {r['within_layer_sd']:.1f}")
