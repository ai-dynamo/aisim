# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import numpy as np, torch, collections
data = torch.load("expert_0.pt", map_location="cpu", weights_only=False)
recs = data["records"]
n = len(recs)
counts = np.zeros((n, 48, 512), dtype=np.int16)
fid = np.zeros(n, dtype=np.int64)
for i, r in enumerate(recs):
    counts[i] = r["global_physical_count"].numpy().astype(np.int16)
    fid[i] = r["forward_pass_id"]
np.save("counts.npy", counts); np.save("fid.npy", fid)
tot = counts.sum(2)                      # [n, 48] pairs per layer
active = (tot > 0).sum(1)
print("records", n, "active layers histogram", dict(collections.Counter(active.tolist())))
one = np.where(active == 1)[0]
layers = collections.Counter(int(np.argmax(tot[i] > 0)) for i in one)
tokens = collections.Counter(int(tot[i].max()) for i in one)
print("one-layer records: layer index", dict(layers), "pairs per record", dict(sorted(tokens.items())[:12]))
print("fid monotonic", bool(np.all(np.diff(fid) > 0)), "first fids", fid[:5].tolist())
# per token count (target forwards): number and layer sums consistent
tgt = np.where(active >= 40)[0]
T = tot[tgt].max(1) // 10
print("target forwards", len(tgt), "token counts 4..64:", {int(t): int((T == t).sum()) for t in range(4, 68, 4)})
print("non-multiple-of-4 forwards", int((T % 4 != 0).sum()), "max T", int(T.max()))
