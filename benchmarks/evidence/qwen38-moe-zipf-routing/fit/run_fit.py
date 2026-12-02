# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json, itertools, sys, time
import numpy as np
from models import sim_a, sim_pl

serv = {int(k): v for k, v in json.load(open("serving_stats.json")).items()}
Ts = sorted(serv)
core = [28, 32, 36, 40]
target = {t: serv[t]["distinct_rank0_ep2"] for t in Ts}

def sse(model, Tset):
    return sum((model[t]["distinct_ep2"] - target[t]) ** 2 for t in Tset)

t0 = time.time()
# (a) collector generator: alpha grid
a_grid = [round(a, 2) for a in np.arange(0.6, 4.01, 0.1)]
A = {a: {t: sim_a(t, a, 300, seed=1) for t in Ts} for a in a_grid}
print("a grid done", round(time.time() - t0), "s", flush=True)
best_core = min(a_grid, key=lambda a: sse(A[a], core)); best_all = min(a_grid, key=lambda a: sse(A[a], Ts))
# refine
def refine(best, Tset):
    fine = [round(best + d, 3) for d in np.arange(-0.1, 0.1001, 0.02)]
    R = {a: {t: sim_a(t, a, 800, seed=2) for t in Ts} for a in fine}
    return min(fine, key=lambda a: sse(R[a], Tset)), R
a_core, Rc = refine(best_core, core); a_all, Ra = refine(best_all, Ts)
print("a fits", a_core, a_all, round(time.time() - t0), "s", flush=True)

# Plackett-Luce over a Zipf popularity: (s, rho)
s_grid = [round(s, 2) for s in np.arange(0.3, 1.41, 0.1)]; r_grid = [round(r, 2) for r in np.arange(0.0, 1.01, 0.1)]
P = {}
for s, r in itertools.product(s_grid, r_grid):
    P[(s, r)] = {t: sim_pl(t, s, r, 480, seed=3) for t in Ts}
print("pl grid done", round(time.time() - t0), "s", flush=True)
b_best = min(P, key=lambda k: sse(P[k], Ts))
indep_best = min((k for k in P if k[1] == 0.0), key=lambda k: sse(P[k], Ts))
def refine2(best, free_rho=True):
    cand = [(round(best[0] + ds, 3), round(min(1.0, max(0.0, best[1] + dr)), 3) if free_rho else 0.0) for ds in np.arange(-0.1, 0.1001, 0.02) for dr in (np.arange(-0.1, 0.1001, 0.02) if free_rho else [0])]
    cand = sorted(set(cand))
    R = {k: {t: sim_pl(t, k[0], k[1], 960, seed=4) for t in Ts} for k in cand}
    return min(R, key=lambda k: sse(R[k], Ts)), R
b_fit, Rb = refine2(b_best); i_fit, Ri = refine2(indep_best, free_rho=False)
print("pl fits", b_fit, i_fit, round(time.time() - t0), "s", flush=True)

def block(model):
    return {t: model[t] for t in Ts}
out = {
    "serving": {t: serv[t] for t in Ts},
    "a_core": {"alpha": a_core, "ep2": block(Rc[a_core])}, "a_all": {"alpha": a_all, "ep2": block(Ra[a_all])},
    "indep_zipf": {"s": i_fit[0], "rho": 0.0, "ep2": block(Ri[i_fit])}, "request_structured": {"s": b_fit[0], "rho": b_fit[1], "ep2": block(Rb[b_fit])},
}
# EP4 with the fitted parameters: the collector generator at ep=4 (heaviest quarter on rank 0), PL: first 128 experts
out["a_core"]["ep4"] = {t: sim_a(t, a_core, 600, ep=4, seed=5) for t in Ts}
out["a_all"]["ep4"] = {t: sim_a(t, a_all, 600, ep=4, seed=5) for t in Ts}
json.dump(out, open("fit_results.json", "w"), indent=1)
json.dump({"a_scan": {str(a): {str(t): A[a][t]["distinct_ep2"] for t in Ts} for a in a_grid},
           "pl_scan": {f"{s},{r}": {str(t): P[(s, r)][t]["distinct_ep2"] for t in Ts} for (s, r) in P}}, open("fit_scans.json", "w"))
print("done", round(time.time() - t0), "s")
