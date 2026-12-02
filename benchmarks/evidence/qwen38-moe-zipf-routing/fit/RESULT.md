# Routing fit of the verify MoE

Source: the expert-distribution recorder (`per_pass`) of the 300 s serving window of the H200 TP2/EP2 diagnostic (job 6710387,
step serve2): AgentX **seed 42 (calibration, not held-out)**, c12, recording started 60 s into the profiling phase. 13,354
target-verify forwards (4-56 tokens) x 48 layers, out of 13,592 all-layer passes (the other 238 are target prefills of 143 to
8,192 tokens); a forward's tokens = pairs per layer / 10 (padded rows carry topk -1 and are not counted). Rank 0
= experts 0..255 (EP2), 0..127 (EP4: same routing, a smaller local range). Samples are (forward, layer).

Coverage: bs 1-14 (4-56 tokens: 3780, 4346, 1950, 1077, 517, 54, 91, 113, 316, 331, 256, 281, 122, 120 forwards); no bs 15-16.
The MTP layer is not covered: the recorder holds only 238 one-layer records (layer 0, 143 tokens or more, eager draft prefill);
the graph draft and draft_extend passes (4 tokens per request) are not recorded.

Files: `serving_stats.py` (per-token-count statistics, `serving_stats.json`), `models.py` (the collector's `power_law`
generator, Plackett-Luce routing over a power-law popularity, request-structured routing), `run_fit.py` / `run_fit_req.py`
(grids and refinements), `fit_results.json`, `fit_req.json`, `fit_scans.json` (distinct count per alpha and token count).
Numbers are in ../README.md; model parameters:
- (a) collector generator `_generate_power_law_distribution(T, 512, 10, ep, alpha)` (unchanged): best alpha 1.6 on 28-40 tokens, 1.56 on all.
- (a') independent tokens, Plackett-Luce over rank^-s popularity (random order per layer): s = 1.04.
- (b) request-structured: layer popularity rank^-1.05 times a per-request preference rank^-1.4 (fresh random order per request),
  tokens of a request keep each expert of the request's base top-10 with probability 0.3.
