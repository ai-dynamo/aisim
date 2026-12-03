# Qwen3.8-Flash-Next `nextn` 3 graph terms by batch: derivation (2026-12-02)

This is the evidence behind the `nextn` 3 batch ranges of `crates/core/src/perfmodel/operators/qwen38.rs`:
`VERIFY_GRAPH_BY_BATCH_US` (target-verify graph term), `DRAFT_DECODE_GRAPH_BY_BATCH_US` (draft decode graph term) and
the B300 TP1 rows of `DRAFT_QSA_ATTENTION_US`. Three deployments' verify term steps with the batch, which one cell per
deployment ([`../qwen38-mtp-graph/`](../qwen38-mtp-graph/README.md)) cannot price. SGLang v0.5.23, MTP (NEXTN, 3 steps,
4 draft tokens), AgentX workload at seed 42.

## Captures

| System | TP/EP | Tracer, job (point) | Batches | Used for |
| --- | --- | --- | --- | --- |
| `h200_sxm` | TP4/EP4 | nsys 6814299 (447795, c1) | 1 | verify |
| `h200_sxm` | TP4/EP4 | nsys 6811043 (447796, c8) | 4-8 | verify at 4; 5-8 confirm the cell |
| `b200_sxm` | TP1 | nsys 3100201, 3102470 (447675; the cell's captures) | 2-9 | verify per batch |
| `b300_sxm` | TP1 | nsys 1807862 (447135, c1; BF16 KV cache) | 1 | verify, draft decode graph, draft QSA |
| `b300_sxm` | TP1 | CUPTI 1789062 (447136, c24; FP8 KV cache), SGLang's torch-profiler window | 2-9, 12 | verify step, draft decode graph, draft QSA |
| `b300_sxm` | TP1 | nsys 1744000, 1746959 (447134; the cell's captures; FP8 KV cache) | 9-12 | the level |

`terms.csv` holds the per-batch medians of the H200 and B300 captures: per batch, the kept passes, other + idle inside
the graph window (nsys: median other plus median idle; CUPTI verify: the median over iterations of other plus the
host gap) and, for the draft decode graph, the non-GEMM QSA kernels per graph. The B200 and the B300 nsys medians are
`../qwen38-mtp-graph/verify/447675.json`, `verify/447134.json` and `mtp/447134.json`. The raw exports stay with the
campaign evidence.

## Method

`derive.py` prints the rows. A term is the cell's derivation per batch: other + idle, minus the model's own ops of
family `other` in that forward (verify: 154.1, 148.9 and 156.3 us on B300 TP1, B200 TP1 and H200 TP4; draft decode
graph: 24 us). A batch stands on its own with 10 or more kept passes; a region median uses batches with 5 or more, as
the cells do. Lookups are flat or linear inside a range, interpolated between two and held at the nearest end outside.

- **H200 TP4/EP4 verify:** 1 request 708.9 us (199 passes), 4 requests 766.8 (24); 5-10 requests the cell (1008.2, nsys
  6727601 at 7-10), which 6811043 confirms at 5-8 (985-1001 us). The step between 4 and 5 requests is idle (630 against
  850 us). No capture holds 2-3 requests: interpolated.
- **B200 TP1 verify:** 277.4, 290.8 and 291.3 us at 3, 4 and 6 requests; 430.2 at 7-9 (the pass-weighted median; these
  passes come from the quiesced capture 3102470, and 9 requests has 8 passes). Held below 3 requests (2 requests has 2
  passes; a CUPTI capture, job 3122874, puts 1-2 requests within 1.2 us of 3) and above 9.
- **B300 TP1 verify:** 1 request from nsys 1807862 (263.3 us, 398 passes). At 2-6 requests the cell (453.8 us, nsys
  at 9-12) plus the CUPTI step CUPTI(batch) - CUPTI(9-12): 362.9-377.4 us. CUPTI measures the verify term at another
  level than nsys (0.719x on GB300 TP1, see `../qwen38-mtp-graph/cupti/`), so only its step is used. At 7-8 requests
  CUPTI is at or above its 9-12 level (520-528 against 501.5 us), so 7-12 requests read the cell. The 1-request value
  comes from a BF16 KV cache, the others from FP8 KV caches, and the lookup does not key on the KV-cache dtype. The
  FP8 verify graph runs 24 framework kernels the BF16 one does not (12 FP8 conversions and 12 elementwise kernels, about
  60 us at 9-12 requests in 1744000). So the 100 us between 1 and 2 requests mixes a real step, the CUPTI step's error
  and the KV-cache dtype; no capture separates them (an nsys capture of 447137, c2, is BF16 too).
- **B300 TP1 draft decode graph:** the pass-weighted least-squares line through the CUPTI terms at 2-8 requests on the
  cell's level (the cell plus CUPTI(batch) - CUPTI(9-12), 114.8 us there): 76.39 + 3.339 r, residuals -1.7..+3.2 us;
  9-12 requests the cell (105.1 us). 1 request from nsys 1807862 (BF16 KV cache): 81.8 us.
- **B300 TP1 draft QSA per decode:** the pass-weighted line through CUPTI's non-GEMM QSA time per graph / 2 at 2-8
  rows: 17.97 + 0.827 r. CUPTI matches the nsys cell at 9 and 12 rows (50.7 against 48.3, 59.6 against 59.4 us per
  graph), so it is used directly. 9-12 rows keep the cell (8.14 + 1.809 r); 1 row from nsys 1807862 (15.52 us).

The 1-request draft graph of 1807862 fuses each mHC combine with the next layer's norm
(`hc_combine_norm_decode_kernel`, in place of `hc_combine_apply_kernel` and `grouped_gemma_rmsnorm`), so
`d1/d1_families.py` also starts an mHC mix chain there. Without it the layer cuts fall away and the MoE block rule
absorbs about 30 framework kernels (top-k sampling, norms, copies) and the LM head GEMM into MoE: 16 instead of 44
framework kernels, a draft decode term of 26.4 instead of 81.8 us. The verify graph at 1 request keeps
`hc_combine_apply_kernel` and is unchanged. Two CUPTI captures also run the kernel in their 1-request draft passes,
whose stored terms the fix changes: B200 TP1 3122874 (`../qwen38-mtp-graph/tracer/cupti_bs.json`, `draft|1`, 14
passes: other 28.5 -> 96.0 us) and GB300 TP1 2513385 (`../qwen38-mtp-graph/cupti/gb300-tp1-2513385/mtp.json`,
`draft|1`, 1 pass: other 27.8 -> 87.8 us); both files are regenerated. No priced value reads either entry (the B200
draft cell uses nsys at 3-9 requests, the GB300 calibration batch 2). Every nsys export and every other converted
capture is unchanged.

The traced windows of 1807862 lie within -0.4..+2.4 % of 447135's profiler-free FPM DeviceTimer medians at 1 request
(verify 6040 against 5897 us, draft 696 against 699, draft extend 484 against 473).

`python/aisim/tests/unit/sdk/models/test_qwen38_mtp_by_batch_evidence.py` checks that the Rust rows are `derive.py`'s
output.
