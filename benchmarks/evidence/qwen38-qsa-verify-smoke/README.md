# Qwen3.8-Flash-Next QSA verify mode: H200 TP2 re-smoke (2026-12-02)

This is the GPU smoke of the collector's QSA verify mode
(`collector/sglang/collect_qwen38_module.py`, `--phase verify`): the MTP target-verify QSA call with the
`indexer_latency` and `topk_latency` sub-times. The verify cases are opt-in until this smoke passes and the consumer
prices verify rows (`collector/sglang/registry.py`).

- **H200 TP2:** batch 8 passes every component check and the context slope passes. Batch 10 fails the component
  and whole-call checks against serving's nsys reference, so the stop rule applies: no sweep.
- **B300 TP1:** pending in this record. Its re-smoke ran under these rules plus a batch-10 FPM rule and stopped
  at batch 9; its rows and rule table are still to be added here.

## Run

- **Job:** Slurm job 6745023 on 2026-12-02, one H200 (driver 615.71.10), 332 s allocated, 0.092 GPU-h. The job also
  ran unrelated MoE and mHC nsys checks; the verify steps are below.
- **Image:** `lmsysorg/sglang:v0.5.23`, amd64 manifest `sha256:f7876bef696ccf9cf75a2bf7ccb82970f5fac577f082fb8ca95c9a59d2160eb5`.
- **Software:** SGLang 0.5.23, torch 2.14.1+cu130, FlashInfer 0.7.2.
- **Collector:** `dcb7af4e1adef2ff378387a3215308f72b4eb48b`.
- **Configuration:** `Qwen/Qwen3.8-Flash-Next-FP8` at TP2, KV cache and indexer BF16, verify width 4 (NEXTN 3).
- **Command** (plain run, no nsys), from `python/aisim`:

  ```bash
  python3 -m collector.sglang.collect_qwen38_module --component qsa --phase verify \
    --model Qwen/Qwen3.8-Flash-Next-FP8 --tp-size 2 --kv-cache-dtype bfloat16 --indexer-dtype bfloat16 \
    --points 8,120681,120685 8,194630,194634 10,86267,86271 10,155429,155433 10,159996,160000 10,249996,250000 \
    --output-path <out>
  ```

  A second process ran `--points 10,249996,250000` alone (rule 0).
- **Points:** `(batch, x - 4, x)` at the seed-42 FPM medians of each batch's per-request mean and max context
  (batch 8: mean 120,682, max 194,634; batch 10: mean 86,267, max 155,433), plus 160,000 and 250,000 for the slope.

## Rows

Milliseconds per QSA call. Every row has kernel source
`sglang_qsa_verify[varlen[sglang.srt.layers.attention.qwen_sparse_attn_backend],indexer_overlap,<ctas>]`,
`used_cuda_graph` true and scope `local_compute`.

| Batch | x | CTA label | latency | indexer_latency | topk_latency |
|---:|---:|---|---:|---:|---:|
| 8 | 120,685 | ctas256 | 0.2080 | 0.0606 | 0.0258 |
| 8 | 194,634 | ctas256 | 0.2644 | 0.0964 | 0.0428 |
| 10 | 86,271 | ctas16 | 0.2709 | 0.1146 | 0.0193 |
| 10 | 155,433 | ctas16 | 0.3712 | 0.2101 | 0.0329 |
| 10 | 160,000 | ctas16 | 0.3745 | 0.2100 | 0.0339 |
| 10 | 250,000 | ctas16 | 0.5007 | 0.3243 | 0.0543 |

The rule-0 rerun of `(10, 250,000)` in a fresh process read 0.4924 ms (0.3194 indexer, 0.0530 top-k).

## Rules and result

The rules were written before the run. Serving references are per QSA layer of serving's target-verify graph, median
over the seed-42 nsys passes of the batch (58 passes at batch 8, 6 at batch 10). The serving slope is an OLS fit of FPM
`target_verify` on mean and max context over the batch-10 decode-only steps with max context in [144,000, 262,144]
(n 940), divided by the 12 QSA layers.

- **Rule 0:** the last point rerun in a fresh process within ±2 % of the main run (a process that already ran the
  profiler).
- **Rule 1:** every verify row has both sub-times positive and below `latency`; batch 8 is `ctas256`, batch 10
  `ctas16`.
- **Rule 2:** each component within ±15 % of serving: top-k at the batch's max point, the indexer at the mean point
  below the CTA switch (batch 8) and at the max point above it (batch 10).
- **Rule 3:** the call as the consumer prices it, (latency - indexer - top-k) at the mean point + the rule-2 indexer
  + top-k at the max point, within ±10 % of serving's QSA span.
- **Rule 4:** the collector's batch-10 slope (row at 250,000 minus row at 160,000, over 90k tokens) within ±15 % of
  serving's.

| Rule | Check | Collector | Serving | Ratio | Result |
|---|---|---|---|---|---|
| 0 | batch 10 x 250k, fresh process | 0.4924 ms | main run 0.5007 | -1.66 % | PASS |
| 1 | columns, CTA labels (batch 8 ctas256, batch 10 ctas16) | ok | | | PASS |
| 2 | batch 8 indexer at mean (120.7k) | 60.6 µs | 59.2 | 1.024 | pass |
| 2 | batch 8 top-k at max (194.6k) | 42.8 | 45.8 | 0.934 | pass |
| 2 | batch 10 indexer at max (155.4k) | 210.1 | 272.5 | 0.771 | FAIL |
| 2 | batch 10 top-k at max (155.4k) | 32.9 | 42.2 | 0.780 | FAIL |
| 3 | batch 8 consumer formula | 225.0 | span 225.3 | 0.999 | pass |
| 3 | batch 10 consumer formula | 380.0 | span 444.4 | 0.855 | FAIL |
| 4 | slope 160k -> 250k | 1.402 µs/k | 1.594 ± 0.040 | 0.880 | PASS |

The stop rule applies (rules 2 and 3 fail at batch 10): no sweep. Serving's batch-10 reference rests on 6 passes of
one short capture window whose contexts are not known, and the rules used the FPM median max context (155k).
Inverting the collector's own curves, serving's batch-10 top-k implies a max context of about 197k and its indexer
about 209k: two independent components that agree with each other. Batch 8 (58 passes) matches on every component,
and the slope passes.

## Under Nsight Systems

The same command under nsys (point `8,120681,120685`) persists no row, as designed: the whole call is timed first,
then the sub-time profile records no kernel because the torch profiler cannot attach CUPTI under nsys
(`CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED`), and the point fails with "the QSA sub-time profile recorded no
CUDA kernel". The nsys trace of the whole call is still written.

## GPU time per verify point

The six-point run took 62 s in one process, about 5 s of it the first point's setup (its bench window was 5.06 s;
the later points' were 0.04 to 0.31 s). That is about 10 s per verify point. The full opt-in plan (1,344 verify cases
on SM90, SM100 and SM103) would take about 3.5 to 4 GPU-h per SM; the approved sweep is 896 rows (8 serving
configurations x 112 points), about 5 GPU-h with GB300's 4-GPU node held.
