# Qwen3.8-Flash-Next QSA verify mode: H200 TP2 and B300 TP1 re-smokes (2026-12-02)

This is the GPU smoke of the collector's QSA verify mode
(`collector/sglang/collect_qwen38_module.py`, `--phase verify`): the MTP target-verify QSA call with the
`indexer_latency` and `topk_latency` sub-times. The `collector/skips.py` entry for `qwen38_module` phase `verify`
leaves the verify cases out of every collection, and the collector's CLI selects from the plan, so no run on a
branch that keeps the entry can time them. A future smoke runs from a branch commit that drops the entry. Merging
that removal needs both a passing smoke and a consumer that reads verify rows (today's Rust loader skips them).

The runs below used collector commit `dcb7af4e1`. Its collector tree is identical to `734319fea` on pull request
1073, which this README cites.

**Option B** is the design these runs test: each verify row carries the call's indexer and top-k kernel times, and a
consumer prices the call as rest + indexer + top-k, each part at the context it follows. Its **committed rule** is
the pass rules below, written before each run, with the instruction to stop option B if B300 TP1 failed them.

Option B stopped under its committed rule: the B300 TP1 re-smoke failed rules 2 and 3 at batch 9; every check
against tracer-free FPM steps with known contexts passed on both SKUs; the absolute level against the nsys per-layer
references is unresolved.

- **H200 TP2:** batch 8 passes every component check and the context slope passes. Batch 10 fails the component
  and whole-call checks against serving's 6-pass nsys reference, so the stop rule applies: no sweep.
- **B300 TP1:** decides option B. The fresh-process check, the columns, the slope and both batch-10 FPM bins pass;
  the batch-9 component and whole-call checks against serving's nsys reference fail, so option B stops.

## Measurement

Each point is one module build's verify call, as `_run_qsa_verify_point` times it:

- **Whole call (`latency`):** `benchmark_with_power` with 8 eager calls, one CUDA-graph capture, 8 graph replays
  (all discarded), then 10 timed replays between one pair of CUDA events; `latency` is their mean. Power was not
  measured, so the timed count stayed at 10.
- **Sub-times:** a second capture of the same call, 3 replays discarded, then 10 replays under the torch profiler;
  each sub-time is its kernel's mean duration over the 10.
- **Not recorded:** the per-replay samples and their spread, for either; the rows and logs hold the means only. The
  logs record each point's phase times (history fill, inputs, bench, sub-times), used below.

## H200 TP2

### Run

- **Job:** Slurm job 6745023 on 2026-12-02, one H200 (driver 615.71.10). GPU time, declared (the job's notes; no
  Slurm record was kept): 332 s, 0.092 GPU-h, for the whole job, which also ran unrelated MoE and mHC nsys checks.
  The verify steps, declared (the job script's step timestamps): 62 s (main run), 32 s (rule-0 rerun) and 34 s (the
  same command under nsys, below), about 0.036 GPU-h.
- **Image:** `lmsysorg/sglang:v0.5.23`, amd64 manifest `sha256:f7876bef696ccf9cf75a2bf7ccb82970f5fac577f082fb8ca95c9a59d2160eb5`.
- **Software:** SGLang 0.5.23, torch 2.14.1+cu130, FlashInfer 0.7.2.
- **Collector:** `734319fea5d6fb48d6e70f71126ce894ebc71948` (pull request 1073; see above).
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
- **Raw output:** each run's `qwen38_module_perf.txt`, committed here as [`h200-tp2-main.csv`](h200-tp2-main.csv)
  (sha256 `838758a6d08d6c20a7532f099d73b299cc354f97ac1f11f6bdac932125a262ca`) and
  [`h200-tp2-rerun.csv`](h200-tp2-rerun.csv) (`d32cfa0ecf4eb7bccd1d0be532f9cc45f07280b2692c50d6c2bf29245f0048c3`).

### Rows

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

### Rules and result

The rules were written before the run. Serving references are per QSA layer of serving's target-verify graph, median
over the seed-42 nsys passes of the batch (58 passes at batch 8, 6 at batch 10). The serving slope is an OLS fit of FPM
`target_verify` on mean and max context over the batch-10 decode-only steps with max context in [144,000, 262,144]
(n 940), divided by the 12 QSA layers. [References](#references) gives their sources.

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

### Under Nsight Systems

The same command under nsys (point `8,120681,120685`) persists no row, as designed: the whole call is timed first,
then the sub-time profile records no kernel because the torch profiler cannot attach CUPTI under nsys
(`CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED`), and the point fails with "the QSA sub-time profile recorded no
CUDA kernel". The nsys trace of the whole call is still written.

## B300 TP1

### Run

- **Job:** Slurm job 1781175 on 2026-12-02, one B300 (NVIDIA B300 SXM6 AC, driver 580.126.09). GPU time, measured
  (sacct): 110 s, 0.03 GPU-h. A first try, job 1780852 (measured (sacct): 121 s on one GPU, 0.03 GPU-h), wrote no
  rows: its job script did not create the output directory. The collector was not changed between the two.
- **Image:** `lmsysorg/sglang:v0.5.23`, amd64 manifest `sha256:f7876bef696ccf9cf75a2bf7ccb82970f5fac577f082fb8ca95c9a59d2160eb5`.
- **Software:** SGLang 0.5.23, torch 2.14.1+cu130, FlashInfer 0.7.2.
- **Collector:** `734319fea5d6fb48d6e70f71126ce894ebc71948` (pull request 1073; see the top of this page).
- **Configuration:** `nvidia/Qwen3.8-Flash-Next-NVFP4` at TP1, KV cache FP8 and indexer BF16, verify width 4. The
  QSA layer is BF16 in every declared checkpoint, so the collector builds it from the declared row,
  `Qwen/Qwen3.8-Flash-Next-FP8`, which the rows name.
- **Command** (plain run, no nsys), from `python/aisim`:

  ```bash
  python3 -m collector.sglang.collect_qwen38_module --component qsa --phase verify \
    --model nvidia/Qwen3.8-Flash-Next-NVFP4 --tp-size 1 --kv-cache-dtype fp8 --indexer-dtype bfloat16 \
    --points 9,84833,84837 9,155133,155137 10,80157,80161 10,154224,154228 10,159996,160000 10,249996,250000 \
    --output-path <out>
  ```

  A second process ran `--points 10,249996,250000` alone (rule 0).
- **Points:** `(batch, x - 4, x)` at the seed-42 FPM medians of each batch's per-request mean and max context
  (batch 9: mean 84,834, max 155,137; batch 10: mean 80,158, max 154,228), plus 160,000 and 250,000 for the slope.
  Batch 9 (36 query rows) is below the indexer's CTA switch on 148 SMs and batch 10 (40 rows) above it.
- **Raw output:** each run's `qwen38_module_perf.txt`, committed here as [`b300-tp1-main.csv`](b300-tp1-main.csv)
  (sha256 `9da74e4b71a52d1c8283fe39fdc29cbb5f8337b6b57227012685c74624391b2a`) and
  [`b300-tp1-rerun.csv`](b300-tp1-rerun.csv) (`680c5b634901103915802c6c534fe5b38363009954bcafae8576afe8b2644c68`).

### Rows

Milliseconds per QSA call. Every row has kernel source `sglang_qsa_verify[trtllm_sparse_fused_kv,indexer_overlap,<ctas>]`,
`used_cuda_graph` true and scope `local_compute`.

| Batch | x | CTA label | latency | indexer_latency | topk_latency |
|---:|---:|---|---:|---:|---:|
| 9 | 84,837 | ctas256 | 0.1583 | 0.0518 | 0.0143 |
| 9 | 155,137 | ctas256 | 0.1982 | 0.0866 | 0.0217 |
| 10 | 80,161 | ctas16 | 0.2260 | 0.1006 | 0.0136 |
| 10 | 154,228 | ctas16 | 0.3152 | 0.1901 | 0.0211 |
| 10 | 160,000 | ctas16 | 0.3309 | 0.1970 | 0.0225 |
| 10 | 250,000 | ctas16 | 0.4377 | 0.3024 | 0.0338 |

The rule-0 rerun of `(10, 250,000)` in a fresh process read 0.4402 ms (0.3058 indexer, 0.0338 top-k).

### Rules and result

Rules 0, 1 and 4 as for H200, and rules 2 and 3 at batch 9, all written before the run. Serving's batch-9
references come from 35 nsys passes (indexer `kernel_kernel` 66.8 µs, `fast_topk` 31.3 µs, QSA span 190.8 µs per
layer); the serving slope is 1.331 ± 0.034 µs per 1k tokens (n 753). A batch-10 FPM rule, written before the B300
rows were seen, replaces the nsys batch-10 parts of rules 2 and 3:

- FPM steps are the seed-42 decode-only steps with 10 requests, binned by their longest request's context into
  [140k, 180k), [180k, 220k) and [220k, 262,144]; a bin needs 30 steps and is never widened, and the bin with the most
  steps is the reference.
- From the batch-10 rows, interpolated in context: rest = latency - indexer - top-k at the bin's median mean context,
  the indexer and top-k at its median max context; P = rest + indexer + top-k per QSA call.
- Each other bin passes if |12 (P(bin) - P(ref)) - (T(bin) - T(ref))| <= max(15 % of |dT|, 60 µs), with T the median
  FPM `target_verify` time of the bin and 12 the QSA layers.

| Rule | Check | Collector | Reference | Ratio | Result |
|---|---|---|---|---|---|
| 0 | batch 10 x 250k, fresh process | 0.4402 ms | 0.4377 | +0.57 % | PASS |
| 1 | columns; batch 9 ctas256, batch 10 ctas16 | ok | | | PASS |
| 2 | batch 9 indexer at mean (84.8k) | 51.8 µs | nsys 66.8 (35 passes) | 0.775 | FAIL |
| 2 | batch 9 top-k at max (155.1k) | 21.7 | nsys 31.3 | 0.693 | FAIL |
| 3 | batch 9 consumer formula | 165.7 | nsys span 190.8 | 0.868 | FAIL |
| 4 | slope 160k -> 250k | 1.187 µs/k | FPM 1.331 ± 0.034 | 0.892 | PASS |
| batch-10 FPM | [180k, 220k) 12 dP vs dT | 944.0 | 1079.8 | diff 136 <= 162 | PASS |
| batch-10 FPM | [220k, 262k) 12 dP vs dT | 1009.4 | 1064.3 | diff 55 <= 160 | PASS |

Batch-10 FPM bins (µs; rest, indexer, top-k and P per QSA call from the rows):

| Bin | n | Median max | Median mean | FPM `target_verify` | rest | indexer | top-k | P | 12 dP | dT | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| [140k, 180k) (reference) | 618 | 153,258 | 78,523 | 13,604.4 | 112.0 | 188.9 | 21.0 | 321.9 | | | reference |
| [180k, 220k) | 84 | 217,871 | 134,915 | 14,684.2 | 106.0 | 264.8 | 29.8 | 400.6 | 944.0 | 1,079.8 | pass |
| [220k, 262k) | 51 | 220,214 | 112,011 | 14,668.7 | 108.4 | 267.5 | 30.1 | 406.0 | 1,009.4 | 1,064.3 | pass |

Option B stops: rules 2 and 3 fail at batch 9. The pattern across both SKUs: every check against tracer-free FPM
steps with known contexts passes (the slope on both SKUs, the batch-10 bins on B300), and every absolute check
against the nsys per-layer references, whose pass contexts are not known, reads the collector's indexer and top-k
13 to 31 % low (B300 batch 9, H200 batch 10), except H200 batch 8.

## References

- **nsys per-layer references:** serving's AgentX seed-42 runs at concurrency 12 under nsys, H200 TP2 jobs 6671089
  and 6676519, B300 TP1 jobs 1744000 and 1746959; per QSA layer of the target-verify graph, median over the passes of
  the batch.
- **FPM steps** (slopes and batch-10 bins): the seed-42 FPM step shards of the same cells, H200 TP2 point 447790 at
  aisim-data revision `d3cb6256c506d660621df2f6eaebf90164c9d2a8` and B300 TP1 point 447134 at
  `2315f83569123b038bdefae5450ddc977c74d822`.

## GPU time

Job-level GPU time is in each cell's Run section: measured (sacct) for both B300 jobs, declared for the H200 job and
its verify steps, which have no Slurm record. The figures below are not from a job record; they are declared, read
from the collector logs' timestamps, per point (history fill, inputs, whole-call bench and sub-time profile), in
seconds:

| Cell | First point | Later points | Six points | Rerun (one point, fresh process) | Process overhead |
|---|---:|---:|---:|---:|---:|
| H200 TP2 | 11.3 | 1.6 to 5.0 (mean 2.9) | 25.8 | 10.2 | about 36 s (62 s step) |
| B300 TP1 | 3.0 | 0.7 to 3.3 (mean 1.8) | 11.9 | 4.9 | not separated (110 s job, two processes) |

The first point of a process carries one-time work: on H200 its bench window was 5.06 s against 0.04 to 0.31 s
later. The history fill (one-layer prefill of batch x context tokens) dominates the later points and grows with the
batch and the context. The process overhead is the step's wall time minus its points' time: start-up and the
module build.

Estimated, not measured: at these per-point times the full verify plan of one SM (1,344 points in 12 module builds:
TP 1, 2, 4 x 2 KV x 2 indexer dtypes) would take about 1.2 GPU-h on H200 (1,344 x 2.9 s plus 12 x about 45 s of
build and first-point overhead) and about 0.8 GPU-h on B300 (1,344 x 1.8 s plus the same overhead). Its points span
batch 1 to 16 and context 16k to 256k, against the smoke's batch 8 to 10 and 80k to 250k.
