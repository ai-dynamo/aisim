# Qwen3.8-Flash-Next verify MoE: Zipf routing fit and H200 measurements (2026-12-01)

This is the evidence behind the `zipf_1.04` MoE rows: the collector's `zipf_verify` sweep and `helper.zipf_topk_ids`
([MoE workload sampling](../../../docs/perf-model/collector/moe-sampling.md#zipf-routing) describes the draw). It
covers the MTP target-verify forward of Qwen3.8-Flash-Next on SGLang 0.5.23.

- **Fit:** Zipf routing with `s = 1.04` reproduces serving's distinct experts per EP rank at every batch, with an RMS
  error of 1.9 experts. No `power_law` exponent of the collector reaches serving.
- **Busiest rank:** serving's busiest EP2 rank holds 75.0 distinct experts at 32 tokens; the generator's busiest
  rank holds 75.1. At EP4 the figures are 40.6 and 40.8. The busiest-rank convention of the rows therefore matches
  serving's per-forward bottleneck rank.
- **H200 smoke:** the `zipf_1.04` row is 141.1 µs per layer at 32 tokens, against `power_law_1.2` at 172.8 µs and
  serving's full MoE span at 147.4 µs (mean; median 144.8).
- **Same basis as serving's routing:** at 32 tokens the zipf row is 2 % above the collector row timed on serving's
  own routing (142.9 against 140.0 µs). The busiest-rank convention accounts for that difference.
- **Collector vs serving:** against serving's full per-layer MoE span (router to `_moe_sum_reduce`), the collector
  rows sit 1.3 to 5.0 % below serving. An earlier "8 to 10 % above" compared them with a partial serving kernel sum;
  see [MoE collector vs serving parity](#moe-collector-vs-serving-parity).

## Source

- **Recording:** SGLang's expert-distribution recorder (`per_pass`, `global_physical_count` over 48 layers × 512
  experts). It ran in the serving window of the H200 TP2/EP2 diagnostic, Slurm job 6710387.
- **Workload:** AgentX at concurrency 12, seed 42. Seed 42 is the calibration seed, not the held-out seed 7.
- **Window:** 300 s, starting 60 s into the profiling phase.
- **Serving setup:** SGLang 0.5.23 with MTP (NEXTN, 3 steps, 4 draft tokens), FP8 block experts, top-10 routing.
- **Samples:** 13,354 target-verify forwards × 48 layers, the 4 to 56-token buckets of `fit/serving_stats.json`. A
  sample is one (forward, layer) pair. A forward's token count is a layer's pair total divided by 10; padded rows carry
  top-k id −1 and are not counted.
- **Passes left out:** the recorder holds 13,830 passes (`swap/serving_analysis/serving_routing.json`). 238 of them
  record one layer (layer 0, 143 tokens or more): the eager MTP draft prefills. The other 13,592 record all 48 layers:
  the 13,354 verify forwards above and 238 target prefill forwards of 143 to 8,192 tokens, as many as the draft
  prefills. Neither kind is a verify forward.
- **Coverage:** batch 1 to 14, which is 4 to 56 tokens. There are no forwards of batch 15 or 16.
- **Not covered:** the MTP layer. Its graph draft and draft_extend passes are not recorded; the
  [MTP-layer check](#mtp-layer-check-h200-nsys) compares that layer's MoE with the rows under nsys instead.
- **Rank layout:** at EP2, rank 0 holds experts 0..255. The EP4 figures re-partition the same routing into 128-expert
  quarters, which is the collector's expert-to-rank map; the served run was EP2.

### MTP-layer check (H200, nsys)

The recorder above has no MTP-layer passes, so the MTP layer's MoE was checked against the rows directly:
`mtp-layer/mtp_moe_check.py` takes each draft-extend and draft-decode graph pass of the seed-42 AgentX nsys captures
(H200 TP2/EP2: jobs 6671089 and 6676519; H200 TP4/EP4: job 6727601), sums the exclusive time of its MoE-family kernels,
and compares the median per batch with the `fp8_block` rows of `ai-dynamo/aisim-data` `257447fc` at the same layout
(draft extend: the row at 4 tokens per request; draft decode graph: two single-token decodes). Error is row / nsys − 1:

| Pass | Batches | `power_law_1.2` | `zipf_1.04` |
| --- | --- | --- | --- |
| Draft extend, TP2/EP2 | 7-14 | +2.0 to +27.1 % | −10.0 to +2.0 % |
| Draft extend, TP4/EP4 | 7-10 | +6.1 to +18.0 % | −6.3 to +3.7 % |
| Draft decode graph, TP2/EP2 | 7-14 | −9.3 to +10.7 % | −22.8 to −10.7 % |
| Draft decode graph, TP4/EP4 | 7-10 | −10.2 to +0.5 % | −15.8 to −10.9 % |

The draft extend runs `nextn + 1` tokens per request, as the verify does, and follows the `zipf_1.04` rows; the
single-token draft decodes follow `power_law_1.2`. So on the FP8 checkpoint `draft_mtp_extend_moe` reads `zipf_1.04`
and `draft_mtp_decode_moe` keeps `power_law_1.2`. The NVFP4 checkpoints' MTP experts are FP8 or BF16, with no
`zipf_1.04` rows in those quantizations: their MTP layer keeps `power_law_1.2`, unchecked. Outputs:
`mtp-layer/h200-tp2-ep2.txt`, `mtp-layer/h200-tp4-ep4.txt`.

### Why the routing matters

nsys job 6671089 showed the cause:

- **The overestimate:** at batch 8 (32 tokens) the MoE was predicted at 182 µs per layer, against 147.4 µs (mean)
  for serving's full MoE span.
- **What the kernel time follows:** fused_moe time is 26.7 µs + 1.26 µs × distinct local experts (R² 0.99). The
  kernels at 4 to 64 tokens are bound by weight reads, so the distinct count sets the cost.
- **The swap test** (same allocation, job 6710387; nsys kernel time of the two fused_moe GEMM launches at 32 tokens,
  20 draws each): serving's own top-k ids replayed through the collector kernel give 116.2 µs, against 115.5 µs in
  serving. Synthetic `power_law_1.2` gives 150.0 µs. `swap/perdraw_fused_moe.json` holds the per-draw times.

## Method

`fit/` holds the fit and its inputs:

- **Data preparation:** `fit/load_dump.py` turns the recorder dump into per-record counts, and `fit/serving_stats.py`
  computes the per-token-count statistics in `serving_stats.json`. The dump and `counts.npy` (680 MB) are not copied.
- **Models:** `fit/models.py` simulates three routings:
  - `sim_a`: the collector's power-law generator, unchanged;
  - `zipf_logw` and `sim_pl` with `rho = 0`: Plackett-Luce over a `rank**-s` popularity with a random expert order;
  - the request-structured routing.
- **Fit:** `fit/run_fit.py` scans and then refines each model on the squared error of the rank-0 distinct experts
  at EP2, over all token counts. It writes `fit_results.json`.
- **Not copied:** the request-structured refit (`run_fit_req.py`, `fit_req.json`) and the per-exponent scans
  (`fit_scans.json`).
- **Reproduce:** run `models.py` and `run_fit.py` with torch and this repository's `python/aisim` on `PYTHONPATH`.
  The power-law model imports `collector.helper`.

`fit/RESULT.md` is the analysis note as written at the time; its pass counts were corrected to the data above.

## Fit

Distinct local experts on EP2 rank 0 (experts 0..255):

| Batch | Tokens | Serving | `power_law`, best exponent 1.56 | Zipf, s = 1.04, independent tokens |
|---:|---:|---:|---:|---:|
| 1 | 4 | 14.5 | 21.7 | 15.6 |
| 2 | 8 | 27.0 | 37.6 | 26.6 |
| 4 | 16 | 45.2 | 59.0 | 44.0 |
| 8 | 32 | 71.8 | 87.7 | 70.6 |
| 10 | 40 | 80.1 | 98.8 | 81.5 |
| 14 | 56 | 98.3 | 155.6 | 99.8 |
| RMS error, batch 1-14 | | | 26.1 | 1.9 |

- **No power-law exponent reaches serving.** Over all exponents, the power-law generator's smallest count at
  32 tokens is 87.3, against 71.8 in serving.
- **EP4 transfers without a refit.** On rank 0 (experts 0..127) the fitted Zipf gives 7.8, 13.3, 35.0 and 40.5 at
  4, 8, 32 and 40 tokens. Serving gives 7.3, 13.6, 36.4 and 40.6.
- **Max load per expert does not fit.** Zipf gives about twice serving's peak, and the request-structured model is
  within 16 %. At 4 to 64 tokens the Triton and FlashInfer TRT-LLM MoE kernels follow the distinct count, so this
  does not move the rows. A kernel whose cost follows max load would need the request-structured generator instead.

## Busiest rank

`busiest-rank/` holds serving's per-forward statistics for the rank with the most distinct experts (ties go to the
rank with more pairs). It has the same source and samples as the fit. `busiest_rank_stats.py` reads the
`counts.npy` that `fit/load_dump.py` builds. `busiest_rank.md` is the full table, `busiest_rank.json` has every
statistic, and `RESULTS.md` is the note as written.

Distinct experts at 32 tokens (113 forwards, 5,424 samples):

| Partition | Serving rank 0 | Serving mean over ranks | Serving busiest rank (mean / median) | Generator busiest rank (rank 0 of a row) | Generator typical rank |
|---|---:|---:|---:|---:|---:|
| EP2 | 71.8 | 70.9 | 75.0 / 75 | 75.1 | 71.0 |
| EP4 | 36.4 | 35.5 | 40.6 / 40 | 40.8 | 35.5 |

The generator columns come from `helper.zipf_topk_ids` at 32 tokens, 512 experts, top-10 and `s = 1.04`. They are
averaged over 2,000 draws on the CPU (`test_helper_zipf_routing.py` checks them over 600 draws). The rows put the
busiest rank on rank 0, as the `power_law` rows do, so a row times the rank that bounds the layer in serving.

## H200 smoke

- **Run:** Slurm job 6724742 on 2026-12-01, one H200 (driver 615.71.10), collector commit `fef9c9b49`; 0.03 GPU-h.
  [Runs and GPU time](#runs-and-gpu-time) gives the command.
- **Image:** `lmsysorg/sglang:v0.5.23`, digest `sha256:f832b5c3…`. `smoke/collection_meta.yaml` holds the full
  digest, `collector_hash` and `case_plan_hash`. The squashfs was checked at sha256 `62f0fd38…`.
- **Software:** SGLang 0.5.23, torch 2.14.1+cu130, Triton 3.8.0, FlashInfer 0.7.2.
- **Cases:** two cases with a case filter. Both are fp8_block with moe_tp 1 and moe_ep 2 on the Triton runner: the
  `zipf_1.04` sweep (18 points) and the `power_law_1.2` grid case (29 points), 47 rows in all.
- **Triton config:** every row ran on SGLang's default config with no tuned JSON hit
  (`smoke/moe_perf.triton_config.jsonl`, `triton_config_source: default`).
- **Rows:** `smoke/moe_rows.csv`. Each row times one TopK and FusedMoE forward per draw, averaged over 5 draws.

| Tokens | 1 | 2 | 4 | 8 | 16 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zipf_1.04` (µs) | 40.2 | 46.9 | 56.6 | 74.1 | 103.3 | 141.1 | 171.2 | 197.4 |
| `power_law_1.2` (µs) | 34.4 | 42.6 | 59.8 | 94.0 | 132.3 | 172.8 | 205.4 | 264.4 |

At 32 tokens:

- **Zipf row:** 141.1 µs per layer.
- **Serving:** 147.4 µs mean (144.8 median) for the full MoE span, so the row is 2.6 to 4.3 % below serving.
- **Power-law row:** 172.8 µs. The pinned H200 table's `power_law_1.2` row is 176.5 µs.

## TopK and fused_moe split

Slurm job 6725439 on one H200 (0.04 GPU-h) reran the `zipf_1.04` case with the same collector commit (`fef9c9b49`),
image and software as the smoke. [Runs and GPU time](#runs-and-gpu-time) gives the command. The case is fp8_block, moe_tp 1, moe_ep 2, on Triton's default config: the v0.5.23 image has
no tuned JSON for E=256, N=640, H200, fp8_w8a8, block [128, 128].

`split/moe_zipf_split.py` wraps the collector's `benchmark_with_power`. At every token point it lets the collector
time the row, then times three paths on the same built layer with the same protocol:

- the whole row: TopK, then the FusedMoE forward of each of the 5 draws;
- TopK and routing alone;
- the FusedMoE forward alone, on precomputed TopK outputs.

Each path is timed 3 times. Every timing ran as a CUDA-graph replay (`used_cuda_graph: true` in each record); the
per-layer value is the latency divided by the 5 draws. The fused_moe column is the whole call: align and sort,
both GEMM kernels, activation, reduce and launch gaps. `split/split.json` has every point.

Per layer, in µs. The row column is the collector's own timing; the TopK and fused_moe columns are medians of 3:

| Tokens | Row | TopK and routing | fused_moe call | Distinct local experts (mean of 5 draws) |
|---:|---:|---:|---:|---:|
| 4 | 56.8 | 6.2 | 52.2 | 17.6 |
| 16 | 104.9 | 6.2 | 99.6 | 49.2 |
| 32 | 142.9 | 6.4 | 137.8 | 74.8 |
| 40 | 173.7 | 7.2 | 168.1 | 87.2 |
| 64 | 209.0 | 7.3 | 202.6 | 111.2 |

The rows above 32 tokens are not clean. Each point's generator is seeded by its token count, so the smoke and this
run time the same draws. From 1 to 32 tokens their rows agree within −1.4 to +1.9 %; from 36 to 64 tokens this run is
5.6 to 6.7 % higher at every point (173.7 against 164.0 µs at 40 tokens, 209.0 against 197.4 at 64). The jump starts
right after the script's `torch.profiler` pass at 32 tokens, and the two jobs ran on different nodes. Use the smoke's
rows above 32 tokens.

Compare the fused_moe call only with care:

- **Basis of the fit's line:** the 26.7 + 1.26 µs × distinct line comes from nsys kernel time, not from this
  whole-call timing.
- **Kernel profile at 32 tokens:** the script also profiled the call eagerly with `torch.profiler`. The two
  `fused_moe_kernel` GEMM launches sum to 119.2 µs per layer, against 26.7 + 1.26 × 74.8 = 120.9 µs from the line.
- **Rest of the call:** all kernels of the call sum to 144.8 µs per layer, and TopK's router kernel to 5.3 µs.

## Same basis as serving's routing

The swap test's row timing ran in the same allocation (job 6710387) on the collector path: the collector's whole
row (TopK and FusedMoE, as persisted, CUDA-graph timed) over 20 routing draws rebuilt from serving's per-expert
counts, 4 points × 5 draws, run twice. At 32 tokens it gave 140.0 µs (140.3 and 139.6), and `power_law_1.2` gave
175.6 µs (8 points). `swap/` holds the rows and the harness ([Swap test harness](#swap-test-harness)).

- **Zipf row:** 142.9 µs in the split run, +2.9 µs (+2 %) above the swap-test row.
- **Expected difference:** the rows put the busiest rank on rank 0. That rank held 74.8 distinct experts in these
  draws, against 71.8 on serving's rank 0. Three experts at 1.26 µs each is about 4 µs, which matches the +2.9 µs
  within run-to-run noise.
- **Conclusion:** Zipf routing reproduces serving's routing in the collector's own measurement. The smoke's 141.1 µs
  and the split's 142.9 µs, from two runs, agree within 1.3 %.

## Swap test harness

`swap/` holds what reproduces the swap test, as run in job 6710387 (one H200 of the job's two, in the
`lmsysorg/sglang:v0.5.23` image). The collector source was this repository at `2e08f1b58` (an ancestor of this branch),
whose MoE plan had the Qwen3.8-Flash-Next row.

- **Serving draws:** `swap/analyze_serving.py` reads the recorder's `per_pass` dump on the CPU and writes
  `serving_routing.json` and 20 draws per token count (`draws_serving_<tokens>.json`, with `_meta.json` naming the
  record and layer of each). A draw rebuilds one (forward, layer) sample into a `[tokens, 10]` assignment with the
  recorded per-expert counts: listing the pairs expert by expert, pair `k` goes to token `k mod tokens`, so no token
  repeats an expert. The per-expert counts are serving's; the pairing of experts within a token is not, since the recorder keeps
  counts only. `swap/serving_analysis/` holds the summary and the 28, 32 and 36-token draws the swap test used; the
  1.4 GB dump is not copied. Command, as run: `CUDA_VISIBLE_DEVICES= python3 analyze_serving.py $DUMP serving_analysis`.
- **Driver:** `swap/collector_driver.py` picks the collector's own fp8_block, moe_tp 1, moe_ep 2, `power_law_1.2` case
  of the Qwen3.8 row (`get_moe_test_cases`), replaces its token list and calls `run_moe_torch` unchanged. It wraps
  each timed point in an NVTX range and logs every draw's top-k ids. In `swap` mode it also replaces
  `power_law_logits_v3` with the recorded draws, in the collector's one-hot softmax form, so the rows keep the case
  label `power_law_1.2`. `swap/hooks/sitecustomize.py` logs the Triton config SGLang selects and changes nothing.
- **Steps:** `swap/step_swap.sh` runs the control (`ctl`) and swap rows at 32 tokens twice and at 28 and 36 tokens
  once, then both 32-token runs under nsys. From this directory: `AISIM=<repository>/python/aisim SWAP=$PWD/swap
  OUT=<output dir> bash swap/step_swap.sh`. Only its paths differ from the script as run.
- **Per-draw kernel time:** `swap/perdraw_fused_moe.py`, run in `$OUT` after the steps, ties each fused_moe launch
  under nsys to its draw and writes `perdraw_fused_moe.json`. The analysis ran inline after the run; its code was
  recovered from the analysis session's record. Rerun on the run's nsys exports, it reproduces the committed
  `swap/perdraw_fused_moe.json` exactly. The nsys exports (2.7 and 3.3 MB) are not committed; they are kept on the
  cluster.

## MoE collector vs serving parity

Closed: the collector rows sit 1.3 to 5.0 % below serving's full MoE span. The gap reported earlier came from the
serving side of the comparison.

- **The earlier serving figure:** about 130 µs per layer was a sum of selected kernels (fused_moe ×2 115.5, align,
  sort and sum 6.5, fp8 quant 3.1, router 3.5, activation 1.7 µs; rank 0, 58 batch-8 verify passes of nsys 6671089).
  It left out the TopK-path torch elementwise kernels that serving runs too (compare, clamp, copy, index, fill).
- **The full span:** `serving-span/serving_moe_span.py` measures each MoE block of the same passes from the start of
  `_router_triton_kernel` to the end of `_moe_sum_reduce` on the router's stream: 2,784 blocks (58 passes × 48
  layers). Per layer, in µs:

| Part | µs |
|---|---:|
| fused_moe (gate_up and down) | 115.6 |
| TopK-path torch elementwise | 9.7 |
| act_and_mul (routed) | 8.2 |
| moe_align, count_and_sort, moe_sum_reduce | 7.1 |
| router | 5.8 |
| fp8 per-token-group quant | 3.1 |
| mask_topk_ids_padded_region | 1.2 |
| **Main-stream kernels, summed** | **150.7** |
| **Span, router start to sum_reduce end** | **147.4 mean, 144.8 median** |
| Shared expert on the side stream, overlapped | 5.2 |

The summed kernels exceed the span by 3.4 µs: under graph replay some kernels of the block overlap.

- **Comparison at 32 tokens:** the `zipf_1.04` row is 141.1 µs (smoke) and 142.9 µs (split); the row on serving's
  own draws is 140.0 µs (swap test). That is 1.3 to 5.0 % below serving's span, depending on mean or median.
- **Earlier candidate causes, superseded:** graph against eager timing (the collector times graph replays too), the
  Triton config (identical on both sides) and the TopK path (serving runs the same elementwise kernels).

## Runs and GPU time

GPU time is elapsed time × GPUs held. The smoke, split and H200 collection times are the Slurm accounting (`sacct`)
elapsed times; the others come from the job tracker, rounded. Commands are taken from the submitted job scripts, with
storage paths replaced by variables.

| Run | Slurm job | GPUs held | Elapsed | GPU-h | Collector | Output |
|---|---|---|---:|---:|---|---|
| Swap test (inside the H200 TP2/EP2 diagnostic) | 6710387 | 2 × H200 | about 45 min, whole diagnostic | about 1.5 | `2e08f1b58` | `swap/` |
| H200 smoke | 6724742 | 1 × H200 | 1 min 57 s (collection 55 s) | 0.03 | `fef9c9b49` | `smoke/` |
| H200 TopK and fused_moe split | 6725439 | 1 × H200 | 2 min 26 s (script 26 s) | 0.04 | `fef9c9b49` | `split/` |
| H200 zipf collection | 6731810 | 1 × H200 | 4 min 29 s | 0.07 | `a7974eb85` | aisim-data `110914c6` |
| B200 zipf collection | 3119827 | 1 × B200 | about 2 min | 0.03 | `a7974eb85` | aisim-data `257447fc` |
| B300 zipf collection | 1776314 | 1 × B300 | about 2 min | 0.03 | `a7974eb85` | aisim-data `257447fc` |
| GB300 zipf collection | 2508846 | 4 × GB300 (node held, 1 used) | about 2 min | 0.13 | `a7974eb85` | aisim-data `257447fc` |

`fef9c9b49` is the commit the smoke and split ran; pull request 1073 carries it rebased as `de5c9db60`, with the
same MoE collector, helper and case files. `a7974eb85` is the head of pull request 1073. The Blackwell rows' evidence package
is aisim-data-internal `372266a9`.

**H200 runs (smoke, split, zipf collection).** Each ran in the `lmsysorg/sglang:v0.5.23` amd64 image (squashfs
sha256 `62f0fd38…`, checked before the run) on one H200 (`sbatch -N 1 --ntasks=1 --gres=gpu:h200:1
--cpus-per-task=16 -t 01:00:00`, then `srun --ntasks=1 --container-image=<image>`), in a node-local working
directory. `$AISIM` is this repository's `python/aisim` at the collector commit, `$PYLIB` holds pyarrow, pandas and
pyyaml for the parquet finalization, and `$HF_CACHE` holds the checkpoint's config (no download):

```bash
export PYTHONPATH=$AISIM:$PYLIB AISIM_COLLECTOR_REF=<collector commit, full SHA>
export CUDA_MPS_PIPE_DIRECTORY=/nonexistent-no-mps HF_HOME=$HF_CACHE HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR=$PWD/.cache/triton FLASHINFER_WORKSPACE_BASE=$PWD/.cache

# Smoke (job 6724742, collector fef9c9b4966e0479c419482076b89cec06951bc9): 2 cases, 47 rows
python3 $AISIM/collector/collect.py --backend sglang --sm 90 --ops moe \
  --model-path Qwen/Qwen3.8-Flash-Next-FP8 --checkpoint-dir $PWD/.ckpt --resume \
  --case-filter "512, 1, 2, 'Qwen/Qwen3.8-Flash-Next-FP8', 'zipf', 1.04" \
  --case-filter "512, 1, 2, 'Qwen/Qwen3.8-Flash-Next-FP8', 'power_law', 1.2"

# Split (job 6725439, same collector): defaults REPS=3, PROFILE_TOKENS=32, every token point
CODE=$AISIM OUT=$PWD python3 split/moe_zipf_split.py > split.log 2>&1

# Zipf collection (job 6731810, collector a7974eb85eaeac433874aa39a161ededa123a9e8): 2 cases, 36 rows
python3 $AISIM/collector/collect.py --backend sglang --sm 90 --ops moe \
  --model-path Qwen/Qwen3.8-Flash-Next-FP8 --checkpoint-dir $PWD/.ckpt --resume \
  --case-filter "512, 1, 2, 'Qwen/Qwen3.8-Flash-Next-FP8', 'zipf', 1.04" \
  --case-filter "512, 1, 4, 'Qwen/Qwen3.8-Flash-Next-FP8', 'zipf', 1.04"
```

**Blackwell zipf collection.** Each ran in the SGLang v0.5.23 image (amd64 `f7876bef` on B200 and B300, arm64
`7f132b89` on GB300) from a `git archive` of `python/aisim` at `a7974eb85`. The node-local working directory was
seeded with the system's published `moe_perf.parquet` and `collection_meta.yaml`, so the new rows merge into the
table. Each run covers the NVFP4 layouts of that system's serving cells:

```bash
export HF_HOME=$HF_CACHE HF_HUB_OFFLINE=1 AISIM_COLLECTOR_REF=a7974eb85eaeac433874aa39a161ededa123a9e8
export PYTHONPATH=$AISIM/src:$AISIM/collector COLLECTOR_LOG_DIR=$OUT/logs CUDA_VISIBLE_DEVICES=0
# B200: SM=100, SECOND=", 2, 1, 'nvidia/Qwen3.8-Flash-Next-NVFP4', 'zipf'"
# B300 and GB300: SM=103, SECOND=", 1, 4, 'nvidia/Qwen3.8-Flash-Next-NVFP4', 'zipf'"
timeout 170m python3 $AISIM/collector/collect.py --backend sglang --model-path nvidia/Qwen3.8-Flash-Next-NVFP4 \
  --sm $SM --ops moe --case-filter ", 1, 1, 'nvidia/Qwen3.8-Flash-Next-NVFP4', 'zipf'" --case-filter "$SECOND" \
  --checkpoint-dir $PWD/ckpt
```

## Files

| Path | Content |
|---|---|
| `fit/RESULT.md` | The fit note |
| `fit/load_dump.py`, `fit/serving_stats.py` | Recorder dump to counts, then per-token-count serving statistics |
| `fit/serving_stats.json` | Serving statistics per token count |
| `fit/models.py`, `fit/run_fit.py` | Routing models and the fit |
| `fit/fit_results.json` | Fitted parameters and the per-token statistics of each model |
| `busiest-rank/` | Busiest-rank statistics of the served window: script, table, JSON and note |
| `smoke/moe_rows.csv` | The 47 H200 smoke rows |
| `smoke/collection_meta.yaml` | The smoke run's record |
| `smoke/moe_perf.triton_config.jsonl` | Per-row Triton config source |
| `split/moe_zipf_split.py` | The TopK and fused_moe split harness (wraps the collector; not collector code) |
| `split/split.json` | Every split timing, distinct experts per draw, and the 32-token kernel profile |
| `swap/moe_perf_run_ctl*.txt`, `swap/moe_perf_swap_swap*.txt` | Swap-test rows (job 6710387): the collector's `power_law_1.2` draw (`ctl`) and serving's rebuilt draws (`swap`) at 28, 32 (two runs) and 36 tokens; the `swap` rows keep the case label `power_law_1.2` although they ran serving's draws |
| `swap/perdraw_fused_moe.json` | Per-draw fused_moe GEMM kernel time under nsys at 32 tokens, both draw sets |
| `swap/step_swap.sh`, `swap/collector_driver.py`, `swap/hooks/sitecustomize.py` | The swap test's steps, its collector driver and the Triton-config logging hook |
| `swap/analyze_serving.py`, `swap/serving_analysis/` | Serving draws from the recorder dump: the script, its summary (`serving_routing.json`) and the 28, 32 and 36-token draws the swap test used |
| `swap/perdraw_fused_moe.py` | Per-draw fused_moe kernel time from the nsys exports (writes `perdraw_fused_moe.json`) |
| `serving-span/serving_moe_span.py`, `serving-span/serving_moe_span_bs8.txt` | Serving's per-layer MoE span at batch 8 (nsys 6671089, rank 0): script and output; the script reads passes with the D1 nsys tools (aisim-data-internal `639a3075`) |
| `mtp-layer/mtp_moe_check.py`, `mtp-layer/h200-tp*-ep*.txt` | MTP-layer MoE per draft pass against the `power_law_1.2` and `zipf_1.04` rows (H200 nsys 6671089, 6676519, 6727601): script and outputs; it reads passes with the D1 nsys tools in [`../qwen38-mtp-graph/d1/`](../qwen38-mtp-graph/d1/) |
