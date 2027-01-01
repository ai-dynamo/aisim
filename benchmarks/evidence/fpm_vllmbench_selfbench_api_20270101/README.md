<!--
SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# vLLM self-benchmark on the shared self-benchmark API: one GPU

AISim's vLLM launcher runs on the shared self-benchmark driver: one request file in, result version 4 out. Of
these 52 starts (2027-01-01), 42 ran it on a real engine and 10 ran the earlier launcher for comparison; all 52
ended as expected. `runs.json.gz` holds every start with its checks, its points, the state of the machine and
the sha256 of its rank file, every campaign with its commands and the sha256 of the published pair, and the
sha256 of the runtime files. The raw folders are kept in a private working copy.

## Setup

|  |  |
| --- | --- |
| GPU | One NVIDIA RTX 6000 Ada Generation (48 GB) of a workstation, driver 610.43.02. System name of the plans: `l40s` |
| Host | Intel(R) Core(TM) i9-10920X CPU @ 3.50GHz, 24 CPUs, Linux 7.0.0-42-generic. In one start, g4-moe-real-new2, the monitor counted a process on the GPU that it could not assign to the start; the GPU memory in use was that of the other new start, and the CPUs were quiet |
| Code | The new launcher and the host code at [`1cda95f62`](https://github.com/ai-dynamo/aisim/tree/1cda95f62264f0e24cdfc0e6f6b28f48705ab4e7), a clean checkout; the earlier launcher at [`3562357aa`](https://github.com/ai-dynamo/aisim/tree/3562357aa810c79e658fd74af8e8a35167f5da47) |
| Runtime | vLLM 0.33.0, 0.34.0, 0.35.0, 0.36.0 with torch 2.14.0+cu130, each in a virtual environment. No Dynamo installed |
| Models | `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`; `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`; `Qwen/Qwen3.5-0.8B` at `2fc06364715b967f1860aea9cf38778875588b17`; `ibm-granite/granite-3.1-1b-a400m-instruct` at `0da7a48b0276d500ce5922fd2b33944091fc6c09` |
| Cells | The collector's Kubernetes runner with a stand-in for `kubectl` that starts one local container per pod, with the vLLM environment mounted. No image was pulled and no cluster was used |
| Engine | Context, batched tokens, sequences: 2,048, 512, 48 in G1; 2,048, 2,048, 16 in G4 and G5; 4,096, 512, 64 in G6; 1,024, 256, 16 elsewhere. TP 1, BF16 weights and KV cache, GPU memory fraction 0.6 in G1 and 0.45 elsewhere, `mp` executor, one rank |
| Workload | The launcher's generated grid, and one points file in G8. Synthetic prompts from seed 0; ShareGPT text in six decode starts: the five of G4 and the one of G5 |
| Warm-up and cache | Five global warm-up iterations, discarded. Prefix caching is on for prefill, for G6 and for the four MoE starts by hand, and off for every other decode start. Cached prefill uses prefixes that real passes computed |
| Timed region | `gpu_time`: vLLM's CUDA-event interval from the entry of `execute_model` to the return of `sample_tokens`. `wall_time`: the host clock of the engine process |
| GPU time | 4,223 GPU-seconds on one GPU, measured from start to exit of each start, engine builds included. In the 40 starts that record their release, 2,121 of 3,506 s passed before it. No start was repeated |

| Set | Starts | Passed | What it shows |
| --- | --- | --- | --- |
| G1 | 18 | 18 | The earlier launcher, which wrote result version 2 (old), against this one (new), GPU clock |
| G2 | 2 | 2 | Host clock on a release with GPU timing |
| G3 | 6 | 6 | vLLM 0.33.0, 0.34.0 and 0.36.0 |
| G4 | 5 | 5 | MoE decode: the collector's cell on one GPU (synthetic contexts), and starts by hand with computed contexts |
| G5 | 2 | 2 | Hybrid model: full attention and linear attention |
| G6 | 5 | 5 | Stops, budgets, and a GPU clock made invalid on purpose |
| G7 | 8 | 8 | Guided route with pending memory, two repeats per cell |
| G8 | 6 | 6 | Guided route with declared memory, and a points file |

## The earlier launcher against this one (G1)

The criterion was written down before the first run:

> For every phase and every class of points (the graph mode the step ran in), the level of a run is the median
> over the points of ln(time of the point in this run / geometric mean of its times in all runs), on the GPU
> clock. d is the mean level of the NEW runs minus the mean level of the OLD runs. Its 90% interval comes from
> the spread of the levels within each launcher (pooled, Student's t). 'same': the interval lies within the
> margin on both sides. 'different': the interval excludes zero, |d| is larger than the margin, and at least two
> blocks were run. Anything else is 'inconclusive', and one more block of OLD NEW NEW OLD is run, up to
> max_blocks; the blocks are then judged together. A class with fewer than min_points points is shown and not
> judged. Exact part: coordinates, order, sample reasons, sample reduction, prompt digests, preparation
> counters, forward indices, graph modes, context states and scheduled requests are equal in all runs; one
> difference fails the comparison whatever the times say. A run that does not pass its machine checks is
> repeated at once and is not judged.

The margin is 2%. Two blocks were run: after the first, prefill `NONE` was inconclusive (1.0091 [0.9955, 1.0229]).

The last three columns are the median [10th, 90th percentile] of ratios at single points. new / old: the
geometric mean of the four new runs over that of the four old runs. old / old and new / new: each run over the
one before it of the same launcher.

| Phase, class | Points | New / old, 90% interval | Verdict | Points: new / old | Points: old / old | Points: new / new |
| --- | --- | --- | --- | --- | --- | --- |
| prefill, `FULL` | 25 | 1.0000 [0.9990, 1.0011] | same | 1.000 [0.996, 1.001] | 1.000 [0.996, 1.003] | 1.000 [0.997, 1.004] |
| prefill, `NONE` | 105 | 1.0008 [0.9925, 1.0092] | same | 1.000 [0.986, 1.014] | 1.001 [0.970, 1.043] | 1.002 [0.974, 1.028] |
| prefill, `PIECEWISE` | 207 | 1.0002 [0.9991, 1.0014] | same | 1.000 [0.992, 1.003] | 0.999 [0.984, 1.004] | 1.001 [0.996, 1.004] |
| decode, `FULL` | 138 | 1.0001 [0.9999, 1.0003] | same | 1.000 [1.000, 1.001] | 1.000 [0.999, 1.001] | 1.000 [0.999, 1.001] |
| decode, `NONE` | 24 | 1.0011 [0.9834, 1.0191] | same | 1.000 [0.948, 1.211] | 1.000 [0.964, 1.060] | 1.007 [0.970, 1.072] |

- prefill: coordinates, order, sample reasons and reduction, prompt digests, forward indices, graph modes and
  context states are equal at all 337 points of the 8 runs.
- decode: coordinates, order, sample reasons and reduction, prompt digests, forward indices, graph modes and
  context states are equal at all 162 points of the 8 runs.
- prefill: no time is 1.5 times the median of its point over the runs, or more.
- decode: times of 1.5 times the median of their point over the runs, or more: 2 (1, 0, 1, 0 per run) in the old
  runs and 6 (0, 0, 1, 5 per run) in the new ones, all in `NONE` (no compiled graph). The median of a class does
  not show them; the 90th percentile over single points does. Their cause was not studied.
- All of this was run once before, on an earlier state of the change: 82 starts, 64 passed. Of the other 18, 10
  were refused because the model was not in the offline cache, and 6 were starts of vLLM 0.34.0 whose
  environment had no working CUDA compiler for FlashInfer; both were faults of the test setup, and the starts
  were repeated. The last 2 expected real contexts for the MoE cell on one GPU, where the host turns prefix
  caching off; the expectation was corrected. Runtime files changed after a review, so every start was made
  again, and this record holds the repetition. The earlier comparison used 12 runs per phase. Its verdicts were
  the same except for one class that stayed `inconclusive`: decode, `NONE`: 0.9951 [0.9674, 1.0235]. Times of
  1.5 times the median or more there: decode 11 (0, 0, 2, 5, 1, 3 per run) old and 14 (0, 5, 5, 2, 2, 0 per run)
  new, prefill 2 (0, 0, 1, 0, 1, 0 per run) old and 4 (3, 0, 0, 0, 0, 1 per run) new.

## Cells through the host path (G2 to G5, G7, G8)

The collector planned, rendered, staged, started, validated and published these cells itself. Every start ran
the staged gate script. A resume of each finished campaign started nothing and kept the published pair.

| Campaign | Rows | Policy of the pair | Regimes of the decode rows | Execution evidence | Result |
| --- | --- | --- | --- | --- | --- |
| g2-host-clock | 354 | `dynamo_native_single_sample_v1` | `skip:dense_model_content_insensitive` 83 | qualified | passed |
| g3-vllm033 | 444 | `dynamo_native_single_sample_v1` | `skip:dense_model_content_insensitive` 83 | qualified | passed |
| g3-vllm034 | 354 | `dynamo_native_single_sample_v1` | `skip:dense_model_content_insensitive` 83 | incomplete | passed |
| g3-vllm036 | 354 | `vllm_selfbench_ar_model_step_cuda_v1` | `fake_fallback` 83 | incomplete | passed |
| g4-moe-cell | 91 | `vllm_selfbench_ar_model_step_cuda_v1` | `fake_fallback` 91 | incomplete | passed |
| g5-hybrid | 317 | `vllm_selfbench_ar_model_step_cuda_v1` | `real_kv` 91 | incomplete | passed |
| g7-guided-pending | 354 | `vllm_selfbench_ar_model_step_cuda_v1` | `skip:dense_model_content_insensitive` 83 | qualified | passed |
| g8-guided-declared | 354 | `vllm_selfbench_ar_model_step_cuda_v1` | `skip:dense_model_content_insensitive` 83 | qualified | passed |
| g8-points-file | 6 | `vllm_selfbench_ar_model_step_cuda_v1` | `skip:dense_model_content_insensitive` 3 | qualified | passed |

`passed` means that the campaign ended as expected; a quality gate that failed is named below. Direct timing
leaves `fake_fallback` rows out.

- Execution evidence `incomplete`, "execution configuration inspection is unaudited": g3-vllm034, g3-vllm036.
- Execution evidence `incomplete`, "source has no pinned model revision": g4-moe-cell, g5-hybrid. These two had
  no model profile, from which the collector takes the revision. Their result files name the snapshot of the
  setup table as the one that was loaded.
- Execution evidence `incomplete`, "worker execution observations missing": g3-vllm034, g3-vllm036.
- g7-guided-pending: `onboard finalize` resolved 21366833152 bytes of KV cache from the observed cells.
- g7-guided-pending: `onboard validate-collection` ended with exit 1. Gates: `execution` passed, `interpolation`
  failed, `point_validity` passed, `repeatability` passed. The last one passed only because its two limits were
  opened from 5% to 10,000%, so that every repeat ran; with 5% it would fail. Repeated points: 354 `comparable`
  with their source. Median of the two repeats against the source, |ratio - 1|: 0.014 [0.002, 0.049]; 35 of 354
  points are beyond 5%.
- g7-guided-pending: the `interpolation` gate predicts 32 held-out points from the rest of the table; its limit
  is a p95 error of 0.2: decode p95 0.019, p50 0.008 (passed), prefill p95 0.265, p50 0.043 (failed). Beyond the
  limit, measured against predicted: batch 4, 5 new and 3840 cached tokens, `PIECEWISE`, 6.08 ms against 4.57
  ms; batch 4, 5 new and 0 cached tokens, `PIECEWISE`, 6.23 ms against 7.70 ms; batch 3, 3 new and 192 cached
  tokens, `FULL`, 3.49 ms against 4.59 ms. The time of a prefill step with up to 8 new tokens has steps of its
  own (median [lowest, highest]): one new token each, cached prefix: `FULL`, 3.5 ms [3.2, 4.0]; one new token
  each, no cached prefix: `PIECEWISE`, 8.1 ms [7.3, 8.2]; more new tokens: `PIECEWISE`, 6.1 ms [5.9, 14.7]. The
  table has no column that separates these groups, and the held-out points lie in them or beside them, so the
  prediction mixes both sides.

## Stops and budgets (G6)

| Start | Exit | Status | Reason | Rows | Released | Signal to exit, s |
| --- | --- | --- | --- | --- | --- | --- |
| g6-stop-hold | 65 | failed | `stopped` | 0 of - | no | 13.0 |
| g6-stop-sweep | 65 | failed | `stopped` | 39 of 412 | after 36.2 s | 12.6 |
| g6-budget-before-go | 66 | partial | `timeout` | 0 of 412 | no | - |
| g6-budget-sweep | 66 | partial | `timeout` | 203 of 412 | after 36.2 s | - |
| g6-invalid-clock | 65 | failed | `vllm:gpu_timing_invalid` | 295 of 412 | after 35.8 s | - |

`g6-invalid-clock` ran a test subclass of the benchmark scheduler that leaves the iteration details off one
step, so that vLLM does not time it.

## The MoE cell in both launchers (G4)

Two starts of each launcher on the same engine arguments, with prefix caching on and a text dataset: points,
prompts, warm-up state and sample reduction are equal in all four (91 points).
- `FULL`, 91 points: new / old 1.0005 [0.9978, 1.0032], same. Single points: 1.001 [0.835, 1.022].
- Points with a step longer than 40 ms on either clock: 8 and 8 in the old runs (the same points), 0 and 0 in
  the new ones. Every other step takes less than 20 ms. In six of the eight points only the first step paused,
  which is not published. In two (batch 16 with 64 and with 16,384 cached tokens) the published GPU time of the
  old runs is about 50 ms, against 4 to 5 ms in the new ones. This fits the garbage collection of the engine
  process: the earlier launcher kept an index list for every prompt it used once. These runs did not record the
  collector itself.

## The two clocks

Every step of a GPU-timed start also has its host time. Ratio of the GPU time to the host time of the same step,
median [10th, 90th percentile] over the points. Prefill runs with synchronous scheduling in all of these starts.

| Starts | Prefill | Decode | Decode, median GPU time |
| --- | --- | --- | --- |
| `Qwen/Qwen3-4B` by hand, decode async (G1, new) | 0.978 [0.974, 0.983] | 1.006 [0.999, 1.013] | 11.45 ms |
| `Qwen/Qwen3-0.6B` cells, decode async (g8-guided-declared) | 0.952 [0.942, 0.972] | 1.010 [1.002, 1.027] | 2.52 ms |
| `Qwen/Qwen3-0.6B` cells, decode synchronous for the memory observation (g7-guided-pending) | 0.950 [0.922, 0.972] | 0.876 [0.835, 0.890] | 3.14 ms |
| `Qwen/Qwen3-0.6B` cells on vLLM 0.36.0, decode async (g3-vllm036) | 0.951 [0.929, 0.972] | 1.007 [0.985, 1.015] | 2.62 ms |

## Starts

`p50` is the median time of a step over the points of the start, on the clock that it publishes.

| Start | vLLM | Points | Clock | p50, ms | Exit | Seconds | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| g1-warm-prefill | 0.35.0 | 337 | gpu | 12.86 | 0 | 68.1 | passed |
| g1-prefill-b1-old1 | 0.35.0 | 337 | gpu | 12.96 | 0 | 68.1 | passed |
| g1-prefill-b1-new1 | 0.35.0 | 337 | gpu | 12.83 | 0 | 68.1 | passed |
| g1-prefill-b1-new2 | 0.35.0 | 337 | gpu | 12.85 | 0 | 68.1 | passed |
| g1-prefill-b1-old2 | 0.35.0 | 337 | gpu | 12.83 | 0 | 67.1 | passed |
| g1-warm-decode | 0.35.0 | 162 | gpu | 11.46 | 0 | 58.1 | passed |
| g1-decode-b1-old1 | 0.35.0 | 162 | gpu | 11.45 | 0 | 57.1 | passed |
| g1-decode-b1-new1 | 0.35.0 | 162 | gpu | 11.45 | 0 | 58.1 | passed |
| g1-decode-b1-new2 | 0.35.0 | 162 | gpu | 11.45 | 0 | 58.1 | passed |
| g1-decode-b1-old2 | 0.35.0 | 162 | gpu | 11.45 | 0 | 58.1 | passed |
| g1-prefill-b2-old1 | 0.35.0 | 337 | gpu | 12.82 | 0 | 67.1 | passed |
| g1-prefill-b2-new1 | 0.35.0 | 337 | gpu | 12.83 | 0 | 68.1 | passed |
| g1-prefill-b2-new2 | 0.35.0 | 337 | gpu | 12.84 | 0 | 68.1 | passed |
| g1-prefill-b2-old2 | 0.35.0 | 337 | gpu | 12.83 | 0 | 67.1 | passed |
| g1-decode-b2-old1 | 0.35.0 | 162 | gpu | 11.45 | 0 | 58.1 | passed |
| g1-decode-b2-new1 | 0.35.0 | 162 | gpu | 11.46 | 0 | 58.1 | passed |
| g1-decode-b2-new2 | 0.35.0 | 162 | gpu | 11.46 | 0 | 58.1 | passed |
| g1-decode-b2-old2 | 0.35.0 | 162 | gpu | 11.45 | 0 | 58.1 | passed |
| g2-host-clock:prefill | 0.35.0 | 271 | host | 6.25 | 0 | 93.1 | passed |
| g2-host-clock:decode | 0.35.0 | 83 | host | 2.51 | 0 | 89.1 | passed |
| g3-vllm033:prefill | 0.33.0 | 361 | host | 7.20 | 0 | 142.1 | passed |
| g3-vllm033:decode | 0.33.0 | 83 | host | 2.69 | 0 | 136.1 | passed |
| g3-vllm034:prefill | 0.34.0 | 271 | host | 6.50 | 0 | 99.1 | passed |
| g3-vllm034:decode | 0.34.0 | 83 | host | 2.50 | 0 | 93.1 | passed |
| g3-vllm036:prefill | 0.36.0 | 271 | gpu | 6.20 | 0 | 95.1 | passed |
| g3-vllm036:decode | 0.36.0 | 83 | gpu | 2.62 | 0 | 90.1 | passed |
| g4-moe-cell:decode | 0.35.0 | 91 | gpu | 3.42 | 0 | 115.1 | passed |
| g4-moe-real-old1 | 0.35.0 | 91 | gpu | 3.48 | 0 | 59.1 | passed |
| g4-moe-real-new1 | 0.35.0 | 91 | gpu | 3.37 | 0 | 61.1 | passed |
| g4-moe-real-new2 | 0.35.0 | 91 | gpu | 3.42 | 0 | 62.1 | passed |
| g4-moe-real-old2 | 0.35.0 | 91 | gpu | 3.41 | 0 | 59.1 | passed |
| g5-hybrid:prefill | 0.35.0 | 226 | gpu | 17.15 | 0 | 200.1 | passed |
| g5-hybrid:decode | 0.35.0 | 91 | gpu | 3.06 | 0 | 186.1 | passed |
| g6-stop-hold | 0.35.0 | 0 | - | - | 65 | 49.1 | passed |
| g6-stop-sweep | 0.35.0 | 39 of 412 | gpu | 10.83 | 65 | 51.1 | passed |
| g6-budget-before-go | 0.35.0 | 0 of 412 | gpu | - | 66 | 49.1 | passed |
| g6-budget-sweep | 0.35.0 | 203 of 412 | gpu | 10.99 | 66 | 57.1 | passed |
| g6-invalid-clock | 0.35.0 | 295 of 412 | gpu | 10.93 | 65 | 53.1 | passed |
| g7-guided-pending:smoke-prefill | 0.35.0 | 4 | gpu | 9.37 | 0 | 88.1 | passed |
| g7-guided-pending:smoke-decode | 0.35.0 | 4 | gpu | 3.09 | 0 | 90.1 | passed |
| g7-guided-pending:prefill | 0.35.0 | 271 | gpu | 6.24 | 0 | 96.1 | passed |
| g7-guided-pending:decode | 0.35.0 | 83 | gpu | 3.13 | 0 | 83.1 | passed |
| g7-guided-pending:prefill-repeat-1 | 0.35.0 | 271 | gpu | 6.16 | 0 | 96.1 | passed |
| g7-guided-pending:prefill-repeat-2 | 0.35.0 | 271 | gpu | 6.04 | 0 | 87.1 | passed |
| g7-guided-pending:decode-repeat-1 | 0.35.0 | 83 | gpu | 3.13 | 0 | 90.1 | passed |
| g7-guided-pending:decode-repeat-2 | 0.35.0 | 83 | gpu | 3.16 | 0 | 90.1 | passed |
| g8-guided-declared:smoke-prefill | 0.35.0 | 4 | gpu | 9.06 | 0 | 81.1 | passed |
| g8-guided-declared:smoke-decode | 0.35.0 | 4 | gpu | 2.53 | 0 | 87.1 | passed |
| g8-guided-declared:prefill | 0.35.0 | 271 | gpu | 6.17 | 0 | 94.1 | passed |
| g8-guided-declared:decode | 0.35.0 | 83 | gpu | 2.52 | 0 | 90.1 | passed |
| g8-points-file:prefill | 0.35.0 | 3 | gpu | 11.36 | 0 | 89.1 | passed |
| g8-points-file:decode | 0.35.0 | 3 | gpu | 2.53 | 0 | 89.1 | passed |

## Limits

One GPU, one rank, small models. Not run here: attention DP and tensor parallelism above 1, a stock vLLM
container image, real Kubernetes and Slurm.

## Reproduce

A start by hand, from `python/aisim`; the request file of every start is in the raw folders:

```bash
<vllm python> collector/fpm_forward/runtime/vllmbench_launcher.py --request request.json -- <vLLM arguments>
AISIM_VLLMBENCH_GPU_TEST=1 <vllm python> -m pytest --noconftest -o addopts="" --strict-markers \
    tests/e2e/collector/test_fpm_vllmbench_gpu.py
```
