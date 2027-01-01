<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Runtime memory observation in the vLLM launcher

> **History.** These runs of December 2026 used an earlier launcher, which wrote result
> version 2. The runs of today's launcher are in
> [the record of January 2027](../fpm_vllmbench_selfbench_api_20270101/README.md), which
> did not repeat the comparison of synchronous and async scheduling.

AISim's vLLM launcher runs the memory and execution observers of the collector since
`collector/fpm_forward/runtime/fpm_memory_vllmbench_scheduler.py`. These runs of
28 December 2026 answer three questions: does a profile with pending memory go from
an empty directory to a prediction with the default producer, do the observers
change the timings, and what does the synchronous scheduling of a memory
observation do to them. `runs.json` holds the engine settings, the records, the
percentiles, the runtime file hashes and the sha256 of every rank file. The raw
directories are kept in a private working copy.

## Setup

| | |
| --- | --- |
| GPU | One RTX 6000 Ada (48 GB) of a workstation, driver 610.43.02. The host ran other CPU work during parts of the runs. |
| Runtime | vLLM 0.35.0 with torch 2.14.0+cu130 in a virtual environment, no Dynamo installed. |
| Models | `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`, and `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c` for the scheduling comparison. BF16 weights and KV cache, TP 1. |
| Engine limits | 1,024 tokens of context, 256 batched tokens, 16 sequences, KV blocks of 64 tokens, vLLM's own CUDA graph sizes, worker in a process of its own (`mp`). GPU memory fraction 0.45 in the collector cells and 0.6 in the launcher runs by hand. |
| Workload | The launcher's generated grid with synthetic prompts: 271 prefill and 83 decode points, one measured step per point. Decode runs without prefix caching. |
| Warm-up | Five global warm-up iterations, discarded. |
| Timed region | `gpu_time`: vLLM's CUDA-event interval of the model step. `wall_time`: the scheduler's host-clock interval. One rank. |
| Collector cells | The guided flow with the request of the [earlier record](../fpm_vllmbench_gpu_timing_20261210/README.md#collector-cells-guided-onboarding-without-dynamo) and its stand-ins for Slurm and the image, once without and once with the four memory values. |
| GPU time | 277 s for the four formal cells and 430 s for the six launcher runs by hand (wall seconds on one GPU, model load included). Smoke cells, the repeated launch below and earlier passes are not counted. |

Percentiles are the sorted value at index `int(p * (n - 1))`.

## Pending memory from collection to prediction

The request named neither a vLLM version nor a memory value. Smoke, the formal run,
`onboard finalize` and `aisim predict` each ended with exit code 0.

| Formal cell | Points | Pool blocks | Free at the start | Allocated bytes | KV cache in vLLM's log |
| --- | --- | --- | --- | --- | --- |
| Prefill | 271 | 2,912 | 2,911 | 21,374,173,184 | 186,368 tokens |
| Decode | 83 | 2,912 | 2,911 | 21,374,173,184 | 186,368 tokens |

- vLLM's own figure is the pool of the record: 2,912 blocks of 64 tokens.
- The finalized profile holds `kv_cache_bytes` 21,366,833,152: 2,911 usable blocks at
  7,340,032 bytes each.
- All 354 points carry `gpu_time`.
- `onboard validate-collection`: `point_validity` and `execution` are `passed`.
  `execution` was `incomplete` for every cell of this producer before. A repeated
  prefill launch is `comparable` with its source at all 271 points, where no
  repetition of this producer was before. `repeatability` is `failed`: one of the ten
  launches ran, and points of it are more than 5% away from the source.
  `interpolation` is `failed`, as for the earlier campaigns of this model.

## The observers and the timings

A cell with declared memory runs the execution observers alone and keeps async
decode. Against a campaign of the same request on the same day, before the launcher
had observers, the decode `gpu_time` of the 83 points has the ratio 0.999
[0.993, 1.003] (median, 10th and 90th percentile) and `wall_time` 0.998
[0.969, 1.027].

## Synchronous against asynchronous decode

A collection that observes memory passes `--no-async-scheduling` to its decode cell,
for either producer. A decode cell that observes none runs vLLM's default, async
scheduling. The launcher ran the same 83 decode points with and without that flag,
without observers.

| Model | `gpu_time`, sync minus async (ms) | `gpu_time`, sync / async | `wall_time`, sync / async |
| --- | --- | --- | --- |
| Qwen3-0.6B, first pair | 0.567 [-0.519, 0.676] | 1.230 [0.855, 1.271] | 1.429 [0.978, 1.685] |
| Qwen3-0.6B, second pair | 0.538 [0.499, 0.651] | 1.208 [1.108, 1.262] | 1.420 [1.038, 1.553] |
| Qwen3-4B | 0.626 [0.587, 0.786] | 1.056 [1.052, 1.071] | 1.115 [1.096, 1.170] |

A synchronous step reads about 0.6 ms longer on the GPU clock for both models, so
the share falls as the step grows. A likely reason, not traced here, is that the
GPU is idle when a synchronous step starts and waits for the host to submit it.

To repeat a run, start `runtime/vllmbench_launcher.py` with `--benchmark-mode decode
--benchmark-timing-source cuda-event --benchmark-warmup-iterations 5` and the limits
of the setup table, with and without `--no-async-scheduling`.

## Limits

One GPU, one rank, two small dense models and one vLLM release. Not run: attention
DP and TP above 1 with the observers, vLLM 0.33.0, a MoE model, a stock vLLM
container image, real Slurm and Kubernetes.
