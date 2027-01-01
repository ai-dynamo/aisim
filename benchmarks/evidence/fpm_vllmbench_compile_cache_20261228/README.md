<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The compiled model of the vLLM launcher across runs

> **History.** These runs of December 2026 used an earlier launcher, which wrote result
> version 2. The runs of today's launcher are in
> [the record of January 2027](../fpm_vllmbench_selfbench_api_20270101/README.md).

vLLM hashes the entries of `additional_config` into the key of its compile cache and
of its FlashInfer autotune cache. The launcher's benchmark config was such an entry,
so a run with another output path or other points compiled the same engine again.
It is an attribute now (`BenchmarkAdditionalConfig` in
`collector/fpm_forward/runtime/vllmbench_points.py`, as in
[ai-dynamo/dynamo#21153](https://github.com/ai-dynamo/dynamo/pull/21153)). These runs of
28 December 2026 show what that changes. [`runs.json`](runs.json) holds the engine
settings that each rank file reports, the percentiles, the sha256 of the runtime files
before and after the change and of every rank file. The raw directories are kept in a
private working copy.

## Setup

| | |
| --- | --- |
| GPU | One RTX 6000 Ada (48 GB) of a workstation, driver 610.43.02. The host ran other CPU work during parts of the runs. |
| Runtime | vLLM 0.35.0 with torch 2.14.0+cu130, no Dynamo installed. |
| Launcher runs | `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c`, BF16 weights and KV cache, TP 1, 1,024 tokens of context, 256 batched tokens, 16 sequences, KV blocks of 64 tokens, prefix caching on, async scheduling on, `FULL_AND_PIECEWISE` CUDA graphs at vLLM's own sizes (up to 32), GPU memory fraction 0.6, `cuda-event` timing, worker in a process of its own (`mp`). Every run has an output path of its own; the three runs before the change share one empty `VLLM_CACHE_ROOT`, the four after it another. |
| Guided flow | `Qwen/Qwen3-0.6B` with pending memory, the request and the stand-ins of the [memory observation record](../fpm_vllmbench_memory_observation_20261228/README.md), and an empty cache directory mounted into every cell. |
| Workload | The launcher's generated grid with synthetic prompts: 271 prefill and 83 decode points. Five global warm-up iterations, discarded. |
| Timed region | `gpu_time`: vLLM's CUDA-event interval of the model step. One rank, one measured step per point. |
| GPU time | 417 s for the seven launcher runs, from the first to the last line of vLLM's log, model load included; 124 s for the two formal cells of the guided flow. Its smoke cells, the repeated launch, the GPU tests and one earlier pass of the runs after the change are not counted. |

## Launcher runs with one cache directory

| Runtime files | Run | `torch.compile` in vLLM's log | KV blocks |
| --- | --- | --- | --- |
| Before | Decode | 18.61 s | 2,272 |
| Before | Decode, another output path | 19.27 s | 2,272 |
| Before | Prefill | 17.94 s | 2,272 |
| After | Decode | 18.09 s | 2,272 |
| After | Decode, another output path | 0.46 s | 2,344 |
| After | Prefill | 0.47 s | 2,344 |
| After | Decode, a third path | 0.40 s | 2,344 |

- After the change the first run compiles and every later one loads its model, also in
  the other mode.
- The decode timings do not depend on it. Over the 83 points, `gpu_time` of the two
  runs that loaded the model against the one that compiled it has the ratio 1.000
  [0.999, 1.002] and 1.001 [1.000, 1.002] (median, 10th and 90th percentile: the sorted
  value at index `int(p * (n - 1))`). The compiling run against the first decode run
  before the change: 1.001 [0.999, 1.002].
- Prefill shows no shift either, at a much lower precision: 0.995 [0.853, 1.389] over
  271 points for the run that loaded the model against the one before the change that
  compiled it. Single prefill steps read long now and then on this host, in any run.
- **The KV cache is larger in a launch that loads the model**, here by 72 blocks (3.2%):
  vLLM's log says 20.83 GiB available for it, and 20.13 GiB in the launch that
  compiled. This is not new: the
  [second pass](../fpm_vllmbench_gpu_timing_20261210/README.md#the-host-during-these-runs)
  of an earlier matrix met it with equal output paths.

## Guided flow with an empty cache

| Launch | Model | KV blocks |
| --- | --- | --- |
| Smoke, prefill | Compiled in 16.22 s | 2,880 |
| Smoke, decode | Loaded in 0.94 s | 2,912 |
| Formal, prefill | Loaded in 1.01 s | 2,912 |
| Formal, decode | Loaded in 1.01 s | 2,912 |
| Repeated prefill launch of `onboard validate-collection` | Loaded in 0.97 s | 2,912 |

The campaign left one compiled model in the cache. The formal cells and the repeated
launch have the same number of KV blocks, so all 271 repeated points are `comparable`
with their source: the two launches ran the same engine. That says nothing about their
times: `gpu_time` of the repeated launch against its source is 1.010 [0.940, 1.102],
and 101 points differ by more than the 5% that the gate allows. In an earlier pass of
this flow, on files that differ only in the rule for `--device-ids` and Ray, the
repeated launch read slower at every point, by 61% at the median, although it loaded the
model too. The run directories of that pass were not kept and the cause was not traced; the
[earlier record](../fpm_vllmbench_gpu_timing_20261210/README.md#the-host-during-these-runs)
met long host-driven steps on this workstation as well. `onboard validate-collection`
ended `failed` both times: `execution` and `point_validity` are `passed`,
`repeatability` is `failed` after one of ten launches, and `interpolation` is `failed`,
as for the earlier campaigns of this model.

Before the change the key of a formal cell differed from that of the
smoke cell, whose points are others, and equalled that of its repetition. The
[quality gates of December 10](../fpm_vllmbench_gpu_timing_20261210/README.md#collection-quality-gates)
fit that: 2,880 blocks in the source cells, 2,912 in all repetitions, and
`runtime_identity differs` in the report.

To repeat a run, start it twice with two output paths and one `VLLM_CACHE_ROOT`:

```bash
HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=<empty directory> <vllm python> \
    collector/fpm_forward/runtime/vllmbench_launcher.py --model <Qwen3-4B snapshot> \
    --gpu-memory-utilization 0.6 --kv-cache-dtype bfloat16 --max-model-len 1024 \
    --max-num-batched-tokens 256 --max-num-seqs 16 --benchmark-mode decode \
    --benchmark-warmup-iterations 5 --benchmark-timing-source cuda-event \
    --benchmark-output-path <directory of the run>/benchmark.json
```

## Limits

One GPU, one rank, two small dense models, vLLM 0.35.0. That the keys are equal is
checked by a unit test on vLLM 0.35.0 and 0.34.0. Not run: attention DP and TP above 1
on these files, a model whose kernels FlashInfer tunes, two launches that compile into
one directory at the same time, and a run that picks its GPUs with `--device-ids` or
runs on Ray, which keeps the output path in the key.
