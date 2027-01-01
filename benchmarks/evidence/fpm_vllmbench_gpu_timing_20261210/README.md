<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# vLLM self-benchmark with GPU iteration timing

> **History.** These runs of December 2026 used an earlier launcher, which wrote result
> version 2 and had no request file. Its files are at commit
> [`3562357aa`](https://github.com/ai-dynamo/aisim/tree/3562357aa810c79e658fd74af8e8a35167f5da47/python/aisim/collector/fpm_forward/runtime),
> and the paths, tests and options named below are those of that commit. The runs of
> today's launcher are in [the record of January 2027](../fpm_vllmbench_selfbench_api_20270101/README.md).
> This one still holds the only runs on two GPUs, and the comparison with Dynamo's worker.

AISim's vLLM self-benchmark (`collector/fpm_forward/runtime/vllmbench_*.py`) records
two times for every measured model step: the host clock of the scheduler
(`wall_time`, as Dynamo's self-benchmark does) and, on vLLM 0.35.0 and later, the
time between vLLM's two CUDA events around the step (`gpu_time`). This folder holds
what eight groups of runs of 10 and 11 December 2026 show about the two clocks and
about the benchmark itself:

| Group | Runs | Where | Sections |
| --- | --- | --- | --- |
| Launcher runs by hand | 16 | One workstation GPU | [Setup](#setup) to [Host reader](#host-reader) |
| Collector cells | 14 | The same GPU, in cells that the collector rendered and started | [Collector cells](#collector-cells-guided-onboarding-without-dynamo) |
| Two GPUs | 43 | One cluster node with two GPUs: attention DP with two ranks, tensor parallelism 2 | [Two GPUs](#two-gpus-attention-dp-and-tensor-parallelism) |
| Parity and host clock | 42 | The workstation GPU: Dynamo's vLLM worker and the launcher on the same flags | [Parity](#parity-with-dynamos-worker-and-the-host-clock-of-a-decode-point) |
| Second intermediate state | 16 | The workstation GPU, with the runtime state `second-intermediate-tree`: 10 launcher runs by hand and 6 collector cells | [Matrix on the second intermediate state](#matrix-on-the-second-intermediate-state) |
| Two GPUs, second allocation | 54 | Two GPUs of the same kind of node, with the runtime state `second-intermediate-tree` | [Two GPUs on the later states](#two-gpus-on-the-later-states) |
| Final tree | 18 | The workstation GPU, with the runtime state `final-tree`: 12 launcher runs by hand and 6 collector cells | [Final-tree matrix](#final-tree-matrix) |
| Two GPUs, third allocation | 74 | Two GPUs of another node of the same kind, with the runtime state `final-tree` | [Two GPUs on the later states](#two-gpus-on-the-later-states) |

It is evidence for the mechanism, not a performance table: the models are small,
the grids are small, the workstation ran other CPU work during most of its
runs, and the nodes of the two later allocations were shared. The first four
groups loaded earlier states of the runtime files and the next two the state
`second-intermediate-tree`; the last two loaded `final-tree`, the last state of
the files that this record ran.
[Code identity, raw runs and GPU time](#code-identity-raw-runs-and-gpu-time) says
which runtime files each group loaded and where the run directories are. A
statement is a measurement of these runs unless it says that it was read in source
or is inferred. The first nine items below are about the 16 launcher runs by hand.

- **The launcher finishes real runs.** Prefill, decode and aggregated mode end with
  exit code 0, a valid rank file, a merged file and the worker-probe sidecar, on the
  host clock and with GPU timing, and leave no process on the GPU.
- **Every recorded sample gets the record of its own step.** With `auto` and
  `cuda-event` every sample of every point carries `gpu_time`; with `host` none
  does. The tracker paired all 1,455 steps of the seven complete GPU-timed runs, and
  for all 1,078 recorded samples the worker's iteration index equals the scheduler's
  count of non-empty steps.
- **Records are at most two steps late, and one flush step is enough.** 57% of the
  records rode their own step's output, 37% the next output and 6% the one after.
  A point whose records were not all there took exactly one flush step, a
  one-token request; no point took two.
- **Waiting costs 9 to 15 ms for a point that waits** (10 to 15 ms in the Qwen
  runs). That is 0.2 s of a 151-point prefill run and 0.6 to 0.8 s of a 75-point
  decode run.
- **Prefill: the two clocks agree.** `gpu_time` is 3 to 4% below `wall_time`
  (median ratio 0.96, 0.4 to 0.7 ms).
- **Decode: with vLLM's in-process executor the host clock of a point's last step
  is short.** These 16 runs name no executor, so vLLM used its default for one
  worker, `UniProcExecutor`. Without a CUDA graph (batch 9 to 16 here) the host
  clock reports 0.4 to 1.0 ms for a step whose CUDA events are 12 to 16 ms apart.
  With a CUDA graph the two agree within microseconds at the median of one run; in
  that run and in f-decode-cuda single points are short by a factor of up to 4.9,
  in f-decode-auto-r3 two points by factors of 9.2 and 13.6, and the median of
  another run by a factor of two.
- **`gpu_time` repeats better.** Over three repeats of the decode run the median
  spread of a CUDA-graph point is 1.0% for `gpu_time` and 39% for `wall_time`.
  Seven of these 56 points still differ by half or more on `gpu_time`, and 22 on
  `wall_time`.
- **Invalid timing is contained.** A run whose step-to-record pairing was broken on
  purpose ends on the host clock with `gpu_timing.status: invalid` under `auto` and
  fails with exit code 65 under `cuda-event`.
- **vLLM 0.34.0 runs on the host clock** (`vllm_version_below_0.35.0`), and
  `cuda-event` is refused there with exit code 64.
- **The short reading belongs to the executor, not to the port, the load or the
  number of workers.** It concerns the last non-empty step of a point, after which
  nothing is submitted; the missing time is at most the time the engine thread
  took to submit that step (825 of 825 points); Dynamo's own worker shows the
  same on the same flags; and with the worker in a process of its own
  (`--distributed-executor-backend mp`, TP 2 or two DP ranks) the two clocks agree
  within 0.05 ms on a quiet node, also without a CUDA graph
  ([parity section](#parity-with-dynamos-worker-and-the-host-clock-of-a-decode-point),
  [two GPUs](#the-two-clocks-with-and-without-worker-processes)). Every vLLM cell
  that the collector renders passes `--distributed-executor-backend mp`, so
  collector cells are not affected. `gpu_time` is not affected.
- **Collector cells run without Dynamo.** Guided onboarding with the default
  producer went from an empty directory to a published table in 14 cells that the
  collector rendered and started itself, in containers without a Dynamo package:
  354 rows under `vllm_selfbench_ar_model_step_cuda_v1`, which the perf model loads
  and prices exactly at every measured point and Replay uses. In these cells (worker
  in its own process, every decode batch in a CUDA graph) the decode host clock
  agrees with `gpu_time` within 4%.
- **Attention DP and tensor parallelism 2 run on real engines.** On two NVIDIA
  L40S a MoE model with two DP ranks finishes decode, prefill and aggregated mode
  with `auto`, `cuda-event` and `host`, and decode and aggregated mode with
  expert parallelism. In all 12 complete GPU-timed two-rank runs every rank took exactly one
  flush step per point, the two ranks issued the same steps, and every group's
  `gpu_time` is the larger rank value. Records also arrive with dummy batches,
  and a fault on one rank puts both ranks on the host clock. These are the runs
  of the first allocation, on the state `intermediate-tree`.
- **The launcher runs the benchmark of Dynamo's worker.** In 22 pairs of a run of
  Dynamo's vLLM worker and a launcher run on the same flags, over eight kinds of
  block, the points, digests, prompts, sample counts and reductions are equal. The
  host `wall_time` of the two agrees within the run-to-run spread of the
  workstation. The launcher runs of this group loaded the runtime state
  `intermediate-tree`, eight of them with the tracer lines; Dynamo's worker was
  not run again on a later state.
- **The final state of the runtime files ran on one GPU.** In a matrix of 12
  launcher runs and 6 collector cells on the state `final-tree`
  ([Final-tree matrix](#final-tree-matrix)), the launcher starts the worker in a
  process of its own unless the command names an executor, and the host clock of
  a decode step then agrees with `gpu_time` within 0.06 ms at the median of a
  run, also without a CUDA graph; with `uni` named the launcher warns and the
  host clock reads 0.31 to 0.78 ms for steps of about 12.5 ms. A flush step
  takes no forward index, so two runs of one grid number their samples alike on
  either clock and on vLLM 0.34.0. A stop of the launcher alone ends the sweep
  at once with a failed rank file. Guided onboarding goes from an empty
  directory to a published table of 354 rows that the perf model prices at
  every measured point and Replay uses. During these runs the steps that the
  host drives read long now and then on both clocks, so single points spread
  much more between two runs than the two clocks differ in one; in three
  control runs a long step went with a low clock frequency of the core that the
  worker's thread ran on
  ([The host during these runs](#the-host-during-these-runs)).
- **The final state ran with two ranks.** In 74 launcher runs on two L40S of
  another node ([Two GPUs on the later states](#two-gpus-on-the-later-states))
  the base matrix and the runs with expert parallelism finish; in all 19
  complete GPU-timed two-rank runs every rank took one flush step per point, the
  ranks issued the same steps and every group holds the larger rank value; a
  rank leaves a wait in its second scheduler pass; a stop of the launcher
  writes failed rank files 0.02 to 0.03 s after the signal. A group whose ranks
  differ in GPU timing from the start, made with a scratch subclass, ran every
  point on the host clock under `auto`: both rank files say
  `gpu_timing.status: unavailable`, the launcher merged them and ended with
  exit code 0, and the collector's reader published them on the host clock.
  Under `cuda-event` the rank without GPU timing left its own failed rank file
  and the launcher named it. Tensor parallelism 2 ran with vLLM's default
  all-reduce backends on this node; on the node of the second allocation the
  engine had stalled with them.
- **Not covered here:** attention DP with more than two ranks, on several nodes, or
  together with tensor parallelism above 1; a DP cell as the collector renders it
  (the DP runs are launcher runs by hand with vLLM's default scheduling, so no DP
  prefill run had `--no-async-scheduling`); a DP decode step without a CUDA graph;
  a stock vLLM container image (every run used the vLLM package in a virtual
  environment); the Kubernetes executor and a real Slurm allocation for a
  collector cell; vLLM releases other than 0.34.0 and 0.35.0, and 0.34.0 with
  more than one worker; the comparison with Dynamo's worker on a state later
  than `intermediate-tree`
  ([limits of the final-tree runs](#limits-of-the-final-tree-runs),
  [limits of the later two-GPU runs](#limits-of-the-later-two-gpu-runs)).

## Setup

| | |
| --- | --- |
| Hardware | One NVIDIA RTX 6000 Ada Generation (49,140 MiB), driver 610.43.02. One engine at a time |
| Host | Linux 7.0.0-42, 24 CPUs. Load average about 10 when it was read during the runs: other test jobs and a system scanner ran on the same CPUs. The load was not recorded per run |
| Runtime | vLLM 0.35.0 (`4cc0dd4cb95e7cbe783e2532778520cfda95b914`) and vLLM 0.34.0, each in its own virtual environment; torch 2.14.0+cu130, CUDA 13.0, Python 3.12.3 |
| Benchmark code | The working tree of 10 December 2026 on AISim `09d0f807d2fabe1ef323c3003000f4251a57d031`. The `vllmbench_*` files were not committed, and no copy or sha256 of them was kept for these 16 runs ([code identity](#code-identity-raw-runs-and-gpu-time)) |
| Model, main runs | `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`, bfloat16, from the local cache (`HF_HUB_OFFLINE=1`) |
| Model, MoE run | `ibm-granite/granite-3.1-1b-a400m-instruct` at `0da7a48b0276d500ce5922fd2b33944091fc6c09`, 32 experts, bfloat16 |
| Parallelism | TP 1, PP 1, DP 1, prefill and decode context parallelism 1, no expert parallelism, no speculative decoding (as the rank files record) |
| KV cache | `cache_dtype: auto`, which the engine resolved to bfloat16 for its one KV group (as the rank files record) |
| Engine limits, Qwen | 16 sequences, 128 batched tokens, 512 tokens of context, KV block 64 tokens, 2,888 KV blocks, prefix caching on, async scheduling on. The batch queue of two is read from vLLM's source (`VllmConfig.max_concurrent_batches`), not from the run files |
| Engine limits, MoE | 16 sequences, 2,048 batched tokens, 2,048 tokens of context, 6,288 KV blocks |
| CUDA graphs | Requested capture sizes 1, 2, 4, 8; resolved mode `FULL_AND_PIECEWISE` (decode `FULL`, prefill `PIECEWISE`). Every sample records the mode it ran in: decode batches of 9 to 16 ran without a graph (`NONE`) |
| Attention backend | Qwen runs: `FLASH_ATTN` on every layer (worker-probe sidecar). FlashInfer kernels were not installed |
| Executor | vLLM's in-process executor (`UniProcExecutor`): the engine thread itself submits the model step. It is vLLM's default for one worker when no `--distributed-executor-backend` is given, and no command of these runs gives one. Read from vLLM's source (`ParallelConfig` selects `uni` for a world size of one); the files of these runs do not record the executor, and their logs hold no line of the multi-process executor. A collector cell passes `--distributed-executor-backend mp` |

The engine flags are those of Dynamo's GPU test of the self-benchmark
(`tests/vllm_self_benchmark/test_self_benchmark_gpu.py`); [`runs.json.gz`](runs.json.gz)
has every command line.

## Workload and measurement

| | |
| --- | --- |
| Points | The benchmark's generated grid, synthetic prompts (`salted_random`, content seed 0). Qwen: 151 prefill points (1 to 4 requests, 1 to 128 new tokens, 0 to 1,792 cached tokens) and 75 decode points (1 to 16 requests, 2 to 8,160 context tokens). MoE: 9 decode points |
| Warm-up | `--benchmark-warmup-iterations 2`: one 256-token prefill in two chunks and one decode step before the sweep. The benchmark's eager-shape replicas (five prefill points and two decode points in the Qwen grid) run first in their sweep. All are discarded. Graph capture is part of the engine start |
| Cache state | Prefix cache on. The 121 prefill points that read cached tokens use the benchmark's synthetic prefix blocks (`fake_prefix`). Decode points of the dense model use synthetic KV (`skip:dense_model_content_insensitive`); the MoE run uses real KV from ShareGPT text for four points |
| `wall_time` | Host clock of the EngineCore process. Prefill: from the return of `schedule()` to the arrival of the step's output. Decode: the steady step after the admission step, as the interval between the two outputs |
| `gpu_time` | `elapsed_ms / 1000` of vLLM's iteration record: a CUDA event before `Worker.execute_model` to one after `Worker.sample_tokens` returns, on the output worker's stream. The time is the distance between the two events on that stream as the GPU reaches them, not a host interval. It includes the gaps in which the host submits the step and excludes scheduling and the wait for the output |
| Per point | One sample per prefill point. Admission and steady step per decode point, the steady step retained; three steady steps and their upper median for real-KV points |
| Ranks | One rank. `iteration_groups[].gpu_time` is the largest `gpu_time` of the ranks, which here is the one rank's |
| Statistics | Counts, median, 10th and 90th percentile, minimum and maximum over the points of a run. The percentiles of the sections up to [Host reader](#host-reader) are nearest-rank values: the value at index `int(p * n)`, counted from 0, of the sorted values, so that for 18 points the 90th percentile is the second-largest value. The later sections name their own rule. Values are `measured`; nothing is estimated |

## Runs

All runs are of 10 December 2026. `elapsed` is `timing.benchmark_elapsed_seconds`,
the sweep without the engine start; `wall` is the launcher process from start to
exit, which includes the model load, graph capture and the launcher's five-second
final wait.

| Run | vLLM | Mode | Timing source | Exit | Points | `gpu_timing` | elapsed s | wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f-prefill-host | 0.35.0 | prefill | host | 0 | 151 | unavailable (`disabled_by_flag`) | 3.14 | 105 |
| f-prefill-auto | 0.35.0 | prefill | auto | 0 | 151 | complete | 2.73 | 87 |
| f-decode-host | 0.35.0 | decode | host | 0 | 75 | unavailable (`disabled_by_flag`) | 1.37 | 78 |
| f-decode-auto | 0.35.0 | decode | auto | 0 | 75 | complete | 2.38 | 102 |
| f-agg-host | 0.35.0 | agg | host | 0 | 226 | unavailable (`disabled_by_flag`) | 3.61 | 84 |
| f-agg-auto | 0.35.0 | agg | auto | 0 | 226 | complete | 5.92 | 90 |
| f-decode-cuda | 0.35.0 | decode | cuda-event | 0 | 75 | complete | 2.02 | 82 |
| f-decode-auto-r2 | 0.35.0 | decode | auto | 0 | 75 | complete | 1.86 | 81 |
| f-decode-auto-r3 | 0.35.0 | decode | auto | 0 | 75 | complete | 2.25 | 86 |
| f-decode-host-r2 | 0.35.0 | decode | host | 0 | 75 | unavailable (`disabled_by_flag`) | 1.46 | 81 |
| i-decode-auto-details-off | 0.35.0 | decode | auto | 0 | 75 | invalid (`step_without_iteration_details:ordinal=7`) | 1.64 | 86 |
| i-decode-auto-issue-lost | 0.35.0 | decode | auto | 0 | 75 | invalid (`output_without_issued_step`) | 1.50 | 88 |
| i-decode-cuda-details-off | 0.35.0 | decode | cuda-event | 65 | 0 | invalid, run failed | | 76 |
| m-granite-decode-auto | 0.35.0 | decode, MoE | auto | 0 | 9 | complete | 15.7 | 108 |
| v034-agg-auto | 0.34.0 | agg | auto | 0 | 226 | unavailable (`vllm_version_below_0.35.0`) | 3.61 | 117 |
| v034-decode-cuda | 0.34.0 | decode | cuda-event | 64 | | refused before the engine build | | 9 |

Every run with exit code 0 left a rank file with `status: complete`, `valid: true`
and no skipped point, a merged file and the worker-probe sidecar. The launcher's
merge validated each rank file, with the GPU evidence where the status is
`complete`. No run printed one of vLLM's per-iteration log lines, and no run left a
process on the GPU. The two runs that had to fail left a failed rank file and no
merged file: the scheduler's own for exit code 65, the launcher's for 64.

One further launch, not among the 16, was stopped on purpose: SIGTERM 15 s into the
engine build ended the launcher 12 s later with exit code 65
(`stopped: signal SIGTERM`) and the launcher's failed rank file. It does not show
that a stop frees the GPU: the GPU held no process when the signal was sent and
none two seconds after the exit. The engine's log shows the model load starting
after the signal, and vLLM killing EngineCore five seconds after the signal. The
script of this case also counted, two seconds after the exit, the processes of
the whole workstation whose command line holds the launcher's file name or
`VLLM::EngineCore`, and printed 1. That count is not limited to the processes of
the run, and the process it counted was not identified. A stop during a point is
in the
[two-GPU section](#stop-during-a-point). A launcher that finishes exits 11 to 13 s
after it wrote the merged file: the engine shutdown and the five-second final
wait.

GPU time used: 1,358 s of launcher wall time on one GPU for the 16 runs (1,358
GPU-seconds, measured by the script that started each launcher). Of a run of about
85 s, 1.4 to 6 s are the sweep (15.7 s in the MoE run), 5 s the final wait and the
rest engine start and shutdown. The two failed runs are in the total (85 s). Seven
earlier runs of the bring-up, the stop case and the other groups of runs are
counted under [GPU time](#code-identity-raw-runs-and-gpu-time).

## Record delivery and flush steps

vLLM's worker hands out the record of a step with the first reply built after the
step's end event has completed. The lag below is the number of later steps whose
output came back before the record did. All non-empty steps of a run are counted:
warm-up, measured and flush steps.

| Run | Steps | Lag 0 | Lag 1 | Lag 2 | Points that waited | Flush steps | Wait s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| f-prefill-auto | 176 | 158 | 18 | 0 | 17 of 151 | 17 | 0.18 |
| f-decode-auto | 213 | 100 | 110 | 3 | 56 of 75 | 56 | 0.76 |
| f-agg-auto | 386 | 256 | 130 | 0 | 73 of 226 | 73 | 1.12 |
| f-decode-cuda | 213 | 100 | 82 | 31 | 56 of 75 | 56 | 0.66 |
| f-decode-auto-r2 | 213 | 99 | 68 | 46 | 56 of 75 | 56 | 0.58 |
| f-decode-auto-r3 | 212 | 100 | 111 | 1 | 55 of 75 | 55 | 0.71 |
| m-granite-decode-auto | 42 | 21 | 13 | 8 | 6 of 9 | 6 | 0.06 |

- No record was more than two steps late and none was lost. The tracker paired every
  step of every run, and every pairing passed the comparison of the record with the
  step's iteration details.
- A point is saved when the records of all its samples are there. Most prefill
  points had theirs at once, because the record of a prefill step usually rides
  its own output. A decode point's steady step usually has not.
- A waiting point took one flush step in all 319 cases. The flush step runs after
  the point's own requests are retired; by vLLM's source the measured step's end
  event has completed when the flush step's reply is built. The runs show the
  number of flush steps, not the event.
- A wait took 9 to 15 ms per point (the last column over the points that waited).
- A lag of two appears in the five decode-mode runs (1 to 46 records per run) and
  not in the aggregated run, although its 75 decode points are measured by the same
  admission step and steady step. In a decode point the steady step is scheduled
  while the admission step still runs (batch queue of two), so its reply can be
  built before the admission step's end event has completed. This reading of the
  cause follows vLLM's source; the runs show the lag, not its cause, and they do
  not show why the aggregated run has none.

## Cost of waiting

| Mode | Host-clock run, elapsed s | GPU-timed run, elapsed s | Waits s |
| --- | --- | --- | --- |
| prefill | 3.14 | 2.73 | 0.18 |
| decode | 1.37, 1.46 | 2.38, 1.86, 2.25, 2.02 (`cuda-event`) | 0.76, 0.58, 0.71, 0.66 |
| agg | 3.61 | 5.92 | 1.12 |

The decode sweep takes 0.4 to 1.0 s longer with GPU timing, of which 0.6 to 0.8 s
are waits. The prefill sweep is no slower; the difference between the two runs is
run-to-run variation. The aggregated sweep took 2.3 s longer in this pair, of which
1.1 s are waits: its prefill steps were slower in that run (median `wall_time`
14.4 ms against 11.5 ms in the host-clock run, which has no `gpu_time`; median
`gpu_time` 13.8 ms against 12.4 ms in f-prefill-auto). The launcher's wall time is
dominated by the engine start and shows no difference (78 to 105 s on either
clock).

## `wall_time` against `gpu_time`

One row per group of points: the ratio `gpu_time / wall_time` of the retained
estimates and the difference `wall_time - gpu_time`.

Prefill, run f-prefill-auto:

| Points | n | Ratio p10 / p50 / p90 | Difference ms, p10 / p50 / p90 | `wall_time` ms p50 | `gpu_time` ms p50 |
| --- | --- | --- | --- | --- | --- |
| up to 32 new tokens | 121 | 0.944 / 0.959 / 0.985 | 0.06 / 0.46 / 0.70 | 10.27 | 9.73 |
| 33 to 127 new tokens | 15 | 0.967 / 0.969 / 0.972 | 0.37 / 0.40 / 0.44 | 13.04 | 12.63 |
| 128 new tokens | 15 | 0.962 / 0.968 / 0.972 | 0.35 / 0.41 / 0.55 | 12.87 | 12.44 |

The prefill points of f-agg-auto give the same picture: median ratio 0.957, 0.964
and 0.960, median difference 0.69, 0.79 and 0.64 ms. The smallest ratio of a prefill
point is 0.835 and the largest difference 1.9 ms.

Decode with a CUDA graph (batch 1 to 8, 56 points per run):

| Run | Batch | n | Ratio p10 / p50 / p90 | Difference ms, p10 / p50 / p90 | `wall_time` ms p50 | `gpu_time` ms p50 |
| --- | --- | --- | --- | --- | --- | --- |
| f-decode-auto-r2 | 1 to 2 | 18 | 0.999 / 1.002 / 3.63 | -2.19 / -0.004 / 0.003 | 2.20 | 2.45 |
| f-decode-auto-r2 | 3 to 8 | 38 | 0.997 / 0.999 / 1.09 | -0.21 / 0.002 / 0.008 | 2.49 | 2.50 |
| f-decode-cuda | 1 to 2 | 18 | 1.000 / 1.092 / 3.30 | -2.15 / -0.20 / 0.000 | 2.21 | 2.47 |
| f-decode-cuda | 3 to 8 | 38 | 1.000 / 1.002 / 1.88 | -1.31 / -0.006 / 0.001 | 2.48 | 2.51 |
| f-decode-auto | 1 to 2 | 18 | 1.095 / 1.213 / 5.01 | -2.70 / -0.39 / -0.21 | 1.81 | 2.46 |
| f-decode-auto | 3 to 8 | 38 | 1.013 / 1.182 / 2.95 | -2.29 / -0.38 / -0.03 | 2.11 | 2.52 |
| f-decode-auto-r3 | 1 to 2 | 18 | 1.192 / 1.323 / 4.49 | -3.36 / -0.56 / -0.40 | 1.68 | 2.47 |
| f-decode-auto-r3 | 3 to 8 | 38 | 1.091 / 1.247 / 2.53 | -1.91 / -0.49 / -0.21 | 2.01 | 2.52 |
| f-agg-auto | 1 to 2 | 18 | 1.279 / 2.143 / 3.32 | -2.12 / -1.56 / -0.54 | 1.27 | 2.67 |
| f-agg-auto | 3 to 8 | 38 | 1.276 / 2.392 / 2.77 | -2.24 / -1.78 / -0.54 | 1.31 | 3.07 |

Decode without a CUDA graph (batch 9 to 16, 19 points per run):

| Run | Ratio p10 / p50 / p90 | Difference ms p50 | `wall_time` ms p50 | `gpu_time` ms p50 |
| --- | --- | --- | --- | --- |
| f-decode-auto | 15.8 / 20.2 / 32.9 | -15.1 | 0.80 | 15.95 |
| f-decode-cuda | 16.1 / 18.8 / 21.5 | -12.4 | 0.68 | 13.07 |
| f-decode-auto-r2 | 20.5 / 27.7 / 31.2 | -11.7 | 0.44 | 12.10 |
| f-decode-auto-r3 | 15.6 / 19.4 / 26.1 | -14.1 | 0.76 | 14.71 |
| f-agg-auto | 15.8 / 20.2 / 23.3 | -15.7 | 0.95 | 16.44 |

What the numbers say:

- Prefill is timed from the return of `schedule()` to the output, and the CUDA
  events lie inside that interval. The host clock is longer by the hand-over of the
  step and of its output, 0.4 to 0.7 ms here.
- The decode `wall_time` is the interval between the outputs of the admission step
  and of the steady step. With the in-process executor the engine thread submits
  the steady step itself before it looks at the admission step's output. Whenever
  that submission
  takes longer than the rest of the admission step, the first output is seen late
  and the interval comes out short. Without a CUDA graph the submission is the whole
  eager execution of the step, so the interval holds almost none of it: 0.4 to 1.0 ms
  against 12 to 16 ms. The two host-clock decode runs show the same values for these
  points (0.4 to 1.0 ms), so this is a property of the host clock in this setup, not
  of the GPU-timed runs. For these 16 runs the explanation follows the source of
  vLLM's executor and engine loop, and the runs show the size of the difference;
  the [parity section](#which-step-the-host-clock-gets-short) has the time stamps
  that show the order of events, on Dynamo's worker as well.
- With a CUDA graph the submission is short. In f-decode-auto-r2 the clocks agree
  within 5 microseconds at the median, in f-decode-cuda within 0.2 ms, and single
  points are short on the host clock (ratio up to 3.8 and 4.9). In the other three
  runs the whole distribution is shifted (median ratio 1.2 to 2.4), and their
  largest single ratios are 5.2, 13.6 and 3.5. The CPU load was not recorded per
  run, so these runs do not show why.
- `gpu_time` contains the gaps in which the host submits the step. Single
  CUDA-graph points show 3 to 8.6 ms (24 of the 168 retained values of the three
  repeats) where the median is 2.5 ms.

## Run-to-run spread

The decode run was repeated three times with `auto` (f-decode-auto, -r2, -r3). For
every point, the spread is (largest - smallest) / median of its three retained
values.

| Clock | Points | n | Spread p10 / p50 / p90 / max | Points within 2% | within 10% |
| --- | --- | --- | --- | --- | --- |
| `gpu_time` | CUDA graph, batch 1 to 8 | 56 | 0.7% / 1.0% / 53% / 214% | 29 | 31 |
| `wall_time` | CUDA graph, batch 1 to 8 | 56 | 15% / 39% / 81% / 212% | 0 | 2 |
| `gpu_time` | no CUDA graph, batch 9 to 16 | 19 | 13% / 35% / 83% / 108% | 0 | 0 |
| `wall_time` | no CUDA graph, batch 9 to 16 | 19 | 25% / 55% / 85% / 93% | 0 | 1 |

- For half of the CUDA-graph points (28 of 56) the three GPU times lie within 1%.
  The host-clock values of the same points differ by 39% at the median.
- 25 of the 56 CUDA-graph points differ by more than 10% on `gpu_time`: in at least
  one of the three runs the step took 2.8 to 8.6 ms instead of 2.5 ms. The workstation
  was not idle, and `gpu_time` includes the host's submission of the step; whether
  host stalls explain these values was not measured.
- The points without a CUDA graph differ between the runs as a whole: their median
  `gpu_time` is 16.0, 12.1 and 14.7 ms in the three runs.
- The two host-clock decode runs differ from each other by 22% at the median
  (10th to 90th percentile 6% to 51%).

Host-clock values of a GPU-timed run are not systematically different from those of
a host-clock run. The ratio of the medians is 0.88 for the prefill pair, 1.02 for the
decode pair, and 1.25 (prefill points) and 0.52 (decode points) for the aggregated
pair; two host-clock decode runs differ by 1.09 and two GPU-timed ones by 1.40. The
run-to-run variation of this workstation is larger than any effect these runs could
show.

## Forced invalid timing

GPU timing was made invalid without a change to vLLM, with two subclasses of the
benchmark scheduler in a scratch file, selected with `--scheduler-cls`:

| Run | What the subclass does | Outcome |
| --- | --- | --- |
| i-decode-auto-details-off | Leaves the iteration details off the fifth hand-built step | vLLM leaves that step untimed; the tracker refuses the step at once. The run finishes all 75 points on the host clock, `gpu_timing.status: invalid`, no `gpu_time` in the file, no flush step after the fault, exit code 0 |
| i-decode-auto-issue-lost | Hides the twelfth step from the tracker | The next output has no issued step. Same outcome: 75 points, `invalid`, exit code 0 |
| i-decode-cuda-details-off | The first fault, with `cuda-event` | The scheduler fails the run (`gpu_timing_invalid:step_without_iteration_details:ordinal=7`) and writes a failed rank file, which the launcher leaves as it is. Exit code 65, no merged file |

A record that never arrives, a lost record, a record that echoes another step, and
the time limit of a wait were not forced on the real engine. Unit tests cover them
on the production scheduler with a fake engine and a fake worker timer
(`tests/unit/collector/test_fpm_vllmbench_scheduler.py`).

## MoE model and real-KV decode warm-up

`deepseek-ai/DeepSeek-V2-Lite` is in the local cache without its weights, and no
other MoE checkpoint in the cache is complete. The run uses
`ibm-granite/granite-3.1-1b-a400m-instruct`, downloaded for it. The benchmark
downloaded its pinned ShareGPT file itself
(sha256 `35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4`,
46,611 conversations in the collection half).

- The warm-up gate accepted the model and built two chain stages (batch 5 and
  batch 1, 2,044 tokens deep).
- Four points ran on real KV (`real_kv`): three steady steps each, and the retained
  `gpu_time` is the upper median of the three GPU times, computed apart from the
  host-clock median. Five points fell back to synthetic KV (`fake_fallback`): batch
  16 needs twice its batch in request slots, and two points are deeper than a chain.
- GPU timing is complete: 42 steps, all paired, six points waited with one flush
  step each.
- Real-KV points: `wall_time` 3.59, 3.44, 1.74 and 1.83 ms against `gpu_time` 3.59,
  3.43, 1.90 and 1.90 ms. Batch 16 without a CUDA graph: 0.65 to 1.06 ms against 26
  to 27 ms.

## vLLM 0.34.0

- With the runtime files of that hour, the preflight's checks
  (`vllmbench_preflight.run_checks`, called in a Python process) passed for
  `auto` and `host` and failed for `cuda-event`; with 0.35.0 they passed for all
  three sources. On both releases they found every name they looked up; the
  preflight has looked up more names since. Started by path on the workstation,
  the preflight ended with 1 in all six cases, because it could not write its
  report to the fixed path `/results/runtime-preflight.json`. The collector cells
  below mount `/results` and ran it by path, on vLLM 0.35.0 only.
- v034-agg-auto: exit code 0, 226 points, `gpu_timing.status: unavailable` with
  reason `vllm_version_below_0.35.0`, no `gpu_time` in the file. The producer block
  of that file records the release as not tested: the launcher of that hour
  listed 0.35.0 alone. The launcher has since listed 0.34.0 as tested
  (`TESTED_VERSIONS` in `vllmbench_artifact.py`, read in source).
- v034-decode-cuda: exit code 64 eight seconds after the start, before the engine
  build, with the launcher's failed rank file
  (`rejected: gpu_timing_unavailable:vllm_version_below_0.35.0`).
- The unit tests of the scheduler, the worker and the points manifest pass under
  0.34.0; the tests that drive GPU timing skip there.

## Host reader

The collector's reader and publication (`validate_native_collection`,
`aggregate_cell`, `write_formal_database`, `validate_formal_database_commit`) were
run on the rank files of ten runs. Host-clock and invalid runs publish under
`dynamo_native_single_sample_v1`; the GPU-timed prefill, decode and MoE runs publish
`gpu_time` under `vllm_selfbench_ar_model_step_cuda_v1` (MoE: four rows
`actual_upper_median`, five `single_sample`). Files of aggregated mode are refused
by design: a collector cell is a prefill cell or a decode cell. An
`actual_upper_median` row carries the coordinates of the first of its steady
steps and the upper median of their GPU times: in the MoE rank file the point of
batch 5 at 512 KV tokens retains 3.593 ms, the time of its second steady step
(517 KV tokens), and the point of batch 5 at 10 KV tokens retains 3.432 ms, the
time of its third (20 KV tokens).

This was the reader of 10 December before it compared clocks: the plans of this
check carried the clock that the collector derives from the vLLM version, not the
clock of the run. The reader now refuses a cell whose rank file names another
`gpu_timing.requested` than the clock its plan freezes (`does not match the
clock of its plan`), so a repeat of this check gives the plan the clock of the
run: `--fpm-timing-source auto` for an `-auto` run, `host` for a `-host` run,
`cuda-event` for a `-cuda` run. The same holds for the reader check of the
[two-GPU files](#host-reader-on-two-rank-and-tp-2-files).

## Collector cells: guided onboarding without Dynamo

The runs above start the launcher by hand. The 14 runs of this section are cells
that the collector rendered, staged and started itself, with the default vLLM
producer of a new onboarding request (`collection.vllm_producer: aisim`). Every
cell ran its staged `fpm_exec.sh`, which starts `vllmbench_preflight.py` and then
`vllmbench_launcher.py` by path, in a container that holds vLLM 0.35.0 and no
Dynamo package: `import dynamo` fails there and no etcd is started.

| | |
| --- | --- |
| Commands | `aisim onboard checkpoint`, `init --model-config`, `plan`, `collect-fpm --executor slurm` (`--execute --smoke`, `--check-readiness`, `--execute`, `--resume --execute`), `validate-collection` (also `--resume --execute`), `finalize`, `aisim predict` and `recommend`; for the host clock `python3 -m collector.fpm_forward --fpm-timing-source host` |
| Executor | The collector's Slurm executor. The workstation has no Slurm: `srun`, `scontrol`, `squeue` and `scancel` were stand-in programs with one allocation of one node and 16 CPUs |
| Container | Each `srun` step ran in a Docker container made from a local `ubuntu:24.04` image, with the host's `/usr` and `/etc` read-only as the userland and the vLLM 0.35.0 virtual environment read-only at its own path and first on `PATH`. This stands for a stock vLLM image; no image was pulled. The container had the mounts of the step (`/tmp/fpm-bench`, `/results`, the Hub cache read-only at `/models/hub`, a scratch folder as `VLLM_CACHE_ROOT`), the GPU device nodes, 16 CPUs, the caller's uid, loopback networking only, and the step's command as process 1 |
| System name | `l40s`. No packaged system describes the RTX 6000 Ada; L40S is the packaged system of the same SM generation (89) and memory class. The table is published as `data/l40s/vllm/0.35.0` |
| Request | `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`, aggregated worker, TP 1, 1,024 tokens of context, 256 batched tokens, 16 sequences, `gpu_memory_utilization` 0.45, runtime CUDA graph policy, no backend version label (the collection image is probed and reports 0.35.0, so the plan collects with `cuda-event`). Two requests: one with pending memory, as `onboard init --model-config` writes it, and one that declares the four non-KV byte values |
| Engine of a cell | As the collector renders it: `--distributed-executor-backend mp` (vLLM's `MultiprocExecutor`, the worker in a process of its own), global warm-up 5, `DYN_BENCH_KV_WARMUP=on`, `DYN_BENCH_PREFILL_REAL_SEED=on`. Prefill cell: `--no-async-scheduling`. Decode cell: `--no-enable-prefix-caching`, vLLM's default scheduling (async). CUDA graphs chosen by vLLM: capture sizes 1, 2, 4, 8, 16, 24, 32, prefill `PIECEWISE`, decode `FULL` for every decode batch (1 to 16) |
| Sampler | FlashInfer top-p/top-k sampling, with kernels that FlashInfer built in the container (CUDA 12.6 toolkit). The runs above used vLLM's own sampler |
| Model source | The Hub ID with `HF_HUB_OFFLINE=1`: the engine records the cached snapshot directory as its model |
| Host | Load average 12 to 19 during these runs. Every step waited for the workstation's GPU lock (2 to 11 minutes); the times below exclude the wait |

### Cells

| Campaign | Clock | Cells | Points per cell (prefill, decode) | `gpu_timing` | Gate step, seconds | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Smoke, pending memory | `cuda-event` | 2 | 4, 4 | complete | 189, 184 | No publication, by design |
| Formal, pending memory | `cuda-event` | 2 | 271, 83 | complete | 106, 91 | 354 rows under `vllm_selfbench_ar_model_step_cuda_v1`, schema 7 |
| Smoke, declared memory | `cuda-event` | 2 | 4, 4 | complete | 164, 91 | No publication, by design |
| Formal, declared memory | `cuda-event` | 2 | 271, 83 | complete | 80, 61 | 354 rows under `vllm_selfbench_ar_model_step_cuda_v1`, schema 7 |
| Formal, host clock | `host` | 2 | 271, 83 | unavailable (`disabled_by_flag`) | 126, 91 | 354 rows under `dynamo_native_single_sample_v1`, schema 7, in a root of its own |
| Two full-grid repetitions | `cuda-event` | 4 | 271, 83 | complete | 76, 86, 66, 74 | Raw samples of the repeatability report |

All 14 gate steps ended with exit code 0, a complete and valid rank file, the merged
file and the worker-probe sidecar. The three slowest steps include the build of the
FlashInfer kernels (about 95 s), which later steps reused. The staged runtime
files were byte-identical in all 14 cells; [`runs.json.gz`](runs.json.gz) holds their
sha256 under `staged_runtime_sha256`. The 271 prefill points are 45 without KV
history and 226 whose prefix was seeded by real forward passes (`real_prefix`); the
83 decode points carry `skip:dense_model_content_insensitive`.

Four earlier cells failed in the engine build, because the container exposed the
host's CUDA 12.0 `nvcc` to FlashInfer's kernel build. They show the failure path:
the launcher wrote its failed rank file (`engine_failed`), the gate reported
`Invalid FPM benchmark result` and ended with 1, and the collector recorded the
cells as failed. Hiding that `nvcc` let FlashInfer find the CUDA 12.6 toolkit.

### What the flow produced

- **Runtime probe and plan.** The first `collect-fpm --execute` read the vLLM
  version in the container (0.35.0), wrote the `runtime-resolved/` child plan, and
  that plan derived `cuda-event`.
- **Readiness.** With the offline Hub snapshot accepted as the launched model (see
  below), `collect-fpm --check-readiness` reports `ready` for both smoke
  campaigns: 4 direct-eligible prefill points (`n/a`) and 4 direct-eligible decode
  points (`skip:dense_model_content_insensitive`). The missing worker and
  scheduler CPU records are listed as warnings.
- **Publication.** Both formal campaigns published 354 rows (271 prefill, 83
  decode), `measurement_policy: vllm_selfbench_ar_model_step_cuda_v1`,
  `timing_scope: model_step_cuda`, `measurement_reduction: single_sample`, with the
  dense classification marker for the decode cell. `collect-fpm --resume --execute`
  on a finished campaign validated the pair in 2.6 s and started no step.
- **Perf model.** `RustForwardPassPerfModel.best_available` (direct FPM
  interpolation, fallback denied) loads the pair. Its per-iteration query, given
  the one rank's `ForwardPassMetrics` in a list, returns the row's `latency_ms`
  for each of the 354 measured points, and that value is the `gpu_time` of the
  point in the rank file times 1,000 (largest relative difference 0).
- **Verify step.** A decode step of two requests priced through the SDK's static
  step returns the table row (2.489 ms). With n-gram speculation of one drafted
  token (`verify_width` 2) the query is refused: `FPM verify_width=2 cannot use
  vllm_selfbench_ar_model_step_cuda_v1 timings`. The canonical constructor refuses
  a speculative configuration over an FPM profile before any query.
- **Replay.** `aisim predict` with the plan's `predict/pilot.yaml` (declared
  memory; 4 requests of 64 input and 16 output tokens at concurrency 2) completed
  4 of 4 requests with estimator `fpm_interpolation`: TTFT 13.467 ms, which is the
  table row of the prefill batch (2 requests, 128 new tokens), ITL 3.556 ms and
  478.9 output tokens per second. `aisim recommend` with the plan's pilot gives
  the same throughput.
- **Pending memory.** The plan with pending memory collects, publishes and
  answers perf-model queries. `onboard finalize` ends with `runtime memory
  conversion currently supports vLLM 0.27.0, 0.32.0, 0.33.0`, and `aisim predict`
  with `FPM memory is pending runtime profiling`: on vLLM 0.35.0 a simulation needs
  the declared byte values. These are the messages of the tree of that hour;
  on the later states such a request is told beforehand that the launcher runs
  no memory observer
  ([limits of the matrix on the second intermediate state](#limits-of-the-matrix-on-the-second-intermediate-state),
  where it was run).

### Host clock and the mixed-clock refusal

The host-clock campaign was first aimed at a copy of the GPU-timed root. Both
cells passed, and publication was refused: `cannot mix GPU-timed and host-clock
FPM rows in one database ... The published pair holds
'vllm_selfbench_ar_model_step_cuda_v1'; the incoming rows carry
'dynamo_native_single_sample_v1' ... Nothing was written`. The collector ended with
1 and the pair kept its sha256. Resumed with `--fpm-database-root` of its own, the
same campaign published its 354 rows in 1.5 s without a GPU step. The other
direction (the GPU-timed rows of a finished campaign into a copy of the host-clock
root, through `aggregate_cell` and `write_formal_database`) is refused with the
same sentence and the two policies exchanged.

### The two clocks in a collector cell

Ratio `gpu_time / wall_time` of the retained sample, per point (percentiles: the
value at index `int(p * (n - 1) + 0.5)` of the sorted values):

| Cell | Points | p10 | p50 | p90 |
| --- | --- | --- | --- | --- |
| Prefill, formal, pending memory | 271 | 0.909 | 0.939 | 0.961 |
| Prefill, formal, declared memory | 271 | 0.915 | 0.940 | 0.961 |
| Decode, formal, pending memory | 83 | 0.969 | 1.003 | 1.037 |
| Decode, formal, declared memory | 83 | 0.988 | 1.010 | 1.023 |

In these cells the host clock of a decode point is not short: every decode batch
ran in a `FULL` CUDA graph, and the worker is a process of its own. The short host
clock of the runs above was measured with the in-process executor, mostly on
batches without a graph. This section did not run a decode batch without a graph,
so by itself it does not say which of the two conditions matters. The two
sections that follow do: it is the executor.

Between the two GPU-timed formal campaigns, which measured the same 354
coordinates in separate engines, the published decode time differs by 0.11% at
the median and 2.7% at the 90th percentile: 74 of the 83 decode points agree
within 0.5%, and the other nine differ by 2.7% to 80%. The prefill time differs
by 5.6% and 31%. The host-clock table divided by a GPU-timed table is 0.93, 0.96,
1.14 (p10, p50, p90) for decode and 0.73, 0.95, 1.07 for prefill. Why the prefill
time of this small model repeats worse than its decode time was not measured; the
host ran other jobs during every campaign.

### Collection quality gates

`onboard validate-collection` on the two GPU-timed campaigns:

| Gate | Result |
| --- | --- |
| `point_validity` | `passed` |
| `execution` | `incomplete` for both cells. Missing: `execution configuration inspection is unaudited for 0.35.0`, `worker execution observations missing for ranks [(0, 0, 0)]`, and the scheduler and worker CPU records. Per-point dispatch is `observed` |
| `repeatability` | `incomplete` before repetitions. After two executed full-grid repetitions of each cell (pending-memory campaign): all 354 points `unestablished`, `timing_metric: gpu_time`, agreement metric `abs(fresh_median / source_gpu_time - 1)`, two raw GPU-time samples kept per point and none counted as comparable. Reasons: `source worker execution is not qualified`, and `runtime_identity differs` (the engine sized its KV pool at 2,880 blocks in the source cells and at 2,912 in all four repetitions) |
| `interpolation` | Evaluated under `vllm_selfbench_ar_model_step_cuda_v1`, 16 withheld points per phase, none unsupported. p95 relative error: pending-memory campaign 29% (prefill) and 29% (decode), declared-memory campaign 34% and 7.6%; the threshold is 20%, so the gate and the command report `failed` |

On the tree of these runs the planning path gave the same answer for Dynamo's
worker on this vLLM release: a plan with `--fpm-vllm-producer dynamo` and runtime
version 0.35.0 staged no execution or memory observer, and
`inspect_execution_evidence` on a cell without worker observation files reported
the same two missing items. AISim has audited its observers for 0.35.0 since
(#1346), so such a plan stages them now, and a plan of AISim's producer does too:
see [the later record](../fpm_vllmbench_memory_observation_20261228/README.md).

Between the two fresh repetitions the decode GPU time differs by 0.24% at the
median (38% at the 90th percentile) and the prefill GPU time by 18% (33%).

### Offline Hub snapshots

With `HF_HUB_OFFLINE=1`, vLLM replaces the Hub ID with its cached snapshot
directory, and the rank file's engine block names that directory. The dense decode
classification compared it with the Hub ID of the plan and refused: both smoke
campaigns read as `blocked` (`no direct-eligible timing points`, 4 decode points
`fake_fallback`). The classification now accepts the snapshot directory of the
launched Hub ID at the revision that the request pins
(`collector/fpm_forward/database.py`, `_dense_synthetic_kv_eligible`), and the same
smoke files read as `ready` without another GPU run.

### Limits of this section

One node, one GPU, TP 1, DP 1, one dense model. The Kubernetes executor, a real
Slurm allocation with Pyxis, a stock vLLM image, a multi-rank cell and an MoE
cell were not run here. The interpolation and repeatability numbers describe a
busy workstation and single samples of a small model.

## Two GPUs: attention DP and tensor parallelism

The 43 runs of this section start the launcher by hand, as the first 16 do, on one
cluster node with two GPUs: attention DP with two ranks, tensor parallelism 2, and
one-GPU runs for comparison. They are the records `cl-*` of [`runs.json.gz`](runs.json.gz).

| | |
| --- | --- |
| Cluster, job | Slurm job 7292780: one node, 2 GPUs and 32 CPUs allocated, 10 December 2026 17:23:53 to 18:45:12 PST (1 h 21 min), cancelled at the end |
| Hardware | 2 x NVIDIA L40S (46,068 MiB each), driver 620.70.10. One-minute load average 0.7 at the start |
| Host | Ubuntu 24.04.5, Linux 6.17.0-35 |
| Runtime | vLLM 0.35.0 (`__commit_id__` `g4cc0dd4cb`), torch 2.14.0+cu130, CUDA 13.0, Python 3.12.3, in a new virtual environment on the node-local disk. `import dynamo` and `import aisim` fail there. No container image was used |
| Benchmark code | The `vllmbench_*.py` files of the working tree, copied at 2026-12-11T01:19:25Z and checked on the node by sha256 (runtime state `intermediate-tree` in `runs.json.gz`) |
| Models | `ibm-granite/granite-3.1-1b-a400m-instruct` at `0da7a48b0276d500ce5922fd2b33944091fc6c09` (MoE, 32 experts) and `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`, both bfloat16, downloaded on the node and used with `HF_HUB_OFFLINE=1` |
| Engine flags | Those of the launcher runs above. MoE: 16 sequences, 2,048 batched tokens, 2,048 tokens of context, capture sizes 1, 2, 4, 8, `--gpu-memory-utilization 0.45`, and three KV depths and three batch sizes in the decode grid (the `full-*` runs leave these two caps out). Dense: 16 sequences, 128 batched tokens, 512 tokens of context. Plus `--data-parallel-size 2`, `--tensor-parallel-size 2` or `--enable-expert-parallel`, as the run name says. No run passes `--distributed-executor-backend` or `--no-async-scheduling` |
| Executor | With two ranks or TP 2 vLLM starts one worker process per GPU: the engine logs of these runs name `multiproc_executor`. With TP 1 and one rank the logs hold no such line: by vLLM's source these flags give the in-process executor |
| Ranks | Two attention-DP ranks, each with its own scheduler, in lockstep through the benchmark's synchronizer. `iteration_groups[].wall_time` and `gpu_time` are the larger value of the two ranks |
| Statistics | Median, 10th and 90th percentile by linear interpolation over the points of a group. Values are `measured` |

### Runs on two GPUs

| Group | Runs | Outcome |
| --- | --- | --- |
| DP 2, base matrix | `dp2-{decode,prefill,agg}-{auto,cuda,host}` | 9 runs with exit code 0: both rank files `complete` and valid, merged file and sidecar. Decode 4 points per rank (the DP grid keeps the real-KV points and drops the others), prefill 293, aggregated 297. `gpu_timing` is `complete` with `auto` and `cuda-event` and `unavailable (disabled_by_flag)` with `host` |
| DP 2, larger decode grid | `full-dp2-decode-{auto,auto-r2,host}` | Exit code 0, 62 real-KV decode points per rank |
| DP 2 with expert parallelism | `ep-dp2-{decode,agg}-auto` | Exit code 0, `complete` |
| Dense model with DP 2 | `dense-dp2-refused` | Exit code 64 after 34 s, the launcher's failed rank file |
| Forced invalid, `auto` | `inv-dp2-decode-auto-r1-details-off`, `-r0-details-off`, `-r1-issue-lost`, `inv-dp2-agg-auto-r1-details-off-late` | Exit code 0. Both ranks report `invalid` and finish every point on the host clock; the rank without the fault names the other one (`rank 1: step_without_iteration_details:ordinal=12`). In the late case the fault is the 613th step, after 296 of the 297 points had taken their flush step |
| Forced invalid, `cuda-event` | `inv-dp2-decode-cuda-r1-details-off` | Exit code 65, no merged file. Rank 1 leaves the scheduler's failed file (`gpu_timing_invalid:step_without_iteration_details:ordinal=12`), rank 0 the launcher's (`engine_failed`) |
| Batch queue of three | `depth3-dp2-decode-cuda`; `depth3-dp2-{decode,agg}-auto`, `probe-depth3-dp2-decode-auto` | `--async-scheduling-depth 3` with `cuda-event` is refused with exit code 64 after 21 s. With `auto` the run ends with exit code 0 on the host clock: both ranks turn `invalid` at the first point (`iteration_index_gap:expected=13,got=14` in the decode runs) |
| Stop during a point | `sigterm-dp2-{agg,decode}-auto-group`, `sigterm-dp2-agg-auto-launcher`, `sigterm-tp1-agg-auto-launcher` | Exit code 65; see [below](#stop-during-a-point) |
| Probe | `probe-dp2-agg-auto` | Exit code 0, `complete`; a counting subclass of the scheduler records on which path each record arrived |
| TP 2 and one-GPU comparisons | `tp2-{decode,prefill}-auto`, `tp2-decode-host`, `tp1-{decode,prefill}-auto`, `tp1-decode-host`, `dp1-moe-{decode,prefill}-auto` | Exit code 0 |
| Patched copy | Six runs named `*-fixed` | See [below](#stop-during-a-point) |

32 runs ended with exit code 0, two with 64 and nine with 65. No run left a process
of its own or memory on a GPU. By the notes kept with the runs, this rests for
the first 23 runs on the GPU state after each run and on a process list of the
node taken after them, because the per-run process check of those runs looked
for an environment tag that vLLM's renamed processes do not show; from the 24th
run on the check uses the launcher's session. The 43 launchers ran 4,390 s; a
two-rank run takes 110 to 128 s, of which 6 to 16 s are the sweep.

### Attention DP in numbers

Per rank, from the rank file's `gpu_timing_diagnostics`. Where two values are given
the ranks differ.

| Run | Non-empty steps | Records seen | Of them dummy | Paired steps | Lag 0 / 1 / 2 | Points with a flush step | Flush steps | Wait s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dp2-decode-auto | 28 | 45 | 17 | 28 | 11 / 9 / 8 and 12 / 8 / 8 | 4 of 4 | 4 | 0.04 |
| full-dp2-decode-auto | 325 | 522 | 197 | 325 | 131 / 70 / 124 and 132 / 69 / 124 | 62 of 62 | 62 | 0.52 |
| dp2-prefill-auto | 597 | 1,473 | 876 | 597 | 597 / 0 / 0 and 596 / 1 / 0 | 293 of 293 | 293 | 2.37 |
| dp2-agg-auto | 623 | 1,516 | 893 | 623 | 607 / 8 / 8 and 606 / 9 / 8 | 297 of 297 | 297 | 2.37 |
| ep-dp2-agg-auto | 623 | 1,516 | 893 | 623 | 607 / 9 / 7 and 606 / 10 / 7 | 297 of 297 | 297 | 2.39 |

- **One flush step per point on every rank.** In all 12 complete GPU-timed two-rank
  runs each rank reports `flush.steps_per_point == {"1": <completed points>}`. Under
  DP a rank issues the flush step of a point whether or not the point's records are
  there, so that the ranks stay in step.
- **The ranks stay in step.** In those 12 runs the `forward_index` and the
  `iteration_index` of every recorded sample are the same on both ranks, and each
  sequence increases strictly. The worker's `iteration_index` runs ahead of the
  scheduler's `forward_index` by the dummy iterations before the sample (4, 7, 12
  and 15 in the four-point decode run).
- **The group value is the rank maximum.** Every group of every complete run holds
  the larger of the two ranks' `gpu_time` and of their `wall_time`, in the rank
  files and in the merged file.
- **Records arrive with dummy batches too.** In the probe run 115 (rank 0) and 126
  (rank 1) of the 623 step records were first seen on a stats object that
  `make_stats()` had returned, the path of a dummy batch, and 288 of the 893 dummy
  records as well. No record was more than two steps late, and all 623 steps were
  paired on each rank.
- **Cost.** A flush step takes 8 to 9 ms per point under DP. The GPU-timed sweep
  takes 10.9 s against 8.5 s on the host clock (prefill), 15.4 s against 13.0 s
  (aggregated) and 8.0 s against 7.5 s (62 decode points).
- **The two ranks measure nearly the same time.** Over the 62 decode points the
  rank values differ by 1.0 microsecond at the median (4.1 at most) on `gpu_time` and
  by 10.8 microseconds (41.9 at most) on `wall_time`; over the 293 prefill points by
  49 microseconds at the median and 1.0 ms at most on `gpu_time`.
- **Repeat.** Between the two runs of the 62-point decode grid the group's `gpu_time`
  differs by 0.06% at the median (0.42% at most) and its `wall_time` by 0.34%
  (1.6% at most). The host-clock run divided by the GPU-timed run is 0.986, 0.998
  and 1.013 (10th, 50th, 90th percentile) on `wall_time`: the flush steps do not
  move the host clock of the measured steps.

### The two clocks with and without worker processes

Decode points, retained estimate, `gpu_time / wall_time`; for two ranks the group
maximum of each clock:

| Run | Executor | Steps | n | Ratio p10 / p50 / p90 | `wall_time` ms p50 | `gpu_time` ms p50 |
| --- | --- | --- | --- | --- | --- | --- |
| tp1-decode-auto, Qwen | in-process | CUDA graph | 56 | 0.998 / 1.000 / 1.001 | 2.72 | 2.72 |
| tp1-decode-auto, Qwen | in-process | no CUDA graph | 19 | 20.4 / 24.6 / 28.0 | 0.35 | 8.55 |
| tp2-decode-auto, Qwen | worker processes | CUDA graph | 56 | 0.997 / 1.006 / 1.014 | 2.18 | 2.18 |
| tp2-decode-auto, Qwen | worker processes | no CUDA graph | 19 | 0.996 / 0.999 / 1.004 | 10.82 | 10.81 |
| dp1-moe-decode-auto | in-process | CUDA graph, real KV | 4 | 0.998 / 0.999 / 0.999 | 2.90 | 2.89 |
| dp1-moe-decode-auto | in-process | no CUDA graph | 3 | 34.8 / 39.6 / 49.5 | 0.53 | 20.89 |
| full-dp2-decode-auto | one worker process per rank | CUDA graph, real KV | 62 | 0.992 / 0.998 / 1.004 | 3.31 | 3.31 |
| ep-dp2-decode-auto | one worker process per rank | CUDA graph, real KV | 4 | 0.995 / 0.998 / 0.998 | 3.01 | 3.01 |

- With worker processes the host clock of a decode point agrees with the CUDA-event
  time: `wall_time - gpu_time` lies between -0.04 and +0.05 ms from the 10th to the
  90th percentile of every such group, also for the steps without a CUDA graph.
- With the in-process executor the steps without a CUDA graph read 0.35 ms against
  8.5 ms (dense) and 0.53 ms against 20.9 ms (MoE), on a node with a load average
  of 0.7. The short host clock of the launcher runs above is therefore no effect of
  the workstation's load. The next section says which step it concerns and why.
- A DP grid holds no decode step without a CUDA graph (it keeps the real-KV points,
  batch 1 to 8), so the agreement without a graph is measured with TP 2 only.
- Prefill: `wall_time` is longer than `gpu_time` by 0.04 to 0.25 ms with the
  in-process executor (class medians; ratio 0.98 to 0.99) and by 0.28 to
  0.57 ms with worker processes (ratio 0.90 to 0.98), the hand-over of the step and of
  its output.

### Stop during a point

| Run | Signal to | Exit code | Seconds from the signal to the exit | Rank files afterwards |
| --- | --- | --- | --- | --- |
| sigterm-dp2-agg-auto-group | the launcher's process group | 65 | 17.2 | The launcher's failed file for both ranks (`stopped: signal SIGTERM`) |
| sigterm-dp2-decode-auto-group | the process group | 65 | 17.4 | The same |
| sigterm-dp2-agg-auto-launcher | the launcher alone | 65 | 21.8 | The scheduler's files with `status: complete` and `valid: false`: 296 of 297 points, written after the signal |
| sigterm-tp1-agg-auto-launcher | the launcher alone (dense, one rank) | 65 | 13.8 | The scheduler's file with `status: complete` and `valid: true`: all 226 points |

No merged file was written in any of the four. With the signal to the process
group, which is what the collector's in-pod gate sends, the run stops. With the
signal to the launcher alone the launcher exits with 65, but the sweep goes on and
the scheduler writes its rank files as if nothing had happened.

Six runs repeated cases with a patched copy of two runtime files (runtime state
`intermediate-tree-patched-copy`): the benchmark aborts when the engine finishes every
request, and the launcher's failure text names the failed rank files that exist.
With it the signal to the launcher alone left failed rank files
(`engine_shutdown: ...`) with 92 and 38 completed points, and the launcher exited
17.4 s and 10.4 s after the signal; the launcher's failure text of the
`cuda-event` fault ended with `Failed rank files: benchmark_dp1.json:
gpu_timing_invalid:step_without_iteration_details:ordinal=12`; and an aggregated
two-rank run, a one-GPU decode run and a stop of the process group ended as
before. That copy is not the code of the repository; the
[final-tree matrix](#forced-invalid-timing-and-a-stop-on-the-final-tree) has a
stop of the launcher alone on the state `final-tree`, and the
[later two-GPU runs](#stop-during-a-point-on-the-later-states) have it with two
ranks.

### Host reader on two-rank and TP 2 files

The collector's reader and publication were run on the workstation (CPU) over rank
files of eight of these runs, with the working tree of that hour. The two-rank and
the TP 2 files were accepted: the GPU-timed ones (`tp2-decode-auto`,
`tp2-prefill-auto`, `ep-dp2-decode-auto`, `full-dp2-decode-auto`,
`dp2-prefill-auto`) publish under `vllm_selfbench_ar_model_step_cuda_v1` with the
larger rank `gpu_time` as `latency_ms` (first point of `ep-dp2-decode-auto`: 3.5840
and 3.5850 ms on the ranks, 3.5850 ms in the row), the host-clock and invalid ones
(`tp2-decode-host`, `dp2-decode-host`, `inv-dp2-decode-auto-r1-details-off`) under
`dynamo_native_single_sample_v1`. The plan's two-GPU DP cell of a MoE model is
`dp=2, moe_ep=2`; the reader also accepted the runs made without expert
parallelism for that cell.

### Limits of the two-GPU runs

Two ranks on one node, one MoE model, vLLM 0.35.0, one GPU type. Not run: more than
two ranks; attention DP together with TP above 1; ranks on several nodes; a DP
cell as the collector renders it (`--distributed-executor-backend mp`, prefill
with `--no-async-scheduling` and `cuda-event`, where the flush step is the only
later step that can carry a point's record); vLLM 0.34.0 with two ranks; a DP
decode step without a CUDA graph; a record that never arrives, an echo mismatch
and the time limit of a wait on a real engine; a stop with `cuda-event`. Two
later allocations repeated this matrix on the two later states of the runtime
files and added a stop with `cuda-event`
([Two GPUs on the later states](#two-gpus-on-the-later-states)).

## Parity with Dynamo's worker and the host clock of a decode point

The 42 runs of this section answer two questions on the workstation GPU: whether
the launcher on the host clock is the benchmark of Dynamo's vLLM worker, and why
the host clock of a decode point was short in the launcher runs above. They are the
records `par-*` of [`runs.json.gz`](runs.json.gz).

| | |
| --- | --- |
| Producers | Dynamo's vLLM worker (`python -m dynamo.vllm ... --benchmark-mode <mode>`) from Dynamo `77723136624bbcb3270725443f9026dcd6f45d27`, with file-based discovery and no etcd, and the launcher from the runtime state `intermediate-tree`. Both run in the vLLM 0.35.0 environment of the launcher runs above, one engine at a time. The worker's `dynamo._core` extension was built at an older Dynamo commit (`b71c73469d`) |
| Engine flags | Those of the launcher runs above for both: `Qwen/Qwen3-0.6B`, capture sizes 1, 2, 4, 8, 16 sequences, 128 batched tokens, 512 tokens of context, two warm-up iterations. "Default capture sizes" means the same without `--compilation-config`: vLLM then captures 1, 2, 4, 8, 16, 24, 32, and every decode batch has a CUDA graph |
| Executor | vLLM's in-process executor (`UniProcExecutor`), which these flags select. Two runs (`mp-*`) add `--distributed-executor-backend mp` |
| Tracer | 15 runs load a copy of the scheduler with six appended lines that install a tracer (runtime states `intermediate-tree-with-tracer` and `dynamo-7772313662`). It stamps `time.monotonic()` around `schedule()`, the executor's `execute_model` and `sample_tokens`, the engine's wait for an output and `update_from_output`, and with the in-process executor records one CUDA event before `execute_model` and one after `sample_tokens` returns. Its interval equals the file's `wall_time` within 0.014 ms in every traced run, and its CUDA span equals vLLM's own record of the same step within 0.31 ms (1,035 samples of six launcher runs; median ratio 1.002 to 1.008 by run), so it stands for `gpu_time` on Dynamo's worker, which has none |
| Host | The workstation of the launcher runs. The one-minute load average was recorded with every run: 3 to 39. The last eight runs (`rs-*-r2`, `a-*-2`, `q-*`, `qg-*`) ran at 3 to 14 |
| Runs | 19 of Dynamo's worker, 12 of the launcher with `host`, 11 with `cuda-event`. Every rank file is `complete` and valid with no skipped point. The launcher ends with exit code 0; Dynamo's worker is stopped with SIGTERM once its merged file is there and ends with 0 or 1 (five runs). The 42 processes ran 3,980 s |
| Statistics | Median, 10th and 90th percentile by linear interpolation over the points of a class. Values are `measured` |

### The same benchmark

22 pairs of a worker run and a launcher run were compared key by key (clock
readings, ids and paths left out), over eight kinds of block: decode, prefill,
decode with default capture sizes, aggregated, aggregated with an explicit points
manifest (`partition`, `rows` and `--benchmark-collect-imbalanced`), prefill with
real prefix seeding (`DYN_BENCH_PREFILL_REAL_SEED=on`), decode with three steady
steps (`DYN_BENCH_GIANT_KV_THRESHOLD=1`) and decode with worker processes.

- In all 22 pairs the two files hold the same points in the same order (75, 151,
  226 or 9), the same `grid_digest`, and no skipped point. No pair differs in a
  point key, a prompt sha256, a KV seed regime, the number of samples of a point,
  its estimate, the scheduled and queued requests of a sample, its timing basis or
  its observed CUDA graph mode. The warm-up records are equal, in the GPU-timed
  pairs up to the offset of the forward indices described below.
- In these pairs, what differs is what the launcher adds or leaves out:
  `producer`, `gpu_timing`, `gpu_timing_diagnostics` and `config.timing_source`
  are the launcher's; `engine.versions.dynamo` is the worker's; the worker writes
  its id into every FPM's `worker_id`, the launcher an empty string; and
  `capacity.common.grid_invariants_digest` differs (read in source: it hashes the
  benchmark configuration, which holds `timing_source` in the launcher and the power
  window in Dynamo). A rank file of the state `final-tree` holds three more
  fields that no file of these pairs has: `capacity.common.gpu_timing_enabled`,
  `capacity.common.gpu_timing_off_rank` and, once the launcher has accepted the
  file, the `launcher` entry
  ([final-tree matrix](#launcher-runs-on-the-final-tree)). A rank file of the
  state `second-intermediate-tree` holds the first and the last of them.
- In the ten pairs with a GPU-timed launcher run the launcher's files also hold
  the GPU fields, and the `forward_index` of a sample is higher by the flush steps
  issued before it. In the 12 host-clock pairs the `forward_index` of every sample
  is equal. These runs were made before flush steps stopped taking a forward
  index: in a run of the present runtime the `forward_index` of a sample is the
  same on both clocks ([final-tree matrix](#forward-indices-and-repeats)).
- Function by function, 209 of the 281 functions of Dynamo's benchmark sources have
  the same syntax tree in the launcher's files of the state `intermediate-tree`,
  29 differ and 43 exist in Dynamo only. This record holds no count for a later
  state of the files.

### Host `wall_time` of the two producers

Launcher divided by worker, per point, in the two pairs that ran at a load average
of 3 to 9:

| Pair | Points | Ratio p10 / p50 / p90 |
| --- | --- | --- |
| Prefill with real prefix seeding (`rs-*-r2`) | 151 | 0.58 / 1.007 / 1.86 |
| Aggregated (`a-*-2`), prefill points | 151 | 0.54 / 1.013 / 1.75 |
| Aggregated, decode points with a CUDA graph | 56 | 1.005 / 1.013 / 1.020 |
| Aggregated, decode points without a CUDA graph | 19 | 1.19 / 1.46 / 1.70 |

The medians agree within 1.3% for prefill and for decode steps with a CUDA graph,
where 49 of the 56 points agree within 5%. A single prefill point is one sample,
and 37 of the 151 agree within 5% in either pair. The decode points without a
CUDA graph read 0.42 ms and 0.64 ms at the median: with the in-process executor
that interval holds host overhead only, as shown next. In the three blocks that
ran at a higher load (prefill, decode, decode with default capture sizes; two
pairs each) the median ratio of launcher to worker is 0.80 to 1.14, and the median
ratio between the two runs of one producer is 0.63 to 1.06: the producers differ
by no more than two runs of one producer do.

### Which step the host clock gets short

A decode point issues an admission step and then steady steps, and the host clock
of a steady step is the interval between the arrival of the previous output and of
its own. With the in-process executor, in the 11 traced decode runs:

| Step | Host clock against the CUDA span of the same step |
| --- | --- |
| Prefill point (one step, from the return of `schedule()` to its output) | Not short: the host clock is 2 to 4% longer (median ratio CUDA / host with and without a CUDA graph: 0.96 and 0.98 for Dynamo's worker, 0.96 and 0.97 for the launcher) |
| Admission step of a decode point (never retained) | Longer than the step: 1.2 to 1.8 times with a CUDA graph and 2.0 times without (medians of three GPU-timed launcher runs) |
| Upper median of three steady steps, two of which have a step after them (`DYN_BENCH_GIANT_KV_THRESHOLD=1`, 67 of the 75 points) | Not short. Dynamo's worker: ratio CUDA / host 1.00 / 1.00 / 1.00 with a CUDA graph and 0.96 / 0.97 / 0.98 without. Launcher, on a loaded host: 1.00 / 1.04 / 1.11 and 0.95 / 0.96 / 0.97 |
| **The last non-empty step of the point**, which `last_step` retains | Short whenever the host, not the GPU, sets the pace. Without a CUDA graph 0.47 to 1.31 ms against 12.6 to 25.7 ms (10th to 90th percentile over five runs of both producers). With a CUDA graph the run medians of CUDA / host are 1.04 to 2.15, and the ratio is 1.00 for the samples where the GPU set the pace |

The traces show the order of events. vLLM's engine loop submits a step
(`execute_model`, then `sample_tokens`) and reads the output of the previous step
only afterwards (read in vLLM 0.35.0, `EngineCore.step_with_batch_queue`). With
the in-process executor the submission runs in the engine thread itself
(`UniProcExecutor.collective_rpc`, also for a non-blocking call). The steady step
is therefore submitted before the admission step's output is read, and after the
last step of a point nothing more is submitted: its interval holds no submission
at all. One point without a CUDA graph of Dynamo's worker, in ms since the point's
first `schedule()`: the steady step is submitted from 24.10 to 41.29, the admission
step's output is taken at 41.45, the steady step's at 42.39; the host clock reads
0.95 ms, the CUDA span of that step 17.35 ms.

- **Who sets the pace.** When the GPU is still busy with the previous step as the
  submission ends, the engine waits for that output and the interval is the step.
  Of the 692 last-step samples with a CUDA graph, 75 waited 0.3 ms or more for the
  previous output, and their ratio CUDA / host is 1.00 / 1.00 / 1.00; 552 waited
  less than 0.05 ms, and theirs is 1.08 / 1.62 / 3.21.
- **The bound.** For all 825 retained decode estimates of the 11 runs, the CUDA
  span minus the host clock is at most the time the engine thread took to submit
  that step (with a tolerance of 0.25 ms). A step without a CUDA graph is executed
  eagerly during its submission and loses 94 to 97% of that time; a step with a
  CUDA graph lost 0 to 96% of it here (10th to 90th percentile over the runs).
- **Dynamo's worker shows the same.** Without a CUDA graph it reads 0.73 / 0.95 /
  1.31 ms against 17.3 / 20.6 / 23.1 ms (loaded host) and 0.51 / 0.61 / 1.00 ms
  against 13.3 / 13.7 / 25.7 ms (load average 3 to 4); the launcher 0.59 / 0.78 /
  0.93 ms against 13.8 / 14.5 / 15.8 ms and 0.47 / 0.56 / 0.70 ms against 12.6 /
  12.9 / 15.5 ms. The protocol and the formula are Dynamo's; the port does not
  change them.
- **A worker process removes it.** With `--distributed-executor-backend mp` the
  submission is a message to the worker. The launcher's `gpu_time / wall_time` is
  then 0.953 / 0.997 / 1.042 with a CUDA graph and 0.988 / 0.993 / 0.999 without
  (16.6 ms against 16.5 ms), and Dynamo's worker reads 14.7 / 15.0 / 16.0 ms on
  the host clock for the steps without a CUDA graph.
- **`gpu_time` is not affected.** It is taken between two CUDA events around the
  step and does not depend on when the engine reads an output.

What follows for collected data: the short reading needs the in-process executor,
which vLLM uses only for one worker (TP, PP and DP of 1) when no
`--distributed-executor-backend` is given (read in vLLM 0.34.0 and 0.35.0,
`ParallelConfig`). Every vLLM cell that the collector renders, for either
producer, passes `--distributed-executor-backend mp` (read in
`collector/fpm_forward/runner.py`), so collector cells are not affected; the six
GPU-timed decode cells of the section above have a median `gpu_time / wall_time`
of 1.00 to 1.01. The 16 launcher runs by hand at the top of this record had no
such flag. After these runs the launcher was changed to start the engine with
`--distributed-executor-backend mp` when the caller passes no backend, and to warn
when the engine resolves to the in-process executor. The runs of the
[final-tree matrix](#the-two-clocks-with-the-launchers-default-executor) have
that change: a command without the flag, and one that names `uni`.

### Limits of the parity runs

One model with a step of about 2.5 ms, one GPU, vLLM 0.35.0, a host that was busy
for most runs. The worker-process result of this section forces the executor at
TP 1; engines with two workers are in the section above. Dynamo's worker ran with
an extension built at an older commit than its Python sources. No run of either
producer skipped a point, so the skip paths were not compared, and a dense model
does not reach the real-KV decode warm-up. The tracer adds two CUDA event records
and about ten list appends per step; traced and untraced runs do not differ beyond
the run-to-run spread.

## Matrix on the second intermediate state

The runs above loaded the runtime files of earlier hours of 10 December. The 16
runs of this section loaded the files as they stood at the end of that day
(runtime state `second-intermediate-tree` in [`runs.json.gz`](runs.json.gz), which
lists the sha256 of each): 10 launcher runs by hand (`it2-*`) and 6 collector
cells (`c-it2-*`). The files were not committed; the tree is AISim main
`7ad9c9ec94499022d580bae41881aa78419f8b63` with the change of that hour on top.
Against the state `intermediate-tree`, six of the eleven files differ
(`vllmbench_artifact.py`, `vllmbench_launcher.py`, `vllmbench_preflight.py`,
`vllmbench_scheduler.py`, `vllmbench_timing.py`, `vllmbench_types.py`). Seven
files changed again afterwards, and the [final-tree matrix](#final-tree-matrix)
repeats this matrix on the last state of the files that this record ran. This
section stays in the record for two reasons: its manifest cells wrote the frozen
test fixture, and its launcher runs are the same matrix on another evening, on
which no decode step without a CUDA graph of the two decode `auto` runs read
long, so that their repeat shows what two runs without such steps differ by.
Prefill steps read long on that evening as well
([The host during these runs](#the-host-during-these-runs)).

| | |
| --- | --- |
| Hardware, runtime, model | The workstation GPU, vLLM 0.35.0 and `Qwen/Qwen3-0.6B` of the [launcher runs by hand](#setup), 10 December 2026, 21:28 to 21:52 PST |
| Launcher runs | The command and the engine flags of the 16 launcher runs by hand (capture sizes 1, 2, 4, 8, so decode batches of 9 to 16 run without a CUDA graph). No command names an executor except `it2-decode-host-uni`. Every run recorded the sha256 of the runtime files before it started, and they were the same after it ended |
| Host | One-minute load average 1.1 to 2.8 before a launcher run, recorded for every run. The GPU held no process when a run started |
| Collector cells | The stand-ins of the [collector cells above](#collector-cells-guided-onboarding-without-dynamo): the collector's Slurm executor with stand-in `srun`, `scontrol`, `squeue` and `scancel`, each step in a container made from a local `ubuntu:24.04` image with the host's userland and the vLLM 0.35.0 virtual environment mounted read-only. This stands for a stock vLLM image; no image was pulled. System name `l40s`. The steps did not wait for the GPU |
| Statistics | Launcher runs: median, 10th and 90th percentile by linear interpolation over the points of a class. Collector cells: the rule of the collector cells above. Values are `measured` |

### Launcher runs on the second intermediate state

| Run | Mode | Timing source | Executor backend | Exit | Points | `gpu_timing` | elapsed s | wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| it2-decode-auto | decode | auto | `mp`, the launcher's default | 0 | 75 | complete | 1.98 | 85 |
| it2-prefill-auto | prefill | auto | `mp`, default | 0 | 151 | complete | 2.58 | 78 |
| it2-agg-auto | agg | auto | `mp`, default | 0 | 226 | complete | 4.36 | 81 |
| it2-decode-host | decode | host | `mp`, default | 0 | 75 | unavailable (`disabled_by_flag`) | 1.36 | 77 |
| it2-prefill-host | prefill | host | `mp`, default | 0 | 151 | unavailable (`disabled_by_flag`) | 2.79 | 78 |
| it2-decode-host-uni | decode | host | `uni`, named | 0 | 75 | unavailable (`disabled_by_flag`) | 1.33 | 68 |
| it2-decode-auto-r2 | decode | auto | `mp`, default | 0 | 75 | complete | 2.03 | 77 |
| it2-inv-decode-auto-details-off | decode | auto | `mp`, default | 0 | 75 | invalid (`step_without_iteration_details:ordinal=7`) | 1.32 | 79 |
| it2-inv-decode-cuda-details-off | decode | cuda-event | `mp`, default | 65 | 0 of 75 | invalid, run failed | | 72 |
| it2-sigterm-agg-auto-launcher | agg | auto | `mp`, default | 65 | 39 of 226 | run stopped | | 79 |

- The eight runs with exit code 0 left a rank file with `status: complete`,
  `valid: true` and no skipped point, a merged file and the worker-probe
  sidecar. With `auto` every recorded sample has a `gpu_time` (150, 151 and 301
  samples), with `host` and in the invalid run none has.
- **The executor is recorded.** The `launcher` entry of every accepted rank file
  and of its merged file holds `engine.distributed_executor_backend: mp` with
  `distributed_executor_backend_defaulted: true`, and `uni` with `false` in
  `it2-decode-host-uni`. That run printed the launcher's one `WARNING` about the
  host clock of a decode point's last step; the launcher printed none in any
  other run. The two failed rank files are the scheduler's and hold no
  `launcher` entry; the engine logs of those two runs name the multi-process
  executor.
- No run printed one of vLLM's per-iteration log lines, none left a process of
  its session or a process on the GPU, and no engine log holds `force killing`.

Record delivery and flush steps of the four complete GPU-timed runs, counted as
in [Record delivery and flush steps](#record-delivery-and-flush-steps):

| Run | Steps | Lag 0 | Lag 1 | Lag 2 | Points that waited | Flush steps | Wait s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| it2-decode-auto | 213 | 100 | 75 | 38 | 56 of 75 | 56 | 0.65 |
| it2-decode-auto-r2 | 213 | 100 | 72 | 41 | 56 of 75 | 56 | 0.69 |
| it2-prefill-auto | 176 | 158 | 18 | 0 | 17 of 151 | 17 | 0.21 |
| it2-agg-auto | 386 | 256 | 74 | 56 | 73 of 226 | 73 | 0.72 |

Every step was paired, no record was more than two steps late, and a waiting
point took exactly one flush step (202 of 202). A wait took 9.9 to 12.5 ms per
waiting point, averaged over a run (the last column over the points that
waited). The decode sweep took 1.98 and 2.03 s with GPU timing against 1.36 s on
the host clock; the prefill sweep 2.58 s against 2.79 s.

### Forward indices and repeats on the second intermediate state

A flush step takes no forward index in the runtime files of this state and of
the later one.

- The `forward_index` of every recorded sample is the same in the five decode
  runs with exit code 0, on either clock and with either executor (150 samples
  each: `it2-decode-auto`, `-r2`, `it2-decode-host`, `it2-decode-host-uni` and the
  invalid `auto` run), and in the two prefill runs (151 samples each).
- In a GPU-timed run the worker's `iteration_index` runs ahead of the
  `forward_index` by the flush steps before the sample. The difference is 0 at
  the first sample and grows by one between two points, never inside a point,
  as often as the run took a flush step: 56, 17 and 73 times in the decode,
  prefill and aggregated run. The last forward index is 156, 158 and 312, the
  last iteration index 212, 175 and 385.
- The two decode `auto` runs also agree in every `iteration_index`: both took
  their 56 flush steps at the same points.

Repeat of the decode run (`it2-decode-auto`, `it2-decode-auto-r2`), per point as
the difference of the two retained values over their mean:

| Clock | Points | n | p10 / p50 / p90 / max | Points within 2% | within 10% |
| --- | --- | --- | --- | --- | --- |
| `gpu_time` | CUDA graph, batch 1 to 8 | 56 | 0.13% / 0.26% / 27% / 65% | 45 | 46 |
| `wall_time` | CUDA graph, batch 1 to 8 | 56 | 0.41% / 2.1% / 30% / 56% | 27 | 43 |
| `gpu_time` | no CUDA graph, batch 9 to 16 | 19 | 0.42% / 3.2% / 7.2% / 21% | 9 | 18 |
| `wall_time` | no CUDA graph, batch 9 to 16 | 19 | 0.60% / 2.1% / 9.2% / 21% | 9 | 17 |

Ten of the 56 CUDA-graph points differ by more than 10% on `gpu_time` between the
two runs, as single points did in the [repeats above](#run-to-run-spread). With
the worker in its own process the host clock of a CUDA-graph decode point
differs by 2.1% at the median between the two runs; the three repeats above, on
the in-process executor, spread by 39%.

### Second intermediate state: the two clocks with the default executor

`gpu_time / wall_time` of the retained estimate in one run, and `wall_time -
gpu_time`:

| Run | Points | n | Ratio p10 / p50 / p90 | Difference ms, p10 / p50 / p90 | `wall_time` ms p50 | `gpu_time` ms p50 |
| --- | --- | --- | --- | --- | --- | --- |
| it2-prefill-auto | prefill | 151 | 0.901 / 0.948 / 0.957 | 0.49 / 0.56 / 0.93 | 11.42 | 10.90 |
| it2-agg-auto | prefill | 151 | 0.899 / 0.931 / 0.949 | 0.47 / 0.66 / 1.06 | 11.72 | 11.06 |
| it2-decode-auto | decode, CUDA graph | 56 | 0.980 / 1.004 / 1.031 | -0.08 / -0.01 / 0.05 | 2.48 | 2.49 |
| it2-decode-auto-r2 | decode, CUDA graph | 56 | 0.976 / 1.006 / 1.034 | -0.08 / -0.01 / 0.07 | 2.49 | 2.49 |
| it2-agg-auto | decode, CUDA graph | 56 | 0.993 / 1.006 / 1.021 | -0.05 / -0.01 / 0.02 | 2.47 | 2.48 |
| it2-decode-auto | decode, no CUDA graph | 19 | 0.989 / 0.995 / 1.002 | -0.03 / 0.07 / 0.14 | 12.96 | 12.85 |
| it2-decode-auto-r2 | decode, no CUDA graph | 19 | 0.989 / 0.995 / 1.005 | -0.06 / 0.06 / 0.14 | 12.73 | 12.68 |
| it2-agg-auto | decode, no CUDA graph | 19 | 0.996 / 0.997 / 1.004 | -0.05 / 0.04 / 0.06 | 12.67 | 12.62 |

Host `wall_time` of a host-clock run against the `gpu_time` of the same point in
`it2-decode-auto` or `it2-prefill-auto`:

| Host-clock run | Points | n | `wall_time` ms p10 / p50 / p90 | Ratio to the other run's `gpu_time`, p10 / p50 / p90 |
| --- | --- | --- | --- | --- |
| it2-decode-host (`mp`) | decode, CUDA graph | 56 | 2.21 / 2.45 / 3.60 | 0.941 / 0.985 / 1.395 |
| it2-decode-host (`mp`) | decode, no CUDA graph | 19 | 12.93 / 13.28 / 13.91 | 0.993 / 1.036 / 1.095 |
| it2-decode-host-uni (`uni`) | decode, CUDA graph | 56 | 1.34 / 2.37 / 2.48 | 0.505 / 0.955 / 0.993 |
| it2-decode-host-uni (`uni`) | decode, no CUDA graph | 19 | 0.33 / 0.47 / 0.73 | 0.026 / 0.037 / 0.057 |
| it2-prefill-host (`mp`) | prefill | 151 | 5.35 / 12.71 / 25.15 | 0.740 / 1.197 / 2.367 |

- With the launcher's default executor the host clock of a decode point is the
  step: in one run the two clocks agree within 0.15 ms from the 10th to the 90th
  percentile, with and without a CUDA graph. Single points lie further apart
  (ratio 0.83 to 1.11 with a CUDA graph, 0.87 to 1.01 without).
- A host-clock run with the default executor reads 12.9 to 13.9 ms for the
  steps without a CUDA graph, the size of their `gpu_time` in the GPU-timed
  runs (12.2 to 13.2 ms; both 10th to 90th percentile).
- With `uni` named the same steps read 0.31 to 0.83 ms, 2.5 to 6.4% of their
  `gpu_time` in `it2-decode-auto` (smallest and largest of the 19 points), and
  steps with a CUDA graph read short at the 10th percentile. This is the short
  reading of the launcher runs by hand, now only for a command that names the
  in-process executor, and announced by the launcher's `WARNING`.
- Prefill: `gpu_time` is 5 to 7% below `wall_time` at the median (0.5 to 0.7
  ms), as before. Between the two prefill runs single points differ much more
  than the clocks do (last row); the host-clock run was slower as a whole
  (median 12.7 ms against 11.4 ms, 90th percentile 25.1 ms against 16.3 ms).

### Forced invalid timing and a stop on the second intermediate state

| Run | What was done | Outcome |
| --- | --- | --- |
| it2-inv-decode-auto-details-off | The scratch subclass of [Forced invalid timing](#forced-invalid-timing) that leaves the iteration details off the fifth hand-built step, with `auto` | Exit code 0. All 75 points finish on the host clock, `gpu_timing.status: invalid` (`step_without_iteration_details:ordinal=7`), no `gpu_time` in the file, no flush step, merged file and sidecar written. 7 of the 157 steps had been paired when the fault came. The host clock of its steps without a CUDA graph reads 12.7 to 13.2 ms |
| it2-inv-decode-cuda-details-off | The same fault with `cuda-event` | Exit code 65. The scheduler's failed rank file (`gpu_timing_invalid:step_without_iteration_details:ordinal=7`, no point) is the only file of the result directory; no merged file |
| it2-sigterm-agg-auto-launcher | SIGTERM to the launcher process alone, no child and not the process group, once the log showed 41 started points of the aggregated sweep. The GPU held the worker process (22,064 MiB) at the signal | Exit code 65 (`stopped: signal SIGTERM`) 13.1 s after the signal. The scheduler wrote its failed rank file 0.01 s after the signal (`engine_shutdown: the engine finished every request during the benchmark`), with the 39 points that were complete, each with its `gpu_time`. It is the only file of the result directory. No process of the launcher's session and no process on the GPU two seconds after the exit, no `force killing` line |

In the runs of the state `intermediate-tree` the same stop let the sweep run on
([Stop during a point](#stop-during-a-point)); here the sweep ends with the
signal, as it does on the state `final-tree`. The failed rank file of a stopped
run still says `gpu_timing.status: complete`: the status describes the samples
the file holds, and a failed file is never merged or published.

### Collector cells on the second intermediate state

One guided onboarding flow with the default producer, from an empty directory:
`aisim onboard checkpoint`, `init --model-config`, `plan`, `collect-fpm` (preview,
`--execute --smoke`, `--check-readiness`, `--execute`, `--resume --execute`), then
the perf model and `aisim predict` and `recommend`. The request is the one of the
[collector cells above](#collector-cells-guided-onboarding-without-dynamo) with
the four non-KV byte values declared. A second campaign started the collector's
own entry point (`python3 -m collector.fpm_forward`) with a points manifest of
three prefill and three decode points (`--fpm-benchmark-points-file`).

| Campaign | Clock | Cells | Points per cell (prefill, decode) | `gpu_timing` | Gate step, seconds | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Smoke | `cuda-event` | 2 | 4, 4 | complete | 163.3, 79.5 | Readiness `ready`; no publication, by design |
| Formal | `cuda-event` | 2 | 271, 83 | complete | 85.5, 81.2 | 354 rows under `vllm_selfbench_ar_model_step_cuda_v1`, schema 7 |
| Points manifest | `cuda-event` | 2 | 3, 3 | complete | 79.2, 79.1 | 6 rows under the same policy; the result files are a test fixture |

- All six gate steps ended with exit code 0, a complete and valid rank file, the
  merged file and the sidecar. The first step includes the build of the
  FlashInfer sampling kernels, which the later steps reused (its engine start
  took 100.6 s, that of the next cell 27.9 s). The staged `vllmbench_*.py`
  files of all six cells are those of the state `second-intermediate-tree`.
- **Commands.** The smoke command took 248 s, the formal collection 172 s, the
  readiness check 1.2 s. `collect-fpm --resume --execute` on the finished
  campaign took 2.4 s and started no step. The manifest campaign took 165 s.
- **Clock and executor.** The first `--execute` read vLLM 0.35.0 in the
  container and the plan derived `cuda-event`. Every cell passes
  `--distributed-executor-backend mp`, and its rank file records `mp` with
  `distributed_executor_backend_defaulted: false`.
- **The two clocks.** `gpu_time / wall_time` of the formal cells: 0.940, 0.951,
  0.971 (10th, 50th, 90th percentile) over the 271 prefill points and 1.004,
  1.010, 1.018 over the 83 decode points.
- **Flush steps.** The decode cells took one flush step for every point (83 of
  83, 0.80 s in the formal cell), the formal prefill cell for 21 of 271 points
  (0.18 s).
- **Perf model.** `RustForwardPassPerfModel.best_available` (direct FPM
  interpolation, fallback denied), built from the tree of that hour, loads the pair and
  returns for each of the 354 measured points the row's `latency_ms`, which is
  the `gpu_time` of the point in the rank file times 1,000 (largest relative
  difference 0). No row equals the host-clock time of its point.
- **Replay.** `aisim predict` with the plan's `predict/pilot.yaml` completed 4 of
  4 requests with estimator `fpm_interpolation`: TTFT 10.877 ms, the table row
  of the prefill batch (2 requests, 128 new tokens), ITL 2.505 ms and 660.4
  output tokens per second. `aisim recommend` gives the same throughput.
- **Fixture.** The rank file, the merged file and the sidecar of the two
  manifest cells are kept, unchanged, as
  `python/aisim/tests/unit/collector/fixtures/vllmbench_qwen3_06b_vllm_0350`;
  `tests/unit/collector/test_fpm_vllmbench_real_fixture.py` reads them without
  vLLM, publishes them and prices the six rows with the Rust loader.

### Limits of the matrix on the second intermediate state

One dense model with a step of about 2.5 ms, one GPU, TP 1, DP 1, vLLM 0.35.0,
single samples. Attention DP, tensor parallelism 2 and an MoE model ran on these
files in the second two-GPU allocation
([Two GPUs on the later states](#two-gpus-on-the-later-states)), which also
shows what the scheduler of this state does when the ranks of a group differ in
GPU timing in the capacity exchange: it refuses the group. The files of
`final-tree` put such a group on the host clock under `auto`. Dynamo's worker
was not run again: the 22 pairs of the [parity section](#the-same-benchmark)
are of the state `intermediate-tree`. Not run on these files either: a formal
collection of the pending-memory request, `validate-collection`, the host-clock
campaign and the mixed-clock refusal of the collector cells above; a stock vLLM
container image; the Kubernetes executor. The smoke of the pending-memory
request was run once (two cells of 65 s, both `ready`, not among these records)
to see when the note about the missing memory observer is printed:
`onboard plan` and the preview of a request that names no vLLM version print
none; the first `--execute` prints it after it has read the version of the
image and before the first cell starts; a request that names its version gets
it from `onboard plan`. The opt-in GPU
test passed on these files with vLLM 0.35.0 (five cases, 351 s) and with vLLM
0.34.0 (five cases, 400 s, on the host clock); it is no measurement of this
record.

## Final-tree matrix

The runs above loaded earlier states of the runtime files. The 18 runs of this
section loaded the last state of the files that this record ran (runtime state
`final-tree` in [`runs.json.gz`](runs.json.gz), which lists the sha256 of each): 12
launcher runs by hand (`ft-*`) and 6 collector cells (`c-ft-*`). The files were
not committed; the tree is AISim main
`8e9c22ee665c7a46319c99c962d6535b3629d8bb` with this change on top. Against the
state `second-intermediate-tree`, seven of the eleven files differ
(`vllmbench_artifact.py`, `vllmbench_launcher.py`, `vllmbench_preflight.py`,
`vllmbench_scheduler.py`, `vllmbench_sync.py`, `vllmbench_timing.py`,
`vllmbench_types.py`); against `intermediate-tree`, the same seven. The matrix
is the one of the
[second intermediate state](#matrix-on-the-second-intermediate-state), with a
second prefill run and a run on vLLM 0.34.0 added. The two-GPU runs on the same
files are in [Two GPUs on the later states](#two-gpus-on-the-later-states).

| | |
| --- | --- |
| Hardware, runtime, model | The workstation GPU, vLLM 0.35.0 and `Qwen/Qwen3-0.6B` of the [launcher runs by hand](#setup); one launcher run on vLLM 0.34.0. 11 December 2026, 17:18 to 18:19 PST |
| Launcher runs | The command and the engine flags of the 16 launcher runs by hand (capture sizes 1, 2, 4, 8, so decode batches of 9 to 16 run without a CUDA graph). No command names an executor except `ft-decode-host-uni`. Every run recorded the sha256 of the runtime files before it started, and they were the same after it ended and after the last run of this section |
| Host | One-minute load average 1.1 to 2.9 before a launcher run, recorded for every run. The GPU held no process when a run started. The steps that the host drives (prefill, and decode without a CUDA graph) read long now and then on both clocks; see [The host during these runs](#the-host-during-these-runs) |
| Collector cells | The stand-ins of the [collector cells above](#collector-cells-guided-onboarding-without-dynamo): the collector's Slurm executor with stand-in `srun`, `scontrol`, `squeue` and `scancel`, each step in a container made from a local `ubuntu:24.04` image with the host's userland and the vLLM 0.35.0 virtual environment mounted read-only. This stands for a stock vLLM image; no image was pulled. System name `l40s`. The steps did not wait for the GPU |
| Statistics | Launcher runs: median, 10th and 90th percentile by linear interpolation over the points of a class. Collector cells: the rule of the collector cells above. Values are `measured` |

### Launcher runs on the final tree

| Run | vLLM | Mode | Timing source | Executor backend | Exit | Points | `gpu_timing` | elapsed s | wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ft-decode-auto | 0.35.0 | decode | auto | `mp`, the launcher's default | 0 | 75 | complete | 1.79 | 78 |
| ft-prefill-auto | 0.35.0 | prefill | auto | `mp`, default | 0 | 151 | complete | 2.46 | 78 |
| ft-agg-auto | 0.35.0 | agg | auto | `mp`, default | 0 | 226 | complete | 4.31 | 80 |
| ft-decode-host | 0.35.0 | decode | host | `mp`, default | 0 | 75 | unavailable (`disabled_by_flag`) | 1.47 | 77 |
| ft-prefill-host | 0.35.0 | prefill | host | `mp`, default | 0 | 151 | unavailable (`disabled_by_flag`) | 2.55 | 78 |
| ft-decode-host-uni | 0.35.0 | decode | host | `uni`, named | 0 | 75 | unavailable (`disabled_by_flag`) | 1.47 | 68 |
| ft-decode-auto-r2 | 0.35.0 | decode | auto | `mp`, default | 0 | 75 | complete | 2.28 | 78 |
| ft-prefill-auto-r2 | 0.35.0 | prefill | auto | `mp`, default | 0 | 151 | complete | 2.28 | 77 |
| ft-inv-decode-auto-details-off | 0.35.0 | decode | auto | `mp`, default | 0 | 75 | invalid (`step_without_iteration_details:ordinal=7`) | 1.52 | 77 |
| ft-inv-decode-cuda-details-off | 0.35.0 | decode | cuda-event | `mp`, default | 65 | 0 of 75 | invalid, run failed | | 70 |
| ft-sigterm-agg-auto-launcher | 0.35.0 | agg | auto | `mp`, default | 65 | 39 of 226 | run stopped | | 76 |
| ft-v034-agg-auto | 0.34.0 | agg | auto | `mp`, default | 0 | 226 | unavailable (`vllm_version_below_0.35.0`) | 3.47 | 97 |

- The ten runs with exit code 0 left a rank file with `status: complete`,
  `valid: true` and no skipped point, a merged file and the worker-probe
  sidecar. With `auto` on vLLM 0.35.0 every recorded sample has a `gpu_time`
  (150, 151 and 301 samples); with `host`, in the invalid run and on vLLM
  0.34.0 none has, and the file holds no `measured_gpu_iteration_seconds`. The
  `host` files and the 0.34.0 file hold no diagnostics of GPU timing either.
  All twelve rank files hold `capacity.common.gpu_timing_off_rank`, `null` in
  these single-rank runs; no file of an earlier state has the key.
- **The executor is recorded.** The `launcher` entry of every accepted rank file
  and of its merged file holds `engine.distributed_executor_backend: mp` with
  `distributed_executor_backend_defaulted: true`, and `uni` with `false` in
  `ft-decode-host-uni`. That run printed the launcher's one `WARNING` about the
  host clock of a decode point's last step; the launcher printed none in any
  other run. The two failed rank files are the scheduler's and hold no
  `launcher` entry; the engine logs of those two runs name the multi-process
  executor.
- **vLLM 0.34.0.** `ft-v034-agg-auto` ran on the host clock (the launcher says
  `timing source: the host clock (vllm_version_below_0.35.0)`). The `producer`
  block of its rank file and of its merged file names `vllm_version: 0.34.0`,
  `tested_versions: ["0.34.0", "0.35.0"]` and `vllm_version_tested: true`.
- No run printed one of vLLM's per-iteration log lines, none left a process of
  its session or a process on the GPU, and no engine log holds `force killing`.

Record delivery and flush steps of the five complete GPU-timed runs, counted as
in [Record delivery and flush steps](#record-delivery-and-flush-steps):

| Run | Steps | Lag 0 | Lag 1 | Lag 2 | Points that waited | Flush steps | Wait s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ft-decode-auto | 213 | 100 | 59 | 54 | 56 of 75 | 56 | 0.53 |
| ft-decode-auto-r2 | 213 | 100 | 81 | 32 | 56 of 75 | 56 | 0.69 |
| ft-prefill-auto | 176 | 158 | 18 | 0 | 17 of 151 | 17 | 0.20 |
| ft-prefill-auto-r2 | 176 | 158 | 18 | 0 | 17 of 151 | 17 | 0.16 |
| ft-agg-auto | 386 | 256 | 76 | 54 | 73 of 226 | 73 | 0.70 |

Every step was paired, no record was more than two steps late, and a waiting
point took exactly one flush step (219 of 219). A wait took 9.5 to 12.2 ms per
waiting point, averaged over a run (the last column over the points that
waited). The decode sweep took 1.79 and 2.28 s with GPU timing against 1.47 s on
the host clock; the prefill sweep 2.46 and 2.28 s against 2.55 s (18 of the 151
prefill samples of `ft-prefill-host` read over 16 ms, 4 and 2 in the two
GPU-timed runs; see [The host during these runs](#the-host-during-these-runs)).

### Forward indices and repeats

A flush step takes no forward index in the runtime files of this change.

- The `forward_index` of every recorded sample is the same in the five decode
  runs with exit code 0, on either clock and with either executor (150 samples
  each: `ft-decode-auto`, `-r2`, `ft-decode-host`, `ft-decode-host-uni` and the
  invalid `auto` run), in the three prefill runs (151 samples each) and in the
  aggregated runs on vLLM 0.35.0 and 0.34.0 (301 samples each).
- In a GPU-timed run the worker's `iteration_index` runs ahead of the
  `forward_index` by the flush steps before the sample. The difference is 0 at
  the first sample and grows by one between two points, never inside a point,
  as often as the run took a flush step: 56, 17 and 73 times in the decode,
  prefill and aggregated run. The last forward index is 156, 158 and 312, the
  last iteration index 212, 175 and 385.
- The two decode `auto` runs also agree in every `iteration_index`, and so do
  the two prefill `auto` runs: each pair took its flush steps at the same
  points.

Repeats (`ft-decode-auto` and `-r2`, `ft-prefill-auto` and `-r2`), per point as
the difference of the two retained values over their mean:

| Clock | Points | n | p10 / p50 / p90 / max | Points within 2% | within 10% |
| --- | --- | --- | --- | --- | --- |
| `gpu_time` | decode, CUDA graph, batch 1 to 8 | 56 | 0.04% / 0.16% / 38% / 48% | 47 | 47 |
| `wall_time` | decode, CUDA graph, batch 1 to 8 | 56 | 0.27% / 2.3% / 41% / 49% | 25 | 45 |
| `gpu_time` | decode, no CUDA graph, batch 9 to 16 | 19 | 0.53% / 15% / 44% / 92% | 6 | 9 |
| `wall_time` | decode, no CUDA graph, batch 9 to 16 | 19 | 0.55% / 14% / 44% / 92% | 6 | 9 |
| `gpu_time` | prefill | 151 | 0.59% / 4.0% / 18% / 88% | 40 | 111 |
| `wall_time` | prefill | 151 | 0.46% / 3.4% / 17% / 86% | 52 | 112 |

A point holds one retained sample, so one long step moves it. 9 of the 56
CUDA-graph points differ by more than 10% on `gpu_time` between the two decode
runs, as single points did in the [repeats above](#run-to-run-spread). The
points without a CUDA graph spread more than on the
[second intermediate state](#forward-indices-and-repeats-on-the-second-intermediate-state):
the decode samples of `ft-decode-auto` met none of the long steps of the next
section, those of `ft-decode-auto-r2` met 16.

### The host during these runs

A step without a CUDA graph (decode batches of 9 to 16, about 12.7 ms) and a
prefill step are driven by the host: the worker's Python thread submits the
kernels. Such steps read long now and then on this workstation, on both clocks
alike (`gpu_time / wall_time` stays within 0.988 to 1.007 on every such decode
point of the three GPU-timed runs of this section).

- **Prefill steps** read long in every run of this section: of the 151 prefill
  samples of a run, 4, 12, 18, 2 and 4 read over 16 ms (`ft-prefill-auto`,
  `ft-agg-auto`, `ft-prefill-host`, `ft-prefill-auto-r2`, `ft-v034-agg-auto`;
  in the run with the fewest, nine in ten prefill samples take 11.4 ms or
  less; the longest sample of a run is 25 to 34 ms), at other points in each
  run. The runs of the state `second-intermediate-tree` met them as well (12,
  14 and 49 of 151 in `it2-prefill-auto`, `it2-agg-auto` and
  `it2-prefill-host`).
- **Decode steps without a CUDA graph** are the last 38 recorded samples of a
  decode sweep. The first and the third launcher run and a probe run before
  them met no long one; from the fourth run on they came and went.

Counted over the 38 recorded decode step samples without a CUDA graph of a run,
with `gpu_time` (in a host-clock run `wall_time`) over 16 ms:

| Runs | When, PST | Samples over 16 ms, of 38 | Median ms | Largest ms |
| --- | --- | --- | --- | --- |
| probe, decode `auto` | 17:17 | 0 | 12.6 | 13.0 |
| ft-decode-auto, ft-agg-auto | 17:18, 17:21 | 0, 0 | 12.7, 12.9 | 13.3, 14.2 |
| ft-decode-host, ft-decode-auto-r2, ft-inv-decode-auto-details-off, ft-v034-agg-auto | 17:22 to 17:35 | 16, 16, 15, 1 | 15.7, 14.6, 15.3, 13.6 | 33.4, 34.1, 36.2, 26.7 |
| control, decode `auto`, twice, beside a sampler of the worker's core | 17:35 to 17:38 | 3, 12 | 13.1, 13.7 | 30.2, 30.7 |
| control, decode `auto`, the launcher held on four CPUs, beside the sampler | 17:39 | 10 | 14.9 | 31.9 |
| probe, decode `auto`, after a wait | 18:00 | 6 | 13.8 | 30.0 |
| second pass: decode `auto`, agg `auto`, decode `host`, the repeat of decode `auto`, the invalid `auto` run, agg on vLLM 0.34.0 | 18:02 to 18:13 | 6, 2, 16, 0, 1, 19 | 13.9, 13.7, 13.7, 12.4, 13.8, 15.7 | 32.3, 28.3, 35.6, 12.7, 16.0, 33.2 |
| it2-decode-auto, it2-decode-auto-r2, it2-agg-auto | 10 December, 21:28 to 21:52 | 0, 0, 2 | 13.1, 12.9, 12.9 | 15.7, 14.3, 32.5 |

All runs of the table loaded the files of this state, except the last row
(the state `second-intermediate-tree`).

- **What a long step goes with.** The time of such a step follows the clock
  frequency of the core that the worker's main thread runs on. Three control
  runs with the command of `ft-decode-auto` ran beside a sampler that read,
  every 4 ms, the CPU that the main thread of the worker process last ran on
  and that CPU's `scaling_cur_freq`; the sampler changes nothing on the host.
  A step sample over 16 ms (16 to 32 ms) ran on a core at 1.3 to 3.7 GHz
  (median of a run 1.5, 1.9 and 2.5 GHz); a sample of 12.3 to 16.0 ms ran on a
  core at 2.9 to 4.8 GHz (median 4.3, 4.5 and 4.3 GHz). Over the 38 samples of
  a run the step time and the reciprocal of the frequency correlate with a
  coefficient of 0.99, 0.98 and 0.98. The host's frequency driver is
  `intel_pstate` with the governor `powersave`, under which an idle core falls
  to 1.2 GHz, and the worker's main thread changed its core 156, 242 and 314
  times while the sampler ran. With the launcher and its processes held on
  four CPUs (`taskset`, third control) the long steps stayed (10 of 38).
- **What was not found.** Why the thread meets slow cores in one run and not
  in the next. A thread that spins on the clock for 10 s saw no gap over
  0.5 ms before the runs, no other process held the GPU, and memory was not
  short. Other work on the host started short-lived processes all the time
  during these hours, and the host's security agent used 3 to 10% of a core.
  The governor was not changed for these runs.
- **Second pass.** 43 minutes after the first pass, after one more probe that
  met the long steps, the twelve runs were made again. Five of its six runs
  with such steps met them again, so the first pass stays the record.
  Every exit code and every count of the second pass equals the first (points,
  flush steps, forward and iteration indices of every sample), except that the
  stopped run kept 40 points and not 39. Its clocks: decode with a CUDA graph,
  `wall_time - gpu_time` from the 10th to the 90th percentile -0.06 to
  0.16 ms, -0.07 to 0.02 ms and -0.09 to 0.08 ms; without a CUDA graph -0.05
  to 0.10 ms, 0.03 to 0.08 ms and -0.09 to 0.11 ms; prefill ratio at the
  median 0.925, 0.939 and 0.937.
- **The second pass did not compile the model.** Each of its runs wrote to the
  path of the first-pass run of its name, whose directory had been moved
  aside. vLLM keys its compile cache by the engine configuration, which holds
  the benchmark block with the output path, so every engine of the second
  pass loaded the compiled model that the first-pass run of its name had left
  in the cache (0.4 to 1.0 s where every run of the first pass compiled for
  15 to 18 s). A launcher run of the second pass took 42 to 69 s, and its rank
  file records `limits.num_gpu_blocks: 2920` where the files of the first pass
  record 2888. With these files a launcher run with an output path of its own
  compiled the model, as every run of the first pass, the probes and the
  controls did. Later files keep the benchmark block out of the key
  ([record](../fpm_vllmbench_compile_cache_20261228/README.md)).
- The probe, control and second-pass runs are no records of this section. The
  `forward_index` and the `iteration_index` of every sample of their decode
  `auto` runs equal those of `ft-decode-auto` (7 runs), and likewise for the
  other runs of the second pass against the first-pass run of their name.

### The two clocks with the launcher's default executor

`gpu_time / wall_time` of the retained estimate in one run, and `wall_time -
gpu_time`:

| Run | Points | n | Ratio p10 / p50 / p90 | Difference ms, p10 / p50 / p90 | `wall_time` ms p50 | `gpu_time` ms p50 |
| --- | --- | --- | --- | --- | --- | --- |
| ft-prefill-auto | prefill | 151 | 0.889 / 0.926 / 0.957 | 0.49 / 0.56 / 0.84 | 11.32 | 10.80 |
| ft-prefill-auto-r2 | prefill | 151 | 0.871 / 0.925 / 0.952 | 0.50 / 0.62 / 0.86 | 8.99 | 8.13 |
| ft-agg-auto | prefill | 151 | 0.888 / 0.925 / 0.956 | 0.51 / 0.67 / 1.01 | 11.52 | 10.91 |
| ft-decode-auto | decode, CUDA graph | 56 | 0.990 / 1.003 / 1.018 | -0.04 / -0.01 / 0.03 | 2.47 | 2.48 |
| ft-decode-auto-r2 | decode, CUDA graph | 56 | 0.973 / 1.002 / 1.026 | -0.06 / 0.00 / 0.06 | 2.49 | 2.48 |
| ft-agg-auto | decode, CUDA graph | 56 | 0.992 / 1.007 / 1.018 | -0.04 / -0.02 / 0.02 | 2.47 | 2.48 |
| ft-decode-auto | decode, no CUDA graph | 19 | 0.993 / 0.996 / 1.004 | -0.05 / 0.06 / 0.09 | 12.52 | 12.48 |
| ft-decode-auto-r2 | decode, no CUDA graph | 19 | 0.991 / 0.998 / 1.006 | -0.10 / 0.05 / 0.11 | 14.31 | 14.28 |
| ft-agg-auto | decode, no CUDA graph | 19 | 0.994 / 0.996 / 1.001 | -0.01 / 0.05 / 0.08 | 12.79 | 12.75 |

Host `wall_time` of a host-clock run against the `gpu_time` of the same point in
`ft-decode-auto` or `ft-prefill-auto`:

| Host-clock run | Points | n | `wall_time` ms p10 / p50 / p90 | Ratio to the other run's `gpu_time`, p10 / p50 / p90 |
| --- | --- | --- | --- | --- |
| ft-decode-host (`mp`) | decode, CUDA graph | 56 | 2.19 / 2.41 / 3.72 | 0.934 / 0.973 / 1.484 |
| ft-decode-host (`mp`) | decode, no CUDA graph | 19 | 13.65 / 14.38 / 16.01 | 1.093 / 1.145 / 1.304 |
| ft-decode-host-uni (`uni`) | decode, CUDA graph | 56 | 0.90 / 2.18 / 2.53 | 0.378 / 0.884 / 1.001 |
| ft-decode-host-uni (`uni`) | decode, no CUDA graph | 19 | 0.32 / 0.43 / 0.63 | 0.026 / 0.034 / 0.050 |
| ft-prefill-host (`mp`) | prefill | 151 | 4.83 / 11.85 / 16.48 | 0.969 / 1.120 / 1.761 |

- With the launcher's default executor the host clock of a decode point is the
  step: at the median the two clocks of one run differ by 0.06 ms or less, with
  and without a CUDA graph, and from the 10th to the 90th percentile they
  agree within 0.11 ms in all three runs. 74, 71 and 73 of the 75 decode
  points of a run lie within 0.15 ms (56, 53 and 54 of the 56 with a CUDA
  graph). One point of `ft-decode-auto-r2` reads more than 1 ms over its
  `gpu_time` (1.5 ms), none in the other two runs. The host clock is never
  short by more than 0.14 ms.
- A host-clock run with the default executor reads 13.7 to 16.0 ms for the
  steps without a CUDA graph, the size of their `gpu_time` in the GPU-timed
  runs (12.3 to 12.7 ms, 12.4 to 19.5 ms and 12.6 to 13.0 ms; all 10th to 90th
  percentile). The decode samples of `ft-decode-host` and of
  `ft-decode-auto-r2` met the long steps of the host, those of the other two
  runs did not.
- With `uni` named the same steps read 0.31 to 0.78 ms, 2.5 to 6.2% of their
  `gpu_time` in `ft-decode-auto` (smallest and largest of the 19 points), and
  steps with a CUDA graph read short at the 10th percentile. This is the short
  reading of the launcher runs by hand, now only for a command that names the
  in-process executor, and announced by the launcher's `WARNING`.
- Prefill: `gpu_time` is 7% below `wall_time` at the median (0.6 to 0.7 ms), as
  before. Between two prefill runs single points differ much more than the
  clocks do (last row; against `ft-prefill-auto-r2` the ratio is 1.075, 1.158,
  1.852).

### Forced invalid timing and a stop on the final tree

| Run | What was done | Outcome |
| --- | --- | --- |
| ft-inv-decode-auto-details-off | The scratch subclass of [Forced invalid timing](#forced-invalid-timing) that leaves the iteration details off the fifth hand-built step, with `auto` | Exit code 0. All 75 points finish on the host clock, `gpu_timing.status: invalid` (`step_without_iteration_details:ordinal=7`), no `gpu_time` in the file, no flush step, merged file and sidecar written. 7 of the 157 steps had been paired when the fault came. The host clock of its steps without a CUDA graph reads 13.2 to 27.9 ms, with the long steps of the host |
| ft-inv-decode-cuda-details-off | The same fault with `cuda-event` | Exit code 65. The scheduler's failed rank file (`gpu_timing_invalid:step_without_iteration_details:ordinal=7`, no point) is the only file of the result directory; no merged file. The launcher names the file as kept |
| ft-sigterm-agg-auto-launcher | SIGTERM to the launcher process alone, no child and not the process group, once the log showed 40 started points of the aggregated sweep. The GPU held the worker process (22,064 MiB) at the signal | Exit code 65 (`stopped: signal SIGTERM`) 12.9 s after the signal. The scheduler wrote its failed rank file 0.02 s after the signal (`engine_shutdown: the engine finished every request during the benchmark`), with the 39 points that were complete, each with its `gpu_time`. It is the only file of the result directory. No process of the launcher's session and no process on the GPU two seconds after the exit, no `force killing` line |

In the runs of the state `intermediate-tree` the same stop let the sweep run on
([Stop during a point](#stop-during-a-point)); here the sweep ends with the
signal. The failed rank file of a stopped run still says `gpu_timing.status:
complete`: the status describes the samples the file holds, and a failed file is
never merged or published.

### Collector cells on the final tree

One guided onboarding flow with the default producer, from an empty directory:
`aisim onboard checkpoint`, `init --model-config`, `plan`, `collect-fpm` (preview,
`--execute --smoke`, `--check-readiness`, `--execute`, `--resume --execute`), then
the perf model and `aisim predict` and `recommend`. The request is the one of the
[collector cells above](#collector-cells-guided-onboarding-without-dynamo) with
the four non-KV byte values declared. A second campaign started the collector's
own entry point (`python3 -m collector.fpm_forward`) with a points manifest of
three prefill and three decode points (`--fpm-benchmark-points-file`).

| Campaign | Clock | Cells | Points per cell (prefill, decode) | `gpu_timing` | Gate step, seconds | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Smoke | `cuda-event` | 2 | 4, 4 | complete | 156.9, 79.1 | Readiness `ready`; no publication, by design |
| Formal | `cuda-event` | 2 | 271, 83 | complete | 87.5, 81.3 | 354 rows under `vllm_selfbench_ar_model_step_cuda_v1`, schema 7 |
| Points manifest | `cuda-event` | 2 | 3, 3 | complete | 79.1, 79.0 | 6 rows under the same policy |

- All six gate steps ended with exit code 0, a complete and valid rank file, the
  merged file and the sidecar. The first step includes the build of the
  FlashInfer sampling kernels, which the later steps reused. The staged
  `vllmbench_*.py` files of all six cells are those of the state `final-tree`;
  the staged `fpm_exec.sh` is the file of this change
  (`81c0857912db625a5749e2f352e1d2444d45838323e79058d6b6c01f586e1d0f`). The
  preflight of a cell found 126 names on vLLM 0.35.0.
- **Commands.** The smoke command took 241 s, the formal collection 173 s, the
  readiness check 1.1 s. `collect-fpm --resume --execute` on the finished
  campaign took 2.2 s and started no step. The manifest campaign took 164 s.
- **Clock and executor.** The first `--execute` read vLLM 0.35.0 in the
  container and the plan derived `cuda-event`. Every cell passes
  `--distributed-executor-backend mp`, and its rank file records `mp` with
  `distributed_executor_backend_defaulted: false`.
- **The two clocks.** `gpu_time / wall_time` of the formal cells: 0.934, 0.950,
  0.972 (10th, 50th, 90th percentile) over the 271 prefill points and 0.998,
  1.009, 1.019 over the 83 decode points.
- **Flush steps.** The decode cells took one flush step for every point (83 of
  83, 0.83 s in the formal cell), the formal prefill cell for 21 of 271 points
  (0.17 s).
- **Perf model.** `RustForwardPassPerfModel.best_available` (direct FPM
  interpolation, fallback denied), built from this tree, loads the pair and
  returns for each of the 354 measured points the row's `latency_ms`, which is
  the `gpu_time` of the point in the rank file times 1,000 (largest relative
  difference 0). No row equals the host-clock time of its point.
- **Replay.** `aisim predict` with the plan's `predict/pilot.yaml` completed 4 of
  4 requests with estimator `fpm_interpolation`: TTFT 11.184 ms, the table row
  of the prefill batch (2 requests, 128 new tokens), ITL 2.505 ms and 656.2
  output tokens per second. `aisim recommend` gives the same throughput.
- **Fixture.** The frozen files under
  `python/aisim/tests/unit/collector/fixtures/vllmbench_qwen3_06b_vllm_0350`
  were written by the manifest cells of the
  [second intermediate state](#collector-cells-on-the-second-intermediate-state)
  (`c-it2-manifest-*`, runtime state `second-intermediate-tree`) and were not
  replaced. The rank file and the merged file that the manifest cells of this
  section wrote hold one key more, `capacity.common.gpu_timing_off_rank`
  (`null` in a single-rank file); every other key path is the same in the files
  of the two campaigns, and the sidecars have the same keys.
  `tests/unit/collector/test_fpm_vllmbench_real_fixture.py`, which reads the
  frozen files without vLLM, publishes them and prices the six rows with the
  Rust loader, passes on this tree.

### What changed since the second intermediate state

The seven files that differ from the state `second-intermediate-tree` changed
these behaviours. A row says which run of this record shows the behaviour on a
real engine, or that none does.

| Behaviour of the files of `final-tree` | Shown by |
| --- | --- |
| Under `auto`, an attention-DP group whose ranks differ in GPU timing in the capacity exchange runs on the host clock. The rank that gives its GPU timing up ends like a rank that never had it, `gpu_timing.status: unavailable` with a reason that names the peer rank, so the rank files of the group agree and the launcher merges them. `capacity.common` of a rank file names the lowest rank without GPU timing in `gpu_timing_off_rank` | `cl3-gate-dp2-*-auto-*` ([two GPUs](#a-group-whose-ranks-differ-in-gpu-timing)); the key is in every rank file that a scheduler of this state wrote |
| Under `cuda-event`, a rank whose scheduler finds no GPU timing writes its failed rank file before it fails, and the launcher's line names the file | `cl3-gate-dp2-decode-cuda-*` |
| A positive `--shutdown-timeout` no longer puts the engine into vLLM's drain mode: the launcher builds EngineCore to abort at a shutdown and keeps the value as the time the engine processes get to exit | `cl3-sdt-sigterm-dp2-agg-auto-launcher` ([stop](#stop-during-a-point-on-the-later-states)) |
| The launcher warns about the host clock for every executor that runs the worker inside EngineCore, also one named by its import path | `cl3-unicls-tp1-decode-auto` |
| The launcher's line for a rank file that it keeps reads `kept, not replaced by a failed artifact of the launcher` | `ft-inv-decode-cuda-details-off`, `ft-sigterm-agg-auto-launcher` |
| The preflight also holds the fields of the vLLM objects that the scheduler builds by hand against the installed vLLM (it finds 126 names on vLLM 0.35.0 with GPU timing) | The preflight of every `c-ft-*` cell |
| A rank file that is JSON and no rank artifact ends the launcher with exit code 65 and a traceback on stderr; a JSON number that no float holds is such a file | No run of this record: unit tests only |
| The text of `vllmbench_launcher.py --help` on `--scheduler-cls` | No run of this record |

### Limits of the final-tree runs

One dense model with a step of about 2.5 ms, one GPU, TP 1, DP 1, vLLM 0.35.0
(one launcher run on 0.34.0), single samples, on a host whose host-driven steps
read long now and then. Attention DP, tensor parallelism 2 and an MoE model ran
on these files on two other GPUs
([Two GPUs on the later states](#two-gpus-on-the-later-states), with
[limits of their own](#limits-of-the-later-two-gpu-runs)), by hand and not in
a collector cell. Dynamo's worker was not run again: the 22 pairs of the
[parity section](#the-same-benchmark) are of the state `intermediate-tree`.
Not run on these files either: the pending-memory request,
`validate-collection`, the host-clock campaign and the mixed-clock refusal of
the collector cells above; a stock vLLM container image; the Kubernetes
executor and a real Slurm allocation. The opt-in GPU test passed on these files
with vLLM 0.35.0 (five cases, 346 s) and with vLLM 0.34.0 (five cases, 299 s,
on the host clock); it is no measurement of this record.

## Two GPUs on the later states

Two more allocations of the cluster repeated the two-GPU matrix on the two later
states of the runtime files and added cases for what had changed for two ranks:
54 runs on the state `second-intermediate-tree` (records `cl2-*` of
[`runs.json.gz`](runs.json.gz)) and 74 runs on the state `final-tree` (records
`cl3-*`). They start the launcher by hand, as the 43 runs of the
[first allocation](#two-gpus-attention-dp-and-tensor-parallelism) do. The
second and the third allocation are those of this record, in this order.

| | Second allocation (`cl2-*`) | Third allocation (`cl3-*`) |
| --- | --- | --- |
| Cluster, job | Slurm job 7309123: one node, 2 GPUs and 32 CPUs, 10 December 2026 22:50:39 to 11 December 01:02:03 PST (2 h 11 min), cancelled at the end | Slurm job 7357070: 2 GPUs and 32 CPUs of another node, 11 December 2026 15:01:38 to 17:05:47 PST (2 h 4 min), cancelled at the end |
| Benchmark code | The `vllmbench_*.py` files of the working tree, copied at 2026-12-11T06:45:30Z: the state `second-intermediate-tree` | The files copied at 2026-12-11T22:58:27Z: the state `final-tree` |
| Code identity | The 11 sha256 values were checked on the node at the start and at the end of the allocation, and against the working tree after it | The same |
| Hardware, runtime, models | Those of the first allocation: 2 x NVIDIA L40S (46,068 MiB each), driver 620.70.10; vLLM 0.35.0 (`__commit_id__` `g4cc0dd4cb`), torch 2.14.0+cu130, Python 3.12.3 in a new virtual environment on the node-local disk, where `import dynamo` and `import aisim` fail; no container image; the MoE model and the dense model of the first allocation at the same revisions | The same kind of GPU, the same driver and the same software, on another node. Its two GPUs sit on different NUMA nodes of the host, and the 32 CPUs are eight cores with their sibling threads beside each GPU |
| Engine flags | Those of the first allocation. No run passes `--no-async-scheduling`; a run passes `--distributed-executor-backend` only where its name says `uni` | The same, and the two `tp2n-*` runs add `--disable-custom-all-reduce` |
| NCCL | Every run has `NCCL_P2P_DISABLE=1` in its environment. Without it the first two-rank start of the allocation hung in vLLM's worker start-up, in `PyNcclCommunicator._init_comm`, before a scheduler existed | No run sets the variable. The first two-rank run of the allocation was started without it and finished, and so did every later run |
| Python bytecode | The run scripts switch the bytecode cache off (`PYTHONDONTWRITEBYTECODE=1`), so every process of a run compiles its imports | The same for the first six starts, which took 143 to 168 s on this node. From the seventh start on the launcher and its engine processes use a bytecode cache on the node-local disk (`PYTHONPYCACHEPREFIX`). This changes the seconds of a start and nothing that is measured |
| Host | A node shared with other jobs: one-minute load average 2.5 to 70 at the start of a run (median 11.8) | A shared node as well: 81 to 159 at the start of the first ten runs, 14 to 81 for the next twelve, 1.1 to 7.1 for the other 52 (median 1.9) |
| Faults | Scratch subclasses of the scheduler, named with `--scheduler-cls`, close the timing decision of one rank, drop a sample, hold a flush output back or count the passes of a wait. They are not files of the repository; the archives hold them | The same, and one more subclass (`gatemix-*`) |
| Statistics | Median, 10th and 90th percentile by linear interpolation over the points of a group. Values are `measured` | The same |

The three allocations differ in more than the runtime files: the first ran on
a quiet node without the variable, the second on a loaded node with it, and the
third on another node without it, where a step of the same model takes longer
and single points spread more between two runs. Their seconds are not
comparable one to one. Counts, index sequences and the
relation of the two clocks within one run are. Because the base matrix of the
third allocation ran while the node was loaded, seven more runs repeat runs of
it on the quiet node (`dp2-{decode,prefill}-{auto,host}-r2`,
`full-dp2-decode-auto-r3`, `-r4` and `full-dp2-decode-host-r2`).

### Runs of the two later allocations

| Runs | On `second-intermediate-tree` | On `final-tree` |
| --- | --- | --- |
| DP 2, base matrix: `dp2-{decode,prefill,agg}-{auto,cuda,host}`; in the third allocation also `dp2-{decode,prefill}-{auto,host}-r2` | 9 runs with exit code 0: both rank files `complete` and valid, merged file and sidecar; 4, 293 and 297 points per rank | The same, and the four repeats |
| DP 2, larger decode grid: `full-dp2-decode-{auto,auto-r2,host}`; in the third allocation also `-auto-r3`, `-auto-r4`, `-host-r2` | Exit code 0, 62 real-KV decode points per rank | The same |
| DP 2 with expert parallelism: `ep-dp2-{decode,agg}-auto` | Exit code 0, `complete` | The same |
| Counting subclass: `probe3c-dp2-agg-auto`, `probe3c-full-dp2-decode-auto` | Exit code 0, `complete`; the subclass records in which scheduler pass a rank left each wait and the index of every dummy record | The same |
| One rank without GPU timing from the start, `auto`: `gate-dp2-decode-auto-r{0,1}`, and `gate-dp2-agg-auto-r1`, `gate-dp2-prefill-auto-r1` in the third allocation | Exit code 65 after 99 s: the group is refused in the capacity exchange | Exit code 0: the group runs every point on the host clock, its rank files agree and the launcher merges them. See [below](#a-group-whose-ranks-differ-in-gpu-timing) |
| The same with `cuda-event`: `gate-dp2-decode-cuda-r{0,1}` | Exit code 65 after 107 s; both rank files are the launcher's (`engine_failed`) | Exit code 65; the rank without GPU timing leaves the scheduler's failed rank file, and the launcher's line names it |
| The refusal by name under `cuda-event`: `gatemix-dp2-decode-cuda-r{0,1}` | Not run | Exit code 65 |
| One rank made invalid during the run, `auto`: `inv-dp2-decode-auto-r1-details-off`, `-r0-details-off`, `-r1-issue-lost`, `inv-dp2-agg-auto-r1-details-off-late` | Exit code 0: both ranks `invalid`, the rank without the fault names the other one, every point on the host clock, merged file written | The same |
| The same four faults with `cuda-event` | Exit code 65, no merged file. In three runs the launcher's line ends with `Failed rank files: <file>: gpu_timing_invalid:...`; in the fourth both ranks leave the scheduler's failed file, and the launcher's line carries the text of rank 0's, `attention-DP benchmark rank 1 aborted: gpu_timing_invalid:output_without_issued_step` | The same |
| A rank that records no sample of one point: `nosample-dp2-prefill-{auto-r1,auto-r0,cuda-r1}`, `nosample-dp2-decode-auto-r1` | Exit code 65. See [below](#a-rank-without-a-sample-and-a-late-flush-output) | The same |
| A flush output that arrives late: ten runs named `late-*` and `late2-*` in the second allocation, eight in the third | Exit code 0 when every rank is late by the same passes (65 under `cuda-event` when the records are held back as well), 65 when one rank alone is late | The same; the case with `cuda-event` and held records was not repeated |
| Stop during a point: `sigterm-*`, and `sdt-sigterm-dp2-agg-auto-launcher` in the third allocation | 5 runs, exit code 65 | 11 runs, exit code 65. See [below](#stop-during-a-point-on-the-later-states) |
| Batch queue of three: `depth3-dp2-decode-{auto,cuda}`; dense model with DP 2: `dense-dp2-refused` | `auto`: exit code 0 on the host clock, both ranks `invalid` (`iteration_index_gap:expected=7,got=8`). `cuda-event` and the dense model: exit code 64 after 21 s | The same, with exit code 64 after 14 s |
| TP 2, dense | `tp2-decode-auto`: exit code 0, 75 points. `tp2-decode-host`: exit code 66 after 426 s, a partial file with 28 of 75 points, after vLLM's engine start had stalled | `tp2-{decode,prefill}-{auto,host}`, with vLLM's default all-reduce backends: exit code 0, 75 and 151 points. `tp2n-{decode,prefill}-auto`, with `--disable-custom-all-reduce`: exit code 0 |
| One worker, dense: `tp1-decode-auto`, `uni-tp1-decode-auto`, and `unicls-tp1-decode-auto` in the third allocation | Exit code 0 | Exit code 0 |

Of the 54 runs of the second allocation 29 ended with exit code 0, two with 64, 22
with 65 and one with 66; of the 74 runs of the third, 45 with 0, two with 64 and
27 with 65. No run left a process of its session (3 s and 18 s after the exit) or
a process on a GPU. The launchers ran 6,178 s and 7,050 s. A complete two-rank
run takes 111 to 122 s in the second allocation; in the third 150 to 168 s for
the four that started without the bytecode cache and 89 to 120 s for the others.

Some starts of the second allocation are no records. Its first two-rank start,
without `NCCL_P2P_DISABLE`, hung in vLLM's worker start-up; the run script
stopped it at its limit of 480 s and the launcher ended with exit code 65
(`stopped: signal SIGTERM`). By the notes kept with the runs a plain NCCL
`all_reduce` between the two GPUs of that node hung without the variable as
well. Four more starts were cancelled (one two-rank start after the hang, three
TP 2 prefill starts that stalled). In the third allocation every start is a
record: none hung and none was cancelled, and the plain NCCL `all_reduce`
between its two GPUs passed without the variable.

**The stall of TP 2.** With vLLM's default all-reduce backends for the TP group
(`['CUSTOM', 'PYNCCL']` in the engine log) the first TP 2 run of the second
allocation was normal, and every later TP 2 start of that allocation stalled
inside vLLM, with vLLM's line `No available shared memory broadcast block found
in 60 seconds`: in `cl2-tp2-decode-host` the engine start took 117 s instead of
24 s, and a forward pass then took seconds. The stall begins before the
benchmark's scheduler runs a point. On the node of the third allocation the
four TP 2 runs with the default backends were normal (73 to 82 s, no such
line), and so were the two with `--disable-custom-all-reduce` (`['PYNCCL']`
alone; 78 and 79 s). The cause of the stall was not established, and this
record holds no later run on the node of the second allocation: that the
custom all-reduce reads the memory of the other GPU directly, on a pair of GPUs
whose NCCL peer-to-peer path hangs, is an inference from the runs of that node.

### Attention DP on the later states

Per rank, from the rank file's `gpu_timing_diagnostics`, for the third allocation.
Where two values are given the ranks differ.

| Run | Non-empty steps | Records seen | Of them dummy | Paired steps | Lag 0 / 1 / 2 | Points with a flush step | Flush steps | Wait s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cl3-dp2-decode-auto | 28 | 45 | 17 | 28 | 12 / 13 / 3 and 12 / 12 / 4 | 4 of 4 | 4 | 0.05 |
| cl3-full-dp2-decode-auto | 325 | 522 | 197 | 325 | 132 / 76 / 117 and 133 / 76 / 116 | 62 of 62 | 62 | 0.74 |
| cl3-dp2-prefill-auto | 597 | 1,473 | 876 | 597 | 596 / 1 / 0 and 597 / 0 / 0 | 293 of 293 | 293 | 3.51 |
| cl3-dp2-agg-auto | 623 | 1,516 | 893 | 623 | 607 / 11 / 5 and 606 / 11 / 6 | 297 of 297 | 297 | 3.54 |
| cl3-ep-dp2-agg-auto | 623 | 1,516 | 893 | 623 | 606 / 9 / 8 and 607 / 8 / 8 | 297 of 297 | 297 | 3.25 and 3.24 |

The runs of the same names of the second allocation have the same numbers of
steps, records, dummy records and flush steps; their lags differ by up to 12
records.

- **One flush step per point on every rank, and the ranks in step.** The second
  allocation has 15 complete GPU-timed two-rank runs and the third 19 (the six
  of the base matrix, two of the larger decode grid, two with the counting
  subclass, two with expert parallelism and three with a late flush output on
  every rank; in the third also two more of the larger decode grid and the
  repeats of the decode and of the prefill run of the base matrix). In all of
  them each rank reports `flush.steps_per_point == {"1": <completed points>}`,
  the `forward_index` and the `iteration_index` of every recorded sample are
  the same on both ranks, every group holds the larger rank value on both
  clocks, and no record is more than two steps late.
- **A rank leaves a wait by scheduler passes, not by time.** With the counting
  subclass both ranks left every wait in their second pass: 297 of 297 waits per
  rank in the aggregated run and 62 of 62 in the 62-point decode run, in both
  allocations.
- **A flush step takes no forward index under DP either.** The `forward_index` of
  every sample is the same in the `auto`, `cuda-event` and `host` runs of a mode
  (16, 293 and 309 raw samples of rank 0), although a host-clock run takes no
  flush step, and in the runs of the 62-point decode grid (248 samples). With
  the index of every dummy record from the counting subclass,
  `iteration_index - forward_index` of a sample equals the dummy records with a
  lower index plus the points before it: for 309 of 309 samples per rank in the
  aggregated run and 248 of 248 in the decode run, in both allocations.
- **Cost.** In the runs without an injected fault a flush step takes 8.0 to
  8.6 ms per point in the second allocation and 10.7 to 12.7 ms in the third.
  In the second allocation the GPU-timed sweep takes 11.2 s and 11.0 s against
  8.5 s on the host clock (prefill), 15.6 s against 13.1 s (aggregated) and
  8.1 s against 7.6 s (62 decode points). On the quiet node of the third
  allocation it takes 15.4 s against 11.4 s (prefill, `-r2`) and 9.7 s and
  9.5 s against 8.8 s (62 decode points, `-r3`, `-r4` and `-host-r2`); under
  the load of its base matrix 15.7 s and 15.8 s against 12.0 s (prefill) and
  21.9 s and 21.6 s against 18.0 s (aggregated).
- **Repeat.** Between the two `auto` runs of the 62-point decode grid of the
  second allocation the group's `gpu_time` differs by 0.07% at the median and
  0.35% at most, its `wall_time` by 0.23% and 1.27%; the host-clock run divided
  by the `gpu_time` of the same point in the `auto` run is 0.984, 1.001, 1.017
  (10th, 50th, 90th percentile). On the node of the third allocation single
  points spread more between two runs, also when the node is quiet: between
  `cl3-full-dp2-decode-auto-r3` and `-r4` (load average 1.3 and 2.4) the
  group's `gpu_time` differs by 0.21% at the median, 3.2% at the 90th
  percentile and 13.9% at most, its `wall_time` by 0.70%, 3.0% and 14.1%, and
  `cl3-full-dp2-decode-host-r2` divided by the `gpu_time` of `-r3` is 0.988,
  1.002, 1.021. Between the first two `auto` runs, at a load average of 79 and
  52, the median difference of `gpu_time` is 0.25% and the largest 35%. The
  step time of a point differs from run to run there, on both clocks alike:
  within each of the five GPU-timed 62-point runs `gpu_time / wall_time` is
  0.990 to 0.993, 0.996 to 0.998 and 1.001 to 1.003 at the 10th, 50th and 90th
  percentile. Why the spread is larger on this node was not examined.
- **Expert parallelism** changes none of the counts.

### A group whose ranks differ in GPU timing

One launcher gives every rank the same configuration, so its ranks decide alike.
A scratch subclass made the decision of one rank `unavailable`
(`gate:collect_stats`) while the other rank had GPU timing.

| Runs | State | Timing source | What happened |
| --- | --- | --- | --- |
| cl2-gate-dp2-decode-auto-r1, -r0 | `second-intermediate-tree` | `auto` | The capacity exchange refuses the group by name 4.2 s into the benchmark: `attention-DP benchmark ranks disagree on the timing source: GPU iteration timing is enabled on 1 of 2 ranks and unavailable on 1; ...`. Both rank files are the scheduler's, `failed`; exit code 65 after 99 s |
| cl2-gate-dp2-decode-cuda-r1, -r0 | `second-intermediate-tree` | `cuda-event` | The rank without GPU timing fails when its scheduler is built and leaves no file. The launcher's line says `engine_failed: ... Engine core initialization failed` and no cause; both rank files are the launcher's; exit code 65 after 107 s |
| cl3-gate-dp2-decode-auto-r1, -r0, cl3-gate-dp2-agg-auto-r1, cl3-gate-dp2-prefill-auto-r1 | `final-tree` | `auto` | Exit code 0. The group runs every point on the host clock: 4, 297 and 293 points on each rank, no flush step, and the `forward_index` of every sample as in the plain host-clock run of the mode (16, 309 and 293 samples per rank). Both rank files are `complete` and valid and say `gpu_timing.status: unavailable`: the rank that had GPU timing with the reason `rank <N>: gpu_timing_unavailable` (the number of the other rank), the other with its own reason (`gate:collect_stats`). `capacity.common` says `gpu_timing_enabled: false` and names the rank in `gpu_timing_off_rank`. No file holds a `gpu_time`, a `measured_gpu_iteration_seconds` or diagnostics of GPU timing: the two rank files and the merged file of a run have the key paths of the plain host-clock run of the mode (12 of 12 files). The launcher merges the two rank files and writes the merged file and the sidecar; the `gpu_timing` block of the merged file is that of rank 0 |
| cl3-gate-dp2-decode-cuda-r1, -r0 | `final-tree` | `cuda-event` | The rank without GPU timing writes its failed rank file (`gpu_timing_unavailable:gate:collect_stats`, written by the scheduler) and then fails; the launcher ends 23 s later with exit code 65 and `engine_failed: ... Failed rank files: benchmark_dp1.json: gpu_timing_unavailable:gate:collect_stats` (`benchmark.json` when rank 0 is the rank). The other rank gets the launcher's failed file |
| cl3-gatemix-dp2-decode-cuda-r1, -r0 | `final-tree` | `cuda-event`, with the faulty rank deciding as under `auto` | Faulty rank 1: rank 0 refuses the group by name in the capacity exchange, 6.0 s into the benchmark; both ranks write failed files; exit code 65. Faulty rank 0: no refusal in the exchange; rank 1 would have to give its GPU timing up, which a rank that requires it does not do: it fails with `gpu_timing_unavailable:rank 0: gpu_timing_unavailable`, and its failed rank file says `gpu_timing.status: unavailable` with that reason; exit code 65 |
| cl3-sigterm-gate-full-dp2-decode-auto-r1-launcher, -r0-launcher | `final-tree` | `auto`, 62-point decode, stopped in the sweep | The group is on the host clock when the launcher gets SIGTERM. Both ranks leave the scheduler's failed rank file with the 27 points that were complete, `gpu_timing.status: unavailable` with the same two reasons, and no GPU field; exit code 65, no merged file ([stop](#stop-during-a-point-on-the-later-states)) |

So on `final-tree` a group whose ranks differ runs on the host clock under
`auto`, and its files are those of a host-clock run: the rank files agree, the
launcher merges them, and the collector's reader publishes them on the host
clock ([below](#host-reader-on-the-files-of-the-later-states)). Under
`cuda-event` the group fails, with the cause in a rank file and in the
launcher's line.

- **Where the clock of such a run is to be read.** In `gpu_timing` of the rank
  files and of the merged file. The launcher's own lines do not say it: its
  second line names GPU timing (`timing source: vLLM's GPU iteration timing
  (CUDA events); ...`), which is what the launcher asked the engine for before
  it was built, and its last lines report the merged file without a clock. The
  `launcher` entry of the files of the four merged runs keeps that decision as
  `timing` (`requested: auto`, `enabled: true`) beside `gpu_timing.status:
  unavailable`. The engine
  log of the rank that gave its GPU timing up holds one `WARNING`, `GPU
  iteration timing is given up for this run (rank <N>:
  gpu_timing_unavailable); the benchmark runs on the host clock` (once in each
  of the six runs).
- **The host clock of such a group** is that of a host-clock run. The group's
  `wall_time` of the two decode runs differs from `cl3-dp2-decode-host` by 0.77%
  and 0.45% at the median of the four points (1.4% at most). Single prefill
  points differ more between any two runs of that node:
  `cl3-gate-dp2-prefill-auto-r1` differs from the host-clock run
  `cl3-dp2-prefill-host-r2`, both on the quiet node, by 4.2% at the median, and
  the `wall_time` of that host-clock run from the one of
  `cl3-dp2-prefill-auto-r2` by 6.5%.
- **What was not run.** Ranks of one launcher differ only through such an
  injection. Ranks of launchers started by hand on several nodes can differ,
  and each launcher then merges its own ranks. That case was not run, and the
  subclass changes the scheduler's decision only: a rank whose timing gate the
  engine itself closes was not run either.

### A rank without a sample, and a late flush output

Both are injections: a subclass drops the sample of one point on one rank, or
holds the scheduler's view of one flush step's output back for a number of
passes. The outcomes are the same in both allocations.

- **No sample of a prefill point** (rank 1 or rank 0 with `auto`, rank 1 with
  `cuda-event`). The group stays in step to the end: both ranks take 293 flush
  steps, the rank without the sample too, and leave every wait in their second
  pass. The point is skipped on both ranks (`no_fpm_before_deadline`), the other
  292 are recorded. The rank files say `status: complete` and `valid: false`,
  the launcher ends with exit code 65 and writes no merged file, and the
  collector's reader refuses the files.
- **No sample of a decode point** (rank 1, `auto`). The rank waits for its own
  point deadline while the other rank goes on to the result exchange; rank 0
  ends with `timed out waiting for attention-DP ranks for benchmark_id=2`, exit
  code 65 after 125 s in the second allocation and 104 s in the third. This is
  the per-rank deadline of a point, which the scheduler has from Dynamo's.
- **Flush output late on every rank, records on time** (`late2-*-rall-*`). Three
  passes late: both ranks leave the wait in pass 5. More than 64 passes late:
  both leave in pass 65 with the flush request still alive. The runs end with
  exit code 0, `complete` and GPU-timed, under `auto` and under `cuda-event`.
- **Flush output and records late on every rank** (`late-*-rall-*`). The records
  of dummy batches overtake the held ones, the tracker turns `invalid`
  (`iteration_index_gap`), and both ranks leave in the same pass: exit code 0 on
  the host clock under `auto`, exit code 65 under `cuda-event` (second
  allocation).
- **Flush output late on one rank only** (3 or 80 passes, `auto` and
  `cuda-event`). The other rank leaves in its second pass and waits in the result
  exchange; rank 0 ends with the same synchronization timeout, exit code 65
  after 124 to 125 s in the second allocation and 102 to 104 s in the third,
  with no process left. Read in vLLM 0.35.0
  (`EngineCore.step_with_batch_queue`, `DPEngineCoreProc.run_busy_loop`): the
  pass in which an output is taken depends on the batch queue and on what was
  scheduled, not on time, so two ranks do not differ in it by timing alone. The
  runs show that every observed wait ends in the second pass; they do not prove
  that an engine can never differ.

### Stop during a point on the later states

| Run | Signal to | Failed rank files, seconds after the signal | Exit, seconds after the signal | Rank files afterwards |
| --- | --- | --- | --- | --- |
| cl2-sigterm-dp2-agg-auto-launcher | the launcher alone | 0.021, 0.020 | 17.6 | The scheduler's (`engine_shutdown: ...`), 42 of 297 points each |
| cl2-sigterm-dp2-agg-cuda-launcher | the launcher alone, `cuda-event` | 0.019, 0.019 | 17.6 | The scheduler's, 42 points each |
| cl2-sigterm-dp2-agg-auto-group | the launcher's process group | 10.4 | 17.2 | The launcher's (`stopped: signal SIGTERM`) |
| cl2-sigterm-tp1-agg-auto-launcher | the launcher alone (dense, one rank) | 0.016 | 12.0 | The scheduler's, 38 of 226 points |
| cl2-sigterm-tp1-agg-auto-group | the process group (dense, one rank) | 4.9 | 11.8 | The launcher's |
| cl3-sigterm-dp2-agg-auto-launcher | the launcher alone | 0.026, 0.025 | 17.4 | The scheduler's, 41 points each |
| cl3-sdt-sigterm-dp2-agg-auto-launcher | the launcher alone, command with `--shutdown-timeout 30` | 0.030, 0.030 | 17.4 | The scheduler's, 41 points each |
| cl3-sigterm-tp1-agg-auto-launcher, -r2 | the launcher alone (dense, one rank), twice | 0.021 and 0.021 | 11.4 and 11.4 | The scheduler's, 37 of 226 points |
| cl3-sigterm-gate-full-dp2-decode-auto-r1-launcher, -r0-launcher | the launcher alone, a group on the host clock ([above](#a-group-whose-ranks-differ-in-gpu-timing)) | 0.032, 0.030 and 0.033, 0.032 | 17.6 and 17.4 | The scheduler's, 27 of 62 points each, `gpu_timing.status: unavailable` |
| cl3-sigterm-dp2-agg-auto-group | the process group | 0.024, 0.023 | 17.4 | The scheduler's, 41 points each |
| cl3-sigterm-dp2-agg-auto-group-r2 | the process group | 15.0, 15.0 | 21.8 | The launcher's |
| cl3-sigterm-tp1-agg-auto-group, -r2 | the process group (dense, one rank), twice | 4.3 and 4.4 | 11.2 and 11.2 | The launcher's |
| cl3-sigterm-tp1-agg-auto-group-r3 | the process group (dense, one rank) | 0.013 | 11.2 | The scheduler's, 37 points |

All 16 runs end with exit code 65 (`stopped: signal SIGTERM`), leave failed rank
files only and no merged file, no process and no memory on a GPU. On both states
a stop of the launcher alone ends the sweep at once: the scheduler's failed rank
files are there 0.02 to 0.03 s after the signal. In the first allocation it let
the sweep run on. With `--shutdown-timeout 30` the launcher of `final-tree`
says that EngineCore is told to abort and keeps the 30 s as the time its
processes get to exit; the engine log shows `mode=abort timeout=0s`.

A signal to the process group reaches the worker processes as well, and then
either the scheduler or the launcher writes the failed files: on `final-tree`
the scheduler in two of the five runs and the launcher in three, with the same
files and commands. In all five the engine log shows the signal in EngineCore
and the death of the worker process (`RuntimeError: cancelled` for the step in
flight). Where the scheduler wrote the files, every EngineCore also logged
vLLM's abort mode (`start mode=abort`); where the launcher wrote them, none
did. In `cl3-sigterm-dp2-agg-auto-group-r2` vLLM's process manager then
force-killed an EngineCore, and the launcher wrote its files 15.0 s and exited
21.8 s after the signal. The two runs of the second allocation with the
launcher's files show the same lines, without the abort mode. So which of the
two writes the files is not a matter of the state of the runtime files; that
it follows the order in which the processes take the signal is an inference
from these lines. The gate of a collector cell stops its launcher with a
signal to the process group and kills what is left 30 s later (read in
`fpm_exec.sh`; the gate was not run here).

### The executor and tensor parallelism 2 on the later states

Decode points, retained estimate, `gpu_time / wall_time`; for two ranks the group
maximum of each clock:

| Run | Executor | Steps | n | Ratio p10 / p50 / p90 | `wall_time` ms p50 | `gpu_time` ms p50 |
| --- | --- | --- | --- | --- | --- | --- |
| cl2-full-dp2-decode-auto | one worker process per rank | CUDA graph, real KV | 62 | 0.993 / 0.998 / 1.002 | 3.37 | 3.36 |
| cl3-full-dp2-decode-auto | one worker process per rank | CUDA graph, real KV | 62 | 0.992 / 0.998 / 1.003 | 3.72 | 3.72 |
| cl2-tp2-decode-auto, TP 2 | worker processes | CUDA graph | 56 | 0.996 / 1.002 / 1.012 | 2.19 | 2.20 |
| cl2-tp2-decode-auto, TP 2 | worker processes | no CUDA graph | 19 | 0.992 / 0.998 / 1.002 | 10.67 | 10.65 |
| cl3-tp2-decode-auto, TP 2 | worker processes | CUDA graph | 56 | 0.993 / 1.000 / 1.011 | 2.79 | 2.81 |
| cl3-tp2-decode-auto, TP 2 | worker processes | no CUDA graph | 19 | 0.999 / 1.001 / 1.005 | 15.43 | 15.46 |
| cl3-tp2n-decode-auto, TP 2 without the custom all-reduce | worker processes | CUDA graph | 56 | 0.993 / 1.003 / 1.014 | 3.10 | 3.12 |
| cl3-tp2n-decode-auto, TP 2 without the custom all-reduce | worker processes | no CUDA graph | 19 | 0.998 / 1.003 / 1.009 | 16.20 | 16.31 |
| cl2-tp1-decode-auto, one worker | `mp`, the launcher's default | no CUDA graph | 19 | 1.000 / 1.002 / 1.006 | 8.76 | 8.78 |
| cl3-tp1-decode-auto, one worker | `mp`, the launcher's default | no CUDA graph | 19 | 0.991 / 0.995 / 0.999 | 11.96 | 11.90 |
| cl2-uni-tp1-decode-auto, one worker | `uni`, named | no CUDA graph | 19 | 20.3 / 24.6 / 27.8 | 0.35 | 8.61 |
| cl3-uni-tp1-decode-auto, one worker | `uni`, named | no CUDA graph | 19 | 26.4 / 35.0 / 38.1 | 0.34 | 12.02 |

- **The executor is recorded.** Every rank file of a run with a merged file holds
  the `launcher` entry with `engine.distributed_executor_backend` (56 files of
  the second allocation, 81 of the third): `mp` with
  `distributed_executor_backend_defaulted: true`, and the named backend with
  `false` in the `uni` runs. No rank file of a run without a merged file holds
  the entry.
- **The launcher's default.** With one worker and no flag the host clock of a
  decode step without a CUDA graph is the step (11.96 ms against 11.90 ms in
  the third allocation). With `uni` named the launcher prints its `WARNING` and
  the same steps read 0.34 ms against 12.02 ms.
- **An executor named by its import path** (`cl3-unicls-tp1-decode-auto`,
  `--distributed-executor-backend vllm.v1.executor.uniproc_executor.UniProcExecutor`).
  The launcher of `final-tree` prints the same `WARNING`. vLLM times no step for
  such a backend, so the `auto` run is on the host clock
  (`gate:distributed_executor_backend`), where the steps without a CUDA graph
  read 0.36 ms at the median. The rank file records the path with
  `distributed_executor_backend_defaulted: false`.
- **TP 2.** With worker processes the two clocks of a decode step agree with and
  without a CUDA graph, with vLLM's default all-reduce backends and without the
  custom one. The host-clock run `cl3-tp2-decode-host` divided by the `gpu_time`
  of the same point in `cl3-tp2-decode-auto` is 0.990, 1.003, 1.021; for prefill
  the ratio is 1.027, 1.063, 1.142.
- **Prefill.** In the two-rank and TP 2 runs `wall_time` is longer than
  `gpu_time` by 0.29 to 0.55 ms at the median of a class of points in the second
  allocation (ratio 0.90 to 0.98) and by 0.31 to 0.67 ms in the third (0.91 to
  0.98), the hand-over of the step and of its output.

### Host reader on the files of the later states

The collector's reader and publication were run on the workstation (CPU) over
rank files of these runs, each time with the working tree of that hour and for
a cell of one phase (an aggregated run was read for a prefill cell and for a
decode cell): of the second allocation 15 readings were accepted and 8 refused,
of the third 25 and 18. Accepted and GPU-timed, under
`vllm_selfbench_ar_model_step_cuda_v1`: two-rank decode and prefill runs of the
base matrix, the 62-point decode runs, the decode run with expert parallelism,
runs with a late flush output on every rank, and the TP 2 runs with `auto`.
Accepted on the host clock, under `dynamo_native_single_sample_v1`: the `host`
runs, the runs that turned `invalid`, the run with a batch queue of three, and
of the third allocation the three pairs of a group whose ranks differ in GPU
timing that were read (`cl3-gate-dp2-decode-auto-r1`, `-r0`,
`cl3-gate-dp2-prefill-auto-r1`: 4, 4 and 293 rows). In every accepted run the
row's `latency_ms` is the larger rank value of the published clock (compared as
sorted lists and on the first point; 25 of 25 in the third allocation). Refused:
aggregated files for a cell of one phase (by design, also those of
`cl3-gate-dp2-agg-auto-r1`), the files with a skipped point, failed files, the
partial file of the second allocation, and of the second allocation the failed
files of the group whose ranks differ, which that state refused.

### Limits of the later two-GPU runs

Two ranks on one node, one MoE model, vLLM 0.35.0, one GPU type, shared nodes;
`NCCL_P2P_DISABLE=1` in every run of the second allocation and in none of the
third. Not run on either state: more than two ranks; attention DP together with
TP above 1; ranks on several nodes, so that a group whose ranks differ in GPU
timing was seen only with both ranks in one launcher; a rank whose timing gate
is closed by the engine itself (the subclass changes the scheduler's decision
only); a DP cell as the collector renders it
(`--distributed-executor-backend mp`, prefill with `--no-async-scheduling`);
vLLM 0.34.0 with two ranks; a DP decode step without a CUDA graph; a rank killed
with SIGKILL; the soft time limit of a two-rank run, and with it a partial
result of a group on the host clock; the time limit of a wait. TP 2 with vLLM's
default all-reduce backends has one run on `second-intermediate-tree`, before
the stall on that node, and four on `final-tree`, on the other node; this
record holds no later run on the node where it stalled. TP 2 prefill has no
run on
`second-intermediate-tree`. A launcher run by hand has no limit on the engine
build: the start of the second allocation that hung in vLLM's start-up stayed
there until it was stopped (`--benchmark-timeout` counts from the built engine;
a collector cell is bounded by its gate, which was read in `fpm_exec.sh` and not
run here).

## Code identity, raw runs and GPU time

None of the runs of this record ran a commit: the runtime files were not committed
when the runs were made. [`runs.json.gz`](runs.json.gz) names for every run the state of
the runtime files it loaded (`runtime_state`, described under `runtime_states`):

| Runs | Runtime files | Recorded in |
| --- | --- | --- |
| 16 launcher runs by hand | The working tree of 10 December 2026 on AISim `09d0f807d2fabe1ef323c3003000f4251a57d031`, between 15:57 and 16:20 PST. **Not retained**: no copy and no sha256 of the files was kept. `vllmbench_artifact.py` was saved at 16:09:14, between the runs; the merged files of the six GPU-timed runs that started before it hold the per-rank diagnostics under `gpu_timing_diagnostics`, the three later ones under `rank_gpu_timing_diagnostics`. `vllmbench_launcher.py` and `vllmbench_scheduler.py` were saved at 16:31, after the last of these runs. The author of the runs reports the edits as that key and one docstring sentence; the record cannot show it. The analysis reads the rank files only | Nothing |
| 14 collector cells, 37 runs on two GPUs, 15 parity runs of the launcher | State `intermediate-tree`: the 11 `vllmbench_*.py` files as they stood from 16:31 PST until the end of these runs. The three groups recorded the same 11 sha256 values independently | `staged_runtime_sha256` of `runs.json.gz` (the files staged into each cell); `kit/runtime.sha256` of the two-GPU archive, checked on the node; `aisim-runtime-snapshot/SHA256SUMS` of the parity archive |
| 8 more parity runs of the launcher | `intermediate-tree` with six lines appended to `vllmbench_scheduler.py` that install the tracer | `instr-patches/` of the parity archive |
| 6 runs on two GPUs (`*-fixed`) | `intermediate-tree` with two files changed in a scratch copy | `kit/runtime-fix.sha256` and `patches/` of the two-GPU archive |
| 19 parity runs of Dynamo's worker | Dynamo `77723136624bbcb3270725443f9026dcd6f45d27` with an extension built at `b71c73469d`; seven of them with the tracer lines | `instr-patches/` of the parity archive |
| 10 launcher runs and 6 collector cells of the second intermediate state, 54 runs of the second two-GPU allocation | State `second-intermediate-tree`: the 11 `vllmbench_*.py` files as they stood for these runs (10 December, 21:28 PST, to 11 December, 01:02 PST), uncommitted, on AISim main `7ad9c9ec94499022d580bae41881aa78419f8b63`. Each launcher run of the matrix recorded the 11 sha256 values before it started and found them unchanged after it ended; the cells staged the same files; the two-GPU allocation checked its copy on the node at its start and at its end | `runtime_states["second-intermediate-tree"]` of `runs.json.gz`; `command.txt` and `result.json` of each run directory, `logs/slurm-runtime` of each cell and `runtime-final/SHA256SUMS` of the archive of the matrix; `kit/runtime.sha256` of the archive of the allocation |
| 12 final-tree launcher runs, 6 final-tree collector cells, 74 runs of the third two-GPU allocation | State `final-tree`: the 11 `vllmbench_*.py` files as they stood for these runs, uncommitted, on AISim main `8e9c22ee665c7a46319c99c962d6535b3629d8bb`. Recorded as for the state before: by every launcher run before and after it (11 December, 17:18 to 17:35 PST), by the files the cells staged (17:53 to 18:19 PST), and by the two-GPU allocation, which copied the files at 14:58 PST and checked its copy on the node at its start and at its end | `runtime_states["final-tree"]` of `runs.json.gz`; `command.txt` and `result.json` of each run directory, `logs/slurm-runtime` of each cell and `runtime-final/SHA256SUMS` of the final-tree archive; `kit/runtime.sha256` of the archive of the allocation |

The state `final-tree` is the last state of the runtime files that this record
ran. Three of its files changed after it, `vllmbench_points.py`,
`vllmbench_launcher.py` and `vllmbench_scheduler.py`: the benchmark
configuration left the keys of vLLM's caches
([record](../fpm_vllmbench_compile_cache_20261228/README.md)). It differs from the state
`second-intermediate-tree` in seven files and from `intermediate-tree` in the
same seven; the [final-tree matrix](#final-tree-matrix) and the third
allocation of [Two GPUs on the later states](#two-gpus-on-the-later-states) are
the parts of this record that ran on it. The sha256 values are the identity of
that code. A runtime file whose sha256 is not the one that `runs.json.gz` lists
for `final-tree` was changed after these runs: that is another state, which
this record does not cover. The same holds for the gate that the cells staged,
`fpm_exec.sh`, which `runs.json.gz` lists under `staged_in_collector_cells`: the
cells of `final-tree` staged the file of this change, the earlier cells its
predecessor, which printed one diagnostic field less in the line that rejects
a rank file.

**Raw runs.** The run directories (rank files, merged files, sidecars, logs,
command lines) are not part of this folder and are not published. They are kept in
a private working copy as eight archives; `runs.json.gz` lists them under
`raw_archives` with their size and sha256, and every `rank_file_sha256` of
`runs.json.gz` is the sha256 of a file in the archive of its group. The file names
are those of this record; the sha256 says which file is meant:

| Archive | Bytes | sha256 | Holds |
| --- | --- | --- | --- |
| `launcher-runs-by-hand.tar.gz` | 4,957,985 | `66e467c6ada5cf2e553b5d5e084e5a50cde46b63a9c7e950a5fc252c03f38ad2` | The 16 launcher runs, seven bring-up runs before them, the stop case, the preflight logs, two test-session logs. No runtime source |
| `collector-cells.tar.gz` | 9,930,189 | `4a05cf039289d6d30301b4df30f2f8fc6b98cd6974acdff2d1506ac045c8a75d` | The campaigns of the 14 collector cells with their staged runtime files, and the four cells that failed in the engine build |
| `two-gpu-intermediate-tree-runs.tar.gz` | 13,798,821 | `4fd5958097982c63e06b70119890b1bd345b3297cfc4df96391b4963f0596776` | The 43 runs on two GPUs of the first allocation, the scripts that ran on the node, the runtime copy and the patched copy with their sha256 lists, the job accounting |
| `parity-runs.tar.gz` | 10,479,286 | `74bcb62e1f752192c195a16bfe052476a3256cf94520c7cb994f0bf66c7b8c94` | The 42 parity runs, the study's scripts and analysis output, the runtime snapshot, the tracer diffs |
| `second-intermediate-tree-runs.tar.gz` | 4,730,886 | `4fa9845f566983e67ddcffaea7c8243bdad8f26393bdf028b6c6d750690a5e45` | The 10 launcher runs of the second intermediate state (their directories are named `ft-*`), the campaigns of its 6 collector cells with their staged runtime files, the smoke campaign of the pending-memory request, a copy of the runtime files with their sha256 list, the scripts and their analysis output, the logs of the test sessions |
| `two-gpu-second-intermediate-tree-runs.tar.gz` | 15,580,977 | `712216ae2748531abf144c26f1cb64b6c0f03942ffeb8cf3aa11bb674511b5d3` | The 54 runs of the second two-GPU allocation, the hung first start and the stalled TP 2 starts with their stacks, the scripts that ran on the node, the scratch subclasses, the runtime copy with its sha256 list, the host-reader log, the job accounting |
| `final-tree-runs.tar.gz` | 8,644,039 | `3f7a4eb8ed98a8704375d26c4577157892ffd0fe4698e1b4dc24e909c8699e6c` | The 12 final-tree launcher runs, the campaigns of the 6 final-tree collector cells with their staged runtime files, the second pass, the control and probe runs with the samples of the core frequency, a copy of the runtime files with their sha256 list, the scripts and their analysis output, the logs of the test sessions |
| `two-gpu-final-tree-runs.tar.gz` | 21,053,545 | `462840230ccda0456a53f00e37e092997f7a2dd5b4b63566a3981d3c5423c2b4` | The 74 runs of the third two-GPU allocation, the scripts that ran on the node, the scratch subclasses, the runtime copy with its sha256 list, the tables over the runs, the host-reader log, the job accounting |

**GPU time.** GPU-seconds are wall seconds times allocated GPUs, measured, without
queue or lock waits (`gpu_seconds` in `runs.json.gz`):

| Runs | GPUs | GPU-seconds | Basis |
| --- | --- | --- | --- |
| 16 launcher runs | 1 | 1,358 | Launcher process from start to exit. Two failed runs are in it (85 s) |
| 7 bring-up runs before them | 1 | 601 | The same. None of their data is used here |
| Stop case of the launcher runs | 1 | 38 | 10.2 s to the engine build, 15.0 s to the signal, 12.4 s to the exit |
| 14 collector cells | 1 | 1,483 | Gate step from start to end. The steps waited another 4,679 s for the workstation's GPU lock |
| 4 collector cells that failed in the engine build | 1 | 362 | The same |
| 43 runs on two GPUs | 2 | 9,758 | Slurm accounting of job 7292780: 4,879 s elapsed with two GPUs allocated, the environment setup and model downloads included. The launchers ran 4,390 s of it, 1,004 s in the 11 runs with an exit code other than 0 |
| 42 parity runs | 1 | 3,980 | Launcher or worker process from start to exit |
| 10 launcher runs of the second intermediate state | 1 | 775 | Launcher process from start to exit. The two runs with exit code 65 are in it (151 s) |
| 6 collector cells of the second intermediate state | 1 | 568 | Gate step from start to end. No step waited for the GPU lock |
| 54 runs of the second two-GPU allocation | 2 | 15,768 | Slurm accounting of job 7309123: 7,884 s elapsed with two GPUs allocated, with the environment setup, the model downloads and the starts that are no records. The launchers of the 54 runs ran 6,178 s of it, 2,948 s in the 25 runs with an exit code other than 0 |
| 12 final-tree launcher runs | 1 | 934 | Launcher process from start to exit. The two runs with exit code 65 are in it (145 s) |
| 6 final-tree collector cells | 1 | 563 | Gate step from start to end. No step waited for the GPU lock |
| 74 runs of the third two-GPU allocation | 2 | 14,898 | Slurm accounting of job 7357070: 7,449 s elapsed with two GPUs allocated, with the environment setup and the model downloads. The launchers of the 74 runs ran 7,050 s of it, 2,610 s in the 29 runs with an exit code other than 0 |

That is 51,085 GPU-seconds (14.2 GPU-hours). Not in it, and no measurements of
this record: the opt-in GPU test (two logged sessions of 254 s and 252 s, a rerun
of two of its tests, later sessions without a log, two sessions on the state
`second-intermediate-tree` of 751 s together and two on `final-tree` of 645 s);
the two-cell smoke of the pending-memory request (130 s); the second pass of the
twelve launcher runs of the final tree (624 s) and its control and probe runs
(407 s); the engine runs that were made on the workstation GPU while the
changes of the files were written and checked, of which no record was kept;
and one earlier pass of the last two groups, on a state of the runtime files
between `second-intermediate-tree` and `final-tree` that this record does not
describe (four of the eleven files changed after it, and the runs were made
again on `final-tree`): the workstation matrix with its test
sessions and control runs, 3,317 s, and a two-GPU allocation of 7,933 s,
together 19,183 GPU-seconds. The phase split of a launcher run is in
[Runs](#runs): the sweep takes seconds, the engine start and shutdown the rest.

## Reproduce

```bash
cd python/aisim
AISIM_VLLMBENCH_GPU_TEST=1 <vllm python> -m pytest --noconftest -o addopts="" --strict-markers \
    tests/e2e/collector/test_fpm_vllmbench_gpu.py
```

At the time of this record the test started the launcher five times with the flags
of the runs above (aggregated
with `auto`, decode with `host`, prefill with `cuda-event`, an aggregated sweep
that is stopped with SIGTERM to the launcher alone, and a refused flag) and
checked the result files. A single run, from `python/aisim` (the launcher starts
from any directory when it is given by its full path):

```bash
HF_HUB_OFFLINE=1 <vllm python> collector/fpm_forward/runtime/vllmbench_launcher.py \
    --model Qwen/Qwen3-0.6B --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8]}' \
    --max-num-seqs 16 --max-num-batched-tokens 128 --gpu-memory-utilization 0.45 \
    --max-model-len 512 --benchmark-warmup-iterations 2 --benchmark-timeout 240 \
    --benchmark-mode decode --benchmark-timing-source auto \
    --benchmark-output-path /tmp/vllmbench/benchmark.json
```

The 16 launcher runs by hand ran this command with vLLM's in-process executor.
The launcher now starts the engine with `--distributed-executor-backend mp` when
the command names no backend; add `--distributed-executor-backend uni` to repeat
those runs, and expect the launcher's warning about the host clock of a decode
point's last step. As it stands, the command is the run `ft-decode-auto` of the
[final-tree matrix](#final-tree-matrix), and with the flag added, on the host
clock, `ft-decode-host-uni`.

The two-GPU and parity runs are repeated from their archives: `kit/cases.sh` and
`kit/run_case.py` of a two-GPU archive hold every command line (`kit/cases.v5.sh`
and, from the seventh start on, `kit/cases.v6.sh` in the archive of the third
allocation, whose `kit/faulty/` holds the scratch subclasses), and
`scripts/run_one.sh` with the queue scripts those of the parity archive, whose
`scripts/make_all_analysis.sh` rebuilds its tables from the run directories on a
CPU.

## Files

[`runs.json.gz`](runs.json.gz) has one record per run: its group, the state of the
runtime files it loaded, environment, command line, exit code, launcher wall time,
the sha256 of the rank file, its status, coverage and `gpu_timing` block, the two
measured sums and the rank's diagnostics (step counters, delivery lags, flush
steps). The records whose name starts with `c-` are the collector cells: they add
the plan and cell identity, the time of the gate step without the wait for the
GPU, and the two clocks' quantiles per cell, and `staged_runtime_sha256` holds
the sha256 of every runtime file that was staged into those cells. The records
`cl-*` (two GPUs) and `par-*` (parity) hold one entry per rank file under `ranks`
and the two clocks per class of points under `clocks`; a `par-*` record also names
its producer and the load average. The records `ft-*` are the launcher runs of
the final tree: they add the load average, the executor backend that the
launcher recorded, the number of its `WARNING` lines, the forward and iteration
index of the last sample and the two clocks per class of points; the records
`c-ft-*` are its collector cells, in the form of the `c-*` records.
`final_tree_comparisons` holds the per-point comparisons between two of its
launcher runs, `final_tree_forward_index_identity` the sets of runs with equal
forward indices, and `final_tree_host_check` and `final_tree_second_pass` the
control, probe and second-pass runs, which are no records. The records `it2-*`
and `c-it2-*` are the same for the second intermediate state, with
`second_intermediate_tree_comparisons`; `archive_directory` names their
directory in the archive, where the launcher runs are called `ft-*`. The records
`cl2-*` and `cl3-*` are the runs of the two later two-GPU allocations, in the
form of the `cl-*` records; they add the load average before the run, the
number of the launcher's `WARNING` lines, the executor backend of each accepted
rank file, `capacity.common` where it speaks of GPU timing, the times of a
stop and, where a counting subclass ran, the passes in which the ranks left
their waits. `two_gpu_later_comparisons` holds the comparisons between two of
their runs. `runtime_states`, `raw_archives`,
`gpu_seconds` and `percentile_rules` are described under
[Code identity, raw runs and GPU time](#code-identity-raw-runs-and-gpu-time). The
run directories with the logs and the result files are not part of this folder.
The file is the gzip of the JSON text, byte for byte: `gzip -dc runs.json.gz`
prints it.