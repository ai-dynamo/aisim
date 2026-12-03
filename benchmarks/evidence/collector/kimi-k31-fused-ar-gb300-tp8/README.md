<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Kimi K3.1 Pro fused all-reduce on GB300 TP8

This pilot covers one ordinary SGLang decode step with trained MXFP4 experts,
BF16 projections, FP8 FlashMLA KV, TP8, EP1, and no speculative tokens. Eight
GB300 GPUs on two Grace hosts share one NVL72 fabric. The SGLang image embeds
source revision `afcd7d6b487a9cbe73e25941971b4cc107e6f9ae`. The checkpoint
revision is `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e`.

The communication profile contains six measurements at batches 1 and 4 and
512, 2048, and 6144 past tokens per request. Each coordinate uses three independent
inputs. Each rank's target graph contains 92 pull-residual, 93 push-residual,
92 push-norm/finalize, and two one-shot collectives. Each timestamp refers to a
GPU activity correlated to the target graph launch. The estimator charges the
union of collective intervals after subtracting the union of their intersections
with other GPU work in the same graph. This is an attribution convention for an
additive model. Device intervals can overlap even when one kernel waits for data
from another. At each coordinate the profile takes the median exposed time over
the eight ranks, then the median over inputs. The consumer interpolates between
adjacent histories at the same batch.

## Data and reproduction

The [packaged communication profile](../../../../python/aisim/src/aisim_core/systems/profiles/kimi_k31/gb300/sglang/0.5.21/kimi_k31_fused_allreduce_graph.json)
contains the six calibration rows and digests of their source measurements.
Calibration job 2576267 occupied eight GPUs for 1,336 seconds (10,688 GPU-seconds).
It used three warmup forwards at each shape and paired profiled and unprofiled
forwards for three input seeds. The measured interval covers GPU activity in the
decode forward only. A phase-by-phase GPU allocation time breakdown is unavailable.

The four-point comparison used the SGLang `0.5.21` query slot with shared
version tables, op-level silicon selection, and fallback policy `deny`. The
native Kimi SGLang build identifier was `0.0.0.dev1+ge79de62d2.d20261104`.
The original experiment used `ai-dynamo/aisim-data@03b404cad4ff213c7474aaa78838c178cf1bbe4a`
plus six native DSA graph measurements from job 2566053 (batch 1 and 4,
histories 512, 2048 and 8192). The scoring receipt records the digest of that
DSA input. The release uses the pinned dataset for DSA and includes the
communication profile with the runtime. For batch `b` and history `s` per
request, the public query is `predict_decode_latency_total(b, b * s)`.

The scoring endpoint uses 10 unprofiled model-runner forward measurements per
shape after three warmups in job 2566649. For each shape it reports the maximum
of the eight rank medians. A separate paired trace job, 2567563, verified the
target graph launch on every rank and supplied the component breakdown. Both
jobs use the same trained checkpoint and runtime. Prompt tokenization, request
scheduling and sampling fall outside this forward latency.

## Held-out decode latency

The release candidate uses the 44 remeasured GB300 graph rows and the two
short-history TP8 measurements in [six-GPU dataset revision e5e998ac](https://huggingface.co/datasets/ai-dynamo/aisim-data/commit/e5e998aca50175005e703c353d60cadefc7aaa87).
On this dataset, fused all-reduce reduces the four-point MAPE from **126.59% to
49.56%**. The pilot dataset gave 126.61% and 49.58% on the same controls.

| Batch | Past tokens per request | DSA graph only (ms) | With fused all-reduce (ms) | Measured (ms) | Signed error |
|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 21.119 | 13.749 | 9.216 | +49.19% |
| 1 | 4096 | 21.120 | 13.562 | 9.255 | +46.55% |
| 4 | 1024 | 24.063 | 16.182 | 10.578 | +52.98% |
| 4 | 4096 | 24.144 | 16.298 | 10.901 | +49.51% |

The [scoring receipt](four-point-results.json) records the pinned release inputs and per-point predictions under `release_refresh`. Its pilot results include per-component residuals, overlap sensitivity, the separate MoE table experiment and the native verification job IDs. The largest remaining compute terms are routed experts, the merged MoE front projection, and concurrent compute groups that the estimator adds independently.
