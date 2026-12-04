<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Kimi K3.1 Pro MXFP4 MoE on GB300 TP8

This op-level decode profile covers batch 1 or 4 and 512–6144 past tokens
per request on the same trained SGLang deployment as the
[all-reduce pilot](../kimi-k31-fused-ar-gb300-tp8/README.md). AISim packages the
[MoE calibration](../../../../python/aisim/src/aisim_core/systems/profiles/kimi_k31/gb300/sglang/0.5.21/kimi_k31_fused_moe_graph.json)
alongside the matching all-reduce calibration. The standard systems data
loader makes both available to the op-level estimator.

The standalone reference is a single routed expert layer from the native
SGLang build `0.0.0.dev1+ge79de62d2.d20261104`. The source
`sglang_mxfp4_flashinfer_trtllm_moe_kimi_k31_situ_cuda_graph` measures
TopK through standalone expert finalization on one TP8 shard, with EP1,
hidden size 3584, intermediate size 3072 and 16 of 896 experts. Job
2587947 used synthetic packed weights, the native SiTU activation (alpha 4,
clamp 25) and five power-law routing draws per graph. Ten clean CUDA Graph
replays gave 21.280 µs per layer at batch 1 and 40.947 µs at batch 4. A
separate CUPTI capture at each batch recorded one launch and 30 graph nodes.
The source is opt-in. Generic MoE selection continues to use its published
0.5.21 SiLU rows.

The full trained model in job 2576267 executes a fused front projection,
routing, two expert GEMMs and a concurrent shared branch. Expert finalize and
latent RMSNorm execute inside the push-norm all-reduce. Latent up and the
residual addition have separate timing. Each calibration row divides the
original measured routed GPU time by 92 times the new standalone per-layer
price for its batch. [Standalone measurement receipts](https://huggingface.co/datasets/ai-dynamo/aisim-data/blob/b2a5137b4c70c8ef6ed6fd1a53c89f8aa6e51824/audit/kimi-k31-standalone-moe/manifest.json) ·
[Native Kimi finish and communication](https://github.com/sgl-project/sglang/blob/afcd7d6b487a9cbe73e25941971b4cc107e6f9ae/python/sglang/srt/models/kimi_k3.py#L1716)

Each of six calibration coordinates uses three inputs on eight ranks.
In all 144 graph replays, each of 92 MoE layers ran one fused front, one routing
kernel, two routed GEMMs, and two shared compute kernels. The estimator
assigns simultaneous intervals to routed work first, then the front, then
the shared branch. Three terms sum to the price at each anchor.

- The time occupied by the fused front outside routed work.
- The exact standalone table price for 92 layers times the measured ratio of
  native routed GPU time to the recorded standalone reference. This ratio
  captures the difference between standalone and integrated execution. The traces give no separate latency for finalize
  itself.
- The time occupied by shared activation/down projection outside both groups.

Within a capture batch the estimator interpolates these quantities between
adjacent past-token counts. Rank and input aggregation use the median MoE
union and retain its component breakdown. Calibration uses the 512, 2048 and
6144 histories per request. The four previously diagnosed shapes, at 1024
and 4096, supply the evaluation. Their independent clean timings come from
job 2566649. For each shape, the benchmark takes the maximum rank-local
median of ten warmed-up unprofiled forwards. Separate traces from job 2567563
confirm graph replay on each rank and supply the residual breakdown. The
measured endpoint is one forward pass for the batch.

## Verification

The release dataset replaces all 44 GB300 eager decode coordinates with measured
CUDA Graph rows and includes two shorter graph coordinates. On the four original
evaluation shapes, switching to the matching standalone MXFP4 row reduces MAPE
from 49.56% to 36.68%. The earlier 0.5.21 SiLU reference gave 39.02%. Modeling the fused front, routed work and concurrent
shared expert reduces it to **14.04%**. The graph DSA stage before the all-reduce
fix yields 126.59% on the same inputs. [HF data revision](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/f8fa028b6baab37fa6e427ab9cf8d9769f4a57e9)

| Batch | Past tokens per request | Fused AR (ms) | Matched MXFP4 row (ms) | Fused MoE (ms) | Measured (ms) | Fused MoE signed error |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 13.749 | 12.778 | 10.842 | 9.216 | +17.65% |
| 1 | 4096 | 13.562 | 12.591 | 10.649 | 9.255 | +15.06% |
| 4 | 1024 | 16.182 | 14.546 | 11.928 | 10.578 | +12.76% |
| 4 | 4096 | 16.298 | 14.662 | 12.068 | 10.901 | +10.70% |

The [release comparison](gb300-tp8-graph-refresh.json) records the table and
calibration hashes, all four stages and the six supplemental coordinates. The
earlier [pilot comparison](gb300-tp8-results.json) records 14.07% MAPE with the
pilot DSA table and includes the per-operator residual breakdown.

## Standalone MoE coverage

All six GPU types have native single-layer timings at TP1, TP2, TP4 and TP8,
with EP1 and the 27 token counts previously covered by SGLang 0.5.21. The
648 coordinates include the twelve TP8 batch-1 and batch-4 points. H100 and H200 select the Triton runner with experts upcast to BF16.
B200, B300, GB200 and GB300 select the FlashInfer `trtllm_sm100` W4A8 runner.
On each system the recorded latency covers TopK through standalone finalize.
The six-device evidence bundle includes raw event timings, graph trace hashes,
kernel counts and the resolved native runner. Whole-model calibration and
held-out error measurements are available for GB300 TP8.

[Full 648-point standalone evidence](https://huggingface.co/datasets/ai-dynamo/aisim-data/blob/f8fa028b6baab37fa6e427ab9cf8d9769f4a57e9/audit/kimi-k31-standalone-moe/full-grid/manifest.json) ·
[Vendor K3.1 runner selection](https://github.com/sgl-project/sglang/blob/afcd7d6b487a9cbe73e25941971b4cc107e6f9ae/python/sglang/srt/arg_groups/model_overrides/kimi_k3.py#L260-L278) ·
[Native automatic MXFP4 runner resolution](https://github.com/sgl-project/sglang/blob/afcd7d6b487a9cbe73e25941971b4cc107e6f9ae/python/sglang/srt/layers/quantization/mxfp4.py#L1514-L1521)

## Matched serving-build comparison

A separate job timed the official 0.5.21 build and the Kimi vendor build on
the same GB300, with identical checkpoint-format parameters, hidden tensors
and five router-logit draws per batch. Both builds ran SiTU, standalone
finalize and ten clean timed replays. Each profiled replay contained 30
unique graph nodes. The official build used FlashInfer 0.6.18 (autotune v1)
and the vendor build used 0.7.2 (autotune v1 and v2). The median B1 latency
was 21.990 µs for the official build and 20.893 µs for the vendor build
(−4.99%). At B4 they measured 40.538 and 40.954 µs (+1.03%), with
overlapping sample ranges. [Matched build receipts](https://huggingface.co/datasets/ai-dynamo/aisim-data/blob/b9ff1906dfd88bd5a57ccb9f552190b397f2c6c2/audit/kimi-k31-standalone-moe/comparisons/gb300-tp8-official-vendor-situ.json)
