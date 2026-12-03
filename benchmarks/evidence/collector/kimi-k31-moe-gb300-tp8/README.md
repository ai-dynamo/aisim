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

The reference table is the primary SGLang 0.5.21
`sglang_mxfp4_flashinfer_trtllm_moe` row for the exact token count,
`power_law_1.01`, hidden size 3584, intermediate size 3072, 16 of 896
experts, TP8 and EP1. It measures the standalone operator from TopK through
finalize, with SiLU activation in the collector used for that table. The
native Kimi vendor build from job 2576267 uses the FlashInfer MXFP4
`trtllm_sm100` runner with SiTU. It executes a fused front projection,
routing, two expert GEMMs and a concurrent shared branch. The expert
finalize and latent RMSNorm execute inside the already priced push-norm
all-reduce. Latent up and the residual addition have separate timing.
[Standalone collector](https://github.com/ai-dynamo/aisim/blob/5c0f54a55beea5ff4a6cde4d231c18402e7d4b0e/python/aisimulate/collector/sglang/collect_moe.py#L1102) ·
[Collector activation default](https://github.com/ai-dynamo/aisim/blob/5c0f54a55beea5ff4a6cde4d231c18402e7d4b0e/python/aisimulate/collector/case_generator.py#L1633) ·
[Native Kimi finish and communication](https://github.com/sgl-project/sglang/blob/afcd7d6b487a9cbe73e25941971b4cc107e6f9ae/python/sglang/srt/models/kimi_k3.py#L1716)

Each of six calibration coordinates uses three inputs on eight ranks.
In all 144 graph replays, each of 92 MoE layers ran one fused front, one routing
kernel, two routed GEMMs, and two shared compute kernels. The estimator
assigns simultaneous intervals to routed work first, then the front, then
the shared branch. Three terms sum to the price at each anchor.

- The time occupied by the fused front outside routed work.
- The exact standalone table price for 92 layers times the measured ratio of
  native routed GPU time to the recorded standalone reference. This ratio
  includes routing, activation, shape and execution differences between the
  two implementations. The traces give no separate latency for finalize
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
from 49.56% to 39.02%. Modeling the fused front, routed work and concurrent
shared expert reduces it to **14.04%**. The graph DSA stage before the all-reduce
fix yields 126.59% on the same inputs. [HF data revision](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/e5e998aca50175005e703c353d60cadefc7aaa87)

| Batch | Past tokens per request | Fused AR (ms) | Matched MXFP4 row (ms) | Fused MoE (ms) | Measured (ms) | Fused MoE signed error |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 13.749 | 12.901 | 10.842 | 9.216 | +17.65% |
| 1 | 4096 | 13.562 | 12.714 | 10.649 | 9.255 | +15.06% |
| 4 | 1024 | 16.182 | 14.906 | 11.928 | 10.578 | +12.76% |
| 4 | 4096 | 16.298 | 15.023 | 12.068 | 10.901 | +10.70% |

The [release comparison](gb300-tp8-graph-refresh.json) records the table and
calibration hashes, all four stages and the six supplemental coordinates. The
earlier [pilot comparison](gb300-tp8-results.json) records 14.07% MAPE with the
pilot DSA table and includes the per-operator residual breakdown.

## Standalone MoE coverage

The six-GPU dataset refresh measures DSA decode. The standalone MoE tables
already in the dataset provide the reference prices for this experiment.
This PR uses the GB300 SGLang 0.5.21 table and 144 independent trained-model
graph traces to calibrate the native fused MoE price. The four held-out
whole-model measurements and the calibration are specific to GB300 TP8.

At the same TP8/EP1 geometry, batch 1 and 4, B200, B300 and GB200 also have
SGLang 0.5.21 FlashInfer TRT-LLM W4A8 rows. H100 and H200 have W4A16 Marlin
rows in 0.5.21 and W4A16 Triton rows in 0.5.23. In the pinned K3.1 vendor
build, automatic runner selection requests FlashInfer on SM100/SM103 and
resolves to Triton on Hopper. A dedicated K3.1 standalone collection would
need to record this resolved runner and the SiTU activation on each GPU.
[Vendor K3.1 runner selection](https://github.com/sgl-project/sglang/blob/afcd7d6b487a9cbe73e25941971b4cc107e6f9ae/python/sglang/srt/arg_groups/model_overrides/kimi_k3.py#L260-L278)
· [Native automatic MXFP4 runner resolution](https://github.com/sgl-project/sglang/blob/afcd7d6b487a9cbe73e25941971b4cc107e6f9ae/python/sglang/srt/layers/quantization/mxfp4.py#L1514-L1521)
