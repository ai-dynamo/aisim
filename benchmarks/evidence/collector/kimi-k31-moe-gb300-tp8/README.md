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

On the four original coordinates, MAPE decreased from 49.58% to 14.07%. Changing only the row selection yielded 39.05%. The revised 95th percentile absolute percentage error was 17.28%.

| Batch | Past tokens per request | Prior (ms) | Revised (ms) | Measured (ms) | Signed error |
|---:|---:|---:|---:|---:|---:|
| 1 | 1024 | 13.749 | 10.842 | 9.216 | +17.65% |
| 1 | 4096 | 13.574 | 10.661 | 9.255 | +15.19% |
| 4 | 1024 | 16.182 | 11.928 | 10.578 | +12.76% |
| 4 | 4096 | 16.295 | 12.064 | 10.901 | +10.67% |

The [ten-coordinate receipt](gb300-tp8-results.json) contains the four score points, their residuals, and a supplementary comparison of the six calibration coordinates with separate unprofiled forwards.
