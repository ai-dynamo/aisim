<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SGLang prefill admission controls and shortest-prefill-first: Qwen3.8 AgentX replay evidence

This is the replay evidence for SGLang's prefill admission controls (`min_free_slots_delay`, `prefill_max_requests`,
`prefill_delayer`) and its `shortest_prefill_first` schedule policy, as documented in
[workers.md](../../../docs/replay/engine/workers.md#sglang-prefill-admission-controls). Scoring rules were recorded
before each run. The keep decisions were made by the project owner.

## Setup
- **Points:** the 26 InferenceX AgentX points for Qwen3.8-Flash-Next on H200, B200, B300 and GB300, replaying whole
  agent sessions with host CPU overhead on.
  - Truth: `ai-dynamo/aisim-infx-cache` at d92c9fe8.
  - Operation data: `ai-dynamo/aisim-data` 2ad7f0c2.
  - Host cost: `ai-dynamo/aisim-data` e2c265ab.
- **Code:**
  - The change is commit 1433d669a, applied to the campaign's model build at that time.
  - A driver outside this repository maps each recipe's SGLang flags to the new `workers.aggregated.scheduler` fields.
  - The baseline is the same build without the change.
- **Metrics:**
  - TTFT and TPOT e2e error: the ratio of means over matched requests.
  - p5-p95 quantile error.
  - Bootstrap SE for both.
- **Gates:** TTFT 11 %, TPOT 6 %, applied to both errors. "All four" counts the points inside every gate.
- **W1:** the campaign's warm-up exclusion rule, reported alongside.
- **Flagged points**, all GB300 TP1:

| point | concurrency | max running | flags |
|---|---|---|---|
| 447622 | 8 | 2 | `shortest_prefill_first` |
| 447618 | 20 | 6 | `min_free_slots_delay: 2`, `shortest_prefill_first` |
| 447619 | 36 | 12 | `min_free_slots_delay: 2`, `shortest_prefill_first` |
| 447620 | 56 | 35 | `min_free_slots_delay: 2`, `prefill_max_requests: 4`, delayer (ratio 0.2, 300 ms) |
| 447621 | 80 | 72 | `min_free_slots_delay: 2`, `prefill_max_requests: 4`, delayer (ratio 0.1, 300 ms) |

## Pre-declared rules
| rule | admission controls (A) | shortest-prefill-first (S) |
|---|---|---|
| must hold | A1: unflagged points bit-identical. A4: TPOT error at the flagged points does not rise by more than 2 SE and 1 point. | S1: points without the policy bit-identical. S4: TPOT pred/sil moves by no more than 2 SE and 1 point, in either direction. |
| target | A2: prefill passes per request move toward the server's. A3: TTFT quantile error drops at each flagged point. | S2: the short-request TTFT gap shrinks, and the long-request prediction rises toward silicon. S3: TTFT quantile error drops at 2 of 3 points. |

## Results
**Gate counts** (of 26):

| | TTFT e2e | TTFT p5-p95 | TPOT e2e | TPOT p5-p95 | all four | all four, W1 |
|---|---|---|---|---|---|---|
| flags unset | 20 | 17 | 17 | 19 | 12 | 14 |
| admission controls | 20 | 19 | 20 | 21 | 13 | 15 |
| shortest-prefill-first alone | 20 | 18 | 17 | 19 | 12 | 14 |
| both (this change) | 19 | 21 | 19 | 21 | 14 | 16 |

The 21 points without a flag are bit-identical across all four builds.

**Flagged points** (error %, unset -> both; with W1 only TPOT e2e moves by more than 0.2):

| point | TTFT e2e | TTFT p5-p95 | TPOT e2e | TPOT p5-p95 | TPOT pred/sil |
|---|---|---|---|---|---|
| 447622 c8 | 9.5 -> 16.6 | 21.7 -> 8.6 | 4.5 -> 4.4 | 4.7 -> 4.8 | 1.045 -> 1.044 |
| 447618 c20 | 5.3 -> 22.7 | 46.3 -> 12.8 | 9.0 -> 6.2 | 9.2 -> 5.4 | 1.090 -> 1.062 |
| 447619 c36 | 11.7 -> 8.9 | 85.6 -> 10.3 | 2.4 -> 1.1 | 2.9 -> 2.1 | 1.024 -> 0.989 |
| 447620 c56 | 1.7 -> 4.1 | 21.5 -> 5.3 | 7.8 -> 2.1 | 9.7 -> 3.6 | 1.078 -> 1.021 |
| 447621 c80 | 9.5 -> 9.9 | 15.9 -> 6.5 | 9.6 -> 5.1 | 10.6 -> 6.1 | 1.096 -> 1.051 |

**Prefill passes per request** (server / replay):

| point | server | unset | admission controls | both |
|---|---|---|---|---|
| 447618 | 0.80 | 1.12 | 0.83 | 0.79 |
| 447619 | 0.78 | 1.12 | 0.81 | 0.79 |
| 447620 | 0.59 | 0.89 | 0.65 | 0.65 |
| 447621 | 0.52 | 0.78 | 0.60 | 0.60 |

**TTFT by uncached tokens at first admission** (p50 ms, matched requests; bins fixed by the unset replay):

| point | bin | silicon | unset | both |
|---|---|---|---|---|
| 447618 | short (< 1k) | 750 | 1669 | 889 |
| 447618 | long (>= 16k) | 6106 | 3237 | 6304 |
| 447619 | short | 938 | 3264 | 890 |
| 447619 | long | 10004 | 3927 | 7860 |
| 447622 | short | 414 | 557 | 378 |
| 447622 | long | 1786 | 1253 | 1674 |

**Rule outcomes:**
- **Admission controls, against unset:**
  - A1 passes (22 of 22).
  - A2 passes (4 of 4).
  - A4 passes.
  - A3 fails at 447618 and 447619, which is not most points, so it was kept.
  - The 447618 TTFT rise comes from queue order: silicon runs shortest-prefill-first there.
- **Shortest-prefill-first alone, against unset:**
  - S1 passes (23 of 23).
  - S2 passes (3 of 3).
  - S3 passes (3 of 3; every drop larger than 2 SE).
  - S4 fails at 447618: +1.8 points against 2 SE = 1.73.
- **Both, against admission controls alone:**
  - S2 and S3 pass.
  - S4 fails at 447618: TPOT pred/sil 1.026 -> 1.062, +3.6 points against 2 SE = 3.0.

## Owner decision on the 447618 TPOT rule
The project owner kept shortest-prefill-first despite the S4 failure at 447618. They attributed that point's TPOT
over-prediction to the truth source.
- **Truth caveat:** the GB300 points ran an SGLang nightly. On identical requests it is about 5 % faster than the
  v0.5.23 release that replay models, and its decode iterations are 5.3 % faster at the batch sizes 447618 runs most.
- **Effect:** even a perfect v0.5.23 model would read TPOT pred/sil of about 1.04-1.05 there.
- **What remains:** replay's prefill stall share, which the admission controls reduce.
- **Why the rise is accepted:** shortest-prefill-first's continuing-chunk cap adds smaller chunk passes, a mechanism
  SGLang also runs.

## Limitations
- **Run-to-run variation:** in one of the scored runs, 17 of 10,099 matched pairs at 447621 differed by up to 0.2 ms from
  a rerun of the same code. A single-worker rerun reproduced the baseline exactly. The cause was not investigated.
- **Not modeled:**
  - the prefill delayer's token-usage watermark and DFlash's automatic min-free-slots threshold;
  - shortest-prefill-first's periodic log line;
  - LRU recency refreshes on the sort's prefix probes.
