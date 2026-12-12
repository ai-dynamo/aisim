<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Qwen3.8-Flash-Next MTP decode iteration outside the forwards

Evidence for `MTP_ITERATION_US` in `crates/core/src/perfmodel/operators/qwen38.rs`: per system and TP/EP size, the GPU
work an SGLang v0.5.23 MTP decode iteration (`nextn` 3) runs inside its FPM wall but outside the three DeviceTimer
windows (draft decode graph, target verify, draft-extend graph), and the GPU idle there.

| File | Content |
| --- | --- |
| `buckets.csv` | One row per traced (cell, running requests) bucket, with the GDN verify lane and state dtype the cell served with: iterations, the mean summed kernel time of each kind, the kernel union, the median idle, the median traced wall minus windows, and the time between iterations. |
| `fpm_bybs.csv` | One row per (cell, profiler-free FPM capture, running requests) with 50 or more decode steps, tagged with the capture's served GDN verify lane and state dtype (from its point's server arguments; a capture served on another lane stays, tagged, and `recompute.py` leaves it out): the median and mean of `wall_time` minus the timed device time, and the median host emission period minus the wall. |
| `recompute.py` | Derives the table from the two CSVs and prints it, then the model against every FPM row. |

`python3 recompute.py` prints the rows of `MTP_ITERATION_US`. The unit test
`python/aisim/tests/unit/sdk/models/test_qwen38_mtp_iteration_evidence.py` parses the Rust table and fails when it
differs from the script's output.

## Captures

Rank 0 of SGLang v0.5.23 serving the AgentX workload (seed 42, `nextn` 3, 4 draft tokens), with each cell's serving
checkpoint, EP size and KV dtype. The same captures give the MTP graph terms
([`../qwen38-mtp-graph/`](../qwen38-mtp-graph/README.md)).

| System | TP / EP | Slurm jobs | Tracer | Running requests | FPM captures (point, seed, concurrency) |
| --- | --- | --- | --- | --- | --- |
| `b200_sxm` | 1 / 1 | 3100201, 3102470 | nsys | 2-9 | 447675 s42 c8 and c1 |
| `b200_sxm` | 2 / 1 | 3119225 | nsys | 2-4 | 447676 s42 c8 |
| `b300_sxm` | 1 / 1 | 1744000, 1746959 | nsys | 9-13 | 447134 s42 c12, 447136 s42 c24 |
| `b300_sxm` | 4 / 4 | 1744001, 1744469 | nsys | 1-2 | 447141 s42 c2, 447140 s42 c1 |
| `gb300` | 1 / 1 | 2513385 | CUPTI (torch profiler) | 1-2 | 447622 s42 c8 and c1, 447618 s42 c20 |
| `gb300` | 4 / 4 | 2514194 | CUPTI (torch profiler) | 1 | 447623 s7 c3 (flag-free recapture), 447623 s42 c3 |
| `h200_sxm` | 2 / 2 | 6671089, 6676519 | nsys | 7-14 | 447790 s42 c12, 447794 s42 c8, 447792 s42 c16 (447793 s42 c1 served on FlashInfer: left out) |
| `h200_sxm` | 4 / 4 | 6727601 | nsys | 7-10 | 447796 s42 c8, 447795 s42 c1 |

The FPM step captures run without a profiler on the same deployments. Their first row per cell is the trace's own
point and seed, except GB300 TP4/EP4: its seed-42 capture ran with a recipe environment flag, so its row reads the
flag-free recapture, seed 7. That is the step scorer's held-out seed, so the GB300 TP4/EP4 host idle (taken from that
FPM, below) is fitted on the held-out seed and that cell's seed-7 iteration score is not held out; the seed-42 capture
would give 126.6 us instead of 124.6.
The raw traces (nsys reports and their CSV exports, CUPTI chrome traces) and the per-iteration extracts are kept with
the campaign evidence outside the repository. `traces.sha256` holds the SHA-256 of every file the derivation read, as
`<job>/<file>`: per nsys job its three exports (`report_cuda_gpu_trace`, `report_cuda_api_trace`,
`report_nvtx_pushpop_trace`), per CUPTI job its chrome traces (every rank of GB300 TP4/EP4, which reads rank 0; the 18
windows of 1789062).

### Source jobs

Every job ran SGLang v0.5.23 (commit `297e54fd105e974cdf401e5b4d20253a22c16f90`) from the container image named,
whose SHA-256 follows; the x86 image `sglang-0523-f7876bef.sqsh` was imported per cluster, so it has two digests
(B200 and H200 `62f0fd38e55be75b7329f1166b520ed5d150c3ebeb5a96d8cda0559fbaefd43a`, B300
`4cd44a66d8dfe1d1615f45831078becb936d780c220e91139d294c6aaa9bb128`); GB300 ran
`sglang-0523-arm64-7f132b89.sqsh` (`cc01864b751bfd29873ebbfa8c9a95c09f73ad30883727e613a2a8e5246fa4a1`). Warm-up:
each job started the server, ran the AgentX tier at seed 42, configured for 1200 s (the client's own warm-up phase of
25-205 s precedes its profiling phase), and opened the capture window 300 s into the profiling phase. The harness
stopped the client and the server once the capture window closed, so most jobs ended before the tier did (2514194:
684 s in all). 1789062 opened the first of its 18 windows 30 s into the profiling phase and the next ones 60-74 s apart
(measured window starts: a 50 s gap after each window's capture and trace export). "Quiesced" windows froze AgentX, drained the server and started on an idle GPU (the window then
opens with a prefill burst); "steady state" windows started under load. GPU time is the Slurm allocation: GPUs
allocated times the elapsed wall (`sacct`). KV dtype, SSM state dtype and the GDN lane flags are the effective server
arguments of each job (`auto` resolves to BF16 on these checkpoints); the verify lane follows from them as SGLang
resolves it.

| Job | Cell (point, concurrency) | Use | Tracer | GPUs | Elapsed | GPU-s | Window | Image | KV dtype | SSM dtype | GDN decode / verify / ReplaySSM spec: verify lane |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3100201 | B200 TP1/EP1 (447675 c8) | table | nsys | B200 x 1 | 31:02 | 1862 | 80 steps from 300 s, steady state | x86 `62f0fd38` | auto (bfloat16) | bfloat16 | flashinfer / unset / off: FlashInfer |
| 3102470 | B200 TP1/EP1 (447675 c8) | table | nsys | B200 x 1 | 30:53 | 1853 | 120 steps from 300 s, quiesced | x86 `62f0fd38` | auto (bfloat16) | bfloat16 | flashinfer / unset / off: FlashInfer |
| 3119225 | B200 TP2/EP1 (447676 c8) | table | nsys | B200 x 2 | 16:28 | 1976 | 120 steps from 300 s, quiesced | x86 `62f0fd38` | auto (bfloat16) | bfloat16 | flashinfer / unset / off: FlashInfer |
| 1744000 | B300 TP1/EP1 (447134 c12) | table | nsys | B300 x 1 | 15:20 | 920 | 80 steps from 300 s, steady state | x86 `4cd44a66` | fp8_e4m3 | bfloat16 | flashinfer / triton / on: ReplaySSM |
| 1746959 | B300 TP1/EP1 (447134 c12) | table | nsys | B300 x 1 | 46:25 | 2785 | 120 steps from 300 s, quiesced | x86 `4cd44a66` | fp8_e4m3 | bfloat16 | flashinfer / triton / on: ReplaySSM |
| 1744001 | B300 TP4/EP4 (447141 c2) | table | nsys | B300 x 4 | 14:34 | 3496 | 80 steps from 300 s, steady state | x86 `4cd44a66` | bfloat16 | bfloat16 | flashinfer / triton / on: ReplaySSM |
| 1744469 | B300 TP4/EP4 (447141 c2) | table | nsys | B300 x 4 | 12:34 | 3016 | 400 steps from 300 s, steady state | x86 `4cd44a66` | bfloat16 | bfloat16 | flashinfer / triton / on: ReplaySSM |
| 2513385 | GB300 TP1/EP1 (447622 c8) | table | CUPTI | GB300 x 4 (1 used) | 11:27 | 2748 | 120 steps from 300 s, steady state | arm64 `cc01864b` | bfloat16 | bfloat16 | flashinfer / triton / on: ReplaySSM |
| 2514194 | GB300 TP4/EP4 (447623 c3) | table | CUPTI | GB300 x 4 | 11:24 | 2736 | 120 steps from 300 s, steady state | arm64 `cc01864b` | bfloat16 | bfloat16 | flashinfer / triton / on: ReplaySSM |
| 6671089 | H200 TP2/EP2 (447790 c12) | table | nsys | H200 x 2 | 18:03 | 2166 | 80 steps from 300 s, steady state | x86 `62f0fd38` | auto (bfloat16) | float32 | flashinfer / unset / on: ReplaySSM |
| 6676519 | H200 TP2/EP2 (447790 c12) | table | nsys | H200 x 2 | 14:50 | 1780 | 120 steps from 300 s, quiesced | x86 `62f0fd38` | auto (bfloat16) | float32 | flashinfer / unset / on: ReplaySSM |
| 6727601 | H200 TP4/EP4 (447796 c8) | table | nsys | H200 x 4 | 15:48 | 3792 | 120 steps from 300 s, quiesced | x86 `62f0fd38` | auto (bfloat16) | float32 | flashinfer / unset / off: FlashInfer |
| 3122874 | B200 TP1/EP1 (447675 c8) | tracer check | CUPTI | B200 x 1 | 12:04 | 724 | 120 steps from 300 s, steady state | x86 `62f0fd38` | auto (bfloat16) | bfloat16 | flashinfer / unset / off: FlashInfer |
| 2484192 | GB300 TP1/EP1 (447622 c8) | tracer check | nsys | GB300 x 4 (1 used) | 24:55 | 5980 | 120 steps from 300 s, quiesced | arm64 `cc01864b` | bfloat16 | bfloat16 | flashinfer / triton / on: ReplaySSM |
| 1789062 | B300 TP1/EP1 (447136 c24) | not used (fails the FPM closure rule) | CUPTI | B300 x 1 | 27:30 | 1650 | 18 x 80 steps from 30 s, steady state | x86 `4cd44a66` | fp8_e4m3 | bfloat16 | flashinfer / triton / on: ReplaySSM |

Total 37,484 GPU-s (10.4 GPU-h), of which the table's twelve jobs 29,130 GPU-s. The nsys jobs traced CUDA graphs node by
node (`--cuda-graph-trace=node`) with the scheduler's step ranges as NVTX (an import hook); the CUPTI jobs used SGLang's
torch-profiler window (`/start_profile`, CPU and GPU activities, no stacks or shapes).

## Method

Per complete decode iteration of a trace (scheduler NVTX or `record_function` step ranges):

- span = draft graph's first kernel start to the draft-extend graph's last kernel end (the FPM `wall_time` analogue:
  `FpmTiming` spans the first timed interval's start to the last one's end);
- windows = the draft graph replay, every verify-stage row (load and graph replay) and the draft-extend graph replay,
  as DeviceTimer brackets them;
- inside the span and outside the windows, the kernels by kind: `sampling` (verify-stage kernels matching FlashInfer
  top-k/top-p renorm, the tree speculative sampling, softmax, argmax), `commit` (the GDN state commit: ReplaySSM compact
  commit, masked state and conv-window scatters, the verify commit outputs) and `other` (everything else, including
  eager rows between the stages); the idle is the span minus the windows minus the kernel union.

Then per cell:

- buckets are running-request counts with at least 5 iterations; the CSV keeps all buckets;
- each kernel kind's per-request part is the median, over the buckets above the smallest one, of the slope from the
  smallest bucket's MEAN; its fixed part is that mean minus the smallest batch times the per-request part. Means: the
  H200 TP2/EP2 ReplaySSM commit is bimodal (20-25 % of iterations at 250-490 us). A negative slope (B300 TP4/EP4
  `other`, -1.45 us between its two buckets) is noise around a flat kind and is priced at the median bucket mean;
- the in-span idle is the median of the bucket medians, leaving out the buckets whose traced span minus windows lies
  more than 5 % from the FPM median at the same batch. A bucket without an FPM batch of 50 or more steps is kept
  unchecked: H200 TP2/EP2 at 14, H200 TP4/EP4 at 10 and B200 TP1 at 8-9 requests. Keeping only the checked buckets
  would give 145.6 us instead of 126.8 (H200 TP2/EP2), 119.9 instead of 111.0 (H200 TP4/EP4) and 127.6 instead of
  128.4 (B200 TP1). Medians: a few traced iterations hold multi-ms host stalls (B300 TP1 at 12 requests: mean idle
  345 us, median 108 us) that the FPM does not show at that rate (FPM mean minus median 7-30 us);
- each cell is keyed by its system, TP/EP size, GDN verify lane and GDN state dtype, the lane and dtype the source
  jobs served with (table above; `MTP_ITERATION_LANE` in the code): B200 FlashInfer BF16, B300 and GB300 ReplaySSM
  BF16, H200 TP2/EP2 ReplaySSM FP32, H200 TP4/EP4 FlashInfer FP32. The state commit is lane-specific, and the other
  parts cannot be shown lane-independent: the H200 TP2/EP2 c1 point (447793) serves on the FlashInfer lane and its
  FPM wall minus device time at one request is 540 us against 475-477 us on ReplaySSM (c8, c12, c16); its rows stay in
  `fpm_bybs.csv`, tagged `flashinfer,float32`, and `recompute.py` leaves them out of the comparison;
- a cell with one bucket (GB300) takes the per-request parts of the B300 row at the same TP/EP size, labelled
  "per-request part from B300 (same SM103 kernels)" (the same ReplaySSM commit and sampling kernels), and its fixed
  parts from its bucket, so GB300 TP1 follows the B300 TP1 nsys row;
- GB300 TP4/EP4: the CUPTI trace's span minus windows is 1412 us against an FPM median of 472 us at one request (host
  stall from tracing at TP4), so no bucket closes; its idle is the FPM median minus the traced kernel union (124.6 us).

The kinds are serial: summed kernel time exceeds the kernel union by at most 0.2 us per iteration.

## Checks

Traced span minus windows against the FPM median, per bucket (within 5 %): all buckets with 5 or more iterations
close except B300 TP4/EP4 at 2 requests (+22.9 %, the capture's 2-request passes are perturbed), H200 TP2/EP2 at 9
requests (+10.3 %, 6 iterations), H200 TP4/EP4 at 7-8 requests (+8 %, the quiesced capture's first iterations) and
GB300 TP4/EP4. Their kernels still count; their idle does not.

The model (sum of the four terms) against the FPM median at every batch with 50 or more steps, as `recompute.py`
prints it (it also prints every batch; the unit test keeps this table equal to its output):

| Cell | Inside the measured requests | Extrapolated |
| --- | --- | --- |
| b200_sxm TP1/EP1 | -2.5..+3.2 % | -1.1..-0.1 % (1-2) |
| b200_sxm TP2/EP1 | +0.5..+2.1 % | +0.3..+4.3 % (1, 5-8) |
| b300_sxm TP1/EP1 | -2.3..+1.3 % | -6.0..+3.7 % (1-8, 13-24) |
| b300_sxm TP4/EP4 | +0.9..+2.8 % | +2.9 % (3) |
| gb300 TP1/EP1 | +4.8..+5.0 % | +0.5..+9.7 % (1, 3-6) |
| gb300 TP4/EP4 | -0.8..-0.4 % | - |
| h200_sxm TP2/EP2 | -1.2..+10.9 % | +0.1..+18.8 % (1-6, 15-20) |
| h200_sxm TP4/EP4 | -0.3..+2.9 % | -5.7..+9.1 % (1-6) |

H200 TP2/EP2 is the outlier. Its FPM rises by about 41 us per request at 1-6 requests and steps up by about 100 us
between 6 and 7, so in the c8, c12 and c16 captures the 7-14 request line prices +10.4..+18.8 % of wall minus device
(+50..+108 us per iteration) above it at 1-6 requests, where about 80 % of the c12 decode steps run (54,458 of 67,944
steps at batches with 50 or more). Inside the measured range it reaches +10.9 % (+110 us) at 13 requests (c12), and
extrapolated +11.3 / +10.5 % (+139 / +140 us) at 18 / 20 requests (c16). The c1 capture (447793) serves on the
FlashInfer lane, another deployment, and is left out of the comparison and of the values.

B300 TP1 is measured at 9-12 requests (nsys) and extrapolated elsewhere. A CUPTI capture of B300 TP1 c24 (point 447136,
job 1789062, 18 windows, 1,382 decode iterations at 2-29 requests) was run to validate it over 1-24 requests against
rules fixed before the run (no hang; agreement with the nsys medians at 9-13 requests; closure: traced kernels plus
idle within 5 % of the profiler-free FPM wall minus device time at every batch with 10 or more steps in both; the
per-request scaling; flat idle). It agrees with the nsys row at 9 and 12 requests (kernels +3.2/+3.3 %, idle -2/-4 us) and
its idle is flat (bucket medians 96-106 us), but its kernels plus idle lie +5.0..+8.6 % above the profiler-free FPM at
3-7 requests (all kernel time), which fails the 5 % closure rule, so it does not replace the row. It also shows a
known non-linearity the per-request part averages over: sampling steps up by about 95 us between 14 and 15 requests
and again between 16 and 17 (bucket means 632 -> 726 and 733 -> 826 us).

Tracer cross-checks on the same deployments: B200 TP1 CUPTI (job 3122874) against nsys at 3 requests: sampling +3.2 %,
commit +1.7 %, other +8 us, kernel union +4.0 %, idle +0.3 us; GB300 TP1 nsys (job 2484192, quiesced start) against
CUPTI at 2 requests: kernel union -2.6 %, idle +1.8 us.

## Held-out step scores

The step scorer splits an MTP decode iteration into its forward passes by operation name. The `iteration_*` operations
match no forward pass, so the scorer must count them in the whole iteration only; the SGLang step scorer does so from
ai-dynamo/aisim#1103 on (an earlier scorer reports every forward pass of such an iteration as unavailable).

Scorer #1103 at `89e5d0e6`, seed 7 (held out), op data `843977fb`, the commit before these terms against the commit
that adds them:

| Point | Prefill / verify / draft / draft-extend MAPE | Iteration decode MAPE (bias) before | After |
| --- | --- | --- | --- |
| B300 TP1 c12 (447134) | 4.02 / 3.37 / 2.43 / 3.48 %, unchanged | 4.04 % (-4.01 %) | 2.82 % (+2.10 %) |
| H200 TP2/EP2 c12 (447790) | 4.04 / 2.57 / 1.51 / 3.33 %, unchanged | 4.14 % (-4.04 %) | 2.48 % (+0.70 %) |

Every forward-pass prediction is identical (295,973 and 207,185 forward rows). By batch at B300 TP1 c12 the iteration
bias moves from -3.1 to +2.9 % at 1-4 requests, -6.2 to +0.5 % at 5-8 and -13.2 to -6.0 % at 9-12 (the QSA indexer
switch past 9 requests is outside these terms).

These scores ran at the commit before the lane key, with the step timing configurations of that build, which
declared the H200 decode lane but not the ReplaySSM flags.

With the lane key the step timing configurations declare each point's serving GDN lane flags: B300 and GB300
`linear_attention_replayssm_spec: true` and `linear_attention_verify_backend: triton`, H200 TP2/EP2 c8-c16
`linear_attention_replayssm_spec: true`, H200 TP2/EP2 c1 and TP4/EP4 `linear_attention_decode_backend: flashinfer`
(every point also `linear_attention_prefill_backend: flashinfer`). Scored on them (seed 7, all 18 step points,
records aisim-data-internal `803c4c3a`), the cells whose lane matches keep their terms (iteration decode B300 TP1 c12
2.84 %, H200 TP2/EP2 c12 2.95 %), and the GDN verify ops price the served lane, so the verify scores move from the
table above (B300 TP1 c12 3.43 %, H200 TP2/EP2 c12 3.15 %).

At one request the forward passes already over-price, so the iteration now does too (same records):

| Point | Verify bias | Draft bias | Iteration decode bias |
| --- | --- | --- | --- |
| B300 TP1 c1 (447135) | +3.28 % | +5.51 % | +2.88 % |
| H200 TP4/EP4 c1 (447795) | +4.27 % | +2.59 % | +4.02 % |
| H200 TP2/EP2 c1 (447793), FlashInfer lane: no cell, no term | +3.50 % | +0.87 % | -1.77 % |

Before these terms the missing work between the forward timers cancelled that forward-pass bias (iteration -3.37 %
at B300 TP1 c1 and -1.26 % at H200 TP4/EP4 c1, scored before the lane flags were declared); with it priced, the
iteration over-prices by about the forward passes' bias, which is the overshoot the end-to-end c1 TPOT shows. H200
TP2/EP2 c1 has no measured cell on its lane, so its iteration bias is unchanged.

## Not priced

The time between two iterations' walls (span end to the next span start) is outside the FPM wall: 43-51 us of
kernels and 42-59 us of idle per iteration on the traced cells (medians over the closing buckets; the GB300 TP4/EP4
CUPTI trace, 1162 us of idle, is left out), and 61-132 us of host emission period minus wall in the FPM captures
(median per batch). AISim does not price it.
