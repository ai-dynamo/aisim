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
| `buckets.csv` | One row per traced (cell, running requests) bucket: iterations, the mean summed kernel time of each kind, the kernel union, the median idle, the median traced wall minus windows, and the time between iterations. |
| `fpm_bybs.csv` | One row per (cell, profiler-free FPM capture, running requests) with 50 or more decode steps: the median and mean of `wall_time` minus the timed device time, and the median host emission period minus the wall. |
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
| `h200_sxm` | 2 / 2 | 6671089, 6676519 | nsys | 7-14 | 447790 s42 c12, 447794 s42 c8, 447792 s42 c16, 447793 s42 c1 |
| `h200_sxm` | 4 / 4 | 6727601 | nsys | 7-10 | 447796 s42 c8, 447795 s42 c1 |

The FPM step captures run without a profiler on the same deployments. Their first row per cell is the trace's own
point and seed (the GB300 TP4/EP4 seed-42 capture ran with a recipe environment flag; its flag-free recapture is seed 7).
The raw trace exports and the per-iteration extracts are kept with the campaign evidence, not here.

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
- the in-span idle is the median of the bucket medians over the buckets whose traced span minus windows lies within
  5 % of the FPM median at the same batch. Medians: a few traced iterations hold multi-ms host stalls (B300 TP1 at 12
  requests: mean idle 345 us, median 108 us) that the FPM does not show at that rate (FPM mean minus median 7-30 us);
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

The model (sum of the four terms) against the FPM median at every batch with 50 or more steps (`recompute.py` prints
each; `*` marks extrapolated batches):

| Cell | Inside the measured requests | Extrapolated |
| --- | --- | --- |
| B200 TP1 | -2.5..+3.2 % | -1.1..-0.1 % (1-2) |
| B200 TP2/EP1 | +0.4..+2.1 % | +0.3..+4.3 % (1, 5-8) |
| B300 TP1 | -2.3..+1.3 % | -6.0..+3.7 % (1-8, 13-24) |
| B300 TP4/EP4 | +0.9..+2.8 % | +2.9 % (3) |
| GB300 TP1 | +4.8..+5.0 % | +0.5..+9.7 % (1, 3-6) |
| GB300 TP4/EP4 | -0.8..-0.4 % (idle from the FPM) | - |
| H200 TP2/EP2 | -1.2..+10.9 % | -2.5..+18.8 % (1-6, 15-20) |
| H200 TP4/EP4 | -0.3..+2.9 % | -5.8..+9.1 % (1-6) |

H200 TP2/EP2 below 7 requests is the outlier: its FPM rises by about 41 us per request at 1-6 requests and steps up by
about 100 us between 6 and 7, so the 7-14 request line prices +10..+19 % above it at 2-6 requests.

B300 TP1 is measured at 9-12 requests (nsys) and extrapolated elsewhere. A CUPTI capture of B300 TP1 c24 (point 447136,
job 1789062, 18 windows, 1,382 decode iterations at 2-29 requests) was run to validate it over 1-24 requests against
rules fixed before the run. It agrees with the nsys row at 9 and 12 requests (kernels +3.2/+3.3 %, idle -2/-4 us) and
its idle is flat (bucket medians 96-106 us), but its kernels plus idle lie +5.0..+8.6 % above the profiler-free FPM at
3-7 requests (all kernel time), which fails the 5 % closure rule, so it does not replace the row. It also shows a
known non-linearity the per-request part averages over: sampling steps up by about 95 us between 14 and 15 requests
and again between 16 and 17 (bucket means 632 -> 726 and 733 -> 826 us).

Tracer cross-checks on the same deployments: B200 TP1 CUPTI (job 3122874) against nsys at 3 requests: sampling +3.2 %,
commit +1.7 %, other +8 us, kernel union +4.0 %, idle +0.3 us; GB300 TP1 nsys (job 2484192, quiesced start) against
CUPTI at 2 requests: kernel union -2.6 %, idle +1.8 us.

## Not priced

The time between two iterations' walls (span end to the next span start) is outside the FPM wall: 43-51 us of
kernels and 42-59 us of idle per iteration on the traced cells (medians over the closing buckets; the GB300 TP4/EP4
CUPTI trace, 1162 us of idle, is left out), and 61-132 us of host emission period minus wall in the FPM captures
(median per batch). AISim does not price it.
