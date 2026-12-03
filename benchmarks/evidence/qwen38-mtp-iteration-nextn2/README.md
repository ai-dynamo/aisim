<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Qwen3.8-Flash-Next MTP terms at nextn 2

Evidence for the `nextn` 2 constants in `crates/core/src/perfmodel/operators/qwen38.rs`, measured on SGLang v0.5.23
serving the AgentX workload with `nextn` 2 (3 draft tokens):

- `MTP_ITERATION_NEXTN2_US`: the GPU work an MTP decode iteration runs inside its FPM wall but outside the three
  DeviceTimer windows (sampling, GDN state commit, other eager kernels) and the GPU idle there;
- `MTP_GRAPH_NEXTN2_US`: the framework kernels and idle of one draft-extend and one draft-decode graph replay;
- `VERIFY_GRAPH_NEXTN2_US`: the same of one target-verify graph replay;
- `DRAFT_QSA_ATTENTION_NEXTN2_US`: the draft decode's QSA call apart from its projection GEMMs.

The `nextn` 3 constants and their method are in [`../qwen38-mtp-iteration/`](../qwen38-mtp-iteration/README.md) and
[`../qwen38-mtp-graph/`](../qwen38-mtp-graph/README.md).

| File | Content |
| --- | --- |
| `buckets.csv` | One row per traced (job, running requests) bucket: iterations, the mean summed kernel time of each kind, the kernel union, the median in-span idle and traced span minus windows, and the profiler-free FPM steps and wall - device median at that batch. |
| `fpm_bybs.csv` | One row per (capture, running requests) with 10 or more profiler-free decode steps: the median and mean of `wall_time` minus the timed device time. `records` says which steps: `out_of_window` (every step outside the traced windows) or `phase_a` (the point's first 300 s, before any window). |
| `graph_terms.csv` | One row per traced (job, running requests) with 5 or more kept graph passes: the draft-extend, draft-decode and verify graph terms per replay and the draft QSA per decode. |
| `recompute.py` | Derives the four tables from the CSVs and prints them, then the iteration model against every FPM row and the nsys validation of the B200 row. |
| `sources.sha256` | SHA-256 of every campaign file the CSVs were reduced from, as `<job>/<file>`. |

`python3 recompute.py` prints the rows. The unit test
`python/aisim/tests/unit/sdk/models/test_qwen38_mtp_nextn2_evidence.py` parses the Rust tables and fails when they
differ from the script's output, or when the two tables below differ from what it prints.

## Captures

Rank 0 of SGLang v0.5.23 (commit `297e54fd105e974cdf401e5b4d20253a22c16f90`), seed 42, `nextn` 2 (`--speculative-num-steps
2 --speculative-num-draft-tokens 3`), NVFP4 checkpoint, FP8 KV cache, HiCache, simulated acceptance length 2.06. The
CUPTI captures traced the graphs node by node through SGLang's torch-profiler window (`/start_profile`, CPU and GPU
activities, no stacks or shapes), the nsys capture with `--cuda-graph-trace=node`. Each point's profiler-free FPM step
records come from the same run, outside the traced windows.

| Job | System, TP / EP | Point (concurrency) | Tracer | Traced requests | Windows | Image (SHA-256) | GDN decode / verify / ReplaySSM spec, SSM dtype: verify lane | Use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3142950 | `b200_sxm` 1 / 1 | 447673 (24) | CUPTI | 1-22 | 12 | x86 `62f0fd38` | flashinfer / unset / off, bfloat16: FlashInfer | B200 row |
| 3144237 | `b200_sxm` 1 / 1 | 447673 (24) | nsys | 14-22 | 1 (200 steps) | x86 `62f0fd38` | flashinfer / unset / off, bfloat16: FlashInfer | B200 verify graph at 14-22 requests; validation |
| 2545227 | `gb300` 1 / 1 | 447619 (36) | CUPTI | 10-12 | 6 | arm64 `cc01864b` | flashinfer / triton / on, bfloat16: ReplaySSM | GB300 row at 2-12 requests |
| 2544362 | `gb300` 1 / 1 | 447621 (80) | CUPTI | 36-72 | 6 | arm64 `cc01864b` | flashinfer / triton / on, bfloat16: ReplaySSM | GB300 row at 36-72 requests |

Image digests: x86 `sglang-0523-f7876bef.sqsh` `62f0fd38e55be75b7329f1166b520ed5d150c3ebeb5a96d8cda0559fbaefd43a`,
arm64 `sglang-0523-arm64-7f132b89.sqsh` `cc01864b751bfd29873ebbfa8c9a95c09f73ad30883727e613a2a8e5246fa4a1`. The two
GB300 points differ in deployment besides the concurrency: 447621 runs an FP8 QSA indexer, the prefill delayer and up
to 72 running requests, 447619 the default indexer dtype, shortest-prefill-first scheduling and up to 12. At the same
batch their profiler-free FPM wall - device time agrees within 10.2 us at 2-12 requests (the largest gap at 7
requests). The GB300 runs held a 300 s
profiler-free phase before their first window; the B200 run did not, so its FPM reference is every step outside its
windows.

GPU time per job, from the scheduler's job record (GPU-h = wall time x GPUs held):

| Job | System, point | GPUs held | GPU-h | Note |
| --- | --- | --- | --- | --- |
| 3142950 | `b200_sxm` TP1, 447673 | 2 (1 serving, the second for host memory) | 0.898 | CUPTI |
| 3144237 | `b200_sxm` TP1, 447673 | 2 (as above) | 0.710 | nsys validation |
| 2543667 | `gb300` TP1, 447621 and 447619 | 4 | 0.480 | failed (out of memory); no data used |
| 2544362 | `gb300` TP1, 447621 | 4 | 1.513 | CUPTI |
| 2545227 | `gb300` TP1, 447619 | 4 | 1.164 | CUPTI |

## Method

Per traced decode iteration: span = the draft graph's first kernel start to the draft-extend graph's last kernel end
(the FPM `wall_time` analogue); windows = the draft graph replay, the verify stage and the draft-extend graph replay;
inside the span and outside the windows the kernels by kind (`sampling`, `commit`, `other`) and the idle (span minus
windows minus the kernel union), as for `nextn` 3.

Iteration rows (`recompute.py` `iteration`):

- B200 TP1, 1-22 requests (job 3142950): per kernel kind, over the buckets of 5 or more iterations, the per-request part
  is the median of the slopes from the smallest bucket's mean and the fixed part that mean minus its batch times the
  slope (the `nextn` 3 method). The traced span minus windows fails the 5 % FPM closure at 1-3, 6 and 7 requests,
  through its idle, so the host idle is the FPM-implied one: the FPM wall - device median minus the traced kernel union
  median, median over the buckets with 10 or more traced iterations and FPM steps, 1 request left out (the profiler
  stalls it: the FPM inside the windows lies about 500 us above the FPM outside them). 108.8 us, against 148.5 us
  traced.
- GB300 TP1, 36-72 requests (job 2544362): the same kernel method. The trace closes against the FPM, but the profiler
  adds 74-108 us per iteration to the FPM wall - device time inside its windows, most of the 127.6 us traced idle, so
  the host idle is again FPM-implied, over the buckets of 5 or more iterations with 10 or more FPM steps: 19.8 us. The
  state commit's fixed part is negative (-60.3 us).
- GB300 TP1, 2-12 requests (job 2545227): the trace holds 10-12 requests only (10 with 6 iterations). The iteration
  total is the FPM wall - device median of the point's first 300 s (`fpm_bybs.csv`, `phase_a`) at 2-12 requests, fitted
  by least squares (1 request is left out: its steps hold multi-ms stalls, mean 983 us against a median of 460 us). Less
  the FPM-implied host idle (96.7 us, over 10-12 requests), it is split among the kernel kinds by their shares of the
  traced kernel time at 11-12 requests (467 iterations), fixed and per-request parts alike.

Draft graph terms (`graph_terms`): per graph replay, the exclusive framework-kernel time plus the idle in the graph
window minus the model's own ops (12 us per draft extend and per draft decode), per batch the median over kept passes.
A flat term is the pass-weighted median over the batches; the GB300 draft-decode term at 36-72 requests rises from
70.2 to 99.8 us and is the pass-weighted least-squares line instead. The GB300 draft-extend term there (92.8-106.0
us per batch) stays flat.

Draft QSA (`draft_qsa`): the non-GEMM QSA kernels of the draft graph per decode (one decode per graph at `nextn` 2).
B200 TP1 is the pass-weighted line through 1-22 rows, GB300 TP1 at 10-12 rows the pass-weighted median, and GB300 TP1
at 36-72 rows its measured median at 36 rows (50.78 us) and, from 37 rows on, the pass-weighted line through the
batches above 36 (40-72 rows), which leaves out the 36-row point it overrides.

Verify graph (`verify_terms`): the same term of the target-verify graph, read from nsys only, since CUPTI splits that
graph's kernel and idle time differently from nsys (on GB300 TP1 at `nextn` 3 the CUPTI term is 0.719x the nsys one).
B200 TP1 reads the `nextn` 3 nsys cell (291.3 us, measured at 4 verify tokens per request; 277-291 us per batch at 3-6
requests) at 3-6 requests and the pass-weighted median of nsys job 3144237 (495.8 us; 491.0-498.5 us per batch) at 14-22.
The nsys verify window lies within -0.2..+3.0 % of the profiler-free FPM DeviceTimer median at its 6 batches with 10 or
more steps in both. GB300 TP1 has no nsys capture at `nextn` 2 and reads its `nextn` 3 cell (267.1 us) at every batch,
likely too low: its CUPTI terms are 342.4 us at 10-12 requests and 408.5 us at 36-72, against 192.0 us at `nextn` 3 and
2 requests under the same tracer. The CUPTI terms are not used (B200 271.3 us).

Pricing: inside a measured range each term reads its line. Between two ranges it is interpolated linearly between
their values at the nearer ends (GB300 at 12 and 36 requests, the B200 verify at 6 and 14). Outside every range the
iteration parts are extrapolated along the nearest line and each kernel part is held at 0 or more; the graph and draft
QSA terms are held at the nearest measured end. The prediction provenance notes each deployment's ranges, for example
`generation_verify_graph: measured at 3-6 requests at nextn 3 and 14-22 requests; interpolated between them; held
elsewhere`, and the GB300 kernel parts at 2-12 requests as apportioned from the FPM.
Every traced graph window lies within 5 % of the profiler-free FPM DeviceTimer median at every batch with 10 or more
steps in both, except one B200 draft-extend batch (2 requests, +5.6 %).

## Checks

The iteration model (the sum of the four terms) against the FPM wall - device median at every batch with 10 or more
steps, as `recompute.py` prints it (the unit test keeps this table equal to its output). The GB300 interpolation at
13-31 requests is checked against 447621's profiler-free phase, which ran at those batches:

| Capture | Measured requests | Interpolated | Extrapolated |
| --- | --- | --- | --- |
| b200_sxm TP1/EP1 447673-s42-c24 | -3.0..+5.0 % (1-22) | - | -2.8..+0.1 % (23-26) |
| gb300 TP1/EP1 447619-s42-c36 | -1.9..+1.9 % (2-12) | - | +1.8 % (1) |
| gb300 TP1/EP1 447621-s42-c80 | -2.0..+1.4 % (2-12, 55, 57-72) | -5.3..-0.5 % (13-31) | - |

The B200 row's CUPTI kernels against an nsys capture of the same point (job 3144237), a validation that does not enter
the row, as `recompute.py` prints it:

| Quantity | nsys 3144237 (14-22 requests) against CUPTI 3142950 |
| --- | --- |
| Sampling, bucket means at 14, 18, 21, 22 requests | -3.6..+0.5 % |
| State commit, bucket means at 14, 18, 21, 22 requests | -1.2..-0.8 % |
| Other, bucket means at 14, 18, 21, 22 requests | -4.1..-1.3 % |
| Kernel union, bucket means at 14, 18, 21, 22 requests | -2.4..-0.4 % |
| Draft extend graph term (us per replay) | 82.6 against 85.3 |
| Draft decode graph term (us per replay) | 57.2 against 54.7 |
| Draft QSA line at 14-22 rows | -5.1..+1.4 % |

The nsys trace closes against the FPM at all 6 of its batches with 10 or more iterations; its in-span idle lies
15.7-30.0 us below the CUPTI idle at the same batches, which is the part of the CUPTI trace that fails the closure and
that the row replaces with the FPM-implied idle.

The whole decode step, before and after the `nextn` 2 terms: every profiler-free pure-decode FPM record, priced
through the step scorer's op-level query with its per-request lengths, against its measured iteration wall time. The
before build is the same model at `nextn` 2 with no iteration or verify-graph term, the draft graphs priced from
their framework kernels, and the `nextn` 3 draft QSA cell. The table gives the signed median error and the MAPE.
The first two rows are held out: 447619 built the 2-12-request GB300 range, and 13-31 requests are interpolated:

| Records | Role | Records scored | Before | After |
| --- | --- | --- | --- | --- |
| `gb300` 447621, 2-12 requests | held out | 6,908 | -14.0 % / 14.1 % | -3.2 % / 3.6 % |
| `gb300` 447621, 13-31 requests | held out (interpolated) | 7,516 | -21.2 % / 21.1 % | -9.7 % / 9.6 % |
| `gb300` 447619, 1-12 requests | in sample | 22,968 | -12.4 % / 12.7 % | -1.8 % / 2.5 % |
| `b200_sxm` 447673, 1-25 requests | in sample | 26,864 | -13.2 % / 15.5 % | -2.7 % / 5.7 % |

At 13-31 requests the iteration terms close within -5.3..-0.5 % (the table above). The step's remaining residual
there lies in the forward past the QSA indexer's CTA switch, which `nextn` 2 reaches from 13 requests (39 query
rows). There is no held-out B200 `nextn` 2 step capture; the B200 check held out is end to end only: point 447672's
TPOT prediction over silicon moves from 0.851 to 0.939.

## Limits

- The nsys capture covers 14-22 requests only. At 1-13 requests the B200 row rests on the CUPTI per-request parts; its
  FPM residuals there are -2.5..+5.0 %.
- The GB300 kernel parts at 2-12 requests are a split of the FPM total by the kernel shares traced at 11-12 requests,
  not per-kind measurements at each batch; only their sum is checked against the FPM.
- The GB300 draft graph and draft QSA terms at 2-12 requests are measured at 10-12 and held below; between 12 and 36
  requests every GB300 term is interpolated, not measured.
- The weakest values are the verify graph terms: B200 TP1 at 1-13 requests rests on the `nextn` 3 cell and the
  interpolation to 14 requests, and GB300 TP1 reads its `nextn` 3 cell (267.1 us), likely too low (Method:
  CUPTI gives 342.4-408.5 us at `nextn` 2 against 192.0 us at `nextn` 3).
- The raw traces and per-iteration extracts are kept with the campaign evidence outside the repository
  (`sources.sha256`).
