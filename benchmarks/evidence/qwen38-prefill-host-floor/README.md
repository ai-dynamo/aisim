# Qwen3.8-Flash-Next prefill host floor

Evidence for the two constants of the Qwen3.8-Flash-Next eager-prefill host
floor in `crates/core/src/perfmodel/operators/qwen38.rs`, which prices an MTP
prefill on SGLang v0.5.23 as `step = max(G + b H, H)`:

- `PREFILL_LAUNCH_COST`: per system and TP/EP size, the launches per prefill
  forward (below and from 128 new tokens per request) and the host
  microseconds per launch. `H` = launches x microseconds per launch.
- `PREFILL_HOST_EXPOSED` (`b`): the share of `H` that stays exposed when the
  GPU time `G` of the other prefill ops is longer.

| File | Content |
| --- | --- |
| `shapes.csv` | One row per benchmark shape of every cell (85 shapes). |
| `recompute.py` | Recomputes both constants from `shapes.csv` and prints them. |
| `build_shapes_csv.py` | Writes `shapes.csv` from the source summaries below. |
| `count_request_mix.py` | Counts serving prefill forwards by request count from the AgentX seed-7 step captures. |

`python3 recompute.py` prints the launch table and `b`. The unit test
`python/aisim/tests/unit/sdk/models/test_qwen38_prefill_host_floor_evidence.py`
parses both constants from the Rust source and fails when they differ from
the script's output.

## Sources

All measurements come from Hugging Face dataset `ai-dynamo/aisim-data-internal`:

| Cells | Revision | File | Jobs |
| --- | --- | --- | --- |
| B200, B300, GB300, 32-512 tokens | `f50d7ab17f622aa55b7e1df830ca64f2d03c70f8` | `evidence/data/host/Qwen3.8-Flash-Next/launchcost-summary.json` | B200 TP1 3113698, TP2 3117086; B300 TP1 1766473, TP4/EP4 1766474; GB300 TP1 2501126, TP4/EP4 2501128 |
| B200, B300, GB300, 2048-4096 tokens | `f50d7ab17f622aa55b7e1df830ca64f2d03c70f8` | `evidence/data/host/Qwen3.8-Flash-Next/gpubound-summary.json` | B200 TP1 3117534, TP2 3117535; B300 TP1 1772104, TP4/EP4 1772105; GB300 TP1 2505988, TP4/EP4 2505991 |
| H200 TP2/EP2, 32-512 tokens | `684c7121e2e468b30a88f3d38b259673b0d95a2a` | `evidence/data/host/Qwen3.8-Flash-Next/h200_sxm/sglang/0.5.23/tp2/summary.json` | 6712269 |
| H200 TP4/EP4, 32-512 tokens | `684c7121e2e468b30a88f3d38b259673b0d95a2a` | `evidence/data/host/Qwen3.8-Flash-Next/h200_sxm/sglang/0.5.23/tp4/summary.json` | 6712278 |

The two Blackwell summaries are byte-identical at both revisions. Each row of
`shapes.csv` names its source revision, file (with the cell key for the
Blackwell summaries) and job. Node and host fields are not copied.

### Serving request mix

The request-count mix of serving prefills comes from the AgentX seed-7 FPM
step captures (profiling window, DP rank 0) of the 18 Qwen3.8-Flash-Next
SGLang v0.5.23 points the SGLang step scorer (PR #1077) scores, in Hugging
Face dataset `ai-dynamo/aisim-data`:

| Revision | Points |
| --- | --- |
| `2315f83569123b038bdefae5450ddc977c74d822` | 447675, 447676, 447134, 447136, 447140, 447141, 447622, 447618, 447793, 447794, 447792, 447795, 447796 |
| `d3cb6256c506d660621df2f6eaebf90164c9d2a8` | 447790, 447791 |
| `2b50e8844f77f88fa94636822d01f76a54909804` | 447135, 447137, 447623 (recaptured `-v0523` configurations) |

`count_request_mix.py` lists each point's configuration path. To reproduce,
with `huggingface_hub` installed and read access to the dataset:

```bash
python3 count_request_mix.py --fetch DATA_DIR
python3 count_request_mix.py --fetch --with-c1-captures DATA_DIR
```

| Population | Prefill forwards | 1 request | 2 | 3 | 4 or more |
| --- | --- | --- | --- | --- | --- |
| The 18 points' own captures | 12,308 | 91.9 % | 7.0 % | 0.8 % | 0.2 % |
| Plus the two concurrency-1 captures (`--with-c1-captures`) | 12,772 | 92.2 % | 6.8 % | 0.8 % | 0.2 % |
| Scored prefill pairs of the scorer at aisim `52f362128` | 12,768 | 92.2 % | 6.8 % | 0.8 % | 0.2 % |

The scorer reads every concurrency stored under a point's configuration.
The B200 TP1 (447675) and GB300 TP1 (447622) configurations also hold a
concurrency-1 capture (230 and 234 prefill forwards), which the second row
adds. The scorer then drops 4 single-request forwards of 447796, giving its
12,768. Every prefill forward in these captures is prefill-only (no decode
requests). All three give 92 % single-request to the nearest percent.

## Measurement

| Setting | Blackwell cells | H200 cells |
| --- | --- | --- |
| Framework | SGLang v0.5.23 release image (commit `297e54fd`), MTP `NEXTN` with 3 steps and 4 draft tokens as in serving, simulated acceptance length 2.32 | SGLang v0.5.23 release image (commit `297e54fd`), MTP `NEXTN` with 3 steps and 4 draft tokens, simulated acceptance length 2.32 |
| Checkpoint | `RadixArk/Qwen3.8-Flash-Next-NVFP4` (B200), `nvidia/Qwen3.8-Flash-Next-NVFP4` (B300, GB300) | Serving point 447790 (TP2) and 447796 (TP4) |
| Server settings | Each cell's launch-cost and GPU-bound runs use the same server arguments and environment, except B200 TP1: launch-cost run 3113698 sets `SGLANG_ENABLE_FLASHINFER_GEMM=true` and GPU-bound run 3117534 does not. Nothing in the SGLang v0.5.23 package reads that variable (`git grep` at `297e54fd`: no hit under `python/` or `sgl-kernel/`, only two documentation recipe snippets), so the two runs are comparable; their launch counts agree (1695 per forward at 128 tokens or more). `b`'s four B200 shapes take `W - G` from run 3117534 and the microseconds per launch from run 3113698. | One run per cell |
| Workload | Random token ids, unique per request (no prefix hit), `max_new_tokens` 1, one batched request of B requests per round, idle server between rounds | Random token ids, unique per request, `max_new_tokens` 1, one batched request per wave, radix cache disabled |
| Shapes | 32, 128, 512 new tokens x 1, 2, 4 requests (GB300 TP1 up to 2, TP4 1 only: `max-running-requests`); GPU-bound set 2048, 4096 x 1, 2 | 32, 128, 512 x 1, 2, 4 |
| Warmup and timing | 3 global warm rounds, then per shape a prefix-cache flush, 10 discarded rounds and 60 timed forwards | 10 discarded and 80 timed waves per shape |
| Wall `W` | FPM wall of the forward, from a run without nsys: the FPM `extend` category, one device timer that covers the target extend and the draft prefill | The same FPM `extend` wall, target extend and draft prefill, from a run without nsys |
| Launches | CUDA launch API calls on the rank-0 scheduler thread inside `scheduler.run_batch` (nsys; constant within a shape) | CUDA launch API calls inside the target `step[EXTEND]` span on rank 0 (nsys) |
| GPU busy `G` | nsys union of kernel intervals on rank 0 (`gpu_busy_ms`); without collective kernels in `gpu_busy_excl_collectives_ms` | nsys GPU busy of all kernels on rank 0; the without-NCCL value is identical |
| Host-bound flag | At least half of the shape's nsys forwards have GPU busy under 50 % of the `run_batch` time | At least half of the shape's nsys forwards have GPU busy under 50 % of the median FPM wall |
| Rank | FPM record of DP rank 0; nsys capture on rank 0 | FPM record of DP rank 0; nsys capture on rank 0 |

`us_per_launch` = median `W` / launches. `host_bound_fraction` is the share
of the shape's nsys forwards that meet the 50 % condition; `host_bound` is
`yes` when it is at least 0.5.

## Rules

1. **Host microseconds per launch.** Per cell, the median `us_per_launch`
   over its single-request (`requests` = 1) launch-cost shapes flagged
   host-bound, rounded to 0.1 us. Single-request shapes are used because
   serving prefills are 92 % single-request. A cell with no single-request
   host-bound shape takes the median over all its launch-cost shapes.
2. **Launches.** The single-request counts: the 32-token shape below 128 new
   tokens, the 128- and 512-token shapes (which agree) from 128.
3. **Exposed share `b`.** `(W - G) / H` on the 12 GPU-bound TP1 shapes
   (2048 and 4096 new tokens x 1 and 2 requests on B200, B300 and GB300),
   with `H` = the shape's measured launches x the cell's rounded
   microseconds per launch from rule 1; `b` is their mean, rounded to 0.001.
   TP>1 GPU-bound shapes are listed but not used: rank 0's GPU spins in
   collectives while it waits for the other ranks, so `G` is not its compute
   (GB300 TP4/EP4: `G` 87.8 ms against `W` 69.3 ms).

## Result

| System | TP / EP | Launches (< 128 / >= 128) | Old us per launch | New us per launch | Rule | Shapes used |
| --- | --- | --- | --- | --- | --- | --- |
| `b200_sxm` | 1 / 1 | 1511 / 1695 | 20.7 | 20.4 (20.428) | single-request host-bound | 32x1, 128x1, 512x1 |
| `b200_sxm` | 2 / 1 | 1632 / 1816 | 22.7 | 25.0 (25.037) | single-request host-bound | 32x1, 128x1 |
| `b300_sxm` | 1 / 1 | 1575 / 1759 | 23.9 | 23.8 (23.817) | single-request host-bound | 32x1, 128x1, 512x1 |
| `b300_sxm` | 4 / 4 | 1660 / 1844 | 26.7 | 26.7 (26.716) | all shapes: no shape is host-bound | all 9 |
| `gb300` | 1 / 1 | 1539 / 1723 | 34.5 | 34.5 (34.479) | single-request host-bound | 32x1, 128x1, 512x1 |
| `gb300` | 4 / 4 | 1663 / 1847 | 37.3 | 37.3 (37.268) | single-request host-bound | 32x1, 128x1, 512x1 |
| `h200_sxm` | 2 / 2 | 1469 / 1469 | 25.75 | 25.9 (25.945) | single-request host-bound, upper bound | 128x1 |
| `h200_sxm` | 4 / 4 | 1469 / 1469 | 28.6 | 28.5 (28.535) | single-request host-bound, upper bound | 128x1 |

`b` = 0.182 (mean 0.1824 of the 12 shapes; per-system medians B200 0.174,
B300 0.185, GB300 0.177). With the old table the same rule gives 0.1813, the
0.181 it replaces.

How the old values reproduce from the same data:

- Blackwell: the median over all host-bound shapes of any request count
  (B200 TP1 20.715, TP2 22.652, B300 TP1 23.883, GB300 TP1 34.501, TP4
  37.268), and B300 TP4/EP4's all-shape median 26.716.
- H200: no stated rule. The values reproduce as the median over the
  single-request shapes whose GPU busy stays below the wall: TP2 32x1 and
  128x1 (25.545 and 25.945, median 25.745, written as 25.75), TP4 128x1 and
  512x1 (28.535 and 28.573, median 28.554, written as 28.6).

## Caveats

- H200 rests on one shape per cell, 128 tokens x 1 request, which meets the
  host-bound flag narrowly (60.7 % of forwards at TP2, 52.2 % at TP4) with
  the GPU busy for 0.49 of the wall, so both values are upper bounds. Its
  three single-request shapes span 25.5-25.9 us (TP2) and 28.5-28.6 us
  (TP4), so the choice of shape moves the value by under 2 %.
- The SGLang v0.5.23 FPM `extend` category sums one device timer over the
  target extend and the draft prefill, so `W` covers both on every system
  (the H200 `notes.md` in the dataset says target extend only; that is
  superseded). The H200 launch count covers the target extend only (the
  draft prefill adds about 180 launches); the Blackwell count covers both.
  The H200 microseconds per launch is therefore the wall per target-extend
  launch, not comparable with the Blackwell values. This is neutral for `H`:
  `H` = launches x microseconds per launch equals `W` at the measured shape.
- The host-bound flag differs by platform. Blackwell uses the summary's
  `host_bound` boolean (GPU busy under 50 % of the nsys `run_batch` time in
  at least half of the forwards); H200 uses `host_bound.fraction_kept` of
  at least 0.5 (GPU busy under 50 % of the median FPM wall). The Blackwell
  summaries hold no per-forward fraction against the FPM wall; applying the
  H200 condition to the shape medians instead (GPU busy / `W` under 0.5)
  drops the 512-token shape of B200 TP1 and B300 TP1, which moves B200 TP1
  from 20.4 to 20.5 and B300 TP1 from 23.8 to 24.3 (`b` 0.181). B200 TP2
  stays 25.0 with collective kernels left out of the busy time and moves to
  25.7 with them in (its 128-token shape is at 0.49 and 0.50 of `W`); the
  other cells do not change.
- On TP>1 cells the rank-0 GPU busy includes collective kernels that wait
  for the other ranks. B200 TP2's 512-token single-request shape is not
  host-bound: 28 % of its forwards meet the condition. Its kernel union is
  30.7 ms (0.79 of `W`), of which collective kernels take 10.5 ms; subtracting
  them leaves 0.52 of `W`, but most of the collective time overlaps other
  kernels, and the union of the non-collective kernels alone is 29.5 ms
  (0.76 of `W`).
- B200 TP2 rests on two shapes. Its three single-request shapes against the
  new floor (25.0 us per launch), idle server:

  | New tokens | `W` median (p10 to p90), ms | Launches | Floor `H`, ms | `(H - W) / W` | Host-bound |
  | --- | --- | --- | --- | --- | --- |
  | 32 | 41.99 (35.94 to 46.28), bimodal | 1632 | 40.80 | -2.8 % | yes |
  | 128 | 44.21 (38.24 to 50.43) | 1816 | 45.40 | +2.7 % | yes |
  | 512 | 38.94 (38.65 to 39.41) | 1816 | 45.40 | +16.6 % | no |

  The model prices the 512-token forward at no less than `H`, 16.6 % above
  the idle-server wall. In serving the floor still under-prices: the
  seed-7 B200 TP2 prefill bias (predicted against measured, point 447676,
  computed offline from the scorer's step pairs, not by the scripts here)
  is, at 22.7 / 25.0 / 24.3 us per launch:

  | Prefill tokens | Forwards | 22.7 us | 25.0 us | 24.3 us |
  | --- | --- | --- | --- | --- |
  | < 128 | 9 | -22.6 % | -14.7 % | -17.1 % |
  | 128 to 1k | 176 | -9.4 % | -2.0 % | -4.2 % |
  | >= 1k | 505 | -3.4 % | -1.7 % | -2.0 % |

  22.7 is the old value and 24.3 the median of all three single-request
  shapes. The remaining under-pricing at 25.0 is the known serving host
  residual of small prefills. B200 TP2 keeps 25.0, the approved rule:
  admitting the 512-token shape would need another host-bound flag for TP>1
  cells, which changes the rule for every TP>1 cell to fix one shape.
- `b` uses each shape's measured launches. With the table's launch count
  for 128 tokens or more, as the model prices it, the mean is 0.1834.
- All shapes ran on an idle server with one batched request per round;
  serving overlaps other host work.
