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

The request-count mix of serving prefills comes from the step pairs of the
SGLang step scorer (PR #1077) on AgentX seed 7 at aisim `52f362128`: of
12,768 prefill forwards, 92.2 % carry 1 request, 6.8 % 2, 0.8 % 3 and
0.2 % 4.

## Measurement

| Setting | Blackwell cells | H200 cells |
| --- | --- | --- |
| Framework | SGLang v0.5.23 release image (commit `297e54fd`), MTP `NEXTN` with 3 steps and 4 draft tokens as in serving, simulated acceptance length 2.32 | Same |
| Checkpoint | `RadixArk/Qwen3.8-Flash-Next-NVFP4` (B200), `nvidia/Qwen3.8-Flash-Next-NVFP4` (B300, GB300) | Serving point 447790 (TP2) and 447796 (TP4) |
| Workload | Random token ids, unique per request (no prefix hit), `max_new_tokens` 1, one batched request of B requests per round, idle server between rounds | Same, radix cache disabled |
| Shapes | 32, 128, 512 new tokens x 1, 2, 4 requests (GB300 TP1 up to 2, TP4 1 only: `max-running-requests`); GPU-bound set 2048, 4096 x 1, 2 | 32, 128, 512 x 1, 2, 4 |
| Warmup and timing | 3 global warm rounds, then per shape a prefix-cache flush, 10 discarded rounds and 60 timed forwards | 10 discarded and 80 timed waves per shape |
| Wall `W` | FPM wall of the forward: CUDA-event interval of the target extend plus the draft extend (`scheduler.run_batch`), from a run without nsys | FPM wall of the target extend only (the SGLang v0.5.23 FPM prefill record carries no draft extend), from a run without nsys |
| Launches | CUDA launch API calls on the rank-0 scheduler thread inside `scheduler.run_batch` (nsys; constant within a shape) | CUDA launch API calls inside the target `step[EXTEND]` span on rank 0 (nsys) |
| GPU busy `G` | nsys union of kernel intervals on rank 0 (`gpu_busy_ms`); without collective kernels in `gpu_busy_excl_collectives_ms` | nsys GPU busy of all kernels on rank 0; the without-NCCL value is identical |
| Host-bound flag | At least half of the shape's nsys forwards have GPU busy under 50 % of the `run_batch` time | At least half of the shape's nsys forwards have GPU busy under 50 % of the median FPM wall |
| Rank | FPM record of DP rank 0; nsys capture on rank 0 | Same |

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
- H200 launches and wall cover the target extend only; the Blackwell ones
  also cover the draft extend (about 180 more launches per forward).
- The host-bound flag compares GPU busy with the nsys `run_batch` time on
  Blackwell and with the median FPM wall on H200. On TP>1 cells the rank-0
  GPU busy includes collective kernels that wait for the other ranks.
- B200 TP2's 32-token single-request shape is bimodal (wall p10 to p90 35.9
  to 46.3 ms); its two shapes, 25.7 and 24.3 us, put the walls 2.9 % above
  and 2.6 % below the new floor.
- `b` uses each shape's measured launches. With the table's launch count
  for 128 tokens or more, as the model prices it, the mean is 0.1834.
- All shapes ran on an idle server with one batched request per round;
  serving overlaps other host work.
