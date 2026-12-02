# Qwen3.8-Flash-Next MTP and target-verify graph terms: derivation (2026-12-02)

This is the evidence behind the nsys-measured per-SKU op constants of `crates/core/src/perfmodel/operators/qwen38.rs`:
`MTP_GRAPH_US` (draft extend and draft decode graphs), `VERIFY_GRAPH_US` (target-verify graph) and
`DRAFT_QSA_ATTENTION_US` (the draft decode's QSA call apart from its projection GEMMs). It covers SGLang v0.5.23 with
MTP (NEXTN, 3 steps, 4 draft tokens) serving the AgentX workload at seed 42.

## Captures

| System | TP/EP | Slurm jobs (nsys) | Batches captured |
| --- | --- | --- | --- |
| `b200_sxm` | TP1 | 3100201, 3102470 | 3-9 |
| `b200_sxm` | TP2/EP1 | 3119225 | 2-4 |
| `gb300` | TP1 | 2484192 (quiesced start) | 2 |
| `b300_sxm` | TP1 | 1744000, 1746959 | 9-12 |
| `b300_sxm` | TP4/EP4 | 1744001, 1744469 | 1-2 |
| `h200_sxm` | TP2/EP2 | 6671089, 6676519 | 7-14 |
| `h200_sxm` | TP4/EP4 | 6727601 | 7-10 |

Each capture traces CUDA graph nodes (`--cuda-graph-trace=node`) and the scheduler's NVTX step ranges. The raw CSV exports
(5-8 MB gzip per capture) are kept with the campaign evidence, not here; the per-batch medians derived from them are.
GB300 TP4/EP4 has no nsys capture: SGLang under nsys hangs at the capture-range start on that system. Its draft extend,
draft decode and draft QSA cells come from an nsys-free CUPTI capture (job 2514194) calibrated on GB300 TP1; see
[`cupti/`](cupti/README.md). Its verify cell stays the GB300 TP1 value.

## Method

- `d1/`: the pass reader (`nsys_steps.py`), the kernel-to-family classifier (`d1_families.py`) and the per-family
  analysis (`d1_analyze.py`). Families: gemm, moe, linear_attention, mhc, qwen38 (QSA and PLE), comm, other (framework
  kernels no module family covers) and host_gap. Exclusive time gives each instant to one kernel (critical stream
  first); idle is the rest of the graph window, so the parts are disjoint. Kernels between a MoE block's first and last
  MoE kernel belong to moe, whose collector row times them. These tools first served the Qwen3.8 step D1 records
  (aisim-data-internal `639a3075`); `d1_families.py` here adds H200's draft-graph mHC mix kernel and QSA kernels and
  the MoE-block rule above.
- `mtp_constants.py` and `verify_constants.py`: per graph pass, the exclusive time of each sub-family and the idle time,
  as medians per batch (`mtp/`, `verify/`). Passes whose window exceeds 1.5x their batch's median are left out.
- `rollup.py`: each constant is the pass-weighted median over the cell's batches of (other + idle), minus the model's
  own ops of family `other` in that forward. Those are 12 us per draft extend and 24 us per draft decode graph
  (embedding, two pre-fusion norms and the shared merge at 3 us each, two decodes per graph at nextn 3), and per verify
  the estimator's verify `other` ops: B200 TP1 148.9, B200 TP2 149.0, GB300 TP1 148.2, B300 TP1 154.1, B300 TP4 147.7,
  H200 TP2 and TP4 156.3 us. B300 TP4/EP4 uses its batch-1 MTP passes (rank skew under nsys inflates the rest); every
  other cell uses all its batches. The verify constant also leaves out the idle between adjacent mHC kernels (see
  [mHC same-block idle](#mhc-same-block-idle)), per pass before the median. `rollup.txt` reproduces every constant in
  `qwen38.rs`: the MTP terms in the `term us` column, the verify terms in the last column.

## Idle inside module blocks

The collector times module rows (MoE, the Qwen3.8 QSA and mHC modules) as CUDA-graph replays with CUDA events, so a row
holds the gaps between that module's own kernels. The graph terms count all idle in the window, so idle inside a
module block can be counted twice. `graph_idle_split.py` splits each window's idle by the families of the kernels
around each gap (`idle/`); `rollup.txt` sums the gaps between two kernels of the same MoE, mHC or QSA family, an upper
bound on that overlap (two adjacent mHC kernels may belong to different sites):

| Graph | B200 TP1 | B200 TP2 | GB300 TP1 | B300 TP1 | B300 TP4 | H200 TP2 | H200 TP4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Draft extend, us | 1.8 | 2.5 | 2.3 | 6.9 | 3.3 | 13.7 | 14.1 |
| Draft decode graph, us | 3.6 | 3.7 | 3.2 | 3.3 | 2.1 | 15.1 | 12.7 |
| Verify, us | 61.7 | 61.8 | 54.9 | 135.2 | 62.5 | 510.0 | 541.5 |
| Verify term with all idle, us | 291.3 | 290.3 | 267.1 | 453.8 | 258.9 | 926.9 | 1008.2 |
| Verify term without mHC same-block idle (`qwen38.rs`), us | 253.7 | 251.8 | 235.8 | 318.6 | 221.4 | 624.6 | 705.8 |

In the MTP graphs the bound is 2-15 us per replay. In the verify graph it is 20-30 % of the Blackwell term and 55 % of
the H200 term, mostly mHC (H200 300-365 us per verify) and MoE (H200 155-190 us). Gaps between GDN kernels
(conv1d, recurrence, gated RMSNorm) are between separately timed ops and are not part of the bound.

## mHC same-block idle

Whether a module row repeats that idle was checked on the collector's own rows (H200, Slurm job 6745023, SGLang
v0.5.23): `mhc-rows/rowgap.py` reads each collector graph replay under nsys and gives, per module call, the kernel sum K;
R is the plain row timed without nsys. Result table: `mhc-rows/collector-row-gaps-result.md`.

| Module | R plain, us | K nsys, us | R - K, us | Serving same-block gaps (H200 TP2 verify) | Repeated |
| --- | --- | --- | --- | --- | --- |
| MoE fp8_block zipf, 32 tokens, EP2 (15 kernels) | 148.5 | 149.6 | -1.1 | about 3.5 us per layer | no: no internal idle, kernels overlap (PDL) |
| mHC mix (6 kernels) | 15.9 | 13.8 | 2.1 | | |
| mHC combine (2 kernels) | 5.3 | 3.9 | 1.4 | | |
| mHC per site (mix + combine) | | | 3.5 | about 3.7 us per site | yes |
| QSA verify, batch 8 (17 kernels, two streams) | 208.0 | 223.5 | < 0 | about 3.9 us per layer | not informative: the streams overlap |

Only the mHC family is removed: the verify constants leave out `idle_same:mhc>mhc` per pass (`idle/`), giving the last
column of `rollup.txt`. Per batch the B200 TP1 term is then 247-274 us at batches 3-9, which removes the former step at
batches 7-9 (407-430 us with all idle). The Blackwell cells rest on the H200 row premise (R - K of about 3.5 us per
site); the Blackwell mHC rows were not measured that way.

**Tracer check.** The terms stay on nsys. A B200 TP1 CUPTI recapture (job 3122874) against the nsys capture (job
3100201), per-family exclusive medians per batch by `tracer/tracer_bs.py` (`tracer/cupti_bs.json`,
`tracer/nsys3100201_bs.json`): at verify batches 2 and 3 the two tracers split kernel and idle time differently, CUPTI
reporting 95-97 us less idle per verify (94-96 against 191 us) and correspondingly more kernel time, mostly mHC, while
the windows agree within 0.9-1.2 %. A term built on one tracer's idle cannot be mixed with the other's.

## Seed-7 effect of the verify term (held out)

`term_whatif.py` reprices the bundle's seed-7 verify steps without the term and with the term minus the bound above
(`term_whatif.txt`; MAPE % with signed bias):

| Cell | With the term | Without | Term minus inside-block idle |
| --- | --- | --- | --- |
| B200 TP1 | 6.3 (+6.2) | 2.4 (+1.6) | 5.4 (+5.2) |
| B200 TP2 | 8.8 (+8.8) | 4.0 (+3.8) | 7.8 (+7.7) |
| B300 TP1 | 6.0 (+4.2) | 3.1 (-2.3) | 4.3 (+2.3) |
| B300 TP4 | 3.4 (+2.2) | 3.3 (-3.0) | 2.4 (+0.9) |
| GB300 TP1 | 4.0 (+3.8) | 1.4 (-0.3) | 3.2 (+2.9) |
| GB300 TP4 | 3.9 (+3.8) | 2.0 (-1.9) | 2.8 (+2.6) |
| H200 TP2 | 3.9 (+3.1) | 5.6 (-5.5) | 2.3 (-1.6) |
| H200 TP4 | 5.9 (+5.9) | 6.1 (-6.1) | 1.1 (-0.6) |

The term was added because the verify graph's framework kernels and idle are real and unpriced elsewhere: without it
H200 is 5.5-6.1 % under. Blackwell verify was over-priced with it mainly because the GDN `in_proj_ba` projection was
priced as its own GEMM (153-214 us per verify) while SGLang fuses it into `in_proj_qkvz`: nsys of every captured cell
shows 36 `in_proj` + 36 `out_proj` + 1 logits GEMM per verify pass and no `in_proj_ba` kernel
([`gdn-in-proj-fusion/`](gdn-in-proj-fusion/README.md)). That is resolved: the two projections are now priced as one
fused BF16 GEMM up to 1024 tokens. The table above predates that change and the removal of the mHC same-block idle
from the verify constants; `term_whatif.py` keeps the previous term values.

## Files

| File | Content |
| --- | --- |
| `d1/nsys_steps.py`, `d1/d1_families.py`, `d1/d1_analyze.py` | Pass reader, family classifier, per-family analysis |
| `mtp_constants.py`, `mtp/<point>.{json,txt}` | MTP graph sub-families and idle per batch |
| `verify_constants.py`, `verify/<point>.{json,txt}` | Target-verify graph sub-families and idle per batch |
| `rollup.py`, `rollup.txt` | Constants, the inside-block idle bound and the verify term without mHC same-block idle per cell |
| `mhc-rows/rowgap.py`, `mhc-rows/collector-row-gaps-result.md` | Collector-row kernel sum against the plain row, H200 |
| `tracer/tracer_bs.py`, `tracer/cupti_bs.json`, `tracer/nsys3100201_bs.json` | B200 TP1 CUPTI against nsys per batch |
| `graph_idle_split.py`, `idle/<point>.{json,txt}` | Idle split by neighbouring kernel families, largest gap kinds per batch |
| `term_whatif.py`, `term_whatif.txt` | Seed-7 verify with and without the term |
| `cupti/` | GB300 TP4/EP4 draft cells from an nsys-free CUPTI capture, with the GB300 TP1 calibration |
| `gdn-in-proj-fusion/` | nsys GEMM kernel counts per verify pass and the fused `in_proj` what-if |

Point IDs: 447675 B200 TP1, 447676 B200 TP2/EP1, 447622 GB300 TP1, 447134 B300 TP1, 447141 B300 TP4/EP4, 447790 H200
TP2/EP2, 447796 H200 TP4/EP4.
