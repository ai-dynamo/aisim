# GB300 MTP-graph capture without nsys: spec and pass rules (approved 2026-12-02)

The spec behind `kineto_run_point.sh`, `calibrate.py` and the two `RESULT.md` files of this directory. It was committed
to the campaign workspace before the first run (2026-12-02 05:19 UTC; job 2513385 started at 05:25 UTC), and its
amendment after the GB300 TP1 calibration and before the GB300 TP4/EP4 run (05:55 UTC; job 2514194 started at 05:56
UTC). Copied here with workspace references replaced by paths in this directory; the rules are unchanged.

## Why

GB300 TP4/EP4 has no measured MTP-graph or verify-graph cells: SGLang v0.5.23 under nsys hangs at the capture-range
start on GB300 (arm64): 2 of 2 attempts in job 2507754 and 5 of 6 earlier nsys attempts, with or without a quiesced
start. Its cells are derived (GB300 TP1 plus the B300 TP>1 step, labelled unmeasured), and after the verify bundle
GB300 TP4 draft_extend still fails on seed 7 (7.3 %, bias -7.3).

## Method: SGLang's torch-profiler window (CUPTI through Kineto), no nsys

- Server: the same point launch as the nsys captures (point 447623, GB300 TP4/EP4 c3, seed 42, v0.5.23 digest-bound
  image, no recipe env, AgentX tier 1200 s), started **without** `nsys profile`.
- Window: `POST /start_profile {"num_steps": 120, "activities": ["CPU", "GPU"], "profile_by_stage": false}` 300 s into
  the profiling phase (non-quiesced, steady state), the same request the nsys harness sends except for
  `CUDA_PROFILER`. SGLang then runs `torch.profiler` in-process for 120 scheduler iterations and writes a Chrome/Kineto
  trace per rank.
- Step boundaries: SGLang's `profile_range` step markers (`step[VERIFY bs=]`, `draft`, `draft_extend`,
  `step[EXTEND ...]`) are recorded by torch.profiler as user annotations; the nsys harness had to turn them into NVTX
  ranges, here they come for free.
- Kernels inside CUDA-graph replays: Kineto/CUPTI records each graph node's kernel activity (correlated to the
  `cudaGraphLaunch`), so draft, draft-extend and verify graph kernels and their gaps are visible per replay.

## Why it avoids the hang

The hang is in the SGLang scheduler at the nsys capture-range transition: `cudaProfilerStart` handing control to the
nsys injection (main thread spinning in user mode, GPU idle, `/health` and `/start_profile` time out; the CUDA trace
stays empty). The torch-profiler window never calls `cudaProfilerStart` and loads no nsys injection library: CUPTI is
enabled in-process by Kineto. Whether Kineto's CUPTI start hangs on GB300 is not known; the first job tests exactly that
on a cell where the nsys answer is known (GB300 TP1).

## Steps and GPU cost

1. **Calibration, GB300 TP1 c8 (point 447622)**: same window. GB300 holds the whole 4-GPU node: about 25 min
   (checkpoint load ~4 min, 300 s delay, window, shutdown) = **~1.7 GPU-h**.
2. **GB300 TP4/EP4 c3 (point 447623)**, only if step 1 passes: **~1.7 GPU-h**.
3. Retries: at most 1 per cell; a hang (window not finished within 120 s, or an empty kernel trace) counts as a
   failure. Cap **~5 GPU-h** total. Two hangs on either cell -> stop, keep the derived GB300 TP4 cells, label unchanged.

Tooling (CPU, before the jobs): a small converter from the Kineto trace (kernels: name, ts, dur, stream, correlation;
annotations: step markers) to the row format the D1 tools read (`nsys_steps`, `d1_families`, `mtp_constants`,
`verify_constants`), plus a unit check on a recorded trace (`kineto_to_d1.py`).

## Pass rules (fixed before the runs)

1. **No hang**: each capture finishes its 120-iteration window and the trace has graph-node kernels for draft,
   draft-extend and verify replays.
2. **Method calibration on GB300 TP1** (against the nsys-derived values of capture 2484192, same derivation scripts):
   draft-extend graph term within +-10 % of 63.8 us, draft-decode graph term within +-10 % of 72.9 us, verify graph
   term within +-10 % of 267.1 us, draft QSA attention within +-10 % of 16.47 us per decode. CUPTI and nsys node tracing
   perturb graph gaps differently; if the graph terms miss but kernel times agree within +-5 %, stop and report (the
   idle part would not be comparable across methods).
3. **GB300 TP4 values** replace the derived cells only if rules 1 and 2 pass; label them "nsys-free CUPTI capture" in
   the code comment and the evidence.

## Output

Per-cell constants (draft extend, draft decode, verify graph terms; draft QSA attention) with batch ranges, the
calibration table (CUPTI vs nsys on GB300 TP1), the raw traces' location and the jobs' GPU time.

## Amendment (owner chose option (c), 2026-12-02; recorded before the GB300 TP4 run)

GB300 TP1 calibration result (job 2513385, `gb300-tp1-2513385/`): rule 1 PASS; rule 2 per graph: draft extend 64.5 vs
63.8 (1.011), draft decode 77.6 vs 72.9 (1.064), draft QSA attention 16.6 vs 16.5 (1.010) PASS; verify 192.0 vs 267.1
(0.719) FAIL, the miss being idle (CUPTI 92 vs nsys 188 us per verify at bs 2) while module kernel times agree.

Per-graph acceptance for GB300 TP4/EP4 c3 (point 447623), one CUPTI capture with the same harness
(`kineto_run_point.sh`):

1. Rule 1 as before (no hang; structure check). At most 1 retry in the job; two hangs stop the cell.
2. If rule 1 passes, the GB300 TP4 draft-extend and draft-decode graph terms and the draft QSA attention cell are
   replaced by the CUPTI-derived values. The derivation is the same: rollup of mtp_constants medians, and draft QSA =
   qsa_attn / 2. As for B300 TP4/EP4, batch-1 passes are used where there are at least 20, otherwise all batches. The
   new values are labelled "nsys-free CUPTI capture (job <id>)" in the code and docs.
3. The GB300 TP4 verify graph term stays derived (the GB300 TP1 nsys value) and keeps its "unmeasured" label: the
   verify term failed calibration.
4. Report before replacing if a new value differs from the derived one (draft extend 71.1, draft decode 69.3, draft
   QSA 16.47 us) by more than 30 %.
