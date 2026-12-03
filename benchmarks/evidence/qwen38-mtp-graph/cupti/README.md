# GB300 TP4/EP4 MTP graph cells from an nsys-free CUPTI capture (2026-12-02)

GB300 TP4/EP4 had no measured MTP cells: SGLang v0.5.23 under nsys hangs at the capture-range start on GB300 (arm64),
with or without a quiesced start, so its draft extend graph, draft decode graph and draft QSA cells were derived (GB300
TP1 plus the B300 TP>1 step, labelled unmeasured). These files capture the same serving point without nsys and give
`qwen38.rs` its GB300 TP4/EP4 `MTP_GRAPH_US` and `DRAFT_QSA_ATTENTION_US` cells, labelled "nsys-free CUPTI capture (job
2514194)". The verify graph cell stays derived.

## Method

- Harness `kineto_run_point.sh` (kept as the record of the run): the nsys point launch (SGLang v0.5.23, MTP NEXTN 3,
  AgentX load at seed 42, the same InferenceX arguments) with the server started **without** nsys, and one
  `POST /start_profile {"num_steps": 120, "activities": ["CPU", "GPU"], "profile_by_stage": false}` window 300 s into the
  profiling phase. SGLang then runs `torch.profiler` (Kineto, CUPTI) in-process for 120 scheduler iterations and writes
  one trace per rank. No `cudaProfilerStart` and no nsys injection, so the hang path is not used. SGLang's step spans
  (`step[VERIFY bs=..]`, `draft`, `draft_extend`) come as record_function annotations; CUPTI records each CUDA-graph
  node's kernel under its graph launch.
- `kineto_to_d1.py TRACE OUT_PREFIX [--check]` converts the rank-0 trace into the CSVs the nsys tools of `../d1/` read,
  so `../mtp_constants.py` and `../verify_constants.py` run unchanged (per graph pass: exclusive time per sub-family and
  idle, medians per batch). `--check` verifies the structure: kernels under graph launches and the step spans.
- The derivation is the one in `../rollup.py`: graph term = pass-weighted median over batches of (other + idle) minus the
  model's own `other` ops (12 us per draft extend, 24 us per draft decode graph); draft QSA attention per decode =
  qsa_attn / 2 (two draft decodes per graph at nextn 3). As for B300 TP4/EP4, batch-1 passes are used where there are at
  least 20.
- The two tracers name and show the graphs' copies differently: nsys reports the graph's device-to-device copies
  (`[CUDA memcpy Device-to-Device]`, 45.6 us per verify at GB300 TP1) that CUPTI does not show, and CUPTI reports
  `memcpy32_post` kernels that nsys does not. These move time between the framework kernels (`other`) and idle.

## Jobs

| Point | Cell | Slurm job | Role | GPUs held | Wall time | GPU-seconds |
| --- | --- | --- | --- | --- | --- | --- |
| 447622 | GB300 TP1, concurrency 8 | 2513385 | calibration against the nsys capture 2484192 | 4 GB300 (whole node, 1 used) | 11 min 27 s | 2748 |
| 447623 | GB300 TP4/EP4, concurrency 3 | 2514194 | the GB300 TP4/EP4 cells | 4 GB300 | 11 min 24 s | 2736 |
| 447675 | B200 TP1, concurrency 8 | 3122874 | B200 TP1 tracer comparison against nsys 3100201 (`../tracer/`) | 1 B200 | 12 min 4 s | 724 |

Each job ran `kineto_run_point.sh` once and completed on its first attempt. Wall time is the Slurm elapsed time of the
job; GPU-seconds count every GPU it held (6208, or 1.72 GPU-h, in all). Image: `lmsysorg/sglang:v0.5.23-cu130`, index
digest `sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`; GB300 ran its arm64 manifest
`sha256:7f132b890eb6d55f6a8ded87f85e359434878d0fb7f6758582cf759ffb35b5d8` (squashfs sha256
`cc01864b751bfd29873ebbfa8c9a95c09f73ad30883727e613a2a8e5246fa4a1`), B200 its amd64 manifest
`sha256:f7876bef696ccf9cf75a2bf7ccb82970f5fac577f082fb8ca95c9a59d2160eb5` (squashfs sha256
`62f0fd38e55be75b7329f1166b520ed5d150c3ebeb5a96d8cda0559fbaefd43a`). Inside it: SGLang 0.5.23, FlashInfer 0.7.2, PyTorch
2.14.1+cu130, AgentX harness 1.0.14; driver 580.159.03 on GB300 and 580.82.07 on B200.

The B200 TP1 comparison (`../tracer/`, `tracer_bs.py` run on the capture of job 3122874 and on nsys capture 3100201) is
thin at batch 2: `nsys3100201_bs.json` has 2 verify passes there (`"verify|2": {"n": 2, ...}`) against 25 under CUPTI.
Only batch 3 has at least 20 passes in both captures (78 and 36), so the batch-2 tracer comparison rests on two nsys
passes.

### Raw traces

The raw Kineto traces (`torch.profiler` exports, one per rank) are kept with the campaign evidence, outside the
repository. `check.json` (in `gb300-tp1-2513385/` and `gb300-tp4-2514194/`) is `kineto_to_d1.py --check` on the rank-0
trace.

| Job | File | Bytes | sha256 |
| --- | --- | --- | --- |
| 2513385 | `1796189793.5640893-TP-0.trace.json.gz` | 12293498 | `bbebe1cec6df1de34ffee001eaaf11ab465cc4041b2df7b5105ce779d163132c` |
| 2514194 | `1796191631.711188-TP-0-EP-0.trace.json.gz` | 15111125 | `657092416d79abd25cbba9a4c5213ebd68663ea3ba33da10014693737965334f` |
| 2514194 | `1796191631.711188-TP-1-EP-1.trace.json.gz` | 15107754 | `5b39422921b911fcbe4a7ce17620950db675a782ce202348f40629808236b2b7` |
| 2514194 | `1796191631.711188-TP-2-EP-2.trace.json.gz` | 15103865 | `6923e7958d46a2f073bd428266f09f009a89d238c6294857baf63579640a8ce1` |
| 2514194 | `1796191631.711188-TP-3-EP-3.trace.json.gz` | 15119588 | `2d17c75795c016b7c4b9619e319c923593faa5ee5a9bcda3a4bfc0ddd396776c` |
| 3122874 | `1796191749.552431-TP-0.trace.json.gz` | 14087559 | `4b600f80b426d3289a01a6f30d75878461c6fadb20986ecf287932ac5f782ba5` |

## Rules (fixed before the runs)

The rules are those of the spec [`gb300-capture.md`](gb300-capture.md), committed to the campaign workspace before the
first run; rules 3 and 4 are its amendment, recorded after the calibration and before the GB300 TP4/EP4 run.

1. No hang: each capture finishes its 120-iteration window and the trace has graph-node kernels for draft, draft extend
   and verify replays (hang = no "Stop profiling" within 120 s of the window start, or a trace without kernels under graph
   launches). At most one retry per cell.
2. Calibration on GB300 TP1 against the nsys values of capture 2484192, same derivation: draft extend term within +-10 %
   of 63.8 us, draft decode term within +-10 % of 72.9 us, verify term within +-10 % of 267.1 us, draft QSA attention
   within +-10 % of 16.47 us per decode. If a graph term misses while its kernel time agrees within +-5 %, stop.
3. Amendment, per graph (recorded before the GB300 TP4 run, after the calibration): if rule 1 passes on GB300 TP4/EP4,
   its draft extend term, draft decode term and draft QSA cell are replaced by the CUPTI values, labelled "nsys-free
   CUPTI capture (job id)"; the verify term, which failed calibration, stays derived (the GB300 TP1 value) with its
   "unmeasured" label.
4. Report before replacing if a new value differs from the derived one (71.1, 69.3, 16.47 us) by more than 30 %.

## Results

**Calibration, GB300 TP1** (`gb300-tp1-2513385/`; `calibrate.py` reproduces `calibration.md` from the medians here and
`../mtp/447622.json`, `../verify/447622.json`). Rule 1 passed (425 graph launches, no uncorrelated kernel, 119-121 step
spans of each kind).

| Quantity | CUPTI | nsys | Ratio | Rule 2 |
| --- | --- | --- | --- | --- |
| Draft extend graph term, us | 64.5 | 63.8 | 1.011 | pass |
| Draft decode graph term, us | 77.6 | 72.9 | 1.064 | pass |
| Verify graph term, us | 192.0 | 267.1 | 0.719 | fail |
| Draft QSA attention, us per decode | 16.6 | 16.5 | 1.010 | pass |
| Verify kernel time (window - idle), us | 6527.4 | 5916.9 | 1.103 | report |

The verify miss is idle: at the same batch CUPTI reports 92 us of idle per verify and nsys 188 us while the module
families agree (`RESULT.md`), so the two tracers split kernel and idle time differently and the verify term is not
comparable across them.

**GB300 TP4/EP4** (`gb300-tp4-2514194/`, batch-1 passes). Rule 1 passed (360 graph launches, no uncorrelated kernel).

| Cell | CUPTI | Passes | Derived before | Ratio |
| --- | --- | --- | --- | --- |
| Draft extend graph term, us | 80.43 | 120 | 71.1 | 1.13 |
| Draft decode graph term, us | 123.33 | 116 | 69.3 | 1.78 |
| Draft QSA attention, us per decode | 13.12 | 116 | 16.47 | 0.80 |

The draft decode term differs from the derived value by 1.78x, so it was reported (rule 4) before the cells were
replaced. The excess is framework-kernel time; its mechanism is not isolated. GB300 TP4/EP4's framework kernels take
132.7 us per pass against 101.0 us on B300 TP4/EP4 under nsys, although its FlashInfer RMSNorm kernel is shorter (92.9
against 151.1 us; `famdiff_draft_vs_b300tp4_nsys.txt`). 92.9 us is a kernel duration, not a measured wait on other
ranks. The GB300 TP1 calibration cannot test waits that occur only at TP>1, and its draft decode agreement (1.064)
comes from offsetting errors: under CUPTI the framework kernels are 15.3 us higher and the idle 10.6 us lower.

Seed-7 effect on the bundle's scored pairs (not an attempt): the measured cells move the draft extend MAPE from 7.26 to
4.26 % and the draft phase from 5.52 to 5.86 % (bias +5.65 %); replacing the draft QSA cell alone gives 7.11 %
(`whatif_seed7.py`, `whatif_seed7.txt`). The what-if adds the cell differences to the bundle's (5019bc9e1) predictions
for point 447623. Scoring the build with the measured cells (c3340d4fb) against the build before them (83a068333)
confirms it: draft extend 7.26 to 4.26 % (bias -4.20 %), draft 5.52 to 5.87 % (bias +5.66 %;
[`../seed7/`](../seed7/c3340d4fb_vs_83a068333.md), `447623_*.log`). The derived cells scored better on the draft phase;
the measured cells are kept for the draft extend. The GB300 TP4/EP4 verify term stays the derived GB300 TP1 value.

## Files

| File | Content |
| --- | --- |
| `gb300-capture.md` | The spec and pass rules, with the amendment for GB300 TP4/EP4 (`calibrate.py`, `kineto_run_point.sh` and the `RESULT.md` files cite it) |
| `kineto_run_point.sh` | Capture harness, as run |
| `kineto_to_d1.py` | Kineto trace to the CSVs the D1 tools read |
| `calibrate.py` | Rule 2 calibration table |
| `famdiff.py` | Per-family exclusive time and framework kernels by name, CUPTI against nsys, for one phase (`PH`) |
| `whatif_seed7.py`, `whatif_seed7.txt` | Seed-7 what-if of the GB300 TP4/EP4 cells on the bundle's scored pairs |
| `fpm_verify_bs2.py` | Tracer-free GB300 TP1 target-verify time at batch 2 from the published FPM step capture (aisim-data 2315f835), against the CUPTI and nsys verify windows; output `gb300-tp1-2513385/fpm_verify_bs2.txt` |
| `gb300-tp1-2513385/` | GB300 TP1 per-batch medians (`mtp`, `verify`), `calibration.md`, `RESULT.md`, `check.json`, the verify families against nsys 2484192 (`famdiff_verify_cupti_vs_nsys.txt`) |
| `gb300-tp4-2514194/` | GB300 TP4/EP4 per-batch medians, `RESULT.md`, `check.json`, the draft framework kernels against B300 TP4/EP4 nsys 1744469 (`famdiff_draft_vs_b300tp4_nsys.txt`, `PH=draft`) |

The raw traces are kept with the campaign evidence, not here (sha256 under [Raw traces](#raw-traces)); so are the nsys
captures and scored pairs that `famdiff.py` and `whatif_seed7.py` read.
