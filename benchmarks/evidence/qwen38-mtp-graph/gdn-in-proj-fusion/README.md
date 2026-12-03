# Qwen3.8 GDN input projections: SGLang's fused GEMM (CPU only, 2026-12-02)

The evidence behind pricing the GDN `in_proj_qkvz` and `in_proj_ba` projections as one fused BF16 GEMM up to 1024
tokens (`TokenSwitch` in `qwen38_flash.py`; see
[GDN input projections](../../../../docs/perf-model/models/qwen38-flash-next.md#gdn-input-projections)). It answered
the question whether the verify GEMM over-price at TP>1 was split-K or the backend at sharded N, and was written before
that change: "AISim" and the predictions below are the earlier bundle (5019bc9e1), which priced `in_proj_ba` as its own
GEMM.

## Answer: neither. AISim prices the GDN `in_proj_ba` projection as its own GEMM; SGLang fuses it into `in_proj_qkvz`.
- SGLang v0.5.23 `srt/models/qwen3_5.py` (`Qwen3_5GatedDeltaNet`, used by `qwen4_exp.py`):
  `finalize_fused_in_proj` concatenates the BF16 `in_proj_qkvz` and `in_proj_ba` weights when both are unquantized BF16;
  `_forward_input_proj` on CUDA runs ONE `bf16_gemm_dispatch` for both when `tokens <= 1024`
  ("the merged (m, 4120) GEMM is ~10% slower than the two separate GEMMs" above ~1k rows).
- nsys (verify graph): 36 in_proj launches + 36 out_proj launches + 1 logits per pass, no ba GEMM, in every cell
  (H200 FP8 too: its GDN projections are BF16 nvjet kernels).
- AISim (bundle 5019bc9e1): `generation_gdn_in_proj_ba_gemm` = 153-214 us per pass (36 x 4.3-5.9 us launch-floor rows,
  SOL 0.8-1.3 us), a constant in TP. It is 15-20 % of the GEMM family at TP1 (partly offset by an in_proj under-price),
  30-46 % at TP2/TP4, so it looked TP-specific.
- Backends do differ at sharded N (B300 TP4: FlashInfer split-K dense BF16 for in_proj and out_proj; H200: cuBLAS
  split-K + splitKreduce on out_proj; B200 TP2: nvjet TNN on out_proj), but out_proj and logits agree within -3..-10 %.

## Per op, verify pass (us; pred bundle / nsys kernel sum)
| cell | bs | ba (no kernel) | in_proj (fused) | out_proj | logits | GEMM pred / nsys exclusive |
|---|---|---|---|---|---|---|
| B200 TP1 | 2 | 214 / - | 532 / 656 | 299 / 315 | 189 / 191 | 1235 / 1070 |
| B200 TP2 | 2 | 213 / - | 310 / 398 | 273 / 284 | 93 / 95 | 889 / 685 |
| B200 TP2 | 4 | 206 / - | 311 / 433 | 273 / 282 | 95 / 97 | 884 / 689 |
| GB300 TP1 | 2 | 212 / - | 518 / 624 | 285 / 318 | 178 / 183 | 1194 / 1037 |
| B300 TP1 | 9 | 176 / - | 544 / 593 | 323 / 341 | 203 / 203 | 1245 / 1137 |
| B300 TP4 | 1 | 163 / - | in+out 305 / 405 (one split-K kernel, 72 launches) | | 51 / 52 | 518 / 356 |
| H200 TP2 | 8 | 207 / - | 466 / 520 | 313 / 328 (incl. splitKreduce) | 159 / 157 | 1145 / 1005 |
| H200 TP4 | 8 | 205 / - | 297 / 310 | 198 / 204 | 82 / 83 | 781 / 597 |
Exclusive < kernel sum on Blackwell by ~90-100 us (PDL overlap with the previous kernel); H200 0.

## What-if on the bundle's seed-7 pairs (CPU, NOT an attempt, no records)
pred' = pred - ba(bs) + in_proj(bs) x ba_SOL / in_proj_SOL (memory-bound growth of the merged N, about +0.7 %).
"Before" reproduces the bundle scores exactly.
| cell | verify MAPE (bias) bundle | what-if |
|---|---|---|
| B200 TP1 | 6.3 (+6.2) | 3.5 (+3.1) |
| B200 TP2 | 8.8 (+8.8) | 5.3 (+5.2) |
| B300 TP1 | 6.0 (+4.2) | 3.6 (+1.4) |
| B300 TP4 | 3.4 (+2.2) | 1.9 (-1.1) |
| GB300 TP1 | 4.0 (+3.8) | 1.5 (+0.7) |
| GB300 TP4 | 3.9 (+3.8) | 1.1 (+0.6) |
| H200 TP2 | 3.9 (+3.1) | 2.8 (+1.3) |
| H200 TP4 | 5.9 (+5.9) | 3.8 (+3.6) |

## Remaining after the fix
- Fused in_proj priced 4-22 % under the serving kernel (B200 TP1 -124 us, B200 TP2 -87..-122, GB300 TP1 -106, B300 TP1
  -49, H200 TP2 -54, H200 TP4 -13). Next check: the collector BF16 GEMM row at (m, N_qkvz + N_ba, K) vs the serving
  `bf16_gemm_dispatch` kernel at the same shape.
- Prefill: SGLang also fuses at <= 1024 prefill tokens. The change applies the same switch to the context ops.

## Step at the switch (after the change, c3340d4fb)
`switch_step.py` prices `context_gdn_in_proj_gemm` for a one-request B200 TP2 prefill of 1023-1026 tokens on build
c3340d4fb (op data 257447fc), and the two separate GEMMs from the same deployment with the switch turned off in-process.
The merged GEMM is interpolated in N (no exact-width rows), so it is 1.12 ms per forward at 1024 tokens where the two
GEMMs are 1.29 ms (ratio 0.87), and 1.37 ms at 1025 tokens, a +21.9 % step (`switch_step.txt`). Of that 0.25 ms step,
0.17 ms is the merged GEMM's price below the two GEMMs at 1024 tokens and 0.08 ms the two GEMMs' own rise from 1024 to
1025 tokens (`in_proj_qkvz` 1.116 to 1.192 ms).

## Files

| File | Content |
| --- | --- |
| `gemm_mech.py`, `run.sh` | Per verify pass: AISim's GEMM ops against the nsys GEMM kernels (name, count, us) |
| `<point>-bs<bs>.txt` | Its output per cell: 447675 B200 TP1, 447676 B200 TP2/EP1, 447622 GB300 TP1, 447134 B300 TP1, 447141 B300 TP4/EP4, 447790 H200 TP2/EP2, 447796 H200 TP4/EP4 |
| `whatif_ba.py`, `whatif_ba.txt` | Seed-7 what-if of the fused GEMM on the bundle's scored pairs (cell, MAPE and bias before and after, ba op at the commonest batch, pairs) |
| `switch_step.py`, `switch_step.txt` | B200 TP2 `context_gdn_in_proj_gemm` at 1023-1026 prefill tokens, with and without the switch (build, op data pin and checkpoint config sha256 in the output) |

The nsys captures, published step captures and scored pairs these scripts read are kept with the campaign evidence,
not here.
