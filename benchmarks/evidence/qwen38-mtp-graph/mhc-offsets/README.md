# Known verify-step offsets: mHC pricing and tracer split (2026-12-02)

Offsets that stay in the Qwen3.8-Flash-Next MTP verify step after the graph terms of `qwen38.rs`, named here so they
are not mistaken for graph-term error. None of them changes a constant. A change that left the idle between adjacent
mHC kernels out of the verify graph term was tried and reverted: it assumed the mHC rows already price that idle, but on
H200 and B300 TP1 the mHC rows already price below serving.

## AISim mHC price against serving

Per verify forward (nextn 3), AISim's priced mHC ops (`generation_*_hc_*`, HYBRID) against serving's mHC exclusive time
(nsys, seed-42 AgentX, the captures of `../README.md`), in us:

| Cell | Batches | Delta range (AISim - serving) | Pass-weighted delta |
| --- | --- | --- | --- |
| B200 TP1 | 3-9 | -322.5 .. +262.2 | +137.7 |
| B200 TP2/EP1 | 2-4 | +135.7 .. +273.3 | +218.4 |
| GB300 TP1 | 2 | +260.9 | +260.9 |
| B300 TP1 | 9-12 | -249.7 .. -238.5 | -242.5 |
| B300 TP4/EP4 | 1 | -194.3 | -194.3 |
| H200 TP2/EP2 | 7-14 | -739.7 .. -381.7 | -577.5 |
| H200 TP4/EP4 | 7-10 | -995.9 .. -656.1 | -870.7 |

`compare.txt` has every batch. mHC is under-priced on H200 and B300, and over-priced on B200 and GB300 except B200 TP1 at
batch 9.

**B200 TP1 from batch 7.** At 28 verify tokens and more (batch 7 at nextn 3) SGLang runs each mHC mix as 6 kernels
instead of 3 (`kernels_b200_tp1_bs4.txt`: `grouped_gemma_rmsnorm` and two dense BF16 GEMM kernels per mix;
`kernels_b200_tp1_bs8.txt`: `grouped_gemma_rmsnorm`, two nvjet GEMMs, `splitKreduce` and two Triton kernels), so a
verify runs 777 mHC kernels instead of 486 (`serving_b200_tp1.txt`; 681 at batch 9). The mHC rows do not cover that
kernel path.

## Tracer split of the verify graph

nsys and CUPTI split the verify graph's time between kernels and idle differently. On B200 TP1 (CUPTI recapture, job
3122874, against nsys job 3100201; `../tracer/`) CUPTI reports 95-97 us less idle per verify at batches 2 and 3 and
correspondingly more kernel time, mostly mHC, while the windows agree within 0.9-1.2 %. Batch 2 rests on 2 nsys passes
(`nsys3100201_bs.json`, against 25 CUPTI passes); batch 3 has 36 and 78. On GB300 TP1 (`../cupti/`) the idle is 92 us
per verify under CUPTI against 188 us under nsys, and the windows differ by 8.4 % (6620 against 6105 us at batch 2),
mostly in QSA attention (973 against 533 us), which differs by context (the nsys capture started quiesced). A graph term
derived from one tracer's idle is not comparable with the other's, which is why the GB300 TP4/EP4 verify term stays
derived.

## Files

| File | Content |
| --- | --- |
| `mhc_excl.py`, `serving_<system>_tp<tp>.txt` | Serving mHC exclusive time, kernel sum and kernel count per verify batch (nsys) |
| `aisim_hc.py`, `aisim_hc.txt` | AISim's priced mHC ops per verify forward and batch (run from the checkout root) |
| `compare.py`, `compare.txt` | The two joined per batch, and the summary above |
| `mhc_names.py`, `kernels_b200_tp1_bs{4,8}.txt` | mHC kernels by name in B200 TP1 verify passes at batches 4 and 8 |

`mhc_excl.py` and `mhc_names.py` read the nsys captures through `../d1/`; the captures are kept with the campaign
evidence, not here.
