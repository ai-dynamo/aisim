# GB300 TP1 CUPTI calibration (job 2513385), rules from the spec `../gb300-capture.md`

Rule 1 PASS: attempt 1, no hang; "Stop profiling" 1 s after the start, export 10 s; check.json: 425 graph launches,
197,084 of 207,173 GPU rows under graph launches, 0 uncorrelated, step spans run_batch 121 / step 121 / draft 119 /
draft_extend 120. No CUPTI warning or error in the server log.

Rule 2 FAIL (verify only), calibrate.py (calibration.md):
| quantity | CUPTI | nsys 2484192 | ratio |
|---|---|---|---|
| draft extend graph term | 64.5 | 63.8 | 1.011 pass |
| draft decode graph term | 77.6 | 72.9 | 1.064 pass |
| verify graph term | 192.0 | 267.1 | 0.719 FAIL |
| draft QSA attention / decode | 16.6 | 16.5 | 1.010 pass |
Verify kernel time 1.103 (not within +-5 %, so not the "stop" case).

Diagnosis (famdiff_verify_cupti_vs_nsys.txt, verify bs 2, 119 vs 112 passes): module families agree (GEMM 1049/1036,
MoE 1987/1978, GDN 666/635, mHC 1288/1209 us); QSA 1277/830 differs by context (the nsys capture started quiesced).
`other` 248/227 (same kernels; nsys has 45.6 us of graph memcpy DtoD that CUPTI does not show, CUPTI names two torch
kernels differently). The miss is idle: 92.2 (CUPTI) vs 187.9 (nsys) us per verify at the same batch; draft 11.7 vs
22.3, draft extend 16.0 vs 19.4. Tracer-free FPM target_verify at bs 2 (seed 42): median 6398 us (IQR 6300-6521);
CUPTI window 6620, nsys window 6105 (contexts differ, so the totals do not arbitrate the idle).

FPM source (`../fpm_verify_bs2.py`, output `fpm_verify_bs2.txt`): the decode-only bs-2 steps of point 447622's
published seed-42 step capture (aisim-data 2315f835, shards kept outside the repository, sha256 in the output). The
median is 6398.2 us at both concurrency tiers. The IQR above is the concurrency-1 tier's (8600 passes); at concurrency 8,
the tier of this CUPTI run, it is 6304-6501 us (88459 passes).
