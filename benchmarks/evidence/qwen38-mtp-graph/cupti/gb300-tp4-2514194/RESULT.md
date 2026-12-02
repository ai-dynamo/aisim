# GB300 TP4/EP4 c3 CUPTI capture (job 2514194), per-graph acceptance (amendment of the spec `../gb300-capture.md`)
Rule 1 PASS (attempt 1, no hang; 360 graph launches, 209,160 of 218,294 rank-0 GPU rows under them, 0 uncorrelated).
Derivation (rollup, batch-1 passes, 120 / 116 / 116 passes):
| cell | CUPTI | derived (GB300 TP1 + B300 TP step) | ratio | amendment rule 4 |
|---|---|---|---|---|
| draft extend graph term | 80.4 us | 71.1 | 1.131 | ok |
| draft decode graph term | 123.3 us | 69.3 | 1.780 | REPORT (> 30 %); replaced after the orchestrator's review |
| draft QSA attention / decode | 13.1 us | 16.47 | 0.797 | ok |
Draft decode excess: framework time `other` 131.4 us per pass, of which the FlashInfer RMSNorm kernel is 92.9 us
(B300 TP4/EP4 nsys: 151.1 us mean). The excess is framework-kernel time measured by this nsys-free CUPTI capture; its
mechanism is not isolated, and the GB300 TP1 calibration cannot test waits that only exist at TP>1. Seed-7 what-if on the bundle pairs (447623, not an attempt): draft_extend
7.26 -> 4.26 (bias -4.20); draft 5.52 -> 5.86 (+5.65) replacing all three, 7.11 replacing QSA only.
