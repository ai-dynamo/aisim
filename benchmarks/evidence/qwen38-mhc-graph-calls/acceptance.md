# TPOT 5 Part 1: mHC rows at 32 calls per graph (B200 job 3145245, B300 job 1800150): acceptance FAILS, not published

Acceptance (specs/tpot5-data.md, restated 383945a before collection): per cell and batch, AISim's priced mHC per verify
forward with the new rows within +-15 % of serving's nsys mHC exclusive time per verify (mhc-offsets `compare.txt`).
AISim priced with `aisim_hc_root.py` (mhc-offsets/aisim_hc.py with a systems root argument) on build 958834fa5, the
58c88c64 root (`aisim_hc_old.txt`) and a symlinked copy with the two new `mhc/sglang/0.5.23/mhc_module_perf.parquet`
tables (`aisim_hc_new.txt`; variant A, all 140 keys; variants A and B are identical at these batches, <= 16 tokens).

| cell | bs | AISim old us | AISim new us | serving us | old | new |
|---|---|---|---|---|---|---|
| B200 TP2 | 2 | 1517.6 | 967.5 | 1254.3 | +21.0 % | -22.9 % |
| B200 TP2 | 3 | 1686.9 | 1127.4 | 1551.2 | +8.7 % | -27.3 % |
| B200 TP2 | 4 | 1856.2 | 1287.4 | 1582.9 | +17.3 % | -18.7 % |
| B200 TP1 | 3 | 1686.9 | 1127.4 | 1561.6 | +8.0 % | -27.8 % |
| B200 TP1 | 4 | 1856.2 | 1287.4 | 1594.0 | +16.4 % | -19.2 % |
| B300 TP4 | 1 | 1314.8 | 899.7 | 1509.1 | -12.9 % | -40.4 % |
| GB300 TP1 | 2 | 1469.6 | not collected | 1208.7 | +21.6 % | - |

Every cell fails, under serving by 19-40 %. Serving's in-graph cost lies between the one-call rows (CPU replay floor) and
the 32-back-to-back-call rows; the rows above 4096 tokens also rose 4-22 % (GPU-bound rows should not), which points at
the repeat method. Not published (ops-blackwell held; GB300 not run). F3 is not usable as collected; decision to the
orchestrator.
