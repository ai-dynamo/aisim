# mHC rows at 32 calls per captured CUDA graph (Qwen3.8-Flash-Next, SGLang 0.5.23)

`collector/sglang/collect_mhc_module.py` captures one call per CUDA graph and times
back-to-back replays. Collector `dac9aa5d8` (`32-calls-per-graph.patch`) tried 32 calls per graph, divided by 32,
to remove the per-replay host floor of the small-token rows. The change was reverted
and its rows were not adopted: they priced a verify forward's mHC below serving.
The deviation note on `_benchmark_mhc_kernel` points here.

This directory holds the before/after evidence for the 32-call change on B200 and
B300 TP1, a diagnostic that separates its two effects, and the outcome.

| File | What |
|---|---|
| `recollect-diff-b200_sxm.json`, `recollect-diff-b300_sxm.json` | Old (published, one call per graph) vs new (32 calls) latency per Qwen3.8 GatedResidual row. Seeded recollections, B200 job 3145245 and B300 job 1800150, pinned image `lmsysorg/sglang:v0.5.23`. Each system has 140 keys replaced and 124 DeepSeek-V4 rows byte-identical. The rows are not published. |
| `diag_calls_per_graph.py` | Times the same calls at 16, 8192 and 65536 tokens under five conditions: A = 1 call × 20 replays, B = 1 call × 640 replays, C = 32 calls × 20 replays, A2 = A right after C, C2 = C after 3 s idle. It logs SM clock, power and peak memory. |
| `diag_b300.json` | Its output on B300 TP1 (job 1800446, 0.025 GPU-h). |
| `acceptance.md`, `acceptance-aisim_hc-one-call.txt`, `acceptance-aisim_hc-32-calls.txt` | The accuracy check: AISim's mHC per MTP verify forward from `../qwen38-mtp-graph/mhc-offsets/aisim_hc.py`, run on a systems root at aisim-data `58c88c64` (one call per graph) and on a copy with the two recollected tables (32 calls), against serving's nsys mHC time (`../qwen38-mtp-graph/mhc-offsets/compare.txt`). `acceptance.md` names the run's helper `aisim_hc_root.py`, which is `aisim_hc.py` with a systems-root argument; it is not copied here. |
| `32-calls-per-graph.patch` | The reverted collector change and its test. |

## Results

Recollection, new/old per row: the median over every row in the range, then min–max
for `mix`/`mix_prenormed` and for `combine`/`combine_and_normalize`.

| Tokens (rows) | B200 | B300 |
|---|---|---|
| 1–16 (20) | 0.65; mix 0.67–0.82; combine 0.37–0.62 | 0.66; mix 0.63–0.83; combine 0.45–0.88 |
| 17–512 (64) | 0.79; mix 0.79–0.94; combine 0.44–0.79 | 0.78; mix 0.78–0.92; combine 0.33–0.77 |
| 513–4096 (24) | 0.93; mix 0.93–1.05; combine 0.72–0.95 | 0.93; mix 0.91–1.02; combine 0.81–0.94 |
| 4097–65536 (32) | 1.09; mix 1.10–1.22; combine 0.98–1.09 | 1.04; mix 1.06–1.18; combine 0.97–1.02 |

Up to 512 tokens the one-call rows sat on the replay floor. Multi-kernel calls have
higher floors: `combine` read 5.3–6.4 µs from 2 to 128 tokens on B200 (4.4–6.5 on
B300), and `mix` 14.5–18.7 µs from 17 to 128.

Diagnostic, B300, µs per call:

| Op | Tokens | A | C | B | A2 |
|---|---|---|---|---|---|
| mix_prenormed | 16 | 10.6 | 8.5 | 11.7 | 11.7 |
| combine | 16 | 4.3 | 2.5 | 4.1 | 4.3 |
| mix_prenormed | 8192 | 155.6 | 169.8 | 177.3 | 176.0 |
| mix | 8192 | 234.2 | 221.2 | 223.4 | 225.8 |
| mix_prenormed | 65536 | 1089.5 | 1307.0 | 1304.9 | 1299.8 |
| mix | 65536 | 1638.9 | 1690.1 | 1691.8 | 1501.3 |
| combine | 65536 | 723.0 | 680.8 | 687.4 | 680.3 |

How to read it:

- **Small token counts.** A ≈ B > C. The one-call rows timed `graph.replay()`'s host cost. Calls per graph matter here, and load time does not.
- **Large token counts.** B ≈ C ≈ A2 for `mix_prenormed`, and all three are above A. The first A ran right after idle, at boost clocks (SM 2032 MHz, 242 W). Every later run ran under sustained load (SM 1335–1650 MHz, 340–1100 W, power capping).
- **Cause of the large-token rise.** It comes from how long a point keeps the GPU busy, not from calls per graph. The old graph replayed 640 times reads the same as the new method.
- **Memory.** Peak extra memory is the same for A and C (1.69 against 1.59 GiB at 65536 tokens). The calls do not get distinct buffers.
- **Every op.** B and C agree within 5 % at every size (`mix_prenormed` 8192: 4.4 %). The one outlier is `mix`'s A2 at 65536 tokens: 1501.3 µs, 11 % below both.

## Outcome

The accuracy check (`acceptance.md`) priced a verify forward's mHC with each set of
rows and compared it against serving's nsys mHC exclusive time:

| Cell | One call per graph (published) | 32 calls per graph |
|---|---|---|
| B200 TP2, bs 2 / 3 / 4 | +21 / +9 / +17 % | −23 / −27 / −19 % |
| B200 TP1, bs 3 / 4 | +8 / +16 % | −28 / −19 % |
| B300 TP4, bs 1 | −13 % | −40 % |

The 32-call rows read low at small token counts. In serving, each mHC call works on
the previous sublayer's output, between other kernels. The 32 calls here are
independent and run on the same inputs, so they can overlap and keep their inputs
in L2. That is the likely cause; it was not measured.

Neither method has serving's structure, so the collector keeps the one-call method
that produced the published tables. The note at the code names its bias. The way to
retire it is to time calls chained as serving's are, each on the previous call's
output, and check the rows against serving's per-verify mHC time. That is a
structural choice; `_GRAPH_CALLS`-style counts are not to be fitted to serving.

An H200 TP1 recollection with the patch showed the same pattern. Small-token rows
dropped (combine 3.5 → 2.0 µs at 2–4 tokens), and `mix` and `mix_prenormed` rose
5–16 % at 8192 tokens and above. A control run with the one-call collector on the
same node reproduced the published rows within 5 %. Those rows went to aisim-data
`01b18f4526c5e50a71678fb904d76e4895f1731c` (never pinned), and
`00a42629565319e9885c1a809928c6c3e3997351` restored the one-call values: its tree
equals `58c88c64`'s.
