# gpt-oss-120b MoE kernel on H100 under `VLLM_MXFP4_USE_MARLIN` (2026-12-02)

Evidence for pinning the MoE lane that `VLLM_MXFP4_USE_MARLIN` selects (#978). GPU work ran on
gpu-dev pods with H100 80GB HBM3 GPUs.

## The recipe serves Marlin

InferenceX run 25956497716 (commit be81eacf, `gptoss-fp4-h100-vllm`) serves vLLM v0.21.0 with
`VLLM_MXFP4_USE_MARLIN=1`; run 26696231118 (H200) serves v0.22.0 with the same flag. Re-running
the H100 recipe on TP2 (`serve_h100.sh`: the recipe's serve flags, client and workload), vLLM
logs (`serve_backend_lines.txt`):

| Build, flag | MoE backend line |
|---|---|
| v0.21.0, `VLLM_MXFP4_USE_MARLIN=1` | `Using 'MARLIN' Mxfp4 MoE backend.` |
| v0.21.0, `VLLM_MXFP4_USE_MARLIN=0` | `Using 'TRITON' Mxfp4 MoE backend.` |
| v0.32.0, `VLLM_MXFP4_USE_MARLIN=1` | `Unknown vLLM environment variable detected: VLLM_MXFP4_USE_MARLIN`, then `Using 'TRITON' Mxfp4 MoE backend.` |

The v0.21.0 Marlin re-run reproduces the published measurements to within 10.5% TTFT and 3.0%
TPOT (client means; medians and p90 are in `serving_h100_tp2.csv`):

| ISL/OSL | Concurrency | TTFT ms, re-run / InferenceX | TPOT ms, re-run / InferenceX |
|---|---|---|---|
| 1,024/1,024 | 4 | 65.3 / 70.4 | 5.13 / 5.14 |
| 1,024/1,024 | 16 | 104.2 / 98.9 | 8.13 / 8.15 |
| 1,024/1,024 | 64 | 192.4 / 215.0 | 14.46 / 14.83 |
| 8,192/1,024 | 4 | 269.8 / 277.9 | 5.67 / 5.65 |
| 8,192/1,024 | 16 | 449.3 / 435.7 | 10.50 / 10.82 |
| 8,192/1,024 | 64 | 1,051.6 / 1,073.3 | 26.01 / 26.50 |

The CSV also holds the v0.21.0 Triton sweep (6 points) and the v0.32.0 concurrency-4 points
(`compared=no`). They are not used for any claim. Triton on v0.21.0 was slower than Marlin
(TPOT 8.66 vs 5.13 ms at 1k/1k c4, 11.29 vs 5.67 ms at 8k/1k c4), but its TTFT is unstable: at
concurrency 16 and 64 the p90 is 4.7-5.7x the median, and mean TTFT does not rise with
concurrency (887, 736, 851 ms at 8k/1k c4/16/64). The cause was not investigated. v0.32.0 differs
from v0.21.0 in more than the MoE kernel.

## MoE lane

`collect_lane.py` runs the collector's `run_moe_torch` with vLLM 0.32.0 for the collector's own
gpt-oss cases at moe_tp 2, 4 and 8 (the H100 rows' shapes), balanced and power-law 1.01/1.2
routing, 29 token counts, once with `moe_backend=marlin` (`moe_marlin_h100.csv`) and once with
automatic selection (`moe_triton_h100.csv`). The collector logs
`GptOssMxfp4MoEMethod backend=MARLIN` and `backend=TRITON`. Latency is in ms.

- Control: the automatic (Triton) lane matches the published `h100_sxm/vllm/0.32.0` rows,
  median ratio 1.003 (p10 0.980, p90 1.027) over all 261 points.
- Marlin / published Triton at 1,024, 2,048, 8,192 and 16,384 tokens: power-law 1.01
  1.29-1.31x, 1.59-1.60x, 1.86-1.87x, 1.99-2.01x; power-law 1.2 1.25-1.30x, 1.56-1.61x,
  1.78-1.84x, 1.98-2.00x; balanced 1.51-1.58x, 1.64-1.70x, 2.09-2.17x, 2.10-2.12x.
- This lane is a proxy: vLLM 0.32.0's Marlin stands in for the 0.21.0/0.22.0 servers. Issue #978
  measured Marlin on v0.21.0 (prefill-only, power-law 1.2) at 1.5-1.6x the table at 2,048
  tokens, 1.8x at 8,192 and 2.0x at 16,384, matching the power-law 1.2 row above.

## Rows

Source: the 2026-12-01 Pages snapshot (`https://ai-dynamo.org/aisim/e2e-accuracy/summary.json`,
campaign run 46626674625, sha256 `e915e2035d99386c61f082f1e81fdc54bd5f6a6f351a686daec865eebb239273`).
`rescore.py` re-resolves the rows with this branch; on main it reproduces all 28 published H100
predictions exactly.

| gpt-oss-120b vLLM rows | Before | After, current dataset | After, with `moe_marlin_h100.csv` added |
|---|---|---|---|
| H100, 28 | TTFT MAPE 44.5%, TPOT 10.1% | fail: no Marlin lane | TTFT MAPE 25.3%, TPOT 5.6% |
| H200, 35 | priced with Triton | fail: no Marlin lane | not collected |
| B200, 37 (no Marlin flag) | unchanged | 37/37 identical | - |

Failed rows stay on the page as AISim failures; AISim coverage falls from 1,378 to 1,315 of the
1,753 published rows. Median predicted/measured on H100 moves from 0.544 to 0.745 (TTFT) and
0.882 to 0.957 (TPOT). Per topology, TTFT MAPE: TP2 41.0% to 17.5%, TP4 44.9% to 25.2%, TP8
48.5% to 35.3%.

## Reproduce

```bash
# Lane (1 GPU), one case; omit MOE_BACKEND for the automatic lane
AISIM_PY=python/aisim MOE_BACKEND=marlin OUT=moe.csv \
  CASES='[["w4a16_mxfp4",2880,2880,4,128,2,1,"openai/gpt-oss-120b","power_law",1.01]]' python collect_lane.py
# Rows (CPU), current dataset: fails with no Marlin lane
python rescore.py --summary summary.json --model openai/gpt-oss-120b --gpu h100 --out rows_current.jsonl
# With the lane: OVERLAY is a copy of the dataset with moe.csv appended to
# h100_sxm/moe/vllm/0.32.0/moe_perf.parquet
python rescore.py --summary summary.json --model openai/gpt-oss-120b --gpu h100 --systems-root "$OVERLAY" \
  --out rows.jsonl
python rescore.py --score rows_current.jsonl rows.jsonl
```

## Provenance

- Serving: 2x H100 80GB HBM3, driver 595.71.05, `vllm==0.21.0` wheel (torch 2.11.0,
  FlashInfer 0.6.8.post1). Prefix caching off, CUDA graphs up to 2,048 tokens, 8,192 batched
  tokens, max model length 10,240, `--max-num-seqs` = concurrency. Client: InferenceX
  `utils/bench_serving/benchmark_serving.py` at be81eacf, random dataset (range ratio 0.8,
  `--ignore-eos`), 10 x concurrency prompts after 2 x concurrency warmups, one fresh server per
  concurrency. Times are client-side, from request send to first token and between tokens.
- Lanes: 1x H100 80GB HBM3, driver 610.43.02, vLLM 0.32.0, torch 2.13.0, Triton 3.7.1,
  FlashInfer 0.7.0.post1; collector from AISim 96f2dec9 (this branch does not change it); the
  collector's CUDA-graph timing (3 warmups and 6 runs balanced, 1 and 1 power-law).
- Raw files are hashed, not committed (server logs carry pod addresses). CSVs are the
  collector's output with CRLF converted to LF; raw sha256: Marlin
  `3fa63041717a913e04e46ae2ba575d238fb35ea8a3caa45edd68682a9d57b494`, Triton
  `3de0e9a92f2731b257759e60daebe503ffbf4b5b7ceb9e222f8b6daba4887b78`. Collector logs: Marlin
  `c5810315063dc5a5097e08f4166ee199c72b35b4e88cceea0af2f39ebb33880f`, Triton
  `f25954f158255191ca26a3afa1f5059ab1f1a87035a735821dc87c6d890c6651`. Server logs at
  concurrency 4: Marlin `c6faa66635eb4810a4e54097b6cc3ee489aa00d7f2e6454d73251af4d9331949`,
  Triton `282de549aa90293386bce4dd13b6dbc3fbda6a0c7712edeb5e0155b77229ef16`, v0.32.0
  `baf4cba0863b69b45ddb68ddff5ab237766c3f99facaa56bf269037b0deed422`. Each serving row carries
  the sha256 of its raw client JSON.
- `serve_h100.sh`'s startup checks (port already serving, server exit, 900 s readiness limit)
  were added after the recorded runs; `serve_backend_lines.txt` holds each recorded server's own
  backend line.
- The committed `collect_lane.py` is a lint-cleaned version of the script that produced the
  lanes. Re-run on a second H100 pod (driver 595.71.05), the moe_tp 2 power-law 1.01 Marlin case
  is 0.988x the committed rows at the median (0.955-1.025x, 29 points; raw CSV sha256
  `e11ac5a191bf82612d113e32c0ec539662a5c6084f7d2f07914ac6a692986520`).
- GPU time (declared, from server-log and command timestamps): Marlin serving 1,120 s wall on 2
  GPUs (677 s measured; the rest is model load, CUDA-graph capture and warmup); Triton and
  v0.32.0 servers 1,667 s and 747 s on 2 GPUs; one aborted first attempt, about 300 s on 2 GPUs;
  lanes at most 392 s wall on 1 GPU (18 cases). The 85 s re-run on 2 GPUs also re-ran an MXFP8
  case and a vLLM probe for a separate PR.
