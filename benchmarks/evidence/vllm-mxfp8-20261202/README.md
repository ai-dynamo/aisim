# vLLM MXFP8 kernels and MiniMax-M3-MXFP8 rows (2026-12-02)

Evidence for the plain MXFP8 mapping (#979). GPU work ran on gpu-dev pods with H100 80GB
HBM3 GPUs.

## What vLLM runs on Hopper

`m3_probe.py` loads MiniMax-M3-MXFP8's config, truncated to 4 layers, with dummy weights on one
H100. Selected kernels (`probe_backend_lines.txt`):

| Build | MXFP8 linear | MXFP8 MoE |
|---|---|---|
| `vllm/vllm-openai:minimax-m3` (0.1.dev17492+g454b47db8), the H100/H200 rows' image | `MarlinMxfp8LinearKernel` | `MARLIN` |
| `vllm==0.32.0` | `HummingMxfp8LinearKernel` | `HUMMING` |

Both are weight-only: MXFP8 weights, BF16 activations. The image tag was last pushed on
2026-06-12; InferenceX run 27513434236 (the H100/H200 rows) started on 2026-06-14.
The B200 rows and 33 of the 37 B300 vLLM rows (InferenceX run 30208026609) ran
`vllm/vllm-openai:nightly-4080263bb2c5d10deac17aaeb88e0823bc35bca9`, whose MXFP8 MoE oracle
tries `FLASHINFER_TRTLLM` first and whose linear list starts with the FlashInfer CuteDSL and
CUTLASS MXFP8 kernels; the other 4 B300 rows (run 27797429264) ran
`vllm/vllm-openai:minimax-m3-0618-x86_64-cu130`. These image statements are source checks.

The same probe with vLLM 0.32.0 on one B200 logs `FlashInferCutedslMxfp8LinearKernel` and
`'FLASHINFER_TRTLLM' MxFp8 MoE backend`. This is backend selection only: engine start then failed
while JIT-building FlashInfer's `fused_moe_trtllm_sm100` (gcc internal compiler error; FlashInfer's
precompiled kernels were not installed). In vLLM 0.32.0, `FLASHINFER_TRTLLM` and `DEEPGEMM`
accept only the SM100 family (`is_device_capability_family(100)`), so SM120 GPUs fall back to
weight-only MoE kernels.

No Blackwell MXFP8 MoE lane is offered. On B200, `collect_lane.py` (`QUANT=mxfp8`, no
`MOE_BACKEND`) around the collector's `run_moe_torch` built `ModelOptMxFp8FusedMoE`
(`backend=None`), which selected `MarlinExperts`, not the `FLASHINFER_TRTLLM` backend the probe
selects. Observed differences: the lane run shards experts (moe_tp 4 and 8, moe_ep 4) through the
ModelOpt MoE class, while the probe runs the full model at TP 1. The cause is not yet known, so
those rows would not be shown to describe serving.

## MoE time at the MiniMax-M3 shape on H100

`collect_lane.py` runs the collector's `run_moe_torch` with vLLM 0.32.0, forcing
`moe_backend` to `marlin` or `humming` and building `ModelOptMxFp8Config`. Shape: hidden 6144,
intermediate 3072, 128 experts, top-4; moe_tp 8 and moe_ep 8; balanced and power-law 1.01/1.2
routing; 29 token counts each (`moe_mxfp8_*_h100.csv`, latency in ms). `moe_dtype=fp8_block` is
the collector's case label; the weights are MXFP8. The `none` in `kernel_source` is the
collector's fallback when it finds no backend attribute; the experts class names the lane, and
the collector log shows `wrapper=MarlinExperts`.

moe_tp 8, power-law 1.01, µs (BF16 Triton = the published `h100_sxm/vllm/0.32.0` row; both use
the collector's `run_moe_torch` harness with no explicit L2 flush between CUDA-graph replays, so
initial cache state before warmup is unrecorded in both and ratios are indicative context):

| Tokens | BF16 Triton | MXFP8 Marlin | MXFP8 Humming |
|---|---|---|---|
| 8 | 168 | 108 (0.64x) | 106 (0.63x) |
| 128 | 544 | 304 (0.56x) | 316 (0.58x) |
| 512 | 627 | 433 (0.69x) | 394 (0.63x) |
| 2,048 | 815 | 972 (1.19x) | 668 (0.82x) |
| 8,192 | 1,475 | 2,688 (1.82x) | 1,654 (1.12x) |
| 16,384 | 2,574 | 4,982 (1.94x) | 2,932 (1.14x) |

Across both layouts, all three routings and all 29 token counts, Marlin takes 0.48-0.76x the
BF16 time at 8-512 tokens, 0.58-1.30x at 1-4 and 768-2,048 tokens, and 1.23-2.05x at
3,072-65,536 tokens.
Marlin dequantizes the weights and multiplies in BF16 (kernel design, not profiled here), so
an FP8 tensor-core profile (`fp8_block`) does not describe it.

## Rows

Source: the 2026-12-01 Pages snapshot (`https://ai-dynamo.org/aisim/e2e-accuracy/summary.json`,
campaign run 46626674625, sha256 `e915e2035d99386c61f082f1e81fdc54bd5f6a6f351a686daec865eebb239273`).
All 230 MiniMax-M3-MXFP8 rows failed with `Unsupported quant algorithm: mxfp8`. `rescore.py`
re-resolves the 170 single-node vLLM rows with this branch. The 60 Dynamo rows (B300 26,
GB200 18, GB300 16) are multinode disaggregated runs whose worker fields the snapshot does not
carry, so they are not re-resolved here.

| Rows | main | This branch (`SILICON`, the campaign's database mode) |
|---|---|---|
| H100 33, H200 70 (vLLM) | failed | resolver exclusion (`source_unresolved`): weight-only kernels |
| B200 30, B300 37 (vLLM) | failed | failed: no `fp8_block` MoE rows at this shape |

No row gains a score. Context runs, not changes in this branch (commands under Reproduce):

| Run | TTFT MAPE | TPOT MAPE | Median pred/meas TTFT, TPOT |
|---|---|---|---|
| B200 30 rows, `HYBRID` database mode | 21.7% | 28.8% | 1.11, 1.20 |
| B300 37 rows, `HYBRID` | 70.6% | 27.9% | 1.16, 1.16 |
| H100 33 rows, `HYBRID` `fp8_block` (refusals removed) | 46.6% | 24.8% | 0.53, 0.80 |
| H100 33 rows, the Marlin lane above pinned (refusals removed) | 43.6% | 17.6% | 0.63, 0.83 |

## Reproduce

Run all commands below from the repository root (`E=benchmarks/evidence/vllm-mxfp8-20261202`):

```bash
E=benchmarks/evidence/vllm-mxfp8-20261202
python "$E/m3_probe.py" 2>&1 | grep -E "MXFP8 GEMM|MxFp8 MoE backend"
AISIM_PY="$PWD/python/aisim" QUANT=mxfp8 MOE_BACKEND=marlin OUT=moe.csv \
  CASES='[["fp8_block",6144,3072,4,128,8,1,"MiniMaxAI/MiniMax-M3","power_law",1.01]]' python "$E/collect_lane.py"
python "$E/rescore.py" --summary summary.json --model MiniMaxAI/MiniMax-M3-MXFP8 --gpu h100 --gpu h200 \
  --gpu b200 --gpu b300 --out rows.jsonl
python "$E/rescore.py" --score rows.jsonl
# Context runs (NOT part of this branch).
# Blackwell: the rows command with only --gpu b200 --gpu b300, plus --database-mode HYBRID.
# H100 (requires merging #1094 and modifying code locally: _reject_unmodeled_mxfp8 returning early
# and replacing the resolver's vLLM Hopper refusal with moe_kernel_source = $CTX_PIN, unset: fp8_block):
python "$E/rescore.py" --summary summary.json --model MiniMaxAI/MiniMax-M3-MXFP8 --gpu h100 \
  --database-mode HYBRID --out h100_fp8_block.jsonl
# OVERLAY: the dataset with moe_mxfp8_marlin_h100.csv appended to h100_sxm/moe/vllm/0.32.0
CTX_PIN=vllm_modeloptmxfp8fusedmoe_none_marlinexperts python "$E/rescore.py" --summary summary.json \
  --model MiniMaxAI/MiniMax-M3-MXFP8 --gpu h100 --database-mode HYBRID --systems-root "$OVERLAY" \
  --out h100_marlin.jsonl
```

## Provenance

- Lanes: one H100 80GB HBM3, driver 610.43.02, vLLM 0.32.0, torch 2.13.0, Triton 3.7.1,
  FlashInfer 0.7.0.post1; collector from AISim 96f2dec9 (this branch does not change it).
  Timing is the collector's: CUDA-graph replay, 3 warmups and 6 runs for balanced routing,
  1 and 1 for power-law; single physical rank (`world_size=1, rank=0`) with TP8/EP8 as
  logical sharding (no inter-rank communication timed); cache policy matches the published
  `h100_sxm/vllm/0.32.0` collector harness with no explicit L2 flush between replays (initial
  cache state before the first warmup is unrecorded in both).
- The CSVs are the collector's output with CRLF line endings converted to LF; raw sha256:
  Marlin `9e6d752baec46be61eaefae2be7ec793cbc67f9d0f9d09823e58d853d2e5d3d7`,
  Humming `c17ccd3fb9079a2c69e2522469b5eb03686371e415fa9aabceb4f7388cc13b7c`.
- Raw logs are hashed, not committed (the probe logs carry pod details). Probe: image
  `702c993f9e0139fd35b7155d6ff6b7b26f8f06ae3d7349db9c3d3e8799ad2b98`, 0.32.0
  `cf2e2a8e93765ef98341b61707ce904c7e854dfdbaee2042bd6754434198f822`, B200
  `83efa2633d3dd85df303df7d284b46852118453054084adb077104278ab0328b`; B200 lane run log
  `5c783ccd232321f9d36a29c65b6e4b4882a5d7aa268f4b21d688a5170b947fbc` and CSV
  `8905d05720aae30fb4a1c6f3b66ca26a0f862ecad90414a61533c397ae590569`. Collector: Marlin
  `a5bd792f6d6ba741cdef1a3e25df2827e692550b6bf8b718dd75e02038b4cf3d`, Humming
  `6444d483cbb767674c2319580401be224d6ec68d4cf9702c70603145d8561a24`.
- The committed `collect_lane.py` and `m3_probe.py` are lint-cleaned versions of the scripts
  that produced the data. Re-run on a second H100 pod (driver 595.71.05): the moe_tp 8
  power-law 1.01 Marlin case is 0.997x the committed rows at the median (0.962-1.057x, 29
  points; raw CSV sha256 `f2ab351dc0881fcd433e60c0181d743a0ec2c1822df7bfdf67a51ada6bdef107`), and the
  probe on vLLM 0.32.0 prints the same two lines.
- Context rows: re-run with these commands at 672aa0e7 (H100: merged with #1094 at ebd3cf6a),
  they reproduce the table exactly. Rows sha256 (each row also records its wall time, so a re-run
  hashes differently): Blackwell `e30c272f2bcc6014e37cae4a9d752698842d907569e0c37d59a4b68de5c29991`,
  H100 `fp8_block` `aae87ab575f28054fd62e1d65d0660fcf5506f3defc0b38f6f260c49b9cb2fe7`, H100 Marlin
  `c606a78cbfafc9dfdee8da3783ce6496d89cae2b18403d127cf8cfc0b17028cb`.
- GPU time (declared, from command timestamps): MXFP8 lanes at most 244 s wall on 1 GPU
  (12 cases); probes about 3 minutes each on 1 GPU; the 85 s re-run on 2 GPUs also re-ran a
  gpt-oss case for a separate PR.
