# Gemma 4 31B-it hybrid-SWA KV capacity evidence

Raw vLLM startup logs (hash-identified; keep both files in this directory):

| File | Model | SHA-256 |
| --- | --- | --- |
| `gemma-4-31b-it-logs.txt` | `google/gemma-4-31B-it` | `6a1d29c833d456d2b4b6256fcc1097b093260d00396175b5cc3d7fcacccfe486` |
| `gemma-4-31b-it-nvfp4-logs.txt` | `nvidia/Gemma-4-31B-IT-NVFP4` | `5003b172eb2012d1381d33eddaff6f214f3d556459feb51be495ebebec9665e0` |

Machine-readable records:

- [`summary.json`](summary.json) — measured vs estimate residuals
- [`calculation.json`](calculation.json) — estimate inputs, assumptions, reproduce steps

Git revision for the re-run below: `1722b7eca39bef09cd04e4fb10018c50327d99d9`.
Raw logs must be present in this directory (SHA-256 above) for residual tests.

## Calculation inputs (re-run)

| Field | Value | Status |
| --- | --- | --- |
| `max_model_len` | 262144 | from logs (`Using max model len 262144`) |
| `max_num_batched_tokens` | 8192 | from logs (chunked prefill) |
| `kv_block_size` | 16 | **assumption** (not printed in these startup logs) |
| cache / KV dtype | BF16 for AISim estimate | **assumption**; logs print `kv_cache_dtype=auto` |
| container image | — | **unavailable** (not retained) |
| dataset revision | n/a | startup KV profile, not a dataset |

## Measured vs AISim (BF16 SlidingWindowSpec, assumed block=16)

| Log / model | Available KV (log) | Measured tokens | AISim estimate | Residual |
| --- | ---: | ---: | ---: | ---: |
| Google BF16 log, **NVIDIA geometry proxy** | 64.68 GiB | 626,949 | 626,971 | +22 |
| NVIDIA NVFP4 log + packaged checkpoint | 103.92 GiB | 1,007,303 | 1,007,341 | +38 |

The first residual is **not** Google-checkpoint validation: there is no packaged
`google/gemma-4-31B-it` config; the estimate uses `nvidia/Gemma-4-31B-IT-NVFP4`
text geometry against the Google startup available-KV budget.

## NVFP4 before/after (same checkpoint, BF16, budget, context, block)

| Path | Tokens |
| --- | ---: |
| Pre-change idealized `get_kvcache_max_tokens` | 1,351,860 |
| Revised SlidingWindowSpec `get_kvcache_batch_capacity` | 1,007,341 |

Commands and PR-table comparison: [`calculation.json`](calculation.json)
`nvfp4_before_after_same_inputs`. PR-table 2,389,106 → 997,237 used a different
ConfigIQ available-KV budget than the measured 103.92 GiB log.

HF `quantization_config.kv_cache_scheme` for the NVFP4 checkpoint is
`{"type":"float","num_bits":8}` and still maps to `kv_cache_quant_algo=fp8` in
`aisim_core.sdk.utils._infer_quantization_fields`. The measured log prints
`kv_cache_dtype=auto`; the token/budget ratio matches BF16, not FP8.

## Gaps

- Exact ConfigIQ/AISim POST bodies (`model_config` JSON) were not retained with
  these logs; estimates were re-run from the packaged checkpoint + fields above.
- Packaged configs set `num_kv_shared_layers: 0`, so shared-layer owner counting
  has no numeric before/after on supported checkpoints.
