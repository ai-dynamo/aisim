# Qwen3.8-Flash-Next capacity inputs

Supply physical allocation counts when comparing AISimulate with the pinned
SGLang runtime. Counts are per rank and include reserved slots.

Set optional `mamba_ssm_dtype` (`float32`, `bfloat16`, or `float16`) to the
effective serving state precision. An explicit value overrides checkpoint
metadata; omission preserves checkpoint/default resolution. It flows through
ModelConfig, compile, native EngineConfig.extra, memory and replay, and changes
engine cache identity. No ambient environment variable is consulted. Explicit
precision disables naive memory fallback. Runtime kernel/data coverage must
match the selected precision; this option alone does not establish accuracy.

## Persisted GDN state precision

The GDN consumer accepts optional Parquet column `mamba_ssm_dtype`, with exact
values `float32`, `bfloat16`, or `float16`. Missing columns retain historical
FP32 identity; present null or invalid values fail closed. Recurrence/scan
lookup and donor precedence are independent for each dtype. Causal convolution
does not consume recurrence state, so those rows share a dtype-independent key.
The existing untyped raw GDN view exposes FP32 recurrence and shared convolution
only; it does not merge typed BF16/FP16 recurrence into legacy keys.

SGLang SM-major-10 BF16 decode still requires its physical FlashInfer alias,
now explicitly labelled BF16. A kernel name alone never establishes precision.
Missing typed data follows the existing mode-specific miss/fallback behavior;
it cannot borrow FP32 recurrence measurements.

This is consumer readiness, not producer completion: the collector still
rejects non-FP32 GDN cases until its runtime invocation, persisted column and
provenance are implemented and verified. No measured BF16 rows were added.

## Physical capacity

| Input | Meaning | If omitted |
|---|---|---|
| `qwen_mamba_state_slots` | Allocated GDN and PLE state slots: effective `max_mamba_cache_size + 1` | One GDN/PLE slot |
| `qwen_qsa_request_slots` | QSA pending-ring slots: `req_to_token_pool.req_to_token.shape[0]` | One QSA request slot |
| `qwen_qsa_page_size` | Runtime full-KV page size; supply with QSA request slots | No page padding or rounding |

The Mamba state count is independent of scheduler batch size and QSA request
slots. It can be supplied without the QSA pair. All counts must be positive
integers; `qwen_mamba_state_slots` fits an unsigned 32-bit integer. Explicit
pool inputs require the Qwen3.8 family and disable naive fallback.

Python `estimate_kv_cache`, `estimate_num_gpu_blocks`, and
`KVCacheEstimator.from_request` accept these keywords. The replay capacity
arguments and AIC timing-model configuration accept the same names. Native
`EngineConfig.extra` accepts their decimal string values, for example:

```json
{
  "qwen_ple_placement": "pinned",
  "qwen_mamba_state_slots": "1025",
  "qwen_qsa_request_slots": "257",
  "qwen_qsa_page_size": "64"
}
```

These values illustrate the input format; obtain actual counts from the runtime.
The explicit inverse subtracts the GDN/PLE state cost multiplied by Mamba slots,
the QSA pending-state cost multiplied by QSA slots, and one full/compressed KV
padding page. Remaining capacity is rounded down to whole runtime pages.
Changing slot counts affects capacity, not forward-pass timing or checkpoint
weights. Per-sequence memory queries retain their existing one-request meaning.

## Source basis and qualification limits

Source pin: SGLang `4ccff141dbe992794f9da6c3aa23535b4f72000d`.

- [Mamba budget allocation](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/mem_cache/kv_cache_configurator.py#L2029)
  reserves `K + 1` physical Mamba slots. Radix caching and extra-buffer policy
  can make K larger than the running-request limit.
- [PLE pool construction](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/mem_cache/memory_pool.py#L1285)
  uses the same K for PLE short-convolution and N-gram history pools.
- [PLE state allocation](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/mem_cache/ple_state_pool.py)
  includes padding: this checkpoint has 184,320 BF16 convolution bytes plus
  16 history bytes per state slot, independently of TP.

This models persistent GDN recurrence/convolution and PLE side states for the
existing text, no-MTP, PP1 scope. Effective SSM dtype must still match the
predictor's resolved model dtype. Speculative intermediate buffers, ReplaySSM
rings, INT8 checkpoint pools, allocator metadata, and offload staging/graph
buffers are not added by this slot count. PLE with INT8 Mamba checkpoints is
rejected by the pinned runtime. Actual image metadata, buffer shapes, memory
reservations and silicon measurements remain necessary for qualification.
