# Qwen3.8-Flash-Next NVFP4 support proposal

Status: the public-API, mixed-step routing, and QSA projection/cache defects
identified in the first audit are repaired. Producer qualification and matched
GPU measurements remain open. See [the validation report](qwen38-flash-next-validation.md)
and [runtime contract audit](qwen38-runtime-contract.md).

Implemented on `simonec/qwen38-flash-next`:

- distinct config/family parsing and text-only SGLang model construction;
- QSA, Qwen gated-residual, and PLE Python/Rust operation contracts;
- Rust table loading, interpolation, resident-PLE SOL, typed misses, table
  views, bincode round trips, and Python pickle support;
- checkpoint-accurate routed-expert NVFP4 versus BF16 QSA/GDN/HC/shared/KV
  precision, explicit PLE placement, and PLE/KV/recurrent-state memory;
- model, import, single-oracle, table-view, and Rust wire tests.

The checkpoint config is intentionally not vendored. Its model card delegates
to the Qwen Community License 1.0, whose compatibility with this distribution
has not been approved. Online/local config loading remains available.

## Pinned target

- AISimulate: `7dbd110f6459f012d284fdb3080214b6ba204e6e`.
- Runtime: SGLang `qwen4-main-squashed` at
  `4ccff141dbe992794f9da6c3aa23535b4f72000d`. The latest stable release,
  v0.5.19, does not include `Qwen4ExpForConditionalGeneration`.
- Checkpoint: `RadixArk/Qwen3.8-Flash-Next-NVFP4` at
  `7b719225242aacd3dbd3f9407468c2ee9a9d2594`, matching the official datacenter
  NVFP4 recipe. The NVIDIA mixed-precision export is a separate artifact.
- Systems: `b300_sxm`, `gb200`, `gb300`. Initial scope is text inference,
  no MTP, TP within one node, with checkpoint-native precision. Resolve the
  effective PLE placement explicitly; do not assume NVFP4 makes all weights FP4.
- Pin each runtime image by digest and record its actual package version and
  source commit before collection. Never publish branch data as stock v0.5.19.

Sources inspected on 2026-09-11:

- [SGLang model implementation](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/models/qwen4_exp.py)
- [SGLang deployment recipe](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx)
- [Checkpoint config](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/blob/7b719225242aacd3dbd3f9407468c2ee9a9d2594/config.json)
- [QSA profile](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/layers/attention/qsa/config.py)
- [Hyper-connection implementation](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/layers/hyperconnection.py)

## Required model behavior

The checkpoint declares 48 layers: 36 GDN and 12 compressed-QSA layers.
Hidden size is 2560; each MoE layer has 512 routed experts, top-k 10,
intermediate size 640 and a shared expert of size 640. GDN has 16 key and
48 value heads, each dimension 128, with convolution width 4. Full attention
has 24 query heads, two KV heads and dimension 256. Its separate QSA indexer
has four query heads, one KV head, dimension 128, compression ratio 4 and a
2048-token selection budget.

Every attention and MLP block uses Qwen gated hyper-connections (four residual
streams, low-rank width 320); the final mixer has no combine operation.
PLE is present at one-based layer 2, with n-gram size 3, eight heads per n-gram,
embedding width 2560 and convolution width 4. Its large embedding table and
state need explicit host/device accounting. Checkpoint exclusions preserve
BF16 attention, GDN, shared experts and hyper-connections; routed experts use
NVFP4 and the PLE table has its own precision policy.

The implementation should register a distinct family and reuse existing GDN,
MoE, GEMM and communication contracts only after matching the serving kernels.
It must not map QSA to dense attention, Qwen gated residuals to DeepSeek MHC,
or ignore the PLE table/state. QSA retains full KV plus compressed indexer state;
the 2048-token selection budget is not a cap on allocated KV memory.

## Explicit PLE placement in public APIs

Pass `qwen_ple_placement="resident"`, `"pinned"`, or `"file"` to
`compile_engine`, `build_model_config`, `estimate_kv_cache`, or
`estimate_num_gpu_blocks`. There is no implicit placement default.
Native `RustForwardPassPerfModel.from_native` inputs carry the same setting in
`extra: {"qwen_ple_placement": "resident"}`; the Rust `AicEngineBuilder`
also exposes `.qwen_ple_placement("resident")`.

For engine replay, set `qwen_ple_placement` in the AIC timing provider's
`config`, or use `aic_qwen_ple_placement` in flat engine arguments. Both timing
construction and inferred KV capacity receive the setting. Placement is part
of compiled engine metadata and the model handle cache identity.

Successful construction does not establish offload timing coverage. Pinned and
file placement still require measured PLE data; resident SOL is diagnostic only.

For physical QSA capacity, supply both `qwen_qsa_request_slots` (including
reserved slot zero) and `qwen_qsa_page_size` (full-KV page size). These optional
integer arguments reach core memory APIs and replay timing-provider `config`
or flat engine arguments. The Rust memory request accepts their decimal strings
in `EngineConfig.extra`. They reserve pending rings and a cache padding page,
then round capacity down to whole pages. Omission preserves the legacy
one-request estimate. Independent `qwen_mamba_state_slots` now budgets physical
GDN/PLE pools; see the [capacity contract](qwen38-capacity-contract.md).
These explicit inputs still require matched runtime counts and dtype before
claiming complete serving-memory fidelity.

## Existing data audit

Direct Parquet inspection of SGLang 0.5.14 and 0.5.17 tables found:

| System | MoE `(2560, 640, topk=10, experts=512)` | GDN at hidden 2560 / conv 4 / head dim 128 |
|---|---|---|
| B300 | No exact structural rows | Existing rows are Qwen3.5-4B, global K/V heads 16/32, not 16/48 |
| GB200 | No exact structural rows | Same mismatch |
| GB300 | No exact structural rows | Same mismatch |

This is a structural row audit, not a completed engine-query audit. Earlier
versions and cross-backend donors still require resolver/kernel-identity checks.
GEMM and communication reuse remain unqualified. No QSA, Qwen gated-residual,
or PLE table contract exists in the inspected op catalog.

## Approved consumer data contracts

Add three module-level table contracts. All retain standard framework, version,
device, op name, actual kernel source, latency units and collection sidecars.
Workload dimensions interpolate only inside matching structural/precision/runtime
buckets; unmatched categorical keys produce a typed silicon miss.

| Proposed table | Measurement boundary | Lookup identity beyond standard provenance |
|---|---|---|
| `qwen_qsa_perf.parquet` | Full `self_attention`: QKV and output projections, indexer/compression/top-k, sparse attention, norm/RoPE/gate, including the runtime's indexer overlap; excludes hyper-connections and TP all-reduce | phase, batch size, query length, KV length, hidden size, Q/KV heads, head dim, TP, indexer heads/dim/budget/compression, projection/KV dtype, CUDA-graph/overlap mode |
| `qwen_hc_perf.parquet` | GatedResidual mix or combine, including its internal low-rank projections and fused norms/gates | stage (mix/combine), token count, hidden size, stream count, low-rank width, dtype, graph mode |
| `qwen_ple_perf.parquet` | PLE hash/gather, projections, norms, gating and short convolution; includes embedding communication | phase, batch/query length, TP, hidden/embedding width, n-gram geometry and padded vocab, conv width, table dtype, placement, graph/prefetch mode |

PLE offload needs a measured critical-path boundary: record gather/prefetch and
dependent compute separately when overlap is enabled, so the model can represent
the actual dependency. Do not sum overlapped wall times or count transfer twice.
The first vertical slice may use an explicit resident-table mode, but it must not
claim default/offloaded coverage until that path is represented and measured.
The final PLE column layout should be pinned by a serving trace before implementation.

Coordinated consumers/producers:

- Collector: new module invocations, backend registry, `PerfFile`, op catalog,
  base/model cases, provenance and runtime pins.
- Python: `PerfDataFilename`, typed descriptors and table views, `_to_opspec`,
  family construction/config parsing and weights/KV/recurrent/PLE memory.
- Rust: appended op variants and wire fixtures, table loaders, lookup/dispatch,
  typed misses, source resolution and module weight/state accounting.
- Tests/docs: collector physical-key tests, Rust oracle and spec round trips,
  single-oracle inventories, model graph/memory tests and support qualification.

Existing schemas and unrelated collector executor behavior stay unchanged.
The explicit implementation request approved these consumer contracts. The
Collector producer entries remain unregistered until the branch runtime has a
digest, actual package version, and validated native module invocation. This
keeps the scheduler from producing data under the stock v0.5.19 identity.

## Collection and validation sequence

1. Finish checkpoint/license provenance and runtime digest/version resolution.
   Include required notices before adding upstream config fixtures or adapted code.
2. Implement one complete module/consumer slice and prove native input/metadata
   parity against the pinned SGLang runtime. Register the family only when its
   graph includes QSA, hyper-connections and PLE with correct memory accounting.
3. Generate plans for existing MoE/GDN missing shapes and new modules. Start with
   one small prefill/decode case on B300; use each system's own measurements.
4. Run within-node TP cases supported by both head geometry and runtime. Include
   short/long KV, chunked prefill with nonzero prefixes and decode batches.
   Freeze concrete grids from the collector recipes before scheduling the sweep.
5. Finalize Parquet plus sidecars, then run SILICON predictions with full donor
   provenance. Qualify every requested system independently.
6. Validate matched forward-pass measurements and report accuracy; serving/E2E
   claims require additional serving measurements. Keep MTP and multimodal scope
   explicit. Publishing data or opening a data PR is a separate action.

Access check: B300 Slurm storage is accessible and idle GPU nodes were visible.
Teleport lists development clusters `dynamo-gcp-dev-02` and `dynamo-aws-gb300`;
their node hardware, available quotas, storage and images still need inspection.
No GPU jobs, image imports, model downloads, data publication or code commits
were performed during this audit.
