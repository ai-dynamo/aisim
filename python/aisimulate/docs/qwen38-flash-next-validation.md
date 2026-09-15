# Qwen3.8-Flash-Next implementation validation

Status: **initial defects repaired; FPM and E2E accuracy pending evidence**.

## Repair verification, 2026-09-14

CPU regression tests cover public PLE compilation/native FPM construction,
memory and replay forwarding, placement-aware handle caching, mixed QSA phase
routing, replicated Q+K indexer geometry, and compressed-K/pending-state bytes.
Explicit QSA physical request slots and page size reach memory and replay
capacity estimation. Independent physical GDN/PLE state counts are now supported
through `qwen_mamba_state_slots`; see the [capacity contract](qwen38-capacity-contract.md)
for defaults and remaining runtime-qualification limits.

These tests use an authored synthetic architecture fixture, not a vendored
checkpoint config. Runtime image candidates are documented in the
[runtime audit](qwen38-runtime-contract.md); their effective source/package
identity and settings still require verification. Missing operation measurements
and matched no-MTP FPM/E2E evidence remain open. No accuracy score is claimed.

Final verification after rebuilding the native extension:

- 101 Qwen model, public API, and memory tests passed.
- 84 import, single-oracle, and operation-wire contract tests passed.
- 65 replay/AIC wrapper tests passed.
- 24 focused Rust builder, forwarding, mixed-step, operator/table, and wire
  tests passed, plus one enforced native-memory integration regression.
- Packaged legal files, changed-file Ruff, repository formatting, and changed
  CODEOWNERS coverage passed. Full Ruff reports 92 existing import-order issues
  outside this change; the changed Python files pass.

Built with `uv sync --project python/aisimulate --extra dev
--reinstall-package aisimulate`. Native artifact SHA256:
`4d5251b4c0559c16205c0a1cf481b1daf519e265bb74aa85ee9016f2d4f81e10`.
The replay regression uses actual inferred memory capacity and stops after
model compilation; it does not substitute fabricated module timings.

## Original failure evidence, 2026-09-12

The sections below preserve the original audit and its before-repair artifacts.
Their constructor failures describe that earlier implementation, not the repaired
public paths. They superseded the earlier consumer-complete claim.

## Scope and evidence

- AISimulate base: `7dbd110f6459f012d284fdb3080214b6ba204e6e`, with the uncommitted
  Qwen implementation. Per-file and native-library hashes are in the local manifest.
- Checkpoint: `RadixArk/Qwen3.8-Flash-Next-NVFP4` at
  `7b719225242aacd3dbd3f9407468c2ee9a9d2594`. Tests load the actual cached config;
  they do not mock model metadata or vendor the checkpoint config.
- Target runtime source: SGLang `4ccff141dbe992794f9da6c3aa23535b4f72000d`.
  No runtime was launched. Image digest and measured effective settings are unresolved.
- Diagnostic cells: B300, GB200, GB300; TP2/4/8, PP1, attention-DP1,
  MoE-TP1/EP=TP, no MTP, resident PLE. These are synthetic engine probes, not a
  claim that every topology fits one node on the corresponding hardware.
- Diagnostic data slot: SGLang `0.5.17`; it is not the branch runtime's version.
  No prediction from this slot is presented as a matched silicon comparison.
- No numerical acceptance threshold was supplied. No measured/predicted pairs
  are eligible, so FPM, TTFT and TPOT MAPE are unavailable, not zero.

## FPM first: readiness results

| Probe | Returned | Failed | Meaning |
|---|---:|---:|---|
| Public `compile_engine` | 0 | 9 | Required PLE placement cannot reach the model |
| Public native FPM constructor | 0 | 9 | Same failure, including with placement in `EngineConfig.extra` |
| Direct-spec SOL, five workloads per cell | 45 | 0 | Diagnostic execution only; no accuracy evidence |
| Direct-spec SILICON, same workloads | 0 | 45 | Missing Qwen PLE module data |
| Direct-spec HYBRID, same workloads | 0 | 45 | Same typed miss; no qualified fallback |

The five workloads cover short/long prefill, prefill with a nonzero prefix,
and short/long decode. Public-constructor failures happen before scoring.
Direct specs explicitly bypass the constructor to inspect downstream behavior.

### P1: required placement is unreachable from public predictors

`Qwen38FlashNextModel.__init__` requires `ModelConfig.qwen_ple_placement`.
`compile_engine`, `build_model_config`, the Rust engine-build request, and native
memory construction do not carry it. Thus a valid checkpoint fails with:

```text
Qwen3.8-Flash-Next requires qwen_ple_placement to be explicitly set to 'resident', 'pinned', or 'file'
```

Repair must carry this explicit setting through public FPM, replay and memory
inputs, compilation and relevant cache identities. Merely constructing a model
directly in a unit test does not cover those callers.

### P1: mixed steps lose decode QSA work

The new modules are named `context_qsa_module` and `generation_qsa_module`.
The mixed-step engine recognizes only literal `context_attention` and
`generation_attention` names for its attention passes. Context QSA therefore
runs in the combined shared-work pass as one prefill request; generation QSA
never runs in the decode-attention pass. Both the replay mixed path and the
telemetry mixed path use this classification.

At B300/TP8/SOL, hold 128 prefill tokens and 16 decode requests fixed:

| Decode KV used by mixed-step API | Mixed total (ms) | Context QSA in shared pass (ms) | Decode-attention contribution (ms) |
|---:|---:|---:|---:|
| 193 | 1.908921682 | 0.026396210 | 0 |
| 16,513 | 1.908921682 | 0.026396210 | 0 |
| 131,201 | 1.908921682 | 0.026396210 | 0 |

This is a routing reproducer, not a silicon error score. Repair needs an explicit
composition contract for the fused QSA module, whose projections are inside the
measurement boundary. Renaming it without checking double counting is insufficient.

### P2: QSA indexer projection and TP accounting differ from runtime

The pinned SGLang indexer declares a `ReplicatedLinear` projection with output
width `(indexer_n_heads + indexer_kv_heads) * indexer_head_dim`: Q+K, no V.
The new Rust operator uses TP-divided head counts and a Q+2KV width. At TP8,
the indexer projection width is modeled as 384 instead of 640; the indexer
query-head count used in SOL is one instead of four. At TP1 the erroneous V
term instead adds a nonexistent projection. Weight estimates and SOL-based
interpolation/extrapolation consequently use the wrong geometry.

Source: [QSAIndexer at the pinned revision](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/layers/attention/qsa/qsa_indexer.py#L70).

### P2: compressed QSA memory counts a nonexistent V and omits pending state

The runtime allocates compressed index keys only, plus a per-request pending-key
ring and shared RoPE coordinates. The model counts compressed K+V and has no
pending-ring term. For TP8/BF16 and 12 QSA layers:

- Full KV: 12,288 bytes/token/rank.
- Compressed index K: 768 bytes/token/rank.
- Correct token-linear subtotal: 13,056 bytes, versus 13,824 implemented.
- Missing pending K/RoPE state: 12,384 bytes/request slot/rank, before reserved
  slots and page padding. GDN and PLE state are separate existing terms.

This changes capacity, queueing and recomputation behavior in E2E. The existing
test asserts the incorrect 13,824-byte value and needs an independent source-based
expectation when repaired.

Source: [QSATokenToKVPool at the pinned revision](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/mem_cache/qsa_kv_pool.py#L39).

## E2E next: readiness and measurement matching

Native memory estimation failed for all nine diagnostic cells. The public
`EngineReplayRunnerFactory` path also failed for all nine with the same placement
error, even when fixed KV capacity was supplied to isolate timing construction.
The E2E functional spec is saved; no request metrics were produced.

The FPM dataset catalog at `664e813143ab3f52608fd6bb4b11a7c2d838dc34` contains
zero Qwen3.8-Flash-Next configurations. InferenceX was inspected at
`900f1989d777abb2c1753e8cfe2241371551158e`, including its published API and raw
artifacts from [B300 run 33039186365](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/33039186365/attempts/1).
That run used source `7caed5a556ee1ae97f072328fb2c1befa338caa4`.

Five B300/NVFP4/SGLang points exist at concurrency 1/4/8/12/16, all TP1 with
MTP. All five are explicitly excluded from this no-MTP comparison. The downloaded
concurrency-one server log confirms speculative EAGLE with three steps, PLE
offload enabled, BF16 SSM state, and forward-pass metrics disabled. The image tag
is `lmsysorg/sglang:qwen38flashnext`; its tag alone does not pin the runtime.
No GB200/GB300 points appeared in the queried published model response.

The API's missing speculation field was not treated as speculation disabled;
raw aggregates and logs establish the actual setting. These artifacts provide
recipe discovery, but neither matching no-MTP E2E truth nor FPM step observations.

## Artifacts and next execution

Local bundle: `/Users/simonec/.codex/experiments/qwen38-validation-20260912/`.

- `probe.py`: reproducible public-constructor, direct-spec, mixed-step and replay probes.
- `results/manifest.json`: checkout/config/native hashes, workload and database identity.
- `results/preflight-results.json`: all 171 diagnostic outcomes, including failures.
- `results/mixed-step-reproducer.json`: per-op values and phase contributions.
- `results/memory-crosscheck.json`: implemented and runtime-derived byte accounting.
- `results/e2e-functional-spec.json`: isolated replay-construction experiment.
- `results/evidence-discovery.json`: artifact IDs/hashes, exclusion reasons and logged settings.
- `results/score-status.json`: unavailable accuracy metrics and zero eligible pairs.
- `inferencex/`: five raw aggregates and concurrency-one server/benchmark logs.

Reproduce using the worktree's Python:

```sh
python/aisimulate/.venv/bin/python \
  /Users/simonec/.codex/experiments/qwen38-validation-20260912/probe.py \
  --checkout /Users/simonec/codex-projects/aisimulate-qwen38-flash-next \
  --model-config-dir /Users/simonec/.cache/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/7b719225242aacd3dbd3f9407468c2ee9a9d2594 \
  --output /Users/simonec/.codex/experiments/qwen38-validation-20260912/results
```

B300 Slurm access was verified; 12 idle GPU nodes and no user jobs were visible.
No GPU jobs were submitted: deterministic predictor failures need repair before
an accuracy campaign can evaluate this implementation. After repair, resolve the
runtime digest and actual PLE/SSM/graph settings, collect missing module data and
independent no-MTP step observations, score FPM, then run matched E2E points.
Retain current results as the before-repair evidence. No accuracy plots can be
produced until measured/predicted pairs exist.

## QSA geometry and memory repair (2026-09-14)

The implementation now uses a replicated 640-wide Q+K indexer projection at
TP1/2/4/8, including all four query heads in the SOL calculation. Compressed
index caches contain BF16 K only, independently of the full KV dtype. Pending
keys add 12,288 bytes per request and shared three-axis RoPE adds 96 bytes.
The TP8 token-linear subtotal is now 13,056 bytes; fixed per-request memory
includes the additional 12,384 bytes. These changes follow the pinned indexer
and pool sources linked above; no upstream source or config fixture was copied.

The memory APIs now accept paired `qwen_qsa_request_slots` and
`qwen_qsa_page_size` inputs. Supply the physical request count (including reserved
slot zero) and actual full-KV page size. The inverse reserves every QSA pending
ring plus one full/compressed padding page and rounds capacity to whole pages.
For Rust/native E2E, pass these as decimal strings in `EngineConfig.extra`.
Without both inputs, the previous one-request elastic-pool estimate remains.
Explicit layout cannot silently fall back to the naive estimator.

The runtime obtains the ring count from `req_to_token_pool.req_to_token.shape[0]`
([allocator source](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/mem_cache/kv_cache_configurator.py#L1578));
it must not be inferred from scheduler batch size. This makes the QSA pool
allocation explicit. A subsequent repair adds independent `qwen_mamba_state_slots`
for GDN/PLE persistent pools, retaining one slot only when omitted; see the
[capacity contract](qwen38-capacity-contract.md). Total runtime capacity remains
unqualified until counts, dtype and other reservations are matched.
No GPU accuracy evidence is claimed.
