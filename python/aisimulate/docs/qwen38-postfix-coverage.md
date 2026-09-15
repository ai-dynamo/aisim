# Qwen3.8-Flash post-fix coverage probe

## Scope and identity

CPU-only diagnostic run on 2026-09-14 against commit
`a46d4f34b297341c8f16ee419eb8e724ce189a54`. Native extension SHA256:
`4d5251b4c0559c16205c0a1cf481b1daf519e265bb74aa85ee9016f2d4f81e10`.
No rebuild, GPU measurement, or performance-data change was made.

Isolated evidence: `/Users/simonec/.codex/experiments/qwen38-postfix-20260914.xLSajd/`.
The earlier `qwen38-validation-20260912` experiment is unchanged.
The new directory contains `probe.py`, `op_coverage.py`, and `results/` manifests,
full query descriptors, failures, candidate-source provenance, and replay spec.
Historical measurement discovery was reused, not refreshed.

Checkpoint: `RadixArk/Qwen3.8-Flash-Next-NVFP4` revision
`7b719225242aacd3dbd3f9407468c2ee9a9d2594`; target SGLang source
`4ccff141dbe992794f9da6c3aa23535b4f72000d`.
Diagnostic database `sglang/0.5.17` is **not** the runtime branch version.
Systems: `b300_sxm`, `gb200`, `gb300`; TP 2/4/8, PP1, attention DP1,
MoE TP1/EP=TP, nextn0, resident PLE. Grace TP8 is synthetic; node feasibility
and runtime image identity are not qualified.

## Outcomes

| Check | Returned | Failed |
| --- | ---: | ---: |
| Public compile | 9 | 0 |
| Native FPM construction | 9 | 0 |
| Native memory | 9 | 0 |
| SOL whole-model steps | 45 | 0 |
| SILICON whole-model steps | 0 | 45 |
| HYBRID whole-model steps | 0 | 45 |
| Actual engine replay | 0 | 9 |

Replay now reaches missing PLE data rather than losing its placement argument.
There are **zero measured pairs**: no FPM MAPE, TTFT/TPOT error, or accuracy claim.
FPM coverage remains a gate before measured E2E qualification.

The B300 TP8 mixed-step SOL diagnostic now contains context and decode QSA
exactly once. At decode KV 193/16513/131201, decode QSA is
0.042163/0.183340/0.183340 ms, while context QSA stays 0.028616 ms.
The saturation follows the sparse budget; these are analytical predictions.
The memory cross-check returns 13056 bytes/token = 12288 full KV + 768
compressed K, with 12384 pending K/RoPE bytes per request slot. This does not
qualify allocator capacity, page padding, GDN pools, or PLE state pools; see
[runtime contract](qwen38-runtime-contract.md).

## Coverage ledger

The per-operation audit bypasses the first whole-model failure. Counts below
are identical for each system, across all three TP values and five workloads.

| Variant | Returned | Missing |
| --- | ---: | ---: |
| GEMM | 114 | 0 |
| Elementwise | 48 | 0 |
| CustomAllReduce | 45 | 0 |
| GDN | 30 | 0 |
| MoE dispatch | 30 | 0 |
| Embedding / P2P | 15 / 15 | 0 |
| HC | 0 | 30 |
| PLE / QSA | 0 | 15 / 15 |
| MoE / decode overlap containing MoE | 0 | 18 / 12 |

Total: 891 returned and 270 failed operation queries. Returned labels include
189 `empirical`, 612 `silicon`, and 90 `sol`; SILICON mode does not mean every
returned operation is a measured row. Query provenance was unavailable here.
`admitted-source-provenance.json` records candidate sources, not exact winning
rows. Loading unrelated MLA fallback tables during catalog inspection is not
evidence of Qwen reuse. Successful queries still need source/shape/dispatch
qualification before claiming measured coverage.

## Collector physical keys needed

Use the recorded `op_spec` plus `engine_query` in `op-coverage-rows.json`, not
just the model name. All four missing families occur on all three systems.

| Family | Structural contract |
| --- | --- |
| QSA | hidden2560, heads24/KV2, head_dim256, TP2/4/8; replicated indexer heads4/KV1/dim128, budget2048, compression4; BF16 projection and KV; context/eager/serial versus generation/cuda_graph/auto |
| HC | mix and combine; hidden2560, streams4, lowrank320, BF16; eager and cuda_graph |
| PLE | context and generation, TP2/4/8, hidden/embedding2560, ngram3, heads_per_ngram8, padded_vocab320001536, conv4, table float8_e4m3fn, resident, prefetch none; eager/context and cuda_graph/generation |
| MoE | NVFP4, power_law_1.2, topk10, experts512, hidden2560, intermediate640, MoE TP1, EP2/4/8; gated, EPLB disabled; verify effective runtime backend |

Probe query coordinates `(batch, s, prefix)` are context `(1,128,0)`,
`(1,4096,0)`, `(1,128,4096)` and generation `(16,130,0)`, `(16,32770,0)`.
Context `s` is new tokens, with prefix separate. These are a diagnostic grid,
not a sufficient production interpolation envelope. Collect representative
matched shapes plus required boundaries after fixing runtime dispatch identity.
Decode overlap failures are the nested MoE key, not a fifth missing table.

For AIC-1982..1985, retain hardware/topology, exact runtime commit/image digest,
effective graph/overlap/backend, rank ownership, and physical tensor dimensions.
PLE nonresident placements require separate measurements and residency/prefetch
metadata; resident rows cannot qualify them. Record actual QSA slots/page size
separately from GDN/PLE pool capacity and dtype. Do not substitute generic
attention, DeepSeek sparse attention, or fabricated rows for these missing keys.
