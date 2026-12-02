<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Qwen3.8-Flash-Next text modeling

`Qwen4ExpForConditionalGeneration` (`qwen4_exp`) is modeled for SGLang
v0.5.23 ([`297e54fd105e974cdf401e5b4d20253a22c16f90`](https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90))
with attention TP, MoE TP or EP over the same ranks, DP=PP=CP=1 and the
standard local-expert MoE. The checkpoints are gated under the Qwen Community
License and are not bundled: pass a local directory or a Hugging Face path.

| Checkpoint | Revision | Routed experts | MTP experts |
| --- | --- | --- | --- |
| `Qwen/Qwen3.8-Flash-Next-FP8` | `7fb48d708ca6cd8eeed8f4db0433be18af96984f` | FP8 block 128 | FP8 block |
| `RadixArk/Qwen3.8-Flash-Next-NVFP4` | `7b719225242aacd3dbd3f9407468c2ee9a9d2594` | NVFP4 | BF16 |
| `nvidia/Qwen3.8-Flash-Next-NVFP4` | `fc694b54fb0174e0913e6adf86691ef85a4ead47` | NVFP4 | FP8 block |

Attention, Gated DeltaNet (GDN), shared-expert, router and hyper-connection
projections are BF16 in all three; AISim rejects a projection precision
override. The PLE n-gram table is FP8 E4M3.

## Layer stack

The 48 decoder layers alternate three GDN layers with one QSA layer. The GDN
and MoE blocks are Qwen3.5's (`QWEN35` family operations). Qwen3.8 differs in
four places:

| Component | Execution boundary | Data |
| --- | --- | --- |
| QSA attention | One `self_attention` call: fused QKV and output-gate projection, Q/K norm and partial RoPE, the replicated indexer (Q/K projection, compressed-key update, block top-k of `indexer_budget` tokens), sparse GQA attention and `o_proj`. The TP all-reduce is a separate operation. | `qwen38_module_perf.parquet`, component `qsa` |
| Hyper-connections | A read (`mix`) and a write (`combine`) around every attention, GDN and MLP block, plus one final `mix`. With attention DP, CP and expert parallelism all at 1, a write can hand the next read its norm (`combine_and_normalize`, `mix_prenormed`), except around the PLE layer and at the stack's first read. SGLang takes that fused pair only for one BF16 row on SM10x (the side-stream gate path); every other shape runs the plain calls, and AISim resolves the role per query. | `mhc_module_perf.parquet` rows with `architecture: Qwen4ExpForConditionalGeneration` |
| PLE | The forward of each `ple_layer_ids` layer on gathered n-gram rows: projections, grouped norms, gate and the dilated short convolution. Under TP the vocabulary-sharded gather is all-reduced first (a separate all-reduce operation). | `qwen38_module_perf.parquet`, component `ple` |
| Norms | The per-layer RMSNorms of Qwen3.5 live inside the hyper-connections and are not priced separately. | — |

The QSA and PLE tables are read only from the exact runtime version: earlier
versions, declared donors and other backends are not admitted. `SILICON`
requires rows for each operation's key; `HYBRID` prices a missing key at its
analytical bound, labeled `sol`; `EMPIRICAL` is unsupported. Within a key,
utilization is interpolated over the measured batch, prefix and work axes.

SGLang offloads the PLE table to pinned host memory for a BF16 model on CUDA
and prefetches the next PLE layer's rows on a side stream during the previous
layer. AISim does not price that gather and keeps the table out of device
weights (`ple_host_table_bytes()` reports the per-rank host bytes).

## Deployment overrides

AISim reads two serving choices from the text config, the way SGLang resolves
them:

| Serving flag | Config field AISim reads | Default |
| --- | --- | --- |
| `--ple-offload-embedding` / `--no-ple-offload-embedding`, `--ple-offload-backend` | `ple_offload_embedding` (`false` = resident table), `ple_offload_backend` (`pinned` or `file`) — SGLang writes both onto the text config at load | pinned |
| `--mamba-ssm-dtype` | `mamba_ssm_dtype` (`text_config` first, then the root) | checkpoint value |

To model a deployment that overrides them, for example BF16 SSM state on
Blackwell or a resident PLE table, point `model` at a local copy of the
checkpoint config with those fields set.

## MTP (NEXTN)

With `nextn > 0` the generation graph adds the MTP head explicitly instead of
Qwen3.5's uniform `(nextn + L) / L` scaling. Each speculative round prices:

- the target layers at the engine's verify width `batch * (nextn + 1)`;
- one draft extend of the MTP layer (input fusion, hyper-connections, a QSA
  layer that runs the indexer, the MoE block) at the verify width, with LM-head
  logits for one token per request;
- the 26 framework kernels of the draft-extend CUDA graph that no module
  table covers (the capture of the extend's QSA top-k rows that the draft
  decodes reuse, the logits row gathers and softcap, copies), each at the
  system's `mem_empirical_constant_latency`. That constant prices these
  graph-replayed kernels about 20 us high per round on B200 and GB300 TP1.
  At `nextn` 1 there are no draft decodes and SGLang skips the 18 top-k
  capture kernels, so 8 remain (not measured);
- `nextn - 1` single-token draft decodes at `batch` tokens, whose QSA reads
  the selection the draft extend captured and skips the indexer (role
  `mtp_draft`), plus 8 framework kernels per decode (the top-1 draft sampling
  and input and buffer copies) at the same constant latency.

The prefill adds one draft extend over the prompt. Each MTP forward also runs
the shared token embedding and its all-reduce and two pre-fusion norms. The
MTP layer's weights and its KV cache are counted; the embedding and LM head
are shared with the target and counted once.

SGLang runs the `mtp_draft` QSA call only inside the draft worker, so the
collector cannot time it on its own. When the table has no `mtp_draft` rows,
the draft decode reads the target decode rows of the same geometry at a
context of at most `indexer_budget`. The draft attends a selection of about
that size at any context, and a target row there scores nothing in the
indexer. On top, it adds the selection lookup that replaces the indexer: 10
launch-bound kernels on the side stream at the constant latency, minus the
q/k/v projection they overlap. The result is reported with source
`estimated`.

## Prefill host floor

SGLang runs an MTP prefill (target extend and draft prefill) as a breakable
CUDA graph with about 1,500-1,850 eager kernel launches between the graph
segments, so a short prefill waits on the host. The last prefill op is a
host floor `H`: the launches per prefill forward times the host time of one
launch. Both were measured on SGLang v0.5.23 for each system and TP/EP size
(on B200, B300 and GB300 a forward below 128 new tokens per request makes
about 180 fewer launches; the H200 count does not change). The host time of
one launch is the FPM wall divided by the launches, median over the
single-request benchmark shapes (32, 128 and 512 new tokens) that are
host-bound, with the GPU busy under half the forward in at least half of
their forwards. Single-request shapes are used because serving prefills
are 92 % single-request (AgentX seed 7, 18 serving points: 91.9 % one
request, 7.0 % two, of 12,308 prefill forwards). B300 TP4/EP4 has no host-bound shape, as rank 0's
GPU spins in collectives on every shape, so it takes the median of all its
shapes. The H200 values rest on one 128-token shape per cell whose GPU is
busy for about half of the wall, so they are upper bounds.
The engine prices the prefill as `max(G + 0.182 H, H)`, where `G` is the GPU
time of the other prefill ops; the floor op reports the difference from `G`.
A host-bound prefill hides its GPU work behind the launches. A GPU-bound one
leaves 0.182 of the host time exposed: measured as `(W - G) / H` (FPM wall,
nsys kernel union on rank 0) on 12 GPU-bound TP1 benchmark shapes, 2048 and
4096 new tokens x 1 and 2 requests. The per-GPU medians are close (B200
0.174, B300 0.185, GB300 0.177), so one value serves every GPU; 0.182 is the
mean of the 12 shapes. TP>1 shapes are left out because rank 0's GPU spins in
collectives there, so its busy time is not compute. H200 has no TP1 serving
cell and uses the same value.

| System | TP / EP | Launches (< 128 / >= 128 tokens) | Host us per launch | Shapes used |
| --- | --- | --- | --- | --- |
| `b200_sxm` | 1 / 1 | 1511 / 1695 | 20.4 | single-request, host-bound |
| `b200_sxm` | 2 / 1 | 1632 / 1816 | 25.0 | single-request, host-bound |
| `b300_sxm` | 1 / 1 | 1575 / 1759 | 23.8 | single-request, host-bound |
| `b300_sxm` | 4 / 4 | 1660 / 1844 | 26.7 | all (none host-bound) |
| `gb300` | 1 / 1 | 1539 / 1723 | 34.5 | single-request, host-bound |
| `gb300` | 4 / 4 | 1663 / 1847 | 37.3 | single-request, host-bound |
| `h200_sxm` | 2 / 2 | 1469 | 25.9 | single-request, host-bound (upper bound) |
| `h200_sxm` | 4 / 4 | 1469 | 28.5 | single-request, host-bound (upper bound) |

The per-shape measurements and the script that recomputes this table and
the exposed share are in
[`benchmarks/evidence/qwen38-prefill-host-floor/`](../../../benchmarks/evidence/qwen38-prefill-host-floor/README.md).

Any other system, TP/EP size or SGLang version, and a prefill without MTP,
get no floor. The agg estimator's composed steps pay the floor of their
prefill, computed on the prefill-only GPU time, with or without decode
requests (SGLang MTP runs the eager prefill and the graphed decode as
separate forwards). Such a composed step still prices its decode requests at
their marginal cost inside the prefill forward, not as a separate graphed
decode forward, so it is a lower bound at more than one request. A
forward-pass rank that mixes prefill and decode prices no floor; SGLang MTP
never schedules one. AFD rejects it. The calibration ran single-request
forwards without a cached prefix, so the 128-token switch is applied to the
new tokens per request. On B200 TP2 a two-request forward makes about 105
fewer launches; the single-request count is used.

## Memory

Per token, each QSA layer (and the MTP layer when `nextn > 0`) stores full K/V
for its rank's KV heads plus one compressed indexer key per
`indexer_compress_ratio` tokens. Each request also holds the GDN recurrent and
convolution state (in the checkpoint's `mamba_ssm_dtype`), the PLE
convolution state and n-gram context, and the QSA pending-key ring. Speculative
GDN verification buffers are not counted. The vision tower is loaded for
text-only serving unless the checkpoint is language-model-only, so its weights
are resident.

## Limits

- Text only; the vision tower contributes memory, not timing.
- `--qsa-indexer-dtype` is not expressible: AISim models the BF16 indexer.
  The deployment overrides above are config fields, not yet canonical
  configuration fields.
- Unset GDN kernel lanes resolve SGLang's defaults for the system and the SSM
  dtype, assuming SGLang's default chunked prefill size and CUDA 13 on SM10x
  (see [Linear-attention kernel lanes](../configuration.md#linear-attention-kernel-lanes)).
  Model a deployment that passes `--linear-attn-prefill-backend` or
  `--linear-attn-decode-backend` with `linear_attention_prefill_backend` or
  `linear_attention_decode_backend`.
- `--linear-attn-verify-backend` and `--enable-linear-replayssm-spec` map to
  `linear_attention_verify_backend` and `linear_attention_replayssm_spec`,
  which are carried and rendered but not yet priced: GDN verification uses the
  decode lane and the recurrent verify.
- QSA and GDN verification are priced as `nextn + 1` decode tokens per request;
  their shared-KV verify kernels have no width channel.
- Accuracy has not been measured.
