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
- the draft-extend CUDA graph's framework kernels that no module table
  covers (the capture of the extend's QSA top-k rows that the draft decodes
  reuse, the logits row gathers and softcap, copies) and its idle gaps;
- `nextn - 1` single-token draft decodes at `batch` tokens, whose QSA reads
  the selection the draft extend captured and skips the indexer (role
  `mtp_draft`), and the draft-decode graph's framework kernels (the selection
  lookup that replaces the indexer, the top-1 draft sampling, input and buffer
  copies) and idle gaps.

The prefill adds one draft extend over the prompt. Each MTP forward also runs
the shared token embedding and its all-reduce and two pre-fusion norms. The
MTP layer's weights and its KV cache are counted; the embedding and LM head
are shared with the target and counted once.

On SGLang 0.5.23 two parts of the draft rounds are nsys-measured per-SKU op
constants, not table rows (seed-42 AgentX nsys of SGLang serving):

- **Framework kernels and idle gaps**, per replay of the draft-extend graph
  and of the draft-decode graph: the exclusive time of the kernels no module
  op covers plus the idle time inside the graph window, minus the model's own
  small ops of that kind. Kernels inside a MoE block belong to the MoE op and
  are not counted. Measured at `nextn` 3; another `nextn`, another SGLang
  version or an unmeasured GPU or TP size counts the framework kernels instead
  (26 per draft extend, 8 at `nextn` 1 when SGLang skips the top-k capture, 8
  per draft decode) at `mem_empirical_constant_latency`.
- **The draft decode's QSA call apart from its projection GEMMs** (sparse
  attention over the captured selection, K/V preparation, Q/K norm with RoPE,
  output gate, draft-graph QSA metadata), per decode and layer, linear in the
  draft's requests within each GPU's measured range and held at its ends
  outside. The projection GEMMs come from the GEMM table. The collector cannot
  time this call on its own: it runs only inside the draft worker, on the
  selection its draft extend captured. Without a measured cell the draft
  decode reads the target decode rows at a context of at most
  `indexer_budget`, which still hold the indexer stage the draft skips.

| System | TP | Draft extend graph (us) | Draft decode graph (us, both decodes) | Draft QSA attention (us per decode: base + per request, requests) |
| --- | --- | --- | --- | --- |
| `b200_sxm` | 1 | 67.7 | 94.9 | 14.02 + 1.268 r, 3-9 |
| `b200_sxm` | 2 | 64.1 | 86.2 | 15.73 + 0.192 r, 2-4 |
| `b300_sxm` | 1 | 78.2 | 105.1 | 8.14 + 1.809 r, 9-12 |
| `b300_sxm` | 4 | 85.5 | 101.5 | 12.86, 1 |
| `gb300` | 1 | 63.8 | 72.9 | 16.47, 2 |
| `h200_sxm` | 2 | 92.7 | 128.0 | 47.23 + 1.035 r, 7-14 |
| `h200_sxm` | 4 | 99.8 | 138.3 | 45.66 + 1.194 r, 7-10 |

Cells not in the table are unmeasured, and each is labelled in the code:

- GB300 TP4 (the nsys capture hangs on GB300) takes the GB300 TP1 graph terms
  plus the TP>1 increment measured on B300 (TP4 minus TP1: +7.3 us per draft
  extend graph, -3.6 us per draft decode graph), so 71.1 and 69.3 us, and the
  GB300 TP1 draft QSA attention (16.47 us): where TP sizes share measured rows
  the attention does not change with TP (H200 TP2 and TP4).
- Every other unmeasured GPU and TP counts its framework kernels.

Both are reported with source `estimated`.

The **target-verify CUDA graph** has the same kind of term, once per verify
forward (`generation_verify_graph`): the exclusive time of the framework
kernels no module op covers plus the idle time inside the graph window, minus
the model's own small ops of that kind (embedding, norms; about 150 us), from
the same captures. It is nearly flat in batch within each measured range. On
SGLang 0.5.23 at `nextn` 3 only; elsewhere the verify forward has no such term.

| System | TP | Verify graph (us per replay) | Batch range |
| --- | --- | --- | --- |
| `b200_sxm` | 1 | 291.3 | 3-9 (407-430 at 7-9 in one capture; open) |
| `b200_sxm` | 2 | 290.3 | 2-4 |
| `b300_sxm` | 1 | 453.8 | 9-12 |
| `b300_sxm` | 4 | 258.9 | 1 |
| `gb300` | 1 | 267.1 | 2 |
| `gb300` | 4 | 267.1 | unmeasured: the GB300 TP1 value |
| `h200_sxm` | 2 | 926.9 | 7-14 |
| `h200_sxm` | 4 | 1008.2 | 7-10 |

## Prefill host floor

SGLang runs an MTP prefill (target extend and draft prefill) as a breakable
CUDA graph with about 1,500-1,850 eager kernel launches between the graph
segments, so a short prefill waits on the host. The last prefill op is a
host floor `H`: the launches per prefill forward times the host time of one
launch. Both were measured on SGLang v0.5.23 for each system and TP/EP size
(on B200, B300 and GB300 a forward below 128 new tokens per request makes
about 180 fewer launches; the H200 count does not change). The H200 host
times are upper bounds: there the GPU is busy about half of the wall.
The engine prices the prefill as `max(G + 0.162 H, H)`, where `G` is the GPU
time of the other prefill ops; the floor op reports the difference from `G`.
A host-bound prefill hides its GPU work behind the launches. A GPU-bound one
leaves 0.162 of the host time exposed: measured as `(W - G) / H` (FPM wall,
nsys GPU busy) on the TP1 benchmark shapes with `G > H`, 512 new tokens x 4
requests on B200 and B300 TP1 (0.164 and 0.160). The value rests on those 2
shapes of 2 GPUs, B300 being the cleaner point; per-GPU values follow from
more GPU-bound shapes.

| System | TP / EP | Launches (< 128 / >= 128 tokens) | Host us per launch |
| --- | --- | --- | --- |
| `b200_sxm` | 1 / 1 | 1511 / 1695 | 20.7 |
| `b200_sxm` | 2 / 1 | 1632 / 1816 | 22.7 |
| `b300_sxm` | 1 / 1 | 1575 / 1759 | 23.9 |
| `b300_sxm` | 4 / 4 | 1660 / 1844 | 26.7 |
| `gb300` | 1 / 1 | 1539 / 1723 | 34.5 |
| `gb300` | 4 / 4 | 1663 / 1847 | 37.3 |
| `h200_sxm` | 2 / 2 | 1469 | 25.75 |
| `h200_sxm` | 4 / 4 | 1469 | 28.6 |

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
