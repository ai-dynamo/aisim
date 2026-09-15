# Qwen3.8 runtime contract audit

Status: exact-source amd64 image verified; 12 B300 native primitive tests passed.
Full-module invocation and model qualification remain pending.
Audit date: 2026-09-14. CPU metadata and a checkpoint-free GPU functional smoke
were executed; no performance campaign or full server was run.

## Fixed inputs and candidate images

- Checkpoint: `RadixArk/Qwen3.8-Flash-Next-NVFP4`, revision
  `7b719225242aacd3dbd3f9407468c2ee9a9d2594`.
- Required SGLang source: `4ccff141dbe992794f9da6c3aa23535b4f72000d`.
- Initial scope: text, no MTP, within-node TP; B300, GB200, GB300.
- Actual installed amd64 SGLang version: `0.0.0.dev1+g4ccff141d`. The pinned source's
  [version loader](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/version.py)
  obtains build/package metadata; a nearby release number is not evidence.

### Selected exact-source images

Registry discovery found `lmsysorg/sglang:dev-cu13-qwen38-next-local`, also
tagged `dev-qwen38-next-local`. Both platform configurations explicitly declare
`4ccff141dbe992794f9da6c3aa23535b4f72000d` in `ai.sglang.build.commit` and
`org.opencontainers.image.revision`. They identify successful
[build run 34109466898](https://github.com/sgl-project/sglang/actions/runs/34109466898),
whose GitHub Actions head SHA independently matches the requested commit.

| Target CPU | Selected manifest digest |
|---|---|
| linux/amd64 (B300) | `sha256:9d278f74612e692c90a7ebbb6eb820eed95e2ffd321e62c75fd94a6141ceef74` |
| linux/arm64 (GB200/GB300) | `sha256:a1e17bbf0e9618364dc6395a4de5f9c3e8dfc9f43d603995b7a6aebc83de6e06` |

Selected manifest-list digest:
`sha256:9d2a843c706c74bc259c0d9abf360551eb2734e1e7d255ab012a6965f10480b6`.
Image configurations were created September 7, 2026. Use digest references for
execution. No source repin is needed. ARM installed metadata and native GPU
module execution remain pending.

### Rejected earlier candidate

The [Docker Hub tag API](https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags/qwen38flashnext)
returned these immutable candidates for `lmsysorg/sglang:qwen38flashnext`:

| Target CPU | Manifest digest |
|---|---|
| linux/amd64 (B300 candidate) | `sha256:55596775c4c77306d19f42f9991add59c53b7ec1cce83b11631486695779b3c2` |
| linux/arm64 (GB200/GB300 candidate) | `sha256:c93d57460ce7fca986c7c8150b5a2231b540ca226d17ef5563ac0dcee506c136` |

Manifest-list digest:
`sha256:5ae5816783d58e2e56e84d2e863f5441425056f500b7fbd7448c4aae017a2521`.
Tag updated `2026-09-03T20:54:46.929131Z`. Platform availability does not
prove kernel compatibility or the required source commit. Verify both images
independently before adopting them.
`docker manifest inspect lmsysorg/sglang:qwen38flashnext` independently returned
the same two platform manifests.

Subsequent OCI labels and both platform BuildKit attestations identify source
`593134d17a6eb0d0fc5f71a970cd2e9dc8e26e8b` and
[build run 33744460271](https://github.com/sgl-project/sglang/actions/runs/33744460271).
That image is not the requested source and is not selected for this campaign.

## Existing evidence and unresolved effective settings

The local validation bundle is
`/Users/simonec/.codex/experiments/qwen38-validation-20260912/`.
Its `results/evidence-discovery.json` records raw artifact hashes and IDs from
[InferenceX run 33039186365](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/33039186365/attempts/1).
The concurrency-one server log starts on August 27, before the current tag
update. Neither today's digest nor today's package version identifies that run.

| Contract | Existing B300 log | Required next evidence |
|---|---|---|
| Source/package | Mutable image tag only | Installed metadata and source identity for each digest |
| PLE | `ple_offload_embedding=True` | Actual pinned/file/resident storage and gather/prefetch boundary; boolean alone is insufficient |
| SSM | `mamba_ssm_dtype='bfloat16'` | Confirm actual allocated dtype; propagate serving override into predictor |
| Quantization | `modelopt_fp4`, KV `auto` | Actual routed/shared/QSA/GDN/HC/PLE/KV dtypes |
| Graphs | Prefill disabled; decode config full, max batch 1 | No-MTP graph captures and padding tiers for each cell |
| Overlap | Scheduler overlap enabled; single/two-batch overlap disabled | QSA indexer overlap and PLE prefetch behavior at each graph/token shape |
| Speculation | EAGLE, 3 steps, 4 draft tokens | Explicit effective disabled setting for no-MTP campaign |
| Topology | TP1/EP1/PP1, one node | Actual GPU topology and supported TP/EP for each target |
| Scheduler | Chunk 16384, page 64, max running 2, static fraction 0.8 | Freeze effective limits/cache state per workload cell |
| FPM | Forward-pass metrics disabled | Enabled, complete rank/step observations with verified timing boundary |

These five historical MTP points remain excluded from no-MTP accuracy scoring.
The earlier catalog audit found no matching FPM observations and no GB200/GB300
E2E points; see the [validation report](qwen38-flash-next-validation.md).

The pinned [model source](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/models/qwen4_exp.py)
enables QSA indexer overlap only with an alternate stream, graph capture mode,
and fewer than 1024 hidden-state tokens. Offloaded PLE defaults to a pinned
backend when its backend config is absent; a file backend is also supported.
The source rejects PLE with two-batch overlap. These source rules guide the
smoke; they do not establish what the candidate images actually executed.

## Resolution commands

Read current registry metadata without pulling a container:

```sh
curl -fsSL https://hub.docker.com/v2/repositories/lmsysorg/sglang/tags/qwen38flashnext \
  | jq '{name,digest,last_updated,images:[.images[]|{architecture,os,digest,status}]}'
```

Inside each selected image on a matching CPU host, record installed identity:

```sh
python -c 'import importlib.metadata as m, platform, sglang; d=m.distribution("sglang"); print(platform.machine()); print(d.version); print(sglang.__file__); print(d.read_text("direct_url.json"))'
python -m pip show sglang sgl-kernel torch flashinfer-python
python -m sglang.launch_server --help
```

If `direct_url.json` lacks a commit, inspect the image build provenance or its
source checkout. Do not treat an absent Git directory as matching the target.
The source checkout, when present, can be checked with `git rev-parse HEAD`
and `git status --short` from that directory. Preserve patch hashes as needed.

Before a later smoke, inspect that image's help and pinned server-argument
source for the supported flags, then save the full effective `ServerArgs` log.
Confirm disabled speculation, explicit PLE mode, allocated state/KV dtypes,
graph captures, overlap and instrumented forward-pass fields. Runtime logs must
also establish actual attention/MoE kernel selection and memory capacity.

## Collection gate

AIC-1981 remains incomplete until source/package identity, effective no-MTP
settings and native QSA/HC/PLE invocation are verified on the selected images.
Then run the B300 producer smoke, collect missing operation data, and validate
held-out FPM steps before E2E replay comparisons. GB200 and GB300 each require
their own platform smoke and measurements. No numerical acceptance threshold
has been specified; report errors and coverage without declaring a pass.

## Available compute and next action

On September 14, SSH to `aws-pdx-slurm-2-login-02.nvidia.com` succeeded.
Personal storage is
`/lustre/fsw/portfolios/coreai/projects/coreai_comparch_lights-out-inf/users/simonec`.
Live Slurm showed six idle B300 nodes with eight GPUs each, four idle CPU
nodes, and no user jobs. Account `coreai_comparch_lights-out-inf` has the
`cpu-datamover` and `normal` QOS values. No image or model directories were
found under that personal storage within three directory levels.

The exact amd64 image was imported on a CPU data-mover allocation using:

```sh
srun -N1 -A coreai_comparch_lights-out-inf -p cpu_datamover \
  --qos=cpu-datamover --cpus-per-task=8 --time=01:00:00 --pty bash
```

The input was
`docker://lmsysorg/sglang@sha256:9d278f74612e692c90a7ebbb6eb820eed95e2ffd321e62c75fd94a6141ceef74`
and the output is `images/qwen38-4ccff141-cu13-amd64.sqsh` under the personal
storage root, 31,590,383,616 bytes.

Import step `3266.0` failed at overlay mount because its temporary extraction
directory was on Lustre. Retry `3266.5` reused all cached layers and succeeded
with exit `0:0` using the cluster-configured `/raid/enroot/tmp` on local ext4.
Durable image, registry cache and configuration remain in personal Lustre.
The original command then automatically retried the unsupported extraction.
After the corrected image and CPU preflight succeeded, task-owned allocation
`3266` was cancelled to stop that redundant import. Its cancellation is separate
from successful image step `3266.5`. Logs and cached layers remain available.
Do not repeat the unsupported Lustre temporary-directory override.

CPU-only Pyxis preflight job `3271` completed with exit `0:0` in 50 seconds.
It read package metadata and source AST signatures, without importing CUDA
model modules or constructing GPU state:

| Installed package | Version |
|---|---|
| SGLang | `0.0.0.dev1+g4ccff141d` |
| sglang-kernel | `0.4.6.post1` |
| PyTorch | `2.13.0+cu130` |
| FlashInfer | `0.6.17` |

`SGLANG_BUILD_COMMIT` matches the required revision. SHA-256 hashes of the
installed `qwen4_exp.py`, `hyperconnection.py`, `qsa_indexer.py` and
`linear/gdn_backend.py` match the pinned upstream source byte-for-byte.
Installed source root: `/sgl-workspace/sglang/python/sglang`.

Confirmed boundaries are `Qwen4ExpAttentionDecoderLayer.self_attention`,
`GatedResidual.mix`/`combine`, and `Qwen4ExpPLELayer.forward` with a native
`_prepare_ple_batch` result. AST signatures establish interface shape, not GPU
execution or actual MoE/GDN dispatcher selection. The consumer now supports
explicitly typed GDN rows, but the collector remains FP32-only pending producer
work; existing FP32-state data cannot qualify BF16 serving. See the
[persisted dtype contract](qwen38-capacity-contract.md#persisted-gdn-state-precision).

Logs under personal storage `results/qwen38-runtime-20260914/`:
`import-3266.log`, `import-3266-retry.log`, and `preflight-3271.log`.
The preflight log retains package identities, full signatures and source hashes.

No matching checkpoint was found in the documented shared tree search
(`shared/`, depth four); existing Qwen3.5 artifacts are a different model.
No checkpoint download was started. Next: resolve the exact checkpoint snapshot,
review runtime/collector boundary requirements, then run a bounded GPU functional
smoke with explicit no-MTP, PLE mode, state precision and graph/overlap settings.

Teleport lists `dynamo-gcp-dev-02` and `dynamo-aws-gb300`; their contexts are
not configured locally. Hardware, namespace, model storage and quota still need
live verification before ARM deployment. The read-only listing emitted an
automatic browser-auth notice; no explicit login command or browser flow was
initiated. B300 access requires no additional human input for the next step.

## Full-server smoke proposal for review

### Completed checkpoint-free primitive smoke

Slurm job `3295` ran on `pool0-0004`, with one NVIDIA B300 SXM6 AC,
275040 MiB memory, driver `580.126.09`, compute capability `(10, 3)`, and
the verified image. It ran these existing pinned native tests without weights:

```sh
python -m pytest -q -p no:cacheprovider \
  test/registered/kernels/ops/embeddings/test_qwen4_ple_offload.py::test_qwen4_ple_pinned_gather_tp1 \
  test/registered/kernels/ops/attention/test_qsa_indexer.py::test_decode_selection_equivalent \
  test/registered/kernels/test_qwen4_ple_fusion.py
```

Result: **12 passed**, 16 warnings, 64.96 seconds of pytest execution.
Slurm reports `COMPLETED`, exit `0:0`, elapsed 1 minute 41 seconds. The GPU
allocation ended and the user's queue was empty after reconciliation.
Warnings concerned pytest's absent asyncio option/plugin and upstream deprecated
APIs. Save them as environment evidence; no test was skipped or failed.
This verifies selected native primitives, not full self-attention, HC composition,
PLE prefetch critical-path timing, or latency accuracy. Logs and JUnit results
are `native-smoke-3295.log` and `native-smoke-3295.xml` in the result directory.

### Proposed full server

The exact Hugging Face revision is public and ungated: 419 files totaling
135,253,622,894 bytes (about 126 GiB), including 206 safetensors files totaling
135,195,303,851 bytes. PLE shards account for 51,200,267,901 bytes. These are
manifest sizes, not an estimate from parameter count. No weights were downloaded.
The shared filesystem reports ample free space. Read-only `lfs quota` queries
for user `simonec` and group `dip` report zero quota/limit values for blocks and
inodes (no configured user/group limits); `lfs project -d` reports project ID 0.
This does not establish a reservation or approval to download the snapshot.

The plan's `docs/src/snippets/configs/Qwen/qwen3.8-flash-next.jsx` URL returns
404 at the pinned revision. Use the verified
[native model source](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/models/qwen4_exp.py)
and [server argument definitions](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/srt/server_args.py)
for this custom functional smoke. Neither link is a measured deployment recipe.

After quota/storage review, download the exact snapshot on a CPU data mover to
personal `models/Qwen3.8-Flash-Next-NVFP4-7b719225`, preserving all model and
tokenizer files. Proposed server allocation: one B300, 30 minutes, the verified
image, and personal storage mounted at `/workspace`. First check image CLI help.

```sh
python -m sglang.launch_server \
  --model-path /workspace/models/Qwen3.8-Flash-Next-NVFP4-7b719225 \
  --tp-size 1 --ep-size 1 \
  --quantization modelopt_fp4 \
  --mamba-ssm-dtype bfloat16 \
  --no-ple-offload-embedding \
  --cuda-graph-backend-prefill disabled \
  --cuda-graph-backend-decode disabled \
  --context-length 2048 --max-total-tokens 4096 \
  --max-running-requests 4 --max-mamba-cache-size 16 \
  --mem-fraction-static 0.8 --enable-forward-pass-metrics \
  --host 127.0.0.1 --port 30000
```

This proposes resident PLE and eager execution. No speculation flags are passed;
require effective `speculative_algorithm=None` in the log before sending work.
Capture effective arguments, selected kernels and state/KV dtypes, allocated
memory/capacity, and one 128-token prompt with eight requested output tokens.
Require successful generation and complete step observations; this functional
smoke has no latency acceptance threshold. Offload, graph capture, overlap and
TP2/4/8 remain separate follow-up cells. Do not launch this full-server proposal
until its weights/storage and runtime review are complete.

## Runtime decisions for review

**Status: proposed choices below are pending user review.** The completed
primitive tests do not approve the next composite smoke or a measurement campaign.

| Decision | Recommendation | Evidence required from the run |
|---|---|---|
| Next scope | Synthetic composite smoke first, one B300, 15 minutes | Real native QSA, HC and PLE calls; finite outputs and correct shapes |
| Placement | Resident PLE | Actual device table allocation and effective offload disabled |
| Precision | Checkpoint component precision; BF16 GDN SSM state | Allocated state dtype and selected quantization implementations |
| Parallelism | TP1/EP1/PP1 initially | Effective topology and one visible GPU |
| Graphs/overlap | Eager first; indexer overlap inactive | Effective graph settings and selected QSA execution path |
| Speculation | No MTP | Effective `speculative_algorithm=None` |
| GDN backend | Keep runtime default selection and record it | Actual prefill/decode dispatcher and state dtype, independently |

### Synthetic composite option

The pinned `DummyModelLoader` skips weight downloads and initializes model
weights locally. Stage only exact config and required quantization metadata;
use `--load-format dummy --skip-tokenizer-init` and send token IDs directly.
The pinned config parser supports nested `text_config` updates. Proposed override:

```json
{"text_config":{"num_hidden_layers":4,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"ngram_vocab_size_base":1024}}
```

This retains hidden/head/expert geometry, HC, PLE at layer 2 and QSA at layer 4,
while reducing layer count and PLE table size. Use the resident/BF16/eager/no-MTP
settings above, a 128-token input and eight requested output tokens with EOS
ignored. Instrument actual `self_attention`, HC `mix`/`combine`, and PLE
`forward` invocation; let the native scheduler build request/KV/PLE metadata.
Do not replace those structures with fabricated stand-ins.

The harness is not yet written. Dummy NVFP4 post-load initialization must be
tested, and a successful synthetic run would not validate real checkpoint
weights, full-size memory capacity, PLE access distribution or model accuracy.
No 135.25 GB weight download is needed for this option.

### Real checkpoint and later measurement gate

The real-checkpoint proposal above remains a separate pending choice. It requires
the exact 135.25 GB snapshot, full 48-layer execution and actual PLE table size.
The synthetic result cannot substitute for that functional check.

Before collecting performance data, review the effective runtime manifest and
native module boundaries, then freeze system/topology, precision, graph/padding,
overlap, PLE placement and workload cells. GDN default dispatch may choose BF16
FlashInfer; existing collector GDN rows are FP32-state-only and cannot qualify
that path. The consumer and explicit dtype logging contract are implemented;
public collector execution remains FP32-only until native BF16 producer paths
are verified. Do not force FP32 merely to match existing data.

After those choices and collector contracts are approved, run producer smokes,
collect required operation data, and score independent FPM steps first. E2E
replay TTFT/TPOT follows with matched real serving measurements. No numerical
pass is available until accuracy thresholds and required coverage are specified.
