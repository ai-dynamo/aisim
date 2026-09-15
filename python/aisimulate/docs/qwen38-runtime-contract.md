# Qwen3.8 runtime contract audit

Status: candidate images resolved; runtime qualification and collection pending.
Audit date: 2026-09-14. This records source inspection and existing evidence;
no container or GPU workload was launched.

## Fixed inputs and candidate images

- Checkpoint: `RadixArk/Qwen3.8-Flash-Next-NVFP4`, revision
  `7b719225242aacd3dbd3f9407468c2ee9a9d2594`.
- Required SGLang source: `4ccff141dbe992794f9da6c3aa23535b4f72000d`.
- Initial scope: text, no MTP, within-node TP; B300, GB200, GB300.
- Actual installed SGLang version: unknown. The pinned source's
  [version loader](https://github.com/sgl-project/sglang/blob/4ccff141dbe992794f9da6c3aa23535b4f72000d/python/sglang/version.py)
  obtains build/package metadata; a nearby release number is not evidence.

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
