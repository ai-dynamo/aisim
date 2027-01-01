<!--
SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
# Introduction
Data collection is a standalone process for collecting the database for aiconfigurator. By default, you don't have to collect the data by yourself.
Small versions of database will not introduce huge perf difference. Say, you can use 1.0.0rc3 data of trtllm on h200_sxm and deploy the generated
configs with Dynamo + trtllm 1.0.0rc4 worker.

If you want to go through the process, you can try belowing commands. However, you need to prepare the env by yourself such as installing a specific trtllm version.
This process is not well verified, you need to debug sometimes.

For a framework-version or GPU-platform upgrade, follow the
[Collector Upgrade Playbook](../../../docs/perf-model/collector/upgrade.md).
The repo-tracked [`aisim-onboard-op-data-collect`](../../../.agents/skills/aisim-onboard-op-data-collect/SKILL.md)
skill applies that workflow during long, resumable collection runs.
SGLang 0.5.14 Hopper/Blackwell follow-up work must also consult the
platform alignment ledger, a local campaign record kept outside the repo
(`docs/perf_database/sglang-0.5.14-hopper-blackwell-ledger.md` in the
campaign workspace).

# Optional model-owned long-context coverage

Normal collection retains the shared grid and model geometry coverage. Add
`--include-long-context` to collect the additional correlated points declared
on selected model rows; it defaults to off. A model selection or
`--model-cases-full` is required. Existing long-context points in the normal
shared module grid remain enabled.

```bash
python collect.py --backend sglang --model-path zai-org/GLM-5.2 --ops dsa_generation_module --include-long-context
python collect.py --backend sglang --model-cases-full --sm 103 --plan-only --include-long-context
```

The optional points reuse the native geometry, actual projection precision and
existing framework dispatch. Model context limits validate declarations; they
do not automatically request every length or batch. Workers receive explicit
points and retain grouped setup. No environment switch changes their rows.
`--plan-only` reports the selected mode and hashes its actual case list. Use
separate checkpoint/output roots for before/after cost experiments; changing a
group's point list changes its existing task ID and can repeat its older points
on resume, while preventing newly added points from being skipped.

Native Kimi K3.1 checkpoints keep a `.json.output-owner` record beside each
producer checkpoint. Keep it with the checkpoint when moving a shard: it binds
the output root by relative path and gives pending publication receipts a stable
checkpoint identity across container mounts. Reusing that checkpoint directory
for a different output root is rejected before collection and finalization.
An existing checkpoint without an owner record cannot be attributed safely;
preserve its files for manual recovery, or start a new collection with fresh
checkpoint and output roots. A campaign marks a native shard complete only when
its phase Parquet has committed `collection_meta.yaml` provenance with a matching
row count; a missing record remains incomplete even after a zero-work resume.

See [the declaration fields](cases/README.md#optional-long-context-points) and
[coverage rationale](cases/README.md#choosing-coverage). Collection-cost
estimates count setup changes, point preparation, warmup/capture and timed
forwards; scheduler wait and GPU allocation overhead are excluded.

Kimi-K3 adds no optional MLA long-context points yet: pinned vLLM 0.30.0
[`MultiHeadLatentAttention`](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/vllm/models/kimi_k3/nvidia/mla.py#L136)
uses NoPE and fused cache operations that the existing generic DeepSeek module
does not reproduce. A native adapter needs cache registration/binding, absorbed
weight processing, forward/metadata and FP8 policy support, plus a consumer
review of its output-gate timing boundary and silicon qualification. See the
[deferred extension](cases/README.md#deferred-kimi-k3-mla-extension).
Normal coverage and independent KDA width additions remain enabled; the missing
native long-context route is an unmeasured gap, not zero collection cost.

Follow the [benchmark guidelines](../../../docs/perf-model/collector/README.md#benchmark-guidelines)
for settings, workload, warmup, boundaries, ranks, GPU time and provenance.

# Preparation

SGLang 0.5.14 standalone MLA rows distinguish kernel compute from KV storage.
On B200/B300, `trtllm_mla` quantizes Q/K/V internally when the KV cache is FP8,
so those rows use `mla_dtype=fp8, kv_cache_dtype=fp8`. On H200, the absorbed
576-dimensional FA3 path uses BF16 compute, including when KV storage is FP8.
BF16 inputs to the collector do not determine the kernel's compute precision.
Compute-precision labels are restricted to the audited `trtllm_mla`, `fa3`,
and `triton` backends; an unknown backend raises instead of receiving a BF16 label.
Legacy Blackwell rows labeled `bfloat16/fp8` need fresh measurements with the
correct label; do not copy their timings into a second precision key.

Before collecting the data, make sure you own the whole node and no interfierence happens.
Next, please enable persistent-mode and lock frequency of the node. Make sure the cooling system of the node is working well.
```bash
sudo nvidia-smi -pm 1
```
```bash
sudo nvidia-smi -ac yyy,xxx
```
xxx, yyy frequency can be queried by nvidia-smi -q -i 0, refer to the Max Clocks part, xxx is SM frequency, yyy is Memory frequency.
A script to set frequency:
```
#!/bin/bash

# Run nvidia-smi query and extract SM and Memory frequencies from Max Clocks
sm_freq=$(nvidia-smi -q -i 0 | grep -A 4 "Max Clocks" | grep "SM " | grep -o "[0-9]\+ MHz" | grep -o "[0-9]\+")
mem_freq=$(nvidia-smi -q -i 0 | grep -A 4 "Max Clocks" | grep "Memory " | grep -o "[0-9]\+ MHz" | grep -o "[0-9]\+")

# Check if frequencies were successfully extracted
if [ -z "$sm_freq" ] || [ -z "$mem_freq" ]; then
    echo "Error: Could not extract SM or Memory frequency from Max Clocks."
    exit 1
fi

# Generate the command
echo "sudo nvidia-smi -ac $mem_freq,$sm_freq"
```
Prepare a clean env with the target framework and nccl lib installed.

# Collect comm data
```bash
export PATH=$PATH:${NCCL_TEST_BIN_PATH}/
network/collect_comm.sh #all_reduce data will be collected using default trtllm backend
network/collect_comm.sh --all_reduce_backend vllm #all_reduce data will be collected using vllm backend
network/collect_comm.sh --all_reduce_backend vllm --device xpu #all_reduce data will be collected using vllm backend on XPU
```
Today we only collect intra-node comm. This script will collect custom allreduce data for trtllm within a node.
It will also collect nccl allreduce, all_gather, all2all, reduce_scatter using nccl.
The standalone scripts stage `nccl_perf.txt`, `oneccl_perf.txt`, and
`custom_allreduce_perf.txt`. Collector finalization converts accepted output
to parquet under
`python/aisim/src/aisim_core/systems/data/<system>/comm/<backend>/<version>/`.

# Model-centric cases and healing runs

TRT-LLM MoE workers refuse a case before module allocation when its local
resident expert weights alone exceed live device capacity. This lower bound
accounts for gated/non-gated matrices and TP/EP sharding; passing it does not
establish room for scales, inputs, outputs, graph buffers or native workspace.
Those later allocation failures remain recorded failures rather than hidden
shape exclusions. Plans remain independent of device memory.

The model-centric case layer (introduced as "collector v2") is how collection
coverage is declared, and it is unchanged under Collector V3 — V3 adds
op-centric *management* on top (per-family runtime pins, provenance sidecars,
declared reuse), it does not replace how cases are declared or healed. A healing run collects
cases for a specific model/GPU pair instead of running every op bucket and
hoping the support matrix improves. Use `--model-cases-full` when you want
the case YAML to define a full model-centric run. Omitting all model-case
flags runs the backend registry directly without a model-centric case plan.

```bash
# Heal one model on one GPU type.
python3 collect.py --backend sglang \
  --model-path sgl-project/DeepSeek-V4-Flash-FP8 \
  --gpu b200_sxm

# Inspect the resolved model plan without collecting.
python3 collect.py --backend sglang \
  --model-path sgl-project/DeepSeek-V4-Flash-FP8 \
  --gpu b200_sxm \
  --plan-only

# Select the architecture case file directly.
python3 collect.py --backend trtllm \
  --model-architecture Qwen3MoeForCausalLM \
  --gpu b200_sxm \
  --plan-only

# Full model-centric run: aggregate base ops plus every model case YAML file.
python3 collect.py --backend trtllm --model-cases-full

# Raw backend registry run: no model-centric case plan.
python3 collect.py --backend trtllm

# Ephemeral subset filter (healing): substring match, repeatable.
python3 collect.py --backend trtllm --ops moe --case-filter "tp=4"
```

Case files (see `cases/README.md` for the full authoring guide):

```text
cases/base_ops/<op>.yaml               — shared sweep recipes (interpolation grid)
cases/models/<architecture>_cases.yaml — op activation + model shape values
model_cases.py                         — resolves which ops a model plan collects
skips.py                               — the one list of cases a collection leaves out
```

The plan is one equation: cases = dedup(base grid ∪ model shapes), minus what
`skips.py` skips. For an op with an op plan (`OP_PLANS` in `op_plans.py`),
`--plan-only` prints case counts per dtype and the exclusions for each entry
when `--sm` or a CUDA `--gpu` supplies an SM. In that case, `--plan-table DIR`
writes one CSV row per case.

TRT-LLM MLA precision and GPT-OSS TP profile collection evidence is recorded
in [the September 17 campaign](trtllm/gym-profiles-20260917.md).

## Whole-forward FPM campaign

Use the dedicated `python3 -m collector.fpm_forward` entry point for
whole-forward campaigns. `--backend` selects the engine: `vllm`, the default of
this entry point, runs vLLM's engine as described here, and `sglang` runs
SGLang's own engine as described under [SGLang cells](#sglang-cells). A vLLM
cell is measured by AISim's own launcher in a stock vLLM image. With
`--fpm-vllm-producer dynamo` Dynamo's vLLM worker measures it in a Dynamo image;
[vLLM producers](#vllm-producers) compares the two. The
compatibility route
`python3 collector/collect.py --ops fpm_forward` remains supported and must be
selected alone; it has no default engine and refuses a command without
`--backend`. Both routes require a resolved model, `--gpu`, and
`--fpm-max-gpus`. The campaign derives a latency-blind prefill/decode
design from the model's AIC attention cases, asks Generator for three rendered
artifacts per cell — a keepalive Pod, LeaderWorkerSet, or Grove PodCliqueSet
manifest plus `fpm_env.sh` and a thin engine-launch `run.sh` — stages them with
its own in-pod runtime `fpm_exec.sh` (etcd lifecycle for Dynamo's worker, result
gate and checker, completion barrier, exit-code policy), and publishes the formal
table only after every frozen cell passes.
A cell of several nodes needs Dynamo's vLLM worker; select the installed
controller with `--fpm-orchestrator lws|grove`. Start with `--plan-only` or a one-cell
`--smoke --limit 1` run. `--smoke` without `--limit` runs the first cell of
each phase that the plan collects, and `--smoke --limit N` runs the first
`N` cells of the plan.

```bash
python3 -m collector.fpm_forward \
  --model-path nvidia/GLM-5.2-NVFP4 \
  --gpu b200_sxm \
  --fpm-max-gpus 8 \
  --fpm-runtime-backend-version 0.35.0 \
  --fpm-backend-version 0.35.0 \
  --generator-set K8sConfig.k8s_image=vllm/vllm-openai:v0.35.0 \
  --fpm-database-root <systems data root> \
  --plan-only
```

For profile-based FPM collection, the profile's `backend_version` is the dataset
identity label. It may be a custom string such as `my-vllm-patch-3` and need not
match the installed vLLM package version. The collector retains the actual
container version separately in `collector-provenance.json` under
`runtime.backend_version`; runtime capability, benchmark-schema, topology and
precision checks still apply. An optional Dynamo version is provenance of a
campaign of Dynamo's worker only and does not select FPM templates or resolve the
backend version. See the
[onboarding version contract](../../../docs/perf-model/fpm-self-service/implementation.md#plan-preview-and-explicitly-execute)
for guided setup, omitted-version detection inside the target image, and
publication identity.

Profile-based collection freezes the selected hardware YAML into the collection
plan, binding both GPU memory admission and the rendered GPUs per node to its
SHA-256. With `--fpm-model-profile`, `--fpm-system-spec PATH` selects that YAML explicitly; otherwise the
ordered SDK/environment hardware roots and then packaged definitions apply.
Guided onboarding passes `systems/<gpu>.yaml` from its saved campaign, so a
later environment override cannot change collection capacity or node placement.
Launch-only runtime probes use packaged hardware too, matching the campaign's
formal collection node count even when SDK or environment overrides are set.
Low-level collection with accepted probe facts still defaults to the active
SDK/environment hardware roots, followed by packaged definitions. It rejects
placement that differs from the accepted probe, including a conflicting active
override. Pass `--fpm-system-spec PATH` with the saved campaign YAML explicitly
to use its hardware binding.
Rendering a frozen plan does not resolve hardware roots again. A selected
hardware file must declare a positive integer `gpu.mem_capacity` in bytes;
incomplete or corrupt overrides fail instead of using generic memory defaults.

On `--resume`, a schema-v11 profile campaign written before the hardware freeze
keeps its original plan hash, artifact directory and completed cells when the
retained plan verifies and every other serialized input still matches. This
includes the collector source revision and admission results; changed settings
or source revisions still fail the checkpoint check. Keep the original archived
`collection-plan.json` beside its cell artifacts for this compatibility path.

The low-level entry point also accepts `--fpm-backend-version LABEL` for dataset
identity and `--fpm-runtime-backend-version VERSION` for an independently observed
package-version pin. Guided onboarding supplies that pin after its image
preflight. The low-level collector does not launch this separate CPU preflight.
AISim's vLLM launcher and SGLang need the pin: a plan without it is refused. With
Dynamo's vLLM worker the collector can collect timings without it and record
actual package provenance, but it cannot select audited version-specific
memory/execution hooks. Supply the observed pin or accepted runtime
instrumentation when those hooks are required. The op-level collector's runtime
manifest and version-routing rules below are unchanged.

Generation-time admission may omit a topology only when a concrete AIC
size-vs-capacity estimate proves its configured token envelope cannot fit.
Missing performance data, bootstrap architectures, and structural estimator
errors remain runnable so the target runtime supplies the observation.

Model identity is resolved from a local checkpoint/config, the packaged AIC
config cache, or Hugging Face. A real model architecture that is not registered
by AIC uses a config-derived bootstrap template; an unresolved or empty config
fails before planning. A config of a registered architecture that the AIC
parser refuses fails when the collector renders a cell, with
`the config parser refuses the HF config of the supported architecture <name>:
<error type>: <parser message>`. When the checkpoint exists only inside the
runtime Pod, pass its real local metadata explicitly with
`--fpm-model-config /path/to/config.json` (a directory containing `config.json`
is also accepted). The resolved config snapshot and SHA-256 are frozen into the
collection plan.

The collector detects a cache layout that `config.json` cannot describe, such as
linear-attention or recurrent state, with the same check as config intake. The
[onboarding guide](../../../docs/perf-model/fpm-self-service/implementation.md#cache-geometry-pending-the-runtime-probe)
lists the markers. No FPM attention template represents such a layout. Without
`--fpm-model-profile` or `--fpm-backend-version`, the collector refuses it, and
registered model cases do not change this. With one of these options, the
collector gives the layout the `native_runtime` capability. Precision then comes
from the checkpoint, and the runtime measures every cell.

Generator and Collector share the accepted benchmark result schema versions
through the rendered `fpm_env.sh`: 4 for a cell of AISim's launchers, and 2, or 3
with a power window, for a cell of Dynamo's vLLM worker. The staged
`fpm_exec.sh` checks each rank result's schema version and completion in-pod
without a Collector-side text patch. It does not inspect the power block of a
Dynamo cell: the pod preflight rejects an image that does not record window step
timings, and the Collector's native artifact reader rejects a schema-3
power block without `step_wall_times_s`. `--fpm-measure-power` (on by default with
`--fpm-vllm-producer dynamo`, refused with AISim's vLLM launcher, opt-in with
`--backend sglang`; never run by `--smoke`) requests the per-point power window and publishes `power_w`; see the
[onboarding guide](../../../docs/perf-model/fpm-self-service/implementation.md#how-the-collection-grid-is-determined)
for its requirements and publication rules. Formal
`fpm_forward_perf.parquet` output uses metadata schema 7, or schema 8 once any
row comes from a power-window run (a schema-3 artifact, or for SGLang a
result whose request asks for the window), even if every
`power_w` is null (see the
[schema-8 contract](../../../docs/perf-model/methods/whole-forward.md#measured-power-schema-8)), and records
`collector_attempt_id`, `runtime_run_id`, `runtime_grid_digest`, and
`kv_seed_regime` on every row. The seed regime is `real_kv`, `fake_fallback`,
an approved `skip:<reason>`, `legacy`, or `n/a`; non-benign warm-up skips
remain `fake_fallback` rather than acceptable evidence. For a cache layout that
`config.json` cannot describe, a cached prefill needs real prefix seeding.
Planning refuses `DYN_BENCH_PREFILL_REAL_SEED` set to `off`, `0` or `false` and
`--fpm-state synthetic`, and publication refuses a cached prefill without the
native `real_prefix` regime. Decode rows keep the classification above.
Republishing the same attempt is idempotent. If a cell already exists under a
different attempt or runtime identity, first publisher wins: that entire cell is
skipped while non-overlapping cells in the same publication still land.

The library writer accepts vLLM settled-TGP measurements from a dedicated
campaign and writes the `dynamo_native_settled_tgp_window_v1` policy with
`tgp_limits` in the sidecar. The campaign producer is tracked in
[AISIM-2656](https://linear.app/nvidia/issue/AISIM-2656).
The `--fpm-measure-power` path publishes the standard power-window policy.
See the [cap-aware schema-8 contract](../../../docs/perf-model/methods/whole-forward.md#cap-aware-vllm-profiles).

The default publication gate requires every frozen cell to pass.
`--fpm-publish-partial` explicitly publishes passed cells, records the exact
`missing_cells` in the checkpoint, and still returns a nonzero incomplete-run
result. The database checkpoint also records
`skipped_first_publisher_wins`. A validated completed schema-7 or 8 database
is terminal on resume even if raw cell artifacts have since been pruned.
A completed schema-6 commit record cannot be finalized by this collector.
A latency-only publication into a destination containing a schema-6 pair
merges its rows, assigns them legacy execution identity, and writes a
schema-7 commit record. Publish to a fresh output directory to leave the
schema-6 pair unchanged. Rows of the GLM-5.3-Flash vLLM producer carry
`measurement_policy: vllm_native_fpm_prefix_seed_median_v1`, and a pair that
the collector writes holds rows of that policy only or none. The collector
refuses a publication that would put them beside rows of another policy or
rows without a policy, and it leaves the existing pair unchanged. Publish
them to a clean destination.

To resume a campaign created before power collection was introduced, pass
`--no-fpm-measure-power` along with its original arguments and `--resume`.
Dynamo's vLLM worker collected such a campaign, and with that worker the default
now enables power, which changes the frozen plan and produces
`FPM checkpoint does not match the current frozen plan` for that archived
campaign. Keep power enabled only in a new campaign; do not edit the old
plan or checkpoint to bypass the mismatch.

`run-manifest.json` schema v2 is invocation-scoped: its `attempts` include the
attempt ID, timestamps, final status, and partial phase timings for failed
attempts; a no-op resume writes no historical attempts.

### vLLM producers

Two programs can measure a vLLM cell. A new campaign takes AISim's own
launcher, in a stock vLLM image, without Dynamo and without etcd:

```bash
python3 -m collector.fpm_forward \
  --model-path Qwen/Qwen3-0.6B \
  --gpu h200_sxm \
  --fpm-max-gpus 1 \
  --fpm-runtime-backend-version 0.35.0 \
  --fpm-backend-version 0.35.0 \
  --generator-set K8sConfig.k8s_image=vllm/vllm-openai:v0.35.0 \
  --fpm-database-root <systems data root> \
  --plan-only
```

Read the plan, then run the command with `--smoke` in the place of
`--plan-only`, and without either for the formal collection. Such a plan needs:

| Option | Why |
|---|---|
| `--fpm-runtime-backend-version` | The vLLM version of the image, 0.33.0 or later, as `vllm.__version__` gives it (for example `0.35.0`, or `0.35.0+cu130` for a local build). The plan takes its clock from it, and the pod refuses an image with another version before the engine starts. A plan without it is refused. |
| An image | On Kubernetes `K8sConfig.k8s_image`, through `--generator-config` or `--generator-set`; on Slurm `--fpm-slurm-container-image`. The Generator's default is a Dynamo image, so a Kubernetes cell without an image of its own is refused when it is rendered. |
| `--fpm-backend-version` | The data label: the table directory and the version of every row. Without it precision is checked against the newest curated vLLM version, and the rows carry the release of the pod. One label takes cells of several releases; `runtime_backend_version` of each row names the release that ran. Give a new image a new label if their rows are to stay apart. |
| `--fpm-database-root` | A systems data root of your own. Publication into the packaged data tree refuses a data label that has no measured data there. |

What differs between the two producers:

| | `--fpm-vllm-producer aisim` (default) | `--fpm-vllm-producer dynamo` |
|---|---|---|
| What a cell starts | `runtime/vllmbench_launcher.py` with the request file of the cell. It builds vLLM's engine and runs the benchmark as vLLM's scheduler class. No Dynamo, no etcd. | `python3 -m dynamo.vllm --benchmark-mode`, with etcd. |
| Image | A stock vLLM image of release 0.33.0 or later. It was run on 0.33.0, 0.34.0, 0.35.0 and 0.36.0 (`TESTED_RELEASES` in `runtime/vllmbench_rules.py`). On any other release from 0.33.0 on, the launcher prints `is not a tested release` and goes on, and the readiness and repeatability reports of the cell carry a warning. Not every release gives decode rows that direct timing takes; the decode contexts below say which. | A Dynamo vLLM runtime image whose worker has `--benchmark-mode`. The preflight of the pod refuses an image without it before the model is loaded. |
| `latency_ms` of a row | vLLM 0.35.0 and later: the GPU time of the step. Older releases: the host-clock time of the step. | The host-clock time of the step. |
| Power | Not measured. `--fpm-measure-power` is refused. | Measured by default. |
| Models that planning refuses | DeepSeek-V4.1, GLM-5.3-Flash, Kimi K3.1 and every other model with an FPM execution identity. Collect them with Dynamo's worker. | Those that no vLLM collection serves. |
| Layouts | One node. TP, and for a model with expert layers pure TP, TEP and DEP. | The same layouts, on one node or several. |
| Options of this producer only | `--fpm-timing-source`, `--fpm-content`, `--fpm-content-seed`, `--fpm-state`, `--fpm-time-budget`, `--fpm-engine-option` | `--fpm-measure-power`, `--fpm-runtime-instrumentation`, `--fpm-runtime-launch`, `--fpm-runtime-configuration`, `--fpm-moe-backend`, `--fpm-enable-eplb`, `--fpm-decoder-replay`, `--fpm-attention-backend` for Kimi K3.1 and `--fpm-enforce-eager` for DeepSeek-V4.1 |
| Result files | Schema `aisim.selfbench.result`, version 4 | Result version 2, or 3 with a power window |

**To choose the other producer**, give `--fpm-vllm-producer dynamo` and a Dynamo
image. The producer is part of the frozen plan and of every cell id, so
another producer is a new campaign. `--resume` without the option keeps the
producer of the archived plan. A plan from before the option names none and is
one of Dynamo's worker. When the archived plan of a checkpoint cannot be read,
the collector plans the default producer and logs a warning; a checkpoint that
does not match is then refused, and the refusal says to name the producer with
`--fpm-vllm-producer`. The option is for `--backend vllm` only.

**The clock.** `--fpm-timing-source` takes three words. A plan always holds
`cuda-event` or `host`, and all its cells run on that clock:

| Word | Effect |
|---|---|
| `auto` (default) | `cuda-event` when `--fpm-runtime-backend-version` is 0.35.0 or later, else `host`. A pre-release of 0.35.0 counts as older. The data label is not read. |
| `cuda-event` | vLLM's own GPU iteration timing. Refused for an older release when the plan is made. |
| `host` | The time between two events of vLLM's engine process, as Dynamo's worker records it. Takes every release. |

A cell never changes its clock. A `cuda-event` cell fails when vLLM gives no GPU
time for its engine or loses it during the run, on any attention-DP rank. The
reason is then `vllm:gpu_timing_unavailable`, `vllm:gpu_timing_invalid`, or a
refusal that names `measurement.clock`. To collect such a cell on the host clock,
plan again with `--fpm-timing-source host`.

**The published rows** have metadata schema 7 and no `power_w`. A row holds the
time of the slowest attention-DP rank:

| Clock | `measurement_policy` | More columns |
|---|---|---|
| `cuda-event` | `vllm_selfbench_ar_model_step_cuda_v1` | `timing_scope` (`model_step_cuda`), `measurement_reduction` (`single_sample` or `actual_upper_median`) and `source_sample_count` |
| `host` | `dynamo_native_single_sample_v1`, the policy of a latency-only Dynamo cell | none |

[Whole-forward FPM](../../../docs/perf-model/methods/whole-forward.md#native-cuda-measured-rows)
says what each clock times and how the estimator reads the rows. One table holds one
measurement policy, and each configuration from one producer. The
collector refuses a publication that would mix two clocks, or that brings a
configuration which the other producer has already published, and leaves the
table as it was. The refusal names the ways on: collect on the clock of the
table, publish into another tree (`--resume` with another `--fpm-database-root`),
or collect again under another `--fpm-backend-version`.

Decode contexts are made as Dynamo's worker makes them, and the
`kv_seed_regime` of a row says how. Direct timing leaves `fake_fallback` rows out:

- **A dense model** gets fabricated contexts. Its rows are
  `skip:dense_model_content_insensitive` where the collector can verify that every
  layer attends to the whole context: by the cache that the engine reports on a
  release before 0.35.0, and on the version `0.35.0` for llama, qwen3 and a
  `config.json` with `is_causal: true` and a `layer_types` entry `full_attention`
  for every layer. Everywhere else, such as on 0.36.0 or on a local build like
  `0.35.0+cu130`, they are `fake_fallback`.
- **A model with expert layers on more than one GPU** gets computed contexts
  (`real_kv`). A point whose warm-up does not fit the KV cache is published as
  `fake_fallback`, and a cell for which no context was computed at all fails.
- **A model with expert layers on one GPU** runs without prefix caching. When all
  its layers keep the whole context, its contexts are fabricated and its rows are
  `fake_fallback`. Measure decode on two or more GPUs.

Where that is known beforehand for all decode rows of a cell, planning logs a
warning that says so, and guided onboarding does not start the collection.

The cells of a model with expert layers, and the decode cells of one with
recurrent state, send text from a public dataset, which the launcher downloads in
the pod. For a pod without access to the internet give the file or its folder by
the entries `DYN_BENCH_KV_WARMUP_DATASET` and `DYN_BENCH_KV_WARMUP_CACHE_DIR`, as
[MoE cells](#moe-cells) describes.

**What a cell runs.** The collector writes the whole task of a cell into
`request.json` of the cell folder (schema `aisim.selfbench.request`, version 1):
phase, points or caps, limits, content, state, clock and time budget. Beside it
`launch.json` records vLLM's arguments. The pod gets the gate `fpm_exec.sh` and
every `selfbench_*.py` and `vllmbench_*.py` file of `runtime/`. The order of the
run, its stop signals, its result files and its exit code are those of the
SGLang cells (`runtime/selfbench_driver.py`). The gate runs:

```text
python3 vllmbench_preflight.py --request request.json
python3 vllmbench_launcher.py --request request.json -- <vLLM arguments>
```

1. The preflight fails before the model is loaded when the image lacks a module
   or a vLLM name that the benchmark uses.
2. The launcher checks the request, the release and vLLM's own config, and builds
   the engine with worker processes (`--distributed-executor-backend mp`).
   Another executor is refused.
3. The engine plans the points and then holds: it runs no step until the launcher
   has checked its limits, its layout, its CUDA graphs, its clock and the plan
   against the request.
4. The engine warms up, measures point after point and reports each one. When the
   engine has ended, the launcher writes `benchmark.json`, one more such file for
   every further attention-DP rank, and `benchmark_merged.json`. Every file holds
   the request that it answers and, under `engine`, what vLLM and its workers
   resolved. The collector copies them to `raw/` of the cell folder.

The launcher has no other option, so a run by hand needs a request file as well.
Start from the `request.json` and the `engine_argv` of `launch.json` of a rendered
cell. `run.output_path` of the request says where the results go.

**How a run ends.** The launcher prints its outcome on a line that starts with
`[vllmbench]` and exits with:

| Code | Meaning |
|---|---|
| 0 | Complete. |
| 64 | Refused before the first point: the request, the release, a variable of the pod, vLLM's own refusal, an engine that resolved another value than the request asks for, or a phase without a point that fits the engine. |
| 65 | Failed or stopped. |
| 66 | The time budget ended the run. The files have the status `partial` and hold the points measured so far, none when the engine build took the whole budget. |
| 70 | An internal error of the launcher, with a traceback. |

A cell passes only with complete result files.

- **A failure** ends the run at once: no point is skipped. The rank files have
  the status `failed`, `error.reason` and `error.detail`, and the points
  measured so far; there is no merged file. A dataset or a tokenizer that a run
  needs and cannot use fails it, with `dataset_unavailable`,
  `dataset_digest_mismatch`, `dataset_empty`, `tokenizer_unavailable` or
  `content_too_shallow`.
- **A stop** (SIGTERM or SIGINT) fails the run with the reason `stopped`, also
  while the engine shuts down after its last point.
- **The time budget** is 11,400 seconds from the start of the launcher, so it
  includes the build of the engine. `--fpm-time-budget` sets another one. After it
  no further point starts. The gate of the pod waits 1,200 seconds longer than the
  budget, and the collector another hour, and never less than four hours.
  On Slurm the allocation needs that much time.
- **Resume.** A cell that did not pass publishes no row.
  `--resume --resume-retry-failed` collects it again from its first point; passed
  cells are kept.

The engine reports each measured point while it runs, to
`vllmbench-reports/<run id>/rank<n>.jsonl` beside the result files. These files
outlive a launcher that was killed. They are for diagnosis: no reader takes them
for a result.

**Settings of a cell.** Each option is part of the plan and of its hash:

| Option | For a vLLM cell |
|---|---|
| `--fpm-content` | `auto` (default): dataset text for a model with expert layers, seeded token ids for a dense one. `seeded_token_ids` is refused for a plan with decode cells of a model with expert layers. |
| `--fpm-content-seed` | The seed of every prompt, `0` by default. |
| `--fpm-state` | How a cached prefix and a decode context come to exist. Without the option, prefixes are computed, and contexts are computed where the step depends on them. `auto` differs for prefixes alone: they are fabricated, except for a model with recurrent state on one rank. `synthetic` fabricates both, as the entries `DYN_BENCH_PREFILL_REAL_SEED=off` and `DYN_BENCH_KV_WARMUP=off` do one by one; its decode rows are published as `fake_fallback`, which direct timing leaves out. It is refused where a decode cell needs computed contexts and for a cache that `config.json` does not describe. For such a cache `auto` is refused too in a plan with prefill cells. `real` is refused for a plan with decode cells of a dense model, and for one with decode cells on one GPU of a model with expert layers, when every layer of it keeps the whole context. Leave the option out in each of these cases. |
| `--fpm-time-budget` | Seconds, see above. |
| `--fpm-engine-option repeat_threshold_tokens=N` | A fabricated decode point with at least `N` cached tokens is measured over three steady steps, as a computed one is, and not over one. `1000000` by default. |
| `--fpm-engine-option gc_freeze_interval_seconds=N` | How often Python's garbage collection is frozen again under the policy `freeze`; `60` by default. Needs the entry `DYN_FPM_GC_POLICY=freeze`. |

**`DYN_*` names.** The launcher reads none of the 37 `DYN_*` names of
`RETIRED_ENV_NAMES` in `runtime/selfbench_contract.py`. An entry of
`K8sConfig.extra_env` under one of them is taken into the request, refused when
the plan is made, or has no effect and is named on stderr. The refusal says what
to do instead:

| What happens | Names |
|---|---|
| Taken into the request | Caps of a generated grid, each in the formal cells of its phase: `DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES` (with `--fpm-graph-policy engine` only; under the default policy the collector sets this cap), `DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES`, `DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES`, `DYN_DECODE_MAX_BATCH_SIZE_SAMPLES`, `DYN_BENCHMARK_MAX_BATCH_SIZE`. Content: `DYN_BENCH_CONTENT_SEED`, `DYN_BENCH_PREFILL_CONTENT` (`random` or `sharegpt_chain`; any other word is refused), and the text dataset `DYN_BENCH_KV_WARMUP_DATASET`, `DYN_BENCH_KV_WARMUP_SHA256`, `DYN_BENCH_KV_WARMUP_CACHE_DIR`. State: `DYN_BENCH_PREFILL_REAL_SEED`, `DYN_BENCH_KV_WARMUP`. Others: `DYN_BENCH_GIANT_KV_REPEATS` (the steady steps of a repeated decode point), `DYN_FPM_GC_POLICY`, `DYN_FPM_WORKER_ID` (the label of the run). |
| Refused | `DYN_BENCHMARK_POINTS_FILE`, the five `DYN_BENCHMARK_*_GRANULARITY` names, `DYN_FPM_BENCHMARK_OUTPUT_PATH`, `DYN_BENCHMARK_POWER_WINDOW_S`, `DYN_BENCH_POOL_TAG`, `DYN_BENCH_GIANT_KV_THRESHOLD`, `DYN_FPM_GC_FREEZE_INTERVAL_S`; and, with a value that switches them on, `DYN_BENCHMARK_COLLECT_IMBALANCED`, `DYN_FPM_BENCH_COLLECT_IMBALANCED`, `DYN_BENCHMARK_RANDOMIZE_KDA_STATE`, `DYN_BENCHMARK_HYBRID_LIVE_STATE` |
| No effect, reported | `DYN_BENCHMARK_MODE`, `DYN_BENCHMARK_WARMUP_ITERATIONS`, `DYN_BENCHMARK_OUTPUT_PATH`, `DYN_BENCHMARK_TIMEOUT`, `DYN_BENCHMARK_TIMING_SOURCE`, `DYN_FORWARDPASS_METRIC_PORT`, `DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES`. So is a name of the first row in a cell that has no use for it, for example a prefill cap in a decode cell. |

A name in the pod spec (`K8sConfig.worker_extra_pod_spec`) refuses the plan, and
so do `args` and `command` of its `mainContainer`: the collector writes the whole
command. On Slurm a cell inherits the environment of the collector. There the plan
is refused while that environment holds one of 28 of the names; unset the name and
give the setting by its option or entry. The other nine are only reported:
`DYN_BENCHMARK_MODE`, `DYN_BENCHMARK_WARMUP_ITERATIONS`,
`DYN_BENCHMARK_OUTPUT_PATH`, `DYN_FPM_BENCHMARK_OUTPUT_PATH`,
`DYN_BENCHMARK_TIMEOUT`, `DYN_BENCHMARK_TIMING_SOURCE`,
`DYN_FORWARDPASS_METRIC_PORT`, `DYN_BENCH_PREFILL_REAL_SEED` and
`DYN_BENCH_KV_WARMUP`.

**Refused when the plan is made**, each with a message that gives the reason:
power; an instrumentation bundle; eager execution and disabled graphs; decoder
replay; a pinned MoE or attention backend; EPLB and wide EP; a release below
0.33.0; a cell with more GPUs than one node holds; speculative decoding. A points
file is refused when a phase of the plan has no point in it, when a prefill point
asks for a split of its own (`partition`, or `rows` that are not the balanced
split), or when two decode points of it are measured at one coordinate. An entry of `K8sConfig.extra_env`
that changes how vLLM computes a step (`VLLM_BATCH_INVARIANT`) refuses the cell
when it is rendered.

**The two producers do not always start the same engine.** The Generator holds
vLLM arguments for a few models, such as `--trust-remote-code` and
`--block-size 256` for DeepSeek-V4. A cell of AISim's launcher gets them by the
name of the model. A cell of Dynamo's worker goes without them when its
checkpoint lies on a volume (`--model-cache NAME:MOUNT:SUBPATH`), and on a
system for which the Generator has no hardware facts, such as `a100_sxm`. Do not
compare the two producers on such a cell.

**Readiness and repeats.** `aisim onboard collect-fpm --check-readiness` checks a
campaign of the guided route. `--readiness-source-campaign` reads SGLang campaigns
only. `--repeatability-source-campaign` repeats the cells of a formal campaign of
either vLLM producer and compares the time that the rows publish, which is the GPU
time for a campaign on `cuda-event`. The workers of a cell record what they
resolved only on a release that the execution observers were audited for
(`EXECUTION_SUPPORTED_VERSIONS` in `runtime/fpm_memory_observer.py`). On another
release, such as 0.34.0, the execution evidence of the cell stays `incomplete`, so
no repeat qualifies the table.

### Prompt content

`DYN_BENCH_PREFILL_CONTENT` selects prompts for the self-benchmark of both
[vLLM producers](#vllm-producers) and for the SGLang launcher. For AISim's two
launchers `--fpm-content` is the same setting. Seeded random token IDs can distribute
tokens across experts differently from text. Dedicated producers supply
their own prompts. GLM-5.3-Flash uses a fixed seeded token stream, and
DeepSeek V4.1 uses a fixed text corpus.

| Value | [Dynamo vLLM self-benchmark][dynamo-bench-content] | AISim's vLLM launcher | SGLang |
|---|---|---|---|
| Unset | Dataset text chains for MoE models. Seeded token IDs for dense models. | Same as Dynamo's. | Dataset text chains for MoE models. Seeded token IDs for dense models. |
| Empty string | Seeded token IDs. | Same as unset. | Same as unset. |
| `random` | Seeded token IDs for any model. | Seeded token IDs, except in the decode cells of a model that may need computed contexts (experts, or a recurrent state): there the entry has no effect. | Seeded token IDs for dense models. Rejected for MoE models. |
| `sharegpt` | A window of token IDs from the dataset. | Rejected. | Rejected. |
| `sharegpt_chain` | Dataset text chains for any model. | Dataset text chains for any model. | Dataset text chains for any model. |

For a plan of Dynamo's worker the collector records the MoE default as
`default_prefill_content` in the plan options. This field changes the plan hash.
Explicit deployment values take precedence and are already part of the plan
identity. If you rebuild an older MoE plan of that worker without an explicit
setting, the new hash prevents `--resume` from using its checkpoint. Collect in
a fresh directory. Repeatability runs that load the original plan keep its
prompt settings.

[dynamo-bench-content]: https://github.com/ai-dynamo/dynamo/blob/b20fe6fe94021b854597965c7305931175e8f482/components/src/dynamo/vllm/instrumented_scheduler.py

### SGLang cells

`--backend sglang`, on either route, collects cells from SGLang itself: the
tensor-parallel cells of a dense model, and the one-GPU cell, the pure TP
cells, the TEP cells and the DEP cells of an MoE model
([MoE cells](#moe-cells)). A cell starts
`runtime/sglbench_launcher.py` in an SGLang image,
with no Dynamo worker and no etcd. The collector writes what the cell
measures into a request file, `request.json` in the cell folder (schema
`aisim.selfbench.request`, version 1), and stages it with the launcher. The
launcher is started with that file and SGLang's arguments, builds SGLang's
engine in its own process, plans the points from the limits and CUDA graph
sizes that engine reports, and writes a rank file for each attention-DP rank
and a merged file. These are results of the schema `aisim.selfbench.result`,
version 4, which AISim's vLLM launcher writes as well and Dynamo's vLLM worker
does not, and each holds the request it answers under `request`. The staged `fpm_exec.sh` reads
the version from `fpm_env.sh` and checks the files of a version-4 cell with
`selfbench_contract.py check-results`. Validation holds the rank files and
the merged file against `request.json` and against `launch.json`, the record
of the launch that the render writes beside it; a cell without
`request.json`, `launch.json` or its merged file is refused. Publication is
the one described above, and the rows are published with `backend: sglang`.
Rows without power are published with metadata schema 7 under
`dynamo_native_single_sample_v1`, and the rows of a plan that measures
power with metadata schema 8 under
`sglbench_single_sample_power_window_v1`.

Starting the launcher from a request file has run in the unit tests only,
and with it the result files of schema version 4, the gate's check of them
and their validation. The runs on GPUs that this section reports did not
start the launcher in this way.

Scope of the decode rows. An SGLang table predicts an engine that captures
the decode graph sizes SGLang chooses by itself, with graph padding on. That
is not the configuration of AISim's generated SGLang serving deployment,
which passes its own list of decode graph sizes (`--cuda-graph-bs-decode`,
from `src/aisim/generator/rule_plugin/sglang.rule`). The two lists differ
between SGLang's sizes. With SGLang's defaults a decode batch of 5 runs on
the graph of 8, and the table holds that time under a batch of 5; the
generated deployment captures a graph of 5 and runs the batch on it. A row
of the table is therefore exact for an engine started with SGLang's own
sizes, and for a generated deployment only at the batch sizes that both
lists capture. The reader does not compare the two lists: the identity it
matches a cell by holds no graph list. The cell passes no graph list of its
own and the plan has no option that carries one; the first deviation note
below says the same from the side of the cell. A table collected with
`--fpm-measure-power` is another case: its cells run without CUDA graphs
(the paragraph on power below), so its rows are those of an engine that
captures none.

```bash
python3 -m collector.fpm_forward \
  --backend sglang \
  --model-path Qwen/Qwen3-0.6B \
  --gpu h200_sxm \
  --fpm-max-gpus 2 \
  --fpm-prefill-cudagraph-policy runtime \
  --fpm-runtime-backend-version 0.5.23 \
  --fpm-backend-version 0.5.23 \
  --generator-set K8sConfig.k8s_image=<SGLang 0.5.23 image> \
  --fpm-database-root <systems data root> \
  --plan-only
```

An SGLang plan must give:

| Option | Why |
|---|---|
| `--fpm-runtime-backend-version` | The SGLang release of the image. The launcher accepts `0.5.22` and `0.5.23` (`TESTED_VERSIONS` in `runtime/sglbench_compat.py`), and the pod refuses any other installed release before the engine starts. |
| `--fpm-backend-version` | The data label: the table directory and the `backend_version` and `aic_database_version` of every row. Without it the plan would take the newest curated SGLang version as its database version (`aic_database_version`) and check precision against that version's operator tables, while `backend_version` and the directory carried the pod's release. |
| `--fpm-prefill-cudagraph-policy runtime`, or its second spelling `--fpm-graph-policy engine` | The default policy passes a vLLM capture list. SGLang captures its own graph sizes, and the launcher reads them from the engine. A plan that measures power gives `--fpm-enforce-eager` in its place (the paragraph on power below). |
| An image | On Kubernetes `K8sConfig.k8s_image`, through `--generator-config` or `--generator-set`: the Generator's default is a runtime image of Dynamo. On Slurm `--fpm-slurm-container-image`. |

It may not give `--fpm-model-profile`, `--fpm-runtime-instrumentation`,
`--fpm-runtime-launch`, `--fpm-runtime-configuration`, `--fpm-cudagraph-mode`,
`--fpm-cudagraph-capture-sizes`, `--fpm-max-cudagraph-capture-size`,
`--fpm-decoder-replay`, or an explicit backend identity
(`--fpm-moe-backend`, `--fpm-attention-backend`, `--fpm-enable-wideep true`,
`--fpm-enable-eplb true`). The second spellings of these settings are
refused with them: `--fpm-graph-sizes` is `--fpm-cudagraph-capture-sizes`,
and `--fpm-graph-policy explicit` is the default policy, which the table
above rules out. `--fpm-enforce-eager`, or its second spelling
`--fpm-graph-policy disabled`, is refused in a plan that measures no
power. `--fpm-max-prefill-cudagraph-size` and its second spelling
`--fpm-max-prefill-graph-size` are refused under the policy an SGLang plan
must give. Planning also refuses a model with an FPM execution
identity (DeepSeek V4.1, GLM-5.3-Flash), a model of the architecture
`GlmMoeDsaForCausalLM`, whose cells the collector starts with vLLM flags
that an SGLang cell has no translation for, a model that names one of five
architectures of DeepSeek V4 and MiniMax-M3
([MoE cells](#moe-cells)), a model that the planner takes
for one with expert layers and in whose configuration SGLang's rule finds
none, a cell with tensor parallelism of a model that the planner takes for
one without expert layers and in whose configuration SGLang's rule finds
them (its one-GPU cell is planned), a KV-cache dtype that SGLang
does not take (`--fpm-kv-cache-dtypes int8`), and, for an MoE model, every
cell other than the one-GPU cell, the pure TP cells, the TEP cells and the
DEP cells ([MoE cells](#moe-cells)).
The runtime probe remains vLLM only. The readiness check and the
repeatability comparison of a collected campaign read an SGLang campaign
through this command
([below](#readiness-and-repeatability-of-an-sglang-campaign)).

An SGLang plan may give the settings of the request of its cells. A given
option is part of the plan and of its hash, also where it gives the default.

| Option | What it sets |
|---|---|
| `--fpm-content` | `content.source`: what the prompts are made of, `auto`, `seeded_token_ids` or `dataset_text`. `auto`, the default, is dataset text for a model with expert layers and seeded token ids for any other. `seeded_token_ids` is refused for a model with expert layers ([MoE cells](#moe-cells)). |
| `--fpm-content-seed` | `content.seed`: the seed of every prompt, as text; `0` by default. An empty seed is refused. |
| `--fpm-state` | `state.prefill_prefix` and `state.decode_context`: how the cached state of a point comes to exist, `auto`, `real` or `synthetic`. The launcher stages real cached state only, so `synthetic` is refused. |
| `--fpm-time-budget` | `run.time_budget_seconds`: the seconds after which a run starts no further point; see below. |
| `--fpm-engine-option KEY=VALUE` | `engine.options.sglang.KEY`. `VALUE` is read as JSON where it is JSON and as plain text otherwise. An SGLang cell takes the key `local_control_broadcast` only ([DEP cells](#dep-cells)). |

These five options are refused for a backend that is not run through the
request (`--fpm-time-budget is not supported with --backend vllm and
--fpm-vllm-producer dynamo: only the cells of a backend that is run through
the self-benchmark request (sglang, vllm with --fpm-vllm-producer aisim)
read what it sets`).

Five settings have a second spelling, for every backend. The two spellings
of a setting give the same plan, and the two with different values are
refused.

| Option | Second spelling |
|---|---|
| `--fpm-max-model-len` | `--fpm-context-length`, with `auto` in the place of `-1` |
| `--fpm-gpu-memory-utilization` | `--fpm-memory-fraction` |
| `--fpm-cudagraph-capture-sizes` | `--fpm-graph-sizes` |
| `--fpm-max-prefill-cudagraph-size` | `--fpm-max-prefill-graph-size` |
| `--fpm-prefill-cudagraph-policy explicit`, `runtime`; `--fpm-enforce-eager` | `--fpm-graph-policy explicit`, `engine`, `disabled` |

`--fpm-context-length` and `--fpm-time-budget` take a positive whole number
written as 1 to 18 digits, without a sign, a blank or an exponent;
`--fpm-context-length` takes `auto` as well and refuses `-1`, and an SGLang
plan refuses a time budget under 60 seconds (below).
`--fpm-memory-fraction` takes a number above 0 and at most 1.

In an SGLang cell `--fpm-max-num-batched-tokens` and `--fpm-max-num-seqs`
are the limits of one attention-DP rank: a DEP cell writes SGLang's chunk
size and its cap of running requests as the value times its number of
ranks, and SGLang's prefill token budget as the value
([DEP cells](#dep-cells)). The context
length and the memory fraction are written as they are given.

SGLang power collection is opt-in. The initial pilot path requires SGLang
0.5.23, dense TP2/DP1, overlap scheduling, and
`--fpm-enforce-eager` with an explicit points manifest. Use
`--fpm-measure-power` for batch-4 prefill with 8,192 new tokens and no
cached prefix, or batch-4 decode at 32,768 total KV-read tokens. The
collector records latency first, then runs a separate power window and
checks both TP logs. Power-enabled runs publish schema 8 and leave power
null for points without qualifying evidence. Use a separate destination
from schema-7 latency tables. SGLang latency-only plans use the runtime's
CUDA graph policy.

Planning refuses `--fpm-measure-power` for any other release, a model
with expert layers, a tensor-parallel size other than 2, more than one
attention-DP rank, a plan with CUDA graphs and a plan without a points
file, and each refusal names the setting and what to pass instead. Such
a plan also refuses a deployment entry under `DYN_FPM_DSV41_REAL_KV` or
`DYN_FPM_GLM53FLASH_REAL_KV`, the switches of two vLLM adapters that
measure no power. The cell's request carries the length of the window
(`measurement.power_window_seconds`, 2 seconds), and the launcher reads
it there: a power cell has no smoke start, because a plan with a points
file has none. Every step record of such a cell holds a power block, a
measured window or the word `unavailable` with its cause, and validation
refuses a cell whose blocks do not cover the GPUs of the cell exactly
once or disagree on the window between ranks.

A cell starts points for the time budget of its request
(`run.time_budget_seconds`), which `--fpm-time-budget` sets; the default is
10,200 seconds and the smallest accepted value 60. The budget is measured
from launcher startup, so the build of the engine is inside it. A point
started just before that cutoff can finish its seed, warm and measurement
calls, including one cache-miss retry. A run that the budget ends before
its last point writes result files of the status `partial` and exits with
status 66. The gate takes complete results only, so the cell fails and
publishes no row. This was read in the launcher and the gate and not run.
With the default budget the collector gives the result gate 16,980 seconds
for prefill and 15,120 seconds for decode, and each additional second of
budget extends the gate by one second.
The benchmark timeout of the vLLM worker has no part in the budget: the
collector's argument list of a cell holds `--benchmark-timeout 10800`, which
gives the request nothing, and a list with another value refuses the cell
(`SGLang self-benchmark cell refused: the vLLM flag --benchmark-timeout has
no SGLang translation`).
The Kubernetes and Slurm execution timeout allows a further hour for
preflight and teardown, with a minimum of four hours. On Slurm the enclosing
allocation must have enough time remaining for the cell.

Three kinds of run leave no result file, so that the exit status of the cell
and the copy of the engine's stderr that the collector keeps
(`engine.stderr.log` under the cell's `raw/`) are all there is. SGLang
kills the launcher when a scheduler process ends, and a refusal that SGLang
raises in a scheduler process can end in that way
([Pure TP cells that SGLang refuses to build](#pure-tp-cells-that-sglang-refuses-to-build)
has such a cell). A stop that arrives before the launcher has read its
request and set up its run ends the process. A SIGTERM during the launcher's
first engine call is taken by SGLang's own handler. Whether the launcher
then writes a result file before the 30 seconds end that the gate gives a
stopped engine (below) has not been run. And a run
that measured every point shuts the engine down before it writes its files:
the gate gives a stopped engine 30 seconds (`run.stop_grace_seconds` of the
request, which takes no other value), so a stop during a shutdown that
takes longer leaves no file. The second and the third kind were read in the
launcher and not run.

The points of a cell are those of its plan: the launcher's generated grid,
or the file of `--fpm-benchmark-points-file`. Two rules keep them so.

- The launcher gives every request of a point the same counts, where
  Dynamo's vLLM producer splits a total over the requests. A points file
  whose totals do not divide by the batch size is therefore refused when the
  plan is made, with the row (`prefill[0]: uniform requests only`), for the
  phases the plan runs. A file without a point for a phase the plan runs is
  refused there as well, with the phase and the ways on (`decode: the file
  holds no point for a phase that runs: add decode points to the file, or
  plan the prefill phase alone with --fpm-worker-type prefill`). Planning
  reads the file with the launcher's own
  parser, so a file the launcher could not read is refused there as well.
  Whether a point fits the engine is known in the pod only, and such a point
  is refused there.
- The request of every cell names the source of its points
  (`workload.points.source`, `generated` or `manifest`; for a points file
  `workload.points.manifest` holds its points and `workload.points.sha256`
  their digest), and the launcher takes its points from the request alone.
  It reads no variable under one of the 37 `DYN_*` names of
  `RETIRED_ENV_NAMES` in `runtime/selfbench_contract.py`:
  `DYN_BENCHMARK_POINTS_FILE`, the sample caps, the content seed and the
  prompt mode are among them. A pod can inherit such a variable from its
  image or its deployment; its launcher then runs the request all the same,
  and every result file names the variable in `environment.retired_set`.
  Every rank file holds the request it answers (`request`), and validation
  refuses a cell whose rank files do not hold the request of `request.json`
  (`hold_evidence` in `selfbench_host.py`, for the echo of the request and
  its digest) or whose request does not name the points of the plan
  (`SglangBackend.validate_evidence` in `sglang_backend.py`), so such a
  cell publishes no row. The backend's check also refuses a rank file whose
  `grid.inputs` are not those that its request and the limits it records
  give: a file that records a smaller cap than its request is not read as
  a complete run of the smaller grid. Those limits are the record under
  SGLang's names (`engine.native.limits`), and the check refuses a rank
  file whose `engine.limits` or `engine.graphs` state another value for a
  limit of that record, so the limits held to the request are the limits
  the grid is planned from.

A cell whose engine runs one request at a time (`--fpm-max-num-seqs 1`)
holds points of one request only, and the launcher's self-test then sends
one request in each of its calls, where it otherwise sends a pair. This has
run in the unit tests only.

The settings of an SGLang cell reach its pod in the request. An operator
gives them by an option of the collector or as an entry of
`K8sConfig.extra_env`. An entry of `K8sConfig.extra_env` under one of the 37
names is taken into the request, has no effect, or refuses the plan, by its
name, its value and the kind of cell; the table below has every name. An
entry under one of the names in the pod spec
(`K8sConfig.worker_extra_pod_spec`, the `env` of `mainContainer`) refuses
the plan:
`K8sConfig.worker_extra_pod_spec.mainContainer.env sets
DYN_BENCH_CONTENT_SEED: an SGLang cell takes no setting from the pod spec.
Remove it; a setting that an SGLang cell takes is given as an entry of
K8sConfig.extra_env or by --fpm-content, --fpm-content-seed or --fpm-state.`
A variable under one of the names that the image sets is no input: the
launcher does not read it, and the result files name it. The record of a
passed cell in the checkpoint file lists such names under
`retired_names_reported`, and the log of the collector names them once
for the cell (`cell <cell_id>: the pod held DYN_BENCH_POOL_TAG, which no
cell of the backend sglang reads`). The list holds what reached the pod
from the image or, on Slurm, from the environment of the collector: a name
that `run.sh` of the cell assigns, or that `K8sConfig.extra_env` holds an
entry for, is left out, and so are `DYN_BENCH_KV_WARMUP` and
`DYN_BENCH_PREFILL_REAL_SEED`: the campaign's `generator-overrides.json`
holds an entry for each whether or not one was written. On Kubernetes a
variable of the environment of the collector is no input either, unless an
entry refers to it. On Slurm a cell inherits that environment, and the
collector holds it against the names (below).

The entries are judged when the plan is made, for every phase the plan
collects; `--limit`, alone or with `--smoke`, runs fewer cells and narrows
nothing of this. An entry that has no effect is named on stderr, in one
line for each place it comes from: `fpm_forward: no effect on an SGLang
cell: K8sConfig.extra_env sets DYN_BENCHMARK_MODE. An SGLang cell reads none
of them, and the result of a cell names each one its pod held.` A name that
has no effect in the cells of one phase only is followed by `(in a prefill
cell)` or `(in a decode cell)`.

The command of an SGLang cell is the collector's own: it writes the whole
command from the request of the cell, and the pod spec gives no part of it.
Either of the keys `args` and `command` of `mainContainer` in the pod spec
refuses the plan, whatever the key holds, an empty list, `null` and the
command of Dynamo's vLLM worker included:
`K8sConfig.worker_extra_pod_spec.mainContainer sets args: the collector
writes the whole command of an SGLang cell from the request of the cell,
and takes no word of it from the pod spec. Remove it; a setting of the
engine is given by an option of the collector where there is one, the
share of GPU memory by --fpm-gpu-memory-utilization, and a variable of the
pod as an entry of K8sConfig.extra_env. No option gives another name for
the file of the engine's resolved arguments, a served name other than the
model of the plan, a cap on the new-token samples of a formal prefill cell
other than its token budget, or a points file at a path of the image or of
a volume; a cell runs with what the collector sets for each, which
python/aisim/collector/README.md gives under "SGLang cells".`
The rule is for these two keys of `mainContainer` alone; what any other
key of the pod spec does is not changed by it. A `--generator-config`
file that also serves a campaign of Dynamo's vLLM worker, whose cells take `args`
and take a `command` that starts with `python3 -m dynamo.vllm`, cannot hold them
for an SGLang plan or for a plan of AISim's vLLM launcher. No plan of Dynamo's
worker is refused for them.

The key is refused for being there and not for what its list asks for, so
the refusal is the same for every list. It names four of the settings for
which such a list can ask for a value that no option gives. A cell of a
plan without the key runs with these:

- The file of the engine's resolved arguments (`--dump-config-to` in such
  a list) is `resolved-config-node0.json`, beside the result files of the
  cell.
- The served name (`--served-model-name`) is the model of the plan, the
  name given with `--model-path` where the option is given. With the
  weights on a volume (`--model-cache NAME:MOUNT:SUBPATH`) the engine
  loads them from their path in the volume and serves them under the same
  name, so the model of the plan is the way to choose the served name, and
  the plan and its rows carry it.
- The cap on the new-token samples of a prefill cell
  (`--prefill-max-new-token-samples`) is the token budget of the cell
  (`--fpm-max-prefill-isl`, or `--fpm-max-num-batched-tokens` without it;
  `engine.limits.max_num_batched_tokens` of its request). In a `--smoke`
  run it is 2. No option sets it to another number. With
  `--fpm-benchmark-points-file` the points of a prefill cell are those of
  the file, each within the budget, and no cap applies.
- A points file (`--benchmark-points-file`) is the file of
  `--fpm-benchmark-points-file`: the collector reads it where it runs and
  sends its points in the request of the cell. A file at a path of the
  image or of a volume is not read.

An entry of `K8sConfig.extra_env` can stand for the variable of its own
name in the environment of the collector, with the digest of its value in
the place of the value
(`value_from_env` and `value_sha256`, the form of the campaign's
`generator-overrides.json`). Such an entry is a reference, and it holds no
value when the plan is made. Where the name alone decides, a reference is
judged with the plan. Where the value decides, it is judged when its cell
is derived, before the cell is rendered: the cell is refused, or the
collector logs `cell <cell id>: no effect on this cell: K8sConfig.extra_env
sets <names>. An SGLang cell reads none of them, and its result names each
one its pod held.` That line is a warning of the collector's log: under
`python3 -m collector.fpm_forward` it goes to stderr, and under `collect.py`
to stdout and to `collector.log`.

The value that the request takes from an entry stands in clear in
`request.json` and in the request that every result file holds, also where
the entry is a reference, for example a seed or a cap. In the files under
`logs/` and in the other files under `raw/` the collector masks the value
of every entry that `generator-overrides.json` holds as a reference: an
entry given as a reference, and a literal entry under a name that is no
public control of the collector, for example a cap, a dataset address or a
label.

What an entry of `K8sConfig.extra_env` under each of the 37 names does in an
SGLang cell:

| Entry | In an SGLang cell |
|---|---|
| `DYN_BENCH_PREFILL_CONTENT` | `random` and `sharegpt_chain` go into `content.source`, as `seeded_token_ids` and `dataset_text`. An empty value has no effect. Any other value refuses the plan, and so does `random` for a model with expert layers ([MoE cells](#moe-cells)). |
| `DYN_BENCH_CONTENT_SEED` | The value goes into `content.seed`. An empty value, or one with a character below U+0020 such as a tab or a line break, refuses the plan. |
| `DYN_BENCH_PREFILL_REAL_SEED`, `DYN_BENCH_KV_WARMUP` | `on`, `1` and `true`, in upper or lower case, go into the request as `real`: `DYN_BENCH_PREFILL_REAL_SEED` into `state.prefill_prefix`, `DYN_BENCH_KV_WARMUP` into `state.decode_context`. Beside `--fpm-state auto` such an entry is not taken and the request keeps `auto`: the option leaves the state to the run, and the archive of a campaign holds an entry for each switch whether or not one was written. `off`, `0` and `false` refuse the plan, because the launcher stages real cached state only; any other value, an empty one included, is refused for every backend. |
| `DYN_BENCH_KV_WARMUP_DATASET`, `DYN_BENCH_KV_WARMUP_SHA256`, `DYN_BENCH_KV_WARMUP_CACHE_DIR` | In a cell that sends dataset text the values go into `content.dataset.uri`, `.sha256` and `.cache_dir`; [MoE cells](#moe-cells) has the values that refuse the plan. In a cell that sends seeded token ids, and with an empty value, the entry has no effect. |
| `DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES` | In a formal prefill cell without a points file the value goes into `workload.points.caps.prefill_batch_size_samples` ([Prefill batch sizes](#prefill-batch-sizes)). In every other cell the entry has no effect. |
| `DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES`, `DYN_DECODE_MAX_BATCH_SIZE_SAMPLES` | In a formal decode cell without a points file the values go into `workload.points.caps.decode_context_token_samples` and `workload.points.caps.decode_batch_size_samples`. In every other cell the entry has no effect. |
| `DYN_BENCHMARK_MAX_BATCH_SIZE` | In a decode cell without a points file, formal or smoke, the value goes into `workload.points.caps.decode_max_batch_size`. In every other cell the entry has no effect. |
| `DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES`, `DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES` | No effect in any cell. |
| `DYN_FPM_WORKER_ID` | The value goes into `run.label`. An empty value refuses the plan. |
| `DYN_BENCHMARK_MODE`, `DYN_BENCHMARK_POINTS_FILE`, `DYN_BENCHMARK_WARMUP_ITERATIONS`, `DYN_BENCHMARK_OUTPUT_PATH`, `DYN_BENCHMARK_TIMEOUT`, `DYN_FPM_GC_POLICY`, `DYN_FPM_GC_FREEZE_INTERVAL_S`, `DYN_BENCHMARK_TIMING_SOURCE` | No effect, whatever the value. |
| `DYN_FORWARDPASS_METRIC_PORT` | No effect with a port from 1 through 65535. Any other value refuses the plan. |
| `DYN_BENCHMARK_RANDOMIZE_KDA_STATE`, `DYN_BENCHMARK_HYBRID_LIVE_STATE` | `1`, `true`, `yes` and `on`, in upper or lower case, refuse the plan. Any other value has no effect. |
| `DYN_FPM_BENCH_COLLECT_IMBALANCED` | `1`, `true`, `yes` and `on`, in upper or lower case, refuse the plan. `0`, `false`, `no` and `off` have no effect. Any other value refuses the plan. |
| `DYN_BENCHMARK_COLLECT_IMBALANCED` | Not read beside an entry `DYN_FPM_BENCH_COLLECT_IMBALANCED`. Alone, `1`, `true`, `yes` and `on` refuse the plan, and any other value has no effect. |
| `DYN_BENCH_POOL_TAG` | An empty value has no effect. Any other value refuses the plan. |
| `DYN_BENCHMARK_PREFILL_GRANULARITY`, `DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY`, `DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY`, `DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY`, `DYN_BENCHMARK_DECODE_BATCH_GRANULARITY`, `DYN_BENCH_GIANT_KV_REPEATS`, `DYN_BENCH_GIANT_KV_THRESHOLD`, `DYN_FPM_BENCHMARK_OUTPUT_PATH`, `DYN_BENCHMARK_POWER_WINDOW_S` | Refuse the plan, whatever the value. |

The collector reads a cap as a whole number in every cell whose own
argument list does not set that cap, also where the entry has no effect in
that cell. A value that is no whole number, or is below 2 (below 1 for
`DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES` and `DYN_BENCHMARK_MAX_BATCH_SIZE`),
therefore refuses every plan that holds such a cell: a plan of both phases,
for a prefill cap a plan of the decode phase alone, and for a decode cap a
plan of the prefill phase alone. An option and an entry that give
one field of the request different values refuse the plan as well
(`K8sConfig.extra_env sets DYN_BENCH_CONTENT_SEED, and --fpm-content-seed
gives content.seed of the request another value. Give the setting once.`).
An entry that switches real cached state on beside `--fpm-state auto` is
no such pair (the table above).
A refusal names the place of the entry, its name, the reason and the way
on: `K8sConfig.extra_env sets DYN_BENCH_POOL_TAG: it is not supported.
Remove it.`

Three names are not an operator's to set, whatever the value: the launch of
a cell sets `FPM_DISCOVERY`, `FPM_EXITS_WHEN_DONE` and
`FPM_RESULT_SCHEMA_VERSION` itself, and the cell would run with the value
of the launch. An entry of `K8sConfig.extra_env` or of the pod spec under
one of them refuses the plan when it is made (`K8sConfig.extra_env sets
FPM_DISCOVERY: the launch of a cell sets this variable itself, and no entry
changes its value. Remove it.`).

On Slurm a cell inherits the environment of the collector, and an SGLang
cell reads none of the 37 names. With `--fpm-executor slurm` the plan is
therefore refused when it is made if that environment holds one of 23 of
them, also with an empty value: on a formal run, with `--smoke`, with
`--resume` and with `--plan-only`, and before a folder is written. A
repeatability run with the Slurm executor is refused the same way before it
writes anything: it loads the plan of its source and makes none, so it
holds the names by itself. The refusal names the variable and not its
value. It reads `the environment of
the collector sets <NAME>: a cell on Slurm inherits it, and an SGLang cell
reads no such variable. Unset it before the collector is started;` and ends
in one of six ways:

| The refusal ends | Names |
|---|---|
| `an SGLang cell has no such setting.` | `DYN_BENCHMARK_PREFILL_GRANULARITY`, `DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY`, `DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY`, `DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY`, `DYN_BENCHMARK_DECODE_BATCH_GRANULARITY`, `DYN_BENCHMARK_COLLECT_IMBALANCED`, `DYN_FPM_BENCH_COLLECT_IMBALANCED`, `DYN_BENCHMARK_RANDOMIZE_KDA_STATE`, `DYN_BENCHMARK_HYBRID_LIVE_STATE`, `DYN_BENCH_POOL_TAG`, `DYN_BENCH_GIANT_KV_REPEATS`, `DYN_BENCH_GIANT_KV_THRESHOLD` |
| `the cap is given as an entry of K8sConfig.extra_env under the same name.` | `DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES`, `DYN_DECODE_MAX_KV_READ_TOKEN_SAMPLES`, `DYN_DECODE_MAX_BATCH_SIZE_SAMPLES`, `DYN_BENCHMARK_MAX_BATCH_SIZE` |
| `an entry of K8sConfig.extra_env under the same name has no effect on an SGLang cell.` | `DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES`, `DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES` |
| `the seed is given by --fpm-content-seed or as an entry of K8sConfig.extra_env under the same name.` | `DYN_BENCH_CONTENT_SEED` |
| `the dataset of a cell that sends dataset text is given by entries of K8sConfig.extra_env under the same names.` | `DYN_BENCH_KV_WARMUP_DATASET`, `DYN_BENCH_KV_WARMUP_SHA256`, `DYN_BENCH_KV_WARMUP_CACHE_DIR` |
| `the label is given as an entry of K8sConfig.extra_env under the same name.` | `DYN_FPM_WORKER_ID` |

Several names give one sentence each, joined by a blank. The other 14
names do not refuse the plan: one line on stderr, which begins
`fpm_forward: no effect on an SGLang cell: the environment of the collector
sets`, names them. Unset the name in every case. A name that an entry of
`K8sConfig.extra_env` gives is the entry's, and the environment may then
hold it. Such an entry is part of the plan hash, so a campaign that was
started without the entry cannot be resumed with it. The two prefill token
caps are only to be unset, because an entry under either name has no effect
on an SGLang cell. The three dataset names are only to be unset where the
cells of the plan send seeded token ids.

A resume of a campaign of SGLang cells starts no pod for a passed cell and
reads two things of it again: the files it left, and the entries of
`K8sConfig.extra_env` under the 37 names.

- **The files.** The resume opens the rank files and the merged file in
  the pod folder under the cell's `raw/`, and `request.json` and
  `launch.json` of the cell folder. Files that contradict the cell fail a
  cell that awaits publication, and `--resume --resume-retry-failed`
  collects it again. A file that is missing or cannot be read does not
  fail the cell. The cell stays passed with the record it had, the resume
  logs `Skipping metadata refresh for passed FPM cell <cell_id>:` with the
  reason, and no pod is started for the cell, with `--resume-retry-failed`
  or without. The publication reads the files once more and is refused
  with the same reason. Put the file back, or collect the campaign again
  in folders of its own.
- **A rank file of another shape.** A rank file that does not name the
  schema `aisim.selfbench.result` and the schema version 4 is not read,
  and its cell is treated like one with a missing file. The reason begins
  `<path> is not a result of the self-benchmark contract`. A resume from
  another source revision than the one of the campaign is refused before
  that, with `FPM checkpoint does not match the current frozen plan`,
  because the revision is part of the plan hash; the file is reached where
  `FPM_COLLECTOR_SOURCE_REVISION` holds the revision at one value. Collect
  such a campaign again in folders of its own.
- **The entries.** An entry with a literal value needs no variable, so a
  resume with the same `--generator-config` file needs none. A reference
  needs its variable with the original value in every cell whose rule
  reads the value of the entry, also in a passed cell. Without it the
  files of a passed cell are checked all the same. Where they are in
  order, the cell stays passed, its record is not read again, and the
  resume logs one line for it: `Skipping metadata refresh for passed FPM
  cell <cell_id>: archived environment <NAME> requires the original value
  in the caller's environment`. Where they contradict the cell, the cell is
  failed and the line holds the contradiction; where they cannot be read,
  the line holds the error of the file. Neither of those two lines names
  the variable. Before it starts a cell, the collector holds every
  reference of the campaign against its variable: with a variable missing
  or changed it ends the run with the same `archived environment` text,
  and no pod is started.

An SGLang cell runs on one node. A plan with a cell of more GPUs than a node of
the system holds is refused when it is made (`a cell of more than one node (16
GPUs on h200_sxm, whose nodes hold 8) is not supported with --backend sglang`),
and the message names the largest `--fpm-max-gpus`. Where the system file names
no node size, the cell is refused when it is rendered, before a pod is
scheduled. The plan is refused as well for a
KV-cache dtype that SGLang does not take (`int8`), and for a literal entry
of `K8sConfig.extra_env` that switches `DYN_BENCH_KV_WARMUP` or
`DYN_BENCH_PREFILL_REAL_SEED` off (the launcher stages real cached state
only), that sets `DYN_BENCH_PREFILL_CONTENT` to another word than `random`
and `sharegpt_chain`, or that sets it to `random` for a model with expert
layers ([MoE cells](#moe-cells)). A state switch given as a reference is
refused when the inputs are loaded, for every backend (`DYN_BENCH_KV_WARMUP
must be a literal on/off, 1/0 or true/false string`). A content word given
as a reference holds no value when the plan is made. A word that the
launcher does not accept refuses its cell before the cell is rendered. A
word that the collector takes for no backend ends the run before a cell is
started (`collection control DYN_BENCH_PREFILL_CONTENT has an unsupported
content mode`).

The collector derives the settings of an SGLang cell as it derives those of
a vLLM cell and writes them into the request. Every flag of its argument
list for the cell has a row in `_COLLECTOR_FLAGS` of `sglang_backend.py`,
which names the request field the flag sets or says that the request takes
nothing from it; a flag without a row refuses the cell (`SGLang
self-benchmark cell refused: the vLLM flag <flag> has no SGLang
translation`). From the request alone `SglangBackend.render` makes the
launch of the cell: the launcher's command, which is `--request` with the
request file, `--` and SGLang's arguments, and a gate without etcd whose
engine ends by itself (`FPM_DISCOVERY=none` and `FPM_EXITS_WHEN_DONE=1` in
`fpm_env.sh`). The Generator writes the resource Pod, `fpm_env.sh` and
`run.sh` for that launch, and `run.sh` holds the command as it is and
exports no `DYN_*` variable of its own: an entry of `K8sConfig.extra_env`
under a public control of the collector that the request does not take is
exported there as it is given. The render writes `request.json` and
`launch.json` beside them. The cell stages every `runtime/selfbench_*.py`
file, which are the contract and the modules that every backend of the
self-benchmark shares, every `runtime/sglbench_*.py` file, which are the
launcher's own modules and `sglbench_preflight.py`, in the place of
`preflight.py`, and `request.json`.

`collector-provenance.json` records `runtime.backend` as `sglang` and the
version of the installed `sglang` distribution as `runtime.backend_version`.
Validation requires that version to equal the `engine.version` the
launcher wrote into every rank file. Publication into the packaged data
tree refuses a data label that has no measured data there, and the tree holds
none for SGLang 0.5.22 or 0.5.23, so a formal SGLang table labelled with its
release needs `--fpm-database-root`.

The prefill table of an SGLang cell starts at one new token per request and
holds both sides of the first step of SGLang's prefill graphs. SGLang runs a
prefill batch with a captured graph only when the size it pads the batch to
holds at most twice the batch's own tokens. Its default sizes start at 4, so
a batch of one new token runs without a graph and a batch of two to four
with the graph of 4, which is another time: in the MoE cells collected on
H200 a batch of one new token took 36 to 48 ms and a batch of four took 5 to
7 ms. The launcher therefore plans 1 and 2 new tokens per request beside the
graph sizes (`prefill_new_token_axis` in `runtime/sglbench_grid.py`), and
the two values do not count against the cap of that axis
(`workload.points.caps.prefill_new_token_samples` of the request).

SGLang chooses the graph by the total new tokens of a batch, so a batch of
two or more requests crosses a graph size at another count per request than
one request does. With the sizes 4 and 8, two requests of 2, 3 and 4 new
tokens each run the graphs of 4, 8 and 8. The axis above holds 2, 4 and 5,
and from those rows the reader would price two requests of 3 tokens halfway
between a row of the graph of 4 and a row of the graph of 8. The launcher
therefore plans each batch size of two or more requests on both sides of
every step that the axis samples for one request: `t // b` and `t // b + 1`
new tokens for `b` requests at a step after a total of `t` tokens
(`prefill_batch_step_tokens`). A value that the axis does not hold is
planned for those batch sizes only. These rows were added on 2026-11-30 and
no cell has been collected with them: the rule was read in SGLang's source
at both releases, and the unit tests publish such a grid with typed-in times
and read two requests of 3 tokens back at the time of the larger graph. With
SGLang's default graph sizes and the caps of a formal cell, the prefill grid
that had 3,347 points has 4,029, about a fifth more, and its grid digest
differs from that of every cell collected before.

The 2 was added on 2026-11-23. Every cell named in this file, except the DEP
cells and the pure TP cells collected that day, was collected before that, with an axis of 1, 4, 5,
8 and so on, and the point counts given for those cells are the counts of
that grid. From such a table AISim's
reader prices a prefill of 2 or 3 new tokens on the line between a row
without a graph and a row with one: for 8 such steps of a served engine the
prediction was 3.7 times the measured time. With the 2 a cell plans it at
each of its batch sizes: 3,347 points where the formal DEP prefill cell had
3,314, and 8 where a smoke prefill cell had 6. Its grid digest differs,
so rank files of an earlier collection cannot be mixed with new ones, and
its rows reach a table only in a root that does not hold the cell yet
(first publisher wins). The rule is read from SGLang's source at both
releases, and the unit tests publish a grid with typed-in times and read it
back at 2 and 3 new tokens. On an engine the row has been collected with the
default grid in two prefill cells of `Qwen/Qwen1.5-MoE-A2.7B` at SGLang
0.5.23 on two H200 GPUs, both on 2026-11-23: the DEP cell
([DEP cells](#dep-cells)) and the pure TP cell ([MoE cells](#moe-cells)). In
the DEP cell one request of two new tokens on each rank took 8.2 to 8.8 ms,
as one of four new tokens did, and one of one new token 45 to 50 ms. SGLang's
own batch lines show every batch of one request with two new tokens with a
captured graph, and from that table the reader answers 8.3 ms for 2 and for 3
new tokens. In the pure TP cell one request of two new tokens took 5.1 to
5.8 ms, one of four 4.9 to 6.1 ms and one of one new token 36 to 39 ms. Smoke
grids held the row in the DEP, pure TP and TEP prefill cells at 0.5.23 and in
the pure TP prefill cell at 0.5.22.

An SGLang table carries these deviation notes. Each lives at the code that the
item names. The first two are differences from AISim's generated SGLang
serving deployment, and the last two apply to DEP cells only
([DEP cells](#dep-cells)):

- Mixed chunk and the decode graph list (`sglang_backend.py`,
  `SglangBackend.render`). The
  generated serving deployment switches mixed chunk on and passes its own
  decode graph list. The launcher refuses mixed chunk and the cell passes no
  graph list, so the table measures SGLang's defaults for both. For the
  decode rows this sets the scope of the table, given at the top of this
  section: they are those of SGLang's own graph sizes. A cell of a plan that
  measures power passes `--disable-cuda-graph` and runs without graphs.
- Context length (`sglang_backend.py`, `_context_length`).
  `--fpm-max-model-len -1`, the
  default, means vLLM's auto-fit. For SGLang no context length is passed and the
  model's own limit applies.
- Environment (`selfbench_host.py`, `render_cell`). The cell keeps the
  environment the
  Generator renders for the hardware, for example `NCCL_CUMEM_ENABLE=1`. The
  generated serving deployment gets the same variables, so this differs only
  from a plain SGLang start, where SGLang chooses that variable itself.
- Releases (`sglang_backend.py`, `SglangBackend.check_plan_inputs`). The
  launcher accepts two SGLang releases, and neither is the collector's operator
  pin (`0.5.21` in `framework_manifest.yaml`). The formal FPM path does not
  consult that pin for any backend.
- Power (`sglang_backend.py`, `SglangBackend.check_plan_inputs`). A plan of
  Dynamo's vLLM worker measures the GPU power of each point by default. An
  SGLang plan measures it only with `--fpm-measure-power`, for two points of
  a dense model at TP 2 and DP 1 on SGLang 0.5.23 without CUDA graphs;
  outside that scope the option is refused.
- KV cache of a `bfloat16` cell (`runtime/sglbench_rules.py`,
  `KV_ARGUMENTS`; `sglang_backend.py`, `SglangBackend.render`). A cell
  whose KV-cache dtype is `bfloat16` passes `--kv-cache-dtype auto`, as the
  generated serving deployment does, where a vLLM cell with that dtype
  passes `bfloat16`. Its rows carry `bfloat16`. For some checkpoints SGLang
  makes an FP8 KV cache of `auto`. The pod holds the dtype the engine
  stored against the label of the cell and ends the run before the first
  request is sent when the label does not stand for it, with a failed
  result, so such a cell publishes no row.
  [KV cache of a bfloat16 cell](#kv-cache-of-a-bfloat16-cell) names the
  checkpoints and says what to do when a cell is refused.
- Static memory of a DEP prefill cell (`sglang_backend.py`,
  `SglangBackend.render`). The cell
  writes the chunk size as the token budget times the number of ranks, so
  that each attention-DP rank gets the whole budget, as a vLLM rank does.
  SGLang works out the share of GPU memory for weights and KV pool from the
  written number. With the default budget the KV pool of a rank is then
  smaller than with the budget written unchanged, and smaller still with
  more ranks, unless the plan sets `--fpm-gpu-memory-utilization`. The cell
  passes a share only when the plan gives one. "DEP cells" below has the
  measured numbers, how a pool that is too small shows, and what to set
  then.
- Input blocker of a DEP cell (`runtime/sglbench_launcher.py`). The launcher
  switches on SGLang's input blocker, which serving does not use. Its poll
  over all ranks is inside every measured decode step; a prefill time also
  spans one receive step with the poll, and its effect there was not
  measured.

#### KV cache of a bfloat16 cell

A plan gives a cell the KV-cache dtype `bfloat16` when
`--fpm-kv-cache-dtypes` names it, and when the option is left out and AISim
takes the checkpoint's own KV cache for bfloat16. The cell passes
`--kv-cache-dtype auto`, and every row of it carries `bfloat16` as
`kv_cache_dtype`. With `auto` SGLang stores the dtype it loads the model
in, unless one of its own rules puts an FP8 KV cache (`fp8_e4m3`) in its
place. The pod therefore records what the engine stored and holds it
against the label of the cell before it sends the first request, and
validation holds it again.

The `engine.kv_cache` block of every result file of a run that completed
has two keys for it, beside the label of the cell (`dtype`):

- `argument` is the argument after SGLang resolved it: `auto`, or the
  choice that the command or one of SGLang's overrides named. The
  launcher reads it before the engine is built.
- `stored_dtype` is the dtype the engine built its KV pool with, as the
  text of a torch dtype, for example `torch.bfloat16` or
  `torch.float8_e4m3fn`. The recorder reads it in every scheduler process,
  from the model runner (`ModelRunner.kv_cache_dtype` in
  `srt/model_executor/model_runner.py`), once the model is loaded. A run
  whose scheduler processes report different dtypes fails in the pod
  (`rejected: scheduler processes disagree on kv_cache_stored_dtype`).

The stored dtype must be one the label of the cell stands for, for every
SGLang cell, of a dense and of an MoE model. The rule is
`kv_stored_dtype_check` in `runtime/sglbench_rules.py`, and its row in
`checks` of a result has the name `kv_cache.stored_dtype`. The pod holds
it once the engine is built, before the first request is sent, and
validation holds it again in every rank file (`validate_collection` in
`selfbench_host.py`, through the contract validator of
`runtime/selfbench_contract.py`):

| KV-cache dtype of the cell | Stored dtype | Resolved argument |
|---|---|---|
| `bfloat16` | `torch.bfloat16` | not required |
| `fp8` | `torch.float8_e4m3fn` | not required |
| `nvfp4` | `torch.float4_e2m1fn_x2` | `nvfp4` |

A float16 pool is refused for a `bfloat16` cell, although its values are as
wide. AISim has no KV-cache dtype for float16, so the rows would carry
`bfloat16`, and a lookup for a bfloat16 engine would match a time measured
with a float16 pool. A `bfloat16` cell of a checkpoint that SGLang loads in
float16 therefore publishes no row. Such a checkpoint cannot be collected
until the tables carry a KV-cache dtype of their own for float16.

`nvfp4` is the KV-cache dtype AISim infers for a checkpoint whose
quantization config declares an NVFP4 KV cache. No plan carries it today.
Planning refuses such a checkpoint with `unsupported FPM KV-cache dtype
'nvfp4'`, unless `--fpm-kv-cache-dtypes` names another dtype for its cells,
and the option cannot name `nvfp4`. No packaged model config declares such
a cache either. The rule holds the row of the table all the same, and no
cell reaches it: the render of a cell, the pod and validation each refuse
a request with that label (`engine.kv_cache_dtype = nvfp4 is not
supported: no SGLang cell with an NVFP4 KV cache has run on an engine`).
For that label the rule requires the resolved argument as well. SGLang
stores its two 4-bit KV
caches, `nvfp4` and `fp4_mx_block16`, in the same torch dtype, and the pool
of a model without MLA attention takes its recipe from the argument
(`resolve_kv_cache_quant` in
`srt/layers/quantization/fp4_kv_cache_quant_method.py`). SGLang accepts the
argument on a Blackwell GPU of compute capability 10 or 12 only
(`handle_kv4_compatibility` in `srt/arg_groups/kv_cache_hook.py`), and it
builds no engine with it for a model with MLA attention: the argument makes
`trtllm_mha` the decode backend, which refuses such a model
(`srt/layers/attention/attention_registry.py`). Which prefill path such a
cell would measure follows the GPU. At capability 10 prefill reads the
packed cache as it is, and elsewhere through an FP8 workspace, unless the
command names `--prefill-kv-cache-dequant-dtype`, which no cell writes. The
resolved value is in `resolved-config-node0.json` and not in a result
file.

For a `bfloat16` and an `fp8` cell the resolved argument does not decide.
The rule `kv_cache.argument` holds it against the argument the cell is
sent with, `auto` or `fp8_e4m3`; where SGLang resolved another one, the
row in `checks` has the verdict `adjusted` and the run goes on. SGLang
stores `torch.float8_e4m3fn` for its argument `mxfp8` as well, which
builds another pool. No cell asks for that argument and no override of
SGLang read at either release gives it. Validation refuses files whose
`engine.argv` is not the `engine_argv` of the cell's `launch.json`, so
the files of a pod that ran `mxfp8` would pass for an `fp8` cell only
where SGLang itself made `mxfp8` of `fp8_e4m3`.

The pod holds the rule once the engine is built, on the dtype every
scheduler process reported. A run whose engine stored another dtype than
the label of its cell stands for ends there, before the first request is
sent, with the reason `resolved_facts_mismatch`:

```text
resolved_facts_mismatch: kv_cache.stored_dtype: the label 'bfloat16'
stands for the stored dtype 'torch.bfloat16'
```

The message is one line; it is wrapped here. The launcher prints it after
`[sglbench] FAILED: `, and every rank file of the run, a failed result,
holds it in `errors`. The failing row of `checks` in that file holds the
label as `requested` and the stored dtype as `resolved`, and
`engine.kv_cache` holds the resolved argument and the stored dtype. No
merged file is written. The cell fails and publishes no row.

Validation holds the rule again on the files of a run that completed. A
result without `engine.kv_cache.stored_dtype`, or with a value there that
is not text, is refused, and so is a result whose `checks` lack the row
the rule gives for its `engine` block. A KV-cache dtype without a row in
the table, `int8`, is refused when the plan is made (`SGLang
self-benchmark cell refused: --fpm-kv-cache-dtypes int8: SGLang accepts
auto, fp8_e5m2, fp8_e4m3, mxfp8, bf16, bfloat16, nvfp4, fp4_mx_block16`).

A rank file that is not a result of the self-benchmark contract, as the
file of a cell that another collector revision collected can be, is not
read by this check: validation refuses it for its shape, with a text that
ends `collect the cell again in another output directory`.
[SGLang cells](#sglang-cells) says what a resume does with such a cell.

What the recorder reads was read in SGLang's source at 0.5.22 and 0.5.23.
On 2026-11-25 the check ran on H200 GPUs with one dense model
(`Qwen/Qwen3-0.6B`), on five smoke cells collected through the collector:
with SGLang 0.5.23 a prefill cell on one GPU for each of `bfloat16` and
`fp8` and a `bfloat16` prefill cell at a tensor-parallel size of 2, and
with SGLang 0.5.22 a decode cell on one GPU for each of the two. The
`bfloat16` cells recorded `torch.bfloat16` with the argument `auto`, the
`fp8` cells `torch.float8_e4m3fn` with `fp8_e4m3`, both scheduler processes
of the cell on two GPUs recorded the same dtype, and all five cells passed.
The files of each cell, held against every other KV-cache dtype by a call
of the validator with the label replaced, were refused: for the other of
`bfloat16` and `fp8` with a text that named the label, the stored dtype
it stands for and the stored dtype found, and with a `no rule says` text
for `int8` and for `nvfp4`, which had no row of the table then. The files
of the runs are not kept in this repository.

Not run on an engine: a checkpoint for which SGLang makes an FP8 pool of
`auto`, the case the check is there for; a model SGLang loads in float16; a
cell of an MoE plan or under DP attention with the two keys; scheduler
processes that disagree; the pod ending a run for its stored dtype; a
refusal inside a collection; an `nvfp4` cell, whose row of the table was
read in SGLang's source at both releases. These have run in the unit
tests only, on typed-in result files and on files the launcher writes
there against a FAKE of SGLang whose FAKE schedulers hold a FAKE dtype.

SGLang's rules say when a `bfloat16` cell stores FP8 and is refused. They
were read in SGLang's source at 0.5.22 and 0.5.23, not run:

- A DeepSeek sparse-attention model on a GPU of compute capability 10 or
  above, the B200 class (`_dsa_kv_cache_dtype_default` in
  `srt/arg_groups/overrides.py`). SGLang takes a model for one by its
  architecture name and an `index_topk` in its config (`is_deepseek_dsa` in
  `srt/configs/model_config.py`); the packaged configs of the architectures
  `DeepseekV32ForCausalLM`, `GlmMoeDsaForCausalLM` and
  `Glm5NextForConditionalGeneration` are of this kind. The last keeps its
  `index_topk` in `text_config`, and SGLang's config class copies it to the
  top (`srt/configs/glm5_next.py`). A config with `learnable_sink` keeps
  bfloat16, and so does every such model on a GPU below that capability, an
  H200 for one.
- `DeepseekV4ForCausalLM`, on every NVIDIA GPU
  (`_deepseek_v4_kv_cache_dtype` in the same file). Planning refuses a
  model whose config names that architecture ([MoE cells](#moe-cells)).
- At 0.5.23 only: `MuseSparkForConditionalGeneration`
  (`_muse_spark_overrides` in the same file), and a MiniMax-M3 checkpoint
  that declares MXFP8 weights with NVFP4 packed experts. On a Blackwell GPU
  SGLang turns the argument into `fp8_e4m3`
  (`srt/arg_groups/model_overrides/minimax_m3.py`), and the pool it then
  builds packs keys and values as NVFP4 (below). On another GPU the
  argument stays `auto`, and a comment in that file says the KV dtype then
  stays the model's. The quantization config SGLang builds for such a
  checkpoint always names FP8 as its KV-cache algorithm, though
  (`srt/layers/quantization/minimax_m3_nvfp4.py`), so by the next rule the
  engine would store FP8 there as well. Which of the two holds on a GPU
  that is not Blackwell was not run. SGLang applies the MiniMax-M3 rule to
  the architectures `MiniMaxM3SparseForCausalLM` and
  `MiniMaxM3SparseForConditionalGeneration`, and planning refuses a model
  whose config names either ([MoE cells](#moe-cells)).
- A checkpoint whose quantization config asks for an FP8 KV cache: a
  `kv_cache_quant_algo` of `FP8`, for a ModelOpt checkpoint a
  `kv_cache_scheme` of 8-bit floats
  (`srt/layers/quantization/modelopt_quant.py`), or for a
  compressed-tensors checkpoint a static, symmetric `kv_cache_scheme` of
  8-bit floats for the whole tensor
  (`srt/layers/quantization/compressed_tensors/compressed_tensors.py`). The
  first three rules act when SGLang resolves its arguments. This one acts
  later, in each scheduler process once it has loaded the model
  (`configure_kv_cache_dtype` in `srt/mem_cache/kv_cache_dtype.py`). It
  reads the quantization config that the loaded model keeps. Not every
  model class keeps one, and which of a checkpoint's config files SGLang
  builds it from depends on the checkpoint, so a key in `config.json` or
  `hf_quant_config.json` is a strong sign and not the proof.

Where no rule applies, the dtype of the model is not always bfloat16
either. For a config that names float16 it is float16, and for one that
names float32 or no dtype it is float16 unless the model is a Gemma
(`_get_and_verify_dtype` in `srt/configs/model_config.py`). Such a cell
stores float16 and is refused as a `bfloat16` cell: it publishes no row.

The 97 packaged model configs were held against the rules on 2026-11-24:
the architecture names and config keys above, beside the KV-cache dtype
AISim itself takes for each checkpoint. No engine ran for it, and whether
SGLang loads each of these checkpoints was not checked. The configs under
a rule are of two kinds:

- For most of them AISim takes the checkpoint's KV cache for FP8 as well.
  These are the DeepSeek V3.2 and V4 configs, the GLM-5 and GLM-5.3-Flash
  configs that AISim takes for FP8, and the other checkpoints with FP8 or
  NVFP4 weights whose quantization config names an FP8 KV cache. No SGLang
  plan is made for those of them that name `DeepseekV4ForCausalLM` or
  `GlmMoeDsaForCausalLM` or that have an FPM execution identity (DeepSeek
  V4.1, GLM-5.3-Flash) ([MoE cells](#moe-cells)). For the others a plan
  without `--fpm-kv-cache-dtypes` holds `fp8` cells, which pass
  `--kv-cache-dtype fp8_e4m3`, so the label is the type SGLang is told to
  store. With `--fpm-kv-cache-dtypes bfloat16` their plans hold `bfloat16`
  cells, and each such cell that renders and runs stores an FP8 cache
  where its rule gives one, and is refused.
- For four, AISim takes the KV cache for bfloat16 where SGLang's first rule
  does not: `zai-org/GLM-5`, `zai-org/GLM-5.1`, `zai-org/GLM-5.2` and
  `zai-org/GLM-5.3-BF16`. AISim takes `bfloat16` as the KV-cache dtype of
  their cells without any option, and on a B200-class GPU SGLang would run
  them with an FP8 cache. Their architecture is `GlmMoeDsaForCausalLM`,
  for which an SGLang plan is refused when it is made
  ([MoE cells](#moe-cells)), so none of them reaches the check at these
  releases. No other packaged config that AISim takes for bfloat16 is
  under a rule.

No packaged config has the Muse Spark architecture, and the packaged
`nvidia/MiniMax-M3-NVFP4` config does not meet the MiniMax-M3 rule: it
names `modelopt` as its quantization method and no KV-cache algorithm. A
checkpoint that is not packaged falls under the same rules by its own
config.

The models collected so far, `Qwen/Qwen3-0.6B` and
`Qwen/Qwen1.5-MoE-A2.7B`, are under no rule: neither architecture is named
by one, neither config has a quantization config, and both name bfloat16 as
their dtype. By the source their `bfloat16` cells store `torch.bfloat16`
and pass the check; that has not been run. The resolved arguments kept from
their runs at both releases hold `auto` as the KV-cache dtype; those files
are not in this repository, and they were written before the stored dtype
was recorded.

What to do when a cell is refused:

- **A `bfloat16` cell that stored FP8: plan the cells as `fp8`.** For a
  checkpoint under one of the rules, on a GPU where the rule gives FP8,
  `--fpm-kv-cache-dtypes fp8` plans `fp8` cells. Such a cell passes
  `--kv-cache-dtype fp8_e4m3`, and its rows carry `fp8`, the type the cell
  asks SGLang for and the type the check then requires. No option of a plan
  makes an SGLang cell pass `--kv-cache-dtype bfloat16`: `bf16` and
  `bfloat16` both name the `bfloat16` cell, which passes `auto`. So no
  `bfloat16` table can be collected from SGLang for such a checkpoint on
  such a GPU.
- **Read which rule acted.** The failed rank file holds the resolved
  argument as `engine.kv_cache.argument`, and the row `kv_cache.argument`
  of its `checks` holds it as `resolved`. With `fp8_e4m3` there, one of
  the first three rules turned the argument when SGLang resolved it. With
  `auto`, the fourth rule acted: the quantization config of the loaded
  model asked for FP8. The launcher also writes the resolved arguments to
  `cells/<cell_id>/raw/<pod>/resolved-config-node0.json` before the engine
  is built; `config.server_args.kv_cache_dtype` there is the same value.
- **A stored dtype that no row of the table holds**, for example
  `torch.float32`, or another dtype than `torch.float8_e4m3fn` for an `fp8`
  cell. No rule read in SGLang's source gives one for the command of a
  cell on an NVIDIA GPU, so this is a finding about the engine: keep the
  files of the cell and do not publish them under another label.
- **An `nvfp4` cell.** No plan holds one, and a request with that label is
  refused by the render of a cell, by the pod before SGLang resolves its
  arguments, and by validation (`engine.kv_cache_dtype = nvfp4 is not
  supported: no SGLang cell with an NVFP4 KV cache has run on an engine`).
  The rule wants `torch.float4_e2m1fn_x2` as the stored dtype and `nvfp4`
  as the resolved argument of such a cell, and no run reaches it.

Two cases are outside the check. For DeepSeek V4, SGLang has a unified KV
pool whose dtype does not follow `--kv-cache-dtype` in either direction
(`DSV4PoolConfigurator` in `srt/model_executor/pool_configurator.py`). It
is selected by `SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton`, stores
bfloat16, and stores FP8 when `SGLANG_DSV4_UNIFIED_KV_FP8` is set as well.
The recorder reads the dtype the model runner holds, which follows the
argument. SGLang makes `fp8_e4m3` of `auto` for this architecture, so the
runner holds an FP8 dtype over a pool that by default stores bfloat16; and
with an argument of `bfloat16` it would hold bfloat16 over a pool that
stores FP8 under the second variable. No cell reaches either case at these
releases. Both variables take effect on an AMD GPU only
(`is_unified_kv_triton` and `is_unified_kv_fp8`, in
`kernels/ops/attention/dsv4/unified_kv_kernels/env_gate.py` at 0.5.22 and
in `srt/layers/attention/dsv4/unified_kv_gate.py` at 0.5.23), where the
launcher refuses to run. No cell passes `bfloat16`: a cell of a plan
passes `auto` or `fp8_e4m3`. And planning refuses a model whose config
names `DeepseekV4ForCausalLM`, and no plan is made for a DeepSeek V4.1
model, which has an execution identity and which SGLang runs under that
name ([MoE cells](#moe-cells)). SGLang takes two other names for DeepSeek
V4, `DeepseekV4ForCausalLMNextN` and `DeepseekV4ForCausalLMDSpark`, which
it gives the draft model of a DeepSeek V4 checkpoint. A model whose config
names one of them is planned. Both names are in SGLang's set of hybrid
sliding-window architectures, so the launcher refuses such a model in the
pod if SGLang builds an engine for it. This was read in the source at both
releases, not run. A change that admits such a pool has to refuse both
variables or record the dtype of that pool.

The second case is at 0.5.23 only. For a MiniMax-M3 checkpoint with NVFP4
packed experts on a Blackwell GPU, the pool packs its keys and values as
NVFP4 (`MiniMaxM3Nvfp4KVPool` in `srt/mem_cache/minimax_m3_nvfp4_pool.py`),
while the argument must be `fp8_e4m3` and the model runner holds the FP8
dtype. An `fp8` cell of such a checkpoint would therefore pass over an NVFP4
pool. No cell reaches it: planning refuses a model whose config names
`MiniMaxM3SparseForConditionalGeneration` or `MiniMaxM3SparseForCausalLM`,
the two architectures SGLang builds that pool for
([MoE cells](#moe-cells)), and the packaged config does not meet
SGLang's rule for such a checkpoint. This was read in the source, not run. A
change that admits those cells has to record the class of the pool or refuse
that quantization.

#### MoE cells

For an MoE model an SGLang plan holds four kinds of cell: the one-GPU cell
(strategy `single`); the pure TP cell (strategy `pure_tp`), where every
tensor-parallel rank holds a slice of every expert; the TEP cell (strategy
`tep`), which has one data-parallel rank and one expert-parallel rank per
tensor-parallel rank; and the DEP cell (strategy `dep`), which has one GPU and
one expert-parallel rank per data-parallel rank and runs with SGLang's DP
attention ([DEP cells](#dep-cells)). The default preset `auto` plans a pure
TP, a TEP and a DEP cell for every GPU count above 1, as it does for vLLM.
`--fpm-parallel-presets pure_tp`, `tep` or `dep` plans one of the three, and
several presets can be given. A plan of one GPU only holds the one-GPU cell
under `auto`, `pure_tp`, `tep` and `dep` alike.

Pure TP was added to the SGLang plan on 2026-11-23, after TEP and DEP. `auto`
planned 3, 5 and 7 cells per phase for `--fpm-max-gpus` 2, 4 and 8 before,
and plans 4, 7 and 10 now when every cell fits the GPUs.
`--fpm-parallel-presets tep dep` plans the earlier set of cells. A width
filter binds only the presets that have its axis. Under `auto` an
expert-parallel or a data-parallel filter (`--fpm-moe-ep-sizes`,
`--fpm-dp-sizes`) therefore leaves the pure TP cells in the plan, as it does
for vLLM; name the presets to get the plan such a filter gave before. The
plan records whether pure TP is admitted, so the plan hash of every SGLang
plan of an MoE model changed with it, also for a plan whose cells are the
same: a campaign that was frozen before cannot be resumed. The ids of the
earlier cells did not change, so a table that holds their rows keeps them
(first publisher wins). Rows collected now carry the new plan hash in
`source_plan_sha256`.

The plan of one and two GPUs with the TEP preset:

```bash
python3 -m collector.fpm_forward \
  --backend sglang \
  --model-path Qwen/Qwen3-30B-A3B \
  --gpu h200_sxm \
  --fpm-max-gpus 2 \
  --fpm-parallel-presets tep \
  --fpm-prefill-cudagraph-policy runtime \
  --fpm-runtime-backend-version 0.5.23 \
  --fpm-backend-version 0.5.23 \
  --generator-set K8sConfig.k8s_image=<SGLang 0.5.23 image> \
  --fpm-database-root <systems data root> \
  --plan-only
```

The render of a TEP or a DEP cell (`SglangBackend.render`) writes `--ep-size`
right after `--tp-size`, with the same value: the expert-parallel size of the
cell, `target.layout.moe_ep` of its `request.json`. For a TEP cell that is
the tensor-parallel size; for a DEP cell it is the number of data-parallel
ranks ([DEP cells](#dep-cells)). This is the size AISim's generated SGLang
serving deployment passes under SGLang's alias `--expert-parallel-size`. A
one-GPU cell and a pure TP cell get no `--ep-size`. SGLang's expert-parallel
size is then its default of 1, and SGLang gives every tensor-parallel rank a
slice of every expert: the command of a pure TP cell of N GPUs is `--tp-size
N` alone. AISim's generated SGLang serving deployment asks for the same
layout with `--tensor-parallel-size N --expert-parallel-size 1`. The render
writes no other MoE flag. The
launcher then checks what SGLang resolved. It requires an expert-parallel size
of 1 or of SGLang's `tp_size`, a `moe_dp_size` of 1, no all-to-all backend
(`moe_a2a_backend` is `none`), no separate TP size for the dense MLP layers
(`moe_dense_tp_size`), no EPLB and no redundant experts, and it refuses an
expert-parallel size above 1 for a model without expert layers. The request
names the layout of the cell (`target.layout`), and the launcher holds the
sizes SGLang resolved against it before the engine is built: a command whose
`--ep-size` is that of the other layout ends the run with status 64 (below). A
layout with both expert sizes above 1, DP attention in any layout other
than DEP, elastic EP, a model with hybrid sliding-window or state-space
layers, a model with an FPM execution identity and a model of the six
architectures named below are refused, each at the step the list gives:

- Planning refuses an execution identity and every topology that is none of
  the four kinds of cell, for example tensor parallelism inside a
  data-parallel rank, or an MoE tensor-parallel size and an expert-parallel
  size that are both above 1. The message names the topology.
- A `GlmMoeDsaForCausalLM` model is refused when the plan is made: the
  collector starts a cell of that model with the vLLM flags
  `--trust-remote-code` and `--reasoning-parser`, and an SGLang cell has no
  translation for them. Any other flag without a translation that the
  collector or a backend policy adds to the argument list of a cell refuses
  that cell when its request is built, before a pod is scheduled; for
  `--kernel-config` the text is `SGLang self-benchmark cell refused: the vLLM
  flag --kernel-config has no SGLang translation`.
- Planning refuses a model under five more architecture names. Each reason
  below is from SGLang's source at 0.5.22 and 0.5.23, which was read; no
  cell of these architectures ran. `DeepseekV4ForCausalLM` is in SGLang's
  set of hybrid sliding-window architectures, and the launcher refuses a
  hybrid model in the pod (below). For
  `MiniMaxM3SparseForConditionalGeneration` and `MiniMaxM3SparseForCausalLM`
  SGLang builds a KV pool of a class of its own, whose sparse index takes
  its dtype by a rule of its own and which at 0.5.23 can be the NVFP4 pool
  of the second case outside the check of the stored dtype (above). The
  launcher holds one dtype against the label of a cell, the one the model
  runner holds, so that check cannot hold such a pool to the label.
  `MiniMaxM3VLForConditionalGeneration` and `MiniMaxM3ForCausalLM` are
  names that the Generator's facts and the packaged config of
  `MiniMaxAI/MiniMax-M3` give MiniMax-M3, and SGLang has no model class of
  either: under such a name it falls back to a class of the `transformers`
  package or fails to load the model. A model under another name that
  SGLang has no class for is planned. A name is looked for in every entry
  of the `architectures` list at the top of the model config the plan
  resolved, the list SGLang reads in a checkpoint's config, and then in the
  architecture the plan records: the first one the nested text decoder
  names where it names one, else the first entry of the list at the top,
  else the `architecture` key of the config or `--model-architecture`. The
  message starts with
  `SGLang FPM collection does not support the architecture`, names the
  architecture and gives the reason, and then says
  `Support for this model in SGLang FPM collection is planned as separate
  work.` For `DeepseekV4ForCausalLM` it ends with one more sentence,
  `The vLLM backend plans this architecture (--backend vllm).` That
  sentence is about the plan: a vLLM plan of such a model is made and its
  cells are rendered; that a cell of the plan passes was not checked.
  The engine arguments that the Generator's facts hold for DeepSeek V4
  reach a vLLM cell when the model path of the plan matches
  `deepseek-ai/DeepSeek-V4-*` or `sgl-project/DeepSeek-V4-*`. A cell of
  Dynamo's vLLM worker also gets none where the weights are read from a path in a
  volume (`--model-cache NAME:MOUNT:SUBPATH`). The message of a MiniMax-M3 name
  has no such sentence: under `MiniMaxM3SparseForCausalLM` and
  `MiniMaxM3VLForConditionalGeneration` the vLLM plan is that of a generic
  MoE model and not of MiniMax-M3. The five are names of DeepSeek V4 and
  MiniMax-M3. The Generator's facts hold engine arguments for the vLLM
  worker of three models, these two and DeepSeek V4.1, and no architecture
  the facts list for one of them gets an SGLang plan; no plan is made for
  DeepSeek V4.1, which has an execution identity. The five are not a list
  of what the launcher cannot measure: a hybrid model under any other name
  is planned, unless it has an execution identity, and refused in the pod
  (below).
- The launcher refuses elastic EP, and DP attention in any layout other than
  the DEP layout, in the pod, when it checks what SGLang resolved, before the
  engine is built.
- A hybrid model that planning does not refuse is planned and rendered.
  Planning refuses `DeepseekV4ForCausalLM` by name (above), and DeepSeek
  V4.1 and GLM-5.3-Flash for their execution identity. The launcher refuses
  any other hybrid model in the pod only after the engine is built, because
  SGLang decides it there: sliding-window layers by its own set of
  architecture names and, for some names of the set and for every name
  outside it, by the config of the model, and state-space layers by the
  class of that config and, for some classes, by fields of it. Planning
  holds one name of that set. By those rules about half of the packaged
  MoE configs that plan and render are hybrid at both releases, among them
  the configs of Llama 4, Gemma 4, MiMo-V2 and gpt-oss by a name of the
  set, and those of Qwen3.5, Nemotron 3 and Kimi K3 by their class, which
  SGLang takes for a model with state-space layers. Try one cell with
  `--smoke --limit 1` before a campaign.
- A TEP or a DEP cell whose GPU count does not divide the model's number of
  experts is planned and rendered and passes the launcher's checks. SGLang
  then stops while it builds the engine, at an assertion of its MoE layer on
  the expert-parallel size. This is read in SGLang's source at both releases
  and was not run. No packaged MoE model has a number of experts that 2, 4 or
  8 does not divide.
- A pure TP cell of an MoE model whose cells are planned and rendered passes
  the launcher's checks, and SGLang can still refuse it while it builds the
  engine. Its rules are on the slice of an expert that one rank holds, which
  is the expert's intermediate size divided by the GPU count. Its MoE layer
  asserts that the GPU count divides the intermediate size; no packaged MoE
  model has an expert intermediate size that 2, 4 or 8 does not divide. For
  a checkpoint with block-wise FP8 weights the slice must also be a whole
  number of weight blocks, and the packaged configs of five checkpoints
  break that on 4 or on 8 GPUs. This is a known limitation of the default
  preset.
  [Pure TP cells that SGLang refuses to build](#pure-tp-cells-that-sglang-refuses-to-build)
  names the checkpoints, says what a refused cell looks like and gives the
  ways around it. The rules are read in SGLang's source at both releases, and
  the block rule ran on an engine once.

Which experts a token is sent to depends on the token, so the cells of an MoE
model send dataset text. In such a run every prompt is text: the cached
prefixes, the new tokens of a prefill point, the decode contexts, the warm-up
and the self-test. A prompt part is a chain of whole conversations of the
dataset, tokenized by the engine's tokenizer and put in an order that the
content seed fixes, each conversation at most once per chain. The first token
of each prompt part is not text: the launcher chooses it so that no two
prompts share a cached prefix that the point did not ask for
(`runtime/sglbench_content.py`). A prefill request of one new token is the
exception. Its one new token is the only token the timed batch computes for
it, so it is text: the token that follows the cached prefix in the same
conversation, or, without a cached prefix, the first token of a
conversation. SGLang never reports the last token of a prompt as cached,
which keeps the cached count of such a request at the planned one without a
token of the launcher's choosing. This was added on 2026-11-30 and has run
in the unit tests only; every MoE cell named in this file sent an id of the
launcher's choosing as that token.

The request of a cell names its content (`content.source`). `--fpm-content`
sets it, and so does an entry `DYN_BENCH_PREFILL_CONTENT` of
`K8sConfig.extra_env`:

| `--fpm-content` | Value of the entry | Content |
|---|---|---|
| `auto`, or not given | no entry, or an empty value | Dataset text for a model with expert layers, seeded token ids for any other model. |
| `seeded_token_ids` | `random` | Seeded token ids. The plan is refused for a model with expert layers. |
| `dataset_text` | `sharegpt_chain` | Dataset text for any model. Set it to collect a dense model with text, for example to try the text path on a small model. |

Any other value of the entry refuses the plan when it is made, `sharegpt` and
another spelling of the two words included, and so does `random` for a model
with expert layers. An entry given as a reference is judged when its cell is
derived ([SGLang cells](#sglang-cells)). An empty value
has no effect: the plan names the entry on stderr, in the line that begins
`fpm_forward: no effect on an SGLang cell:`. `--fpm-content` and an entry
that ask for different contents refuse the plan; give the setting once. For
this test the plan uses the launcher's rule: a model has expert layers when
one of six keys of its config holds a value other than zero, null or empty
(`EXPERT_KEYS` in `runtime/sglbench_compat.py`). The launcher runs the rule
once more on the model config in the pod. When it finds expert layers there
and the request asks for seeded token ids, it ends the run before the engine
is built and exits with status 64. No line of the cell's `run.sh` sets or
clears `DYN_BENCH_PREFILL_CONTENT`, and the launcher does not read it.

Three more entries of `K8sConfig.extra_env` name the dataset of a cell that
sends dataset text. Their values go into the request of the cell
(`content.dataset.uri`, `.sha256` and `.cache_dir`), where they stand in
clear, and no variable of the pod carries them. They have the meaning they
have in Dynamo's vLLM self-benchmark, with two differences: an empty value
counts as unset, and the hash of a local path is compared too.

| Entry | Meaning | When unset |
|---|---|---|
| `DYN_BENCH_KV_WARMUP_DATASET` | A URL (`http://` or `https://`), which is fetched whole, or the path of a file in the pod. A value that begins with another scheme is read as a path. A value with a scheme that carries a query string, or user information before the host, refuses the plan: the request of every cell would hold it in clear. A value that starts with white space refuses the plan as well, whatever follows it. The launcher in the pod holds the request it reads to the same rule and writes no file for such an address. | The file `ShareGPT_V3_unfiltered_cleaned_split.json` of the Hugging Face dataset `anon8231489123/ShareGPT_Vicuna_unfiltered`, the default of Dynamo's vLLM self-benchmark. |
| `DYN_BENCH_KV_WARMUP_CACHE_DIR` | The folder where a URL's file is looked for under its own name, and where it is downloaded when it is not there. | `fpm_datasets` beside the folder `HF_HOME` names, when the launcher can make and write it; else a fresh private folder `fpm_datasets.<random>` under the folder `TMPDIR` names, or under `/tmp`. `/tmp/fpm_datasets` when `HF_HOME` is unset too. |
| `DYN_BENCH_KV_WARMUP_SHA256` | The SHA-256 the file must have, whether it was downloaded, found in the cache folder or given as a path, as 64 hexadecimal digits in lower case. A value of another form refuses the plan. | The pinned hash of the default file when the dataset is the default URL. For any other dataset nothing is compared. |

A value of one of the three that holds a NUL character refuses the plan as
well. These refusals hold for a plan whose cells send dataset text. In a cell
that sends seeded token ids the three entries have no effect and their values
are not read: the plan names them on stderr, in the line that begins
`fpm_forward: no effect on an SGLang cell:`.

A pod without access to the internet cannot download the file. Put it into the
cache folder under its own name, or give its path as the dataset. Either goes
into `K8sConfig.extra_env` of the file that `--generator-config` names:

```yaml
K8sConfig:
  extra_env:
    - name: DYN_BENCH_KV_WARMUP_CACHE_DIR
      value: <folder in the pod that holds the file>
```

Name the cache folder in this way whenever the pod cannot write `fpm_datasets`
beside `HF_HOME`, for example on a read-only model volume. The `run.sh` of an
SGLang cell sets no cache folder: the launcher chooses it, and without the
entry it then takes a fresh private folder, which holds no file, so the
dataset is downloaded in every pod
([A shared model-cache volume](#a-shared-model-cache-volume)).
Give a dataset other than the default together with its hash. Without
`DYN_BENCH_KV_WARMUP_SHA256` the launcher records the hash of the file it read
and compares it with nothing.

A text run never falls back to seeded token ids. When it cannot get its text,
the launcher writes a failed result, exits with status 65, and the cell fails
with one of five reasons. Four are the names of Dynamo's vLLM self-benchmark,
and `dataset_digest_mismatch` is a reason of the self-benchmark contract:

| Reason | What happened |
|---|---|
| `dataset_unavailable` | The file is missing, cannot be downloaded, or cannot be read or parsed. |
| `dataset_digest_mismatch` | The file that was given as a path, found in the cache folder or downloaded does not have the expected hash. A file in the cache folder with another hash is neither deleted nor downloaded again. |
| `dataset_empty` | The dataset holds no conversation the launcher can use. |
| `tokenizer_unavailable` | The engine's tokenizer could not turn the text into token ids. |
| `content_too_shallow` | The text pool holds too few tokens for the longest prompt of the grid, or a prompt used up the pool. |

The launcher finds, hashes and parses the dataset before it builds the engine,
so a missing or damaged dataset costs seconds and no model load. Once the
engine is built it tokenizes conversations in dataset order until its text
pool holds 8,000,000 tokens or the conversations run out. The pool keeps the
token ids of a text as the tokenizer returns them, as Dynamo's vLLM
self-benchmark does. That includes the id of a special token, which a
tokenizer returns for text that holds the written form of that token. The
pool leaves out only an id the model does not count, one at or above the
vocabulary size of its config, and counts what it left out
(`dropped_tokens` in `engine.native.content.pool`). That count is 0 unless the
tokenizer holds ids the model does not have. `dropped_conversations` counts
the conversations of which no id was kept: those made only of such ids, and
one for which the tokenizer returned no id at all. The token ids the
launcher makes up itself, the first token of each prompt part and the seeded
ids of a run without text, stay ordinary ids (`protocol.content.token_range`).

The result file says what was sent. Its `protocol.content` block holds the
content source (`seeded_token_ids` or `dataset_text`), the content seed,
`token_range` and, for a text run, the dataset record: the four keys Dynamo
writes (`path`, `sha256`, `collection_pool`, `conversations`) and `url`,
`downloaded` and `cache_dir`. The record of the text pool is
`engine.native.content.pool`: its four counts and `id_range`, the range of
token ids the pool keeps, written as `[low, high]` for the ids from `low` up
to and not including `high`, as `token_range` is. That range holds
`token_range` and is wider when the model counts ids outside `token_range`.
The checkpoint keeps the dataset record of a decode cell that sent dataset
text as `dataset` under `native_kvwarm` in the record of the cell.
The published rows have no column for the content: `kv_seed_regime` says how
the cached state was produced, not which tokens it holds. The rows of a TEP
cell carry `parallel_strategy: tep` and the cell's `moe_ep`; those of a pure
TP cell carry `parallel_strategy: pure_tp`, the cell's `moe_tp` and a `moe_ep`
of 1; those of a DEP cell are described under [DEP cells](#dep-cells).

The rows take those labels from the plan, so the result of a cell is held
against the cell twice: in the pod, before the engine is built, and on the
collector host, when the result files are validated. The request of a cell
names its layout (`target.layout`) and whether the model has expert layers
(`target.model.has_expert_layers`), and the launcher holds the three sizes
SGLang resolved against them. SGLang's `tp_size` counts every rank of the
engine, so for a model with expert layers `engine.native.tp_size` must be the
cell's `tp` times its `dp`, `engine.native.moe.ep_size` its `moe_ep`, and
`engine.native.attn_dp_size` its `dp`, which is 1 for a cell without DP
attention. Each size must be there as an integer. For a pure TP cell of N
GPUs the three sizes are N, 1 and 1, and for its TEP cell N, N and 1: the
expert-parallel size is all that tells a run of the one from a run of the
other. A run whose sizes are not those of its cell ends before the engine is
built, with a failed result and status 64: the command of a TEP cell that
reaches the pod without `--ep-size`, that of a pure TP cell with it, and a
pod whose launcher finds no expert key in the model config (`EXPERT_KEYS`)
for a cell of a model with expert layers. The row `layout` or
`model.has_expert_layers` of `checks[]` in the result says what differed, for
a TEP cell of two GPUs without the flag `ep_size must be 2, SGLang resolved
1`.

The host runs the same rules over every result file of the cell. It also
holds the request that each file echoes against `request.json` of the cell
folder, and the layout of that request against the cell. For a model with
expert layers `protocol.content.source` must be `dataset_text`: a result that
is not a failed one and names another source is refused with `native SGLang
rank artifact of a MoE plan did not send dataset text: expected
protocol.content.source 'dataset_text', found 'seeded_token_ids'`. A file
that is not a result of the schema `aisim.selfbench.result`, version 4, is
not read: its refusal says that the file `is not a result of the
self-benchmark contract` and asks to collect the cell again in another output
directory. A cell is validated when it has run, when a resume looks at its
files again, and when rows are built.

A cell of a dense model is held in the same way and at the same moments, by
the rule for a model without expert layers. Its cells are tensor-parallel
cells with one data-parallel rank: `engine.native.tp_size` must be the cell's
`tp` and `engine.native.attn_dp_size` must be 1, each as an integer, and
`engine.native.moe` must be `null`, which the launcher writes when it finds no
expert key in the model config, or a block whose `ep_size` is the integer 1.
A command that reaches the pod with another `--tp-size`, or without one in a
cell of more than one GPU, ends
the run before the engine is built, with status 64. The content source of
such a cell is not compared.

The request of a cell says that the model has expert layers when one of six
config keys (`EXPERT_KEYS`) holds a value other than zero, null or empty,
where the planner wants a count above 1 in one of three of them. A model can
therefore be planned as a dense one and have expert layers in its request.
Its cells are tensor-parallel cells whose `ep_size` must be 1, with which
every rank holds a slice of every expert, and they send dataset text, which
the host holds as for an MoE plan. The launcher can also find expert layers
that the request does not name, by a value that the configuration class of
the model supplies and its `config.json` does not hold. The row
`model.has_expert_layers` of `checks[]` then has the verdict `adjusted`, and
the same holds: an `ep_size` of 1 passes, an `--ep-size` equal to the
tensor-parallel size, which is the TEP layout, ends the run, and so does a
request for seeded token ids.

On 2026-11-25 the host's comparison of the layout accepted the files of five
smoke cells of `Qwen/Qwen3-0.6B` on H200 GPUs: with SGLang 0.5.23 two prefill
cells on one GPU and one at a tensor-parallel size of 2, and with SGLang
0.5.22 two decode cells on one GPU. Called by hand on those files, it refused
the files of the one-GPU cell for the cell of two GPUs and the reverse. A
`moe` block under it and a refusal inside a collection have run in the unit
tests
only: on result files that were typed in, and on the files the launcher
writes when the tests put a stand-in in the place of SGLang. A
tensor-parallel size above 2 has run neither on an engine nor in the unit
tests.

A cell of a dense model has the same cell id and the same row labels whether
it sent dataset text or seeded token ids: apart from the measured times, only
`source_plan_sha256` and the two run ids (`collector_attempt_id`,
`runtime_run_id`) of its rows differ. A table root that already holds the cell
keeps the rows it has (first publisher wins, as described above), and the
`database` block of the checkpoint still says `passed`. Publish the text run
of a dense model into a root of its own.

Rows depend only on the pin and the plan, never on environment variables. The
default dataset and its hash are constants of the launcher's code, so they are
part of the pin, as is the rule by which the launcher chooses the cache folder
of a request that names none. Every other dataset, cache folder, hash, content
seed or content value is given through `K8sConfig.extra_env`, or the content
and its seed by `--fpm-content` and `--fpm-content-seed`: the plan hash covers
these inputs, so a changed value is another campaign. The values go into the
request of each cell, and the launcher reads none of the variables. A variable
under one of these names in the pod spec
(`K8sConfig.worker_extra_pod_spec.mainContainer.env`) refuses the plan. One
that the image sets decides nothing in an SGLang cell: no line of the cell's
`run.sh` sets or clears it, and the launcher records its name in
`environment.retired_set` of the result and reads no value. Without a content
value in the plan the request leaves the content to the launcher (`auto`):
seeded token ids for a dense model and dataset text for a model with expert
layers.

The unit tests cover this path without a GPU: the plan, the command of each
cell, and the validation and publication of result files whose times were
typed in. On H200, the cells of `Qwen/Qwen1.5-MoE-A2.7B` have been collected
with the default grid as it was before 2026-11-23, without the row of 2 new
tokens per request ([SGLang cells](#sglang-cells)): the one-GPU cells at
SGLang 0.5.22 and the TEP cells on two GPUs at 0.5.23. The texts of those cells gave no token id outside the
ordinary ids, so a prompt that holds the id of a special token has run in the
unit tests only. The DEP cells of that model on two GPUs have run with smoke
grids at both releases; [DEP cells](#dep-cells) says what ran and what did
not.

The pure TP cells of that model on two GPUs ran on 2026-11-23, with the row
of 2 new tokens: with the default grid at SGLang 0.5.23 (3,347 prefill and
890 decode points, none staged again, rows published as `pure_tp`) and with
smoke grids at both releases. Each cell ran `--tp-size 2` with a resolved
expert-parallel size of 1 and passed validation with the recorded sizes 2, 1
and 1. One smoke campaign at 0.5.23 used the default preset and held the DEP,
the pure TP and the TEP cells of two GPUs. Held against the cells of the
other two layouts, each of its results was refused by the comparison above.
Not run to a result on an engine: a pure TP cell of more than two GPUs or of
another model, and the default grid at 0.5.22. A cell that SGLang refuses to
build ran once, on 2026-11-24 (next section).

##### Pure TP cells that SGLang refuses to build

This is a known limitation of the default preset, left as it is. For an MoE
model that an SGLang plan admits, `auto` plans a pure TP cell on every GPU
count above 1 that passes memory admission, and for a checkpoint with
block-wise FP8 weights SGLang refuses to build some of those cells.
One refused cell ran on GPUs on 2026-11-24: the pure TP prefill cell of
`Qwen/Qwen3-30B-A3B-FP8` on four H200 GPUs at SGLang 0.5.23, through the
collector in a smoke run. SGLang's server then ran alone in a pod of the
same image and resources, with the cell's model path, `--tp-size 4` and
KV-cache dtype. Two more things ran in a pod of that image on that day and
are marked where they are used: a read of the published configs and a test
of the gate's stream filter. Everything else in this section was read in
the collector's code and in SGLang's source at 0.5.22 and 0.5.23, which
agree, or run on a development machine without a GPU. No other cell of the
checkpoints below has run in any layout.

A config with `quantization_config.weight_block_size` marks such a
checkpoint. It keeps one scale per block of a weight, 128 by 128 in the
packaged configs below. A pure TP rank holds a slice of every expert, the
expert's intermediate size divided by the GPU count, and SGLang requires the
slice to be a whole number of blocks. A TEP or a DEP rank holds whole
experts and passes this rule, and so does the one-GPU cell.

| Checkpoint | Expert size | Slice on 2 GPUs | Slice on 4 | Slice on 8 |
|---|---|---|---|---|
| `Qwen/Qwen3-30B-A3B-FP8` | 768 | 384 | 192, refused | 96, refused |
| `stepfun-ai/Step-3.7-Flash-FP8` | 1280 | 640 | 320, refused | 160, refused |
| `Qwen/Qwen3-235B-A22B-FP8` | 1536 | 768 | 384 | 192, refused |
| `MiniMaxAI/MiniMax-M2.5`, `MiniMaxAI/MiniMax-M2.7` | 1536 | 768 | 384 | 192, refused |

The sizes and key names are those of the packaged configs, and the published
configs held the same values on 2026-11-24. An entry without "refused" says
that the slice passes this rule, not that the cell builds. Every other packaged MoE config with a
weight block size passes the rule on 2, 4 and 8 GPUs.

Two rows rest on more than the others:

- `stepfun-ai/Step-3.7-Flash-FP8`. SGLang has no model class of the
  architecture name in the packaged config. The published config names
  `Step3p7ForConditionalGeneration`, which builds `Step3p5ForCausalLM`, and
  has the packaged sizes. Unlike the packaged one it asks for remote code;
  whether SGLang then needs it was not checked. SGLang lists that
  architecture as a hybrid sliding-window model, which the launcher refuses
  in every cell once the engine is built (above). No cell of this checkpoint
  is therefore expected to collect at these releases, with or without a
  filter. Its shared expert, a dense layer 1280 wide that SGLang cuts over
  all tensor-parallel ranks when no all-to-all backend is set, may also
  break SGLang's like rule for dense block-quantized layers in the TEP and
  DEP cells on 4 and 8 GPUs; that was not settled.
- The two MiniMax checkpoints. Their config asks for remote code, and a
  collector cell has no flag for it. Whether such a cell loads the
  checkpoint at all was not checked.

SGLang has the rule in two places:

- Its FP8 expert layer (`Fp8MoEMethod` in `layers/quantization/fp8.py`)
  tests the slice while the model object is built, before a weight file is
  read. For a slice of 192 its message is `The output_size of gate's and
  up's weight = 192 is not divisible by weight quantization block_n = 128.`
  This ran in the server run: on four H200 GPUs every rank raised it about
  a minute after the server command started, and that pod had fetched only
  the config and the tokenizer files by then.
  On an NVIDIA GPU no environment variable switches this test off; its one
  exemption needs an AMD build. Only the MoE runner backends
  `flashinfer_trtllm` and `flashinfer_trtllm_routed` get past it, because
  the MoE layer rounds the slice up to a multiple of 128 before the test.
- `check_quantized_moe_compatibility` tests the slice again after the
  weights are loaded. Its message begins `For quantized MoE models`. It
  reads `moe_intermediate_size`, which the packaged MiniMax configs do not
  have, so it returns early for those two checkpoints and only the first
  rule tests them. `SGLANG_SHARED_EXPERT_TP1` switches this test off and
  leaves the first. It also changes how SGLang places shared experts in
  other models, and is not a way around.

On a GPU of compute capability 10 with CUDA 12.8 or later, the B200 class,
SGLang selects `flashinfer_trtllm` by itself for a `Qwen3MoeForCausalLM`
checkpoint with FP8 weights when the runner backend is left at `auto` and no
all-to-all backend is set, as in a collector cell. The two Qwen checkpoints
then pass the first rule and are left to the second, which runs only after
every rank has loaded its weights. What happens in between was not traced.

What a refused cell looks like. Each line says what it rests on.

- The prefill cell that ran failed after its pod had started, and took
  243 s from its start to the deletion of its pod. The decode cell of a
  refused GPU count builds the same engine and was not run.
- In the server run SGLang raised in every scheduler process and logged the
  traceback, and its handler logged `Received sigquit from a child process`
  and killed the process tree. The server ended 63 s after it started. Read
  in the code, the same happens in a cell, where the signalled process is
  the launcher. The launcher therefore writes no reason line and no failed
  result file, unlike its own refusals above. The cell that ran kept the
  preflight file, the provenance file and the resolved configuration, and
  no result file.
- On Kubernetes the cell was recorded as `failed` with `remote_exit=137`.
  With the gate as it was on that day, the recorded error and
  `cells/<cell_id>/logs/<pod>.run.stderr.log` under the campaign's artifact
  folder held three lines of the gate's output, joined into one line of
  error text, and nothing of the engine: the shell's notice that `run.sh`
  was `Killed`, `Engine did not stop within 30s; sending SIGKILL` and
  `Engine exited before writing all FPM benchmark outputs`. The gate waits
  those 30 seconds for what is left of the engine's process group. The
  record of a Slurm cell was not read.
- SGLang's message was in none of the kept files of that run, for two
  reasons found in the gate as it was then. Its two `awk` filters, which
  copy the engine's output to the log files and to the exec stream, were
  started on the engine's command line and so were descendants of the
  engine's process, and SGLang kills every descendant of that process when
  it kills the process tree and again when the engine shuts down. And
  `awk` is `mawk` in the SGLang image, which reads a pipe in blocks (a
  test in that image showed it holding a line until its input ended), so
  a killed filter took with it every line it still held. So the cell that
  ran kept no engine line, the smoke cells of 2026-11-23 kept none, and
  the formal cells of that day kept their engine log up to a multiple of
  512 KiB, without the launcher's last lines.
- The gate has since been changed. It starts the two filters itself, on two
  named pipes in a temporary folder of its own, and waits up to 10 s for
  them before it ends. The same cell was then run again on 2026-11-24. Its
  `cells/<cell_id>/raw/<pod>/engine.stderr.log` held 202 lines: the
  launcher's lines, SGLang's traceback from two ranks with the message
  above, `Received sigquit from a child process` and SGLang's last line.
  The recorded error and `<pod>.run.stderr.log` held the same lines, about
  57 KB, most of it SGLang's two lines of server arguments of 19 KB each.
  The cell was again recorded as `failed` with `remote_exit=137`.
- `mawk` still reads in blocks, so in an image with `mawk` both copies run
  behind the engine and are complete once the engine has gone. A first
  form of the change gave `mawk` its `-W interactive`, which reads a line
  at a time. In a cell that cut the line of server arguments at 4096 bytes
  and kept nothing after it, so the option was removed. Not run with the
  changed gate: a cell that passes, a vLLM cell, and a Slurm cell.
- On that day the reason was read from SGLang's server alone: start it by
  hand in a pod of the same image and GPU count, `python3 -m
  sglang.launch_server` with the cell's `--model-path` and `--tp-size`, and
  read its stderr. That stays the way for a cell collected before the
  change. The launcher command of the cell's `run.sh` needs the files the
  cell staged in its pod, which are gone with the pod:
  the `selfbench_*.py` and the `sglbench_*.py` files of `runtime/`, and the
  cell's `request.json`.
- The cell was not run again and its pod was deleted. The campaign that ran
  held one cell, so this was read and not run: the other cells of a
  campaign still run. Unless the campaign was started with
  `--fpm-publish-partial`, it then publishes no table. In both cases it
  returns a nonzero status, as the smoke campaign that ran did.

Ways around it:

- **Find it first.** A smoke run with `--limit` set to the number of cells
  per phase builds every layout once, in its prefill cell, and never
  publishes. A refused layout shows as a failed cell with
  `remote_exit=137`. With the changed gate its recorded error holds
  SGLang's message (above). The record of a cell
  collected before the change does not name the reason: a pure TP cell that
  fails with `remote_exit=137` on a GPU count that the table marks points
  to it, and any other exception while SGLang builds the engine leaves the
  same record, so confirm it with the server run above. Under the default
  preset that number is 4, 7 or 10 for `--fpm-max-gpus` 2, 4 or 8 when
  planning leaves no cell out for memory; `--plan-only` prints the cells.
- **Plan without the refused cells.** Under the default preset
  `--fpm-moe-tp-sizes` names the GPU counts whose pure TP cell stays in the
  plan. The one-GPU, TEP and DEP cells are not touched. With
  `--fpm-max-gpus 8`, `--fpm-moe-tp-sizes 2` leaves out the refused cells
  of the first two rows of the table and `--fpm-moe-tp-sizes 2 4` those of
  the other two. A value above `--fpm-max-gpus` is refused, and a value that
  is no GPU count of the plan is accepted and keeps no pure TP cell. No
  filter is needed when the maximum is below the first refused count.
  `--fpm-parallel-presets tep dep` leaves out every pure TP cell, also the
  ones SGLang builds. Naming the layout that is served, for example
  `--fpm-parallel-presets tep --fpm-gpu-counts 4`, plans the prefill and the
  decode cell of that layout alone.
- **Publish what passed.** `--fpm-publish-partial` on the first run
  publishes the passed cells at its end, with the refused ones under
  `missing_cells`. After a formal campaign without it in which only these
  cells failed, the same command with `--resume --fpm-publish-partial` runs
  no cell again and publishes the passed cells. The status stays nonzero in
  both cases. The resume needs what the first run used and left: the same
  options, the same source revision (uncommitted changes to tracked files
  count), the checkpoint folder and the artifact folder. Without the
  checkpoint file `--resume` starts a new campaign and runs every cell.
  [SGLang cells](#sglang-cells) says what a resume reads of a passed
  SGLang cell and which variables it needs.

A filter makes another plan with another hash. A failed campaign cannot be
resumed with a filter added, and a new campaign measures every cell again.
A new campaign in the same `--checkpoint-dir` also replaces the checkpoint
file of the failed one, so publish what passed first or give the new
campaign its own folder.

`--fpm-moe-tp-sizes` leaves out the refused pure TP cells and nothing else.
Other cells that cannot run stay in the plan. Planning asks for a memory
estimate under the data label (`--fpm-backend-version`). With the label
0.5.22 or 0.5.23 there is none on `h200_sxm` and `b200_sxm`, the two systems
planned for here, so the plan of a checkpoint that does not fit one GPU
still holds the one-GPU cell; `--fpm-gpu-counts 2 4 8` leaves that out.

Planning leaves the refused cells in on purpose. The rule belongs to the
engine and to its release, and the collector does not turn a rule of AISim's
model layer into a skipped cell (`memory_admission.py`): the engine that
runs decides. AISim's model layer holds the same rule
(`_validate_fp8_block_quantized_moe_config`) and refuses to model such a
layout.

##### DEP cells

A DEP cell has one GPU and one expert-parallel rank per data-parallel rank:
topology `tp=1, dp=D, moe_ep=D` with D of 2 or more. For backend `sglang` it
runs with SGLang's DP attention. One engine starts D scheduler processes, one
per GPU. Each is an attention-DP rank: it schedules its own requests and runs
attention on them, while the expert layers stay spread over all ranks. The
default preset `auto` plans the cell for every GPU count above 1, and
`--fpm-parallel-presets dep` plans it without the pure TP and the TEP cells.
Planning refuses
every other topology with more than one data-parallel rank and names it in
the message; tensor parallelism inside a data-parallel rank is not built. A
dense model has no such cell.

The request of the cell holds the layout of the plan as `target.layout.tp`
T, `target.layout.dp` D and `target.layout.moe_ep`, and the token budget
and the request cap of one data-parallel rank as
`engine.limits.max_num_batched_tokens` B and `engine.limits.max_num_seqs`
N. SGLang's `tp_size` counts every rank of the engine, so the render of the
cell writes:

| Request field | Launcher command |
|---|---|
| `target.layout.tp` T and `target.layout.dp` D | `--tp-size T*D` |
| `target.layout.moe_ep` above 1 | `--ep-size T*D`, right after `--tp-size` |
| `target.layout.dp` D | `--attn-dp-size D`, and nothing for D of 1 |
| `engine.limits.max_num_batched_tokens` B | `--chunked-prefill-size B*D --max-prefill-tokens B` |
| `engine.limits.max_num_seqs` N | `--max-running-requests N*D` |

The DEP cell of two GPUs gets `--tp-size 2 --ep-size 2 --attn-dp-size 2`, and
its prefill command carries `--chunked-prefill-size 16384 --max-prefill-tokens
8192` for the default budget of 8,192. The last two rows give each rank the
budget a vLLM rank gets and the request cap a vLLM rank asks for; "The token
budget and the request cap of one rank" below has the reason. A cell with one
data-parallel rank gets no `--attn-dp-size`, and its two limits are written
as they are. No plan holds a cell with `target.layout.dp` above 1 and
`target.layout.moe_ep` of 1, and the render refuses a request that does.
`--data-parallel-size` is never written: in SGLang that name is an alias of
`--dp-size`, the number of whole replicas of the model. AISim's generated
SGLang serving deployment asks for the same layout with the pair
`--data-parallel-size D --enable-dp-attention`, which SGLang marks as
deprecated and resolves to the same sizes at both releases.

The launcher admits an attention-DP size above 1 for this layout only: a model
with expert layers, one replica, one scheduler process per attention-DP rank
(`tp_size` equals `attn_dp_size`) and one expert-parallel rank on each
(`ep_size` equals `tp_size`). It also requires SGLang's round-robin load
balancing, and it refuses `enable_dp_lm_head`,
`enable_tokenizer_batch_encode` and the environment variables
`SGLANG_SCHEDULER_SKIP_ALL_GATHER` and
`SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION`. Any other run with DP attention
ends with status 64 before the engine is built.

A point of a DEP cell is a point of one rank. For a point of batch size b the
launcher sends every stage (seed, warm shot, measured shot, decode run,
warm-up and self-test) as one batch call of D*b prompts, ordered so that item
i belongs to rank i mod D. SGLang deals the requests of such a call to the
ranks in turn. The launcher checks the rank that each response names. A
request on another rank fails the run with
`sglang:dp_rank_placement_mismatch`. From the scheduler logs it also checks
that the kept batches of all ranks ran in the same steps with the same token
counts. Ranks out of step fail the point with `sglang:dp_ranks_out_of_step`.
Every other check of a point runs once per rank. A wrong cached-token count
on one rank stages the point once more on all ranks, and any other failure
on one rank fails the point.

The launcher writes one rank file per attention-DP rank and the merged file:
rank 0 at the output path (`benchmark.json`), rank r at `benchmark_dp<r>.json`
and the merged file at `benchmark_merged.json`. The gate waits for all of
them, and the collector opens them by these names in the folder of the
cell's pod under `raw/`. A rank file or the merged file that is missing
refuses the files of the cell, as does a file with the name of a rank
beyond D, and no file of another name is read as a result. Each rank's
times come from its own scheduler log, by the rules of a cell with one
rank. A row of a DEP cell carries:

- `parallel_strategy: dep`, `tp: 1`, `dp: D` and `moe_ep: D`, from the plan;
- the batch size and the token counts of one rank. The engine ran D times as
  many requests and tokens in that step;
- the time of the slowest rank, as a vLLM DEP row does.

Every rank file of a complete run holds `engine.native.attn_dp_size` (1 for
a cell without DP attention). For a DEP cell it also holds
`engine.native.dp_attention`, with `local_control_broadcast`,
`input_blocker` and `placement`, and its `engine.native.staging` reads
`balanced_batch_call`. No published column changes.

Four things differ from serving or from the vLLM table of the same cell:

- The input blocker. For a DEP cell the launcher sets
  `SGLANG_ENABLE_COLOCATED_BATCH_GEN=1` before it builds the engine. SGLang
  then holds the requests of one batch call back until every rank has them, so
  that all ranks start them in the same step. Serving does not set the
  variable. With it, every scheduler process makes one more poll over all
  ranks in each of its loop iterations for the whole life of the engine
  (`managers/scheduler_input_blocker.py` and `utils/poll_based_barrier.py`
  under `python/sglang/srt/`, each identical at both releases), so the poll is
  inside every measured decode step; a prefill time also spans one receive
  step with the poll, and its effect there was not measured. The cost in a
  decode step cannot be measured inside a benchmark run and is in no result
  file. It was measured apart, outside the launcher, with stock SGLang
  0.5.22 and 0.5.23 on two H200 GPUs for `Qwen/Qwen1.5-MoE-A2.7B`
  (`--tp-size 2 --attn-dp-size 2 --ep-size 2`): the steady decode step of
  free-running requests (48 tokens, context 1,024), with the variable on and
  off and local control broadcast off and on, eight launches in all. A launch
  gives, for each rank, the median over five runs of the median time between
  the decode outputs of steps 16 to 40. At 32 requests per rank the step was
  6.45 to 6.60 ms in all eight launches, with no difference between on and
  off. At 4 requests per rank it was 3.32 to 3.50 ms, with one launch at
  3.72 ms (0.5.22, variable on, broadcast off). A repeat of the pair with
  broadcast off, two launches each per release, gave at 4 requests per rank
  3.32 to 3.37 ms with the variable on and 3.33 to 3.34 ms with it off at
  0.5.22, and 3.45 to 3.49 ms on and 3.45 to 3.47 ms off at 0.5.23. At 32 per
  rank it gave 6.45 ms at 0.5.22 and 6.58 to 6.59 ms at 0.5.23, on and off
  alike. The 3.72 ms did not repeat. An earlier probe of the same variable at
  two ranks on dense models, with 4 requests per rank, found the step 8 to 21
  percent longer with the variable on for `Qwen/Qwen3-0.6B`, whose step is
  2.2 to 2.4 ms without it, and no difference for `Qwen/Qwen3-8B` (4.7 ms,
  0.5.23 only). So a cell with a shorter decode step than the 3.3 to 3.5 ms
  of this model may pay more. The cost was not measured for another MoE
  model, for more than two ranks or inside a launcher run.
- The token budget and the request cap of one rank (`sglang_backend.py`,
  `SglangBackend.render`). vLLM gives every data-parallel rank the whole
  `--fpm-max-num-batched-tokens` B and the whole `--fpm-max-num-seqs` N,
  and the request of an SGLang cell holds both for one rank
  (`engine.limits`).
  Under DP attention SGLang divides its chunk size and its running-request
  cap by D, so the cell writes `--chunked-prefill-size B*D` and
  `--max-running-requests N*D`, and each rank gets B and asks for N. SGLang
  then lowers the request cap of a rank to half the tokens of its KV pool
  when that is smaller, so N is the cap that was asked for and not always
  the one in effect. SGLang does not
  divide `--max-prefill-tokens`, which is written as B. With the default B of
  8,192 the prefill cell of two ranks carries `--chunked-prefill-size 16384
  --max-prefill-tokens 8192`. Both ranks then reported 8,192 for both, and
  the table reached 8,192 new tokens for a rank, summed over the requests of
  its batch. One thing follows: the KV pool of a rank is smaller than with B
  written, and smaller than in the decode cell, which carries no token
  budget. It is the next item. That SGLang
  divides the request cap was read in its source at both releases; no cell
  with `--fpm-max-num-seqs` has run. Before this
  rule the cell wrote B and N as they are. Both ranks then reported a chunk
  size of 4,096, with 8,192 on the command and with SGLang's own default of
  8,192, through the launcher and outside it. Outside the launcher, a call
  of four requests of 1,024 new tokens per rank ran as one batch per rank,
  and with 1,025 each both ranks split alike into 4,096 and 4 tokens.
- The memory share of a DEP prefill cell (`sglang_backend.py`,
  `runtime/sglbench_launcher.py`). The share is the part of a GPU's memory
  that the weights and the KV pool take together. The cell passes one only
  when the plan gives `--fpm-gpu-memory-utilization`; otherwise SGLang works
  it out. It does so from the chunk size as it is written, before it divides
  it, and keeps 1.5 MiB free for every token of it. With B*D written and the
  default B of 8,192, the share is smaller than with B written, and the KV
  pool of a rank with it. At two ranks SGLang chose 0.805 and a pool of
  529,112 tokens, where the command before this rule, with 8,192 written,
  gave 0.892 and 594,583 tokens. At four ranks it chose 0.574 and a pool of
  389,686 tokens. Part of that fall is SGLang's own reserve for decode
  graphs, which is larger at four ranks.

  Most of what SGLang keeps free was not used. Of the memory left after
  weights and pool, a GPU used 3.8 of 26.7 GB at its sampled peak at two
  ranks and 6.0 of 58.6 GB at four (GB of 2^30 bytes, as SGLang prints them;
  one sample every 0.1 s). The peak was while SGLang
  captured its graphs. While the benchmark ran, the used memory of a GPU
  rose by under 0.1 GB, and every prefill batch above one token ran a
  captured graph. The 1.5 MiB for each token are room for a prefill forward
  without a graph, and no run held one of more than one token. With a share
  given on the command the same grid ran: 0.95 at two ranks, and 0.90 at
  four ranks with a pool of 635,112 tokens and 7.5 GB of each GPU left at
  the peak. At four ranks 0.95 would have left about 0.6 GB and was not run.
  These numbers are of one small model. A large model has larger graphs, and
  none was measured.

  A pool that is too small shows in two ways:

  - The engine does not start. SGLang stops with "Loaded weights leave no
    GPU memory for the KV cache", which names `--mem-fraction-static` and a
    value, or with "Not enough memory. Please try to increase
    --mem-fraction-static." Read in SGLang's source at both releases; no
    cell has failed this way. SGLang raises it in a scheduler process, so
    such a cell ends like a refused pure TP cell, with `remote_exit=137`
    ([Pure TP cells that SGLang refuses to build](#pure-tp-cells-that-sglang-refuses-to-build)).
    With the gate as changed on 2026-11-24 the message should then be among
    the engine's lines in the recorded error and in `engine.stderr.log`,
    as SGLang's refusal was in the cell that ran with that gate. This is
    inferred from that cell and was not run.
  - The cell passes and its table reaches less far. The launcher plans only
    the points the pool holds, so the longest cached prefixes of the largest
    batches are missing, while the number of points can be the same. The
    launcher then prints two lines on stderr, once when it plans the grid
    and once more before its last lines. The first starts with
    `[sglbench] the KV pool of one rank`. It counts pairs, where a pair is
    one number of new tokens at one batch size: how many pairs the grid has
    without the pool limit, how many of them are left out, and how many end
    at a shorter cached prefix. It also gives the pool that would hold the
    whole grid. The second names `--mem-fraction-static`,
    `--fpm-gpu-memory-utilization` and `--max-total-tokens`. The last is
    SGLang's cap on the pool in tokens; a collector cell never carries it.

    The pool can shorten the grid in a second way, through the input limit,
    the longest input SGLang takes for one request. Where the pool is below
    the model's context, SGLang takes that limit from the pool. The limits
    an engine reports do not tell a pool below the context from one equal to
    it. For a pool that is not above the context the first line therefore
    says that a larger pool raises the input limit if the pool is below the
    context. Its counts and its pool figure are then for the grid of the
    present input limit, and the line is also printed, without counts, when
    the pool itself cuts nothing.

    The lines are for the generated prefill grid of any SGLang cell, not
    only of a DEP cell. A decode grid is not looked at: with SGLang's
    default request cap and no cap on the batch size, the pool ends the
    decode grid in an ordinary run, so there is nothing to report. A point
    of `--fpm-benchmark-points-file` that does not fit is refused by name.
    No cell of the runs below was cut: the largest batch of the default grid
    held 32,740 tokens, and a pool of 32,749 tokens holds that grid.

  Where to look. The collector keeps a copy of the cell's stderr as
  `engine.stderr.log` in the cell's `raw/` folder. In every formal cell of
  the runs below, made with the gate as it was before 2026-11-24, that copy
  held the launcher's first lines and ended before its last ones, and the
  smoke cells kept none of it. The gate has since been changed to keep the
  whole log
  ([Pure TP cells that SGLang refuses to build](#pure-tp-cells-that-sglang-refuses-to-build));
  one refused cell has run with it and no cell that passes. The two lines
  are printed when the
  grid is planned as well, early in the log. They have not run in a
  collected cell.
  The result of the cell holds the text of the two lines as well, as one
  entry of `diagnostics` with the kind `kv_pool_cut`. Where the pool leaves
  out or shortens at least one pair, `grid.excluded` of the result holds the
  counts in the entry with the detail `kv_pool_cut`.

  In either case give the campaign `--fpm-gpu-memory-utilization`, which the
  cell writes as `--mem-fraction-static`. 0.95 ran at two ranks and 0.90 at
  four, and both left memory free for this small model. A larger model needs
  more room for its graphs, and no share was run for one. No SGLang cell has
  been collected with the flag: the memory runs passed
  `--mem-fraction-static` on the launcher's own command, outside the
  collector.
- Local control broadcast. SGLang's
  `--enable-dp-attention-local-control-broadcast` replaces a broadcast over
  all ranks in every scheduler iteration by one inside each rank (the help
  text of the flag, the same at both releases). SGLang reads the flag only
  under DP attention. A plan names the mode with
  `--fpm-engine-option local_control_broadcast=VALUE`, which is the request
  field `engine.options.sglang.local_control_broadcast`, and only SGLang's
  default is accepted. `VALUE` is read as JSON: write
  `local_control_broadcast=false`, or `local_control_broadcast=null` to ask
  for the default, or leave the option out. Every other value refuses the
  plan. That holds for `true` and `1`, and also for `False`, `off` and
  `no`, which are no JSON and are read as text. The text shows the value
  as JSON text, cut after 200 characters; a value nested deeper than 60
  levels is refused before that, with a text that names the option, the
  key and the limit.

  `true` is refused for three reasons:

  - Nothing that is published says which mode a row was measured with. A
    row and the sidecar of a table have no column or key for the mode, and
    the cell id covers no engine option. Rows measured with it on would
    carry the same cell id and the same row labels as rows measured with it
    off, and a reader of the table could not tell which it got.
  - No cell with it on has been collected and validated through the
    collector. The two launches with it on ("What has run on GPUs" below)
    ran on the launcher's own command, with SGLang 0.5.23 only, and their
    files were not put through validation.
  - AISim's Generator has no key for the mode and writes no such flag. A
    generated SGLang serving deployment runs with SGLang's default unless
    the operator adds an argument or a variable that turns the mode on. In
    this one setting, rows measured with it off match that deployment.

  A collected cell runs with the mode off because the collector writes
  SGLang's arguments from the request of the cell and writes none for this
  option, and because it refuses a result whose recorded arguments are not
  the ones it wrote. A rank file of a cell with more than one rank records
  what SGLang resolved as `engine.native.dp_attention.local_control_broadcast`.
  No rule holds that value against the request.

  Accepting `true` takes five things: the flag among SGLang's arguments when
  the option is true; `true` among the accepted values for a cell with DP
  attention, with a rule for a plan that also holds a cell of one rank; a
  rule that holds the resolved value against the request, with that value
  recorded for every cell the option is accepted for; a label that tells the
  rows apart, in the row, in the cell id and in the columns a reader matches
  a cell by; and a DEP cell with the mode on that is collected and validated
  through the collector at each release.

The pod of a DEP cell asks for the GPUs, CPUs and memory of the TEP cell of
the same GPU count. On Slurm a DEP cell of D ranks is refused when
`--fpm-slurm-cpus-per-task` is below D. D is the least the collector accepts,
not what the cell needs: it runs D scheduler processes, SGLang's DP controller
process and the launcher. No CPU count was measured for such a cell.

What has run on GPUs. Every run named here is one of the runs of 2026-11-18:
stock SGLang images, one pod with two H200 GPUs, `Qwen/Qwen1.5-MoE-A2.7B`
with two ranks (`--tp-size 2 --ep-size 2 --attn-dp-size 2`) and SGLang's page
size of 1; the two runs with four ranks are named as such, and so is the
one campaign of 2026-11-23. The runs of 2026-11-18 used the prefill grid as
it was then, without the row of 2 new tokens per request
([SGLang cells](#sglang-cells)), and their point counts are the counts of
that grid. Their files are
not kept in this repository, and neither are those of the earlier probe of
the blocker on dense models.

Through the collector, at SGLang 0.5.22 and 0.5.23: one campaign per release
with `--fpm-parallel-presets dep --smoke --limit 2`, each with one prefill
cell of 6 points and one decode cell of 4 points, dataset text in every
prompt and the launcher's default options. All four cells went through plan,
render, pod, launcher, gate and validation and passed, and no point was
staged again. In each of them:

- the preflight in the pod passed, the launcher admitted the layout and set
  the blocker variable, and the self-test passed with a pair of requests per
  rank;
- the two scheduler processes were the leaders of rank 0 and rank 1, and both
  reported the blocker, a chunk size of 4,096 and a running-request cap of
  4,096;
- every response of every call named the planned rank;
- every batch line of one rank had a line of the other rank with the same
  step number, mode, number of requests and token counts, and no rank logged
  an idle step. The launch times of the two ranks in a step differed by a
  median of about 0.01 ms and by at most 0.51 ms;
- the largest decode points ran 4,096 requests per rank, 8,192 in one call;
- the launcher wrote the two rank files and the merged file, the gate waited
  for the three, and validation accepted the cell with the recorded sizes
  `tp_size`, `moe.ep_size` and `attn_dp_size` of 2;
- the two ranks' times of a point differed by at most 0.9 percent, and the
  merged time is the larger one.

The formal cells, at 0.5.23 through the collector: two campaigns with
`--fpm-parallel-presets dep` and the default grid.

The first ran before the cell multiplied the token budget. Its prefill cell
carried `--chunked-prefill-size 8192 --max-prefill-tokens 8192`; both ranks
reported a chunk size of 4,096, and the table ended at 4,096 new tokens per
rank. The prefill cell gave 2,892 points and the decode cell 857, no point
was staged again, and the 3,749 rows were published with the strategy `dep`,
`tp` 1, `dp` 2 and `moe_ep` 2. Every batch line of the prefill cell and of
the decode cell's runs had a line of the other rank with the same step
number, mode, number of requests and token counts: all 8,433 steps of the
prefill cell, and the 857 prefill and 5,142 decode steps of the decode
cell's runs. The seeds of the decode cell
did not run alike on the two ranks, which the procedure allows, since a seed
only has to complete on its rank: 534 seed steps held different numbers of
requests on the two ranks, and in 281 steps one rank ran a seed batch while
the other logged an idle step. None of those steps lay inside a run. The two
ranks' times of a point differed by at most 7.5 percent in the prefill cell
and 3.1 percent in the decode cell.

The second ran with the token flags that a DEP prefill cell writes, and with
the code after the two later changes named below. Its prefill cell carried
`--chunked-prefill-size 16384 --max-prefill-tokens 8192`; both ranks
reported 8,192 for both, and a KV pool of 529,112 tokens. It gave 3,314
points, 455 of them above 4,096 new tokens per rank: the same points as the
TEP prefill cell of the same model and GPUs, run on 2026-11-17. The decode
cell carries no token budget and gave the same 857 points as in the first
campaign, with a pool of 594,583 tokens. No point was staged again, and the
4,171 rows were published with the same labels. Every batch line of a
measured call had its line on the other rank as above: all 9,654 steps of
the prefill cell, and the 857 prefill and 5,142 decode steps of the decode
cell's runs. The seeds of the decode cell ran as in the first campaign, with
the same counts. The two ranks' times of a point differed by at most 4.7
percent in the prefill cell and 2.7 percent in the decode cell.

A third formal campaign ran on 2026-11-23 with the same command and the grid
that plans 2 new tokens per request. The boot time that its schedulers'
clocks imply is not that of the first two campaigns, so it ran on another
machine. Its prefill cell
gave 3,347 points: the 3,314 points of the second campaign and 33 more, 2 new
tokens per request at batch 1, 2 and 4 with each of the eleven cached lengths.
Its decode cell gave 857 points, four of them one token of context shorter
than before, because the engine reported a KV pool of 594,573 tokens where it
had reported 594,583. No point was staged again, every batch line of a rank
had its line on the other rank in the prefill cell (9,750 steps), and the
4,204 rows were published to a root of their own. SGLang's batch lines show
the 44 batches of one request with two new tokens with a captured graph, and
no batch of more than one token without one; the kept copy of that log ends
about two seconds before the run did.

Two things in the table of that campaign are not explained:

- Its rows of at most about 10 new tokens in a rank's batch are about 1.1 ms
  above those of the second campaign (8.3 against 7.0 ms for one request of
  four new tokens), the 33 new rows among them. For those batches the forward
  call of rank 1 took 6.8 to 7.3 ms where that of rank 0 took 5.8 to 6.1 ms,
  and a step ends when both ranks are done. It began about 130 points before
  the first point of two new tokens, so those points did not start it. The
  first campaign shows the same on rank 0 in 12 of its 99 rows of that size,
  the second in none, this one in 118 of 132. The cause is not known: the
  machine and the launcher and driver, which hold the pool line since the
  second campaign, both differ from that campaign's, and neither is ruled
  out.
- Its first decode point, 4,096 requests per rank at 140 tokens each, holds
  589.5 ms where the second campaign's holds 116.9 ms. That point had a step
  of about 0.6 s among its three kept steps in all three campaigns. In this
  one two of the three were slow, and the median of three is then a slow
  step. Each decode cell has 6 to 10 such steps among its 4,285 decode steps
  after the first; the time lies on the host between one output and the
  launch of the next batch. The cause is not known.

With local control broadcast on, at 0.5.23 only and outside the collector:
the launcher commands of the two cells with the flag added, started in a pod
with the environment of the cell's run script and a smoke grid. Both ended
with status 0, the prefill run with 6 points and the decode run with 4. They
showed the same placement and the same steps on both ranks, with no idle
step, and their result files record `local_control_broadcast: true`. Those
files were not put through validation.

The memory of the prefill cell, at 0.5.23 and outside the collector: the
launcher command of the prefill cell with the default grid, run in a pod
without the collector. `nvidia-smi` sampled the used memory of each GPU
every 100 ms, and a copy of the recorder, made for these runs only, also
noted PyTorch's peak memory around the forwards. Four runs: two ranks with
SGLang's own share and with `--mem-fraction-static 0.95`, and four ranks
(one pod with four H200 GPUs, `--tp-size 4 --ep-size 4 --attn-dp-size 4
--chunked-prefill-size 32768 --max-prefill-tokens 8192`) with SGLang's own
share and with 0.90. All four ended with status 0 and the same 3,314 points,
no point was staged again, and the runs with four ranks wrote four rank
files. The numbers are in the item on the memory share above. In every run
the peak was during graph capture, the used memory of a GPU rose by under
100 MiB while the benchmark ran, and SGLang's own batch lines say that every
prefill batch of 2 to 8,192 new tokens ran a captured graph and every batch
of one new token ran without one. The files were not put through validation,
and the times are not formal: the recorder carried the probe, and two of
the runs shared a host. These are the only runs with more than two ranks.

The launcher runs above, except the second formal campaign and the four
memory runs, used the code before two later changes: what the driver does
when SGLang runs a decode
step of one rank as a prefill batch, and the launcher's refusal of
`enable_tokenizer_batch_encode` under DP attention. After them the smoke
campaign at 0.5.23 ran once more and passed with the same observations, 6
prefill points and 4 decode points, and then the second formal campaign ran.
No decode step ran as a prefill batch in either, so that part of the driver
has run in the unit tests only.

Outside the launcher: stock SGLang of both releases with the same layout, the
blocker variable set, SGLang's public batch call and random token ids. In 24
of 24 batch calls (b of 1, 4 and 32, streamed and not), with local control
broadcast off and on, and then at 60 of 60 points with it off, item i ran on
rank i mod 2 and each rank's log held one batch with exactly its b requests
in the same step. A seed sent that way sat on the rank of its slot: the
measured prompt found its cached tokens there, and none when it was sent to
the other rank. A seven-token run gave one prefill batch and six decode
batches of b requests in the same seven steps on both ranks, and the kept
steps 3 to 5 differed between the ranks by at most 0.64 ms (by more than
0.1 ms in 14 of 72 steps); the dropped steps differed more, step 1 by up to
108 ms and step 2 by up to 3.5 ms. A batch call of one prompt went to the
next rank in turn while the other rank logged idle steps, which is why every
call of the launcher carries the same number of prompts for every rank. Only
these runs stand behind the blocker's cost, the chunk check, the cache check
on the other rank, the call of one prompt and local control broadcast at
0.5.22.

Not run on an engine:

- the row of 2 new tokens per request, which the grid plans since
  2026-11-23, with the default grid in any cell but the DEP and the pure TP
  prefill cell of two GPUs at 0.5.23, and with any grid in a cell of a dense
  model or a one-GPU cell (smoke grids held it in the DEP, pure TP and TEP
  cells at 0.5.23 and in the pure TP cell at 0.5.22);
- a DEP cell of more than four ranks, four ranks in a decode cell or
  through the collector, or a model other than `Qwen/Qwen1.5-MoE-A2.7B`;
- a prefill grid that the KV pool cut, and with it the launcher's two lines
  about it, which have run in the unit tests only; an engine that SGLang
  refuses to start for its memory share; a prefill forward of more than one
  token without a captured graph; an SGLang cell collected with
  `--fpm-gpu-memory-utilization`;
- any failure path under DP attention: a request on another rank than
  planned, ranks out of step, a wrong cached-token count on one rank and the
  second staging on all ranks, an idle step inside a run, and SGLang's change
  of a decode batch into a prefill batch while another rank prefills;
- a page size other than 1;
- `--fpm-max-num-seqs` or `--fpm-max-model-len` on a DEP cell;
- local control broadcast through the launcher at 0.5.22, and in a collected
  cell at either release;
- a DEP cell on Slurm.

The unit tests cover the plan, the command, the gate with two rank files, and
the validation and publication of two rank files whose times were typed in.

#### Readiness and repeatability of an SGLang campaign

Two readers of a collected campaign read an SGLang campaign, both through
`python -m collector.fpm_forward`. Neither takes a model, a system or
`--backend`: the campaign folder holds its plan, and the backend is the
plan's. The campaign folder is the folder under `--fpm-artifact-root` that
is named by the first 16 characters of the plan hash, and the checkpoint is
`fpm_forward.json` of `--checkpoint-dir`. A smoke leaves its campaign in the
folder `smoke` of that folder, with the checkpoint `fpm_forward_smoke.json`.

The readiness check reads the files of the campaign and launches nothing:

```bash
python -m collector.fpm_forward \
  --readiness-source-campaign <campaign folder> \
  --readiness-source-checkpoint <checkpoint dir>/fpm_forward.json
```

It prints a report as JSON and exits with 0 when every cell of the plan is
`ready`, and with 1 when a cell is not. What the check does not read is
refused with a message and exit code 2, without a report: a campaign of a
backend other than SGLang, a folder without a plan, a checkpoint of another
campaign. A cell is ready when

- the checkpoint holds a passed attempt of it, without a cleanup error;
- the result files of that attempt validate against the plan, as they do
  when the cell is collected;
- the rows of a publication can be built from them, and not every row is
  a decode row whose context no engine computed;
- its execution evidence is qualified.

`blockers` of a cell says what holds it back, and `blockers` of the report
lists them by phase and cell. The check takes no onboarding request, so it
says nothing of the runtime memory, of query coverage, of repeatability or
of serving accuracy.

The repeatability comparison launches every cell of the campaign again,
five times unless `--repeatability-samples` says otherwise, and compares
the times of each point over the launches and with the campaign. Every
cell of the campaign must have passed:

```bash
python -m collector.fpm_forward \
  --repeatability-source-campaign <campaign folder> \
  --repeatability-source-checkpoint <checkpoint dir>/fpm_forward.json \
  --repeatability-output-dir <a new folder outside the campaign>
```

The launches use the deployment inputs that the campaign archived
(`generator-overrides.json`), or those given with `--generator-config` and
`--generator-set`, which must be the inputs of the campaign. A launch needs
the source revision that collected the campaign: the command refuses another
revision, and a change to a tracked file counts as one. With
`--plan-only` the command prints the frozen plan of the comparison and
launches nothing. The report is `repeatability.json` of the output folder.
The command exits with 0 when its `status` is `passed`, with 1 for another
status, and with 2 and a message for a source or an option it refuses.

Two launches are compared by what their result files record of how they
measured: the release the results are held to, the time the results name,
the protocol as the run resolved it, and for each point the cached state,
the requests the scheduler saw, the estimate and the basis of every sample.
The dataset of a text run is compared by its digest, its pool, its count of
conversations and its URL, and not by where a pod kept the file. The
SGLang launcher names no graph for a sample, so the graph each sample ran
on is not compared: a comparison lists `observed_per_call_graph_dispatch`
under `unobserved`.

A launch whose engine differs from that of the campaign is refused, and the
refusal names the places that differ. Held equal are the engine, its
release, build and arguments, the layout, the graphs it captured, the KV
cache, the model, the GPUs and the libraries of the machine (`engine.host`),
and the verdict of each check of the pod. The limits the engine reported
(`engine.limits`, the size of the KV pool among them) and `engine.native`
are not held equal.

The archive holds an entry for `DYN_BENCH_KV_WARMUP` and for
`DYN_BENCH_PREFILL_REAL_SEED` whether or not one was written, so a launch
from the archive asks for real cached state by its word where the campaign
left the state to the run. The comparison leaves the word of the request
out and reads what each run resolved. A campaign planned with
`--fpm-state auto` is repeated with `auto`: the entries of the archive are
no second setting beside that option.

A smoke campaign is no source of a comparison. Its cells ran under the
limits of a smoke, which no launch of a repeat runs under, so the command
refuses it before a launch and asks for a formal collection of the plan.
The readiness check reads a smoke campaign.

The execution evidence of an SGLang cell is the record of its result
files: the engine block and the checks of each rank result. The validation
holds them to the request file and to the record of the launch where those
name a value; the limits and the machine an engine reports are its own
word. An SGLang run writes no observation of its workers and none of the
CPUs its processes ran on. Both reports say so. The readiness report states
it under `execution_evidence` and under `warnings` of every cell, also of a
cell whose files could not be read, and the repeatability report under
`execution`, as does the aggregate file beside it:

- the execution evidence is the record of the result files;
- the CPUs the processes of a cell ran on were not recorded. For a cell on
  Slurm the count of CPUs allocated on each node is recorded
  (`slurm-cpu-allocation.json` of the cell folder) and checked against
  `--fpm-slurm-cpus-per-task` before the cell starts, so a CPU policy of
  the plan (`--fpm-slurm-cpus-per-task`, `--fpm-slurm-cpu-bind`) is what
  the job asked of Slurm, and nothing shows that the binding held.

Neither holds a cell back. Both are rows of the capability table
(`worker_observation` and `cpu_observation` in `runtime/sglbench_rules.py`),
and so is the list of the readers (`campaign_reader`). The guided route,
`aisim onboard`, is not on that list: its readers refuse an SGLang campaign
with the text of the row, which names the two options above.

The collection validation (`aisim onboard validate-collection`) is one of
those readers, so an SGLang campaign has no collection validation. The two
options above give a repeatability comparison and a statement of the
execution evidence, as this section describes them. The interpolation gate
of the validation runs on no SGLang campaign. The command itself stops
before it opens a campaign: a request of `aisim onboard` names vLLM alone,
and the command asks for the plan directory that `aisim onboard plan`
wrote.

Not verified on an engine: no repeat of a collected SGLang cell has run on
GPUs. Whether two real launches of one cell record the same engine and the
same protocol is not shown. The unit tests repeat a campaign whose times
were typed in.

### Prefill batch sizes

A prefill cell of vLLM and of SGLang collects few batch sizes
([How individual points are selected](../../../docs/perf-model/fpm-self-service/implementation.md#how-individual-points-are-selected)).
For each new-token count the self-benchmark takes the powers of two up to the
largest batch that fits, adds that largest batch, and keeps the first N, three
by default. The largest collected prefill batch is then 4. Dynamo's vLLM
self-benchmark and AISim's two launchers share this rule and its default.
Dynamo's flag for N is `--prefix-max-batch-size-samples`. AISim's launchers
have no flag for it: they read N from the request of the cell, as
`workload.points.caps.prefill_batch_size_samples`.

You need this section when a simulation fails with
`FPM prefill query batch_size=N is outside the collected domain [1, 4]`.
With the `sol` method, the default for a registered architecture, FPM
interpolation answers a prefill batch above the collected range only when the
table passes the batch-flatness check (`prefill_batch_axis_is_flat` in
[`fpm_forward.rs`](../../../crates/core/src/perfmodel/perf_database/fpm_forward.rs)):
at equal token totals, the median difference between consecutive collected
batches must be at most 5 percent. With the `direct` method it answers
collected batch sizes only. For a table that misses the check, collect the
batches the simulation needs.

That number of kept batch sizes is the cap. The collector has no option for it.
Set it in `K8sConfig.extra_env` through `--generator-config`; the plan hash
covers that file:

```yaml
K8sConfig:
  extra_env:
    - name: DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES
      value: "5"
```

A formal prefill cell takes the entry as the cap. A cell of Dynamo's vLLM worker
reads it as a variable: the collector gives the value to the process of the
cell, and the files of the cell hold only the name of the entry and the SHA-256
of its value, in `generator-request.json`. A cell of AISim's launchers, vLLM or
SGLang, reads no such variable: the value stands in `request.json` of its cell
folder, as
`workload.points.caps.prefill_batch_size_samples`. In every other cell of these
launchers, a decode cell or a cell of a `--smoke` run, the entry has no effect,
and the plan names it on stderr, in the line that begins
`fpm_forward: no effect on a vLLM cell:` or
`fpm_forward: no effect on an SGLang cell:`. A campaign with
`--fpm-benchmark-points-file` ignores it: its points come from the
manifest. In a plan of AISim's launchers the entry then has no effect as well,
and a bad value refuses the plan all the same (below). The largest collected
batch is `2^(cap - 1)`, up to the engine's sequence limit:

| Cap | Largest collected batch | Reached for requests of at most |
|---|---|---|
| 3 (default) | 4 | 2,048 new tokens |
| 4 | 8 | 1,024 new tokens |
| 5 | 16 | 512 new tokens |
| 6 | 32 | 256 new tokens |

The last column holds for the default prefill token limit of 8,192
(`--fpm-max-prefill-isl`), which a batch must fit as a whole. For a longer
request the cell collects the largest batch that fits. For the SGLang cells
run so far, a cap of 5 collected about one and a half times the points of the
default.

What to know before using it:

- The entry changes the plan hash, so it starts a new campaign with its own
  artifact directory, and the decode cells are collected again. `--resume`
  against a checkpoint of the earlier plan is refused.
- The cell ids do not change. Publish with a `--fpm-database-root` that does
  not hold those cells yet. In a root that holds them the first publisher
  wins, as described above: the rows of the new run are skipped, and the
  `database` block of the checkpoint still says `passed`. Check
  `published_cells` and `skipped_first_publisher_wins` in that block, not only
  its `status`.
- Above the new largest batch nothing changes. A table that missed the
  batch-flatness check will very likely miss it again: almost all of the
  check's comparisons are between batches 1 and 2, which a larger cap does not
  change. Choose a cap that covers every batch that is needed.
- Inside the range, the `sol` method estimates a batch that was collected at
  few new-token counts, or not at all, from the neighbouring batches, with no
  flatness check. It refuses the few queries that have no collected point near
  enough. The `direct` method refuses a batch that was not collected.
- A `--smoke` run does not exercise the cap: the collector passes
  `--prefix-max-batch-size-samples 1` to a smoke prefill cell, and the flag
  wins over the variable. The command of a cell of AISim's launchers carries no
  such flag: the request of a smoke prefill cell holds that cap of 1, and the
  line on stderr names the entry.
- The cap is recorded in the benchmark result file. A result of Dynamo's vLLM
  worker holds it as `config.prefix_max_batch_size_samples`. A result of
  AISim's launchers has no such key: the cap stands in `request.json` of the
  cell folder, as `workload.points.caps.prefill_batch_size_samples`, and
  every result file of the cell repeats the request under `request`. No
  `run.sh` holds the entry, and the checkpoint and the published rows do not
  carry the cap.
- `--fpm-max-prefill-batch-size` is a different setting. It narrows the
  sequence limit of the prefill cell's engine, and no batch above that limit
  can be collected.
- A bad value (empty, not an integer, or below 1) refuses a plan of AISim's
  launchers when it is made: `K8sConfig.extra_env sets
  DYN_PREFIX_MAX_BATCH_SIZE_SAMPLES: its value is not an integer. Give a
  whole number of at least 1, or remove it.` For a value below 1 the text
  holds `sample caps: prefix_max_batch_size_samples must be >= 1`, for a vLLM
  plan `sample caps: prefill_batch_size_samples must be >= 1`, in the
  place of `its value is not an integer`. A `--smoke` plan of the prefill
  phase alone does not read the value. A bad value of an entry given as a
  reference ([SGLang cells](#sglang-cells)) refuses each cell that reads
  it before its Pod is scheduled, with the same text after
  `cell <cell id>: `.
- For a plan of AISim's launchers the entry belongs in `K8sConfig.extra_env`. The
  name in the pod spec refuses the plan, and so does, on Slurm, the name in the
  environment of the collector unless an entry gives the cap
  ([vLLM producers](#vllm-producers), [SGLang cells](#sglang-cells)).

A cap of 5 has been collected once: one SGLang campaign on Kubernetes, with
one model on one GPU. The request of an SGLang cell as the carrier of the
cap has run in the unit tests only. No other cap has been run; the other
rows of the table come from the launcher's grid code, and above 5 the cell
may seed more prefix tokens than the KV cache holds. By the code the entry
applies to a formal prefill cell of either vLLM producer as well, but no vLLM
cell and no Slurm campaign has been run with it.

### Two campaigns in one namespace

The id of a cell, and with it the name of its Pod or workload, is derived from
the backend, the model, the system, the phase, the topology, the dtypes and
the backend identity. The backend version and the plan hash are not part of
it. Before a cell starts, the collector deletes any workload of that name in
the namespace, so that what an interrupted run left behind cannot write into
the new attempt.

Two campaigns that share a cell, for example one model collected at two
backend versions, must therefore not run in one namespace at the same time:
the second deletes the first one's Pod in the middle of its run. Run them one
after the other, in separate namespaces, or with different GPU counts. This
holds for vLLM and for SGLang. The two [vLLM producers](#vllm-producers) give one
configuration two ids, so their campaigns do not meet in this way.

### A shared model-cache volume

Generator's `run.sh` sets `HF_HOME` to the model's path inside the model-cache
volume, unless `K8sConfig.k8s_hf_home` names another path. Where it can write,
it creates `flashinfer-cubins` under `HF_HOME` and `fpm_datasets` beside it, so
that pods of Dynamo's vLLM worker reuse downloaded kernels and the KV warm-up
dataset. On a read-only volume it uses scratch directories in the pod.
The `run.sh` of a cell of AISim's launchers, vLLM or SGLang, creates
`flashinfer-cubins` only, and the launcher chooses the dataset folder: the
folder that the request of the cell names; without one, `fpm_datasets` beside
`HF_HOME` where it can make and write that folder; otherwise a fresh folder
`fpm_datasets.<random>` under `TMPDIR`, or under `/tmp` where `TMPDIR` is not
set.

On a writable volume that other users share, set `K8sConfig.k8s_hf_home` to a
path outside the volume, for example `/tmp/hf-home`. An SGLang cell loads the
model from its path inside the volume. A cell that sends dataset text reads
the dataset folder, which with this setting is an empty folder of the pod, so
name the folder or the file as [MoE cells](#moe-cells) describes. A cell that
sends seeded token ids does not read the dataset folder, so
it needs neither directory there. SGLang cells on H200 have been collected
with this setting.

## Failure philosophy: observe, don't predict

There is no declarative expected-failure layer. A case that cannot run on the
current framework version fails fast and is recorded in `errors_<module>.json`
and `collection_summary_<backend>.json` with a classification and a
(model, dtype) group label. The summary aggregates failures by group: a whole
group failing is a fix-me signal (collector bug, unverified combo, framework
gap), not something to tolerate or auto-skip. Missing points are tolerated
downstream by interpolation and fallback. Escalation rules — when a failure
deserves a `skips.py` entry or a registry `unverified` marker — live in
`.claude/rules/collector/failure_handling.md`.

On CUDA, `--gpu <type>` resolves the SM version from
`src/aisim_core/systems/<gpu>.yaml`. Use `--sm <version>` to override it or
specify an unregistered CUDA GPU. Without either option, the collector
detects the local device capability.

vLLM XPU collection rejects `--sm` and requires `--gpu b60`. The collector
exports the name as `COLLECTOR_SYSTEM` to select the matching `system`
entries in `collector/skips.py`. These exclusions are counted at run time.

`--plan-only --gpu b60` lists the selected ops without per-dtype counts or
B60 system exclusions (tracked in #676). The preview accepts an explicit
`--sm` even with `--gpu b60`. For example, adding `--sm 100` shows CUDA
SM 100 counts. Omit `--sm` when collecting on B60.

On B60, sliding-window attention with head size 64 requires a sink. The skip
table excludes the no-sink variant to avoid recording a PyTorch fallback as
FlashAttention. Head sizes 128 and 256 have native no-sink windowed kernels.
The worker checks estimated memory before allocation, including the temporary
bf16 and fp8 buffers used to permute cache blocks. It packs K/V directly in
the backend's stride order. Backend workspaces can still cause an allocation
failure, which the worker records.

To add a new architecture, create one `cases/models/<architecture>_cases.yaml`
file. To add a new model in an existing architecture, add the model path to
that architecture's `model_paths` list. Add shared op sweeps to the matching
`cases/base_ops/<op>.yaml` file. Add a new op collector only when the existing
ops cannot generate the needed data points.

# Version Management

## Overview

Each backend (trtllm, vllm, sglang) has a **registry** (`registry.py`) that maps ops to collector modules, and a **version resolver** (`version_resolver.py`) that picks the right module at runtime. Individual collector files declare their compatibility via `__compat__`. The current collector framework versions and runtime images are declared in `framework_manifest.yaml`.

```text
framework_manifest.yaml — current collector framework versions and images (schema v2)
framework_manifest.py   — manifest loader/validator/resolver
op_catalog.py         — table→family identity map (op_backend_catalog.yaml)
model_cases.py       — model-centric model/SM case-plan resolver
registry.py          — declares which module handles which version range
version_resolver.py  — routes runtime version → module (packaging.version)
collect.py/collect_ops — validates __compat__ and fails incompatible ops
__compat__           — per-file metadata declaring supported framework versions
cases/               — model-centric case manifests and SM exceptions
wideep/              — WideEP collector namespace for special images/runtimes
wideep/*/registry.py — WideEP-only ops appended when the v2 plan requests them
network/             — collective communication collectors and Slurm network jobs
```

`framework_manifest.yaml` is `schema_version: 2`: each framework entry has a
`default` runtime (`version` + `images`) plus an optional `families:` map of
per-family overrides. Resolution for a given `(framework, op)` walks
`table → catalog family → families[family] or default` — exactly one runtime
per op, always. `families:` overrides require the op catalog
(`op_backend_catalog.yaml`); without it, family-scoped pins fail closed rather
than silently falling back to `default`.

Runtime specifications (under `default`, `families`, or model-scoped `models`
overrides) support these fields:

| Field | Behavior |
| --- | --- |
| `version` | Required exact package version; must also occur among `platform_versions` values when that map is present. |
| `images` | Required image variants, including `default`; public references require an index digest. |
| `platform_versions` | Optional nonempty map from CPU machine name to exact package build, for platform children of the same pinned image index. |
| `source_commit` | Immutable full 40-character lowercase Git SHA; required with `platform_versions`. |

For example, Kimi K3.1's model override selects distinct exact SGLang builds
for `x86_64` and `aarch64`, both bound to the same audited source commit and
image index. `platform_runtime_version` selects by `platform.machine()`;
`AMD64` and `arm64` normalize to `x86_64` and `aarch64`. An unlisted machine
fails closed instead of using `version`. These aliases permit CPU-only planning;
native Kimi K3.1 execution still requires Linux.

WideEP runtimes (`wideep_sglang`, `wideep_trtllm`) are flattened into peer
framework entries rather than nested under a `wideep:` key, so the same
per-op resolution logic applies uniformly. Each WideEP entry adds
`base_framework` (the stock framework it forks from), `data_backend` (which
table namespace its output is written under), and `collector_dir`.
`collect.py` uses `require_collector_runtime` to check the resolved pin. When
the pin includes a PEP 440 local build suffix (`+...`), the complete installed
version must equal it, including that suffix, using PEP 440 equality. A pin
without local metadata requires the same public version but permits local
CUDA/XPU wheel suffixes. It rejects mixed-pin selections across ops.

Image digests are policy, not decoration: the rule is syntactic — any image
reference containing `/` must be pinned with `@sha256:<64 hex>`; only bare
internal image names (no `/`, e.g. `deepseek-v4-blackwell`) are exempt. In
practice that means every public-registry reference is digest-pinned.
When bumping a version pin, re-fetch and update the digest for every image
variant touched — a stale digest silently keeps pulling the old image. Always
pin the manifest-list (index) digest, never a platform-child digest —
`docker buildx imagetools inspect <image>` prints the index digest; a child
digest pins one architecture and breaks the other platforms.

Use `collector.framework_manifest.resolve_op_runtime(framework, op)` to
resolve a single op's runtime, and
`collector.framework_manifest.validate_resolution()` to check the whole
manifest against every backend registry at once — it returns a list of error
strings (empty = valid) and is the fail-closed CI gate asserting every
registered op resolves to exactly one pinned runtime.

## File Naming Convention

- **No version fork**: `collect_{op}.py` (no suffix)
- **Version forks**: `collect_{op}_v1.py`, `collect_{op}_v2.py`, ... (sequential)
- The number is just an ordering key; the actual version range lives in `__compat__`

## `__compat__` Format

Every collector file must declare `__compat__` after the license header:

```python
# SPDX-FileCopyrightText: ...
# SPDX-License-Identifier: Apache-2.0

__compat__ = "trtllm>=1.1.0"
```

The format is `<framework><constraints>` using PEP 440-style operators:
- `"trtllm>=1.1.0"` — open-ended (latest version)
- `"trtllm>=0.21.0,<1.1.0"` — bounded range
- `"sglang>=0.5.5"` — sglang example

Pre-release ordering is respected: `1.1.0rc2 < 1.1.0 < 1.1.0.post1`.

## Registry Format

Each entry in `registry.py` is an `OpEntry` dataclass (defined in `collector/registry_types.py`).
Exactly one of `module` (unversioned) or `versions` (versioned) must be provided — this is
validated at construction time.

```python
from collector.registry_types import OpEntry, VersionRoute

# Unversioned (no fork):
OpEntry(op="gemm", module="collector.trtllm.collect_gemm", get_func="...", run_func="...")

# Versioned (has forks) — VersionRoutes in descending min_version order:
OpEntry(op="myop", get_func="...", run_func="...", versions=(
    VersionRoute("X.Y.Z", "collector.<backend>.collect_myop_v2"),
    VersionRoute("0.0.0", "collector.<backend>.collect_myop_v1"),
))
```

The resolver picks the first `VersionRoute` where `min_version <= runtime_version`.

## Adding a New Op

1. Create `collector/<backend>/collect_myop.py`
2. Add `__compat__ = "<backend>>=X.Y.Z"` after the license header
3. Export `get_myop_test_cases()` and `run_myop()` (or `run_myop_torch()`)
4. Add an entry to `collector/<backend>/registry.py`:
   ```python
   OpEntry(op="myop", module="collector.<backend>.collect_myop", get_func="get_myop_test_cases", run_func="run_myop")
   ```
5. Run `pytest tests/unit/collector/ -m unit` to verify registry integrity

## Handling a Framework API Change

When upstream framework `X.Y.Z` changes an API that a collector depends on:

1. Rename the original file to `collect_{op}_v1.py` (if not already versioned)
2. Create `collect_{op}_v2.py` with the new API calls
3. Add `__compat__ = "<backend>>=X.Y.Z"` to the new file
4. Add `__compat__` upper bound to the old file if it doesn't have one (e.g. change `">=1.1.0"` to `">=1.1.0,<X.Y.Z"`)
5. Convert the registry entry from unversioned to versioned (or prepend a new `VersionRoute`):
   ```python
   # Before (unversioned):
   OpEntry(op="gemm", module="collector.trtllm.collect_gemm", ...)

   # After (versioned — all forks carry explicit _vN suffix):
   OpEntry(op="gemm", versions=(
       VersionRoute("X.Y.Z", "collector.<backend>.collect_gemm_v2"),
       VersionRoute("0.0.0", "collector.<backend>.collect_gemm_v1"),
   ), ...)
   ```
6. Run tests to validate

## Runtime Behavior

At collection time:
1. `collect.py` reads the backend registry
2. `build_collections()` resolves each op to the correct module for the detected framework version
3. If the resolved module declares `__compat__`, it is validated against the runtime version — mismatches fail that op explicitly and are recorded in the error summary
4. Unsupported versions (no matching entry) are skipped with a warning

## Tests

```bash
pytest tests/unit/collector/ -m unit
```

Covers: version parsing (PEP 440 with rc/post), `__compat__` constraint evaluation, module routing, and structural validation of all three registries.

XPU worker tests can be collected without PyTorch. The MoE partial-sweep
failure test runs with a stub and repeats with real CPU tensors when PyTorch
is installed. Import checks cover a fresh process, an inherited PyTorch mock
and an unavailable PyTorch package.

# Collect gemm/attention/moe data/etc.

## Smoke Test

Use `--smoke` to quickly verify the collector runs end-to-end. It randomly samples 4 test cases per op instead of running the full suite.

```bash
# Smoke test for sglang
python3 collect.py --backend sglang --smoke

# Smoke a specific op
python3 collect.py --backend trtllm --ops moe --smoke
```

## Power Monitoring (Optional)

The collector supports GPU power monitoring during kernel execution using NVML. This feature is optional and disabled by default.

### Enable Power Monitoring
```bash
# Basic power monitoring
python3 collect.py --backend trtllm --measure_power

# With custom minimum duration (default: 1.0s)
python3 collect.py --backend trtllm --measure_power --power_test_duration_sec 2.0
```

### Options
- `--measure_power`: Enable NVML-based power monitoring (samples at 100ms intervals)
- `--power_test_duration_sec`: Minimum test duration for accurate power readings (default: 1.0s)

### Output
When power monitoring is enabled, performance CSV files will include additional columns:
- `power`: Average power consumption during kernel execution (Watts)
- `power_limit`: GPU power management limit (Watts)

Published tables store both as Parquet DOUBLE with no nulls; `0.0` marks an unavailable measurement. `aisim data validate` rejects
a published `aisim-op-latency/v1` table whose `power` or `power_limit` is another type, null, negative or non-finite.

**Example output:**
```csv
framework,version,device,op_name,kernel_source,gemm_dtype,m,n,k,latency,power,power_limit
TRTLLM,1.2.0,NVIDIA H200 SXM,gemm,torch_flow,bfloat16,1024,4096,4096,0.234,523.4,700.0
```

### Requirements
Power monitoring requires:
- `pynvml` Python package: `pip install pynvml`
- NVML support (NVIDIA drivers)

If unavailable, a warning is logged and execution continues without power data.

### Notes
- Power monitoring adds minimal overhead (<1%)
- Kernel iterations are automatically adjusted to meet minimum duration for accurate measurements
- Backward compatible: without `--measure_power`, CSVs remain unchanged

## CUDA Graph Timing Policy

`benchmark_with_power` times kernels under CUDA-graph replay. A failed capture
raises (`allow_graph_fail=False`, the default) and the case fails classified.

- **No collector that writes a perf table may pass `allow_graph_fail=True`.**
  The eager fallback times the Python launch loop and ships that floor as the
  kernel latency, and no perf table records the helper's `used_cuda_graph`
  flag — `.claude/rules/collector/layer_permissions.md` allows a
  measurement-method degradation only when it is recorded in the output row.
  `tests/unit/collector/test_no_eager_graph_fallback_sites.py` pins this for
  every file under `collector/`. The last fallback sites (trtllm mamba2 and
  moe, wideep moe_compute, network trtllm alltoall) were closed;
  the sglang trtllm_mla prefill (B1) and the trtllm GDN lanes the day before.
- A collector that sweeps several cells inside one task counts failed cells
  and raises a strict-completeness error at the end (GDN, mamba2), so the
  other cells still ship rows and the failure lands in `errors_<module>.json`.
- Multi-rank collectors agree on the capture outcome before any rank replays
  (`collect_trtllm_alltoall._agree_graph_capturable`); a one-sided capture
  failure would otherwise hang the peers' first replay.
- `allow_graph_fail=True` remains available for ad-hoc diagnosis only; the
  result then carries `used_cuda_graph=False` and must not be persisted.

### Usage Example
```python
from helper import benchmark_with_power

def my_kernel():
    # Your kernel code here
    moe.forward(hidden_states, logits)

with benchmark_with_power(
    device=device,
    kernel_func=my_kernel,
    num_warmups=3,
    num_runs=6,
    repeat_n=1,
) as results:
    latency = results["latency_ms"]
    power_stats = results["power_stats"]
```

## For TensorRT-LLM
### Optional( Read if collecting for mxfp4 kernels)
To collect performance data for mxfp4 kernels used in GPTOSS models, depending on the version of TensorRT-LLM, you might need to manually install triton-kernels. If your version is **>= 1.3.0rc2**, nothing needs to be done and you can run the collection process directly. For any version before **1.3.0rc2**. Follow the below instructions to install triton-kernels and expose them to TensorRT-LLM
1. Build and install Triton (tested with the commit below):
```bash
git clone https://github.com/triton-lang/triton.git
cd triton
# Specific commit verified with TensorRT-LLM
git checkout f3067cd3bd0c29065fa4ecdb724b6f29cbabea5f
pip install -r python/requirements.txt # build-time dependencies
pip install wheel build
python3 setup.py bdist_wheel # if this step fails due cuda related error, you might need to set CUDA_HOME following the optional step
pip install ./dist/*.whl
```
2. (Optional) You may need to set CUDA_HOME env variable to successfully build triton
```bash
export CUDA_HOME=/usr/local/cuda
export CPLUS_INCLUDE_PATH=$CUDA_HOME/include:$CPLUS_INCLUDE_PATH
export C_INCLUDE_PATH=$CUDA_HOME/include:$C_INCLUDE_PATH
python3 setup.py bdist_wheel
```
3. Expose the Triton kernels to TensorRT-LLM The kernels are not packaged in the wheel, so set the environment variable TRITON_ROOT to your Triton clone:
```bash
export TRITON_ROOT=/local/user/triton
# TensorRT-LLM expects the kernels at:
#   $TRITON_ROOT/python/triton_kernels
```
### Run collection for all available operations
```bash
python3 collect.py --backend trtllm
```
For trtllm, the whole collecting process takes about 30 gpu-hours. On 8-gpu, it takes 3-4 hours.
Please note that the whole process will report a lot of missing datapoints with errors. But it's okay. Our system is kindof robust to fair amount of missing data.
Once everything is done, you might see mutliple xxx.txt files under the same folder. Refer to src/aisim_core/systems/ folder to prepare the database including
how many files are needed accordingly.

## Resume Collection (Checkpoint)

Checkpoint files are always written so an interrupted run can be resumed later:

```bash
# Normal run (writes checkpoint to .collector_checkpoint/)
python3 collect.py --backend trtllm

# Resume an interrupted run (skips already-attempted tasks)
python3 collect.py --backend trtllm --resume

# Custom checkpoint directory
python3 collect.py --backend trtllm --resume --checkpoint-dir /path/to/checkpoints
```

A task is marked **done** once it is attempted (success or failure).
Only tasks that never finished are re-queued on `--resume`;
`--resume-retry-failed` additionally re-runs previously failed tasks.
Running without `--resume` always starts fresh (overwrites old checkpoint).

## For SGLang

Use the pinned stock image, `lmsysorg/sglang:v0.5.14` (or its `-cu130`
variant), for normal SGLang collection.

```bash
python3 collect.py --backend sglang
```

This collects the stock SGLang ops, including:

- GEMM operations (FP8, BF16, INT8, INT4)
- MLA (Multi-head Latent Attention) for context and generation
- MLA BMM (Batch Matrix Multiplication) operations
- MoE (Mixture of Experts) operations
- Normal attention operations

Large-EP local expert compute is available as the separately routed `moe_ep`
operator under `wideep/sglang/collect_deepep_moe.py`; run it explicitly in its
pinned SGLang 0.5.10 image. WideEP MLA is not registered because its legacy
wrapper now reaches the stock 0.5.14-only module implementation.

### DeepEP multi-node collector
For models with DeepEP MoE, inter-node communication data requires a separate
multi-node setup. It is collected by the standalone
`wideep/sglang/collect_moe_a2a.py` collector, launched one Slurm job per
world size by `network/slurm/submit_moe_a2a.sh` — see section 4 of
`network/slurm/README.md`. The older manual log-scraping pipeline under
`wideep/sglang/deepep/` is deprecated (its README carries the retirement
story); do not add new data through it.

# Supporting a new large-EP (WideEP) model

Large-EP MoE uses stock `moe_perf` for modeled local expert compute and
`moe_a2a_perf` for measured dispatch/combine communication. To support model X:

1. **Declare the shapes.** Add the model to
   `cases/models/<Architecture>_cases.yaml` (new architecture: one new file;
   new model in an existing architecture: append to `model_paths`) and mark
   its `model_case_values.moe` rows with `wideep: true`. Correlated MoE
   dimensions (hidden/inter size, topk, expert count) stay together in one row;
   never cross another model's values. The `wideep` flag activates standalone
   A2A shape population.

2. **Ensure stock `moe_perf` coverage.** Local compute is modeled as a
   uniformly balanced stream over EP-local experts, using TP=1 stock MoE
   coordinates. Cross-version stock-table reuse is allowed.

3. **Collect `moe_a2a` across nodes.** From `network/slurm/`:
   ```bash
   bash submit_moe_a2a.sh                      # sglang DeepEP HT+LL, one job per world size
   bash submit_trtllm_alltoall.sh              # trtllm NVLink alltoall (single/multi-GPU NVL)
   ```
   The comm tables have no model column — a new model whose
   (hidden_size, topk, num_experts) tuple is already covered needs no new
   runs; a new physical shape lands in the sweep automatically once declared
   in step 1.

4. **Publish with sidecars.** Finalized communication parquet goes into
   `.../<system>/comm/<backend>/<version>/moe_a2a_perf.parquet` together
   with its `collection_meta.yaml` entry — never a parquet without its
   provenance. The per-world `moe_a2a` outputs need the cross-job merge
   procedure in `network/slurm/README.md` section 4.3.

## MoE table units and caveats

`moe_a2a_perf` records latency in microseconds; `load_moe_a2a_data` converts
leaves to milliseconds. Stock `moe_perf` retains its existing timing contract.

Stock `moe_perf` also supports optional Boolean `default_eligible` selection metadata. The [Core API contract](../../../docs/perf-model/configuration.md#choosing-a-forward-pass-api) defines automatic and exact-source selection. Finalization validates non-null Boolean flags and the named source required by `false`, excludes the flag from measurement identity, and preserves existing annotations when merging a legacy collection that omits the column. For new keys without a flag, the two Kimi K3.1 native SiTU kernel names default to `false` and other sources default to `true`.

**Legacy-overwrite caveats.** A new-schema row replaces a legacy-adapted
leaf only at the *same* key, and the legacy adapters derive their node/EP
geometry rather than reading it:

- Legacy sglang DeepEP comm tables carry no `ep_size`; the adapter assumes
  `ep_size = node_num * 8` (8-GPU HGX fleets). New `moe_a2a` worlds
  therefore overwrite those leaves only when collected at 8 GPUs/node — a
  4-GPU/node (GB200) world with the same node count keys differently and
  **coexists** with the legacy data instead of replacing it.
- The legacy trtllm alltoall table (GB200 NVL4) carries no `num_nodes`
  column; the adapter derives `node_num = max(1, moe_ep_size // 4)`. New
  rows overwrite only at 4 GPUs/node; a row with an explicit `num_nodes`
  column is honored as written.

**`log_perf` freezes the CSV header from the first row**, so optional
columns are all-or-nothing per file. In particular, power columns exist in a
staging CSV only if the very first logged row had them: flipping
`--measure_power` across a `--resume` of the same staging file appends rows
whose fields no longer match the frozen header — misaligned columns or empty
cells that fail at load time. Collect any one file with a single power
setting end to end. This property is also why the `moe_a2a` collector ships
**no power column at all** (owner ruling during PR review): its low-latency
timing covers one round-trip rather than a per-phase region, and meaningful
per-phase power would need winning-config re-runs — a measurement-method
design for hardware, not a column to fake. The loaders treat absent (or
null) power as 0.0.

# Test
Rebuild and install the new aiconfigurator. Please make sure you have your new system definition file prepared. It's src/aisim_core/systems/xxx.yaml

# Validate the correctness
Today, we have limited method to validate the database. You can try tools/sanity_check to validate the database a little bit. But it highly depends on your understanding
of the GPU system and kernel optimization.

# Known Issues

## NFS File Locking (Worker Deadlock)

**Symptom**: Collection stalls after a few test cases with no error messages.

**Cause**: `fcntl.flock()` doesn't work reliably on NFS. Workers deadlock when writing to shared output files.

**Solution**: Use `/tmp/` for output files, then copy results after collection.

# Support Matrix

For strict-native estimator coverage, use the
[FPE Support Matrix](https://ai-dynamo.org/aisim/fpe-support-matrix/).

## SGLang ordinary MLA context modules

For uniform-projection checkpoints, `run_attention_torch(..., ordinary_mla=True)`
collects the complete context attention module into
`mla_context_module_perf.txt`. It invokes SGLang's real `prepare_qkv_latent`
and creates fresh `AttentionInputs` on every warmup and timed iteration, so
Q/KV down-projection is included. Prefill is timed eagerly. The loaded projection
weights must match the requested single `gemm_type`; mixed BF16/NVFP4 modules
are rejected instead of mislabeled.

The CLI flag `--ordinary-mla` requires `--mode context --attn-type mla`.
Other combinations fail during argument parsing, before collection starts.
If any dispatch fails, the CLI reports its traceback, finishes the remaining
dispatches, and exits with status 1 so partial collection is not reported as success.

Pass `--target-tp-size 4` (or `8`) to derive the per-rank head count from the
model. It must be positive and divide the model's native head count. If
`--num-heads` is also supplied, it must equal native heads divided by TP.
Without an explicit TP size, ordinary MLA derives TP separately for each
per-rank head count. Python callers pass the actual per-rank head count and
`target_tp_size`. Set
`--chunked-prefill-size 16384` on the CLI, or `chunked_prefill_size=16384`
on `run_mla_module()` or `run_mla_module_worker()`, to reproduce a serving
chunk limit of 16,384 tokens. The worker forwards the limit into its subprocess.
Explicit limits must be positive for one-shot module collection.
Omitting the option keeps SGLang's default. The existing
wide-EP and DSA paths keep their separate behavior. The ordinary context table
uses the existing consumer schema; this does not add mixed-precision modeling.

## TRT-LLM MoE autotuning failures

TRT-LLM MoE collection requires either a loaded tactic cache or at least one
successful autotuning attempt before measuring a tuning-enabled case. Ordinary
failures may try smaller eligible token counts; if every attempt fails, the
case raises before timing or publishing rows. CUDA accelerator errors propagate
immediately. The successful collection path and historical profile values are
unchanged by this failure guard.

# Appendix: estimated extra collection time for long-context shapes

These are **provisional planning estimates**, in additional collection GPU-hours
above the pinned #676 baseline. They price the extra model-owned points enabled
by `--include-long-context`; the existing baseline anchors remain enabled when
the flag is off. They are not measured full-sweep totals or confidence bounds.
The table reflects the frozen pilot inventory; the later MiniMax MXFP8 alias
coverage correction adds projection-lane points that remain unpriced here.

## Estimated long-context increment

The estimates use each sampled SKU's own framework measurements and the frozen
added-case inventory. Rounded planning centers across the three frameworks are:

| GPU SKU | vLLM GPUh | SGLang GPUh | TRT-LLM GPUh | Long-context total GPUh |
|---|---:|---:|---:|---:|
| L40S | 2.0 | 2.6 | 3.4 | ~8 |
| H100 SXM | 4.4 | 2.7 | 1.9 | ~9 |
| H200 SXM | 3.9 | 10.2 | 1.7 | ~16 |
| B200 SXM | 2.6 | 18.3 | 5.5 | ~26 |
| B300 SXM | 2.2 | 18.7 | 1.3 | ~22 |
| GB200 | 3.5 | 9.5 | 4.5 | ~18 |
| GB300 | 5.6 | 13.9 | 10.6 | ~30 |
| A100 SXM80 | Unmeasured | Unmeasured | Unmeasured | Unmeasured |

The seven sampled SKUs total **approximately 130 GPU-hours** for the modeled
long-context work. Rows include explicit analogous-operation provisions where
native measurements are missing; 1,628 additional history cells still lack a
same-framework analogue. The table does not establish that every planned shape
fits memory or has a working native kernel.

Preparation scales with cache/input payload and execution with attention work,
including the sliding-window cap. Precision, geometry and dispatch extrapolations
remain assumptions. B300 uses the intended GLM NVFP4 collection recipe and its
own measurements; these timings do not establish canonical BF16 startup or
capacity equivalence. Other SKUs do not borrow B300 rates.

Inclusive point clocks contain input/history preparation, warmup, compilation,
graph capture and forwards. Forward latency is not added again. Existing worker
initialization is paid once when its group is extended; larger buffers and
shape-dependent setup can still add cost. Scheduler wait, GPU allocation launch
and idle reservation are excluded. Operator tests use one physical GPU even when
their geometry represents a TP rank; actual collective ranks are counted for NCCL.

## Broader expansion budget

The independent MoE token, KDA width and NCCL payload changes add a separate
**approximately 55 GPU-hours** of planning proxies across the seven sampled SKUs.
They are outside the history flag and are not part of the 130-hour history total.
Together, the modeled expansion subtotal is approximately **185 GPU-hours**.

A provisional **eight-SKU working budget of 300 GPU-hours** adds selected reserves
of 50 GPU-hours for unmeasured A100 work and 65 GPU-hours for remaining cases,
setup changes and retries. A larger engineering allowance is **750 GPU-hours
total**, not 750 additional hours. These reserves are budget choices, not measured
rates, statistical intervals or guarantees of successful coverage. No RTX PRO
estimate is included in this eight-SKU budget.

The supporting planning calculations, unrounded per-framework values, case
counts, native/proxy distinctions, source hashes and scratch calculations are
retained as local campaign artifacts outside this PR, together with the six
collection-cost audit scripts and their tests. These audit-only scripts are not
shipped under `tools/perf_database/`. The separate strict audit
keeps unqualified full totals unknown; these planning figures do not change its
validation results. Deferred native Kimi coverage is not priced as zero or counted
as equivalent-coverage savings.
