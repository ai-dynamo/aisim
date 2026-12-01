<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GLM discarded prefill histories

The vLLM GLM-5.3-Flash collector records chunks and prompt-length variance for a discarded prefill. Several requests can share the same offsets. These controls test whether one set of requests can account for the recorded forwards before the collector publishes a timing row.

| Control | Base `b7bd9b984` | Source `096914a8f` | Installed wheel `096914a8f` |
| --- | ---: | ---: | ---: |
| 75 feasible synthetic histories, rows published | 75 | 75 | 75 |
| 37 impossible synthetic histories, rows published | 37 | 0 | 0 |
| Archived rank medians recovered | 15 | 15 | 15 |
| Archived bundles eligible for formal publication | 0 of 6 | 0 of 6 | 0 of 6 |

Each case has a stable ID, scenario, per-forward variance, expected result and three observed results. The scenario gives the prompt lengths, seeded prefix lengths and every dispatch’s list of `[start, width]` token pairs. The result keys resolve to the full rejection reason or the measured fixture row’s checksum, latency and column count. The 75 preserved rows have identical checksums on all three runs. The fixture supplies the synthetic 10.1 ms latency. [Complete comparison](comparison.json).

The four-request oracle enumerates labelled assignments and checks each forward’s population variance. Its independent 32-request controls use a known assignment and two continuation offsets that only the first cohort can reach. The small perturbation case exercises the writer's floating-point variance tolerance. [Reproduction script](replay.py) · [Dynamo population variance](https://github.com/ai-dynamo/dynamo/blob/9abd2ef0d908c4bb323e1b8956ea76a5772a1d41/components/src/dynamo/common/forward_pass_metrics.py#L48-L81).

A separate collector test uses Dynamo’s Welford measurements for the same 31 integer prompt lengths with the shortest prompt first or last. It counts how many earlier forwards the collector checks under each ordering. The collector retains the smallest and largest measurements when continuing chunks share the same constraints. [Collector regression tests](../../../../python/aisim/tests/unit/collector/test_fpm_glm53flash_native_collection.py).

## Run the synthetic controls

Run these commands from the reviewed repository root. Each source checkout needs its own compiled native extension. The two `uv sync` commands build it and install the test dependencies in that checkout’s virtual environment. Set `wheel_python` to the Python executable in a third environment containing the reviewed wheel and its test dependencies. [Development environment](../../../../DEVELOPMENT.md) · [GLM test fixture](../../../../python/aisim/tests/unit/collector/test_fpm_glm53flash_native_collection.py).

```sh
base_checkout="$(pwd)/../aisim-glm-base"
git worktree add --detach "$base_checkout" b7bd9b9849589a302c4945b20847b3ea4b186d2a
uv sync --locked --project python/aisim --python 3.12 --extra dev
uv sync --locked --project "$base_checkout/python/aisim" --python 3.12 --extra dev
source_python="$(pwd)/python/aisim/.venv/bin/python"
base_python="$base_checkout/python/aisim/.venv/bin/python"
runner=benchmarks/evidence/collector/glm53flash-discarded-histories/replay.py
"$source_python" "$runner" --checkout . --compare source --output source.json
"$wheel_python" "$runner" --checkout . --installed --compare wheel --output wheel.json
"$base_python" "$runner" --checkout "$base_checkout" --compare base --output base.json
```

The source run loads the validator, database writer and native extension from the selected checkout. It compares the extension’s build-time inventory with the workspace and crate manifests, build script and every file under `crates/core/src`. The installed run verifies that both Python modules and the extension belong to the installed AISim distribution and match its `RECORD` hashes. Each comparison checks the run mode, both Python module hashes and the native source inventory digest. The inventory digest identifies the same source across independent builds on different platforms. Omit `--compare` when collecting results for another revision.

The script calls `aggregate_cell`, writes and seals each accepted table, and reads it back from Parquet. Each result file records `mode`, `validator_sha256`, `database_sha256` and `native_source_sha256`.

## Archived measurements

The file records both SHA-256 digests for every original rank and repetition sidecar. Each of its 15 rows lists the benchmark ID, phase and three measured values in seconds. The rank validator accepted all 15 records. Recomputing the upper median of the producer-selected raw samples reproduced every retained wall time. The comparisons used the original six rank files from vLLM 0.33.0. [Measured values and SHA-256 digests](comparison.json).

The archived plans name GB300. The ranks report GLM-5.3-Flash, vLLM 0.33.0, Dynamo 1.7.0.dev20261109, FP8 weights and KV cache, BF16 model dtype, TP4, PP1, DP1 and prefill/decode CP1. Expert parallelism was disabled. The measured times cover the scheduler’s whole-forward wall interval on DP rank 0. The configured bounds were 8,192 scheduled tokens and 256 requests. The launch requested automatic attention selection. All four TP workers in every capture reported `DEEPSEEK_V32_INDEXER`, `FLASHINFER_MLA_SPARSE`, `GDN_ATTN` and `KPOOL_TAIL`. Each rank entry links the original collection revision, plan, command record and four worker observations by digest or commit. The observations report model revision `04c4e9e95c5da8862dced7e5056455116f83a7e0` and vLLM build `4ba787ec9959e566d3b587a796dff07673324da5`. The Slurm command requested the `vllm-openai-v0.33.0-arm64-e3481489.sqsh` image, 16 CPUs per task and core binding.

The comparison records per-cell elapsed seconds, collector phase times, and the engine’s measured inference seconds from each run manifest. Time spent in model launch, seeding, warmup and teardown was not measured separately. GPU allocation start and release times are unknown.

Each run used synthetic tokens with seed 53 and prefix caching enabled. Each of the three prefill files contains single-request points with (new, cached) lengths of (64, 0), (64, 2,176) and (4,352, 2,176). The first two points use 64-token piecewise graph captures. The third uses eager execution. Each decode file contains full graph captures of sizes 1 and 2 with total KV reads of 4,096 and 8,192 tokens. Each point recorded five warmups and ten measurements. The upper median uses measurements 2 through 10. The six discarded attempts contribute zero timing samples.

All six full collection bundles reached the same producer-manifest check on the base, source and wheel. Their recorded runtime manifest was `e03ce97ad5365be9a3f1e8c37a96cea4c7ffa38fb2edf874b16b32782a07f454`. Formal publication requires `8255d36806bfbcd757d0265eb507b2d8e3267a348acaafcba3be0226cfeebb10`.

The original rank and sidecar files are retained privately. Archive holders can add `--archives "$archive_root"` to each command. The runner uses the original collection layout and records SHA-256 digests of the collector receipt, cell probe context, command record, run manifest and four worker observations for each rank. It checks the plan identity, matches the receipt’s Dynamo version to the rank and each worker’s instrumentation loader to the context. The public GLM whole-forward profiles in the pinned data catalog use vLLM 0.31.0. [Profile catalog](../../../../python/aisim/src/aisim_core/systems/profiles/glm53flash_fpm/hf_dataset.json) · [Public dataset](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/07f0080d1ab09d36c7f8b4197b5b8b6e7490cd5b/data/fpm).

To regenerate the recorded comparison, supply the six archived bundles to each run. For the installed run, also set `release_wheel` to the original macOS wheel file. The runner checks the wheel members against the installed files and records the compressed archive’s SHA-256. The assembler checks the two source reports, the installed report and its wheel digest.

```sh
"$base_python" "$runner" --checkout "$base_checkout" --compare base --archives "$archive_root" --output base.json
"$source_python" "$runner" --checkout . --compare source --archives "$archive_root" --output source.json
"$wheel_python" "$runner" --checkout . --installed --compare wheel --archives "$archive_root" --wheel-file "$release_wheel" --output wheel.json
"$source_python" "$runner" --assemble base.json source.json wheel.json --output regenerated.json
cmp regenerated.json "$(dirname "$runner")/comparison.json"
```
