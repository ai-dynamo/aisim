<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GLM discarded prefill histories

The vLLM GLM-5.3-Flash collector records chunks and prompt-length variance for a discarded prefill. Several requests can share the same offsets. These controls test whether one set of requests can account for the recorded forwards before the collector publishes a timing row.

| Control | Base `b7bd9b984` | Source `d42601861` | Installed wheel `d42601861` |
| --- | ---: | ---: | ---: |
| 75 request assignments allowed by the synthetic observations, rows published | 75 | 75 | 75 |
| 37 impossible synthetic histories, rows published | 37 | 0 | 0 |
| Archived rank medians recovered | 15 | 15 | 15 |
| Archived bundles eligible for formal publication | 0 of 6 | 0 of 6 | 0 of 6 |

The 112 synthetic histories test request ownership given a sequence of chunks. Their 11 scenarios include partial chunks that the stock scheduler would split differently under the archived 2,176-token block size. Each case has a stable ID, scenario, per-forward variance, expected result and three observed results. The scenario gives the prompt lengths, seeded prefix lengths and every dispatch’s list of `[start, width]` token pairs. The result keys resolve to the full rejection reason or the measured fixture row’s checksum, latency and column count. The 75 preserved rows have identical checksums on all three runs. The fixture supplies the synthetic 10.1 ms latency. [Complete comparison](comparison.json).

The previous comparison records collector `9087f6c2f`, its wheel and the rejection reasons it reported for continuing chunks. [Historical comparison](https://github.com/ai-dynamo/aisim/blob/5189d6c876f08d9bf4d29d0be8b0e80fd7c989b7/benchmarks/evidence/collector/glm53flash-discarded-histories/comparison.json). The rebuilt wheel includes the SGLang token-usage metric from `main`, which changed five files in the native extension’s source inventory. [Native source change](https://github.com/ai-dynamo/aisim/commit/c8e859136fb995c986b7ce7e4fa425e0e65999dd).

The seven-request publication test checks a forward at offset 2,176 after one cold request reached that offset. Variance 200,704 would require both cold prompts and the collector rejects it. Swapping that variance with the later pair’s variance of 256 gives a feasible history and preserves the original 52-column row at 10.1 ms. [Publication test](test_histories.py).

The four-request oracle enumerates labelled request assignments and checks each forward’s population variance. Its independent 32-request controls use a known assignment and two continuation offsets that only the first cohort can reach. The small perturbation case exercises the writer's floating-point variance tolerance. [Reproduction script](replay.py) · [Dynamo population variance](https://github.com/ai-dynamo/dynamo/blob/9abd2ef0d908c4bb323e1b8956ea76a5772a1d41/components/src/dynamo/common/forward_pass_metrics.py#L48-L81).

A separate collector test uses Dynamo’s Welford measurements for the same 31 integer prompt lengths with the shortest prompt first or last. It counts how many earlier forwards the collector checks under each ordering. The collector retains the smallest and largest measurements when continuing chunks share the same constraints. [Collector regression tests](../../../../python/aisim/tests/unit/collector/test_fpm_glm53flash_native_collection.py).

## Reproduce the stock scheduler dispatches

A separate CPU control runs the vLLM scheduler at commit `4ba787ec9` with prefix caching, Mamba align mode, a 2,176-token block and an 8,192-token budget. It uses a text-only model configuration, full-attention and Mamba cache groups, and one synthetic output token per completed prompt. After seeding both prefixes, the control explicitly resets the prefix cache to exercise a cold retry. The first forward schedules 4,416 tokens of one prompt and 2,176 of the other. The second schedules the remaining 2,304. The collector regression reads those dispatches and seals a 52-column fixture row at 10.1 ms. The fixture supplies the latency. [Scheduler-generated input](scheduler-prefill.json) · [Control generator](scheduler_prefill.py) · [Publication test](test_histories.py)

Set `vllm_python` to the Python executable in a vLLM 0.33.0 development environment. The recorded run used Python 3.12.12, CPU PyTorch 2.15.0 and Transformers 5.24.0 on macOS arm64. Set `vllm_checkout` to the checkout or source archive at the recorded commit. The generator copies the Python sources in `vllm/config` and `vllm/v1/core` and the request, output and KV cache interfaces to a fresh temporary directory. It verifies their digest before import and checks that the control loaded those modules from the verified copy. Set `source_python` to the Python executable in the AISim development environment for the collector test.

```sh
controls=benchmarks/evidence/collector/glm53flash-discarded-histories
VLLM_TARGET_DEVICE=cpu VLLM_USE_V2_MODEL_RUNNER=0 "$vllm_python" -I "$controls/scheduler_prefill.py" "$vllm_checkout" scheduler-prefill.json
cmp scheduler-prefill.json "$controls/scheduler-prefill.json"
VLLM_TARGET_DEVICE=cpu VLLM_USE_V2_MODEL_RUNNER=0 "$vllm_python" -I -O "$controls/scheduler_prefill.py" "$vllm_checkout" scheduler-prefill-optimized.json
cmp scheduler-prefill.json scheduler-prefill-optimized.json
PYTHONPATH=python/aisim "$source_python" -m pytest "$controls/test_histories.py"
```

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

The source run loads the validator, database writer and native extension from the selected checkout. It compares the extension’s build-time inventory with the workspace and crate manifests, build script and every file under `crates/core/src`. The installed run verifies that both Python modules and the extension belong to the installed AISim distribution and match its `RECORD` hashes. Each comparison checks the run mode, both Python module hashes and the native source inventory digest. The inventory digest identifies the same source across independent builds on different platforms. Omit `--compare` when collecting results for another revision. Source and wheel runs must produce the expected outcome for each case. Use `--compare base` to record the historical baseline.

Each report records a SHA-256 digest of the original scenarios and case inputs, including the expected decisions. The historical reference at `0ed82d428` supplies this digest. Recorded comparisons and assembly verify it independently of the observed rows and rejection reasons. The script calls `aggregate_cell`, writes and seals each accepted table, and reads it back from Parquet. Each result file records `mode`, `validator_sha256`, `database_sha256` and `native_source_sha256`.

## Histories raised during review

The `golden_diff` section compares every original case with the measured reference at `0ed82d428`. Its `changed_cases` list records the case ID, both outcomes and the reason for each difference, including a changed accepted row checksum. All 112 original publication decisions and all 75 accepted row checksums match. Five original refusals now identify contradictory prompt lengths across continuing chunks. Two of the 15 later cases have the same diagnostic correction. Their `corrected` and `public` fields retain the earlier results. The section also gives the expected decision for each of the 15 later cases. Five columns show the measured results from the reference, public `8cdaa03d9`, the original base, the current source and the installed wheel. Each result key identifies a full rejection message or an accepted timing row in `outcomes`. [Measured comparison](comparison.json) · [Dispatches, explanations and historical results](review-histories.json).

The first pair tests variances of 4,096 and 2,304 for two earlier requests. Another pair puts a finished 64-token request beside one survivor. In the 13-request batch, an unrelated 160-token request reaches the same offset later. Further cases cover three linked dispatches, a repeated group whose chunks split, and three request pairs whose lengths must satisfy all three measurements. The equal-length case needs three distinct copies of one prompt length. Adding a third 64-token request makes that case feasible. The independent oracle enumerates labelled request slots and the offsets each slot reaches, pruning endpoints that cannot reach that request’s full prompt. Each formal run checks all 15 labels. [Labelled oracle and formal replay](replay.py).

To reproduce the historical columns, prepare source environments for `0ed82d42863ffacd403ddc99c1c844bc97e9b1ec` and `8cdaa03d9f851b2900287b14359d9304d492863e` using the setup above. The corrected collector was measured at `e0c6b44160affbbae2bcd450f12e1ee01114327d`. Set the three checkout variables below to those revisions. Each command checks the Git revision, validator, database, native build inputs, original 112 outcomes and 15 additional outcomes. Assembly checks each current result against the historical measurements and the seven case-specific diagnostic changes.

```sh
"$reference_checkout/python/aisim/.venv/bin/python" "$runner" --checkout "$reference_checkout" --compare reference --output reference.json
"$public_checkout/python/aisim/.venv/bin/python" "$runner" --checkout "$public_checkout" --compare public --output public.json
"$corrected_checkout/python/aisim/.venv/bin/python" "$runner" --checkout "$corrected_checkout" --compare corrected --output corrected.json
```

## Archived measurements

All 15 archived upper medians match across the base, source and installed wheel. The largest absolute difference is 0 seconds for both the nine prefill points and the six decode points. For each of the six vLLM 0.33.0 rank and repetition-sidecar pairs, `archives[].points` lists the benchmark ID, phase and three measured values in seconds. The runner checks both file digests and recomputes the upper median from the producer-selected raw samples. Assembly rejects any change to the IDs, phases or medians. [Measured values and SHA-256 digests](comparison.json).

The archived plans name GB300. The ranks report GLM-5.3-Flash, vLLM 0.33.0, Dynamo 1.7.0.dev20261109, FP8 weights and KV cache, BF16 model dtype, TP4, PP1, DP1 and prefill/decode CP1. Expert parallelism was disabled. The measured times cover the scheduler’s whole-forward wall interval on DP rank 0. The configured bounds were 8,192 scheduled tokens and 256 requests. The launch requested automatic attention selection. All four TP workers in every capture reported `DEEPSEEK_V32_INDEXER`, `FLASHINFER_MLA_SPARSE`, `GDN_ATTN` and `KPOOL_TAIL`. Each rank entry links the original collection revision, plan, command record and four worker observations by digest or commit. The observations report model revision `04c4e9e95c5da8862dced7e5056455116f83a7e0` and vLLM build `4ba787ec9959e566d3b587a796dff07673324da5`. The Slurm command requested the `vllm-openai-v0.33.0-arm64-e3481489.sqsh` image, 16 CPUs per task and core binding.

The comparison records per-cell elapsed seconds, collector phase times, and the engine’s measured inference seconds from each run manifest. Time spent in model launch, seeding, warmup and teardown was not measured separately. The cell’s Slurm job ID links to a running allocation snapshot. Slurm’s `AllocTRES` records four reserved GPUs for each of the three jobs. Worker observations identify the devices as NVIDIA GB300. Each job covered two cells. The release time is unavailable, so each archive records `gpu_wall_seconds` and `gpu_seconds` as null.

Each run used synthetic tokens with seed 53 and prefix caching enabled. Each of the three prefill files contains single-request points with (new, cached) lengths of (64, 0), (64, 2,176) and (4,352, 2,176). The first two points use 64-token piecewise graph captures. The third uses eager execution. Each decode file contains full graph captures of sizes 1 and 2 with total KV reads of 4,096 and 8,192 tokens. Each point recorded five warmups and ten measurements. The upper median uses measurements 2 through 10. The six discarded attempts contribute zero timing samples.

When the saved plan includes an FPM profile, the runner selects the deployment for each cell’s topology and worker role and passes it to the collector. All six ranks report the same 2,176-token KV hash-block size as their deployment. All six full collection bundles reached the same producer-manifest check on the base, source and wheel. Their recorded runtime manifest was `e03ce97ad5365be9a3f1e8c37a96cea4c7ffa38fb2edf874b16b32782a07f454`. Formal publication requires `8255d36806bfbcd757d0265eb507b2d8e3267a348acaafcba3be0226cfeebb10`.

The six ranks identify Dynamo runtime scheduler revision `9abd2ef0d`, instrumentation revision `549601770` and real-seed port `99dae1f53`. Two ranks used scheduler overlay `12198c25dc77…` and four used `ca45cbda9f29…`. The archive replay reads the staged overlay and runtime source manifest for every rank and verifies both SHA-256 digests against the producer record.

The original rank and sidecar files are retained privately. Archive holders can add `--archives "$archive_root"` to each command. The runner uses the original collection layout and records SHA-256 digests of the collector receipt, cell probe context, command record, run manifest and four worker observations for each rank. It checks the plan identity, matches the receipt’s Dynamo version to the rank and each worker’s instrumentation loader to the context. The public GLM whole-forward profiles in the pinned data catalog use vLLM 0.31.0. [Profile catalog](../../../../python/aisim/src/aisim_core/systems/profiles/glm53flash_fpm/hf_dataset.json) · [Public dataset](https://huggingface.co/datasets/ai-dynamo/aisim-data/tree/07f0080d1ab09d36c7f8b4197b5b8b6e7490cd5b/data/fpm).

To regenerate the recorded comparison, supply the six archived bundles to each run. Preserve each cell’s `<run-name>/collection/fpm-artifacts/<plan-id>/smoke/cells/<cell-id>/slurm-cpu-allocation.json` and the sibling `logs/<run-name>-smoke-<job-id>/allocation.txt` for its job. The three snapshot paths relative to the archive root are

- `task13r-evidence-033/cluster/logs/t13r2-smoke-1838739/allocation.txt`
- `task16c-evidence-aisim/run1/logs/t16c-smoke-1936467/allocation.txt`
- `task16c-evidence-aisim/run2/logs/t16c2-smoke-1936972/allocation.txt`

For the installed run, also set `release_wheel` to the original macOS wheel file. The runner checks the wheel members against the installed files and records the compressed archive’s SHA-256. The assembler checks the two source reports, the installed report and its wheel digest.

```sh
"$base_python" "$runner" --checkout "$base_checkout" --compare base --archives "$archive_root" --output base.json
"$source_python" "$runner" --checkout . --compare source --archives "$archive_root" --output source.json
"$wheel_python" "$runner" --checkout . --installed --compare wheel --archives "$archive_root" --wheel-file "$release_wheel" --output wheel.json
"$source_python" "$runner" --assemble base.json source.json wheel.json --output regenerated.json
cmp regenerated.json "$(dirname "$runner")/comparison.json"
```

## Rust KV-cache capacity estimates

The Rust scalar estimator at `162eb20a3` (#1059) dropped the caller’s explicit decode context parallel size (DCP). With DCP 1, a nested decoder at tensor parallel size 2 still reported that it required an explicit DCP. The repair forwards the caller’s DCP and scheduler block size to Python. The historical reference at `0ed82d428` and the reviewed collector give the same results for the 60 GiB fallback fixture. A known block size reserves one null block. Omitting it reserves half of the capacity. [Original Rust call](https://github.com/ai-dynamo/aisim/blob/162eb20a3868e919b2c0a019abcd8d9a41bcc93b/crates/core/src/perfmodel/memory.rs) · [Embedded round-trip inputs and assertions](../../../../crates/core/tests/perfmodel/memory_round_trip.rs).

| DCP | Block size in tokens | Result at `0ed82d428` and the reviewed collector |
| --- | --- | --- |
| 1 | 16 | 1,411,424 tokens |
| 1 | 32 | 1,411,392 tokens |
| 1 | Omitted | 705,724 tokens |
| Omitted | 16, 32 or omitted | Requires explicit `dcp_size` |
| 2 | 32 | Fallback cannot represent context parallelism |

Run the test from the checkout root with the source environment prepared above. The required flag makes an unavailable Python import fail the test. [CI environment](../../../../.github/workflows/ci.yml).

```sh
site_packages="$("$source_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
PYTHONHOME="$("$source_python" -c 'import sys; print(sys.base_prefix)')" \
PYTHONPATH="$PWD/python/aisim/src:$PWD/python/aisim:$site_packages" \
PYO3_PYTHON="$source_python" AIC_REQUIRE_EMBEDDED_ROUND_TRIP=1 \
cargo test --locked -p aisim-core --features embed-python --test perfmodel_memory_round_trip \
  nested_scalar_capacity_forwards_optional_dcp_and_block_size -- --nocapture
```
