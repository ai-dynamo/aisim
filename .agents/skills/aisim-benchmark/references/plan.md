<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stage 1: plan a benchmark

Stage 1 of [`aisim-benchmark`](../SKILL.md). Do not re-collect what exists.

## Steps

1. Freeze the cell: model (with revision), hardware system ID, framework and exact version,
   parallelism, precision, layers wanted (`op`, `fpm`, `e2e`). Take unstated values from
   supplied configs; do not default them. Ask only for what cannot be derived.
2. Get a populated local catalog, including `catalog/systems.parquet` and the coverage shards
   `catalog/{op-latency,fpm,e2e}/<hardware>.parquet`. For a remote repository, download
   `catalog/**` from one immutable commit with `huggingface_hub.snapshot_download(repo_type="dataset",
   repo_id=..., revision=<full-commit>, allow_patterns=["catalog/**"], local_dir=<root>)`.
   `fetch.plan` / `fetch.fetch` retrieve indexes and payloads, not these coverage shards.
   If no catalog is reachable, say so and treat every cell as unknown, not missing.
3. Query it:

   ```bash
   python/aisim/.venv/bin/python .agents/skills/aisim-benchmark/scripts/plan_catalog.py \
     --dataset-root <root> --hardware <system> --model <hf-id> --framework <fw> \
     --gpus <N> --wall-hours <H>
   ```

   Pass `--prediction-fingerprint <fingerprint>` for each current `PredictionIdentity`, built
   with the current predictor's `code_version`, spec and profile hashes. Without a matching
   fingerprint the helper requires re-evaluation, even if the system spec is unchanged.
   Output groups cells into `reuse` (data and complete accuracy evidence with a matching fingerprint),
   `evaluate_only` (data, missing complete evidence or a matching fingerprint),
   `recollect_or_reevaluate` (`stale`: the system spec changed since the last record)
   and `collect` (`missing`). A row can combine several framework versions and configurations
   (`multi_version`), and its tier belongs to one latest record. Before reusing a cell, confirm the
   requested version has its own manifest and an evaluation record naming that exact identity.
   `submitted` records are not evidence for defaults or gates. A model listed under
   `not_in_catalog` has never appeared in the catalog: treat its cells as unknown and collect.
4. Estimate budget from the same script. The number is `estimated` (GPUs x wall hours x retry
   margin, queue wait excluded); show `prior_recorded_gpu_seconds` of comparable cells as a
   reference only. A null prior is "never recorded", not zero.
5. Check the [guidelines](../../../../docs/perf-model/collector/README.md#benchmark-guidelines):
   list which rows (settings, workload, warmup, boundaries, ranks) the planned run will answer.
6. For end-to-end cells, follow the [public measurement lookup](scoring.md#reuse-existing-end-to-end-measurements)
   before planning a new run.
7. Name the launcher: the collection skill or instructions the user names; ask if none was named.
   Check that it meets the [job contract](collect.md#job-contract) before planning around it.

## Output

A plan with the cell, the catalog group per layer, the reuse decision, the collection commands
for the named launcher, the budget with its inputs, and acceptance thresholds if the user or
campaign gave any (otherwise "measured, no threshold"). Stop for approval before any GPU job when
the budget exceeds what the user authorized.
