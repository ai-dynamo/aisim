---
name: aisim-benchmark
description: Run the AISim benchmark flow for a model and GPU - plan from the coverage catalog, collect op, FPM or end-to-end data and record its GPU time from the job record, score predictions (step MAPE, end-to-end TTFT and TPOT through engine replay) into a verified eval record, and stage a publication candidate. Use when asked to benchmark, collect, qualify, validate or re-evaluate a model on hardware, or to reuse existing evidence instead of re-measuring.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, benchmark, gpu-time, eval-record, dataset]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim benchmark flow

Four stages. Read only the reference for the stage you are in.

| Stage | Reference | Deterministic check it must run |
| --- | --- | --- |
| 1 Plan | [plan](references/plan.md) | `scripts/plan_catalog.py`: catalog query and GPU budget |
| 2 Collect | [collect](references/collect.md) | guideline rows answered; `scripts/record_gpu_time.py` |
| 3 Evaluate | [evaluate](references/evaluate.md), [scoring](references/scoring.md) | `verify_record`, `check_record_gpu_time` (`scripts/check_eval_record.py`) |
| 4 Publish | [publish](references/publish.md) | manifest, catalog, parallelism and disclosure gates |

Run the scripts from the repository root with an interpreter that imports this checkout's
`aisim_core` (for example `python/aisim/.venv/bin/python`). Library names are listed in the
[library reference](references/library.md).

Other AISim skills use parts of this flow: `aisim-op-collect`, `aisim-agentx-collect` and
`aisim-cpu-overhead-collect` launch jobs under the [job contract](references/collect.md#job-contract)
and stage data with the [publish](references/publish.md) stage.

## Rules that hold in every stage

- Follow the [benchmark guidelines](../../../docs/perf-model/collector/README.md#benchmark-guidelines).
  Do not copy them here; [record fields](references/record-fields.md) maps each row to where the library stores it.
- Never invent a measurement fact. Unknown stays null: GPU type, effective setting, cache state,
  GPU time, thresholds. Authority is `measured`, `declared` or `unknown`; only job records are `measured`.
- Run the library check instead of reasoning about its answer. Cite functions only from the
  [library reference](references/library.md), which lists what exists on this branch.
- Run GPU jobs through the collection skill or instructions the user names; ask if none was named.
  Whatever launches them must meet the [job contract](references/collect.md#job-contract).
- Authorization is not inherited across stages: submitting jobs, uploading to Hugging Face,
  opening PRs and promotion each need the user's explicit go-ahead. Planning and local scoring do not.
- Keep requested and observed settings, collection quality, resolved memory, replay coverage and
  measured accuracy as separate claims. A smoke run is not qualification.
- Thresholds are not defaults of this skill. Accuracy is measured; the campaign or user sets the
  threshold. Without one, report "measured, no threshold".
- Raw logs, results and records go in a run-specific output directory or the dataset, never `docs/`.

## Flow

1. Plan. Stop for reuse only with a complete, verified record for the exact requested identity
   and a prediction fingerprint matching the current predictor (including `code_version`,
   spec and profile hashes). The requested truth snapshot, truth artifact hashes and comparison
   workload must also match the record; confirm these against its truth inputs even when the catalog
   groups the cell as `reuse`. Unchanged truth and workload remain reusable; changed or unverified
   truth or workload requires re-evaluation. `have` or an unchanged spec alone is insufficient.
   For end-to-end cells, look up existing public measurements first ([scoring](references/scoring.md#reuse-existing-end-to-end-measurements)).
2. Collect only what is `missing` or `stale`; use the smallest layer that answers the question.
3. Capture `gpu_time` from the scheduler record of every collection and evaluation job.
4. Evaluate against truth that was not used for calibration; store and verify the record.
5. Publish a candidate; promotion is a maintainer decision.

## Scoring at a glance

The [scoring reference](references/scoring.md) holds the full rules. In short:

- **Step MAPE.** For each measured forward-pass step `y > 0` and its prediction `p` in the same
  units, `APE = 100 * |p - y| / y`. MAPE is the arithmetic mean of APE over predicted steps, per
  phase (all, prefill, decode, mixed). A pooled MAPE is the micro average over the steps of the
  pooled cells, reported with its denominators; a mean of cell MAPEs is a separately labelled
  macro average.
- **End-to-end TTFT and TPOT.** Score each metric separately at matched operating points, same
  statistic against same statistic (mean to mean, percentile to percentile), on the same workload,
  arrival or concurrency policy and request accounting as the measurement.
- **Predictor.** End-to-end predictions come from AISim engine replay only (`aisim predict --stack engine`
  or the engine replay runner). Never score `cli_estimate` or a wrapper around it; when replay is
  unsupported or fails, report that outcome instead of falling back.
- Unavailable predictions, invalid measurements and exclusions are counted next to the MAPE,
  never turned into zeros or dropped.

## Report

Per cell: stage reached, result or blocker, MAPE with `n_scored / n_total` and coverage,
exclusions, tier, record ID, GPU time with its authority, and the next action.
