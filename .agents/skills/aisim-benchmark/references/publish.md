<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Stage 4: publish a candidate

Stage 4 of [`aisim-benchmark`](../SKILL.md). Rules come from DEP
ai-dynamo/aisim#435; this stage does not widen them. Collection skills (`aisim-op-collect`,
`aisim-agentx-collect`, `aisim-cpu-overhead-collect`) hand their data to this stage.

## Gates (run, then report the output)

1. Guidelines: every row answered in the artifact or the PR provenance section
   ([guidelines](../../../../docs/perf-model/collector/README.md#benchmark-guidelines)). Missing rows are listed, not guessed.
2. Parallelism: `registry.evaluate(Context(...))`; `blocks_import()` stops the import, any error
   blocks qualification but allows archival. Unknown inputs surface as evidence gaps.
3. Structure: `check_manifest` for op-latency and FPM; `check_dataset` for all indexed categories
   (E2E through `load_e2e`). Also run the category-specific validators (including FPM self-service).
   `check_published_systems` when a system spec changed.
4. Records: `load_record` on every record; `verify_record` must pass before tier `verified`.
   `check_record_gpu_time`: warn for archival, error for `qualified`.
5. Catalog: `build_catalog(root)` regenerates the shards; `check_catalog_size` returns a `SizeReport`.
   Require no `("error", message)` entries in `SizeReport.findings`; report `"warn"` entries without
   treating them as hard failures.
6. Hygiene: no tokens, private inventory or private payloads; redact logs; keep raw output hash-linked.
   Before any upload to a public repository, the bundle must pass the public disclosure profile with no
   errors: `aisim_core.data.mirror.validate_tree(bundle, repo="ai-dynamo/aisim-data", profile="public")`
   (`python -m aisim_core.data.mirror validate --root <bundle> --repo ai-dynamo/aisim-data --profile public`).
   It scans every artifact and metadata field and rejects content the public policy withholds, such as
   InferenceX-derived E2E configurations, which the gates above do not check. Report its findings.

## Candidate, not promotion

- Stage a candidate as a path-identical directory under the dataset layout
  (`data/{op-latency,fpm,e2e,host-cost}/...` for configurations and `eval/...` for evaluation records,
  as returned by `write_record`) with the regenerated catalog.
- Operation tables: the collector stages finalized tables under
  `python/aisim/src/aisim_core/systems/data/<system>/<family>/<backend>/<version>/` (untracked; the
  repository carries no operation tables). Convert them to the op-latency layout with
  `python/aisim/tools/perf_database/publish_op_latency_tree.py build` and re-verify with `... audit`.
  Both commands read the packaged systems tree unless `--systems-dir` names another, so for a new
  collector run a default `build` and `audit` agree with each other while the candidate omits the new
  measurements. Prepare a systems tree that holds the collected tables under
  `data/<system>/<family>/<backend>/<version>/` (with any declared-reuse `reuse.yaml`) beside the
  `perf_data_reuse_manifest.yaml` and `query_versions.yaml` the run uses, pass the same `--systems-dir`
  to `build` and `audit`, and check the staged `source_map` rows (`source_sha256`, `destination_sha256`)
  against the SHA-256 of the run's own tables. Declared reuse is resolved into
  `catalog/op-latency-reuse.parquet`.
- Before handing off, let the real consumers read the new tables: compose the default systems root
  (`python scripts/ci/compose_systems_root.py` prints its path), copy it, add the new tables under
  `data/<system>/<family>/<backend>/<version>/`, point `AICONFIGURATOR_SYSTEMS_PATH` at the copy and
  rerun the queries that were missing ([default operation data](../../../../docs/reference/cli.md#default-operation-data)).
  A complete local dataset-layout tree can instead be read through `AISIM_OP_LATENCY_LOCAL`.
- The library on this branch has no publish function (`aisim data fetch` only downloads and verifies selected
  dataset files, see `docs/reference/cli.md`; it never uploads). Stop at the
  validated local bundle plus the gate output and give the user the exact upload step; upload only
  with explicit authorization, using their existing `hf auth login` or `HF_TOKEN`
  (never print or store it).
- The destination is the user's choice. Writes to the public `ai-dynamo/aisim-data` repository go
  through a Hugging Face PR revision; private or sensitive evidence (host names, job IDs, node load,
  local paths, raw logs) goes only to a private location the user names, never to the public
  dataset or `docs/`.
- Promotion (private to public) is a path-identical copy of selected configuration directories after
  the same validator passes, redaction is applied, the public catalog is regenerated and a maintainer
  approves. Never promote, never push, and never open a PR on your own.
- For the default runtime to read new operation data, the pin in
  `python/aisim/src/aisim_core/data/op_latency_pin.json` must name the dataset commit that holds it;
  raising the pin is an AISim PR of its own.
- A repository PR title is `<type>: <short description>`; link the candidate revision in the PR's
  provenance section.

## Report

Gates run with pass or fail, bundle path, record IDs and tiers, `gpu_time` totals with authority,
unanswered guideline rows, and the next action that needs a human.
