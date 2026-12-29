<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Collector data format and identity

## Identity layers

Keep three identities distinct:

1. **Recipe:** which model/YAML profile requested a measurement.
2. **Invocation:** everything that changes the executed kernel or setup,
   including checkpoint quantization and runtime selection.
3. **Physical key:** the consumer-visible operation dimensions stored in a table.

Deduplicate only when both invocation and physical key are equivalent. Two model
aliases colliding on a table key do not prove they run the same kernel. Correlated
structural tuples (heads, KV heads, head dimension, window, TP) are expanded as
model shapes; unrelated axis lists must not manufacture nonexistent models.
Shared batch/sequence sweeps are applied afterward.

Population combines base and model YAML, resolves artifact precision policy,
applies universal mathematical/hardware constraints, derives invocation keys,
and deduplicates stable equivalents. Registry maturity and hang-only exclusions
then determine runnable cases. Ordinary backend errors and OOMs are observed
outcomes, not reasons to remove intended coverage before collection.

## Table layout and runtime pins

This is the staging layout of the collector and of the published dataset (`data/op-latency/`); the repository
does not carry the published tables. See [Default operation data](../../reference/cli.md#default-operation-data).

```text
python/aisim/src/aisim_core/systems/data/
  <system>/<family>/<backend>/<version>/
    <table>_perf.parquet
    collection_meta.yaml
    reuse.yaml                  # only when reuse is declared
```

The SDK reads operation tables only from `<system>/<family>/<backend>/<version>/`. From a
`<system>/<backend>/<version>/` directory only the whole-forward FPM table
(`fpm_forward_perf.parquet`, with its metadata) is read. AISim 0.15.0 is the last release
that reads operation tables (`<table>_perf.parquet`, `<table>_perf.txt`) and their
`collection_meta.yaml` and `reuse.yaml` from `<system>/<backend>/<version>/`, and the last
that reads the `INCOMPLETE.txt` and `SHARED_LAYER_REUSE.txt` marker files. A data root that
still has one of these fails with an error that names the directory; it is not read and not
skipped, so another root or version cannot answer in its place.

The Python SDK and the native source report raise `RetiredPerfDataLayoutError`
(a `ValueError` subclass). Rust reports `InvalidPerfData`, which stops estimator
fallback. `RustForwardPassPerfModel.best_available` exposes that error to Python
as a plain `ValueError` with the directory and migration instructions.

FPM publication checks all backend-first versions of the selected serving backend for
operation data and retired markers. It checks family directories for retired markers
at the requested backend and version. This also applies to an explicit `--fpm-database-root`.
Only the curated root requires a family with complete measurements. Publication does not
validate the whole root: version discovery can reject markers at other versions, and the
SDK checks communication data under `nccl` and `oneccl` separately.

The prediction regression grid's directory scan and the chart tool's changed-file
filter still recognize backend-first paths. Both skip directories with a partial
table in `collection_meta.yaml`. Only when that file is absent does `INCOMPLETE.txt`
cause them to skip a directory. `SHARED_LAYER_REUSE.txt` alone does not mark a
directory partial. The grid also omits directories containing only metadata.
Discovery is not runtime validation: `--versions all` can list a version that the
SDK rejects. The grid's default `--versions latest` also consults the SDK and can
fail during version selection. Migrate the root before replay.

### Migrating an old data root

Stop writers and keep an untouched backup of the entire root. Use a separate Git-tracked
working copy (`DATA`) containing just the legacy operation tables and markers. Leave out
`fpm_forward_perf.parquet`, `fpm_forward_perf.metadata.json` and `.fpm_forward_perf.lock`:
the layout tool rejects all three. If they share a directory with operation tables, include
those operation tables in `DATA`.

1. Save backend-level `collection_meta.yaml` and `reuse.yaml` separately by system, backend
   and version. For a partially migrated tree, restore the pre-migration snapshot if possible.
   Otherwise keep existing family directories separate until step 3. The tool cannot infer
   marker scope from the remaining tables alone: set mixed-tree markers aside and use the
   original collection records to identify their target families. Stop if scope is uncertain.
2. Run [`migrate_family_layout.py`](../../../python/aisim/tools/perf_database/migrate_family_layout.py)
   with `--data-root DATA --manifest M` to review the moves and any proposed marker drops.
   Run again with `--data-root DATA --execute`, then `--data-root DATA --verify --manifest M`
   to compare table counts.
3. Merge back any existing family directories without overwriting files. Place any saved
   markers in each confirmed family version directory. Split the saved sidecars by table
   stem using `families[].op_files` in `collector/op_backend_catalog.yaml`.
   In each `<system>/<family>/<backend>/<version>/`,
   restore only that family's `tables` records, preserving partial status, runtime and
   provenance. Route each `reuse` entry by its `table` even if the table exists only in
   the donor version. Preserve `from_version`, `reason` and `approved_by`. Keep schema
   versions intact. Stop for review if a mapping is ambiguous or a marker conversion
   would overwrite an existing sidecar. Commit the converted tree in the working copy,
   including all restored directories, markers and sidecars. The marker tool uses
   `git rm` and cannot remove untracked markers.
4. Review the plan from [`migrate_markers.py`](../../../python/aisim/tools/perf_database/migrate_markers.py)
   with `--data-root DATA` before adding `--execute`. Check the converted tree with
   `--data-root DATA --verify` and compare the restored records with the originals.
   If conversion fails, start again from a clean copy of the step 3 commit.
5. After both verifiers pass, copy each saved `fpm_forward_perf.parquet` and its matching
   `fpm_forward_perf.metadata.json` back to the original `<system>/<backend>/<version>/`
   path in the converted tree. Do not copy the lock file. Compare every pair byte for byte
   with the backup and check the SDK can load the converted data before switching roots.

`collector/<backend>/registry.py` names runnable operations; `PerfFile` names
tables; `collector/op_backend_catalog.yaml` maps tables to management families.
`collector/framework_manifest.yaml` resolves each producing framework/family to
its default or overridden version/image. A registry operation with no family
or runtime is an error. The consumer backend directory is not a substitute for
recording the producing runtime, especially for special/WideEP images.

A Parquet file is a table with an operation-specific identity, not just a numeric
latency grid. Preserve precision, phase, architecture/kernel, parallel dimensions,
and units. Collector finalization owns staging-to-Parquet conversion; use its
validation and [review tooling](reviewing-data.md). Whole-forward pairs use the
separate [FPM self-service format](../fpm-self-service/implementation.md).

## Head-axis keying

Attention/module rows persist rank-local `num_heads`. Native model identity is
an additional key where local dimensions alone do not determine computation:

| Family | Identity before numeric interpolation | Native geometry |
| --- | --- | --- |
| GQA attention | Local Q/KV heads, dimensions, window | Numeric key is computation-complete. |
| MLA kernels | Local heads with the supported fixed MLA geometry | Do not add an unnecessary native bucket. |
| MLA modules | Native model heads, then local heads | Explicit model-name pin, not a synthetic `num_heads * tp_size`. |
| DSV4 modules | Native heads, then local heads | Genuine TP sweep: `num_heads * tp_size`. |
| DSA / MiniMax MSA modules | Architecture, then local heads | Guardrails require one native geometry per architecture/table. |
| DSV4 sparse calibration | Native geometry by its own contract | Do not reinterpret its key as the module's local head axis. |

MLA module head sweeps can use `tp_size=1` as provenance while changing local
heads; their native geometry therefore comes from an explicit model pin.
Unpinned models fail. Genuine TP rows must agree with their native pin. The
module resolver chooses exact native, then the sole bucket, then nearest not
larger, then smallest, as implemented by the native loader.

MLA kernel reuse assumes the supported common latent/RoPE dimensions. A model
changing those dimensions needs a reviewed key/geometry contract. The existing
DeepSeek builder's Kimi-K2.5 kernel convention uses its fixed head reference;
module paths and Kimi-K3 use true geometry. Do not silently change that
prediction convention while reorganizing table keys.

DSV4 Flash/Pro share an architecture string but have different native module
geometry, so both native and local axes are required. See
[DeepSeek-V4](deepseek-v4.md) for its exact-match calibration rule.

## Provenance and population coverage

`collection_meta.yaml` records producing runtime, collector source/content hash,
case-plan hash, collection time, rows, and completion status per table. A single
event uses schema 1. Schema 2 retains `collections` histories for tables assembled
from several events; each event needs its own attestation, with optional explicit
runtime override and source-campaign subset information.

For a schema-2 collection event assembled from a measured campaign:

| Field | Meaning |
|---|---|
| `rows` | Rows from this event retained in the shipped table. |
| `classified_failures` | Count of classified case failures in this event. Use a non-negative integer, or omit the field or use `null` if the count is unreported. |
| `runtime` | Optional runtime override for this event. Supply a mapping with nonempty `framework` and `version` strings. Omitting it uses the top-level runtime. |
| `source_campaign_rows` | Optional original campaign row count; must be at least `rows`. |
| `source_campaign_status` | Optional original campaign status, `complete` or `partial`. |

Retaining a subset does not rewrite the original collector ref or plan hash.
Keep the original measurement artifact and document the selection or replacement
alongside the derived table's evidence.

The case-plan hash attests the attempted set, not the universe of possible shapes.
A completed filtered campaign is distinguishable from a full plan. Module failure
or no produced rows marks partial collection; classified individual failures can
remain valid observed outcomes. Never infer complete model coverage from a
`complete` table status. A table without corresponding provenance is a coverage
failure. Legacy provenance remains explicitly legacy, not newly measured.

Context-attention timing scope follows retained row identity. TRT-LLM
`1.3.0rc20`, `1.3.0rc29` and `1.4.0rc2` rows labeled `torch_flow` include RoPE
and both KV-cache writes; a collector measuring a different boundary must use a distinct
kernel identity. Unknown identities retain legacy accounting. A prepared
context slice cannot mix retained rows with incompatible timing boundaries.
Ignored duplicate coordinates still follow first-wins source precedence.
See [op-level timing](../methods/op-level.md#context-attention-measurement-boundaries).

See [CI](../../ci/README.md) for the repository gates.

## Reuse and source priority

With shared-layer sourcing enabled, primary measured rows take precedence and
approved donors fill missing physical shapes. The source chain distinguishes:

- Explicit same-backend `reuse.yaml` donors, including reviewed forward reuse.
- Eligible earlier same-backend versions; a newer version is not implicitly a donor.
- Cross-backend rows only through the kernel-identity reuse manifest and eligible
  shared/shared-fallback source labels.

A declaration needs table, donor version, reason, and review ownership; a
version directory can contain both primary rows and a declaration. Reuse does
not relabel the donor's runtime as a new measurement. Some operation loaders
have pinned overwrite semantics; preserve their source order and parity tests
instead of assuming every raw loader uses the same merge algorithm.

## Deviations

When a table measures a different path than serving runs, for example an
unfused kernel where serving fuses, the collector code that measures it says
so in a comment, the deviation note. The note gives what differs and on which
systems, the effect on predicted latency (over, under or unknown), the
framework source or evidence behind it, and, when known, how the deviation
could be retired. Data comments and docs point to that code instead of
restating it. Cases a collection leaves out are not deviations: they are
entries in `python/aisim/collector/skips.py`, with the reason as a
comment. Moving a pin means re-checking the notes of the bumped families,
keeping each that still holds and deleting the rest.

The authoritative implementations are
[`collector`](../../../python/aisim/collector/),
[`perf_database.py`](../../../python/aisim/src/aisim_core/sdk/perf_database.py),
and the [native table loaders](../../../crates/core/src/perfmodel/perf_database/).
