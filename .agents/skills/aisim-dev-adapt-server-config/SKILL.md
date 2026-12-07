---
name: aisim-dev-adapt-server-config
description: Legacy - converts InferenceX DB config/benchmark pairs, Dynamo recipe YAML or confirmed custom serving configs into validated AIC estimate requests for the analytical cli_estimate path. A contributor skill kept for that legacy path. Use when adapting server configuration for that path, checking whether a recipe can be estimated, generating canonical request JSON, or explicitly running legacy estimates. Its estimates are not AISim predictions - replay (aisim predict --stack engine) is the supported predictor, and scoring predictions against measurements is aisim-onboard-validate.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, legacy, cli-estimate, server-config]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim dev: adapt server config (legacy)

> **Legacy.** This skill produces requests for the AIC analytical estimate path
> (`aisim.legacy_cli.api.cli_estimate`). Replay (`aisim predict --stack engine`) is the
> supported AISim predictor: do not use these estimates as AISim predictions or score them
> against measurements (see the
> [predictor rule](../aisim-onboard-validate/references/scoring.md#the-predictor) of
> `aisim-onboard-validate`). Use this skill only when the user asks for the legacy estimate path
> or for canonical estimate-request JSON.

Create versioned AIC estimate requests without silently dropping operating points. Keep
adaptation separate from estimate execution.

## Choose the workflow

- InferenceX DB record plus benchmark row: use the helper with `--format inferencex`.
- DynamoGraphDeployment with optional `perf.yaml`, or a concrete `dynamo-ci` SGLang benchmark
  recipe: use the helper with `--format dynamo`.
- Existing canonical request: use the helper with `--format request` to validate it.
- Any other format: follow [custom-mapping.md](references/custom-mapping.md). Do not pass it to a
  known-format adapter.

## Adapt a known format

Use an active AISim development environment with the `dev` extra installed
(`uv pip install -e './python/aisim[dev]'` from the repository root). The helper
requires `jsonschema`, which is not included in the base install.

Run from the AISim repository root:

```bash
uv run python .agents/skills/aisim-dev-adapt-server-config/scripts/adapt_config.py \
  --format inferencex --config configs-record.json --benchmark benchmark-row.json \
  --overrides '{"backend_version":"0.19.0"}'
```

```bash
uv run python .agents/skills/aisim-dev-adapt-server-config/scripts/adapt_config.py \
  --format dynamo --deploy deploy.yaml --perf perf.yaml \
  --overrides '{"system_name":"h200_sxm"}'
```

The helper prints an ordered adaptation report. Preserve every outcome, including rejected
points and warnings. Treat any rejection as unresolved; do not repair it with guesses.

For benchmark cookbooks or Slurm command templates, require a rendered concrete recipe or
DynamoGraphDeployment. For Helm inputs, require a rendered DynamoGraphDeployment; the matching
unrendered `benchmark-values.yaml` can supply literal `toolPipeline` workload points through
`--perf`. Do not evaluate templates or infer runtime parameters.

The helper validates adapted requests against both the Python model and packaged JSON Schema.
Use `--output PATH` to save the report.

## Handle unknown formats

Read [custom-mapping.md](references/custom-mapping.md). Inspect the source, then show the user:

1. Explicit source fields.
2. Inferred canonical fields and the evidence for each inference.
3. Missing fields and assumptions.
4. Every discovered operating point in source order.

Obtain confirmation before creating canonical request JSON. After confirmation, create
`aic-estimate-request/1.0.0` JSON and validate it:

```bash
uv run python .agents/skills/aisim-dev-adapt-server-config/scripts/adapt_config.py \
  --format request --request request.json
```

Do not add heuristic behavior to the SDK. Do not infer missing model identity, system, workload,
concurrency, or speculative-token acceptance without confirmation.

## Run estimates only on explicit request

Adaptation never runs an estimate. Add `--run-estimate` only when the user explicitly asks to
execute legacy `cli_estimate` estimates:

```bash
uv run python .agents/skills/aisim-dev-adapt-server-config/scripts/adapt_config.py \
  --format dynamo --deploy deploy.yaml --perf perf.yaml \
  --overrides '{"system_name":"h200_sxm"}' --run-estimate
```

Never execute recipe shell commands. The SDK only parses literal configuration values.
