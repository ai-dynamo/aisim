<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Scoring rules: step MAPE and end-to-end TTFT/TPOT

What to compare and how to score, for stage 3 of [`aisim-benchmark`](../SKILL.md). Validate model
timing (forward-pass steps) and serving behavior (end-to-end TTFT and TPOT) separately. For a
new-model qualification, both layers are required for the requested cells; if asked for one,
run it and state the other as an evidence gap.

## Freeze the comparison

- Resolve the model and quantization artifacts, system, backend source and image digest, predictor
  checkout and native build, and the performance-data revision. Record uncommitted code and the
  runtime version separately from the selected data version.
- Match parallelism (TP/PP/EP/DP) and node topology, the precision of each component and of the KV
  or state cache, workload and tokenization, arrival or concurrency policy, cache state, scheduler
  limits, chunked prefill, graph mode and reservation, offload and speculative decoding. Use the
  measured effective settings, not defaults inferred from another framework version. Keep
  unknowns unknown.
- Agree on cells and thresholds before looking at scores. Accuracy is measured; the campaign or
  user sets the threshold. Without one, report measured errors and coverage and no pass.
  Do not replace the requested model, precision or hardware.
- Keep calibration or training data apart from validation data; keep a held-out campaign or
  temporal split when fitting. Selecting an artifact by its validation score is exploration, not an
  unbiased result.

## The predictor

End-to-end TTFT and TPOT predictions come from AISim **engine replay only**: `aisim predict --stack engine`
(`--capture-per-request` for request auditing) or the Python runner
(`aisim.runner.EngineReplayRunnerFactory().create(worker_id=0)`, then `runner.run(spec)` and
`runner.close()`; request `ReplayOutputRequirements(include_raw_report=True, capture_per_request=True)`
when auditing admission). Verify signatures at the checkout under test.

- Never score `cli_estimate` (`aisim.legacy_cli.api.cli_estimate`) or a wrapper around it,
  including the `aisim-adapt-server-config` estimate path. Replay models scheduling and KV
  admission that the analytical estimate does not.
- When replay is unsupported or fails for a cell, report that outcome. Do not fall back to an
  analytical estimate, and do not relabel one as replay.
- Verify that the loaded native extension matches the Python checkout before scoring. Record the
  replay's effective KV capacity and whether it was measured, supplied or estimated.
- Distinguish operation-level replay from replay with a whole-forward (FPM) model and an explicit
  artifact. Keep scheduling, workload and memory settings matched across methods.

This rule is for end-to-end predictions; it does not replace step validation.

## Step MAPE

The measured side is the producer's forward-pass boundary for each observed step; the predicted
side prices **that same scheduled work** (requests, new and cached tokens, decode KV, per-rank
identity, graph mode), never the simulator's own schedule. Joining steps by index across separate
runs is invalid. In this repository, `scripts/fpm_accuracy/score_sglang_steps.py` (`score`, `merge`)
and `scripts/fpm_accuracy/run_fpm_accuracy.py` implement these rules; prefer them over new scripts.

- For each step with measured latency `y > 0` and prediction `p` in the same units:
  `APE = 100 * |p - y| / y`, `signed_error = 100 * (p - y) / y`.
- **MAPE** is the arithmetic mean of APE over the predicted steps. Not the error of averages, not
  median APE, not token-weighted.
- Count eligible, predicted, unavailable, failed and excluded steps. An invalid or zero
  measurement is flagged, not clamped; a zero or refused prediction is unavailable, not 0 %.
  Unavailable predictions stay in the denominator of coverage.
- Report all, prefill, decode and mixed steps separately (per forward pass for speculative
  decoding), by workload cell, with signed bias and large-error examples.
- **Ranks.** With attention DP, require every rank at an iteration; the observed step is the slowest
  rank, dummy ranks included. Never sum simultaneous rank times or drop dummy-rank timing.
- **Reconstruction.** When step identity is inferred from aggregate logs instead of recorded, report
  exact and inferred steps separately. Unresolved lifecycle identity is unavailable evidence, not an
  interpolation miss.
- **Leakage.** Prediction inputs exclude the observed latency; an online regressor predicts a step
  before learning it. Compare predictors on the same ordered membership, and also on their common
  successful set when their coverage differs.
- **Pooling.** A pooled MAPE is the micro average over the steps of all pooled cells, from their
  sums, with the denominators. Pool only compatible inputs: one estimation mode, held-out data only
  (no calibration-seed or warm-up shards unless labelled diagnostic), and the same phase rules. A mean
  of per-cell MAPEs is a separately labelled macro average. A low MAPE on a small surviving subset
  does not qualify a model.

## End-to-end TTFT and TPOT

### Reuse existing end-to-end measurements

Look for public measurements before collecting, for example
[InferenceX](https://github.com/SemiAnalysisAI/InferenceX) results and recipes. Reuse a measurement
only when model, checkpoint precision, GPU and topology, backend and runtime version and workload
match, and record its source URL, artifact ID and hash, source commit, runtime image and metric
units. Older runtime data does not validate a newer runtime. Collect only the gaps, preferring the
same recipe's benchmark client, flags, workload and measurement semantics; adapt only cluster
plumbing (storage, namespace, allocation) and record each change. A modified run is not an
official result. Reused TTFT/TPOT does not satisfy step validation.

### Use the same serving experiment

Replay the measured experiment: the original workload or trace, arrival timing or concurrency,
actual input and output lengths, warmup, error counts and the measurement window. Mean ISL and OSL
alone are not a matched workload.

### Reconcile metrics before computing errors

- **TTFT.** Identify the clock start and the first-token event. Client TTFT may include queueing,
  transport, tokenization and frontend work; record the boundary rather than subtracting
  unexplained overhead. An isolated prefill duration is not end-to-end TTFT.
- **TPOT.** Verify the producer's definition. Commonly, per request,
  `(last_token_time - first_token_time) / (output_tokens - 1)` for requests with more than one output
  token, then the mean over requests. Token-weighted ITL, latency divided by OSL and reciprocal
  throughput are different metrics. Speculative bursts follow the benchmark's own accounting.
- Single-token, failed and cancelled requests need explicit inclusion rules; undefined TPOT is not
  zero. Match actual output lengths, not requested OSL.
- Compare mean to mean and a percentile to the same percentile; never infer percentiles from means.
- Convert units once (some exports are seconds, replay reports milliseconds).

### Score

Score TTFT and TPOT **separately at each matched operating point**, then compute MAPE over the valid
point pairs. This is point-level error of matching statistics, not request-level MAPE. Report signed
bias, coverage and latency-versus-load plots. When pooling cells, state whether points, requests or
cells carry the weight. Report saturation, timeouts and missing predictions instead of trimming the
high-concurrency tail after seeing the scores.

## Decide and diagnose

- Pass or fail only against the agreed thresholds and required coverage; otherwise report
  `measured, no threshold`, `failed` or `pending evidence`. Both layers must meet the requested
  scope before a new-model validation is complete.
- High step error: check composition, shapes, precision, data lookup and timing boundaries.
- Good step MAPE but end-to-end error: check scheduling, queueing, KV capacity, recompute, graph
  memory and serving overhead (`aisim-cpu-overhead-collect`); for AgentX use `aisim-agentx-gap-debug`.
  These are directions, not proof of cause. After a fix, rerun the matched cells and keep before and
  after evidence without tuning on held-out latency.

Deliver the per-cell comparison, raw paired rows, manifests and hashes, configs and commands, logs,
job IDs, exclusions and failures, and measured-versus-predicted plots. Keep outputs local unless
publication is authorized; never hand-edit generated dashboard payloads.
