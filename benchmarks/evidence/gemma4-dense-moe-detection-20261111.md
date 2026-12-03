<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dense Gemma 4 MoE classification evidence

The shape and recommendation probes below were originally reported on
2026-11-13 on macOS arm64 (Python 3.13.18), comparing the then-branch sources
with `f85518b36`. Their reported pre-rebase identity, `29bb28580`, is not
available in this checkout; these tables remain historical author-reported
results, not verification of the current head. No GPU was run, and no
performance data was added, re-collected, or re-fitted.

The current code head is `7486412a2`, the fallback-alignment review commit on
top of the rebase of this branch onto `origin/main` `bec1317cf`. It contains the
omitted-MoE-pair rejection, the single-dimension fallback resolution, the
pre-database width gate, the FPE generator guard and the hardware-fact/AFD pins
described below, plus the capacity-path fixes recorded under
[Verification at the current head](#verification-at-the-current-head). It also
aligns the raw expert probe with the fallback's dense-decoder selection,
re-checks the dense Gemma 4 rule against the geometry the fallback prices, and
reports a fallback routed-width mismatch as the same terminal configuration
error as the native gate. The
branch was rebased after earlier review rounds, so short SHAs in the sections
that follow label pre-rebase commits and no longer resolve in this checkout;
they are kept as history for the change each one made. The rebase also carries
main's new Gemma 4 KV-rate and wrapper-parity tests adjusted to pass an explicit
MoE width (the omitted pair is now the rejected form), and no new merge commit
remains. See [Current head and verification](#current-head-and-verification)
for the verification at the current SHA. Before that rebase the head was
`8f3a62e0fde729cf74db0b6b3551608338b367dd`, based on
`0809faae9e543487dcf2142dc6afe2427a42f9bd`, where the classifier fix was
`7d97aac50`, `ad2bb0b68` added the embedded bridge tests, and `a584153b9` added
the request-wide fallback regression and the CI enforcement flag. That lineage
is preserved by the rebase in `d4faab7fd`, `45d70db42` and `c63cd7668`; the
2026-11-18 sections below are historical. **The production behavior changes are
the classification itself and the non-integer expert metadata check**
(pre-rebase `8f3a62e0`, now `31800b398`): both expert fields must be integers
(excluding booleans), or absent, before sentinel and range checks; and the
ambiguous-omitted-MoE-pair rejection in `estimate_kv_cache` and
`ModelConfig.resolve_moe_parallelism` described below. The fallback also shares
the native gate's typed width rejection and applies the dense Gemma 4 rule to
the geometry it prices, as `7486412a2` records. The branch
also changes `.github/workflows/ci.yml` to enforce bridge imports in an admitted
Full CI run.

## Scope

This evidence covers parallel-shape selection, the generator producer
enumeration, the CLI and SDK consumers of the classification, and the public
recommendation path for the two Gemma 4 checkpoint kinds. It does not measure
serving accuracy, latency, or throughput. The recommendation probe supplies
constant metrics through offline runner and performance-model doubles, so
candidate scores are placeholders; only the selected shape set and the
feasible/infeasible status are meaningful.

## Current head and verification

The current code head is `7486412a2`, the fallback-alignment review commit on
top of the rebase of this branch directly onto `origin/main` `bec1317cf`; no
merge commit remains.
The pre-rebase history included three merges of `main` (`24d06d418`,
`1e321d584` and `29104f537`), and the earlier reviewed merge was `0faa4f402`;
those SHAs are historical labels as described at the top of this document. The
change set they carried is unchanged: the single-dimension fallback resolution,
the pre-database width gate, the FPE generator guard, the config contract's
omitted-MoE-pair rejection, the hardware-fact and preflight pins, the
search-space AFD pin, the dense checkpoint's omitted-width rule, the width-one
resolution in `ModelConfig` and the estimator, and the routed-rejection bridge
pin. The legacy CLI help text, the configuration adapter's stricter MoE-width
rule, the terminal `KvCacheEstimateError::BadConfig` contract and the
capacity-path fixes described under
[Verification at the current head](#verification-at-the-current-head) are also
included. One earlier merge reconciled the dense gate's
`InvalidEngineConfigurationError` (a `ValueError`) with
`fpe_support_matrix.classify_failure` and `test_fpe_support_matrix.py`; a later
main already carried the sentinel workflow-contract assertions, and the
branch's workflow edit remains the single `AIC_REQUIRE_DENSE_GEMMA4_BRIDGE=1`
line. Main's moves to the pinned op-latency dataset (#857) and human commit
authorship (#1008) are now part of the rebase base.

Relative to `main` at `bec1317cf` the branch changes 39 files
(`git diff --name-only bec1317cf HEAD | wc -l`, this document included). The
rebase reapplied the branch hunks on top of main's current contents in every
file, including `crates/core/src/perfmodel/fpm/model.rs` and
`python/aisim/src/aisim_core/sdk/memory/kv_cache.py`, so no merge commit or
merge-carried diff remains. Two deliberate differences from the pre-rebase
`8f3a62e0` blobs remain: the bridge test (`Python::with_gil` to
`Python::attach`, required by main's pyo3 0.30.1 move) and
`.github/workflows/ci.yml` (the single added
`AIC_REQUIRE_DENSE_GEMMA4_BRIDGE=1` line). The Rust error mapping also changes
`crates/core/src/perfmodel/memory.rs` and asserts the mapped variant in the
bridge test.

### Rust error contract

`b761646c0` classifies the `PyErr` that crosses the KV-cache bridge: an
`aisim_core.sdk.errors.InvalidEngineConfigurationError` now becomes
`KvCacheEstimateError::BadConfig { field: "engine", .. }`, and every other
Python failure keeps the historical `KvCacheEstimateError::Unsupported`
mapping. Both variants keep the Python diagnostic in `reason`. If the error
module cannot be imported the check fails closed to `Unsupported`.

This adds no enum variant and removes none: `BadConfig` was already declared, so
the `Serialize`/`Deserialize` shape is unchanged. The contract change is
behavioral. A configuration rejection that used to surface as `Unsupported` —
the variant an external caller could read as fallback-eligible — now surfaces
as `BadConfig`. No Rust caller in this workspace matches
`KvCacheEstimateError`, so no in-tree behavior changes beyond the reported
variant; external consumers that treat every `Unsupported` as fallback-safe
must treat `BadConfig` as terminal.

`crates/core/tests/perfmodel/dense_gemma4_bridge.rs` pins both sides:
`dense_gemma4_capacity_rejects_instead_of_estimating_naively` asserts the dense
rejection is `BadConfig { field: "engine" }` (lines 218-222) while still
checking the diagnostic, and
`unsupported_capacity_keeps_the_fallback_eligible_variant` asserts a coverage
miss keeps `Unsupported` with its model, backend, GPU SKU and reason intact.

### Omitted MoE dimensions

The request-wide re-raise exposed a pre-existing default in
`KVCacheEstimator.from_request`: it replaced an omitted `moe_tp_size` or
`moe_ep_size` with `1` before building the config, so an omitted pair always
became `moe_tp_size=moe_ep_size=1`.

Both shapes of that default conflict with
`ModelConfig.resolve_moe_parallelism`, which has always enforced
`tp_size * attention_dp_size * cp_size == moe_tp_size * moe_ep_size`. Only its
docstring text omitted `cp_size` while the code's `attn_width` and comment
included it; this branch corrects that text and shares one width-one rule across
both layers:

- Exactly one dimension omitted defeated the config's inference from the
  attention width, so a valid routed request such as `tp_size=4` with
  `moe_tp_size=2` became a width mismatch. For a routed checkpoint,
  `from_request` now leaves the single omitted dimension unset and resolves it
  from the attention width, as every other SDK path does.
- An omitted pair became `1x1`, which is not a layout a MoE model can serve at
  `tp_size*dp*cp > 1` (`4 != 1` in the invariant above). The config contract
  deliberately refuses to invent a layout the caller did not request, so the
  estimator applies the same rule: for a routed checkpoint,
  `estimate_kv_cache` and `KVCacheEstimator.from_request` raise
  `InvalidEngineConfigurationError` (`At least one of moe_tp_size or
  moe_ep_size must be set for MoE models.`) before the perf-database lookup and
  before the naive fallback can price `1x1`.

The rejection stops at attention width one, where the pair can only be `1x1`
and resolving it invents no choice. The Replay compiler
(`_worker_performance_model_metadata`) and the sweeper
(`sweeper/deploy.py::_performance_model_metadata`) both emit
`moe_tp_size=None, moe_ep_size=None` for an unsharded route on purpose, and the
canonical FPM identity records an unsharded pair as unset. Rejecting the pair at
width one made every single-GPU routed `estimate_num_gpu_blocks` call a terminal
error, so the estimator resolves those to `1x1` while still rejecting an
ambiguous omission at a wider width.

`ModelConfig.resolve_moe_parallelism` applies the same width-one exception
(`5a3fea421`), so the CLI estimate path no longer rejects the default routed
invocation (`tp_size=1` and no MoE widths) while the estimator accepts it. At a
wider width it still raises. The resolved `1, 1` is the only possible layout,
and the canonical unsharded FPM identity is unaffected because the producers
decide the `None`/`None` representation before building a config.

Dense checkpoints are the exception, because nothing reads the widths:
`ModelConfig` skips the invariant and dense models build no expert ops. They
keep the caller's explicit value and `1` for an omitted one, which is what
direct construction accepts; inferring from the attention width would turn
`tp_size=4, moe_tp_size=2` into `moe_ep_size=2` and reject a dense request the
guard otherwise allows. `estimate_kv_cache` still rejects an explicit
`moe_ep_size>1` for dense Gemma 4 before the database lookup.

`test_estimate_kv_cache_infers_an_omitted_moe_dimension` pins the routed
single-dim case, `test_estimate_kv_cache_rejects_an_ambiguous_omitted_moe_pair`
pins the width-greater-than-one rejection with the database and the fallback
made unreachable, `test_from_request_rejects_an_omitted_moe_pair` pins the
public classmethod, and
`test_estimate_kv_cache_resolves_an_omitted_moe_pair_at_attention_width_one`
pins the `1x1` resolution against an explicit pair on both paths. Two further
tests trace the actual producers, `_worker_performance_model_metadata` and
`_performance_model_metadata`, through the estimator so the metadata omission
and the resolved layout cannot drift apart.
`test_estimate_kv_cache_accepts_an_omitted_moe_pair_for_a_dense_checkpoint`
pins that a multi-GPU dense request still estimates natively, and
`test_estimate_kv_cache_keeps_one_for_a_dense_omitted_moe_ep_size` plus its
fallback counterpart pin that a dense single-omitted width stays `1`. This
changes production behavior for callers that passed one dimension or neither:
the routed single-dimension request now estimates natively instead of failing
the width check, an omitted pair at attention width greater than one now raises
instead of reaching the naive fallback, and an omitted pair at width one still
estimates as `1x1`.

The Rust entry points forward the rule rather than re-implementing it, and they
report it differently:

- `crates/core/src/perfmodel/memory.rs::estimate_kv_cache` takes a
  `KvCacheEstimateRequest`, whose `ParallelMapping` serde-defaults both widths to
  `None`, forwards them unchanged, and maps Python's
  `InvalidEngineConfigurationError` to
  `KvCacheEstimateError::BadConfig { field: "engine" }` (`b761646c0`). The
  rejected pair is therefore reachable and non-fallback-safe on this bridge;
  `routed_gemma4_omitted_moe_pair_maps_to_bad_config` pins it with a routed
  checkpoint at `tp_size=4` and both widths unset.
- `crates/core/src/python.rs::estimate_aic_num_gpu_blocks`, which Replay's
  `materialize_aic_capacity` calls, forwards `config.moe_tp_size` and
  `config.moe_ep_size` (both `None` when unset) to Python's
  `estimate_num_gpu_blocks` and wraps a rejection in
  `anyhow!("AIC KV-cache capacity estimation failed: ...")`. It does not return
  a `KvCacheEstimateError`; `AicTimingConfig::validate_parallel_shape` only
  requires the two widths to be configured together, so the omitted pair reaches
  Python and surfaces through that `anyhow` context.

At attention width one both entry points resolve `1x1`, which is what keeps an
unsharded routed Replay or sweeper deployment working.

### Fallback MoE layout and the pre-database width gate

The MoE-width resolution is shared with the naive fallback.
`estimate_kv_cache` used to pass `int(moe_ep_size or 1)` and
`int(moe_tp_size or 1)` to `NaiveKVCacheEstimator.from_model_path`, which
shards expert weights by `moe_tp_size * moe_ep_size`, while the native build
inferred the omitted dimension from the attention width. A request with
`tp_size=4, moe_tp_size=2` therefore priced `2x1` on the fallback and `2x2`
natively, so the same request returned two different capacities depending on
which path ran. Both paths now call `_resolve_moe_dimensions`, which applies that
inference for a routed checkpoint and passes dense widths through unchanged, and
the fallback runs it after the native build fails.

`test_estimate_kv_cache_naive_fallback_infers_a_single_omitted_moe_dimension`
forces `perf_database.get_database` to fail at `tp_size=4` on the routed
`deepseek-ai/DeepSeek-V3` checkpoint, then asserts the fallback's
`total_kv_size_tokens` equals the explicit `(2, 2)` layout. Before the fix that
comparison returned 1,867,790 versus 5,782,474 tokens.

`from_request` also validates the width invariant for a routed checkpoint after
building the config and before the perf-database lookup.
`test_estimate_kv_cache_rejects_a_moe_width_mismatch_before_the_database` pins
that gate with `perf_database.get_database` and
`NaiveKVCacheEstimator.from_model_path` made unreachable, and
`test_estimate_kv_cache_rejects_dense_gemma4_moe_ep_before_the_database` keeps
the dense Gemma 4 diagnostic ahead of it (the dense rule reads the raw
`moe_ep_size`, not the resolved pair).
`test_estimate_kv_cache_keeps_the_naive_fallback_for_a_valid_dense_gemma4_checkpoint`
keeps a well-formed dense checkpoint fallback-eligible.

`9c8e85f96` closes the remaining capacity-path gaps:
`_resolve_moe_dimensions` validates a supplied width with
`validate_parallel_size` before using it, so a direct `from_request` caller
cannot have `moe_tp_size=2.9` truncated to `2` and infer a layout from a value
it never supplied
(`test_from_request_rejects_a_non_integer_moe_width_before_inference`). The
naive fallback re-applies the dense Gemma 4 rule before pricing, so a transient
metadata read that let the pre-database preflight pass cannot return a capacity
for `moe_ep_size>1`
(`test_estimate_kv_cache_rechecks_the_dense_gemma4_rule_on_the_fallback_path`).
The Replay and Sweeper producer tests now pass the emitted metadata, including
the emitted backend version, to the production `estimate_num_gpu_blocks`
consumer and require positive capacity. The dense omitted-width fallback test
records the widths handed to `NaiveKVCacheEstimator.from_model_path` and
requires `(2, 1)` for both the omitted and explicit forms. The routed
disaggregated task test uses prefill DP2/EP2 and decode DP4/EP4, so each role's
attention width is asserted separately.

`b18c2819f` closes the last classification gap. When the config parser refuses
an architecture outside AIC's registry, `check_is_moe` raises and the estimator
treated the checkpoint as dense, so an omitted pair resolved to `1x1` even when
the raw config declares routed experts that the naive fallback prices.
`_classify_checkpoint_moe` now falls back to the checkpoint's own declaration,
using the same expert keys and positive-integer rule as the fallback's geometry
read, so the omitted-pair rule covers the checkpoint the fallback would price
(`test_estimate_kv_cache_rejects_an_omitted_pair_for_a_routed_unsupported_architecture`).
The pre-database `resolve_moe_parallelism` gate stays limited to supported
architectures because a refused one has no native build to mirror; the fallback
still resolves explicit widths after its own checks. The two expert-tile tests
that used an architecture-less nested config to exercise omission now pass
explicit widths and assert the typed rejection for the omitted form.

`1ded0b29e` and `236bd108c` close the download-policy and remaining capacity
review findings. The classification reads the capacity path adds now keep the
native path's database-before-download ordering for an unbundled HF ID: when
the database is unavailable, the fallback's policy-aware loader decides
whether to fetch metadata, so `allow_hf_config_download=False` reaches the
offline error without a network read, while local and bundled checkpoints keep
their validation and an opted-in caller keeps remote loading
(`test_kv_preflight_respects_offline_checkpoint_policy`,
`test_kv_fallback_downloads_checkpoint_metadata_when_enabled`,
`test_kv_native_remote_checkpoint_loading_stays_after_database`,
`test_kv_checkpoint_policy_preserves_gemma4_validation`). The attention
dimensions are validated with `validate_parallel_size` before an omitted pair
is resolved, so a fractional width cannot resolve `1x1`
(`test_fractional_attention_width_is_rejected_before_pair_resolution`). The
fallback re-resolves the pair from the loaded pricing config, so a transient
classification failure cannot price an omitted routed pair as dense
(`test_estimate_kv_cache_rejects_an_omitted_routed_pair_when_classification_fails`).
The raw routed probe applies the same per-constructor expert default as the
geometry read, so a refused wrapper with a GPT-OSS decoder and no explicit
count is routed (`test_raw_routed_probe_applies_the_gpt_oss_expert_default`,
`test_estimate_kv_cache_rejects_an_omitted_pair_for_a_gpt_oss_wrapper`). Both
capacity pages now state the dense Gemma 4 `moe_ep_size` exception.

`3d2ae8881` closes the parser gap for the other direction. A checkpoint that
sets `text_config.enable_moe_block` to true but omits both expert counts used
to normalize to `0` and classify dense, so the routed expert work it declares
was priced away without an error. The parser now rejects that shape before the
normalization (`test_gemma4_enabled_moe_block_without_routed_experts_raises`,
`test_gemma4_enabled_moe_block_with_zero_routed_experts_raises`). Dense
checkpoints keep `enable_moe_block` false and classify dense
(`test_gemma4_disabled_moe_block_without_routed_experts_stays_dense`), and a
malformed or one-sided value still reaches the classifier's existing type and
consistency diagnostics.

`7486412a2` closes the three remaining fallback-consistency findings. The raw
expert probe now reproduces the fallback's decoder selection before it reads the
expert keys, so a flat checkpoint whose leftover `num_experts` the fallback's
dense vLLM decoder drops is classified dense and an omitted pair prices as
`1x1` instead of being rejected
(`test_raw_routed_probe_ignores_a_leftover_expert_key_on_a_dense_decoder`,
`test_estimate_kv_cache_prices_a_dense_fallback_with_a_leftover_expert_key`); a
conflicting `architectures` entry keeps the experts, as the fallback does. The
fallback also applies the dense Gemma 4 `moe_ep_size` rule to the geometry it
just loaded, so two transient metadata failures cannot let EP2 through
(`test_estimate_kv_cache_rejects_dense_gemma4_ep_against_the_priced_geometry`).
A routed width mismatch in the fallback now raises
`InvalidEngineConfigurationError` instead of a plain `ValueError`, matching the
native gate, while a matching pair stays priceable
(`test_estimate_kv_cache_rejects_a_moe_width_mismatch_on_the_fallback_path`).

### Verification at the current head

Local runs at `7486412a2`, after rebasing the branch onto `origin/main`
`bec1317cf`, on macOS arm64, Python 3.13.18. The native extension was rebuilt
from this tree with `maturin develop` and the `pyproject.toml`
`extension-module,jemalloc` features, and the resulting
`aisim/_runtime.abi3.so` was put on `PYTHONPATH`, so the interpreter and
extension agree on `ENGINE_SPEC_SCHEMA_VERSION` (31 in this tree and on
`main`; an extension built from another branch with a different value fails
unrelated `perfmodel::py` tests). The rebase also brought main's newer Gemma 4
KV-rate and wrapper-parity tests, which now pass an explicit MoE width
because the omitted pair this branch rejects is the form those tests had
used. The Rust suite also needs the composed systems root that #857 introduced:
`python scripts/ci/compose_systems_root.py` prints it, and
`AICONFIGURATOR_SYSTEMS_PATH` must name it, as Full CI's
`prefetch-op-latency-data` action does. Without that variable the op-latency
tables are absent and most `perfmodel::` tests fail for missing data rather
than for a code defect. The embedded tests also need a `PYTHONPATH` that names
both this tree's `python/aisim/src` and the venv's `site-packages`; the
interpreter chosen by `PYO3_PYTHON` does not read an editable install's
`.pth`. The Python selection took 12m29s on its first run after the merge
because that dataset cache was cold; later runs reuse it and take under two
minutes.

| Verification | Tested commit | Result |
| --- | --- | --- |
| Targeted pytest selection (the twelve paths in the command below; includes the ambiguous-omitted-pair, unsupported-routed-checkpoint, GPT-OSS-wrapper, enabled-MoE-block-without-routing, transient-classification, offline-download-policy, fractional-width, width-one, producer-trace, production-GPU-block-consumer, non-integer-width, fallback-recheck, leftover-expert-key, priced-geometry-EP and fallback-width-mismatch tests, the pre-database-gate tests, the hardware-fact and AFD pins, and the FPE generator guard) | `7486412a2` | 2,073 passed, 0 failed |
| Full SDK unit suite (`python/aisim/tests/unit/sdk`) | `7486412a2` | 7,186 passed, 0 failed |
| Full CLI unit suite (`python/aisim/tests/unit/cli`), covering the updated `--moe-*-size` help text and the width-one CLI path | `7486412a2` | 486 passed, 0 failed |
| Configuration-adapter suite (`python/aisim/tests/unit/sdk/config_adapter`), including the packaged-schema drift check, the one-sided MoE-width rejection and the schema-level pair guard | `7486412a2` | 151 passed, 0 failed |
| `cargo test -p aisim-core --features embed-python --lib perfmodel::` (covers `memory.rs` and the `fpm/model.rs` fallback policy test); not rerun because `7486412a2` changes Python only and no Rust source differs from the tested tree | `a8addf89f` | 1,498 passed, 0 failed, 1 ignored |
| `AIC_REQUIRE_DENSE_GEMMA4_BRIDGE=1 cargo test -p aisim-core --features embed-python --test perfmodel_dense_gemma4_bridge`; same Python-only scope | `a8addf89f` | 6 passed; no skips |
| `cargo fmt --all -- --check` / `cargo fmt --check -p aisim-core` | `0f061a6c2` | clean |

The targeted pytest row is this command, run from the repository root at
`7486412a2`:

```
VIRTUAL_ENV=python/aisim/.venv PYTHONPATH=python/aisim/src \
  python/aisim/.venv/bin/python -m pytest -c python/aisim/pytest.ini -p no:timeout -q \
  python/aisim/tests/unit/sdk/test_memory_estimation.py \
  python/aisim/tests/unit/sdk/models/test_model_config.py \
  python/aisim/tests/unit/sdk/task_v2/test_task_config.py \
  python/aisim/tests/unit/cli/test_disagg_moe_comm_resolution.py \
  python/aisim/tests/unit/generator/test_gemma4_dense_enumeration.py \
  python/aisim/tests/unit/support_matrix \
  python/aisim/tests/unit/test_modern_recommend_context.py \
  python/aisim/tests/unit/test_model_hw_gemma4_facts.py \
  python/aisim/tests/unit/sdk/test_afd_composition.py \
  python/aisim/tests/unit/sdk/test_moe_kernel_source_consumers.py \
  python/aisim/tests/unit/sdk/test_utils.py \
  python/aisim/tests/cross_package/test_core_version_contract.py
```

The separate 2026-11-18 run below is a different, nine-path selection and is
kept as historical context for its own SHA.

The perf-model lib total is higher than the 1,476 recorded at `372f2e7c2`
because main added tests during the rebase. The pytest total is above the 1,999
recorded at `0f061a6c2` because these commits add twenty-five tests and one
routed parametrization and the rebase brought main's newer tests. These are
local results. The only commit after `7486412a2` updates this document. **No
Full CI run exists for this branch**; admission remains with the
maintainer.

### Support-matrix artifacts at the current head

The rebase onto current `main` does not change the stale-row
position, and this branch does not introduce those rows. [Support-matrix artifacts](#support-matrix-artifacts)
below holds the per-file counts and the constraint that blocks regeneration:
the 103 op-level FPE rows and the ten retired-version `FAIL` rows are
byte-identical to `origin/main`, and neither a Gemma-only patch nor a
per-model shard can refresh them. Until a maintainer settles the retirement
contract and runs a same-source FPE campaign, the matrices do **not** agree
with the classifier for those 113 rows; this PR neither fixes nor worsens
them.

The generator guard in this branch refuses to invent an artifact state.
`tests/unit/support_matrix/test_fpe_support_matrix_dense_gemma4.py` takes the
combinations the op-level FPE matrix still enumerates for
`nvidia/Gemma-4-31B-IT-NVFP4`, asks the generator what it would plan for each,
and requires no `moe_ep_size > 1` topology and no dense diagnostic. It passes
today: the three enumerated combinations (`a100_sxm` with `sglang` 0.5.10,
`trtllm` 1.0.0 and `vllm` 0.14.0) now enumerate 10/4/4 topologies with
`max moe_ep_size=1` and plan 10/4/4 builds, none of them rejected for being
dense. The generator therefore agrees with `check_is_moe` even where the
checked-in rows do not. Those three stale rows, and the ten retired-version CLI
`FAIL` rows, remain recorded debt rather than regenerated evidence; #1006 owns
the campaign that replaces them.

Neither guard hardcodes a combination list. The CLI guard checks every
combination `SupportMatrix().generate_combinations()` currently emits, so a new
CLI enumeration is covered without editing the test. The FPE guard intersects
that set with the checked-in FPE rows and calls the planner for each, so it
covers the combinations the op-level matrix still enumerates; a new FPE
combination enters it only when a same-source campaign regenerates those rows.
Widening either guard to historical rows would require the non-current state
that #1006 defines first, because today those rows fail the very condition a
widened guard would assert.

## Exact-head verification at `8f3a62e0` (2026-11-18, historical)

Local verification below covers the unchanged published head
`8f3a62e0fde729cf74db0b6b3551608338b367dd`, on Linux x86_64 (WSL2),
Python 3.12.3, pytest 9.1.1 and Rust 1.91.1. A maturin 1.16.0 release wheel
was built first, using the CI wheel's optimized release profile and
`extension-module,jemalloc` features from `pyproject.toml`. Dependencies,
wheel, Cargo targets, caches and pytest data were kept outside the checkout.
No weights were downloaded. The installed classifier and KV-cache sources were
byte-compared with the checkout before testing.

With `REPAIR_SCRATCH` set to an external scratch directory, the build and test
commands were:

```bash
export TMPDIR="$REPAIR_SCRATCH/tmp"
export CARGO_TARGET_DIR="$REPAIR_SCRATCH/cargo-target"
export UV_CACHE_DIR="$REPAIR_SCRATCH/uv-cache"
export CARGO_BUILD_JOBS=2
export UV_PROJECT_ENVIRONMENT="$REPAIR_SCRATCH/venv"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
uv sync --project python/aisim --frozen --extra dev --no-install-project
(cd python/aisim && uv tool run --from 'maturin>=1.12,<2' maturin build \
  --release --interpreter /usr/bin/python3 --auditwheel skip \
  --out "$REPAIR_SCRATCH/wheels")
uv pip install --python "$REPAIR_SCRATCH/venv/bin/python" --no-deps \
  "$REPAIR_SCRATCH"/wheels/*.whl
source "$REPAIR_SCRATCH/venv/bin/activate"
export PYO3_PYTHON="$VIRTUAL_ENV/bin/python"
export PYTHONPATH="$VIRTUAL_ENV/lib/python3.12/site-packages"
export AIC_REQUIRE_DENSE_GEMMA4_BRIDGE=1

python -m pytest -c python/aisim/pytest.ini \
  -o cache_dir="$REPAIR_SCRATCH/pytest-cache" \
  --basetemp="$REPAIR_SCRATCH/pytest-pinned-rerun" \
  python/aisim/tests/unit/generator/test_gemma4_dense_enumeration.py \
  python/aisim/tests/unit/cli/test_disagg_moe_comm_resolution.py \
  python/aisim/tests/unit/sdk/models/test_model_config.py \
  python/aisim/tests/unit/sdk/task_v2/test_task_config.py \
  python/aisim/tests/unit/sdk/test_memory_estimation.py \
  python/aisim/tests/unit/sdk/test_moe_kernel_source_consumers.py \
  python/aisim/tests/unit/sdk/test_utils.py \
  python/aisim/tests/unit/test_modern_recommend_context.py \
  python/aisim/tests/unit/support_matrix
cargo test -p aisim-core --features embed-python --lib \
  --test perfmodel_dense_gemma4_bridge gemma4 -- --nocapture
```

| Verification | Tested commit | Result |
| --- | --- | --- |
| Targeted pytest command above | `8f3a62e0fde729cf74db0b6b3551608338b367dd` | 1,160 passed |
| Rust policy test `dense_gemma4_expert_parallelism_is_not_fallback_safe` | `8f3a62e0fde729cf74db0b6b3551608338b367dd` | 1 passed |
| Embedded `perfmodel_dense_gemma4_bridge`, with import enforcement enabled | `8f3a62e0fde729cf74db0b6b3551608338b367dd` | 4 passed; no skips |

The pytest command includes all 19 inconsistent-metadata cases and all 48
public fallback-path type cases named in the regression table below. In the
first full invocation, while the embedded test executable was compiling,
1,159 passed and the public recommendation test failed because all eight
candidates were `resource_limited` (`evaluated=0`). That test then passed in
isolation, and the complete unchanged selection passed after compilation
finished. No assertion, timeout or production source was changed for the rerun.
The initial failure and both subsequent results are retained in the repair
run's scratch logs (`pytest-pinned.log`, `pytest-resource-probe.log`, and
`pytest-pinned-rerun.log`); native results are in `native-pinned.log`.

The PR description's 1,098-pass result belongs to `a584153b9`. Its older full
unit result (14,014 passed, 75 failed, 45 errors) was reported at `29bb28580`,
whose object is unavailable here; that broad suite was not revalidated by this
targeted rerun. Neither historical total is current-head passing evidence.

### Hosted CI evidence, separate from local verification

Hosted results are reported per head SHA. At `13743c36b` the Actions API
returned `success` for Fast CI (with `codeowners`), `DCO`, Human authorship,
Python Static Checks, Rust Format and `build`, and **no Full CI run**: the
upstream `pull-request/783` ref does not exist, so only a maintainer's
`/ok to test <sha>` admits it. Results for the current head are tracked in the
PR checks for that SHA; this document does not claim a hosted run for it.
`rust-feature-modes` is configured to enforce the bridge check, but has no
hosted validation result for this branch. Full CI admission, fresh reviews and
technical reapproval remain with the controller.

The following 2026-11-18 query is historical. It targeted exact head
`8f3a62e0fde729cf74db0b6b3551608338b367dd`
on 2026-11-18 and returned Fast CI, codeowners and GitHub Pages runs, and **no
Full CI run**.

The Repository Policy failure was independently checked in both hosted logs:

| Source | Exact source SHA | Run and failing job |
| --- | --- | --- |
| PR head | `8f3a62e0fde729cf74db0b6b3551608338b367dd` | [Fast CI 44420298369](https://github.com/ai-dynamo/aisim/actions/runs/44420298369), [Repository Policy 135211174950](https://github.com/ai-dynamo/aisim/actions/runs/44420298369/job/135211174950) |
| main | `0809faae9e543487dcf2142dc6afe2427a42f9bd` | [Fast CI 44409204366](https://github.com/ai-dynamo/aisim/actions/runs/44409204366), [Repository Policy 135172502498](https://github.com/ai-dynamo/aisim/actions/runs/44409204366/job/135172502498) |

Both fail
`tests/test_artifactory_wheel_handoff.py::test_wheel_handoffs_require_internal_containerized_runners`
at line 371 with `AttributeError: 'str' object has no attribute 'get'`.
The test calls `job.get("container", {}).get("image")`, while the Dynamo job
in `.github/workflows/readme-checks.yml` uses the valid string container form
`${{ vars.CI_JOB_CONTAINER_IMAGE }}`. Both that workflow and the failing test
are byte-unchanged between base `0809faae9` and reviewed head `8f3a62e0`.
Fast CI's aggregate fails as a consequence. This is a verified pre-existing
failure, not a passing check or a transient-infrastructure claim; its repair
is outside the two selected findings.

## Inputs and provenance

`check_is_moe()` classifies `GEMMA4MIX` from the parsed `num_experts`/`topk`
pair. The bundled checkpoints pin that pair:

| Bundled checkpoint | Git blob (`git hash-object`) | `text_config.num_experts` | `text_config.top_k_experts` | Classification |
| --- | --- | ---: | ---: | --- |
| `nvidia--Gemma-4-31B-IT-NVFP4_config.json` | `b8a5581721139016753fb549f1d7083393202348` | `null` | `null` | dense |
| `nvidia--Gemma-4-26B-A4B-NVFP4_config.json` | `1247fb379f4ac91070ebdc083389c6d005b72ccb` | `128` | `8` | routed |
| `google--gemma-4-26B-A4B_config.json` | `29512a0d8108fc06ea4cec3cf2be250cfe0b960a` | `128` | `8` | routed |

All three declare `architectures=["Gemma4ForConditionalGeneration"]` and
`model_type="gemma4"`, so the architecture alone cannot separate dense from
routed. The configs also carry `text_config.enable_moe_block` (`false` dense,
`true` routed). The parser now reads that flag to reject an enabled block with
no routed expert routing, and the Gemma 4 adapter validation also reads it; the
parsed `num_experts`/`top_k_experts` pair remains the dense/routed signal that
`check_is_moe()` and the model build price.

The blob hashes are identical on `origin/main` (`f85518b36` and the current base
`0809faae9`); this branch does not modify the bundled configs.

## Reproduction

Shape enumeration, from the repository root with the built native extension:

```python
from aisim.sweeper import model_hw

for budget in (1, 2, 4, 8):
    model_hw.parallel_configs_for(
        "nvidia/Gemma-4-31B-IT-NVFP4",
        "gb300",
        gpu_budget=budget,
        deployment_mode="agg",
        backend="vllm",
        max_seq_len=2048 + 128,
    )
```

The "before" column was produced by the same snippet in a clean
`git worktree add --detach /tmp/aisim-origin-main origin/main` checkout with
`PYTHONPATH=/tmp/aisim-origin-main/python/aisim/src`, not by overriding
`check_is_moe` in this tree.

The public recommendation path is covered by
`test_dense_gemma4_public_recommendation_is_expert_parallel_free` in
`python/aisim/tests/unit/test_modern_recommend_context.py`. That test fails
on `origin/main` with the `ValueError` below and passes on this branch.

## Shape enumeration

`gb300`, `vllm`, `deployment_mode="agg"`, `max_seq_len=2176`:

| GPU budget | `origin/main` `f85518b36` | This branch |
| ---: | --- | --- |
| 1 | 1 shape: `tp1/dp1/moe_tp1/moe_ep1` | 1 shape: `tp1/dp1/moe_tp1/moe_ep1` |
| 2 | `ValueError: ... dense Gemma 4 variants require moe_ep_size=1, got 2` | 3 shapes, all `moe_tp=1, moe_ep=1` |
| 4 | same `ValueError` | 7 shapes, all `moe_tp=1, moe_ep=1` |
| 8 | same `ValueError` | 15 shapes, all `moe_tp=1, moe_ep=1` |

The branch shapes are pure TP/DP/replica combinations (`tp{1,2,4,8}/dp1`); no
expert-parallel dimension is offered for the dense checkpoint.

Routed control, `nvidia/Gemma-4-26B-A4B-NVFP4`, is unchanged by the fix:

| GPU budget | `origin/main` | This branch |
| ---: | ---: | ---: |
| 2 | 6 shapes | 6 shapes (identical set) |
| 4 | 16 shapes | 16 shapes (identical set) |
| 8 | 36 shapes | 36 shapes (identical set) |

## Public recommendation path

`run_recommendation(..., stack="engine")` with offline doubles,
`max_candidate_gpus=8`, `max_trials=8`, `parallelism=1`, `concurrency=1`,
2048 input / 128 output tokens, `gb300`/`vllm`/aggregated:

| Checkpoint | `origin/main` `f85518b36` | This branch |
| --- | --- | --- |
| `nvidia/Gemma-4-31B-IT-NVFP4` | `ValueError: ... dense Gemma 4 variants require moe_ep_size=1, got 2` | 8 evaluated, 8 feasible, 8 selected, `moe` dims `{(1, 1)}` |
| `nvidia/Gemma-4-26B-A4B-NVFP4` | 8 evaluated, 8 feasible, 8 selected, `moe` dims `{(1, 1), (1, 2), (1, 4), (1, 8), (2, 1), (4, 1)}` | identical |

The dense checkpoint no longer aborts the whole recommendation, and the routed
checkpoint keeps every expert-parallel candidate it had before.

## Generator producer path

`enumerate_profiling_configs()` is the other consumer of `check_is_moe()`: the
result decides the wideEP gate, the multi-node memory floor, and
`build_disagg_parallel_lists(is_moe=...)`. The probe replaces the system-config,
weight, hardware-support and DGD-rendering lookups with fixed stubs (8 GPUs per
node, 180 GiB per GPU, 1.5x memory multiplier, 60 GiB dense / 800 GiB routed
weight so the routed case crosses the wideEP threshold) and calls it for
`gb300`/`vllm`:

| Checkpoint | `origin/main` `f85518b36` | This branch |
| --- | --- | --- |
| `nvidia/Gemma-4-31B-IT-NVFP4` | 6 prefill + 6 decode candidates, all 6 shapes expert-parallel (`moe_ep` 2/4/8 at `tp` 1/2/4/8), `is_moe=True`, wideEP off | 4 prefill + 4 decode candidates, `moe_tp=moe_ep=1`, `is_moe=False`, wideEP off |
| `nvidia/Gemma-4-26B-A4B-NVFP4` | 4 + 4 candidates, 4 expert-parallel shapes, `is_moe=True`, wideEP auto-enabled | identical |

The dense producer candidates were shapes a dense checkpoint cannot serve; the
routed ladder is unchanged.

## Cross-layer consumers of the classification

`check_is_moe()` also gates the search-space, CLI, and capacity paths. Each row
is pinned by a test rather than argued from reachability:

| Consumer | Dense Gemma 4 behavior | Test |
| --- | --- | --- |
| `generator/enumerate.py::enumerate_profiling_configs` | wideEP gate and multi-node floor stay off, and `build_disagg_parallel_lists(is_moe=False)` yields only pure TP/DP candidates | `test_dense_gemma4_producer_configs_are_expert_parallel_free`, `test_routed_gemma4_producer_configs_keep_expert_parallel_shapes` |
| `generator/request/sweeper.py::_resolve_model_facts` | `ModelFacts.is_moe` is `False`, so the rule engine never selects MoE fields | `test_generator_model_facts_follow_the_classification` |
| `sweeper/model_hw.py::resolve_model_hardware` → `parallel_configs_for` | `is_moe=False` shrinks the menu to pure TP/DP shapes; the derived `mla` and `enable_wideep` facts stay `False`, and `num_experts` is `0`. `mla` is report-only: no module in `python/aisim/src` reads it | `test_gemma4_hardware_facts_follow_the_expert_configuration` |
| `compiler.py::_afd_role` → `AFDTopology` (replay), `sweeper/afd_parallel.py::validate_afd_model` (sweeper and replay preflight) and `sweeper/search_space.py` → `enumerate_afd_topologies` | unchanged: a dense checkpoint resolves `num_experts=0` (or `None` from its own metadata in the preflight), and `AFDTopology`/`resolve_afd_parallelism` normalize that to zero experts (`afd_parallel.py:199`), so both entry points raise the same `NotImplementedError` whether `is_moe` is `True` (before this branch) or `False` (after). AFD stays routed-MoE only and the forwarded `is_moe` cannot reach a topology | `test_model_preflight_rejects_dense_gemma4_afd`, `test_search_space_afd_enumeration_rejects_a_dense_gemma4_shape` |
| `sdk/task_v2.py::Task._is_moe` → `attention_dp_size` in `run_single_agg` / `run_single_disagg` | a requested `dp` never reaches the attention axis (`attention_dp_size=1`); routed keeps `dp>1` on both roles | `test_run_single_agg_attention_dp_follows_the_gemma4_classification`, `test_run_single_disagg_attention_dp_follows_the_gemma4_classification` |
| `legacy_cli/api.py::_resolve_moe_parallelism` | MoE widths pass through untouched instead of being resolved | `test_dense_gemma4_moe_parallelism_is_passed_through_untouched` |
| `legacy_cli/api.py` static and disagg `check_is_moe` gates | neither role calls `resolve_model_config_moe_comm`; routed static and disagg still resolve every required phase | `test_dense_gemma4_static_estimate_skips_moe_comm_resolution`, `test_dense_gemma4_disagg_estimate_skips_moe_comm_resolution`, `test_routed_gemma4_static_estimate_still_resolves_moe_comm`, `test_disagg_resolves_each_role_moe_comm_before_session_run` |
| `sdk/moe_comm_resolver.py::resolve_model_config_moe_comm` | returns `None` before any database access | `test_dense_gemma4_never_resolves_moe_communication` |
| `sdk/memory/kv_cache.py` preflight | classification and the dense `moe_ep_size>1` rule run before the perf-DB lookup, so neither corrupt metadata nor unsupported expert parallelism can reach the naive fallback | `test_estimate_kv_cache_rejects_corrupt_gemma4_metadata_before_the_database`, `test_estimate_kv_cache_rejects_dense_gemma4_moe_ep_before_the_database` |
| `sdk/models/blocks/moe.py::MoEBlockShape.from_model_info` | reached only behind `_is_moe` or the resolver's early return, and its exception is tolerated | covered by the `task_v2` and resolver tests above |

The `gemma4.py` dense guard now raises `InvalidEngineConfigurationError` instead
of asserting, so `python -O` cannot disable it and the Rust bridge treats an
explicit dense `moe_ep_size>1` as non-fallback-safe. The diagnostic is built by
the shared `dense_gemma4_moe_ep_error` helper, which the KV-cache preflight also
uses before it resolves the perf database. The support-matrix classifier matches
it by the same anchored diagnostic
(`tools/support_matrix/fpe_support_matrix.py`).

The `estimate_kv_cache` re-raise is deliberately request-wide rather than
Gemma-specific. It sits in the generic native-build `except` and re-raises every
`InvalidEngineConfigurationError`, because pricing an invalid request naively
would return a capacity for a configuration the native path just rejected.
Missing performance data still takes the documented fallback. The following
before/after was author-reported at `a584153b9` on a non-Gemma MoE model
(`deepseek-ai/DeepSeek-V3`,
`h200_sxm`/`vllm`, `tp_size=3`, `moe_tp_size=1`, `moe_ep_size=2`, 800 GiB
override, `allow_naive_fallback=True`): `origin/main` `0809faae9` returns
`source="naive_fallback"` with `total_kv_size_tokens=1840487`; this branch
raises `InvalidEngineConfigurationError: Parallelism width mismatch ...`.
Pinned by
`test_estimate_kv_cache_does_not_naive_fallback_on_a_non_gemma_configuration_error`.

## Regression tests added

| Test | Contract |
| --- | --- |
| `test_dense_gemma4_producer_configs_are_expert_parallel_free` | Generator enumeration: non-empty prefill/decode producer candidates, every candidate `moe_tp=moe_ep=1`, `is_moe=False`, wideEP never enabled |
| `test_routed_gemma4_producer_configs_keep_expert_parallel_shapes` | Generator enumeration keeps the MoE branch, the wideEP auto-enable, and `moe_ep>1` candidates for the routed checkpoint |
| `test_generator_model_facts_follow_the_classification` | `ModelFacts.is_moe` (generator rule-engine input) is `False` dense / `True` routed |
| `test_dense_gemma4_never_resolves_moe_communication` | `resolve_model_config_moe_comm` returns `None` for dense Gemma 4 before it touches the database |
| `test_dense_gemma4_public_recommendation_is_expert_parallel_free` | Final consumer: at least one feasible candidate, non-empty selection, every candidate `moe_tp=1`/`moe_ep=1`, no dense-rejection reason |
| `test_dense_gemma4_rejects_moe_controls_before_database_or_capacity` | `compile_engine`, `KVCacheEstimator.from_request`, and `estimate_num_gpu_blocks` reject `moe_backend`/`enable_eplb`/`wideep_num_slots`/`moe_kernel_source` before database or capacity fallback |
| `test_routed_gemma4_still_accepts_the_same_moe_controls` | The same four controls stay valid for the routed checkpoint |
| `test_estimate_kv_cache_never_falls_back_after_corrupt_checkpoint_metadata` | `allow_naive_fallback=True` cannot turn corrupt expert metadata into a naive capacity |
| `test_estimate_kv_cache_rejects_corrupt_gemma4_metadata_before_the_database` | Classification precedes the perf-DB lookup: corrupt metadata raises even when the database is unavailable and the fallback is allowed |
| `test_estimate_kv_cache_keeps_the_naive_fallback_for_a_valid_dense_gemma4_checkpoint` | A well-formed dense checkpoint with a missing database still takes the documented naive fallback |
| `test_estimate_kv_cache_rejects_dense_gemma4_moe_ep_before_the_database` | A dense checkpoint with `moe_ep_size=2` and `allow_naive_fallback=True` is rejected before the perf-DB lookup and never priced by the naive estimator |
| `test_estimate_kv_cache_does_not_naive_fallback_on_a_non_gemma_configuration_error` | Outside Gemma 4: a `deepseek-ai/DeepSeek-V3` width mismatch with `allow_naive_fallback=True` raises instead of returning a `source="naive_fallback"` capacity |
| `test_estimate_kv_cache_infers_an_omitted_moe_dimension` | `tp_size=4` with `moe_tp_size=2` and no `moe_ep_size` is resolved by the config contract and estimated natively, instead of failing the width check because the estimator filled `1` |
| `test_estimate_kv_cache_rejects_an_ambiguous_omitted_moe_pair` | An omitted `moe_tp_size`/`moe_ep_size` pair at `tp_size=4` raises the config contract's error before the perf-DB lookup and before the naive fallback, neither of which may price a layout the engine refuses |
| `test_estimate_kv_cache_resolves_an_omitted_moe_pair_at_attention_width_one` | An omitted pair at `tp_size=1` resolves to `1x1` and prices the same as an explicit pair, on both the native and naive paths |
| `test_both_missing_moe_parallelism_resolves_at_attention_width_one` and `test_routed_estimate_resolves_an_omitted_pair_only_at_attention_width_one` | `ModelConfig` and the CLI estimate path resolve the omitted pair to `1x1` at attention width one and still raise at a wider width |
| `test_replay_worker_metadata_and_the_estimator_agree_on_an_unsharded_route` and `test_sweeper_metadata_and_the_estimator_agree_on_an_unsharded_route` | The Replay and sweeper producers emit `None`/`None` for an unsharded route, and that exact metadata estimates natively rather than raising |
| `test_from_request_rejects_an_omitted_moe_pair` | `KVCacheEstimator.from_request` applies the same rejection for callers that bypass `estimate_kv_cache` |
| `test_estimate_kv_cache_accepts_an_omitted_moe_pair_for_a_dense_checkpoint` | A multi-GPU dense Gemma 4 request with the pair omitted still estimates natively, because dense checkpoints do not read the MoE dims |
| `test_estimate_kv_cache_keeps_one_for_a_dense_omitted_moe_ep_size` and `test_estimate_kv_cache_naive_fallback_keeps_one_for_a_dense_omitted_moe_ep_size` | A dense request at `tp_size=4, moe_tp_size=2` keeps `moe_ep_size=1` on both paths, matching the explicit layout instead of inferring `2` and failing the dense guard |
| `test_estimate_kv_cache_naive_fallback_infers_a_single_omitted_moe_dimension` | The same fallback infers `moe_ep_size=2` from `tp_size=4, moe_tp_size=2` and matches the explicit `2x2` capacity (1,867,790 versus 5,782,474 tokens before the fix) |
| `test_estimate_kv_cache_rejects_a_moe_width_mismatch_before_the_database` | An invalid routed layout is rejected before both the perf-DB lookup and the naive fallback, neither of which may price it |
| `test_dense_gemma4_static_estimate_skips_moe_comm_resolution` | Static CLI gate: no `resolve_model_config_moe_comm` call for dense Gemma 4 |
| `test_dense_gemma4_disagg_estimate_skips_moe_comm_resolution` | Disagg CLI gate: neither role resolves MoE communication for dense Gemma 4 |
| `test_routed_gemma4_static_estimate_still_resolves_moe_comm` | Routed Gemma 4 keeps the static-path resolution for both required phases |
| `test_dense_gemma4_moe_parallelism_is_passed_through_untouched` | `_resolve_moe_parallelism` leaves dense MoE widths untouched and still resolves routed ones |
| `test_worker_moe_widths_are_required_together_without_inference` in `tests/unit/sdk/config_adapter/test_schema.py` | The configuration-adapter schema is the strict layer: a one-sided pair is rejected with its own message and is never inferred from the attention width |
| `test_packaged_json_schema_rejects_a_one_sided_moe_pair` / `test_packaged_json_schema_accepts_an_absent_or_null_moe_pair` | The published `estimate-request-v1.schema.json` itself rejects a one-sided pair (integer/null mixes included) and accepts two integer or two absent/null widths |
| `test_gemma4_hardware_facts_follow_the_expert_configuration` in `tests/unit/test_model_hw_gemma4_facts.py` | Real `resolve_model_hardware` on the bundled `gb300` spec: dense 31B is `is_moe=False, mla=False, enable_wideep=False, num_experts=0`; routed 26B-A4B is `True, True, False, 128` |
| `test_model_preflight_rejects_dense_gemma4_afd` and `test_search_space_afd_enumeration_rejects_a_dense_gemma4_shape` in `tests/unit/sdk/test_afd_composition.py` | The AFD preflight and the search-space enumerator both raise `NotImplementedError("Dense AFD is not implemented...")` for a dense checkpoint; the enumerator is parametrized over `is_moe` `False`/`True` to show the pre-branch classification produced the same rejection |
| `test_dense_variant_rejects_moe_ep_gt_1` | The dense guard raises `InvalidEngineConfigurationError` (not `AssertionError`) for an explicit `moe_ep_size>1`, so `python -O` cannot disable it and the Rust bridge keeps the rejection non-fallback-safe |
| `test_run_single_agg_attention_dp_follows_the_gemma4_classification` | Agg `run_single_agg` forces `attention_dp_size=1` for dense and preserves `dp` for routed |
| `test_run_single_disagg_attention_dp_follows_the_gemma4_classification` | Both disagg roles apply the same dense/routed attention-DP rule |
| `test_gemma4_rejects_inconsistent_expert_config` / `test_gemma4_moe_detection_follows_expert_config` in `tests/unit/sdk/models/test_model_config.py` | `(128, 0)`, `(0, 8)`, `(None, 8)`, `(128, None)`, `(128, 129)`, `(128, -8)` and `(-128, 8)` raise `InvalidEngineConfigurationError`; `(None, 0)`, `(0, 0)`, and `(128, 8)` classify as dense/dense/routed |
| Non-integer cases in `test_gemma4_rejects_inconsistent_expert_config` | Boolean pairs `(True, 1)`, `(128, True)`, `(False, 0)`, `(None, False)`; fractional pairs `(128.5, 8)`, `(128, 8.5)`; integer-valued floats `(128.0, 8)`, `(128, 8.0)`, `(0.0, 0)`, `(None, 0.0)`; and strings `("128", 8)`, `(128, "8")` all raise `InvalidEngineConfigurationError` at `8f3a62e0` |
| `test_malformed_local_gemma4_expert_types_cannot_fall_back` in `tests/unit/sdk/test_memory_estimation.py` | Boolean `True`/`False`, fractional `128.5`/`8.5`, integer-valued floats `128.0`/`8.0`/`0.0`, and strings `"128"`/`"8"` are tested for both fields through the real local-config parser, `estimate_kv_cache(allow_naive_fallback=True)` and `best_available(auto, allow)`, on both `gb300` and an unavailable system (48 cases at `8f3a62e0`) |
| `test_no_current_cli_matrix_row_records_the_dense_gemma4_rejection` | Generated-artifact guard: no CLI support-matrix row the generator still enumerates records the dense rejection for a checkpoint the classifier calls dense |
| `test_the_current_cli_matrix_still_covers_a_dense_gemma4_checkpoint` | The same guard cannot pass vacuously: a currently enumerated dense Gemma 4 row must exist |
| `test_dense_gemma4_coverage_check_ignores_other_dense_families` | Dropping every Gemma 4 row fails the coverage assertion even though other dense families remain in the matrix |
| `test_fpe_generator_plans_no_expert_parallelism_for_a_dense_gemma4` | Op-level FPE generator guard: for every enumerated dense Gemma 4 combination, no topology offers `moe_ep_size>1` and no probe plan records the dense diagnostic |
| `test_fpe_dense_gemma4_check_flags_a_planned_expert_parallel_topology` / `test_fpe_dense_gemma4_check_flags_a_recorded_dense_rejection` | The same guard's negative controls: a synthetic `moe_ep=2` plan and a synthetic dense rejection are both reported, so it cannot pass by observing nothing |
| `dense_gemma4_expert_parallelism_is_not_fallback_safe` (Rust) | The bridge's `InvalidEngineConfig` mapping is not fallback-safe, so `best_available` surfaces the dense rejection instead of using the regression estimator |

## Support-matrix artifacts

The bundled support matrices recorded the pre-fix rejection
(`dense Gemma 4 variants require moe_ep_size=1`) for
`nvidia/Gemma-4-31B-IT-NVFP4`. The CLI matrix is reproducible on any host, so
the affected rows were regenerated in this branch; the op-level FPE matrix is a
campaign artifact and is left as an explicit blocking follow-up.

### CLI matrix: regenerated here

Twelve rows moved from `FAIL` (a `sweep_agg` / `_get_disagg_worker_candidates`
traceback ending in the dense rejection) to `HYBRID_PASS`:

| File | Rows |
| --- | ---: |
| `systems/support_matrix/b200_sxm.csv` | 2 |
| `systems/support_matrix/b300_sxm.csv` | 2 |
| `systems/support_matrix/gb200.csv` | 2 |
| `systems/support_matrix/gb300.csv` | 2 |
| `systems/support_matrix/rtx_pro_6000_server.csv` | 4 |

They were produced with the repository's own generator, one invocation per
`(system, backend, version)`, and only the previously failing rows were
replaced with the generated rows:

```bash
python python/aisim/tools/support_matrix/generate_support_matrix.py \
  --model nvidia/Gemma-4-31B-IT-NVFP4 --system gb300 \
  --backend trtllm --backend-version 1.3.0rc20 --output <tmp-dir>
```

Each run reports 2/2 `Hybrid estimable` (`HYBRID_PASS`, source
`hybrid:xshape`): SILICON is still missing perf data for that backend version,
so the documented hybrid retry answers, and the dense rejection is gone.

Ten `FAIL` rows remain, all for `trtllm 1.3.0rc23` on the same five systems.
That backend version is retired: `SupportMatrix().generate_combinations()` now
enumerates `1.3.0rc20` and `1.3.0rc29` for `trtllm`, so the generator cannot
produce those rows. They are historical records in a cumulative matrix, not a
statement about the current classifier.

### Op-level FPE matrix: blocking follow-up

103 `FAIL` rows across ten `systems/fpe_support_matrix/*.csv` files still carry
the dense rejection text (counts are per file): `a100_sxm` 7, `b200_sxm` 9,
`b300_sxm` 8, `b60` 2, `gb200` 10, `gb300` 9, `h100_sxm` 16, `h200_sxm` 17,
`l40s` 13, `rtx_pro_6000_server` 12.

These rows are **stale and must not be read as current support**, but they
cannot be refreshed from a single row, system, or PR:
`build_fpe_support_matrix.py` rejects shards whose `source_sha` or workload
identity differ, so the split CSVs come from one campaign that probes every
model on every system with a single source identity
([`docs/ci/accuracy.md`](../../docs/ci/accuracy.md#fpe-support-qualification)).
A per-model shard would also change the per-shard probe and topology counts that
sibling rows in the same file carry, so patching the affected rows alone would
produce an internally inconsistent artifact.

Three of the 103 rows are still enumerated by the current matrix
(`a100_sxm` with `sglang` 0.5.10, `trtllm` 1.0.0 and `vllm` 0.14.0). The other
100 belong to combinations the generator no longer offers. Both kinds carry the
same campaign `SourceSHA`, so both need the same re-run; only the three
enumerated rows are covered by a guard that can be evaluated without a new
campaign.

Blocking follow-up: rerun the FPE campaign on the fixed sources, rebuild the
split CSVs, and confirm no Gemma 4 row keeps the dense rejection. Rows that
still fail for a real reason (`PERF_DATA_MISSING`, `SDK_UNREPRESENTABLE`,
`BUILD_FAILED`) stay failed with their own cause.

### Remaining artifact decision (2026-11-18)

Inspection at `8f3a62e0` confirms all 103 FPE rows and ten retired-version
CLI rows above still record `FAIL`. Neither set was regenerated by the local
verification above. The same counts and byte-identical rows were re-checked at
`0faa4f402` (and earlier at `86dcd4796`) against `main` `29104f537`, at
`396756274`, `d65e5b396` and `f9d44bcdc` against `1e321d584`, and at
`b761646c0` against `19d8a245a`: 103 dense-rejection FPE rows on both trees,
and the ten dense `FAIL` rows plus six `HW_INCOMPATIBLE` rows for
`trtllm 1.3.0rc23` on both trees, so this branch neither adds nor clears any of
them. There are 212 failed `trtllm 1.3.0rc23` rows across all models,
including ten for the routed Gemma 4 checkpoint too.
`VALID_STATUSES` in `tools/support_matrix/support_matrix.py`
has no retired/non-current status, and `scripts/pages/prepare_fpe_pages.py`
rejects unknown FPE statuses. Introducing one changes the artifact/consumer
contract, so it is a separate, consistent lifecycle change rather than a
Gemma-only status.

That work is tracked as
[issue #1006](https://github.com/ai-dynamo/aisim/issues/1006): settle the
retirement contract (including the other retired-version rows), run a complete
same-source FPE campaign, and extend the FPE guard to the regenerated or
explicitly non-current rows. A row-level guard over these unchanged artifacts
would fail today on `main` too, and an allowlist or skipped assertion would hide
the remaining requirement, so this branch guards the generator's current output
instead (guard 4 below) and leaves the row-level assertion to the re-run. This
PR therefore documents the disagreement instead of claiming the matrices are
current.

### Guard

Four checks keep the classification and the rejection from regressing.

1. `tests/unit/support_matrix/test_support_matrix_dense_gemma4.py` fails when a
   currently enumerated row records the dense rejection for a checkpoint the
   classifier calls dense, and also fails if the dense checkpoint drops out of
   the current enumeration entirely (so the first check cannot pass vacuously).
   The ten retired-version rows above fall outside
   `SupportMatrix().generate_combinations()`, so this guard stays on the
   generator's current output and does not widen to those historical rows.

2. `tests/unit/support_matrix/test_fpe_support_matrix_dense_gemma4.py` is the
   op-level counterpart at the generator boundary. For every combination the
   FPE matrix still enumerates for the dense checkpoint it asserts that
   `check_is_moe` is `False`, that the generator offers at least one topology,
   that no enumerated choice has `moe_ep_size > 1`, and that no probe plan
   carries an expert-parallel topology or records the dense diagnostic. Two
   negative cases feed it a synthetic `moe_ep_size=2` plan and a synthetic
   dense rejection so the check cannot pass by inspecting nothing. It runs in
   about 2.4s and needs no database beyond the bundled systems data.

3. `dense_gemma4_expert_parallelism_is_not_fallback_safe` in
   `crates/core/src/perfmodel/fpm/model.rs` pins that `best_available` does not
   treat the dense rejection as fallback-safe. It builds the `AicError`
   directly, so it covers the predicate but never crosses the Python boundary.

4. `crates/core/tests/perfmodel/dense_gemma4_bridge.rs` (integration test
   `perfmodel_dense_gemma4_bridge`) drives the rejection through the embedded
   interpreter, where `py.rs` maps the SDK's
   `InvalidEngineConfigurationError` to `AicError::InvalidEngineConfig`:
   - `dense_gemma4_rejection_survives_the_bridge_with_fallback_allowed` sets
     `ForwardPassFallbackPolicy::Allow` with `moe_ep_size=2` and requires
     `best_available` to return `AicError::InvalidEngineConfig` carrying both
     `compile_engine:` and the dense diagnostic. That pins the real mapping, not
     a Rust-side construction, and shows the policy does not degrade to the
     regression estimator.
   - `dense_gemma4_capacity_rejects_instead_of_estimating_naively` calls
     `estimate_kv_cache` with `allow_naive_fallback: true` and a capacity
     override, and requires the dense diagnostic instead of a naive estimate
     built from the same checkpoint metadata.
   - `dense_gemma4_num_gpu_blocks_rejects_instead_of_returning_a_count` calls
     `aisim_core.sdk.memory.estimate_num_gpu_blocks` with the same request. That
     is the Python entry point behind `python.rs::estimate_aic_num_gpu_blocks`,
     which `materialize_aic_capacity` installs as the replay path's capacity
     estimator from `resolve_role_timing`; it must raise the dense diagnostic
     instead of returning a scheduler block count.
   - `routed_gemma4_is_not_rejected_by_the_dense_guard` is the control: the
     routed checkpoint keeps `moe_ep_size=2` and must never produce the dense
     diagnostic.
   - `routed_gemma4_omitted_moe_pair_maps_to_bad_config` is the omitted-pair
     contract on the same bridge: a routed request at `tp_size=4` with both
     serde-defaulted widths unset must return
     `KvCacheEstimateError::BadConfig { field: "engine" }`, not the
     fallback-eligible `Unsupported`, with the Python contract diagnostic
     verbatim in `reason`.

   Each test prints a visible `SKIP` and returns when the SDK is not
   importable, and hard-fails instead when `AIC_REQUIRE_DENSE_GEMMA4_BRIDGE=1`
   is set, so a bare `cargo test` cannot read as coverage. The
   `rust-feature-modes` job is configured to set that variable in its embedded
   test step, so an SDK import failure would fail that step when the job is
   admitted and executed. This is a workflow contract, not hosted test evidence.
   A local enforced run
   needs the maturin-built extension, the SDK sources on `PYTHONPATH`, and
   `PYO3_PYTHON` pointing at the same interpreter the extension was built for;
   the module header records the exact command.

   The capacity case asserts both the variant and the diagnostic:
   `dense_gemma4_capacity_rejects_instead_of_estimating_naively` requires
   `KvCacheEstimateError::BadConfig { field: "engine" }` and the dense message,
   because `memory.rs::estimate_kv_cache` maps the SDK's
   `InvalidEngineConfigurationError` to `BadConfig` and every other Python
   failure to `Unsupported`
   (`python.rs::estimate_aic_num_gpu_blocks` still wraps the `PyErr` in
   `anyhow`, so that entry point keeps its own message-level check).
   `unsupported_capacity_keeps_the_fallback_eligible_variant` is the control
   that pins the `Unsupported` side, and
   `dense_gemma4_expert_parallelism_is_not_fallback_safe` pins the separate
   `AicError::InvalidEngineConfig` mapping that `best_available` reads.

## Limitations

- Only `gb300`/`vllm` `0.30.0` and the two bundled checkpoints above were
  exercised. Shape availability on other databases is not claimed.
- Generator producer numbers use fixed stubs for the system config, model weight
  and DGD rendering. They pin the branch taken and the shape sets, not absolute
  candidate counts for a real cluster.
- Recommendation scores come from constant offline metrics. This document makes
  no accuracy claim, and it does not compare against a GPU serving run.
- Historical local measurements used a release native extension built with
  `cargo build -p aisim-core --release --features extension-module`. The
  2026-11-18 verification uses the CI release wheel configuration, including
  `jemalloc`; it does not measure serving performance.
