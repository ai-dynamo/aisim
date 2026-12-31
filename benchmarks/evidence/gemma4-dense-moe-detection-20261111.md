<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Dense Gemma 4 MoE classification evidence

This document records the dense/routed classification of the Gemma 4 family,
the MoE-width contract that the capacity paths now enforce, and the checks that
pin both. The branch was rebuilt on `origin/main` `9727d8045` on 2026-12-15 and
later merged `origin/main` `ce058468d`. The "this branch" column and the
before/after capacity figures below were measured at the `9727d8045` rebuild on
macOS arm64 (Python 3.13.18); the classification and width rules they exercise
are unchanged by the merge. The suite results were re-measured at the merged
head. The baseline column was measured the same day in a detached worktree at
`9727d8045`, not by monkeypatching the classifier. No GPU was used, and no
performance data was collected, re-collected or re-fitted.

## Scope

Two behaviors are covered:

1. **Classification.** `GEMMA4MIX` contains both routed-MoE checkpoints
   (`gemma-4-26B-A4B`, `num_experts=128`, `top_k_experts=8`) and dense ones
   (`gemma-4-31B`, `E2B`, `E4B`; no routed experts). The family name used to
   select MoE for every member, so the sweeper offered `moe_ep_size>1` shapes
   that the dense model rejects, and KV-cache feasibility aborted for every
   multi-GPU budget instead of yielding pure-TP candidates.
2. **Width contract.** A routed topology must name at least one expert width
   when the attention width `tp * attention_dp * cp_size` is greater than one.
   A pair omitted at width one is necessarily `1x1` and resolves, because the
   canonical unsharded identity records it as unset.

This evidence does not measure serving accuracy, latency or throughput. The
recommendation and producer probes use doubles for runner and performance-model
metrics, so candidate scores are placeholders; only the selected shape set and
the feasible/infeasible status are meaningful.

## The rule

`aisim_core.sdk.models.check_is_moe` classifies `GEMMA4MIX` from the parsed
`num_experts`/`topk` pair:

| Parsed pair | Result |
| --- | --- |
| both absent (`None`, `None`), both `0` (`0`, `0`), or one absent and the other `0` (`None`, `0` / `0`, `None`) | dense |
| both positive, `1 <= topk <= num_experts` | routed |
| any non-integer value (booleans, `0.0`, `""`, `[]` included), a negative integer, exactly one of the pair positive, or `topk > num_experts` | `InvalidEngineConfigurationError` ("inconsistent expert metadata") |

The typed error is deliberate: `check_is_moe` is also the pre-database gate the
KV estimator uses, and `InvalidEngineConfigurationError` is terminal for the
naive fallback (`estimate_kv_cache` re-raises it instead of pricing the request
naively). A corrupt declaration therefore cannot become a plausible-looking
capacity number.

Dense checkpoints never read the expert widths. `ModelConfig` keeps the
caller's explicit value and `1` for an omitted one, and `Gemma4MixModel` raises
the shared `dense_gemma4_moe_ep_error` diagnostic for `moe_ep_size>1` instead of
asserting, so `python -O` cannot disable the check and the Rust bridge can map
it to a terminal `KvCacheEstimateError::BadConfig`.

The parse guard also rejects a checkpoint that enables the routed block but
carries no expert routing, because normalizing that to zero experts would price
away the routed work the checkpoint declares. The gate follows the serving
version, as recorded next.

A declared but falsy expert count is corrupt, not absent: `num_local_experts:
false`, `0.0`, `""` or `[]` raises the inconsistent-metadata diagnostic instead
of falling through the alias chain to the default zero and pricing as dense. An
integer zero keeps its meaning as the valid dense declaration, and every count
alias (`num_local_experts`, `n_routed_experts`, `moe_num_experts`,
`num_experts`) carries the same contract.

## Serving-version evidence

vLLM selects the Gemma 4 routed block differently before and after 0.32:

| vLLM tag | File and lines | Routed-block predicate |
| --- | --- | --- |
| `v0.31.0rc1` | `vllm/model_executor/models/gemma4.py:631-633` | `getattr(config, "enable_moe_block", False) or getattr(config, "use_second_mlp_block", False)` |
| `v0.31.0` | `vllm/model_executor/models/gemma4.py:631-632` | same alias |
| `v0.32.0` | `vllm/model_executor/models/gemma4.py:630` | `getattr(config, "num_experts", None) is not None` |

`_check_gemma4_layer_attributes` already models that release split when it
decides which per-layer overrides read the routed block, for releases below
`0.32.0rc0`. The corrupt-metadata guard now applies the same alias, so a
checkpoint that enables the block through `use_second_mlp_block` and omits its
routing raises instead of normalizing to dense. A checkpoint without the alias
keeps the previous diagnostic.

The guard reads both flags by truthiness, the same way
`_check_gemma4_layer_attributes` and vLLM do. A converted checkpoint that stores
`1` or `"true"` instead of a JSON Boolean still selects the routed block there,
so a Boolean identity test would have priced it as dense; it now reaches the
guard and either raises or classifies routed.

The official `google/` and `nvidia/` Gemma 4 configs inspected for this branch
do not ship `use_second_mlp_block`; the alias affects legacy and converted
checkpoints that do.

## Inputs and provenance

AISim distributes no model configuration. The repository's tests read the
checkpoint's own `config.json`, restored from the reviewed copies in Full CI
(`scripts/ci/private_test_configs.py`) or from the Hugging Face cache, and a
checkpoint that is absent skips the test with the missing file named. The two
configurations this evidence names declare:

| Checkpoint | `text_config.enable_moe_block` | `text_config.num_experts` | `text_config.top_k_experts` | Classification |
| --- | --- | --- | --- | --- |
| `nvidia/Gemma-4-31B-IT-NVFP4` | `false` | absent | absent | dense |
| `nvidia/Gemma-4-26B-A4B-NVFP4` | `true` | `128` | `8` | routed |

Both declare `architectures=["Gemma4ForConditionalGeneration"]` and
`model_type="gemma4"`, so the architecture alone cannot separate dense from
routed; the expert declaration does.

## Shape enumeration

`gb300`, `vllm`, `deployment_mode="agg"`, `max_seq_len=2176`, called as

```python
from aisim.sweeper import model_hw

model_hw.parallel_configs_for(
    "nvidia/Gemma-4-31B-IT-NVFP4",
    "gb300",
    gpu_budget=budget,
    deployment_mode="agg",
    backend="vllm",
    max_seq_len=2048 + 128,
)
```

Dense `nvidia/Gemma-4-31B-IT-NVFP4`:

| GPU budget | `origin/main` `9727d8045` | This branch |
| ---: | --- | --- |
| 1 | 1 shape: `tp=1, dp=1, moe=1x1` | 1 shape: `tp=1, dp=1, moe=1x1` |
| 2 | `ValueError: ... dense Gemma 4 variants require moe_ep_size=1, got 2` | 3 shapes: `tp=1/2` with `dp=1`, `moe=1x1` |
| 4 | same `ValueError` | 7 shapes: `tp=1/2/4` with `dp=1`, `moe=1x1` |
| 8 | same `ValueError` | 15 shapes: `tp=1/2/4/8` with `dp=1`, `moe=1x1` |

The branch shapes are pure TP/DP/replica combinations; no expert-parallel
dimension is offered for the dense checkpoint. At 8 GPUs they are exactly
`tp=1,2,4,8` with `dp=1`, each with the replica counts that fill the budget, and
`moe_tp=moe_ep=1` on every one.

Routed control `nvidia/Gemma-4-26B-A4B-NVFP4` is unchanged by the fix; the two
trees return identical `(tp, dp, pp, moe_tp, moe_ep, replicas)` sets:

| GPU budget | `origin/main` | This branch |
| ---: | ---: | ---: |
| 1 | 1 shape | 1 shape (identical set) |
| 2 | 6 shapes | 6 shapes (identical set) |
| 4 | 16 shapes | 16 shapes (identical set) |
| 8 | 36 shapes | 36 shapes (identical set) |

At 4 GPUs that set still contains expert-parallel layouts (`tp=2, moe=2x1`,
`tp=2, moe=1x2`, `tp=1, moe=1x4`, `tp=1, moe=4x1`, and the DP variants), so the
fix narrows only the dense checkpoint.

## Public recommendation path

`run_recommendation(..., stack="engine")` with offline doubles,
`max_candidate_gpus=8`, `max_trials=8`, `parallelism=1`, `concurrency=1`,
2048 input / 128 output tokens, `gb300`/`vllm`/aggregated.
`test_dense_gemma4_public_recommendation_is_expert_parallel_free` drives the
path in `python/aisim/tests/unit/test_modern_recommend_context.py` and requires
at least one feasible candidate, a non-empty selection, `moe_tp=moe_ep=1` on
every evaluated and selected candidate, at least one *feasible* candidate above
`tp=1`, and no dense-rejection reason. The last assertion keeps the test from
passing if the multi-GPU shapes silently disappear and only the single-GPU shape
survives.

Before the fix the same path failed in the enumeration probe above, so the
recommendation aborted instead of producing candidates; that is the baseline
behavior measured in the table, and the test's assertion on the reason text
exists to catch a reintroduced rejection.

## Producer path

`enumerate_profiling_configs()` is the other consumer of `check_is_moe()`: the
result decides the wideEP gate, the multi-node memory floor and
`build_disagg_parallel_lists(is_moe=...)`. The probe replaces the system
config, weight, hardware-support and DGD-rendering lookups with fixed stubs and
is pinned as a test rather than a table:

- `test_dense_gemma4_producer_configs_are_expert_parallel_free` requires
  non-empty prefill and decode candidates, `moe_tp=moe_ep=1` on every
  candidate, `is_moe=False`, and wideEP never enabled.
- `test_routed_gemma4_producer_configs_keep_expert_parallel_shapes` is the
  control: the MoE branch, the wideEP auto-enable and `moe_ep>1` candidates
  remain for the routed checkpoint.
- `test_generator_model_facts_follow_the_classification` pins the rule-engine
  input (`ModelFacts.is_moe`).

Comment counts from the stubs are deliberately not quoted: they pin the branch
taken and the shape sets, not candidate counts for a real cluster.

## Consumers of the classification

Each row is pinned by a test rather than argued from reachability:

| Consumer | Dense Gemma 4 behavior | Test |
| --- | --- | --- |
| `aisim/generator/enumerate.py::enumerate_profiling_configs` | wideEP gate and multi-node floor stay off; disagg candidate lists are pure TP/DP | `test_dense_gemma4_producer_configs_are_expert_parallel_free`, `test_routed_gemma4_producer_configs_keep_expert_parallel_shapes` |
| `aisim/generator/request/sweeper.py::_resolve_model_facts` | `ModelFacts.is_moe` is `False`, so the rule engine never selects MoE fields | `test_generator_model_facts_follow_the_classification` |
| `aisim/sweeper/model_hw.py::resolve_model_hardware` → `parallel_configs_for` | the menu shrinks to pure TP/DP shapes; `mla` and `enable_wideep` stay `False` and `num_experts` is `0` | `test_gemma4_hardware_facts_follow_the_expert_configuration` |
| `aisim/recommend.py::run_recommendation` | every evaluated and selected candidate is `moe_tp=moe_ep=1` | `test_dense_gemma4_public_recommendation_is_expert_parallel_free` |
| AFD preflight and search-space enumeration | a dense checkpoint resolves zero experts and both entry points keep raising `NotImplementedError("Dense AFD is not implemented...")`, before and after the classification change | `test_model_preflight_rejects_dense_gemma4_afd`, `test_search_space_afd_enumeration_rejects_a_dense_gemma4_shape` |
| `aisim_core/sdk/models/gemma4.py` construction | `moe_ep_size>1` raises the typed dense diagnostic instead of an assert | `test_dense_variant_rejects_moe_ep_gt_1` |
| `aisim_core/sdk/memory/kv_cache.py` preflight | classification and the dense `moe_ep_size>1` rule run before the perf-DB lookup, and again on the fallback path | `test_estimate_kv_cache_rejects_corrupt_gemma4_metadata_before_the_database`, `test_estimate_kv_cache_rejects_dense_gemma4_moe_ep_before_the_database`, `test_estimate_kv_cache_rechecks_the_dense_gemma4_rule_on_the_fallback_path`, `test_estimate_kv_cache_rejects_dense_gemma4_ep_against_the_priced_geometry` |
| `aisim/sweeper/kv_estimate.py::feasible_shape_tokens` | the typed configuration error keeps its type instead of being wrapped as a generic `ValueError`, so the enumeration aborts with the configuration diagnostic rather than a generic build message | `test_feasible_shape_tokens_classifies_native_build_errors` |
| `tools/support_matrix/fpe_support_matrix.py::classify_failure` | the dense rejection is matched as the typed `ValueError` subclass it now is | `test_fpe_generator_plans_no_expert_parallelism_for_a_dense_gemma4` and its negative controls |

## MoE width contract

`ModelConfig.resolve_moe_parallelism`, `_resolve_moe_dimensions` in the KV
estimator, and the native build agree on one layout:

- both widths given: validated as positive integers, and
  `tp * attention_dp * cp_size` must equal `moe_tp * moe_ep`;
- one width omitted: inferred from the attention width;
- both omitted at attention width one: resolved to `1x1`;
- both omitted above width one: `InvalidEngineConfigurationError`.

That inference belongs to the SDK KV estimator. The canonical performance-model
configuration (`ForwardPassPerfModelConfig`) is stricter: it accepts both widths
or neither, rejects a single width ("moe_tp_size and moe_ep_size must be
configured together"), and requires the product to equal the attention width.
`docs/perf-model/configuration.md` now states that split instead of attaching
the inference rule to the canonical example.

Dense checkpoints never use the widths, so they keep the caller's explicit value
and `1` for an omitted one, matching direct construction. This branch also fixes
the naive fallback, which used to shard expert weights by the raw
`int(width or 1)` pair while the native build inferred the omitted dimension:
at `tp_size=4, moe_tp_size=2` the fallback priced `2x1` and the native build
`2x2`, so the same request returned two capacities. Both paths now call
`_resolve_moe_dimensions`.

`estimate_kv_cache` re-raises every `InvalidEngineConfigurationError` rather
than pricing the request with the naive estimator. The rule is request-wide,
not Gemma-specific. Observed before/after at this base on a non-Gemma routed
model (`deepseek-ai/DeepSeek-V3`, `h200_sxm`/`vllm`, 800 GiB capacity override,
`allow_naive_fallback=True`, `tp_size=4`, `moe_tp_size=2`, `moe_ep_size`
omitted): `origin/main` returns `source="naive_fallback"` with
`total_kv_size_tokens=2891237`, the raw `2x1` shard, while the native build of
the same request (and this branch's fallback) prices `16711648` as `2x2`. With
both widths omitted at `tp_size=4`, `origin/main` prices the invalid layout into
a "no KV budget" `ValueError`; this branch raises the contract diagnostic. An
explicit mismatch such as `tp_size=3, moe_tp_size=1, moe_ep_size=2` reaches the
naive estimator on `origin/main`, where an unrelated attention check raises
`ValueError: num_attention_heads 128 must be divisible by tp_size 3`; this
branch raises `InvalidEngineConfigurationError: Parallelism width mismatch`.
Pinned by `test_estimate_kv_cache_does_not_naive_fallback_on_a_non_gemma_configuration_error`
and `test_estimate_kv_cache_naive_fallback_infers_a_single_omitted_moe_dimension`.

On the Rust side, `KvCacheEstimateError::BadConfig` is terminal for external
consumers: `fetch_python_estimate` classifies an
`aisim_core.sdk.errors.InvalidEngineConfigurationError` as `BadConfig` and every
other Python failure keeps the historical `Unsupported` variant, so a caller
that used to read any `Unsupported` as fallback-eligible must treat `BadConfig`
as terminal. No in-tree Rust caller matches on the variant;
`python.rs::estimate_aic_num_gpu_blocks` calls the Python entry point directly
and propagates its error.

## Follow-up fixes on this branch

After the review pass the maintainer added three commits on top of the series.
They keep the rules above and extend the same validation into the raw and
fallback paths:

- `b604c1761` shares the vLLM root-versus-child decoder selection with the
  routed preflight, so a dense wrapper export with an unused routed child
  reaches sizing while a selected routed child still requires explicit widths.
  It also reuses the Gemma 4 routing validation (`_parse_expert_config` →
  `validate_gemma4_expert_metadata`, the extracted parse guard above) before
  flat config geometry drops `topk`, and keeps the dense-EP rejection on the
  parsed identity.
- `f6db526e5` merges `origin/main` `ce058468d` and keeps the width preflight and
  the terminal `InvalidEngineConfigurationError` handling alongside main's
  `sparse_kv_offload` and `spec_state_mode` propagation and its new fallback
  refusals.
- `89fea7295` resolves vLLM backend slots with the config-only version resolver
  before the raw classifier selects a decoder, and reads `moe_num_experts` the
  same way as `num_experts` in raw preflight and naive geometry, so that alias
  cannot bypass the omitted-width rejection at TP2.

A further commit on top of those rejects a declared-but-falsy expert count
instead of letting the alias chain replace it with the dense default, and
refreshes this document's verification rows.

The `origin/main` merge also added `sparse_kv_offload` and `spec_state_mode` to
the performance-model `EngineConfig`. The bridge fixture initializes both, so
the enforced bridge target compiles at the merged head; without them the
`rust-feature-modes` step fails at compile time rather than running the dense
assertions.

These commits carry their own validation in their commit messages (Linux x86_64,
Python 3.12.12, optimized release wheel, no GPU or model weights). The figures
in this document that predate them are re-checked by the suite results below; no
runtime accuracy claim is made for any of them.

## Verification at the reviewed head

The numbers below were measured on this branch's tree, with base `9727d8045`
for the before/after figures and `origin/main` `ce058468d` merged in; the rows
that predate the merge say so. The download-policy finding near
`kv_cache.py:4326` is addressed by `allow_hf_config_download` on
`KVCacheEstimator.from_request`: with downloads disabled the preflight runs only
when the checkpoint config is readable offline (a local directory, a bundled
`model_configs` copy, or the pinned data cache), so it cannot contact Hugging
Face ahead of the database lookup the base path performs first. When it is
skipped the widths stay unresolved, which a dense build ignores and a routed
build still rejects. `test_kv_preflight_respects_offline_checkpoint_policy`
pins that the preflight entry points never run and no transport opens, and
`test_kv_preflight_rejects_dense_gemma4_expert_parallelism_without_downloads`
pins that bundled metadata still rejects dense `moe_ep_size=2`.

The native extension was rebuilt from this tree with `maturin develop`
(`extension-module,jemalloc` features). The interpreter and extension agree on
`ENGINE_SPEC_SCHEMA_VERSION` (33 in this tree and on `origin/main`); an
extension built from another branch with a different value fails unrelated
`perfmodel::py` tests. The Rust suite needs the composed systems root that #857
introduced: `python scripts/ci/compose_systems_root.py` prints it and
`AICONFIGURATOR_SYSTEMS_PATH` must name it. The embedded tests also need a
`PYTHONPATH` that names both this tree's `python/aisim/src` and the venv's
`site-packages`; the interpreter chosen by `PYO3_PYTHON` does not read an
editable install's `.pth`.

| Verification | Result |
| --- | --- |
| Affected pytest selection at the merged head (`tests/unit/generator`, `tests/unit/sdk/models`, `test_utils.py`, `test_memory_estimation.py`, `test_afd_composition.py`, `test_moe_kernel_source_consumers.py`, `tests/unit/support_matrix`, hardware facts, recommendation context) | 2968 passed, 2396 skipped, 0 failed |
| Full SDK unit suite (`python/aisim/tests/unit/sdk`) before the merge | 3777 passed, 3164 skipped, 0 failed |
| CLI plus cross-package suites (`python/aisim/tests/unit/cli`, `python/aisim/tests/cross_package`) at the merged head | 379 passed, 5 skipped, 0 failed |
| Sweeper suite (`tests/sweeper`, repo-root `pytest.ini`) at the merged head | 2157 passed, 358 skipped, 0 failed |
| `cargo test -p aisim-core --features embed-python --lib perfmodel::` before the merge | 1647 passed, 0 failed, 2 ignored |
| `AIC_REQUIRE_DENSE_GEMMA4_BRIDGE=1 cargo test -p aisim-core --features embed-python --test perfmodel_dense_gemma4_bridge` at this head, with the private configurations restored and an empty `AISIM_DATA_CACHE` | 6 passed, 0 failed, no skips |
| The same command with the package `model_configs/` empty and only `aisim data fetch` supplying the two Gemma 4 checkpoints to the data cache (`status: cached`) | 6 passed, 0 failed, no skips; this is the `rust-feature-modes` state |
| `cargo test --workspace --features embed-python,replay-bench --no-run`, the `rust-feature-modes` compile command, at this head | every test target compiles |
| `ruff check --config python/aisim/pyproject.toml python/aisim/src python/aisim/collector tests` | clean |
| `ruff format --check --config python/aisim/pyproject.toml python/aisim/src python/aisim/collector tests` | clean |

The Python rows were measured with the private test configurations restored into
the package's `model_configs/` directory (`scripts/ci/private_test_configs.py`
restores reviewed copies from Actions secrets). A fresh checkout and a wheel
hold no copy, so checkpoint-dependent tests skip there, and the skip names the
missing file.

Those restored copies are what exercise the four
`test_kv_checkpoint_policy_preserves_gemma4_validation` cases; the run caught
their download stub patching `utils._download_hf_config` while the fallback
loader calls the name bound in `kv_cache`, so the stub now patches the module
that calls it, as the neighbouring download-ordering test does.

The affected selection is:

```
VENV=python/aisim/.venv PYTHONPATH=python/aisim/src
$VENV/bin/python -m pytest -c python/aisim/pytest.ini --timeout=3600 -q \
  python/aisim/tests/unit/generator \
  python/aisim/tests/unit/sdk/models \
  python/aisim/tests/unit/sdk/test_utils.py \
  python/aisim/tests/unit/sdk/test_memory_estimation.py \
  python/aisim/tests/unit/sdk/test_afd_composition.py \
  python/aisim/tests/unit/sdk/test_moe_kernel_source_consumers.py \
  python/aisim/tests/unit/support_matrix \
  python/aisim/tests/unit/test_model_hw_gemma4_facts.py \
  python/aisim/tests/unit/test_modern_recommend_context.py
```

The Rust commands, run from the repository root:

```
AIC_REQUIRE_DENSE_GEMMA4_BRIDGE=1 PYO3_PYTHON=python/aisim/.venv/bin/python \
  PYTHONPATH=python/aisim/src:python/aisim/.venv/lib/python3.13/site-packages \
  AICONFIGURATOR_SYSTEMS_PATH=$(python/aisim/.venv/bin/python scripts/ci/compose_systems_root.py) \
  cargo test -p aisim-core --features embed-python --lib perfmodel::

AIC_REQUIRE_DENSE_GEMMA4_BRIDGE=1 PYO3_PYTHON=python/aisim/.venv/bin/python \
  PYTHONPATH=python/aisim/src:python/aisim/.venv/lib/python3.13/site-packages \
  AICONFIGURATOR_SYSTEMS_PATH=$(python/aisim/.venv/bin/python scripts/ci/compose_systems_root.py) \
  cargo test -p aisim-core --features embed-python --test perfmodel_dense_gemma4_bridge
```

These are local results. No Full CI run exists for this branch at this head;
admission remains with the maintainer.

## Support-matrix artifacts

No support-matrix row is regenerated in this branch; three retained FPE rows
are restatused as `NON_CURRENT`. The checked-in CLI and op-level FPE rows that
recorded the pre-fix rejection are historical records, and none of the CLI rows
is a current support statement:

- Twelve CLI `FAIL` rows name `trtllm 1.3.0rc20` or `vllm 0.24.0` on
  `b200_sxm`, `b300_sxm`, `gb200`, `gb300` and `rtx_pro_6000_server` (agg and
  disagg), and ten more name `trtllm 1.3.0rc23`. None of those versions is
  enumerated for those systems now: the perf database reports `trtllm`
  1.3.0rc29/1.4.0rc2, `vllm` 0.30.0/0.32.0 and `sglang` 0.5.21/0.5.23. The only
  current dense Gemma 4 CLI rows are six `a100_sxm` rows and two `b60` rows
  (`vllm` 0.26.0), all `HW_INCOMPATIBLE` (the checkpoint is NVFP4), so none
  records a rejection.
- 103 op-level FPE rows across ten `systems/fpe_support_matrix/*.csv` files
  carry the dense rejection text: `a100_sxm` 7, `b200_sxm` 9,
  `b300_sxm` 8, `b60` 2, `gb200` 10, `gb300` 9, `h100_sxm` 16, `h200_sxm` 17,
  `l40s` 13, `rtx_pro_6000_server` 12. Three of them are still enumerated by
  the current matrix (`a100_sxm` with `sglang` 0.5.10, `trtllm` 1.0.0 and
  `vllm` 0.14.0), and all three carry the dense rejection text; none reports
  `BUILD_FAILED`. This branch marks exactly those three rows `NON_CURRENT` in
  the checked-in `a100_sxm.csv`, so PR previews, which build from the repository
  CSVs, no longer present their rejection as a current result. The deployed page
  is built from qualified nightly artifacts (`prepare_fpe_pages.py`), which the
  generator produces and which never carry `NON_CURRENT`; it changes only when a
  qualified artifact regenerated under this classifier is published. The
  remaining 100 belong to combinations the generator no longer offers and stay
  `FAIL` pending the campaign refresh.

The whole CLI matrix, not only the Gemma 4 rows, is on versions the database no
longer serves (`vllm` 0.24.0, `trtllm` 1.3.0rc20/rc23, `sglang` 0.5.14/0.5.16
for `b200_sxm`). Updating only the Gemma rows would leave a mixed artifact whose
statuses cannot be reproduced against the current database, so the refresh is a
campaign rather than a per-pull-request edit. Neither row set is refreshed from
a single row, system or PR: `build_fpe_support_matrix.py` rejects shards whose
`source_sha` or workload identity differ, so the split CSVs come from one
campaign that probes every model on every system with a single source identity.
A per-model shard would also change the per-shard probe and topology counts that
sibling rows carry, and both kinds carry the same campaign `SourceSHA`, so both
need the same re-run.


The aggregate FPE schema now owns a `NON_CURRENT` status:
`build_fpe_support_matrix.py::WEB_STATUSES` declares it,
`scripts/pages/prepare_fpe_pages.py` accepts it, and the page renders it as a
retained, non-current row that never contributes `PASS`. The checked-in rows
carry the status until their shard is regenerated, at which point the producer
writes the new probe result. The qualification status set remains `VALID_STATUSES`
in `tools/support_matrix/fpe_support_matrix.py`; `NON_CURRENT` is aggregate-row
lifecycle, not a probe outcome, so it is not added there. The campaign that
replaces the rows is tracked as
[issue #1006](https://github.com/ai-dynamo/aisim/issues/1006). This branch marks
the three current rows and documents the remaining disagreement instead of
claiming the matrices are current.

### Guards

1. `test_no_current_cli_matrix_row_records_the_dense_gemma4_rejection` fails
   when a currently enumerated row records the dense rejection for a checkpoint
   the classifier calls dense, and
   `test_the_current_cli_matrix_still_covers_a_dense_gemma4_checkpoint` keeps
   the first check from passing vacuously (at this base, through the current
   `a100_sxm` rows).
   `test_dense_gemma4_coverage_check_ignores_other_dense_families` proves the
   coverage assertion is Gemma 4-specific. Its precondition classifies through a
   stub, so unrelated checkpoints are never handed to `check_is_moe` and their
   metadata is never read or downloaded. Retired-version rows fall outside
   `generate_combinations()`, so the guard stays on current output; it does not
   certify the historical rows, which is why the artifact section above does not
   claim them.
2. `test_fpe_generator_plans_no_expert_parallelism_for_a_dense_gemma4` is the
   op-level counterpart at the generator boundary. For every combination the FPE
   matrix still enumerates for the dense checkpoint (the three `a100_sxm`
   combinations at this base) it asserts that `check_is_moe` is `False`, that
   the generator offers at least one topology, that no enumerated choice has
   `moe_ep_size > 1`, and that no probe plan carries an expert-parallel topology
   or records the dense diagnostic. It inspects the generator's plans, not the
   checked-in `ErrMsg`. Two artifact checks accompany it:
   `test_fpe_matrix_marks_stale_dense_gemma4_rows_non_current` fails when a
   currently enumerated row reports the dense rejection without
   `NON_CURRENT`, and
   `test_fpe_matrix_marks_every_current_dense_gemma4_row_non_current` pins that
   exactly the three current `a100_sxm` combinations are marked, so the first
   check cannot pass vacuously. Two negative cases feed the generator check a
   synthetic `moe_ep_size=2` plan and a synthetic dense rejection, so it cannot
   pass by inspecting nothing.
3. `dense_gemma4_expert_parallelism_is_not_fallback_safe` in
   `crates/core/src/perfmodel/fpm/model.rs` pins that `best_available` does not
   treat the dense rejection as fallback-safe.
4. `crates/core/tests/perfmodel/dense_gemma4_bridge.rs` (integration test
   `perfmodel_dense_gemma4_bridge`) drives the behavior through the embedded
   interpreter, where `py.rs` maps the SDK's
   `InvalidEngineConfigurationError` to `AicError::InvalidEngineConfig`:
   - `dense_gemma4_rejection_survives_the_bridge_with_fallback_allowed` sets
     `ForwardPassFallbackPolicy::Allow` with `moe_ep_size=2` and requires
     `best_available` to return the typed error carrying both `compile_engine:`
     and the dense diagnostic.
   - `dense_gemma4_capacity_rejects_instead_of_estimating_naively` calls
     `estimate_kv_cache` with `allow_naive_fallback: true` and a capacity
     override, and requires `KvCacheEstimateError::BadConfig { field: "engine" }`
     with the diagnostic instead of a naive estimate.
   - `dense_gemma4_num_gpu_blocks_rejects_instead_of_returning_a_count` calls
     `aisim_core.sdk.memory.estimate_num_gpu_blocks`, the Python entry point
     behind `python.rs::estimate_aic_num_gpu_blocks` that the replay path
     installs as its capacity estimator.
   - `routed_gemma4_is_not_rejected_by_the_dense_guard` and
     `unsupported_capacity_keeps_the_fallback_eligible_variant` are the
     controls: the routed checkpoint keeps `moe_ep_size=2` without the dense
     diagnostic, and a coverage miss keeps the fallback-eligible `Unsupported`
     variant.
   - `routed_gemma4_omitted_moe_pair_maps_to_bad_config` is the omitted-pair
     contract on the same bridge: a routed request at `tp_size=4` with both
     widths unset must return `KvCacheEstimateError::BadConfig { field:
     "engine" }`, with the Python contract diagnostic verbatim in `reason`.

   Each test prints a visible `SKIP` and returns when the SDK is not
   importable, and hard-fails instead when `AIC_REQUIRE_DENSE_GEMMA4_BRIDGE=1`
   is set, so a bare `cargo test` cannot read as coverage. The
   `rust-feature-modes` job sets that variable in its embedded test step and
   caches both Gemma 4 metadata files first (seven model configurations, all
   from public Hugging Face repositories), so an SDK import failure fails that
   step and the dense assertions run against the checkpoint metadata rather
   than a missing-config error. This is a workflow contract, not hosted test
   evidence.

## Regression tests added

| Test | Contract |
| --- | --- |
| `test_gemma4_moe_detection_follows_expert_config` | `(None, 0)`, `(None, None)`, `(0, 0)` classify dense; `(1, 1)` and `(128, 8)` classify routed |
| `test_gemma4_rejects_inconsistent_expert_config` | one-sided, inverted, negative, boolean, fractional, integer-valued-float and string pairs raise `InvalidEngineConfigurationError` |
| `test_malformed_local_gemma4_expert_types_cannot_fall_back` | the same malformed types, through the real local-config parser, `estimate_kv_cache(allow_naive_fallback=True)` and `best_available(auto, allow)`, on both `gb300` and an unavailable system |
| `test_estimate_kv_cache_rejects_corrupt_gemma4_metadata_before_the_database` | classification precedes the perf-DB lookup, so `allow_naive_fallback=True` cannot price corrupt metadata |
| `test_corrupt_gemma4_metadata_cannot_fall_back_to_a_regression_estimator` | the estimator resolver surfaces the typed error instead of selecting a regression estimator |
| `test_gemma4_enabled_moe_block_without_routed_experts_raises` / `..._with_zero_routed_experts_raises` | `enable_moe_block=true` with absent or zero routing raises before normalization |
| `test_gemma4_second_mlp_alias_without_routed_experts_raises` | the vLLM 0.31 `use_second_mlp_block` alias reaches the same guard |
| `test_gemma4_second_mlp_alias_with_routed_experts_parses` | the alias alone is a valid routed checkpoint when routing is present |
| `test_gemma4_truthy_routed_block_flag_without_experts_raises` | a truthy `enable_moe_block`/`use_second_mlp_block` (`1`, `"true"`) with absent routing raises instead of being read as a falsy identity |
| `test_gemma4_falsy_routed_block_flag_without_experts_is_dense` | falsy flags (`0`, `False`, `None`) stay a valid dense checkpoint |
| `test_gemma4_truthy_routed_block_flag_with_experts_parses_as_routed` | a truthy flag with routing present stays routed, matching the runtime's truthiness |
| `test_gemma4_falsy_expert_count_alias_raises` | `False`, `0.0`, `""` and `[]` supplied as any count alias raise instead of falling through to the default zero |
| `test_gemma4_integer_zero_expert_count_alias_is_dense` | an integer zero on any count alias stays the valid dense declaration |
| `test_gemma4_routed_expert_count_alias_parses_as_routed` | `num_local_experts`, `n_routed_experts` and `moe_num_experts` each carry a routed declaration |
| `test_estimate_kv_cache_rejects_gemma4_second_mlp_alias_without_routed_experts` | the alias-only local checkpoint raises through `estimate_kv_cache` with `allow_naive_fallback=True` |
| `test_gemma4_disabled_moe_block_without_routed_experts_stays_dense` | a genuinely dense checkpoint still classifies dense |
| `test_dense_variant_rejects_moe_ep_gt_1` | the dense guard raises `InvalidEngineConfigurationError`, not `AssertionError` |
| `test_dense_gemma4_rejects_moe_controls_before_database_or_capacity` / `test_routed_gemma4_still_accepts_the_same_moe_controls` | `moe_backend`/`enable_eplb`/`wideep_num_slots`/`moe_kernel_source` are rejected for the dense checkpoint and stay valid for the routed one, before database or capacity fallback |
| `test_estimate_kv_cache_rejects_dense_gemma4_moe_ep_before_the_database` | dense `moe_ep_size=2` is rejected before the perf-DB lookup and never priced naively |
| `test_estimate_kv_cache_keeps_the_naive_fallback_for_a_valid_dense_gemma4_checkpoint` | a well-formed dense checkpoint, priced from its reviewed `nvidia/Gemma-4-31B-IT-NVFP4` document with downloads refused and the database missing, still takes the documented fallback |
| `test_estimate_kv_cache_does_not_naive_fallback_on_a_non_gemma_configuration_error` | outside Gemma 4, a `DeepSeek-V3` width mismatch raises instead of returning a naive capacity |
| `test_estimate_kv_cache_infers_an_omitted_moe_dimension` | `tp_size=4`, `moe_tp_size=2`, no `moe_ep_size` is resolved by the config contract and estimated natively |
| `test_estimate_kv_cache_rejects_an_ambiguous_omitted_moe_pair` / `test_from_request_rejects_an_omitted_moe_pair` | an omitted pair at `tp_size=4` raises before the perf DB and before the naive fallback, through both entry points |
| `test_estimate_kv_cache_resolves_an_omitted_moe_pair_at_attention_width_one` / `..._naive_fallback_resolves_...` | an omitted pair at `tp_size=1` resolves to `1x1` and prices the same as an explicit pair on both paths |
| `test_both_missing_moe_parallelism_raises_clear_error` / `..._resolves_at_attention_width_one` | `ModelConfig` raises above width one and resolves `1x1` at width one |
| `test_estimate_kv_cache_accepts_an_omitted_moe_pair_for_a_dense_checkpoint` | a multi-GPU dense request with the pair omitted still estimates natively |
| `test_estimate_kv_cache_keeps_one_for_a_dense_omitted_moe_ep_size` / `..._naive_fallback_keeps_one_...` | a dense `tp_size=4, moe_tp_size=2` request keeps `moe_ep_size=1` on both paths |
| `test_estimate_kv_cache_naive_fallback_infers_a_single_omitted_moe_dimension` | the fallback infers `moe_ep_size=2` and matches the explicit `2x2` capacity |
| `test_estimate_kv_cache_rejects_a_moe_width_mismatch_before_the_database` / `..._on_the_fallback_path` | an invalid routed layout is rejected before the perf DB and again on the fallback path |
| `test_from_request_rejects_a_non_integer_moe_width_before_inference` | a fractional width cannot be truncated into an inferred layout |
| `test_estimate_kv_cache_prices_a_dense_fallback_with_a_leftover_expert_key` | the fallback's decoder selection decides the raw probe, so a dropped leftover expert key prices as dense |
| `test_estimate_kv_cache_rechecks_the_dense_gemma4_rule_on_the_fallback_path` / `..._against_the_priced_geometry` | a transient metadata read cannot let dense `moe_ep_size>1` reach the naive estimator |
| `test_kv_preflight_respects_offline_checkpoint_policy` / `test_kv_preflight_rejects_dense_gemma4_expert_parallelism_without_downloads` / `test_kv_fallback_downloads_checkpoint_metadata_when_enabled` / `test_kv_native_remote_checkpoint_loading_stays_after_database` / `test_kv_checkpoint_policy_preserves_gemma4_validation` | the preflight never reads metadata or opens a transport when downloads are disabled and no offline copy exists, bundled metadata still rejects dense expert parallelism, and an opted-in caller keeps remote loading |
| `test_raw_routed_probe_reduces_a_deepseek_v3_decoder_to_its_routed_layers` / `test_raw_routed_probe_keeps_routed_for_malformed_layer_routing` | the raw probe applies the fallback's per-layer DeepSeek V3 routing reduction, and keeps the conservative routed answer when the routing declaration is not the integer stride it reads |
| `test_raw_routed_probe_applies_the_fallback_layer_default` / `test_raw_routed_probe_applies_the_fallback_first_k_default` / `test_raw_routed_probe_keeps_the_width_gate_for_routed_layers_after_defaults` | through `estimate_kv_cache` at TP2 with omitted widths, the probe applies the constructor's geometry defaults (61 layers, `first_k_dense_replace=3`) exactly as the fallback does, with an explicit-61 control and a routed control; the first two fail on the previous probe |
| `test_dense_gemma4_producer_configs_are_expert_parallel_free` / `test_routed_gemma4_producer_configs_keep_expert_parallel_shapes` | the generator producer path enumerates pure TP/DP shapes for the dense checkpoint and keeps the routed branch |
| `test_generator_model_facts_follow_the_classification` | the rule-engine input is `False` dense / `True` routed |
| `test_gemma4_hardware_facts_follow_the_expert_configuration` | real `resolve_model_hardware` on the `gb300` spec: dense is `is_moe=False, mla=False, enable_wideep=False, num_experts=0`; routed is `True, True, False, 128` |
| `test_model_preflight_rejects_dense_gemma4_afd` / `test_search_space_afd_enumeration_rejects_a_dense_gemma4_shape` | both AFD entry points keep their dense rejection, parametrized over `is_moe` to show the classification change does not move it |
| `test_dense_gemma4_public_recommendation_is_expert_parallel_free` | the final consumer yields feasible pure-TP candidates and no dense-rejection reason |
| `test_dense_gemma4_recommendation_excludes_expert_parallel_shapes` | `parallel_configs_for` offers no `moe_ep>1` shape and still offers a pure-TP shape above `tp=1` |
| `test_no_current_cli_matrix_row_records_the_dense_gemma4_rejection` and its two companions | the CLI artifact guard, its non-vacuity check and its Gemma 4 specificity |
| `test_fpe_generator_plans_no_expert_parallelism_for_a_dense_gemma4` and its two negative controls | the FPE artifact guard and its negative controls |
| `test_fpe_matrix_marks_stale_dense_gemma4_rows_non_current` and `test_fpe_matrix_marks_every_current_dense_gemma4_row_non_current` | current FPE rows never present the rejection as current; the three retained combinations are pinned |
| `test_web_status_contract_matches_the_aggregate_producer` and `test_non_current_row_status_is_accepted` | the pages consumer accepts exactly the aggregate schema's statuses, including `NON_CURRENT` |
| `dense_gemma4_expert_parallelism_is_not_fallback_safe` (Rust) | the bridge's `InvalidEngineConfig` mapping is not fallback-safe |
| `routed_gemma4_omitted_moe_pair_maps_to_bad_config` (Rust) | an omitted routed pair maps to terminal `BadConfig` |
| `runtime_checkpoint_distinguishes_an_omitted_moe_pair_from_explicit_one_by_one` (Rust) | a learned checkpoint saved with an omitted MoE pair does not load under explicit `1, 1` and the reverse, with a same-identity control load; backs the omit-the-pair guidance in `fpm-self-service/e2e-gbdt.md` |

## Limitations

- Only `gb300`/`vllm` and the two named configurations were exercised for shape
  enumeration. Shape availability on other databases is not claimed.
- The producer probe uses fixed stubs for the system config, weight and DGD
  rendering. It pins the branch taken and the shape sets, not absolute
  candidate counts for a real cluster.
- Recommendation scores come from constant offline metrics. This document makes
  no accuracy claim and does not compare against a GPU serving run.
- 103 FPE rows record the pre-fix rejection. The three rows the current matrix
  still enumerates are marked `NON_CURRENT` in this branch; the other 100 belong
  to retired combinations and stay `FAIL` until #1006 re-collects their shards.
  None is evidence for the classification.
- Local verification only. Full CI admission is the maintainer's.
