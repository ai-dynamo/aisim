# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate Dynamo-native iteration totals and publish the formal FPM database."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from aisim.fpm_contract import (
    FPM_NATIVE_BENCHMARK_POWER_RESULT_SCHEMA_VERSION,  # noqa: F401  (a name of this module that callers read)
    FPM_RESOLVED_CONFIG_GLOB,
)
from aisim_core.decoder_config import decoder_config_key
from aisim_core.sdk.fpm_identity import EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY

from . import sglang_native_fpm
from .capabilities import GENERIC_RUNTIME_TEMPLATE_ID
from .config import (
    POINT_SOURCE_AISIM_VLLM,
    POINT_SOURCES,
    TIMING_SOURCE_CUDA_EVENT,
    TIMING_SOURCE_HOST,
    TIMING_SOURCE_OPTION,
)
from .measurement_evidence import GLM_PRODUCER_PROTOCOL, extract_measurement_evidence
from .native_artifact import (
    GLM_TIMING_BOUNDARY,
    TRTLLM_RUNTIME_VERSION,
    NativeCollection,
    _rank_artifacts,
    plan_is_moe,
    plan_points_source,
    select_native_measurements,
    validate_native_collection,
)
from .planner import FPMCell, FPMCollectionPlan, _cell_id, backend_identity_columns
from .runtime.vllmbench_grid import steady_decode_tokens
from .runtime.vllmbench_timing import supports_gpu_timing
from .runtime_instrumentation import bind_backend_instrumentation

if TYPE_CHECKING:
    from aisim_core.sdk.fpm_profile import FpmDeploymentProfile

logger = logging.getLogger(__name__)

_ROW_KEY = (
    "cell_id",
    "model_path",
    "system",
    "backend",
    "backend_version",
    "weight_quantization",
    "gemm_quant_mode",
    "moe_quant_mode",
    "fmha_quant_mode",
    "comm_quant_mode",
    "kv_cache_dtype",
    "tp",
    "pp",
    "dp",
    "moe_tp",
    "moe_ep",
    "cp",
    "moe_backend",
    "attention_backend",
    "enable_wideep",
    "enable_eplb",
    *EXECUTION_COLUMNS,
    "workload_kind",
    "batch_size",
    "total_prefill_tokens",
    "total_kv_read_tokens",
    "partition_policy",
)
_RUN_IDENTITY_FIELDS = (
    "source_plan_sha256",
    "collector_attempt_id",
    "runtime_run_id",
    "runtime_grid_digest",
)
SINGLE_SAMPLE_MEASUREMENT_POLICY = "dynamo_native_single_sample_v1"
# Schema-8 sidecar and row policy of runs measured with the power window.
POWER_WINDOW_MEASUREMENT_POLICY = "dynamo_native_single_sample_power_window_v1"
TGP_MEASUREMENT_POLICY = "dynamo_native_settled_tgp_window_v1"
_TGP_COLUMNS = ("enforced_tgp_cap_mw", "nominal_tier_bps")
_TGP_LIMIT_FIELDS = ("default_mw", "min_mw", "max_mw", "increment_mw")
# Sidecar and row policy of the rows of a GLM-5.3-Flash producer cell: after its warm-ups, the producer measures each
# point ten times and each row holds the upper median of the repetitions after the first
# (measurement_evidence.GLM_PRODUCER_PROTOCOL). The FPM table loader of crates/core admits it for schema 7 and vLLM.
VLLM_PREFIX_SEED_MEDIAN_POLICY = "vllm_native_fpm_prefix_seed_median_v1"
_MEDIAN_PROTOCOLS = {
    VLLM_PREFIX_SEED_MEDIAN_POLICY: ("vllm", GLM_PRODUCER_PROTOCOL["state_protocol"], GLM_TIMING_BOUNDARY),
    "sglang_native_fpm_radix_seed_median_v1": (
        "sglang",
        sglang_native_fpm.STATE_PROTOCOL,
        sglang_native_fpm.TIMING_BOUNDARY,
    ),
}
TRTLLM_POWER_MEASUREMENT_POLICY = "trtllm_observer_single_sample_power_window_v1"
# The power-window policy of the backends outside the self-benchmark registry. A backend of the registry names
# its own (``Backend.power_measurement_policy``); ``_power_policy`` reads both.
_POWER_POLICIES = {
    "vllm": POWER_WINDOW_MEASUREMENT_POLICY,
    "trtllm": TRTLLM_POWER_MEASUREMENT_POLICY,
}
# Sidecar and row policy of a cell that AISim's vLLM self-benchmark timed with vLLM's CUDA-event iteration records:
# each row holds the GPU time of the model step, not the scheduler's wall time. The FPM table loader of crates/core
# admits it for schema 7 and vLLM, with the sidecar and row form of its other model-step CUDA policies: the
# sidecar and every row name the timing scope, and every row names how its latency was reduced from the recorded
# steps and from how many.
VLLM_SELFBENCH_CUDA_POLICY = "vllm_selfbench_ar_model_step_cuda_v1"
GPU_TIMING_SCOPE = "model_step_cuda"
_CUDA_ROW_COLUMNS = ("timing_scope", "measurement_reduction", "source_sample_count")
# The policies whose rows hold a GPU time, with the timing scope of each. A backend of the self-benchmark registry
# publishes the time ``gpu_time`` under one of them, and no other time.
_GPU_TIME_SCOPES = {VLLM_SELFBENCH_CUDA_POLICY: GPU_TIMING_SCOPE}


def _power_policy(backend: object) -> str | None:
    """The measurement policy of the rows ``backend`` publishes with power; None for one that publishes none."""
    from .selfbench_registry import selfbench_backend

    selfbench = selfbench_backend(backend)
    if selfbench is not None:
        return selfbench.power_measurement_policy
    return _POWER_POLICIES.get(backend) if isinstance(backend, str) else None


def _power_policies() -> set[str]:
    """Every measurement policy that says a row was published with power, of any backend."""
    from .selfbench_registry import BACKENDS

    of_the_registry = {backend.power_measurement_policy for backend in BACKENDS.values()}
    return {*_POWER_POLICIES.values(), *(policy for policy in of_the_registry if policy is not None)}


def _dotted_get(payload: object, path: str) -> object:
    value = payload
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(path)
        value = value[part]
    return value


def _observed_backend_markers(cell: FPMCell, cell_dir: Path) -> dict[Path, dict]:
    """Project verified diagnostic values onto the declared marker paths."""
    projections = {}
    expected = cell.backend_policy.expected_markers
    if not expected:
        return projections
    paths = sorted((cell_dir / "raw").glob(f"**/{FPM_RESOLVED_CONFIG_GLOB}"))
    if not paths:
        raise ValueError(f"backend policy {cell.backend_policy.policy_id} requires resolved-config evidence")
    for path in paths:
        payload = json.loads(path.read_text())
        projection = {}
        mismatches = []
        for marker_path, marker_value in expected.items():
            try:
                actual = _dotted_get(payload, marker_path)
            except KeyError:
                mismatches.append(marker_path)
                continue
            # Markers are declared as strings while the resolved config keeps
            # native JSON types (enable_eplb: true vs expected "True");
            # compare canonical string forms so a type gap is not a mismatch.
            if str(actual) != str(marker_value):
                mismatches.append(marker_path)
                continue
            target = projection
            *parents, leaf = marker_path.split(".")
            for parent in parents:
                target = target.setdefault(parent, {})
            target[leaf] = actual
        if mismatches:
            raise ValueError(f"backend marker mismatch in {path}: {mismatches}")

        projections[path] = projection
    return projections


def _validate_backend_markers(cell: FPMCell, cell_dir: Path) -> None:
    _observed_backend_markers(cell, cell_dir)


def _full_attention_group(group: object) -> bool:
    if not isinstance(group, dict):
        return False
    if group.get("type") == "FullAttentionSpec":
        # FullAttentionSpec also represents sliding/chunked attention when
        # vLLM disables its hybrid allocator; the type name is insufficient.
        # https://github.com/vllm-project/vllm/blob/4bdc8a788d2e2ce9165d552b3d4d8b72604626bf/vllm/v1/kv_cache_interface.py#L235
        return (
            "specs" not in group
            and "sliding_window" in group
            and group["sliding_window"] is None
            and "attention_chunk_size" in group
            and group["attention_chunk_size"] is None
            and group.get("non_causal") is False
        )
    if group.get("type") == "UniformTypeKVCacheSpecs":
        specs = group.get("specs")
        return (
            isinstance(specs, list)
            and bool(specs)
            and all(
                isinstance(spec, dict) and spec.get("type") == "FullAttentionSpec" and _full_attention_group(spec)
                for spec in specs
            )
        )
    return False


def _causal_full_attention(config: dict) -> bool:
    """A full-history manager alone cannot rule out windowed or chunked compute."""
    return (
        config.get("sliding_window") is None
        and config.get("attention_chunk_size") is None
        and config.get("use_sliding_window", False) is False
        and config.get("non_causal", False) is False
        and config.get("is_causal", True) is True
        and config.get("is_encoder_decoder", False) is False
        and config.get("use_bidirectional_attention", False) is False
    )


def _full_attention_model_035(source: dict, decoder: object) -> bool:
    # Full cache retention can hide windowed compute. A checkpoint may omit defaults,
    # e.g. Gemma2 alternates sliding and full layers when layer_types is absent.
    # https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_planning.py#L606-L651
    # https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/gemma2/configuration_gemma2.py#L88-L99
    architectures = source["architectures"]
    if len(architectures) != 1 or not isinstance(architectures[0], str) or not architectures[0].endswith("ForCausalLM"):
        return False
    if not _causal_full_attention(source) or decoder is not None:
        return False
    # Only these flat decoder configurations have verified full-attention defaults.
    # https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/llama.py#L185-L204
    # https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/qwen3/configuration_qwen3.py#L77-L98
    known_defaults = (source["model_type"], architectures[0]) in {
        ("llama", "LlamaForCausalLM"),
        ("qwen3", "Qwen3ForCausalLM"),
    }
    layer_types = source.get("layer_types")
    if layer_types is None:
        return known_defaults
    layers = source.get("num_hidden_layers")
    return (
        (known_defaults or source.get("is_causal") is True)
        and type(layers) is int
        and layers > 0
        and isinstance(layer_types, list)
        and len(layer_types) == layers
        and all(t == "full_attention" for t in layer_types)
    )


def _full_attention_group_035(group: object) -> bool:
    # Dynamo 1.8.0 RC6 emits one spec directly or wraps distinct specs in a SimpleNamespace.
    # Retention belongs to the group in both cases.
    # https://github.com/ai-dynamo/dynamo/blob/8fe97173f1399e5e0ec28372d0298fe59a35b023/components/src/dynamo/vllm/instrumented_scheduler.py#L387-L455
    if (
        not isinstance(group, dict)
        or group.get("manager") != "FullAttentionManager"
        or group.get("manager_params") != {}
        or type(group.get("sliding_window_reach")) is not int
        or group["sliding_window_reach"] != 0
        or not _causal_full_attention(group)
    ):
        return False
    if group.get("type") == "AttentionSpec":
        return "specs" not in group
    specs = group.get("specs")
    return (
        group.get("type") == "SimpleNamespace"
        and isinstance(specs, list)
        and len(specs) > 1
        and all(
            isinstance(spec, dict)
            and spec.get("type") == "AttentionSpec"
            and not {"specs", "manager", "manager_params", "sliding_window_reach"}.intersection(spec)
            and _causal_full_attention(spec)
            for spec in specs
        )
    )


def _rank_engines(plan: FPMCollectionPlan, raw_root: Path) -> list[tuple[dict[str, Any], list[str] | None]]:
    """What each rank of a collected cell records of its engine, in the places of the rank artifacts of Dynamo's
    vLLM worker (``engine`` and ``dp.rank``), with the arguments the engine was started with. Those are None for a
    rank artifact, whose launch is read from the cell folder.

    A result of the self-benchmark contract holds the same facts in other places: the version, the layout, the
    model and the arguments in the ``engine`` block, and what only this engine has under ``engine.native``. A fact
    that such a result lacks is None here, which matches nothing.
    """
    from .selfbench_registry import plan_backend

    if plan_backend(plan) is None:
        return [(payload, None) for _path, payload in _rank_artifacts(raw_root)]
    from .selfbench_evidence import rank_results

    def block(holder: dict[str, Any], name: str) -> dict[str, Any]:
        value = holder.get(name)
        return value if isinstance(value, dict) else {}

    records = []
    for rank, (_path, payload) in enumerate(rank_results(raw_root)):
        engine = payload["engine"]
        layout, native = engine["layout"], engine["native"]
        parallel = block(native, "parallel")
        facts = {
            "model": {
                "model": engine["model"]["path"],
                "model_type": block(native, "model").get("model_type"),
                "architectures": engine["model"]["architectures"],
            },
            "parallel": {
                "tensor_parallel_size": layout["tp"],
                "pipeline_parallel_size": layout["pp"],
                "data_parallel_size": layout["dp"],
                "prefill_context_parallel_size": parallel.get("prefill_context_parallel_size"),
                "decode_context_parallel_size": layout["cp"],
                "enable_expert_parallel": parallel.get("enable_expert_parallel"),
                "data_parallel_rank": layout["dp_rank"],
            },
            "versions": {"vllm": engine["version"]},
            "kv_cache": {"groups": block(native, "kv_cache").get("groups")},
        }
        records.append(({"engine": facts, "dp": {"rank": rank}}, engine["argv"]))
    return records


def dense_decode_unqualified(version: str | None, source: dict[str, Any]) -> bool:
    """Whether ``_dense_synthetic_kv_eligible`` accepts no decode row of a dense model on this vLLM release, as far as
    the version and config.json show. False too where the cache that the engine reports decides."""
    architectures, model_type = source.get("architectures"), source.get("model_type")
    if version == "0.35.0" and isinstance(architectures, list) and architectures and isinstance(model_type, str):
        return not _full_attention_model_035(source, source.get(decoder_config_key(source)))
    # From 0.35.0 on, the release that the GPU timing starts with too, vLLM reports its cache in another form, which
    # the rule reads for a version text of exactly 0.35.0.
    return supports_gpu_timing(version)


def _dense_synthetic_kv_eligible(
    plan: FPMCollectionPlan, cell: FPMCell, raw_root: Path, collection: NativeCollection
) -> bool:
    """Corroborate the producer's deliberate dense skip with initialized cache evidence."""
    meta = collection.kvwarm_meta or {}
    if (
        plan.backend != "vllm"
        or meta.get("enabled") is not True
        or meta.get("warm_eligible") is not False
        or meta.get("skip_reason") != "dense_model_content_insensitive"
        or plan.capability.is_moe is not False
        or plan.capability.attention_source != "dense_attention"
        or plan.capability.model_config is None
        or cell.parallel_strategy not in {"tp", "single"}
        or any(getattr(cell.topology, name) != 1 for name in ("pp", "dp", "moe_tp", "moe_ep", "cp"))
    ):
        return False
    source = plan.capability.model_config.payload
    decoder = source.get(decoder_config_key(source))
    # Dynamo checks both configs for experts before considering recurrent state:
    # https://github.com/ai-dynamo/dynamo/blob/92cf45e2e6707ac32b1fee275f949270fdd61200/components/src/dynamo/vllm/instrumented_scheduler.py#L5585
    # Its skip reason alone therefore does not establish dense full attention.
    if any(
        config.get(key)
        for config in (source, decoder)
        if isinstance(config, dict)
        for key in ("num_local_experts", "num_experts", "n_routed_experts", "moe_num_experts")
    ):
        return False
    model_type, architectures = source.get("model_type"), source.get("architectures")
    if not isinstance(model_type, str) or not model_type or not isinstance(architectures, list) or not architectures:
        return False
    full_group = _full_attention_group
    if collection.backend_version == "0.35.0":
        if not _full_attention_model_035(source, decoder):
            return False
        full_group = _full_attention_group_035
    expected_parallel = {
        "tensor_parallel_size": cell.topology.tp,
        "pipeline_parallel_size": cell.topology.pp,
        "data_parallel_size": cell.topology.dp,
        "prefill_context_parallel_size": cell.topology.cp,
        "decode_context_parallel_size": cell.topology.cp,
        "enable_expert_parallel": False,
    }
    artifacts = _rank_engines(plan, raw_root)
    for payload, argv in artifacts:
        engine = payload.get("engine")
        if not isinstance(engine, dict) or engine.get("capture_error") is not None:
            return False
        model, parallel = engine.get("model"), engine.get("parallel")
        versions, cache = engine.get("versions"), engine.get("kv_cache")
        if not all(isinstance(block, dict) for block in (model, parallel, versions, cache)):
            return False
        if (
            model.get("model_type") != model_type
            or model.get("architectures") != architectures
            or versions.get("vllm") != collection.backend_version
            or any(
                type(parallel.get(key)) is not type(value) or parallel.get(key) != value
                for key, value in expected_parallel.items()
            )
            or parallel.get("data_parallel_rank") != payload["dp"]["rank"]
        ):
            return False
        if model.get("model") != plan.model_path:
            from .execution_evidence import _effective_launch, _pinned_hub_snapshot_commit

            try:
                flags = _effective_launch(plan, raw_root.parent, argv=argv)
            except (OSError, TypeError, ValueError, KeyError):
                return False
            launch_model = flags.get("--model")
            if model.get("model") != launch_model:
                # With HF_HUB_OFFLINE set, vLLM replaces a Hub ID with its cached snapshot directory before it
                # builds the engine (vllm/engine/arg_utils.py ``EngineArgs.create_model_config`` at
                # https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914), and the
                # engine block records that directory. It is the launched model only when it is the snapshot of
                # that Hub ID at the immutable revision the plan pins; the block holds no loaded-config commit,
                # and its model type and architectures were compared with the plan's config above.
                profile = getattr(plan, "fpm_profile", None)
                revisions = {
                    value
                    for value in (getattr(profile, "model_revision", None), flags.get("--revision"))
                    if value is not None
                }
                if _pinned_hub_snapshot_commit(launch_model, model.get("model"), revisions) is None:
                    return False
        # Initialized group evidence, including vLLM's uniform-spec wrapper:
        # https://github.com/ai-dynamo/dynamo/blob/92cf45e2e6707ac32b1fee275f949270fdd61200/components/src/dynamo/vllm/instrumented_scheduler.py#L291
        groups = cache.get("groups")
        if not isinstance(groups, list) or not groups or not all(full_group(group) for group in groups):
            return False
    return bool(artifacts)


class KdaSeedError(ValueError):
    """A completed native attempt has unsupported recurrent-state history."""


def _is_k31(plan) -> bool:
    capability = getattr(plan, "capability", None)
    model_config = getattr(capability, "model_config", None)
    return getattr(capability, "architecture", None) == "KimiK31ForConditionalGeneration" or (
        model_config is not None
        and (model_config.payload.get("architectures") or [])[:1] == ["KimiK31ForConditionalGeneration"]
    )


def require_k31_worker_evidence(plan, cell, raw_root, collection, *, allow_staged=False) -> None:
    """Require the publication evidence before a cell becomes terminal passed."""
    if not _is_k31(plan):
        return
    from .execution_evidence import _runtime_worker_evidence
    from .runtime_k31 import moe_precision

    bundle = plan.runtime_instrumentation
    if bundle is None or plan.runtime_launch is None:
        raise ValueError("K3.1 publication requires source-bound observed MoE precision")
    deployment = plan.deployment_profile(cell)
    if deployment is None or deployment.resources is None or deployment.resources.runtime_memory is None:
        raise ValueError("K3.1 publication requires a reviewed runtime capacity bound")
    workers, _ = _runtime_worker_evidence(
        plan,
        cell,
        raw_root,
        collection,
        bundle=bundle,
        minimum_capacity=deployment.resources.runtime_memory.kv_cache_bytes,
        allow_staged=allow_staged,
    )
    if any(moe_precision(worker.get("initialized_moe")) != cell.moe_quant_mode for worker in workers.values()):
        raise ValueError("K3.1 publication MoE precision differs from initialized workers")


def is_kda_decode(plan, cell):
    config = getattr(getattr(plan, "capability", None), "model_config", None)
    return (
        cell.workload_kind == "decode"
        and config is not None
        and config.effective_payload.get("linear_attn_config") is not None
    )


def require_kda_real_kv(plan, cell, collection):
    """All recurrent decode requires real history, including balanced-MoE TP.

    Protocol-approved topology skips remain publishable only for models/phases
    without this request-specific recurrent-state requirement. Recovery uses
    this same guard before accepting retained artifacts.
    """
    if _is_k31(plan) and any(
        item.point["point_type"] == "prefill" and int(item.point["total_kv_read_tokens"]) != 0
        for item in collection.points
    ):
        raise KdaSeedError("K3.1 prefill publication requires zero historical KV tokens")
    if not is_kda_decode(plan, cell):
        return
    warmup = collection.kvwarm_meta
    if (
        warmup is None
        or warmup.get("enabled") is not True
        or warmup.get("warm_eligible") is not True
        or warmup.get("skip_reason")
        or any(
            not isinstance(reasons := item.point.get("sample_reasons"), list)
            or not all(isinstance(reason, str) for reason in reasons)
            or "kvwarm_real_kv" not in reasons
            or "kvwarm_fake_fallback" in reasons
            or "prefill_fake_prefix" in reasons
            or "prefill_real_seed" in reasons
            for item in collection.points
        )
        or (
            _is_k31(plan)
            and (
                not collection.kvwarm_initialization_strategies
                or any(strategy != "native_exact_context" for strategy in collection.kvwarm_initialization_strategies)
            )
        )
    ):
        raise KdaSeedError("KDA decode publication requires real_kv seeding of the request's recurrent state")


def aggregate_cell(
    plan: FPMCollectionPlan,
    cell: FPMCell,
    cell_dir: Path,
    *,
    expected_attempt_id: str,
    dense_synthetic_kv: bool = True,
    median_policy: bool = True,
    deployment: FpmDeploymentProfile | None = None,
) -> list[dict[str, Any]]:
    """Validate native rank artifacts and take max-rank latency per grid point.

    Revalidating an existing publication uses its explicit dense-KV policy;
    an older commit record retains the historical fake-fallback classification.
    A GLM-5.3-Flash producer artifact must also pass the rules of its
    measurement protocol and records, because its retained timing can move
    together with its totals, which native validation alone accepts.
    A row of a GLM-5.3-Flash producer cell carries the vLLM median policy with
    its counts, state protocol and timing boundary. Readers pass ``median_policy=False``
    for a historical single-sample publication verified against the collector checkpoint.
    A cell whose backend publishes the GPU time takes the latency of each point from the slowest rank, as for the
    wall time, under a policy of ``_GPU_TIME_SCOPES``. The KV seed regime of a row is classified the same way under
    either clock.
    """

    if not expected_attempt_id:
        raise ValueError(f"cannot aggregate {cell.cell_id} without an expected Collector attempt identity")
    _validate_backend_markers(cell, cell_dir)
    plan_deployment = plan.deployment_profile(cell) if getattr(plan, "fpm_profile", None) is not None else None
    attempt_pins: dict[str, str | None] = {}
    if plan.backend == "trtllm":
        # The observer bundle must be the plan's TRT-LLM bundle, not just a bundle with a matching digest.
        attempt_pins = {
            "expected_bundle_sha256": bind_backend_instrumentation(
                plan.runtime_instrumentation, "trtllm", TRTLLM_RUNTIME_VERSION
            ),
            "expected_container_sha256": plan.container_sha256,
            "expected_grid_digest": plan.options.benchmark_points_sha256,
        }
    collection = validate_native_collection(
        cell,
        cell_dir / "raw",
        expected_backend=plan.backend,
        expected_plan_sha256=plan.sha256,
        expected_attempt_id=expected_attempt_id,
        expected_moe=plan_is_moe(plan),
        expected_points=plan_points_source(plan),
        expected_power=bool(getattr(plan.options, "measure_power", False)),
        deployment=deployment or plan_deployment,
        **attempt_pins,
    )
    require_kda_real_kv(plan, cell, collection)
    if collection.execution_mode == "native_graph_policy":
        # Raises on a malformed or contradictory record. A gap that the reader reports, such as prompt hashes that
        # the producer does not write, does not refuse publication.
        extract_measurement_evidence(cell_dir / "raw", collection)
    runtime_version = getattr(plan, "runtime_backend_version", None)
    if runtime_version is not None and collection.backend_version != runtime_version:
        raise ValueError("observed backend version differs from the frozen runtime version")
    backend_version = (
        plan_deployment.backend_version
        if plan_deployment is not None
        else getattr(plan, "backend_version", None) or collection.backend_version
    )
    require_k31_worker_evidence(plan, cell, cell_dir / "raw", collection)
    capability = plan.capability
    model_config = getattr(capability, "model_config", None)
    has_kda_state = model_config is not None and model_config.effective_payload.get("linear_attn_config") is not None
    selected = select_native_measurements(collection, cell_id=cell.cell_id)

    # KV seed regime (schema v6 additive column): a per-row RECORD of the
    # engine's measurement protocol for this point, consumed by the modeling
    # loader (which may exclude fake_fallback rows). The collector records
    # and never filters (layer_permissions: run it or raise).
    #
    # Only protocol-approved warm-ineligible reasons may override per-point
    # evidence. Other skips mean real KV was not established and must stay in
    # the fake_fallback bucket so consumers cannot mistake biased points for a
    # legitimate topology regime.
    kvwarm_meta = collection.kvwarm_meta
    approved_skip_reasons = {"moe_tp_balanced_by_construction"}
    dense_synthetic = (
        dense_synthetic_kv
        and cell.workload_kind == "decode"
        and kvwarm_meta is not None
        and kvwarm_meta.get("skip_reason") == "dense_model_content_insensitive"
        and _dense_synthetic_kv_eligible(plan, cell, cell_dir / "raw", collection)
    )
    # Only a validated collection that carries power selects the power policy (``NativeCollection.powered``).
    powered = collection.powered
    if powered and not getattr(plan.options, "measure_power", False):
        # An image-level DYN_BENCHMARK_POWER_WINDOW_S bypasses the plan's identity.
        raise ValueError(f"{cell.cell_id} wrote power-window artifacts under a plan without measure_power")
    if powered and _power_policy(plan.backend) is None:
        raise ValueError(
            f"{cell.cell_id} wrote power-window artifacts, and backend {plan.backend!r} names no measurement "
            "policy for rows with power"
        )
    if powered and collection.execution_mode == "native_graph_policy":
        # The median label holds no power, and the power-window label names a single sample: neither is true here.
        raise ValueError(
            f"{cell.cell_id} wrote power-window artifacts for a GLM-5.3-Flash producer cell, and no FPM measurement "
            "policy describes the rows of such a cell with a power window"
        )
    timing_scope = None
    if median_policy and collection.execution_mode == "native_graph_policy":
        # The loader of the published pair reads a median row only with a global warm-up of the integer 0, so a pair
        # that holds another value, a boolean or a float among them, cannot be read at all.
        warmup = plan.options.warmup_iterations
        if type(warmup) is not int or warmup != 0:
            raise ValueError(
                f"{cell.cell_id} is a GLM-5.3-Flash producer cell under a plan with warmup_iterations={warmup!r}, and "
                f"its rows carry measurement_policy={VLLM_PREFIX_SEED_MEDIAN_POLICY!r}, which requires a global "
                "warm-up of the integer 0"
            )
        policy_columns = {
            "warmup_repeats": GLM_PRODUCER_PROTOCOL["warmup_repeats"],
            "measurement_repeats": GLM_PRODUCER_PROTOCOL["measurement_repeats"],
            "measurement_policy": VLLM_PREFIX_SEED_MEDIAN_POLICY,
            "state_protocol": GLM_PRODUCER_PROTOCOL["state_protocol"],
            "timing_boundary": GLM_TIMING_BOUNDARY,
        }
    else:
        policy_columns = {
            "warmup_repeats": 0,
            "measurement_repeats": 1,
            "measurement_policy": _power_policy(plan.backend) if powered else SINGLE_SAMPLE_MEASUREMENT_POLICY,
        }
        from .selfbench_registry import plan_backend

        selfbench = plan_backend(plan)
        if selfbench is not None:
            # A backend of the self-benchmark registry says how its rows publish a point. The latency of a row
            # is the largest time of its ranks, and a collection holds the one time its results name
            # (``NativeCollection.measurement_metric``), so a backend that publishes another one is refused. The
            # policy says which time a row holds: the GPU time under a policy of ``_GPU_TIME_SCOPES``, and the
            # wall time under every other.
            # The sidecar of a publication states the policy and the repeats of rows without a power window
            # and without a median itself (``write_formal_database``) and asks no backend: a backend that
            # returned others here would publish rows that the sidecar contradicts. The sidecar of rows with a
            # power window holds the backend's own power policy (``Backend.power_measurement_policy``) and
            # one sample without a warm-up, so the rows of a collection with power must say the same.
            published = selfbench.published_measurement(collection)
            if not powered and published.measurement_policy in _power_policies():
                raise ValueError(
                    f"{cell.cell_id}: backend {plan.backend!r} publishes the points of a collection without "
                    f"power under {published.measurement_policy!r}, which is the policy of rows with power"
                )
            if powered and (
                published.measurement_policy != selfbench.power_measurement_policy
                or published.warmup_repeats != 0
                or published.measurement_repeats != 1
            ):
                raise ValueError(
                    f"{cell.cell_id}: backend {plan.backend!r} publishes the points of a collection with power "
                    f"under {published.measurement_policy!r} with {published.warmup_repeats} warm-up and "
                    f"{published.measurement_repeats} measurement repeats, and the sidecar of such a publication "
                    f"holds {selfbench.power_measurement_policy!r}, no warm-up and one repeat"
                )
            timing_scope = _GPU_TIME_SCOPES.get(published.measurement_policy)
            if timing_scope is not None and (
                published.metric != "gpu_time" or published.warmup_repeats != 0 or published.measurement_repeats != 1
            ):
                raise ValueError(
                    f"{cell.cell_id}: backend {plan.backend!r} publishes the time {published.metric!r} of a point "
                    f"under {published.measurement_policy!r} with {published.warmup_repeats} warm-up and "
                    f"{published.measurement_repeats} measurement repeats, and that policy holds the time 'gpu_time', "
                    "no warm-up and one repeat"
                )
            if timing_scope is None and published.metric != "wall_time":
                raise ValueError(
                    f"{cell.cell_id}: backend {plan.backend!r} publishes the time {published.metric!r} of a point, "
                    "and a collection holds the wall time of each rank only"
                )
            if collection.measurement_metric != published.metric:
                raise ValueError(
                    f"{cell.cell_id}: the results of the cell name the time {collection.measurement_metric!r}, and "
                    f"backend {plan.backend!r} publishes the time {published.metric!r} of a point"
                )
            policy_columns = {
                "warmup_repeats": published.warmup_repeats,
                "measurement_repeats": published.measurement_repeats,
                "measurement_policy": published.measurement_policy,
                **({"timing_scope": timing_scope} if timing_scope is not None else {}),
            }

    def _kv_seed_regime(point: dict[str, Any], phase: str, native_regime: str | None) -> str:
        if phase == "prefill" and (not cell.execution_identity[0] or int(point["total_kv_read_tokens"]) == 0):
            return "n/a"
        # New producers report deliberate skips without a fake-fallback stamp.
        if native_regime == "skip:dense_model_content_insensitive":
            return native_regime if dense_synthetic else "fake_fallback"
        reasons = point.get("sample_reasons") or []
        # A cached prefill states in its point stamps how the engine seeded its prefix, and the warm-up block, which
        # describes the decode protocol, cannot classify it. A prefix that real forward passes computed is real KV,
        # the label that the FPM table loader requires for the cached rows of a cell with an execution identity. The
        # DeepSeek-V4.1 adapter stamps real KV on every point, so a point with that stamp keeps the warm-up
        # classification below.
        if phase == "prefill" and "kvwarm_real_kv" not in reasons:
            if "prefill_real_seed" in reasons:
                return "real_kv"
            if "prefill_fake_prefix" in reasons:
                return "fake_prefix"
        if kvwarm_meta is None:
            return "legacy"
        skip_reason = kvwarm_meta.get("skip_reason")
        if skip_reason in approved_skip_reasons and not (has_kda_state and phase == "decode"):
            return f"skip:{skip_reason}"
        reasons = point.get("sample_reasons") or []
        if has_kda_state and phase == "decode" and {"prefill_fake_prefix", "prefill_real_seed"}.intersection(reasons):
            raise KdaSeedError("KDA decode publication cannot carry a prefill seed stamp")
        if "kvwarm_real_kv" in reasons:
            if skip_reason:
                raise ValueError(f"native point reports real KV under warm-up skip_reason={skip_reason!r}")
            return "real_kv"
        if "kvwarm_fake_fallback" in reasons:
            if dense_synthetic:
                return "skip:dense_model_content_insensitive"
            return "fake_fallback"
        if skip_reason:
            return "fake_fallback"
        return "legacy"

    rows = []
    for measurement in selected:
        point = measurement.point
        phase = str(point["point_type"])
        batch = int(point["batch_size"])
        total_prefill = int(point["total_prefill_tokens"])
        total_kv = int(point["total_kv_read_tokens"])
        regime = _kv_seed_regime(point, phase, measurement.kv_seed_regime)
        if cell.execution_identity[0] and (phase == "decode" or total_kv > 0) and regime != "real_kv":
            raise ValueError(
                f"execution-identity cells require real KV measurements for cached prefill and decode, got {regime}"
            )
        if (
            capability.template_id == GENERIC_RUNTIME_TEMPLATE_ID
            and phase == "prefill"
            and total_kv > 0
            and measurement.kv_seed_regime != "real_prefix"
        ):
            # No FPM template describes this cache layout. Without an execution identity, the formal prefill regime
            # stays n/a, so only the native row shows a fake prefix. With one, a real-seeded prefix is labeled real_kv,
            # so this rule reads the native regime. Decode rows keep the existing classification, which labels them.
            raise ValueError(
                "cached prefill for this cache layout requires real_prefix seeding, "
                f"got {measurement.kv_seed_regime or 'unreported'}"
            )
        # The lowest rank of a tie, since the ranks are in order.
        slowest_rank, slowest_time = max(measurement.rank_wall_times, key=lambda item: item[1])
        timing_columns: dict[str, Any] = {}
        if timing_scope is not None:
            # The row is the estimate of the slowest rank, so it names the recorded steps of that rank: one step, or
            # the upper median of several steady steps. The wall time of the point stays in the result files; the
            # row schema has no column for a second clock.
            sample_count = dict(measurement.rank_sample_counts or ()).get(slowest_rank)
            if sample_count is None:
                raise ValueError(
                    f"{cell.cell_id}: the collection does not say how many samples the time of rank {slowest_rank} "
                    f"was reduced from, which every row of {policy_columns['measurement_policy']!r} names"
                )
            timing_columns = {
                "measurement_reduction": "single_sample" if sample_count == 1 else "actual_upper_median",
                "source_sample_count": sample_count,
            }
        rows.append(
            {
                "cell_id": cell.cell_id,
                "model_path": plan.model_path,
                "system": plan.system,
                "backend": plan.backend,
                "backend_version": backend_version,
                "runtime_backend_version": collection.backend_version,
                "weight_quantization": cell.weight_quantization,
                "gemm_quant_mode": cell.gemm_quant_mode,
                "moe_quant_mode": cell.moe_quant_mode,
                "fmha_quant_mode": cell.fmha_quant_mode,
                "fmha_resolution": cell.fmha_resolution,
                "comm_quant_mode": cell.comm_quant_mode,
                "kv_cache_dtype": cell.kv_cache_dtype,
                "parallel_strategy": cell.parallel_strategy,
                "tp": cell.topology.tp,
                "pp": cell.topology.pp,
                "dp": cell.topology.dp,
                "moe_tp": cell.topology.moe_tp,
                "moe_ep": cell.topology.moe_ep,
                "cp": cell.topology.cp,
                **backend_identity_columns(cell.backend_policy),
                **dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True)),
                "workload_kind": phase,
                "batch_size": batch,
                "total_prefill_tokens": total_prefill,
                "total_kv_read_tokens": total_kv,
                "partition_policy": "balanced_v1",
                "kv_seed_regime": regime,
                "latency_ms": slowest_time * 1000.0,
                # Power travels with the selected latency sample; never combined across samples.
                **({"power_w": measurement.power_w} if powered else {}),
                "global_warmup_iterations": plan.options.warmup_iterations,
                **policy_columns,
                **timing_columns,
                "model_support_level": capability.support_level,
                "model_template_id": capability.template_id,
                "model_template_version": capability.template_version,
                "aic_database_version": capability.aic_database_version,
                "source_plan_sha256": plan.sha256,
                "collector_attempt_id": collection.collector_attempt_id,
                "runtime_run_id": collection.runtime_run_id,
                "runtime_grid_digest": collection.runtime_grid_digest,
                "input_text_sha256": (collection.input_provenance or {}).get("text_sha256"),
                "input_token_ids_sha256": (collection.input_provenance or {}).get("token_ids_sha256"),
                "input_tokenizer_revision": (collection.input_provenance or {}).get("tokenizer_revision"),
            }
        )
    return rows


def _run_identities_by_cell(rows: list[dict[str, Any]], *, source: str) -> dict[str, tuple[str, ...]]:
    identities: dict[str, tuple[str, ...]] = {}
    for row in rows:
        cell_id = row.get("cell_id")
        if not isinstance(cell_id, str) or not cell_id:
            raise ValueError(f"{source} FPM row has no cell identity")
        values = tuple(row.get(field) for field in _RUN_IDENTITY_FIELDS)
        if not all(isinstance(value, str) and value for value in values):
            invalid = [
                field
                for field, value in zip(_RUN_IDENTITY_FIELDS, values, strict=True)
                if not isinstance(value, str) or not value
            ]
            raise ValueError(f"{source} FPM row for {cell_id} has invalid run identity fields: {invalid}")
        typed_values = tuple(str(value) for value in values)
        existing = identities.setdefault(cell_id, typed_values)
        if existing != typed_values:
            raise ValueError(f"{source} FPM rows mix run identities for cell_id={cell_id!r}")
    return identities


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def published_dense_synthetic_cells(metadata: dict[str, Any]) -> frozenset[str]:
    """Read the explicit classification policy without upgrading historical rows."""
    marker = metadata.get("kv_seed_classification")
    if marker is None:
        return frozenset()
    if not isinstance(marker, dict) or marker.get("policy") != "dense_full_attention_v1":
        raise ValueError("unsupported FPM KV seed classification policy")
    cells = marker.get("cells")
    if (
        not isinstance(cells, list)
        or not cells
        or any(not isinstance(cell, str) or not cell for cell in cells)
        or len(cells) != len(set(cells))
    ):
        raise ValueError("FPM KV seed classification requires distinct nonempty cell IDs")
    return frozenset(cells)


def published_median_policy(metadata: dict[str, Any], cell: FPMCell, checkpoint_rows: dict[str, str] | None) -> bool:
    """Only a pre-digest cell with independently sealed single-sample rows can use the historical label."""
    return (
        cell.glm_producer_digests is not None
        or metadata.get("measurement_policy") != SINGLE_SAMPLE_MEASUREMENT_POLICY
        or not checkpoint_rows
        or checkpoint_rows.get(cell.cell_id) != metadata["cell_rows"][cell.cell_id]
    )


def _validate_median_publication(metadata: dict[str, Any], rows: list[dict[str, Any]], backend: str) -> None:
    """Enforce the native median contract before accepting or republishing a sealed pair."""
    policy = metadata.get("measurement_policy")
    if not isinstance(policy, str) or policy not in _MEDIAN_PROTOCOLS:
        row_policies = (row.get("measurement_policy") for row in rows)
        if any(isinstance(label, str) and label in _MEDIAN_PROTOCOLS for label in row_policies):
            raise ValueError("FPM median rows must match the sidecar measurement_policy")
        return
    expected_backend, protocol, boundary = _MEDIAN_PROTOCOLS[policy]
    schema = metadata.get("schema_version")
    if type(schema) is not int or schema != 7 or metadata.get("backend") != backend or backend != expected_backend:
        raise ValueError(f"FPM median sidecar measurement_policy={policy!r} requires schema 7 and {expected_backend}")
    repeats = {key: GLM_PRODUCER_PROTOCOL[key] for key in ("warmup_repeats", "measurement_repeats")}
    for key, expected in repeats.items():
        if type(metadata.get(key)) is not int or metadata[key] != expected:
            raise ValueError(f"FPM median sidecar {key} must be the integer {expected}")
    counts = {"global_warmup_iterations": 0, **repeats}
    for row in rows:
        if row.get("measurement_policy") != policy or row.get("backend") != backend:
            raise ValueError("FPM median rows must match the sidecar measurement_policy and backend")
        if row.get("kv_seed_regime") == "fake_fallback":
            raise ValueError("FPM median rows cannot use fake_fallback KV state")
        if row.get("state_protocol") != protocol or row.get("timing_boundary") != boundary:
            raise ValueError(f"FPM median rows must match the state protocol and timing boundary of {policy!r}")
        for key, expected in counts.items():
            if type(row.get(key)) is not int or row[key] != expected:
                raise ValueError(f"FPM median row {key} must be the integer {expected}")


def _validate_cuda_publication(metadata: dict[str, Any], rows: list[dict[str, Any]], backend: str) -> None:
    """Hold a pair to the self-benchmark CUDA policy before accepting or republishing it.

    These are the rules of the FPM table loader for the policy: schema 7, vLLM, the timing scope on the sidecar
    and on every row, a reduction that agrees with its sample count, and the full text execution identity. A row
    that carries the policy in a pair whose sidecar does not is refused too: the loader reads the sidecar.
    """
    policy = metadata.get("measurement_policy")
    if policy != VLLM_SELFBENCH_CUDA_POLICY:
        if any(row.get("measurement_policy") == VLLM_SELFBENCH_CUDA_POLICY for row in rows):
            raise ValueError("FPM GPU-timed rows must match the sidecar measurement_policy")
        return
    schema = metadata.get("schema_version")
    if (
        type(schema) is not int
        or schema != 7
        or metadata.get("backend") != backend
        or backend != "vllm"
        or metadata.get("timing_scope") != GPU_TIMING_SCOPE
    ):
        raise ValueError(
            f"FPM sidecar measurement_policy={policy!r} requires schema 7, vllm and timing_scope={GPU_TIMING_SCOPE!r}"
        )
    for row in rows:
        if row.get("measurement_policy") != policy or row.get("timing_scope") != GPU_TIMING_SCOPE:
            raise ValueError(
                f"FPM GPU-timed rows must match the sidecar measurement_policy and timing_scope={GPU_TIMING_SCOPE!r}"
            )
        count, reduction = row.get("source_sample_count"), row.get("measurement_reduction")
        if type(count) is not int or not (
            (reduction == "single_sample" and count == 1) or (reduction == "actual_upper_median" and count >= 2)
        ):
            raise ValueError(
                "FPM GPU-timed row measurement_reduction and source_sample_count disagree: "
                f"found {reduction!r} with {count!r}"
            )
        if tuple(row.get(name) for name in EXECUTION_COLUMNS) != tuple(LEGACY_EXECUTION_IDENTITY):
            raise ValueError(f"FPM GPU-timed rows of {policy!r} require the full text execution identity")


# The two policies of AISim's vLLM producer, by the clock that collects them. Only a published pair of one of
# these can take more rows of this collector by collecting on the clock of the pair.
_CLOCK_OF_POLICY = {
    SINGLE_SAMPLE_MEASUREMENT_POLICY: TIMING_SOURCE_HOST,
    VLLM_SELFBENCH_CUDA_POLICY: TIMING_SOURCE_CUDA_EVENT,
}
# The two ways to publish a refused collection beside the published pair, as every refusal words them. The
# database root is no input of the plan, so a resumed campaign publishes the cells it has collected into another
# tree. The data label is an input of the plan, so another label makes another plan, which has collected no cell.
_KEEP_BOTH_TABLES = (
    "To keep both tables, publish this collection into another tree (--resume with --fpm-database-root publishes "
    "the collected cells as they are) or collect it again under a data label of its own (--fpm-backend-version "
    "makes a new plan, which collects every cell again)"
)


def _mixed_clock_refusal(
    existing: list[dict[str, Any]],
    incoming: list[dict[str, Any]],
    *,
    sidecar_policy: object,
    path: Path,
    clock_option: bool,
) -> str:
    """Why the incoming rows cannot share a pair with the published ones, naming the policies on both sides.

    ``existing`` holds the rows of the published pair and ``sidecar_policy`` the policy of its sidecar, which a row
    published before the row column existed carries without naming it. ``clock_option`` says whether collecting
    on the clock of the pair would add a cell to it: the plan of the incoming rows has a clock to choose (AISim's
    vLLM producer) and brings a cell that the pair does not hold.

    Three cases. The cells of one collection ended on two clocks. The published pair holds the policy of the
    other clock of AISim's vLLM producer: a plan of that producer adds the cells that the pair does not hold by
    collecting on that clock, and is told so when it brings one. Or the published pair holds a policy that no
    clock of this producer collects (another model-step CUDA policy, a power window, a median): then no clock is
    advised, and the pair is not called a host-clock one.
    """

    def names(rows: list[dict[str, Any]], unnamed: object) -> list[str]:
        return sorted({str(row.get("measurement_policy") or unnamed) for row in rows})

    def policies(rows: list[dict[str, Any]], unnamed: object) -> str:
        return ", ".join(repr(name) for name in names(rows, unnamed)) or "no rows"

    held = (
        f"The published pair holds {policies(existing, sidecar_policy)}; the incoming rows carry "
        f"{policies(incoming, SINGLE_SAMPLE_MEASUREMENT_POLICY)}"
    )
    two_clocks = (
        "cannot mix GPU-timed and host-clock FPM rows in one database: the sidecar holds one measurement_policy, "
        f"and {VLLM_SELFBENCH_CUDA_POLICY!r} binds every row to the GPU time of the model step"
    )
    published = names(existing, sidecar_policy)
    if len(names(incoming, SINGLE_SAMPLE_MEASUREMENT_POLICY)) > 1:
        # A plan freezes one clock for its cells (config.py ``FPMCollectionOptions.resolve_timing_source``), so such
        # rows come from options that the planner did not resolve.
        action = (
            "The cells of this collection ended on different clocks. Collect every cell on one clock: plan with "
            f"{TIMING_SOURCE_OPTION} cuda-event, under which a cell that cannot time on the GPU fails instead of "
            f"falling back, or with {TIMING_SOURCE_OPTION} host, and collect the cells again"
        )
    elif len(published) == 1 and published[0] in _CLOCK_OF_POLICY:
        add = (
            f" To add to the published pair, collect on its clock ({TIMING_SOURCE_OPTION} "
            f"{_CLOCK_OF_POLICY[published[0]]})."
            if clock_option
            else ""
        )
        action = (
            f"The published pair was collected on the other clock. {_KEEP_BOTH_TABLES}.{add} To replace the "
            "published pair, move it away first"
        )
    else:
        return (
            "cannot add these FPM rows to a published pair of another measurement policy: the sidecar holds one "
            f"measurement_policy, which binds every row of the pair. {held}. {_KEEP_BOTH_TABLES}. To replace the "
            f"published pair, move it away first. Nothing was written: {path}"
        )
    return f"{two_clocks}. {held}. {action}. Nothing was written: {path}"


def other_producer_cell_id(plan: FPMCollectionPlan, cell: FPMCell) -> str | None:
    """The id that the configuration of ``cell`` has under the other producer of the backend of ``plan``.

    A cell id names its producer, so the two producers of one backend give one configuration two ids. None for a
    cell of a backend with one producer, and for a cell whose own id is not the id of its configuration (a
    stand-in), for which no twin can be named.
    """
    from .selfbench_registry import CONTRACT_POINT_SOURCES

    if getattr(plan, "backend", None) not in CONTRACT_POINT_SOURCES:
        return None

    def cell_id(point_source: str) -> str:
        return _cell_id(
            backend=plan.backend,
            model_path=plan.model_path,
            system=plan.system,
            phase=cell.workload_kind,
            topology=cell.topology,
            weight_quantization=cell.weight_quantization,
            kv_cache_dtype=cell.kv_cache_dtype,
            policy=cell.backend_policy,
            execution=cell.execution_identity,
            input_text_sha256=cell.input_text_sha256,
            point_source=point_source,
        )

    if cell_id(cell.point_source) != cell.cell_id:
        return None
    (other,) = (source for source in POINT_SOURCES if source != cell.point_source)
    return cell_id(other)


def _refuse_other_producer_cells(
    plan: FPMCollectionPlan, existing: list[dict[str, Any]], incoming: list[dict[str, Any]], path: Path
) -> None:
    """Refuse rows of a configuration that the other vLLM producer has already published into the pair.

    A cell id names its configuration and its producer, so the cell that AISim's vLLM launcher collects and the
    cell that Dynamo's vLLM worker collects for one configuration have different ids and are not caught by
    first-publisher-wins. On the host clock both carry the same measurement policy, and their rows would give
    every point of the configuration to two cells. The loader refuses such a pair as a whole
    (crates/core/src/perfmodel/perf_database/fpm_forward.rs, the coordinate-collision check of ``load_pair``).
    """
    published = {row.get("cell_id") for row in existing}
    arriving = {row.get("cell_id") for row in incoming}
    for cell in getattr(plan, "cells", ()):
        if cell.cell_id not in arriving:
            continue
        twin = other_producer_cell_id(plan, cell)
        if twin is not None and twin in published:
            raise ValueError(
                f"cannot publish cell {cell.cell_id} ({cell.point_source}) into a database that holds cell {twin}: "
                "the two are the same configuration, collected by the two vLLM producers (AISim's vLLM launcher "
                "and Dynamo's vLLM worker), and a table holds each point of a configuration once. "
                f"{_KEEP_BOTH_TABLES}. To replace the published pair, move it away first. Nothing was written: "
                f"{path}"
            )


def _validate_committed_clock(metadata: dict[str, Any], plan: FPMCollectionPlan) -> None:
    """Hold the policy of a committed pair against the clock that the plan of its cells freezes.

    A pair is read back without the results of its cells, whose request named the clock. A plan of AISim's vLLM
    producer that freezes ``cuda-event`` publishes GPU-timed rows only, and one that freezes ``host`` none; a pair
    holds one policy, so the sidecar answers for every cell. A plan that names no clock is not held to one.
    """
    planned = getattr(getattr(plan, "options", None), "timing_source", None)
    gpu_timed = metadata.get("measurement_policy") == VLLM_SELFBENCH_CUDA_POLICY
    if (planned == TIMING_SOURCE_CUDA_EVENT and not gpu_timed) or (planned == TIMING_SOURCE_HOST and gpu_timed):
        raise ValueError(
            f"committed FPM measurement_policy {metadata.get('measurement_policy')!r} differs from the clock of the "
            f"plan, which freezes {planned!r} ({TIMING_SOURCE_OPTION})"
        )


def _validate_kv_seed_classification(metadata: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    promoted = {row["cell_id"] for row in rows if row.get("kv_seed_regime") == "skip:dense_model_content_insensitive"}
    if published_dense_synthetic_cells(metadata) != promoted:
        raise ValueError("FPM KV seed classification policy differs from published rows")


def _validate_tgp_limits(limits: Any) -> None:
    if not isinstance(limits, dict) or set(limits) != set(_TGP_LIMIT_FIELDS):
        raise ValueError("FPM tgp_limits must specify default_mw, min_mw, max_mw and increment_mw")
    if any(type(value) is not int or not 0 < value < 2**31 for value in limits.values()):
        raise ValueError("FPM tgp_limits must contain positive INT32 milliwatt values")
    if (
        not limits["min_mw"] <= limits["default_mw"] <= limits["max_mw"]
        or (limits["default_mw"] - limits["min_mw"]) % limits["increment_mw"]
    ):
        raise ValueError("invalid FPM tgp_limits bounds or increment")


def _tgp_row_key(row: dict[str, Any]) -> tuple:
    return (*[row[name] for name in _ROW_KEY], row.get("dcp", 0), row["enforced_tgp_cap_mw"] or 0)


def _validate_tgp_rows(rows: list[dict[str, Any]], limits: dict[str, int], *, require_baselines: bool) -> None:
    keys = set()
    has_dcp = bool(rows) and "dcp" in rows[0]
    for row in rows:
        # In Parquet, DCP is an optional column with a required value in each row when present.
        if ("dcp" in row) != has_dcp:
            raise ValueError("cap-aware FPM DCP must be recorded for every row or omitted from every row")
        if has_dcp:
            dcp, tp = row["dcp"], row["tp"]
            if type(dcp) is not int or not 0 < dcp <= 0xFFFFFFFF or type(tp) is not int or tp <= 0 or tp % dcp:
                raise ValueError("cap-aware FPM DCP must be a positive integer that divides TP")
        if any(name not in row for name in _TGP_COLUMNS):
            raise ValueError("cap-aware FPM rows require enforced_tgp_cap_mw and nominal_tier_bps")
        cap, tier = (row[name] for name in _TGP_COLUMNS)
        if cap is not None and (
            type(cap) is not int
            or not limits["min_mw"] <= cap <= limits["default_mw"]
            or (cap - limits["min_mw"]) % limits["increment_mw"]
        ):
            raise ValueError(f"FPM row has unsupported enforced TGP cap {cap!r}")
        if tier is not None and (cap is None or type(tier) is not int or not 1 <= tier <= 10_000):
            raise ValueError("FPM row has invalid nominal_tier_bps")
        regime = row.get("kv_seed_regime")
        if regime == "fake_fallback" or (
            (row["workload_kind"] == "decode" or row["total_kv_read_tokens"] > 0) and regime != "real_kv"
        ):
            raise ValueError("cap-aware FPM rows require measured KV provenance")
        key = _tgp_row_key(row)
        if key in keys:
            raise ValueError(f"duplicate cap-aware FPM physical row key: {key}")
        keys.add(key)
    if require_baselines and any(cap and (*identity, 0) not in keys for *identity, cap in keys):
        raise ValueError("capped FPM rows require matching baseline rows")


def _validate_cap_aware_measurement_rows(rows: list[dict[str, Any]]) -> None:
    """Reject rows the commit check and Rust loader would refuse after a replace.

    Cap and power checks still accept a non-positive latency or a non-vLLM
    backend. Sealing those rows makes the previously valid baseline unreadable.
    """
    for row in rows:
        if row.get("backend") != "vllm":
            raise ValueError("cap-aware FPM rows require the vLLM backend")
        latency = row.get("latency_ms")
        if (
            isinstance(latency, bool)
            or not isinstance(latency, int | float)
            or not math.isfinite(latency)
            or latency <= 0
        ):
            raise ValueError("cap-aware FPM rows require finite positive latency_ms")


def _validate_power_schema(metadata: dict[str, Any], schema: Any) -> None:
    """Check a sealed pair before interpreting or republishing power rows."""
    import pyarrow as pa

    cap_aware = metadata.get("measurement_policy") == TGP_MEASUREMENT_POLICY
    if cap_aware:
        if metadata.get("backend") != "vllm" or metadata.get("schema_version") != 8:
            raise ValueError("the cap-aware FPM measurement policy requires schema 8 and vLLM")
        _validate_tgp_limits(metadata.get("tgp_limits"))
        for column in _TGP_COLUMNS:
            if column not in schema.names or not pa.types.is_int32(schema.field(column).type):
                raise ValueError(f"cap-aware FPM {column} must be a nullable Parquet INT32 column")
    elif "tgp_limits" in metadata or set(_TGP_COLUMNS).intersection(schema.names):
        raise ValueError("FPM TGP settings require the cap-aware measurement policy")
    if metadata.get("schema_version") != 8:
        return

    policy = TGP_MEASUREMENT_POLICY if cap_aware else _power_policy(metadata.get("backend"))
    if policy is None or metadata.get("measurement_policy") != policy:
        raise ValueError("schema-8 FPM sidecar measurement_policy must be the power-window policy")
    if not pa.types.is_float64(schema.field("power_w").type):
        raise ValueError("schema-8 FPM power_w must be a nullable Parquet DOUBLE column")


def _validate_power_rows(rows: list[dict[str, Any]], policy: str) -> None:
    for row in rows:
        if row.get("measurement_policy") != policy:
            raise ValueError(f"schema-8 FPM database has rows without measurement_policy={policy!r}")
        power = row.get("power_w")
        if power is not None and (
            isinstance(power, bool) or not isinstance(power, int | float) or not math.isfinite(power) or power <= 0
        ):
            raise ValueError("schema-8 FPM power_w must be null or finite and greater than zero")


def _json_uint(value: Any) -> int | None:
    """Accept a nonnegative integral JSON number the way Rust `json_uint` does.

    Bools are not integers here. An integral float is accepted because the
    loader compares sidecar numbers by value, then the value is saturated to ``u64``.
    """
    if type(value) is int:
        return value if value >= 0 else None
    if type(value) is not float or not math.isfinite(value) or value < 0 or value != math.trunc(value):
        return None
    # `u64::MAX as f64` is 2**64; `f as u64` saturates at u64::MAX.
    if value > 2**64:
        return None
    return min(int(value), 2**64 - 1)


def _declared_prefill_cuda_graph_max_tokens(metadata: dict[str, Any], backend: str) -> int | None:
    """Return the declared vLLM prefill capture limit, or None when the key is absent.

    This is the Rust sidecar contract. Key presence is distinct from JSON null:
    ``dict.get`` collapses both to None, and treating null as absent would drop
    the boundary on republish. A present value must be a positive ``u32`` on vLLM.
    """
    if "prefill_cuda_graph_max_tokens" not in metadata:
        return None
    if backend != "vllm":
        raise ValueError("FPM prefill_cuda_graph_max_tokens requires backend=vllm")
    value = _json_uint(metadata["prefill_cuda_graph_max_tokens"])
    if value is None or value == 0 or value > 0xFFFFFFFF:
        raise ValueError("FPM prefill_cuda_graph_max_tokens must be a positive integer")
    return value


def validate_formal_database_commit(
    parquet_path: Path,
    metadata_path: Path,
    plan: FPMCollectionPlan,
    *,
    expected_attempt_ids: dict[str, str] | None = None,
    reused_cell_ids: tuple[str, ...] = (),
    expected_cell_rows: dict[str, str] | None = None,
    required_cells: tuple[FPMCell, ...] | None = None,
) -> dict[str, Any]:
    """Validate the sealed table and requested cells, returning per-cell row hashes.

    A terminal checkpoint supplies its published row hashes and attempt IDs.
    First-publisher reuse may keep another plan/attempt only for explicitly
    recorded reused cells; their identity and coordinate coverage still apply.
    """

    if not parquet_path.is_file() or not metadata_path.is_file():
        raise ValueError(
            "completed FPM database checkpoint references missing output: "
            f"parquet={parquet_path}, metadata={metadata_path}"
        )
    payload = json.loads(metadata_path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"FPM database commit record must be a mapping: {metadata_path}")
    if payload.get("schema_name") == "aic_fpm_forward_perf" and payload.get("schema_version") == 6:
        raise ValueError(
            "historical schema-6 FPM publications cannot be finalized by this collector; schema 7 or 8 is required. "
            "Preserve the existing artifacts. Automatic migration is unsupported; "
            "use a fresh output directory for any new collection."
        )
    expected = {
        "schema_name": "aic_fpm_forward_perf",
        "system": plan.system,
        "backend": plan.backend,
    }
    mismatches = {
        key: {"actual": payload.get(key), "expected": value}
        for key, value in expected.items()
        if payload.get(key) != value
    }
    # Schema 8 (power) republishes schema-7 pairs; a checkpoint sealed before still validates.
    if payload.get("schema_version") not in (7, 8):
        mismatches["schema_version"] = {"actual": payload.get("schema_version"), "expected": [7, 8]}
    if mismatches:
        raise ValueError(f"FPM database commit record does not match the frozen plan: {mismatches}")
    if payload.get("parquet_sha256") != _sha256(parquet_path):
        raise ValueError(f"FPM database does not match its commit record: {parquet_path}")
    _declared_prefill_cuda_graph_max_tokens(payload, plan.backend)

    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("validating fpm_forward_perf.parquet requires pyarrow") from error
    parquet = pq.ParquetFile(parquet_path)
    required = {
        *_ROW_KEY,
        *_RUN_IDENTITY_FIELDS,
        *(("power_w",) if payload["schema_version"] == 8 else ()),
        *(_CUDA_ROW_COLUMNS if payload.get("measurement_policy") == VLLM_SELFBENCH_CUDA_POLICY else ()),
    }
    missing = sorted(required - set(parquet.schema_arrow.names))
    if missing:
        raise ValueError(f"committed FPM database is missing schema-v{payload['schema_version']} columns: {missing}")
    _validate_power_schema(payload, parquet.schema_arrow)
    row_count = payload.get("row_count")
    if not isinstance(row_count, int) or row_count < 1 or parquet.metadata.num_rows != row_count:
        raise ValueError(
            "FPM database row count does not match its commit record: "
            f"parquet={parquet.metadata.num_rows}, metadata={row_count!r}"
        )
    rows = parquet.read().to_pylist()
    _validate_median_publication(payload, rows, plan.backend)
    _validate_cuda_publication(payload, rows, plan.backend)
    _validate_committed_clock(payload, plan)
    if payload["schema_version"] == 8:
        _validate_power_rows(rows, payload["measurement_policy"])
    tgp_limits = payload.get("tgp_limits")
    if tgp_limits is not None:
        _validate_tgp_rows(rows, tgp_limits, require_baselines=True)
    _validate_kv_seed_classification(payload, rows)
    identities = _run_identities_by_cell(rows, source="committed")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["cell_id"], []).append(row)
    cells = plan.cells if required_cells is None else required_cells
    if expected_cell_rows is not None and not isinstance(expected_cell_rows, dict):
        raise TypeError("FPM checkpoint cell row hashes must be a mapping")
    required_ids = {cell.cell_id for cell in cells}
    if set(reused_cell_ids) - required_ids:
        raise ValueError("FPM first-publisher reuse names cells outside the frozen plan")
    explicit_json = getattr(plan.options, "benchmark_points_json", None)
    explicit = json.loads(explicit_json) if explicit_json is not None else None
    cell_rows = {}
    for cell in cells:
        selected = grouped.get(cell.cell_id, [])
        if not selected:
            raise ValueError(f"committed FPM database does not cover required cell {cell.cell_id}")
        if (
            plan.backend == "vllm"
            and cell.glm_producer_digests is not None
            and payload.get("measurement_policy") != VLLM_PREFIX_SEED_MEDIAN_POLICY
        ):
            raise ValueError(f"committed FPM measurement_policy differs from the GLM producer cell: {cell.cell_id}")
        expected_identity = {
            "model_path": plan.model_path,
            "system": plan.system,
            "backend": plan.backend,
            "backend_version": payload.get("backend_version"),
            "weight_quantization": cell.weight_quantization,
            "gemm_quant_mode": cell.gemm_quant_mode,
            "moe_quant_mode": cell.moe_quant_mode,
            "fmha_quant_mode": cell.fmha_quant_mode,
            "comm_quant_mode": cell.comm_quant_mode,
            "fmha_resolution": cell.fmha_resolution,
            "kv_cache_dtype": cell.kv_cache_dtype,
            "parallel_strategy": cell.parallel_strategy,
            "workload_kind": cell.workload_kind,
            "partition_policy": "balanced_v1",
            **{name: getattr(cell.topology, name) for name in ("tp", "pp", "dp", "moe_tp", "moe_ep", "cp")},
            **backend_identity_columns(cell.backend_policy),
            **dict(zip(EXECUTION_COLUMNS, cell.execution_identity, strict=True)),
        }
        if cell.input_text_sha256:
            expected_identity["input_text_sha256"] = cell.input_text_sha256
        for row in selected:
            if any(row.get(key) != value for key, value in expected_identity.items()):
                raise ValueError(f"committed FPM cell identity differs from frozen plan: {cell.cell_id}")
            latency = row.get("latency_ms")
            if (
                isinstance(latency, bool)
                or not isinstance(latency, int | float)
                or not math.isfinite(latency)
                or latency <= 0
            ):
                raise ValueError(f"committed FPM cell has an invalid latency: {cell.cell_id}")
        if cell.cell_id not in reused_cell_ids:
            if identities[cell.cell_id][0] != plan.sha256:
                raise ValueError(f"committed FPM cell has a different source plan: {cell.cell_id}")
            if expected_attempt_ids is not None and identities[cell.cell_id][1] != expected_attempt_ids.get(
                cell.cell_id
            ):
                raise ValueError(f"committed FPM cell has a different Collector attempt: {cell.cell_id}")
        baselines = [row for row in selected if row.get("enforced_tgp_cap_mw") is None]
        coordinates = {
            (row["batch_size"], row["total_prefill_tokens"], row["total_kv_read_tokens"]) for row in baselines
        }
        # Cap-aware rows already passed physical-key validation, which includes DCP.
        if tgp_limits is None and len(coordinates) != len(baselines):
            raise ValueError(f"committed FPM cell contains duplicate coordinates: {cell.cell_id}")
        # New checkpoints bind the actually achieved native coordinates,
        # including legal context clamping. Legacy explicit checkpoints and
        # first-publisher reuse must prove requested coverage from the table.
        # Recorded DCP values are separate lookup identities, so a reused
        # cap-aware cell must cover the request inside one DCP group. The
        # comparison stays on the three workload coordinates.
        if explicit is not None and (
            cell.cell_id in reused_cell_ids or (expected_attempt_ids is not None and expected_cell_rows is None)
        ):
            requested = {
                (point["batch_size"], point.get("total_prefill_tokens", 0), point["total_kv_read_tokens"])
                for point in explicit[cell.workload_kind]
            }
            if cell.workload_kind == "decode" and cell.point_source == POINT_SOURCE_AISIM_VLLM:
                # AISim's launcher publishes a decode point at the context that its step measures.
                requested = {(batch, new, steady_decode_tokens(batch, total)) for batch, new, total in requested}
            if tgp_limits is not None and baselines and "dcp" in baselines[0]:
                groups: dict[Any, set[tuple[Any, ...]]] = {}
                for row in baselines:
                    groups.setdefault(row["dcp"], set()).add(
                        (row["batch_size"], row["total_prefill_tokens"], row["total_kv_read_tokens"])
                    )
                covered = any(requested <= group for group in groups.values())
            else:
                covered = requested <= coordinates
            if not covered:
                raise ValueError(f"committed FPM cell does not cover requested coordinates: {cell.cell_id}")
        # A null power_w is the column a schema-8 republish adds to older rows;
        # omitting it keeps cell digests sealed before that republish valid.
        canonical_rows = sorted(
            json.dumps(
                {key: value for key, value in row.items() if key != "power_w" or value is not None},
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            for row in selected
        )
        digest = hashlib.sha256("\n".join(canonical_rows).encode()).hexdigest()
        if expected_cell_rows is not None and expected_cell_rows.get(cell.cell_id) != digest:
            raise ValueError(f"committed FPM cell differs from its published checkpoint rows: {cell.cell_id}")
        if expected_attempt_ids is not None and expected_cell_rows is None and explicit is None:
            raise ValueError("terminal FPM checkpoint has no sealed cell coverage; raw artifacts must be revalidated")
        cell_rows[cell.cell_id] = digest
    return {**payload, "cell_rows": cell_rows}


def _curated_systems_root() -> Path:
    """The data tree the SDK's default systems path actually reads.

    Resolved through the same package the SDK's ``--systems-paths default``
    resolves to (``aisim_core``), so default publications land where
    the fpm forward-model consumer looks regardless of how the package is
    installed. In a repo checkout this is the aic-core tree (which
    src/aisim_core/systems symlinks to); in an installed environment it is
    the site-packages tree the SDK reads.
    """
    from importlib import resources

    return Path(os.fspath(resources.files("aisim_core") / "systems" / "data"))


# The SDK's reuse/partial markers declare a version without holding measured
# data; a version dir counts as measured evidence only when it holds at least
# one real perf file beyond these (mirrors perf_database's marker set).
_CURATED_VERSION_MARKER_FILES = frozenset(
    {"reuse.yaml", "SHARED_LAYER_REUSE.txt", "collection_meta.yaml", "INCOMPLETE.txt"}
)


def _family_version_dir_is_partial(version_dir: Path) -> bool:
    """Mirror the SDK's partial veto (_database_version_dir_is_declared): a
    version dir mid-collection — any table with status partial, or the legacy
    INCOMPLETE marker — is undeclared to version discovery no matter how many
    perf files it holds, so it must not count as curated evidence either. An
    unreadable collection_meta.yaml fails closed: declaredness cannot be
    proven from it."""
    if (version_dir / "INCOMPLETE.txt").is_file():
        return True
    meta_path = version_dir / "collection_meta.yaml"
    if not meta_path.is_file():
        return False
    try:
        meta = yaml.safe_load(meta_path.read_text())
    except Exception:
        return True
    tables = meta.get("tables") if isinstance(meta, dict) else None
    if not isinstance(tables, dict):
        return False
    return any(isinstance(table, dict) and table.get("status") == "partial" for table in tables.values())


def _version_has_curated_measurements(systems_root: Path, system: str, backend: str, version: str) -> bool:
    """True when an existing curated family dir holds measured data for version.

    The SDK's version discovery treats ANY populated version directory under
    the curated tree as a declared database version, so materializing
    <system>/<backend>/<version> for a version nothing else declares would
    make get_latest_database_version return a dataless version and poison
    every later default-version resolution for this system. Evidence therefore
    mirrors the SDK's own declaredness: dot-prefixed dirs are invisible to
    discovery, marker files declare without measuring, and partial
    (mid-collection) dirs are vetoed outright — so marker-only and
    partial-only versions stay excluded from default-version resolution
    exactly as they were before an FPM publication.
    """
    system_dir = systems_root / system
    if not system_dir.is_dir():
        return False
    for family_dir in system_dir.iterdir():
        if family_dir.name.startswith("."):
            continue
        candidate = family_dir / backend / version
        if not candidate.is_dir() or _family_version_dir_is_partial(candidate):
            continue
        for entry in candidate.iterdir():
            if entry.is_file() and not entry.name.startswith(".") and entry.name not in _CURATED_VERSION_MARKER_FILES:
                return True
    return False


@contextmanager
def _publication_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _temporary_path(destination: Path) -> Path:
    descriptor, raw_path = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(descriptor)
    return Path(raw_path)


def write_formal_database(
    plan: FPMCollectionPlan,
    rows: list[dict[str, Any]],
    *,
    systems_root: Path | None = None,
    tgp_limits: dict[str, int] | None = None,
) -> tuple[Path, Path, tuple[str, ...]]:
    """Atomically merge conflict-free native-grid rows into the AIC data tree.

    Returns ``(parquet_path, metadata_path, skipped_cells)``.
    ``skipped_cells`` implements first-publisher-wins: cells whose cell_id is
    already published under a different run identity are dropped from this
    publication (loudly) instead of failing the whole merge - published rows
    are sha-sealed evidence and are never overwritten or mixed, while the
    incoming plan's non-overlapping cells still land.
    """

    if not rows:
        raise ValueError("refusing to write an empty FPM database")
    cap_aware = tgp_limits is not None
    if cap_aware:
        if plan.backend != "vllm":
            raise ValueError("the cap-aware FPM measurement policy requires vLLM")
        _validate_tgp_limits(tgp_limits)
        if any(row.get("measurement_policy") == VLLM_SELFBENCH_CUDA_POLICY for row in rows):
            raise ValueError(
                f"GPU-timed FPM rows cannot be published with tgp_limits: {VLLM_SELFBENCH_CUDA_POLICY!r} is a "
                f"latency-only policy of schema 7, and a cap-aware pair holds {TGP_MEASUREMENT_POLICY!r} in schema 8"
            )
        _validate_tgp_rows(rows, tgp_limits, require_baselines=False)
        rows = [dict(row, power_w=row.get("power_w")) for row in rows]
        _validate_power_rows(rows, TGP_MEASUREMENT_POLICY)
    elif any(
        row.get("measurement_policy") == TGP_MEASUREMENT_POLICY or set(_TGP_COLUMNS).intersection(row) for row in rows
    ):
        raise ValueError("cap-aware FPM publication requires tgp_limits")
    incoming_identities = _run_identities_by_cell(rows, source="incoming")
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("writing fpm_forward_perf.parquet requires pyarrow") from error

    versions = {str(row.get("backend_version") or "") for row in rows}
    if len(versions) != 1 or not next(iter(versions)):
        raise ValueError(f"FPM rows must contain one non-empty runtime backend_version, got {sorted(versions)!r}")
    version = next(iter(versions))
    # A label may be custom text; preserve it exactly while preventing paths.
    if version in {".", ".."} or any(c.isspace() for c in version) or any(c in version for c in ("/", "\\", "\x00")):
        raise ValueError(f"backend_version {version!r} is not a safe database directory name")
    curated_root = systems_root is None
    if systems_root is None:
        systems_root = _curated_systems_root()
    # The FPM parquet's agreed consumer location is <system>/<backend>/<version>
    # (the fpm forward-model loader reads exactly this path); the guard below
    # keeps that from introducing versions the curated tree does not measure.
    destination = systems_root / plan.system / plan.backend / version
    if curated_root and not _version_has_curated_measurements(systems_root, plan.system, plan.backend, version):
        raise ValueError(
            f"pod-reported backend_version {version!r} is not a curated AIC database version for "
            f"{plan.system}/{plan.backend}: no <family>/{plan.backend}/{version} directory with "
            f"measured data exists under {systems_root / plan.system}. Publish against a curated "
            "version or pass --fpm-database-root to write into an explicit tree"
        )
    try:
        destination.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        if not curated_root:
            raise
        raise ValueError(
            f"cannot create the default curated FPM publication directory {destination}: {error}. "
            "The tree the SDK reads by default is not writable here; pass --fpm-database-root to "
            "publish into an explicit tree"
        ) from error
    parquet_path = destination / "fpm_forward_perf.parquet"
    metadata_path = destination / "fpm_forward_perf.metadata.json"

    lock_path = destination / ".fpm_forward_perf.lock"
    with _publication_lock(lock_path):
        merged = []
        prefill_graph_limit = None
        committed_policy = committed_scope = None
        if parquet_path.exists():
            # The metadata sidecar is the commit record of the last successful
            # publication: refuse to merge onto a parquet whose bytes it does
            # not vouch for (partial write, manual edit, or a foreign file).
            if not metadata_path.exists():
                raise ValueError(f"existing FPM database has no commit record; refusing to merge: {parquet_path}")
            committed = json.loads(metadata_path.read_text())
            if committed.get("parquet_sha256") != _sha256(parquet_path):
                raise ValueError(f"existing FPM database does not match its commit record: {parquet_path}")
            table = pq.read_table(parquet_path)
            # The merge below indexes every _ROW_KEY and run-identity column,
            # so the gate must require exactly that set: a narrower hand-picked
            # list turns schema drift into a bare KeyError instead of this
            # actionable error, and silently rots when _ROW_KEY grows.
            required = {*_ROW_KEY, *_RUN_IDENTITY_FIELDS}
            if committed.get("schema_version") == 6:
                required -= set(EXECUTION_COLUMNS)
            elif committed.get("schema_version") == 8:
                required.add("power_w")
            elif committed.get("schema_version") != 7:
                raise ValueError("existing FPM database has unsupported schema version")
            committed_policy = committed.get("measurement_policy")
            committed_scope = committed.get("timing_scope")
            if committed_policy == VLLM_SELFBENCH_CUDA_POLICY:
                required.update(_CUDA_ROW_COLUMNS)
            missing = sorted(required - set(table.column_names))
            if missing:
                raise ValueError(
                    "existing FPM database does not satisfy the attempt-bound schema-v7/v8 row-key "
                    f"contract (missing columns: {missing}); publish to a clean destination: {parquet_path}"
                )
            _validate_power_schema(committed, table.schema)
            if committed.get("tgp_limits") != tgp_limits:
                raise ValueError(
                    "cannot merge FPM profiles with different TGP contracts; publish to a clean destination"
                )
            # Reject a malformed limit before either published file is replaced.
            prefill_graph_limit = _declared_prefill_cuda_graph_max_tokens(committed, plan.backend)
            existing_rows = table.to_pylist()
            if cap_aware:
                _validate_tgp_rows(existing_rows, tgp_limits, require_baselines=True)
            _validate_median_publication(committed, existing_rows, plan.backend)
            _validate_cuda_publication(committed, existing_rows, plan.backend)
            if committed.get("schema_version") == 8:
                _validate_power_rows(existing_rows, committed["measurement_policy"])
            _validate_kv_seed_classification(committed, existing_rows)
            if committed.get("schema_version") == 6:
                for row in existing_rows:
                    row.update(zip(EXECUTION_COLUMNS, LEGACY_EXECUTION_IDENTITY, strict=True))
            merged.extend(existing_rows)
        existing_versions = {str(row.get("backend_version") or "") for row in merged}
        if existing_versions and existing_versions != {version}:
            raise ValueError(
                f"existing FPM database runtime version mismatch: actual={sorted(existing_versions)!r} "
                f"expected={version!r}"
            )
        existing_identities = _run_identities_by_cell(merged, source="existing")
        skipped_cells: list[str] = []
        for cell_id, incoming_identity in sorted(incoming_identities.items()):
            existing_identity = existing_identities.get(cell_id)
            if existing_identity is not None and existing_identity != incoming_identity:
                skipped_cells.append(cell_id)
                logger.warning(
                    "fpm_forward: cell_id=%s is already published under a different run identity "
                    "(existing=%s, incoming=%s); first publisher wins - skipping this cell's rows",
                    cell_id,
                    existing_identity,
                    incoming_identity,
                )
        policies = {row.get("measurement_policy") for row in [*merged, *rows]}
        median = next((policy for policy in _MEDIAN_PROTOCOLS if policy in policies), None)
        # The loader reads the measurement policy of the sidecar, and the self-benchmark CUDA policy binds every row
        # to the GPU time of the model step. Refuse the other clock before anything is written and before a cell
        # that is already published is skipped: the existing pair stays as committed.
        cuda_timed = VLLM_SELFBENCH_CUDA_POLICY in policies
        # The rule is one of the timing scope, not of this one policy name: a published pair whose sidecar names
        # the scope of a model step holds the rows of its own policy alone, whichever policy of that scope it is.
        # Rows of any other policy would be merged under a rewritten sidecar that names no scope, and the loader
        # would then read the model-step rows of the pair as rows of the scheduler's wall time.
        scope_bound = committed_scope == GPU_TIMING_SCOPE
        # A pair of a power window or of a median policy takes no row of a self-benchmark backend that measures no
        # power: it collects under neither policy on any clock and has no option that does, so the advice of the
        # refusals below would not help. A sidecar policy that is no string names neither, and it is not looked
        # up: a JSON list or object cannot be hashed.
        from .selfbench_registry import plan_backend

        selfbench = plan_backend(plan)
        no_policy_of_this_producer = (
            selfbench is not None
            and selfbench.power_measurement_policy is None
            and isinstance(committed_policy, str)
            and (committed_policy in _power_policies() or committed_policy in _MEDIAN_PROTOCOLS)
        )
        # The rows are held against the sidecar policy as a list: no set holds a sidecar policy that is a JSON
        # list or object, and such a policy is the policy of no row.
        if (cuda_timed and policies != {VLLM_SELFBENCH_CUDA_POLICY}) or (
            (scope_bound or no_policy_of_this_producer) and list(policies) != [committed_policy]
        ):
            # A configuration that the other producer has published is refused by name: no clock adds it.
            _refuse_other_producer_cells(plan, merged, rows, parquet_path)
            published_cells = {row.get("cell_id") for row in merged}
            raise ValueError(
                _mixed_clock_refusal(
                    merged,
                    rows,
                    sidecar_policy=committed_policy,
                    path=parquet_path,
                    # The clock of the pair adds the cells that the pair does not hold, and no other.
                    clock_option=getattr(getattr(plan, "options", None), "timing_source", None) is not None
                    and any(row.get("cell_id") not in published_cells for row in rows),
                )
            )
        if skipped_cells:
            skipped_set = set(skipped_cells)
            rows = [row for row in rows if row.get("cell_id") not in skipped_set]
            # A median collection also requires its reused cells to follow the same protocol.
            if not median:
                policies = {row.get("measurement_policy") for row in [*merged, *rows]}
        _refuse_other_producer_cells(plan, merged, rows, parquet_path)
        # Schema 8 binds every row to the power-window policy, so one pair
        # cannot hold power-window and latency-only rows. Refuse the merge
        # before anything is written; the existing pair stays as committed.
        policy = TGP_MEASUREMENT_POLICY if cap_aware else _power_policy(plan.backend)
        powered = cap_aware or bool(policies.intersection(_power_policies()))
        if powered and (policy is None or policies != {policy}):
            raise ValueError(
                "cannot mix power-window and latency-only FPM rows in one database: schema 8 requires every "
                f"row to carry measurement_policy={policy!r}. Publish to a clean "
                f"destination, or collect every cell with the same --fpm-measure-power setting: {parquet_path}"
            )
        # The loader reads the measurement policy of the sidecar, and the median policy binds every row to it.
        if median and policies != {median}:
            raise ValueError(
                "cannot mix GLM-5.3-Flash producer rows and other FPM rows in one database: the sidecar holds one "
                f"measurement_policy, and {median!r} binds every row. Publish to a clean "
                f"destination: {parquet_path}"
            )
        if not rows:
            logger.warning(
                "fpm_forward: every incoming cell is already published under a different run "
                "identity; database left unchanged"
            )
            return parquet_path, metadata_path, tuple(skipped_cells)
        # The sidecar declares one capture limit for every prefill row. The plan hash covers the capture
        # settings, so prefill rows of another plan cannot be assumed to share it.
        if prefill_graph_limit is not None:
            published, incoming = (
                {row["source_plan_sha256"] for row in group if row["workload_kind"] == "prefill"}
                for group in (merged, rows)
            )
            if not incoming <= published:
                raise ValueError(
                    "cannot merge prefill rows from another collection plan into an FPM profile that declares "
                    f"prefill_cuda_graph_max_tokens={prefill_graph_limit}. Publish to a clean destination: "
                    f"{parquet_path}"
                )
        if powered:
            for row in [*merged, *rows]:
                row.setdefault("power_w", None)
            _validate_power_rows(rows, policy)

        def row_key(row: dict[str, Any]) -> tuple:
            return _tgp_row_key(row) if cap_aware else tuple(row[name] for name in _ROW_KEY)

        index = {row_key(row): row for row in merged}
        if len(index) != len(merged):
            raise ValueError(f"existing FPM database contains duplicate physical keys: {parquet_path}")
        for row in rows:
            key = row_key(row)
            existing = index.get(key)
            if existing is not None:
                if existing != row:
                    raise ValueError(f"conflicting FPM database row for key={key}")
                continue
            index[key] = row
            merged.append(row)
        merged.sort(key=row_key)
        if cap_aware:
            _validate_tgp_rows(merged, tgp_limits, require_baselines=True)
            _validate_cap_aware_measurement_rows(merged)

        # Additive schema evolution: rows merged from a parquet written before
        # kv_seed_regime existed lack the key, and pyarrow's from_pylist
        # derives its schema from the first rows -- without normalization the
        # new column silently vanishes from the merged file. Old rows publish
        # as null instead.
        for row in merged:
            row.setdefault("kv_seed_regime", None)
            for field in (
                "input_text_sha256",
                "input_token_ids_sha256",
                "input_tokenizer_revision",
                "runtime_backend_version",
            ):
                row.setdefault(field, None)

        temporary = _temporary_path(parquet_path)
        temporary_metadata = _temporary_path(metadata_path)
        try:
            table = pa.Table.from_pylist(merged)
            if powered:
                # The loader requires a DOUBLE column; an all-null column would infer the null type.
                column = table.schema.get_field_index("power_w")
                if pa.types.is_null(table.schema.field(column).type):
                    table = table.set_column(
                        column, pa.field("power_w", pa.float64()), pa.nulls(table.num_rows, type=pa.float64())
                    )
                elif not pa.types.is_float64(table.schema.field(column).type):
                    raise ValueError("schema-8 FPM power_w must be a nullable Parquet DOUBLE column")
            if cap_aware:
                for name in _TGP_COLUMNS:
                    index = table.schema.get_field_index(name)
                    table = table.set_column(index, pa.field(name, pa.int32()), table[name].cast(pa.int32()))
            pq.write_table(table, temporary, compression="zstd")
            metadata = {
                "schema_name": "aic_fpm_forward_perf",
                "schema_version": 8 if powered else 7,
                "coordinate_system": "iteration_totals_balanced_v1",
                "measurement_policy": (
                    median
                    or (VLLM_SELFBENCH_CUDA_POLICY if cuda_timed else None)
                    or (policy if powered else SINGLE_SAMPLE_MEASUREMENT_POLICY)
                ),
                **({"timing_scope": GPU_TIMING_SCOPE} if cuda_timed else {}),
                "warmup_repeats": GLM_PRODUCER_PROTOCOL["warmup_repeats"] if median else 0,
                "measurement_repeats": GLM_PRODUCER_PROTOCOL["measurement_repeats"] if median else 1,
                "row_count": len(merged),
                "parquet_sha256": _sha256(temporary),
                "source_plan_sha256": sorted({str(row["source_plan_sha256"]) for row in merged}),
                "collector_attempt_ids": sorted({str(row["collector_attempt_id"]) for row in merged}),
                "runtime_run_ids": sorted({str(row["runtime_run_id"]) for row in merged}),
                "runtime_grid_digests": sorted({str(row["runtime_grid_digest"]) for row in merged}),
                "aic_revision": plan.aic_revision,
                "model_paths": sorted({str(row["model_path"]) for row in merged}),
                "system": plan.system,
                "backend": plan.backend,
                "backend_version": version,
            }
            if cap_aware:
                metadata["tgp_limits"] = tgp_limits
            if prefill_graph_limit is not None:
                metadata["prefill_cuda_graph_max_tokens"] = prefill_graph_limit
            _validate_median_publication(metadata, merged, plan.backend)
            _validate_cuda_publication(metadata, merged, plan.backend)
            dense_cells = sorted(
                {
                    row["cell_id"]
                    for row in merged
                    if row.get("kv_seed_regime") == "skip:dense_model_content_insensitive"
                }
            )
            if dense_cells:
                metadata["kv_seed_classification"] = {"policy": "dense_full_attention_v1", "cells": dense_cells}
            temporary_metadata.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
            os.replace(temporary, parquet_path)
            # Metadata is the commit record: readers must validate its parquet
            # digest and ignore an unmatched pair after an interrupted writer.
            os.replace(temporary_metadata, metadata_path)
        finally:
            temporary.unlink(missing_ok=True)
            temporary_metadata.unlink(missing_ok=True)
    return parquet_path, metadata_path, tuple(skipped_cells)
