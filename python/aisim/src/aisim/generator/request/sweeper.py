# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lower a ranked AISim Sweeper candidate into ``GeneratorRequest``.

The Sweeper owns search and ranking. The generator owns deterministic lowering
and artifact rendering. This module is the deliberately small boundary between
those components: it consumes the public, JSON-shaped candidate contract and
does not import Sweeper or Dynamo implementation types.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass, replace
from pathlib import Path
from typing import Any

from packaging.version import InvalidVersion, Version

from ..context_parallel import ContextParallelUnsupportedError, context_parallel_params
from ..utils import vllm_dsa_kv_cache_dtype
from .schema import (
    BackendSpec,
    EmitTargets,
    GeneratorRequest,
    ModelFacts,
    ModelSpec,
    Overrides,
    Platform,
    RoleSizing,
    SlaSpec,
    Topology,
)


class SweeperCandidateError(ValueError):
    """A candidate cannot be represented faithfully by the generator."""


_DEFAULT_GPU_MEMORY_UTILIZATION = {
    "sglang": 0.88,
    "trtllm": 0.9,
    "vllm": 0.9,
}


def _as_mapping(value: Any, *, label: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        if isinstance(dumped, Mapping):
            return copy.deepcopy(dict(dumped))
    if is_dataclass(value) and not isinstance(value, type):
        dumped = asdict(value)
        if isinstance(dumped, Mapping):
            return copy.deepcopy(dict(dumped))
    raise SweeperCandidateError(f"{label} must be a mapping or a serializable model")


def _required_text(config: Mapping[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SweeperCandidateError(f"candidate.config.{key} is required")
    return value.strip()


def _role_hardware_sku(config: Mapping[str, Any], role: str, *, fallback: str) -> str:
    key = f"{role}_hardware_sku"
    value = config.get(key)
    if value is None:
        return fallback
    if not isinstance(value, str) or not value.strip():
        raise SweeperCandidateError(f"candidate.config.{key} must be nonempty when provided")
    return value.strip()


def _positive_int(value: Any, *, path: str) -> int:
    if isinstance(value, bool):
        raise SweeperCandidateError(f"{path} must be a positive integer")
    try:
        normalized = int(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise SweeperCandidateError(f"{path} must be a positive integer") from exc
    if normalized <= 0 or normalized != value:
        raise SweeperCandidateError(f"{path} must be a positive integer")
    return normalized


def _positive_float(value: Any, *, path: str) -> float:
    if isinstance(value, bool):
        raise SweeperCandidateError(f"{path} must be a positive number")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise SweeperCandidateError(f"{path} must be a positive number") from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise SweeperCandidateError(f"{path} must be a positive number")
    return normalized


def _flatten_overrides(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """Accept CLI-shaped nested sections or the request's flat raw form."""

    raw: dict[str, Any] = {}
    for key, value in (overrides or {}).items():
        if isinstance(value, Mapping) and "." not in key:
            for child_key, child_value in value.items():
                raw[f"{key}.{child_key}"] = copy.deepcopy(child_value)
        else:
            raw[key] = copy.deepcopy(value)
    return raw


def _role_model_config(config: Mapping[str, Any], role: str) -> dict[str, Any]:
    """Prefer the evaluated role's identity to the unresolved search inputs."""
    estimators = _as_mapping(config.get("forward_pass_estimators"), label="candidate.config.forward_pass_estimators")
    if role not in estimators:
        path = f"candidate.config.{role}_timing_model"
        timing = _as_mapping(config.get(f"{role}_timing_model"), label=path)
        if timing.get("type") == "external" and timing.get("provider") in {"aic", "ais"}:
            resolved = _as_mapping(timing.get("config"), label=f"{path}.config")
            if not resolved:
                raise SweeperCandidateError(f"{path}.config is required")
            return resolved
        # Global roots are fallback inputs, not an evaluated estimator's roots.
        # Normalize this fallback so they cannot shadow the role's own paths.
        return {**config, "systems_paths": config.get(f"{role}_systems_paths") or config.get("systems_paths")}
    path = f"candidate.config.forward_pass_estimators.{role}"
    estimator = _as_mapping(estimators.get(role), label=path)
    resolved = _as_mapping(estimator.get("config"), label=f"{path}.config")
    if not resolved:
        raise SweeperCandidateError(f"{path}.config is required")
    return resolved


def _role_systems_paths(
    config: Mapping[str, Any], model_config: Mapping[str, Any], role: str
) -> str | list[str] | None:
    return (
        model_config.get("systems_paths")
        or model_config.get("systems_path")
        or config.get(f"{role}_systems_paths")
        or config.get("systems_paths")
    )


def _role_deployment_config(config: Mapping[str, Any], role: str, *, hardware_sku: str) -> tuple[dict[str, Any], str]:
    """Resolve precision and serving version from the evaluated role's deployment."""
    model_config = _role_model_config(config, role)
    if model_config.get("backend", config["backend"]) != config["backend"]:
        raise SweeperCandidateError(
            f"{role}: evaluated timing backend {model_config['backend']!r} "
            f"differs from deployment target {config['backend']!r}"
        )
    # Replay inherits the deployment pin before canonicalizing external timing.
    # Retain it for estimator selection too, not just serving-version checks.
    if model_config.get("backend_version") is None:
        model_config["backend_version"] = config["backend_version"]
    # Match Replay's native timing identity spellings before selecting a row.
    for alias, canonical in (
        ("model_path", "model"),
        ("tp_size", "tp"),
        ("pp_size", "pp"),
        ("attention_dp_size", "attention_dp"),
    ):
        if alias in model_config:
            if canonical in model_config:
                raise SweeperCandidateError(f"{role}: specify only one of {canonical} and {alias}")
            model_config[canonical] = model_config.pop(alias)
    # Native timing accepts both spellings for one field. Normalize before
    # profile override validation as well as runtime capability checks.
    if "kv_cache_dtype" in model_config:
        if "kvcache_quant_mode" in model_config:
            raise SweeperCandidateError(f"{role}: specify only one of kv_cache_dtype and kvcache_quant_mode")
        model_config["kvcache_quant_mode"] = model_config.pop("kv_cache_dtype")
    if "gemm_dtype" in model_config:
        alias = model_config.pop("gemm_dtype")
        canonical = model_config.get("gemm_quant_mode")
        # Replay admits a null spelling or equal, case-insensitive aliases.
        if alias is not None and canonical is not None and str(alias).lower() != str(canonical).lower():
            raise SweeperCandidateError(f"{role}: conflicting timing aliases gemm_quant_mode and gemm_dtype")
        if canonical is None:
            model_config["gemm_quant_mode"] = alias
    if (model_config.get("estimator_config") or {}).get("state_snapshot") and model_config.get(
        "fpm_profile", config.get("fpm_profile")
    ) is None:
        from aisim.runner import canonical_performance_config
        from aisim_core.sdk import RustForwardPassPerfModel

        try:
            timing_input = {
                "model": config["model_name"],
                "system": hardware_sku,
                "backend": config["backend"],
                **model_config,
            }
            # Normalization validates before restoring owned fields. Retain
            # the source pin for construction, when its profile is available.
            checkpoint_source = timing_input.pop("fpm_checkpoint_source", None)
            canonical = canonical_performance_config(
                timing_input,
                worker_type="aggregated" if role == "agg" else role,
            )
            if checkpoint_source is not None:
                canonical["fpm_checkpoint_source"] = checkpoint_source
            # Rust verifies the snapshot and restores its owned profile and
            # precision. Reading the manifest alone would skip that contract.
            model = RustForwardPassPerfModel.best_available(canonical)
            try:
                model_config = model.diagnostics()["provenance"]["config"]
            finally:
                model.close()
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            raise SweeperCandidateError(f"{role}: could not restore the evaluated timing snapshot: {exc}") from exc
    version = model_config.get("backend_version") or config["backend_version"]
    profile_value = model_config.get("fpm_profile", config.get("fpm_profile"))
    if profile_value is None and version == "unknown":
        # Regression identities can leave the serving version unspecified.
        version = config["backend_version"]
    if profile_value is not None:
        from aisim_core.sdk.fpm_profile import _load_fpm_timing_profile

        prefix = "" if role == "agg" else f"{role}_"
        target_dcp = _positive_int(config.get(f"{prefix}dcp", 1), path=f"candidate.config.{prefix}dcp")
        timing_dcp = model_config.get("dcp")
        if timing_dcp is not None and timing_dcp != target_dcp:
            raise SweeperCandidateError(f"{role}: evaluated FPM dcp {timing_dcp} differs from target dcp {target_dcp}")
        # FPM's deployment identity currently has no decode-CP coordinate.
        if target_dcp > 1:
            raise SweeperCandidateError(f"{role}: FPM profiles cannot represent deployment dcp > 1")
        try:
            target_identity = {
                "model": config["model_name"],
                "system": hardware_sku,
                "backend": config["backend"],
                "tp": config[f"{prefix}tp"],
                "pp": config[f"{prefix}pp"],
                "attention_dp": config[f"{prefix}attention_dp"],
                "moe_tp_size": config[f"{prefix}moe_tp"],
                "moe_ep_size": config[f"{prefix}moe_ep"],
                "cp_size": config.get(f"{prefix}cp", 1),
                "worker_type": "aggregated" if role == "agg" else role,
            }
            # Replay uses the timing config's complete canonical identity, not
            # just its version. Never switch to a different target profile row.
            identity = {key: model_config.get(key, value) for key, value in target_identity.items()}
            timing = config.get(f"{role}_timing_model") or {}
            if (
                role not in (config.get("forward_pass_estimators") or {})
                and timing.get("type") == "external"
                and timing.get("provider") in {"aic", "ais"}
            ):
                # These are defaults of the external timing configuration,
                # independent of the deployment geometry. In particular,
                # omitted MoE widths select size 1 even for a dense TP>1 model.
                from aisim_core.sdk import ForwardPassPerfModelConfig

                defaults = ForwardPassPerfModelConfig(
                    model=identity["model"],
                    system=identity["system"],
                    backend=identity["backend"],
                    worker_type=identity["worker_type"],
                )
                for key in ("tp", "pp", "attention_dp", "moe_tp_size", "moe_ep_size", "cp_size"):
                    identity[key] = model_config.get(key, getattr(defaults, key))
            # The public timing serializer uses null for disabled prefill CP;
            # Replay prices that identity with one context-parallel rank.
            if identity["cp_size"] is None:
                identity["cp_size"] = 1
            deployment = _load_fpm_timing_profile(profile_value).select(
                model=identity["model"],
                system=identity["system"],
                backend=identity["backend"],
                backend_version=version,
                tp_size=identity["tp"],
                pp_size=identity["pp"],
                attention_dp_size=identity["attention_dp"],
                moe_tp_size=identity["moe_tp_size"],
                moe_ep_size=identity["moe_ep_size"],
                cp_size=identity["cp_size"],
                worker_type=identity["worker_type"],
            )
            # Nullable MoE dimensions select the profile's canonical size 1.
            identity.update(moe_tp_size=deployment.moe_tp, moe_ep_size=deployment.moe_ep)
            if identity != target_identity:
                raise SweeperCandidateError(
                    f"{role}: evaluated FPM identity {identity} does not describe deployment target {target_identity}"
                )
            modes = deployment.quantization_kwargs()
            deployment.validate_overrides(**{key: model_config.get(key) for key in modes})
            # Timing admission permits pending resources on other topologies.
            # Only the evaluated deployment must be ready for export.
            memory = deployment.require_resources().runtime_memory
        except (KeyError, TypeError, ValueError) as exc:
            raise SweeperCandidateError(f"{role}: could not select the evaluated FPM deployment: {exc}") from exc
        # External timing configs need not repeat the profile's precision.
        # Use the same selected deployment for runtime and dtype checks.
        model_config.update(modes)
        # Historical profiles without observed version evidence use their
        # literal release coordinate, as in support.plan's runtime selection.
        if memory is not None and memory.runtime_framework_version is not None:
            version = memory.runtime_framework_version
    elif version in {"current", "previous", "next"}:
        from aisim_core.sdk.perf_database import resolve_deployment_systems_paths, resolve_query_version

        try:
            version = resolve_query_version(
                model_config.get("system", hardware_sku),
                config["backend"],
                version,
                systems_paths=resolve_deployment_systems_paths(_role_systems_paths(config, model_config, role)),
            )
        except ValueError as exc:
            raise SweeperCandidateError(f"{role}: could not resolve the serving runtime version: {exc}") from exc
    try:
        return model_config, str(Version(version))
    except (InvalidVersion, TypeError) as exc:
        raise SweeperCandidateError(
            f"{role}: could not establish the serving runtime version; "
            "FPM profiles must record resources.runtime_memory.runtime_framework_version"
        ) from exc


def _runtime_kv_cache_dtype(dtype: str | None, *, backend: str, backend_version: str, role: str) -> str | None:
    # A snapshot's unknown identity field is not a serving-runtime choice.
    if dtype == "unknown":
        return None
    if backend in {"vllm", "trtllm"} and dtype == "bf16":
        # Use one spelling before role comparison and backend rules. TRT-LLM
        # maps bfloat16 to auto; vLLM's NIXL handshake compares literal names.
        dtype = "bfloat16"
    if backend == "vllm" and dtype == "bfloat16" and Version(backend_version) < Version("0.10.2"):
        # The unversioned fallback emits bfloat16, which these releases reject.
        # The first legacy template with a qualified auto mapping is 0.10.2.
        raise SweeperCandidateError(f"{role}: BF16 KV-cache deployment requires vLLM templates >= 0.10.2")
    # 0.20.0 omits precision; rc3 needs obsolete dynamo_config context and
    # cannot render a request's engine YAML. rc4 emits kv_cache_config.dtype.
    if backend == "trtllm" and dtype not in {None, "auto"} and Version(backend_version) < Version("1.0.0rc4"):
        raise SweeperCandidateError(f"{role}: explicit KV-cache precision requires TRT-LLM templates >= 1.0.0rc4")
    runtime = {"vllm": "vLLM", "sglang": "SGLang", "trtllm": "TRT-LLM"}.get(backend)
    if runtime and dtype == "int8":
        raise SweeperCandidateError(f"{role}: {runtime} {backend_version} does not support KV-cache dtype 'int8'")
    if backend in {"vllm", "sglang"} and dtype == "nvfp4" and backend_version != "current":
        # vLLM v0.20.0rc1/v0.20.1 accept the CLI spelling but FlashInfer's
        # initializer rejects it. v0.21.0 implements its TRTLLM-gen path.
        minimum = "0.21.0" if backend == "vllm" else "0.5.16"
        if Version(backend_version) < Version(minimum):
            raise SweeperCandidateError(f"{role}: NVFP4 KV-cache deployment requires {runtime} >= {minimum}")
    if backend == "sglang" and dtype in {"bf16", "bfloat16"}:
        # SGLang's explicit alias bypasses the legacy bfloat16 -> auto mapping.
        # Auto may select FP8 for DSA on Blackwell, changing evaluated capacity.
        # server_args.py at v0.5.4.post3 is the first generator-supported
        # SGLang release with bf16/bfloat16 CLI choices (v0.5.3.post2 has neither).
        if backend_version != "current" and Version(backend_version) < Version("0.5.4.post3"):
            raise SweeperCandidateError(f"{role}: explicit BF16 KV-cache deployment requires SGLang >= 0.5.4.post3")
        return "bf16"
    return dtype


def _inferred_kv_cache_dtype(model_path: str, *, backend: str, role: str) -> str:
    """Reuse the checkpoint precision used by op models and FPM row identity."""
    from aisim_core.sdk.config import ModelConfig
    from aisim_core.sdk.models.helpers import _apply_model_quant_defaults, _get_model_info
    from aisim_core.sdk.utils import _load_model_config_documents

    try:
        # Compilation uses the parsed-model cache. Infer from that same
        # checkpoint, then reject a mutable serving checkpoint that has drifted.
        # Refreshing only export would silently change the evaluated precision.
        info = _get_model_info(model_path)
        resolved = ModelConfig()
        _apply_model_quant_defaults(resolved, info["raw_config"], info["architecture"], backend)
        normalized, _ = _load_model_config_documents(model_path, include_processor=False)
        serving = ModelConfig()
        _apply_model_quant_defaults(serving, normalized, info["architecture"], backend)
        if serving.kvcache_quant_mode != resolved.kvcache_quant_mode:
            raise SweeperCandidateError(
                f"{role}: checkpoint KV-cache precision changed since timing metadata was parsed "
                f"({resolved.kvcache_quant_mode.name} -> {serving.kvcache_quant_mode.name}); "
                "reevaluate the candidate in a fresh process before exporting"
            )
        return resolved.kvcache_quant_mode.name
    except SweeperCandidateError:
        raise
    except Exception as exc:
        raise SweeperCandidateError(
            f"{role}: could not resolve evaluated KV-cache precision for {model_path!r}; "
            "provide the checkpoint metadata or an explicit evaluated kvcache_quant_mode"
        ) from exc


def _has_available_checkpoint(model_path: str) -> bool:
    """Include pinned Hub metadata without requiring a serving-host-only path."""
    from aisim_core.sdk.common import DefaultHFModels
    from aisim_core.sdk.hf_model_files import DEFAULT_REVISION, ModelFileCache

    path = Path(model_path).expanduser()
    if model_path in DefaultHFModels or path.exists():
        return True
    if path.is_absolute() or model_path.startswith(("./", "../", "~")):
        return False
    return ModelFileCache().pinned(model_path, DEFAULT_REVISION) is not None


def _validate_vllm_legacy_bf16_checkpoint(model_path: str, *, backend_version: str, role: str) -> None:
    """The 0.10.2 template uses auto, which may retain checkpoint quantization."""
    from aisim_core.sdk.memory.kv_cache import _automatic_decoder_kv_mode, _vllm_weight_config
    from aisim_core.sdk.utils import _get_language_quantization_config, _load_model_config_documents

    try:
        if not _has_available_checkpoint(model_path):
            return
        _, checkpoint = _load_model_config_documents(model_path, include_processor=False)
    except Exception as exc:
        raise SweeperCandidateError(f"{role}: could not read vLLM checkpoint KV-cache defaults: {exc}") from exc
    # Read the explicit KV declaration, including ModelOpt's sidecar. Weight
    # FP8 alone does not imply that vLLM's auto KV precision is also FP8.
    companion = checkpoint.get("hf_quant_config") or {}
    quant = {**companion.get("quantization", companion), **(_get_language_quantization_config(checkpoint) or {})}
    dtype = quant.get("kv_cache_quant_algo", quant.get("kv_cache_scheme"))
    weight_quant = _vllm_weight_config(checkpoint) or quant
    if str(weight_quant.get("quant_method", "")).lower().replace("_", "-") == "compressed-tensors":
        # Before vLLM 0.22 a valid FP8 scheme does not change automatic KV.
        # Reuse capacity's release-aware resolver, including scheme validation.
        try:
            mode = _automatic_decoder_kv_mode(
                checkpoint, checkpoint.get("text_config") or checkpoint, "vllm", backend_version
            )
        except ValueError as exc:
            raise SweeperCandidateError(f"{role}: could not resolve vLLM checkpoint KV-cache defaults: {exc}") from exc
        dtype = mode.name if mode is not None else None
    if dtype is not None and str(dtype).strip().lower() not in {"bf16", "bfloat16", "none", "no_quant"}:
        raise SweeperCandidateError(
            f"{role}: vLLM cannot preserve evaluated BF16 KV: the legacy template's dtype 'auto' retains "
            f"checkpoint KV-cache quantization {dtype!r}; use vLLM templates >= 0.11.0"
        )
    text = checkpoint.get("text_config") or {}
    model_dtype = (
        text.get("dtype") or text.get("torch_dtype") or checkpoint.get("dtype") or checkpoint.get("torch_dtype")
    )
    if model_dtype is not None and str(model_dtype).strip().lower() not in {"bf16", "bfloat16"}:
        raise SweeperCandidateError(
            f"{role}: vLLM cannot preserve evaluated BF16 KV: the legacy template's dtype 'auto' retains "
            f"checkpoint model dtype {model_dtype!r}; use vLLM templates >= 0.11.0"
        )


def _validate_vllm_bf16_checkpoint(
    model_path: str,
    *,
    backend_version: str,
    role: str,
    system: str | None,
    systems_paths: str | list[str] | None,
) -> None:
    """Apply vLLM's release-aware execution-dtype check to the serving checkpoint."""
    if Version("0.10.2") <= Version(backend_version) < Version("0.11.0"):
        _validate_vllm_legacy_bf16_checkpoint(model_path, backend_version=backend_version, role=role)
        return
    if Version(backend_version) < Version("0.32.1rc0") or not _has_available_checkpoint(model_path):
        return
    from aisim_core.decoder_config import decoder_config_key
    from aisim_core.sdk.memory.kv_cache import _VllmExecutionDtype
    from aisim_core.sdk.utils import _load_model_config_documents

    try:
        _, checkpoint = _load_model_config_documents(model_path, include_processor=False)
        text = checkpoint.get(decoder_config_key(checkpoint), checkpoint)
        _VllmExecutionDtype(
            text,
            checkpoint,
            "vllm",
            backend_version,
            checkpoint_dir=Path(model_path) if Path(model_path).is_dir() else None,
            dtype_target=(system, systems_paths),
        ).validate_bf16()
    except (TypeError, ValueError) as exc:
        raise SweeperCandidateError(f"{role}: cannot preserve evaluated vLLM BF16 KV: {exc}") from exc


def _validate_trtllm_bf16_checkpoint(model_path: str, *, backend_version: str, role: str) -> None:
    """Reject known non-BF16 checkpoint defaults that ``auto`` would retain.

    TRT-LLM cannot force unquantized KV with the literal BF16 spelling. Keep
    offline export with supplied facts available for serving-host-only paths,
    but do not ignore a conflict in bundled, local or cached metadata.
    """
    from aisim_core.sdk.utils import _get_language_quantization_config, _load_model_config_documents

    try:
        if not _has_available_checkpoint(model_path):
            return
        _, checkpoint = _load_model_config_documents(model_path, include_processor=False)
    except Exception as exc:
        raise SweeperCandidateError(f"{role}: could not read TRT-LLM checkpoint KV-cache defaults: {exc}") from exc
    quant = _get_language_quantization_config(checkpoint) or {}
    companion = checkpoint.get("hf_quant_config")
    if companion is not None:
        # TRT-LLM replaces the inline declaration with the sidecar, rather
        # than merging it. Older readers require the quantization wrapper;
        # the reviewed 1.3.0rc21 reader also accepts a flat declaration.
        if "quantization" not in companion and Version(backend_version) < Version("1.3.0rc21"):
            raise SweeperCandidateError(
                f"{role}: TRT-LLM cannot preserve evaluated BF16 KV: "
                f"flat hf_quant_config.json is not qualified for {backend_version}"
            )
        quant = companion.get("quantization", companion)
    dtype = quant.get("kv_cache_quant_algo")
    if dtype is None and quant.get("kv_cache_scheme") is not None:
        # A declared scheme is itself a KV quantization choice; do not let
        # the predictor's normalized (and version-independent) fields hide it.
        dtype = quant["kv_cache_scheme"]
    if isinstance(dtype, str):
        dtype = dtype.strip().lower()
    if quant.get("quant_algo") == "MIXED_PRECISION":
        raise SweeperCandidateError(
            f"{role}: TRT-LLM cannot preserve evaluated BF16 KV: "
            "mixed-precision checkpoint defaults require quant_cfg.json validation"
        )
    if dtype is not None and (not isinstance(dtype, str) or dtype not in {"bf16", "bfloat16", "none", "no_quant"}):
        raise SweeperCandidateError(
            f"{role}: TRT-LLM cannot preserve evaluated BF16 KV: dtype 'auto' retains "
            f"checkpoint KV-cache quantization {dtype!r}; use the saved prediction YAML"
        )
    text = checkpoint.get("text_config") or {}
    model_dtype = (
        text.get("dtype") or text.get("torch_dtype") or checkpoint.get("dtype") or checkpoint.get("torch_dtype")
    )
    # TRT-LLM's unquantized auto cache follows the effective model dtype,
    # defaulting to bfloat16 only when the checkpoint leaves it unspecified.
    if model_dtype is not None and str(model_dtype).strip().lower() not in {"bf16", "bfloat16"}:
        raise SweeperCandidateError(
            f"{role}: TRT-LLM cannot preserve evaluated BF16 KV: dtype 'auto' retains "
            f"checkpoint model dtype {model_dtype!r}; use the saved prediction YAML"
        )


def _role_sm_version(
    config: Mapping[str, Any],
    model_config: Mapping[str, Any],
    role: str,
    hardware_sku: str,
    *,
    family: str,
    dtype: str = "FP8",
) -> int:
    return _deployment_sm_version(
        hardware_sku, _role_systems_paths(config, model_config, role), role=role, family=family, dtype=dtype
    )


def _deployment_sm_version(
    hardware_sku: str,
    systems_paths: str | list[str] | None,
    *,
    role: str,
    family: str,
    dtype: str = "FP8",
) -> int:
    from aisim_core.sdk.perf_database import load_system_spec, resolve_deployment_systems_paths

    roots = resolve_deployment_systems_paths(systems_paths)
    sm_version = load_system_spec(hardware_sku, systems_paths=roots).get("gpu", {}).get("sm_version")
    if type(sm_version) is not int or sm_version <= 0:
        raise SweeperCandidateError(
            f"{role}: {family} {dtype} KV-cache layout requires a known GPU SM version for "
            f"{hardware_sku!r}; make the evaluated systems specification available"
        )
    return sm_version


def _validate_sglang_architecture(
    architecture: str | None,
    *,
    dtype: str | None,
    attention_backend: str | None,
    backend_version: str,
    role: str,
    hardware_sku: str,
    systems_paths: str | list[str] | None,
) -> None:
    if attention_backend == "fla":
        raise SweeperCandidateError(f"{role}: SGLang {backend_version} does not support attention_backend='fla'")
    if (
        attention_backend not in {None, "auto", "default", "unknown"}
        and backend_version != "current"
        and Version(backend_version) < Version("0.5.11")
    ):
        # Older templates omit this selector, so a request edit must pass
        # the same release gate as the original candidate conversion.
        raise SweeperCandidateError(
            f"{role}: explicit attention_backend deployment requires SGLang templates >= 0.5.11"
        )
    if dtype == "nvfp4":
        sm = _deployment_sm_version(hardware_sku, systems_paths, role=role, family="SGLang", dtype="NVFP4")
        if sm // 10 not in {10, 12}:
            raise SweeperCandidateError(f"{role}: SGLang NVFP4 KV requires SM10x or SM12x; got SM{sm}")
        # SGLang's KV4 startup check distinguishes MLA from standard MHA
        # (server_args.py at fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1).
        mla = architecture in {
            "DeepseekV2ForCausalLM",
            "DeepseekV3ForCausalLM",
            "DeepseekV32ForCausalLM",
            "DeepseekV4ForCausalLM",
            "DeepseekV41ForCausalLM",
            "GlmMoeDsaForCausalLM",
            "Glm5NextForConditionalGeneration",
            "KimiK3ForConditionalGeneration",
            "KimiK31ForConditionalGeneration",
        }
        supported = (
            {"cutlass_mla", "flashinfer", "trtllm_mla"}
            if mla
            else {
                "triton",
                "torch_native",
                "flex_attention",
                "trtllm_mha",
            }
        )
        effective = attention_backend
        if effective in {None, "auto", "default", "unknown"}:
            if sm // 10 == 10:
                effective = "flashinfer" if mla else "trtllm_mha"
            else:
                # Standard MHA may select FlashInfer when installed on SM120;
                # require an explicit compatible selector rather than guessing.
                raise SweeperCandidateError(
                    f"{role}: SGLang NVFP4 KV on SM{sm} requires an explicit qualified attention_backend"
                )
        if effective not in supported:
            raise SweeperCandidateError(
                f"{role}: SGLang NVFP4 KV {'MLA' if mla else 'MHA'} does not support "
                f"attention_backend={effective!r}; supported: {sorted(supported)}"
            )
    if attention_backend == "fa4" and role in {"agg", "prefill"} and dtype in {"fp8", "fp8_e4m3"}:
        # FA4 prefill leaves Q in BF16, but requires Q and K to share a dtype.
        raise SweeperCandidateError(f"{role}: SGLang FA4 prefill does not support FP8 KV")
    if (
        architecture == "Glm5NextForConditionalGeneration"
        and dtype in {"fp8", "fp8_e4m3"}
        and _deployment_sm_version(hardware_sku, systems_paths, role=role, family="GLM-5.3-Flash") == 90
    ):
        raise SweeperCandidateError(
            f"{role}: SGLang GLM-5.3-Flash FP8 on Hopper requires "
            "--dsa-prefill-backend tilelang and --dsa-decode-backend tilelang; "
            "generator templates cannot express these selectors"
        )
    if architecture == "KimiK31ForConditionalGeneration":
        if dtype not in {None, "auto", "fp8", "fp8_e4m3"}:
            raise SweeperCandidateError(f"{role}: Kimi K3.1 native SGLang deployment requires FP8 KV; got {dtype!r}")
        if attention_backend not in {None, "auto", "default", "unknown"}:
            raise SweeperCandidateError(
                f"{role}: SGLang Kimi K3.1 explicit attention layouts require "
                "--dsa-prefill-backend and --dsa-decode-backend; "
                "generator templates cannot express these selectors"
            )
    if attention_backend == "trtllm_mha" and Version(backend_version) < Version("0.5.19"):
        sm = _deployment_sm_version(hardware_sku, systems_paths, role=role, family="SGLang trtllm_mha")
        # Our global --attention-backend also selects prefill at startup, even
        # for a decode-only worker. Through 0.5.18 SGLang requires SM100 for
        # that path; 0.5.19 adds the SM90/SM120 FMHAv2 prefill implementation.
        if sm // 10 != 10:
            raise SweeperCandidateError(
                f"{role}: SGLang global trtllm_mha selects prefill, which requires SM10x; got SM{sm}"
            )


def _validate_vllm_nvfp4_checkpoint(model_path: str, *, architecture: str | None, role: str) -> None:
    """Generic NVFP4 is standard K/V, not vLLM's separate packed MLA layout."""
    from aisim_core.decoder_config import decoder_config_key
    from aisim_core.sdk.utils import _load_model_config_documents

    checkpoint_available = _has_available_checkpoint(model_path)
    if not architecture and not checkpoint_available:
        raise SweeperCandidateError(
            f"{role}: vLLM NVFP4 KV requires model_facts.architecture or readable checkpoint metadata "
            "to establish standard K/V attention"
        )
    mla_architectures = {
        "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM",
        "DeepseekV4ForCausalLM",
        "DeepseekV41ForCausalLM",
        "Glm5NextForConditionalGeneration",
        "GlmMoeDsaForCausalLM",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
    }
    mla = architecture in mla_architectures
    if checkpoint_available:
        try:
            _, checkpoint = _load_model_config_documents(model_path, include_processor=False)
        except (OSError, TypeError, ValueError) as exc:
            raise SweeperCandidateError(f"{role}: could not read vLLM NVFP4 checkpoint {model_path!r}: {exc}") from exc
        text = checkpoint.get(decoder_config_key(checkpoint), checkpoint)
        architectures = checkpoint.get("architectures") or text.get("architectures") or []
        mla = mla or bool(text.get("kv_lora_rank")) or any(name in mla_architectures for name in architectures)
    if mla:
        raise SweeperCandidateError(f"{role}: vLLM NVFP4 KV supports only standard K/V attention, not MLA")


def _validate_sglang_page_geometry(
    model_path: str,
    *,
    sizing: RoleSizing,
    role: str,
    hardware_sku: str,
    systems_paths: str | list[str] | None,
    backend_version: str,
) -> None:
    attention_backend = sizing.extra.get("attention_backend")
    page = sizing.extra.get("tokens_per_block")
    blocks = sizing.extra.get("num_gpu_blocks")
    if blocks is not None:
        blocks = _positive_int(blocks, path=f"{role}: SGLang num_gpu_blocks")
        page = _positive_int(page, path=f"{role}: SGLang tokens_per_block")
        if sizing.extra.get("kv_cache_max_tokens") != blocks * page:
            raise SweeperCandidateError(
                f"{role}: SGLang kv_cache_max_tokens must equal num_gpu_blocks * tokens_per_block "
                f"({blocks} * {page} = {blocks * page}); update the token cap or re-evaluate the candidate"
            )
    if attention_backend == "trtllm_mha":
        supported = {16, 32, 64}
        if Version(backend_version) >= Version("0.5.17"):
            supported.add(128)
        if page is not None and page not in supported:
            raise SweeperCandidateError(
                f"{role}: SGLang trtllm_mha requires a block size in {sorted(supported)}; evaluated {page}"
            )
    if attention_backend in {"trtllm_mla", "flashmla", "cutlass_mla"}:
        # SGLang v0.5.14 server_args.py's startup compatibility checks:
        # TRT-LLM MLA requires Blackwell; FlashMLA/Cutlass overwrite page size.
        if attention_backend == "trtllm_mla":
            sm = _deployment_sm_version(hardware_sku, systems_paths, role=role, family="SGLang trtllm_mla")
            if sm // 10 not in {10, 12}:
                raise SweeperCandidateError(f"{role}: SGLang trtllm_mla requires SM10x or SM12x; got SM{sm}")
        supported = {"trtllm_mla": {32, 64}, "flashmla": {64}, "cutlass_mla": {128}}[attention_backend]
        if page is not None and page not in supported:
            raise SweeperCandidateError(
                f"{role}: SGLang {attention_backend} requires a block size in {sorted(supported)}; evaluated {page}"
            )
    if sizing.extra.get("attention_backend") != "trtllm_mha" or sizing.extra.get("tokens_per_block") != 128:
        return
    if Version(backend_version) < Version("0.5.17"):
        raise SweeperCandidateError(f"{role}: SGLang trtllm_mha page size 128 requires 0.5.17 or later")
    sm = _deployment_sm_version(hardware_sku, systems_paths, role=role, family="SGLang trtllm_mha")
    # SGLang 0.5.17's SM100 dynamic-page kernel needs GQA even after KV-head
    # replication. SM90/SM120 use XQA and do not impose this page-128 check.
    if sm // 10 != 10:
        return
    from aisim_core.decoder_config import decoder_config_key
    from aisim_core.sdk.utils import _load_model_config_documents

    try:
        _, checkpoint = _load_model_config_documents(model_path, include_processor=False)
        key = decoder_config_key(checkpoint)
        text = checkpoint[key] if key else checkpoint
        heads = _positive_int(text.get("num_attention_heads"), path="checkpoint.num_attention_heads")
        kv_heads = _positive_int(text.get("num_key_value_heads", heads), path="checkpoint.num_key_value_heads")
        head_dim = text.get("head_dim") or text.get("attention_head_dim")
        if head_dim is None:
            head_dim = _positive_int(text.get("hidden_size"), path="checkpoint.hidden_size") // heads
        head_dim = _positive_int(head_dim, path="checkpoint.head_dim")
        value_dim = _positive_int(text.get("v_head_dim") or head_dim, path="checkpoint.v_head_dim")
        tp = sizing.tensor_parallel_size or 1
        rank_heads, rank_kv_heads = heads // tp, max(kv_heads // tp, 1)
    except (TypeError, ValueError, OSError) as exc:
        raise SweeperCandidateError(f"{role}: could not qualify SGLang trtllm_mha page-128 geometry: {exc}") from exc
    if rank_heads // rank_kv_heads <= 1 or head_dim != value_dim:
        raise SweeperCandidateError(
            f"{role}: SGLang trtllm_mha page size 128 on SM10x requires GQA with more than one query head "
            f"per KV head and equal QK/V head dimensions; got {rank_heads}/{rank_kv_heads} heads "
            f"and {head_dim}/{value_dim} dimensions"
        )


def _validate_sglang_fa4_page_size(
    model_path: str, *, sizing: RoleSizing, role: str, hardware_sku: str, systems_paths: str | list[str] | None
) -> None:
    if sizing.extra.get("attention_backend") != "fa4" or sizing.extra.get("tokens_per_block") in {None, 128}:
        return
    if _deployment_sm_version(hardware_sku, systems_paths, role=role, family="SGLang FA4") // 10 != 10:
        return
    from aisim_core.decoder_config import decoder_config_key
    from aisim_core.sdk.utils import _load_model_config_documents

    try:
        _, checkpoint = _load_model_config_documents(model_path, include_processor=False)
        key = decoder_config_key(checkpoint)
        text = checkpoint[key] if key else checkpoint
    except (TypeError, ValueError, OSError) as exc:
        raise SweeperCandidateError(f"{role}: could not qualify SGLang FA4 page size: {exc}") from exc
    # FA4 changes non-MLA SM10x workers to page 128 at startup.
    if not text.get("kv_lora_rank"):
        raise SweeperCandidateError(f"{role}: SGLang FA4 non-MLA on SM10x requires a block size of 128")


def _trtllm_architecture_kv_dtype(
    architecture: str | None,
    *,
    dtype: str | None,
    role: str,
    hardware_sku: str,
    systems_paths: str | list[str] | None,
    tokens_per_block: int | None,
) -> str | None:
    # Packed sparse MLA is a layout of evaluated FP8, not another precision.
    if dtype == "fp8_ds_mla":
        dtype = "fp8"
    if (
        architecture == "DeepseekV4ForCausalLM"
        and dtype == "bfloat16"
        and _deployment_sm_version(hardware_sku, systems_paths, role=role, family="DeepSeek V4", dtype="BF16") == 90
    ):
        raise SweeperCandidateError(
            f"{role}: TRT-LLM DeepSeek V4 on Hopper requires packed FP8 KV (fp8_ds_mla); "
            "cannot preserve evaluated BF16 KV"
        )
    if architecture in {"DeepseekV4ForCausalLM", "DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"} and dtype == "fp8":
        family = "DeepSeek V4" if architecture == "DeepseekV4ForCausalLM" else "DSA"
        sm_version = _deployment_sm_version(hardware_sku, systems_paths, role=role, family=family)
        if sm_version == 90 and architecture == "DeepseekV4ForCausalLM":
            # TRT-LLM v1.4.0rc2 deepseek_v4/cache_manager.py requires
            # packed sparse MLA on Hopper, as used by collect_dsv4_attn.
            dtype = "fp8_ds_mla"
        if sm_version == 120:
            raise SweeperCandidateError(
                f"{role}: TRT-LLM {family} FP8 KV-cache deployment on SM120 requires "
                "the packed fp8_ds_mla layout and qualified block geometry; export is unsupported"
            )
    if (
        architecture == "DeepseekV4ForCausalLM"
        and dtype in {"fp8", "fp8_ds_mla"}
        and tokens_per_block not in {None, 128, 256}
    ):
        raise SweeperCandidateError(f"{role}: TRT-LLM DeepSeek V4 FP8 requires a block size of 128 or 256")
    return dtype


def _role_sizing(
    config: Mapping[str, Any],
    role: str,
    *,
    backend: str,
    backend_version: str,
    architecture: str | None = None,
) -> tuple[RoleSizing, int]:
    prefix = "" if role == "agg" else f"{role}_"

    tp = _positive_int(config.get(f"{prefix}tp"), path=f"candidate.config.{prefix}tp")
    pp = _positive_int(config.get(f"{prefix}pp"), path=f"candidate.config.{prefix}pp")
    dp = _positive_int(
        config.get(f"{prefix}attention_dp"),
        path=f"candidate.config.{prefix}attention_dp",
    )
    moe_tp = _positive_int(
        config.get(f"{prefix}moe_tp"),
        path=f"candidate.config.{prefix}moe_tp",
    )
    moe_ep = _positive_int(
        config.get(f"{prefix}moe_ep"),
        path=f"candidate.config.{prefix}moe_ep",
    )
    # Context-parallel knobs are optional columns: prefill CP (``cp``) adds
    # attention ranks, decode CP (``dcp``) stripes KV inside the TP group.
    cp = _positive_int(config.get(f"{prefix}cp", 1), path=f"candidate.config.{prefix}cp")
    dcp = _positive_int(config.get(f"{prefix}dcp", 1), path=f"candidate.config.{prefix}dcp")
    workers_key = "replicas" if role == "agg" else f"{role}_replicas"
    workers = _positive_int(config.get(workers_key), path=f"candidate.config.{workers_key}")

    max_batch_size = _positive_int(
        config.get(f"{role}_max_num_seqs"),
        path=f"candidate.config.{role}_max_num_seqs",
    )
    max_num_tokens = _positive_int(
        config.get(f"{role}_max_num_batched_tokens"),
        path=f"candidate.config.{role}_max_num_batched_tokens",
    )
    tokens_per_block = config.get(f"{role}_block_size")
    if tokens_per_block is not None:
        tokens_per_block = _positive_int(tokens_per_block, path=f"candidate.config.{role}_block_size")
    memory_path = f"candidate.config.{role}_gpu_memory_utilization"
    blocks_path = f"candidate.config.{role}_num_gpu_blocks"
    memory_value = config.get(f"{role}_gpu_memory_utilization")
    blocks_value = config.get(f"{role}_num_gpu_blocks")
    if memory_value is not None and blocks_value is not None:
        raise SweeperCandidateError(f"{memory_path} and {blocks_path} are mutually exclusive")

    try:
        cp_params = context_parallel_params(
            backend=backend,
            backend_version=backend_version,
            context_parallel_size=cp,
            decode_context_parallel_size=dcp,
            architecture=architecture,
        )
    except ContextParallelUnsupportedError as exc:
        raise SweeperCandidateError(f"candidate.config.{prefix}cp/dcp: {exc}") from exc

    extra: dict[str, Any] = {
        # Prefill CP ranks are extra GPUs; decode CP reuses the TP ranks.
        "gpus_per_worker": tp * pp * dp * cp,
        "max_num_tokens": max_num_tokens,
        "disable_prefix_cache": not bool(config.get(f"{role}_enable_prefix_caching")),
        **cp_params,
    }
    # An unset block size delegates selection to the backend at startup.
    if tokens_per_block is not None:
        extra["tokens_per_block"] = tokens_per_block
    if blocks_value is not None:
        num_gpu_blocks = _positive_int(blocks_value, path=blocks_path)
        extra["num_gpu_blocks"] = num_gpu_blocks
        if backend in {"sglang", "trtllm"}:
            # These backends accept a token capacity, so converting a block
            # count requires known geometry rather than a simulation default.
            if tokens_per_block is None:
                raise SweeperCandidateError(
                    f"candidate.config.{role}_block_size is required to convert {blocks_path} "
                    f"to a token capacity for {backend}; the runtime block size is unknown"
                )
            extra["kv_cache_max_tokens"] = num_gpu_blocks * tokens_per_block
    else:
        if memory_value is None:
            memory_value = _DEFAULT_GPU_MEMORY_UTILIZATION.get(backend)
            if memory_value is None:
                raise SweeperCandidateError(
                    f"{memory_path} is required because backend {backend!r} has no default GPU memory utilization"
                )
        memory_fraction = _positive_float(memory_value, path=memory_path)
        if memory_fraction > 1:
            raise SweeperCandidateError(f"{memory_path} must be at most 1")
        extra["kv_cache_free_gpu_memory_fraction"] = memory_fraction
    context_key = "context_length" if role == "agg" else f"{role}_context_length"
    role_context_length = config.get(context_key)
    selected_context_key = context_key if role_context_length is not None else "context_length"
    context_length = role_context_length if role_context_length is not None else config.get("context_length")
    if context_length is not None:
        extra["max_seq_len"] = _positive_int(context_length, path=f"candidate.config.{selected_context_key}")

    return (
        RoleSizing(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            moe_tensor_parallel_size=moe_tp,
            moe_expert_parallel_size=moe_ep,
            max_batch_size=max_batch_size,
            extra=extra,
        ),
        workers,
    )


def _map_adapters(config: Mapping[str, Any], raw: dict[str, Any]) -> None:
    adapters = config.get("adapters") or {}
    if not isinstance(adapters, Mapping):
        raise SweeperCandidateError("candidate.config.adapters must be a mapping")

    seen: set[str] = set()
    for provider_name, provider_config in adapters.items():
        if not isinstance(provider_name, str) or not provider_name:
            raise SweeperCandidateError("candidate adapter names must be non-empty strings")
        if not isinstance(provider_config, Mapping):
            raise SweeperCandidateError(f"candidate adapter {provider_name!r} must contain a configuration mapping")
        payload = copy.deepcopy(dict(provider_config))
        feature = provider_name.rsplit(".", 1)[-1].replace("-", "_")
        target = {
            "router": "router_config",
            "planner": "planner_config",
            "kvbm": "kvbm_config",
        }.get(feature)
        if target is None:
            if payload:
                raise SweeperCandidateError(f"candidate adapter {provider_name!r} has no generator mapping")
            continue
        if target in seen:
            raise SweeperCandidateError(f"multiple candidate adapters map to DynConfig.{target}")
        seen.add(target)
        if feature == "planner":
            planner_enabled = bool(payload.get("enable_throughput_scaling") or payload.get("enable_load_scaling"))
            if not planner_enabled:
                continue
            # Dynamo's provider adds the selected preset name for result
            # reporting. The runtime hook intentionally excludes that field.
            payload.pop("scaling_policy", None)
        raw[f"DynConfig.{target}"] = payload
        if feature == "router":
            raw["DynConfig.enable_router"] = True
            if payload.get("mode") is not None:
                raw["DynConfig.router_mode"] = payload["mode"]


def _resolve_model_facts(model_path: str, config: Mapping[str, Any]) -> ModelFacts:
    try:
        from aisim_core.sdk.models import check_is_moe
        from aisim_core.sdk.utils import get_model_config_from_model_path

        model_info = get_model_config_from_model_path(model_path)
        is_moe = check_is_moe(model_path, model_info=model_info)
    except Exception as exc:
        raise SweeperCandidateError(
            f"could not resolve generator model facts for {model_path!r}; pass model_facts explicitly"
        ) from exc
    return ModelFacts(
        is_moe=bool(is_moe),
        nextn=config.get("aic_nextn"),
        architecture=model_info.get("architecture"),
    )


def _resolve_checkpoint_architecture(model_path: str) -> str:
    """Cache-layout rules need metadata, not an op-level model implementation."""
    from aisim_core.sdk.utils import _load_model_config_documents

    try:
        _, checkpoint = _load_model_config_documents(model_path, include_processor=False)
        architectures = checkpoint.get("architectures")
        if not isinstance(architectures, list) or not architectures or not isinstance(architectures[0], str):
            raise ValueError("config.json must name its architecture in a non-empty 'architectures' list")
        if not architectures[0].strip():
            raise ValueError("config.json architecture must be nonempty")
        return architectures[0]
    except (TypeError, ValueError, OSError) as exc:
        raise SweeperCandidateError(
            f"could not resolve checkpoint architecture for {model_path!r}; "
            f"provide checkpoint metadata or pass model_facts explicitly: {exc}"
        ) from exc


def _is_trace_workload(workload: Mapping[str, Any]) -> bool:
    return bool(workload.get("trace_path") or workload.get("trace_paths")) or workload.get("source_type") == "trace"


def _request_lengths(workload: Mapping[str, Any], raw: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Return the workload's fixed ISL/OSL, or ``(None, None)`` for a trace.

    A trace has no single request length. Any length supplied for one would be
    a placeholder that rules could size generated fields from, so it is
    rejected and the request's SLA stays absent.
    """
    if _is_trace_workload(workload):
        supplied = [
            name
            for name, value in (
                ("workload.isl", workload.get("isl")),
                ("workload.osl", workload.get("osl")),
                ("SlaConfig.isl", raw.get("SlaConfig.isl")),
                ("SlaConfig.osl", raw.get("SlaConfig.osl")),
            )
            if value is not None
        ]
        if supplied:
            raise SweeperCandidateError(f"a trace workload has no fixed request length; remove {', '.join(supplied)}")
        return None, None

    # A present None is a missing length, so it must not hide an override.
    isl = workload.get("isl")
    osl = workload.get("osl")
    if isl is None:
        isl = raw.get("SlaConfig.isl")
    if osl is None:
        osl = raw.get("SlaConfig.osl")
    if isl is None or osl is None:
        raise SweeperCandidateError(
            "a synthetic workload must provide isl and osl (or set SlaConfig.isl/osl overrides)"
        )
    return _positive_int(isl, path="workload.isl"), _positive_int(osl, path="workload.osl")


def from_sweeper_candidate(
    candidate: Any,
    *,
    workload: Any | None = None,
    deployment_target: str = "dynamo-j2",
    output_dir: str | None = None,
    environment_profile: str | None = None,
    generator_overrides: Mapping[str, Any] | None = None,
    model_facts: ModelFacts | None = None,
) -> GeneratorRequest:
    """Build a generator request from one ranked Sweeper candidate.

    ``candidate`` may be the public Pydantic ``Candidate`` or its JSON mapping.
    ``workload`` should be the matching Sweeper workload (or a mapping containing
    ``isl``/``osl``). A trace workload is lowered without request lengths.
    Cluster-specific values remain generator overrides or an environment
    profile; evaluated engine and adapter choices always win.
    """

    candidate_payload = _as_mapping(candidate, label="candidate")
    config_value = candidate_payload.get("config", candidate_payload)
    config = _as_mapping(config_value, label="candidate.config")

    if config.get("speculation") is not None:
        raise SweeperCandidateError("ngram deployment generation is unsupported; use the saved prediction YAML")

    if not config.get("afd_roles") and (
        config.get("encoder") is not None
        or ("encoder_candidate" in config and config.get("deployment_artifact_generation_supported") is False)
    ):
        raise SweeperCandidateError("EPD deployment generation is unsupported; cannot drop the encoder pool")
    mode = _required_text(config, "deployment_mode")
    if config.get("afd_roles"):
        raise SweeperCandidateError(
            "native deployment generation is not supported for analytical AFD candidates; "
            "pass the concrete recommendation to 'aisim predict' to produce "
            "afd-replay-spec.json and afd-qualification.json"
        )
    if config.get("deployment_artifact_generation_supported") is False:
        raise SweeperCandidateError("deployment generation is unsupported. Use the saved prediction YAML")
    if mode not in {"agg", "disagg"}:
        raise SweeperCandidateError(f"candidate.config.deployment_mode must be 'agg' or 'disagg', got {mode!r}")
    workload_payload = _as_mapping(workload, label="workload")
    model_path = _required_text(config, "model_name")
    backend = _required_text(config, "backend")
    _required_text(config, "backend_version")
    hardware_sku = _required_text(config, "hardware_sku")

    # No generator backend maps these scheduler controls yet. Dropping a
    # searched value would deploy a different schedule from the scored one.
    for field, default in (("prefill_schedule_interval", 1), ("prefill_decode_interval", 0)):
        if config.get(field, default) != default:
            raise SweeperCandidateError(
                f"deployment generation cannot preserve candidate.config.{field}={config[field]!r}; "
                "use the saved prediction YAML to replay the evaluated schedule"
            )

    if mode == "disagg":
        role_hardware = {
            role: _role_hardware_sku(config, role, fallback=hardware_sku) for role in ("prefill", "decode")
        }
        if len(set(role_hardware.values())) != 1:
            raise SweeperCandidateError(
                "heterogeneous P/D deployment artifact generation is unsupported because the generator "
                f"has one global hardware profile; got {role_hardware}"
            )
        hardware_sku = role_hardware["prefill"]

    # Resolved before role sizing: SGLang's prefill-CP layout (--cp-strategy)
    # depends on the model architecture.
    resolved_model_facts = model_facts or _resolve_model_facts(model_path, config)

    active_roles = ("agg",) if mode == "agg" else ("prefill", "decode")
    roles: dict[str, RoleSizing] = {}
    workers: dict[str, int] = {}
    runtime_versions: set[Version] = set()
    expected_gpus = 0
    vllm_bf16_systems_paths: dict[str, Any] = {}
    vllm_systems_paths: dict[str, Any] = {}
    sglang_systems_paths: dict[str, Any] = {}
    trtllm_systems_paths: dict[str, Any] = {}
    for role in active_roles:
        model_config, runtime_version = _role_deployment_config(config, role, hardware_sku=hardware_sku)
        runtime_versions.add(Version(runtime_version))
        if len(runtime_versions) != 1:
            raise SweeperCandidateError("deployment generation requires one serving runtime version for all roles")
        kv_dtype = model_config.get("kvcache_quant_mode")
        if kv_dtype is None:
            # None in op-level provenance means checkpoint inference, not the
            # serving framework's auto precision. Fixed/custom timing exports
            # with serving-host-only paths can still supply model facts offline.
            estimator = (config.get("forward_pass_estimators") or {}).get(role, {})
            provenance = (estimator.get("diagnostics") or {}).get("provenance") or {}
            inferred = provenance.get("inferred_kvcache_quant_mode")
            selected = provenance.get("selected_estimation_mode")
            timing = config.get(f"{role}_timing_model") or {}
            if selected is None and (
                estimator or (timing.get("type") == "external" and timing.get("provider") in {"aic", "ais"})
            ):
                from aisim.runner import canonical_performance_config

                try:
                    # Replay owns legacy forward_model and omitted-mode defaults,
                    # including their dependence on an explicit worker_type.
                    # Preserve estimator controls (including learned artifact
                    # paths), topology and data roots during normalization.
                    canonical = canonical_performance_config(
                        {
                            "model": model_path,
                            "system": hardware_sku,
                            "backend": backend,
                            **model_config,
                        },
                        worker_type="aggregated" if role == "agg" else role,
                    )
                    selected = canonical["estimation_mode"]
                    if selected == "auto" or canonical.get("fallback_policy") in {"allow", "regression"}:
                        from aisim_core.sdk import RustForwardPassPerfModel

                        # Only the native model can decide which estimator is
                        # ready. A requested mode does not record that decision.
                        model = RustForwardPassPerfModel.best_available(canonical)
                        try:
                            diagnostics = model.diagnostics()
                            if diagnostics["readiness"] != "ready":
                                raise ValueError("evaluated timing estimator is not ready")
                            selected = diagnostics["provenance"]["selected_estimation_mode"]
                        finally:
                            model.close()
                except (TypeError, ValueError, RuntimeError) as exc:
                    raise SweeperCandidateError(f"{role}: could not resolve evaluated timing mode: {exc}") from exc
            elif selected is None:
                selected = model_config.get("estimation_mode")
            if selected in {"op_level", "fpm_interpolation"}:
                evaluated_model = model_config.get("model", model_path)
                evaluated_backend = model_config.get("backend", backend)
                # Checkpoint inference is specific to the evaluated model and
                # backend. Equivalence to a different serving identity is not
                # established by a timing estimate. Profile-free FPM rows use
                # the same compiled model's KV precision in their match key.
                for field, evaluated, target in (
                    ("model", evaluated_model, model_path),
                    ("backend", evaluated_backend, backend),
                ):
                    if evaluated != target:
                        raise SweeperCandidateError(
                            f"{role}: evaluated {'op-level' if selected == 'op_level' else 'FPM'} "
                            f"{field} {evaluated!r} "
                            f"differs from deployment target {target!r}; "
                            "cannot infer a lossless serving KV-cache precision"
                        )
                # Available checkpoint metadata determines evaluated precision.
                # The DSA prescription is an offline fallback only when the
                # checkpoint exists solely on the serving host.
                dsa_kv_dtype = vllm_dsa_kv_cache_dtype(
                    evaluated_backend,
                    evaluated_model,
                    model_config.get("gemm_quant_mode"),
                    model_config={"architecture": resolved_model_facts.architecture}
                    if resolved_model_facts.architecture
                    else None,
                )
                kv_dtype = (
                    dsa_kv_dtype
                    if dsa_kv_dtype and not _has_available_checkpoint(evaluated_model)
                    else _inferred_kv_cache_dtype(evaluated_model, backend=evaluated_backend, role=role)
                )
                if inferred is not None and kv_dtype != inferred:
                    raise SweeperCandidateError(
                        f"{role}: checkpoint KV-cache precision changed since candidate evaluation "
                        f"({inferred} -> {kv_dtype}); reevaluate the candidate before exporting"
                    )
        # Validate the evaluated choice before any model-specific spelling rule.
        evaluated_kv_dtype = _runtime_kv_cache_dtype(
            kv_dtype, backend=backend, backend_version=runtime_version, role=role
        )
        attention_backend = model_config.get("attention_backend")
        if backend == "sglang" and attention_backend == "fla":
            # Reject before attempting checkpoint architecture discovery too.
            raise SweeperCandidateError(f"{role}: SGLang {runtime_version} does not support attention_backend='fla'")
        if (
            backend == "vllm"
            and attention_backend in {"flashmla", "trtllm_mla"}
            and not resolved_model_facts.architecture
        ):
            resolved_model_facts = replace(
                resolved_model_facts, architecture=_resolve_checkpoint_architecture(model_path)
            )
        if (
            backend == "vllm"
            and attention_backend in {"flashmla", "trtllm_mla"}
            and resolved_model_facts.architecture == "KimiK31ForConditionalGeneration"
        ):
            raise SweeperCandidateError(
                f"{role}: vLLM Kimi K3.1 explicit cache layouts require "
                "--attention-config with backend and indexer_kv_dtype=fp8; "
                "generator templates cannot express these selectors"
            )
        if (
            backend == "sglang"
            and not resolved_model_facts.architecture
            and (
                evaluated_kv_dtype in {"bf16", "nvfp4"}
                or attention_backend not in {None, "auto", "default", "unknown"}
                or (
                    evaluated_kv_dtype in {"fp8", "fp8_e4m3"}
                    and (
                        _has_available_checkpoint(model_path)
                        or _role_sm_version(config, model_config, role, hardware_sku, family="SGLang") == 90
                    )
                )
            )
        ):
            # Partial caller facts must not bypass native precision or DSA
            # cache-layout checks on Hopper. Unavailable metadata requires
            # caller facts there; Blackwell's default FP8 layout stays offline.
            resolved_model_facts = replace(
                resolved_model_facts, architecture=_resolve_checkpoint_architecture(model_path)
            )
            if not resolved_model_facts.architecture:
                raise SweeperCandidateError(f"{role}: SGLang KV-cache qualification requires model_facts.architecture")
        if backend == "sglang":
            sglang_systems_paths[role] = _role_systems_paths(config, model_config, role)
            _validate_sglang_architecture(
                resolved_model_facts.architecture,
                dtype=evaluated_kv_dtype,
                attention_backend=attention_backend,
                backend_version=runtime_version,
                role=role,
                hardware_sku=hardware_sku,
                systems_paths=sglang_systems_paths[role],
            )
        # NVFP4 DSA checkpoints need vLLM's explicit fp8 spelling (as in the
        # former Task bridge); auto can resolve to rejected fp8_e4m3.
        dsa_kv_dtype = vllm_dsa_kv_cache_dtype(
            backend,
            model_path,
            model_config.get("gemm_quant_mode"),
            model_config={"architecture": resolved_model_facts.architecture}
            if resolved_model_facts.architecture
            else None,
        )
        # fp8_e4m3 is the same evaluated precision; only its runtime spelling changes.
        if dsa_kv_dtype and evaluated_kv_dtype not in (None, "fp8", "fp8_e4m3"):
            raise SweeperCandidateError(
                f"{role}: evaluated kvcache_quant_mode {evaluated_kv_dtype!r} "
                f"conflicts with the vLLM DSA prescription {dsa_kv_dtype!r}"
            )
        kv_cache_dtype = dsa_kv_dtype or evaluated_kv_dtype
        if backend == "vllm":
            vllm_systems_paths[role] = _role_systems_paths(config, model_config, role)
        if backend == "vllm" and kv_cache_dtype == "nvfp4":
            # vLLM's FlashInfer TRTLLM-gen NVFP4 kernel is SM100-family only
            # (v0.21.0 utils/flashinfer.py; v0.25.1 FlashInferBackend).
            sm_version = _role_sm_version(config, model_config, role, hardware_sku, family="vLLM", dtype="NVFP4")
            if sm_version // 10 != 10:
                raise SweeperCandidateError(f"{role}: vLLM NVFP4 KV requires SM10x; got SM{sm_version}")
            _validate_vllm_nvfp4_checkpoint(model_path, architecture=resolved_model_facts.architecture, role=role)
        if (
            backend == "trtllm"
            and not resolved_model_facts.architecture
            and (
                kv_cache_dtype in {"fp8", "fp8_ds_mla"}
                or (kv_cache_dtype == "bfloat16" and _has_available_checkpoint(model_path))
            )
        ):
            # Partial caller facts must not bypass architecture-specific cache
            # rules, including packed-FP8-only deployments for BF16 candidates.
            resolved_model_facts = replace(
                resolved_model_facts, architecture=_resolve_checkpoint_architecture(model_path)
            )
        sizing, count = _role_sizing(
            config,
            role,
            backend=backend,
            backend_version=runtime_version,
            architecture=resolved_model_facts.architecture,
        )
        if backend == "vllm" and kv_cache_dtype == "bfloat16":
            # Keep role-specific data roots for the checkpoint check after the
            # serving path overrides have been applied by request lowering.
            vllm_bf16_systems_paths[role] = _role_systems_paths(config, model_config, role)
        if backend == "sglang":
            if attention_backend in {"trtllm_mha", "trtllm_mla", "flashmla", "cutlass_mla"}:
                _validate_sglang_page_geometry(
                    model_path,
                    sizing=replace(sizing, extra={**sizing.extra, "attention_backend": attention_backend}),
                    role=role,
                    hardware_sku=hardware_sku,
                    systems_paths=sglang_systems_paths[role],
                    backend_version=runtime_version,
                )
            _validate_sglang_fa4_page_size(
                model_path,
                sizing=replace(sizing, extra={**sizing.extra, "attention_backend": attention_backend}),
                role=role,
                hardware_sku=hardware_sku,
                systems_paths=sglang_systems_paths[role],
            )
        if backend == "trtllm":
            trtllm_systems_paths[role] = _role_systems_paths(config, model_config, role)
            kv_cache_dtype = _trtllm_architecture_kv_dtype(
                resolved_model_facts.architecture,
                dtype=kv_cache_dtype,
                role=role,
                hardware_sku=hardware_sku,
                systems_paths=trtllm_systems_paths[role],
                tokens_per_block=sizing.extra.get("tokens_per_block"),
            )
        if kv_cache_dtype is not None:
            sizing.extra["kv_cache_dtype"] = kv_cache_dtype
        if backend == "sglang" and attention_backend not in {None, "auto", "default", "unknown"}:
            sizing.extra["attention_backend"] = attention_backend
        roles[role] = sizing
        workers[role] = count
        expected_gpus += count * int(sizing.extra["gpus_per_worker"])

    if mode == "disagg" and backend in {"sglang", "vllm", "trtllm"}:
        # SGLang compares effective types; vLLM NIXL also hashes their literal
        # runtime spelling. TRT-LLM's shared dtype rule and unqualified mixed-
        # precision KV transfer also require matching choices. An unset/auto
        # choice cannot establish compatibility with an explicit choice without
        # resolving the checkpoint and runtime.
        _validate_disaggregated_kv_dtypes(roles, backend)

    if backend == "sglang":
        # Keep the prefill ceiling separate from an explicitly evaluated chunk.
        for role, sizing in roles.items():
            extra = {**sizing.extra, "max_prefill_tokens": sizing.extra["max_num_tokens"]}
            chunk = config.get(f"{role}_chunked_prefill_size")
            if chunk is not None:
                chunk = _positive_int(chunk, path=f"candidate.config.{role}_chunked_prefill_size")
                # Deployment budgets are rounded to 64 by the generator. Never
                # silently deploy a different chunk than the evaluated candidate.
                if chunk % 64:
                    raise SweeperCandidateError(
                        "deployment generation requires chunked_prefill_size to be a multiple of 64; "
                        "use the saved prediction YAML to replay other chunk sizes"
                    )
                extra["chunked_prefill_size"] = chunk
            roles[role] = replace(sizing, extra=extra)

    used_gpus = candidate_payload.get("used_gpus", config.get("used_gpus"))
    if used_gpus is not None:
        normalized_used_gpus = _positive_int(used_gpus, path="candidate.used_gpus")
        if normalized_used_gpus != expected_gpus:
            raise SweeperCandidateError(
                "candidate GPU count cannot be lowered losslessly: "
                f"used_gpus={normalized_used_gpus}, topology={expected_gpus}"
            )

    raw = _flatten_overrides(generator_overrides)
    isl, osl = _request_lengths(workload_payload, raw)
    if isl is None and deployment_target == "slurm":
        # The Slurm bundle's default operation replays one fixed ISL/OSL.
        raise SweeperCandidateError("a Slurm bundle needs a fixed request length; use a Dynamo target for a trace")

    # Evaluated facts take precedence over deployment-environment overrides.
    raw["backend"] = backend
    raw["rule"] = "benchmark"
    raw["preserve_engine_limits"] = True
    # Retain provenance through dataclass replacements that pin the image later.
    # The renderer checks the final explicit image/release before emitting files.
    raw["_sweeper_runtime_version"] = runtime_version
    raw["_sweeper_model_path"] = model_path
    raw["_sweeper_hardware_sku"] = hardware_sku
    if vllm_systems_paths:
        raw["_sweeper_vllm_systems_paths"] = vllm_systems_paths
    if vllm_bf16_systems_paths:
        raw["_sweeper_vllm_bf16_systems_paths"] = vllm_bf16_systems_paths
    if sglang_systems_paths:
        raw["_sweeper_sglang_systems_paths"] = sglang_systems_paths
    if trtllm_systems_paths:
        raw["_sweeper_trtllm_systems_paths"] = trtllm_systems_paths
    raw["NodeConfig.system_name"] = hardware_sku
    if isl is not None:
        raw["SlaConfig.isl"] = isl
        raw["SlaConfig.osl"] = osl
    concurrency = config.get("concurrency")
    if concurrency is not None:
        raw["BenchConfig.estimated_concurrency"] = _positive_int(concurrency, path="candidate.config.concurrency")
    _map_adapters(config, raw)

    candidate_nextn = config.get("aic_nextn")
    if candidate_nextn is not None and resolved_model_facts.nextn != candidate_nextn:
        resolved_model_facts = ModelFacts(
            is_moe=resolved_model_facts.is_moe,
            nextn=_positive_int(candidate_nextn, path="candidate.config.aic_nextn"),
            prefix=resolved_model_facts.prefix,
            architecture=resolved_model_facts.architecture,
            extra=copy.deepcopy(resolved_model_facts.extra),
        )
    for key, value in resolved_model_facts.extra.items():
        raw[f"ModelConfig.{key}"] = copy.deepcopy(value)
    for key in ("is_moe", "nextn", "prefix", "architecture"):
        value = getattr(resolved_model_facts, key)
        if value is not None:
            raw[f"ModelConfig.{key}"] = value
    if backend == "trtllm":
        # The benchmark rule renders the MiniMax-M3 sparse-attention keys from ModelConfig as the
        # naive path does: TRT-LLM >= 1.3.0rc29 needs `algorithm` to build the M3
        # KV-cache manager on every SM; `implementation` is the SM100-family prescription.
        from aisim.generator.utils import msa_sparse_algorithm, msa_sparse_implementation

        for key, value in (
            ("msa_sparse_algorithm", msa_sparse_algorithm(backend, model_path)),
            ("msa_sparse_implementation", msa_sparse_implementation(backend, model_path, hardware_sku)),
        ):
            if value and f"ModelConfig.{key}" not in raw:
                raw[f"ModelConfig.{key}"] = value

    request = GeneratorRequest(
        model=ModelSpec(model_path=model_path),
        backend=BackendSpec(name=backend, generated_config_version=runtime_version),
        topology=Topology(mode=mode, roles=roles, workers=workers),
        sla=SlaSpec(isl=isl, osl=osl),
        platform=Platform(
            hardware_profile=hardware_sku,
            environment_profile=environment_profile,
        ),
        emit=EmitTargets(
            output_dir=output_dir,
            deployment_target=deployment_target,
        ),
        model_facts=resolved_model_facts,
        overrides=Overrides(raw=raw),
    )
    errors = request.validate()
    if errors:
        raise SweeperCandidateError("invalid generator request: " + "; ".join(errors))
    return request


def _validate_disaggregated_kv_dtypes(roles: Mapping[str, RoleSizing], backend: str) -> None:
    dtypes = {role: sizing.extra.get("kv_cache_dtype") or "auto" for role, sizing in roles.items()}
    aliases = {"bf16": "bfloat16"}
    if backend == "sglang":
        aliases["fp8"] = "fp8_e4m3"
    dtypes = {role: aliases.get(dtype, dtype) for role, dtype in dtypes.items()}
    if len(set(dtypes.values())) > 1:
        runtime = {"sglang": "SGLang", "vllm": "vLLM NIXL", "trtllm": "TRT-LLM"}[backend]
        raise SweeperCandidateError(
            f"{runtime} disaggregated workers require matching KV-cache dtypes; "
            f"got {dtypes}. Use the saved prediction YAML for this candidate."
        )


def _validate_sweeper_deployment(
    request: GeneratorRequest, params: Mapping[str, Any], *, template_version: str | None = None
) -> None:
    """Qualify effective deployment inputs and normalize lossless runtime spellings."""
    from ..utils import dynamo_pvc_kwargs, resolve_backend_version_for_dynamo

    raw = request.overrides.raw
    evaluated = raw.get("_sweeper_runtime_version")
    if evaluated is None:
        return
    if request.topology.mode == "disagg" and request.backend.name in {"sglang", "vllm", "trtllm"}:
        _validate_disaggregated_kv_dtypes(request.topology.roles, request.backend.name)
    evaluated_model = raw["_sweeper_model_path"]
    target = request.emit.deployment_target
    model_paths = [params["ServiceConfig"]["model_path"]]
    if target == "dynamo-python":
        pvc_model = dynamo_pvc_kwargs(params.get("K8sConfig") or {}).get("model_path")
        if pvc_model and pvc_model not in model_paths:
            model_paths.append(pvc_model)
    from ..facts.request_resolution import _system_name

    system = _system_name(dict(params)) or request.platform.hardware_profile
    expected_system = raw.get("_sweeper_hardware_sku", request.platform.hardware_profile)
    if system != expected_system:
        raise SweeperCandidateError(f"worker hardware {system!r} differs from evaluated hardware {expected_system!r}")
    if target in {"dynamo-j2", "fpm"}:
        # These targets deep-merge the worker pod overlay into the typed DGD.
        # Check against the same product facts used by the builder, including
        # system variants that share a hardware profile (e.g. GB300/GB200).
        k8s = params.get("K8sConfig") or {}
        overlay = k8s.get("worker_extra_pod_spec") or {}
        container = overlay.get("mainContainer") or {}
        if "command" in container or "args" in container:
            raise SweeperCandidateError("qualified worker overlay cannot replace mainContainer command or args")
        if "nodeSelector" in overlay:
            from ..facts.request_resolution import resolve_facts_for_request

            facts = resolve_facts_for_request(
                dict(params), request.backend.name, params.get("generator_dynamo_version")
            )
            product_key = "nvidia.com/gpu.product"
            expected_product = (facts.hardware.get("node_selector") or {}).get(product_key) if facts else None
            selector = overlay["nodeSelector"]
            if not isinstance(selector, Mapping) or selector.get(product_key, expected_product) != expected_product:
                raise SweeperCandidateError(
                    f"worker GPU selector {selector!r} differs from evaluated GPU product {expected_product!r}"
                )
    vllm_dtypes: dict[str, str | None] = {}
    for model_path in model_paths:
        # Inspect the checkpoint the worker actually loads, including
        # ServiceConfig.model_path and later request edits, rather than the
        # model identity used to price the candidate.
        checkpoint_facts = {"architecture": request.model_facts.architecture if request.model_facts else None}
        if request.backend.name == "vllm" and _has_available_checkpoint(model_path):
            from aisim_core.decoder_config import decoder_config_key
            from aisim_core.sdk.utils import _load_model_config_documents

            try:
                _, checkpoint = _load_model_config_documents(model_path, include_processor=False)
            except (OSError, TypeError, ValueError) as exc:
                raise SweeperCandidateError(f"serving checkpoint {model_path!r} cannot be read: {exc}") from exc
            text = checkpoint.get(decoder_config_key(checkpoint), checkpoint)
            architectures = checkpoint.get("architectures") or text.get("architectures")
            if isinstance(architectures, list) and architectures and isinstance(architectures[0], str):
                checkpoint_facts["architecture"] = architectures[0]
            checkpoint_facts["raw_config"] = checkpoint
        for role, sizing in request.topology.roles.items():
            dtype = _runtime_kv_cache_dtype(
                sizing.extra.get("kv_cache_dtype"), backend=request.backend.name, backend_version=evaluated, role=role
            )
            if dtype is not None:
                params["params"][role]["kv_cache_dtype"] = dtype
            if request.backend.name == "vllm":
                required = vllm_dsa_kv_cache_dtype("vllm", model_path, model_config=checkpoint_facts)
                if required and dtype not in {None, "auto", "fp8", "fp8_e4m3"}:
                    raise SweeperCandidateError(
                        f"{role}: serving checkpoint {model_path!r} "
                        f"conflicts with the vLLM DSA prescription {required!r}"
                    )
                effective_dtype = required or dtype
                if role in vllm_dtypes and effective_dtype != vllm_dtypes[role]:
                    raise SweeperCandidateError(
                        f"{role}: service and PVC checkpoints require different vLLM KV-cache spellings "
                        f"({vllm_dtypes[role]!r} and {effective_dtype!r}); use separate exports"
                    )
                vllm_dtypes[role] = effective_dtype
                if dtype == "nvfp4":
                    sm = _deployment_sm_version(
                        system,
                        (raw.get("_sweeper_vllm_systems_paths") or {}).get(role),
                        role=role,
                        family="vLLM",
                        dtype="NVFP4",
                    )
                    if sm // 10 != 10:
                        raise SweeperCandidateError(f"{role}: vLLM NVFP4 KV requires SM10x; got SM{sm}")
                    # Evaluated-model facts cannot establish the layout of a
                    # different, unreadable serving checkpoint.
                    architecture = (
                        checkpoint_facts.get("architecture")
                        if model_path == evaluated_model or "raw_config" in checkpoint_facts
                        else None
                    )
                    _validate_vllm_nvfp4_checkpoint(model_path, architecture=architecture, role=role)
            if request.backend.name in {"trtllm", "vllm"} and sizing.extra.get("kv_cache_dtype") in {
                "bf16",
                "bfloat16",
            }:
                if request.backend.name == "trtllm":
                    _validate_trtllm_bf16_checkpoint(model_path, backend_version=evaluated, role=role)
                else:
                    _validate_vllm_bf16_checkpoint(
                        model_path,
                        backend_version=evaluated,
                        role=role,
                        system=system,
                        systems_paths=(raw.get("_sweeper_vllm_bf16_systems_paths") or {}).get(role),
                    )
            if request.backend.name == "trtllm" and dtype in {"fp8", "fp8_ds_mla", "bf16", "bfloat16"}:
                # An override may require a different packed layout even when
                # the element precision matches. Preserve the evaluated layout.
                architecture = request.model_facts.architecture if request.model_facts else None
                if _has_available_checkpoint(model_path):
                    architecture = _resolve_checkpoint_architecture(model_path)
                elif model_path != evaluated_model:
                    raise SweeperCandidateError(
                        f"{role}: cannot qualify TRT-LLM KV-cache layout for serving checkpoint {model_path!r}; "
                        "provide readable checkpoint metadata for the override; "
                        "evaluated model facts describe a different checkpoint"
                    )
                required = _trtllm_architecture_kv_dtype(
                    architecture,
                    dtype=dtype,
                    role=role,
                    hardware_sku=system,
                    systems_paths=(raw.get("_sweeper_trtllm_systems_paths") or {}).get(role),
                    tokens_per_block=sizing.extra.get("tokens_per_block"),
                )
                if required != dtype:
                    raise SweeperCandidateError(
                        f"{role}: checkpoint {model_path!r} requires TRT-LLM KV-cache layout {required!r}, "
                        f"which differs from evaluated layout {dtype!r}"
                    )
            if request.backend.name == "sglang":
                systems_paths = (raw.get("_sweeper_sglang_systems_paths") or {}).get(role)
                attention_backend = sizing.extra.get("attention_backend")
                if (
                    dtype in {"bf16", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"}
                    or attention_backend not in {None, "auto", "default", "unknown"}
                    or sizing.extra.get("context_parallel_size", 1) > 1
                ):
                    # Caller facts describe the evaluated model. An override's
                    # available metadata owns its architecture qualification.
                    if _has_available_checkpoint(model_path):
                        architecture = _resolve_checkpoint_architecture(model_path)
                    elif model_path == evaluated_model:
                        architecture = request.model_facts.architecture if request.model_facts else None
                    else:
                        raise SweeperCandidateError(
                            f"{role}: cannot qualify SGLang KV-cache layout for serving checkpoint {model_path!r}; "
                            "provide readable checkpoint metadata for the override; "
                            "evaluated model facts describe a different checkpoint"
                        )
                    _validate_sglang_architecture(
                        architecture,
                        dtype=dtype,
                        attention_backend=attention_backend,
                        backend_version=evaluated,
                        role=role,
                        hardware_sku=system,
                        systems_paths=systems_paths,
                    )
                    cp_params = context_parallel_params(
                        backend="sglang",
                        backend_version=evaluated,
                        context_parallel_size=sizing.extra.get("context_parallel_size", 1),
                        architecture=architecture,
                    )
                    if cp_params.get("cp_strategy") != sizing.extra.get("cp_strategy"):
                        raise SweeperCandidateError(
                            f"{role}: checkpoint {model_path!r} requires a different SGLang CP cache layout"
                        )
                _validate_sglang_fa4_page_size(
                    model_path, sizing=sizing, role=role, hardware_sku=system, systems_paths=systems_paths
                )
                _validate_sglang_page_geometry(
                    model_path,
                    sizing=sizing,
                    role=role,
                    hardware_sku=system,
                    systems_paths=systems_paths,
                    backend_version=evaluated,
                )
    for role, dtype in vllm_dtypes.items():
        if dtype is not None:
            params["params"][role]["kv_cache_dtype"] = dtype
    if template_version is None:
        template_version = request.backend.generated_config_version
    if template_version is not None and Version(template_version) != Version(evaluated):
        raise SweeperCandidateError(
            f"Sweeper candidate was evaluated with {evaluated} but templates request {template_version}; "
            "use the evaluated template version"
        )

    if target == "slurm":
        images = [(params.get("SlurmConfig") or {}).get("container_image")]
    elif target in {"llm-d-helm", "llm-d-kustomize"}:
        # llm-d templates use their own image overrides, not K8sConfig.
        image = (params.get("LlmdConfig") or {}).get(f"{request.backend.name}_image")
        if not image:
            raise SweeperCandidateError(
                f"Sweeper llm-d export requires an explicit LlmdConfig.{request.backend.name}_image runtime pin"
            )
        images = [image]
    else:
        k8s = params.get("K8sConfig") or {}
        image = k8s.get("k8s_image")
        if target != "dynamo-python":
            # The typed DGD builder deep-merges the pod overlay; FPM derives
            # its worker from that DGD. Dynamo's Python modifier uses only the base.
            container = (k8s.get("worker_extra_pod_spec") or {}).get("mainContainer") or {}
            image = container.get("image", image)
        images = [image]
    if target not in {"fpm", "slurm"}:
        # sflow workers are also emitted for llm-d and trace workloads.
        images.append(
            (params.get("SflowConfig") or {}).get("dynamo_image") or (params.get("K8sConfig") or {}).get("k8s_image")
        )
    for image in images:
        if not image:
            continue
        # Pyxis uses registry#repository for Slurm containers. Preserve the
        # launch spelling while validating the same official image identity.
        checked_image = image.replace("#", "/", 1) if target == "slurm" else image
        match = re.fullmatch(
            r"nvcr\.io/nvidia/ai-dynamo/(vllm|sglang|tensorrtllm)-runtime(?::([^/@]+))?(?:@[^/]+)?", checked_image
        )
        upstream = re.fullmatch(
            r"(?:(?:docker\.io|index\.docker\.io)/)?(lmsysorg/sglang|vllm/vllm-openai)(?::([^/@]+))?(?:@[^/]+)?",
            checked_image,
        )
        if match:
            image_backend = {"tensorrtllm": "trtllm"}.get(match[1], match[1])
            release = match[2]
        elif upstream:
            image_backend = "sglang" if upstream[1] == "lmsysorg/sglang" else "vllm"
            release = upstream[2]
        else:
            continue  # Custom images must carry the evaluated runtime; see docs.
        if image_backend != request.backend.name:
            raise SweeperCandidateError(
                f"serving image {image!r} contains {image_backend}, but the Sweeper candidate requires "
                f"{request.backend.name}; use a matching backend image"
            )
        if not release:
            continue  # A digest identifies the backend but not its version.
        try:
            image_version = (
                resolve_backend_version_for_dynamo(release, image_backend) if match else str(Version(release))
            )
        except (TypeError, ValueError) as exc:
            if match:
                raise SweeperCandidateError(
                    f"official serving image {image!r} has no qualified {image_backend} runtime mapping "
                    f"for Dynamo {release}: {exc}"
                ) from exc
            continue  # An opaque upstream tag provides no known backend identity.
        if Version(image_version) != Version(evaluated):
            raise SweeperCandidateError(
                f"serving image for {'Dynamo ' + release if match else image!s} "
                f"contains {request.backend.name} {image_version}, "
                f"but the Sweeper candidate was evaluated with {evaluated} and templates request "
                f"{template_version}; use a matching image and template version"
            )


__all__ = ["SweeperCandidateError", "from_sweeper_candidate"]
