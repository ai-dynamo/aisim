# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Includes changes adapted from:
# https://github.com/ai-dynamo/aiconfigurator/blob/6290c161a354da5250c391bd43372b2e9c6f4a51/aic-core/src/aisimulate_core/sdk/models/__init__.py

"""
Models package — one file per model family with a decorator-based registry.

Two mechanisms expose model classes:

1. **Registry** — populated automatically. ``pkgutil.iter_modules`` imports
   every ``.py`` file in this package (except ``base`` and ``helpers``) at
   package import time, which fires their ``@register_model(...)`` decorators
   and adds the class to ``_MODEL_REGISTRY``. ``get_model()`` reads from the
   registry. **Adding a new model only needs the new file** — no edits here.

2. **Re-exports** at the bottom of this file (``from .gpt import GPTModel``
   and the ``__all__`` list). These exist so callers can write
   ``from aisim_core.sdk.models import GPTModel`` directly, matching the
   pre-refactor monolithic-module import style. **Adding a new public class
   to this list IS a manual edit**, but only if the class needs to be
   importable by name from the package root. Skipping it has no functional
   impact — the registry lookup via ``get_model()`` will find the class
   either way.
"""

from __future__ import annotations

import copy
import importlib
import json
import pkgutil
import warnings

from aisim_core.sdk import common, config
from aisim_core.sdk.errors import InvalidEngineConfigurationError
from aisim_core.sdk.models.base import _MODEL_REGISTRY, BaseModel
from aisim_core.sdk.models.helpers import (
    _apply_model_quant_defaults,
    _architecture_to_model_family,
    _get_model_info,
    _infer_quant_modes_from_raw_config,
    attention_op_keys,
    check_is_moe,
    get_model_family,
    mtp_scale_factor,
    resolve_context_fmha_by_data,
    resolve_dsv4_moe_arch,
    resolve_dsv4_moe_arch_mode,
    resolve_kimi_k3_moe_arch_mode,
    resolve_nvfp4_for_system,
    resolve_sglang_mla_compute,
    resolve_vllm_moe_execution_mode,
)
from aisim_core.sdk.perf_database import PerfDatabase

# Auto-import every other module in this package so ``@register_model``
# decorators populate ``_MODEL_REGISTRY``. New model files become discoverable
# without editing this __init__.
_SKIP = {"base", "helpers"}
for _, _name, _ in pkgutil.iter_modules(__path__):
    if _name not in _SKIP:
        importlib.import_module(f".{_name}", __name__)
del _SKIP


_FORWARD_MODELS = ("op_level", "fpm")


_LINEAR_ATTENTION_PHASES = (
    ("linear_attention_prefill_backend", "context"),
    ("linear_attention_decode_backend", "generation"),
)


def _uses_gdn_lane(spec, phase: str, lane: str) -> bool:
    """Whether a native op spec holds a GDN op of ``phase`` on ``lane``. An MTP
    target-verify GDN op carries the decode lane."""
    phases = ("generation", "verify") if phase == "generation" else (phase,)
    if isinstance(spec, dict):
        gdn = spec.get("Gdn")
        if isinstance(gdn, dict) and gdn.get("phase") in phases and gdn.get("linear_attention_backend") == lane:
            return True
        return any(_uses_gdn_lane(child, phase, lane) for child in spec.values())
    if isinstance(spec, list):
        return any(_uses_gdn_lane(child, phase, lane) for child in spec)
    return False


def _uses_moe_kernel_source(spec, source: str) -> bool:
    """Inspect native composite children as well as top-level MoE operators."""
    if isinstance(spec, dict):
        moe = spec.get("Moe")
        if isinstance(moe, dict) and moe.get("moe_kernel_source") == source:
            return True
        return any(_uses_moe_kernel_source(child, source) for child in spec.values())
    if isinstance(spec, list):
        return any(_uses_moe_kernel_source(child, source) for child in spec)
    return False


def _apply_forward_model_fpm(model: BaseModel, backend_name: str = "vllm") -> BaseModel:
    """Centralized fpm rewrite: each phase list becomes exactly one whole-model
    op. No model class rewrites its own lists; metadata, parallelism, and the
    public model type are unchanged."""
    from aisim_core.sdk.fpm_config import resolve_fpm_config
    from aisim_core.sdk.operations.fpm_forward import _CELL_MATCH_COLUMNS, FPMForwardOp

    if getattr(model.config, "decoder_replay", False) and "execution_profile" not in _CELL_MATCH_COLUMNS:
        # Rewriting the staged graph is safe only when measured curves are
        # keyed by execution profile. Legacy FPM cells cannot distinguish the
        # bounded decoder tail from a full forward at the same coordinates.
        raise NotImplementedError("decoder_replay requires FPM tables with execution_profile identity")

    if model.encoder_ops and not resolve_fpm_config(model.config).options["text_only"]:
        raise NotImplementedError(
            f"forward_model='fpm' does not support encoder/multimodal models "
            f"(model_family={model.model_family!r} has encoder ops). Use forward_model='op_level'."
        )
    from aisim_core.sdk.speculation import NullScheme, SpecSchemeBase
    from aisim_core.sdk.speculation.mtp import MTPScheme

    scheme = getattr(model, "spec_scheme", None)
    has_draft_scheme = (
        isinstance(scheme, SpecSchemeBase) and not isinstance(scheme, MTPScheme) and type(scheme) is not NullScheme
    )
    if getattr(model, "_nextn", 0) and not has_draft_scheme:
        # MTP's draft cost lives INSIDE the target layers (nextn-scaled op
        # counts) which the AR-collected whole-model curves do not carry, so
        # fpm would silently price it as plain decode. Draft SCHEMES are
        # supported below via the hybrid shape: the target folds into the
        # FpmForward op (verify width mapped to the equivalent-AR point) and
        # the materialized op-level draft ops ride alongside.
        raise NotImplementedError(
            f"forward_model='fpm' does not support MTP speculative decoding "
            f"(nextn={model._nextn}). Use forward_model='op_level'."
        )
    ple_layers = getattr(getattr(model, "extra_params", None), "ple_layer_ids", ())
    if ple_layers and getattr(model, "_ple_placement", None) == "pinned":
        raise NotImplementedError(
            "forward_model='fpm' does not support pinned-host PLE placement "
            "(FPM execution identity does not separate pinned from resident PLE curves). "
            "Use forward_model='op_level' or resident PLE."
        )
    # The ORIGINAL op-level lists stay alive inside the FPM ops as the
    # whole-model roofline (queried in DatabaseMode.SOL at interpolation
    # time) and as the weight-bytes inventory for memory estimation. For a
    # draft scheme (hybrid shape) only the TARGET ops fold into the
    # whole-model op: the scheme's draft cost is not in the AR-collected
    # curves, so its materialized ``draft_`` ops stay op-level after the
    # FpmForward lead op (the engine validates and prices this shape).
    context_ops = [op for op in model.context_ops if not op._name.startswith("draft_")]
    generation_ops = [op for op in model.generation_ops if not op._name.startswith("draft_")]
    draft_context_ops = [op for op in model.context_ops if op._name.startswith("draft_")]
    draft_generation_ops = [op for op in model.generation_ops if op._name.startswith("draft_")]
    weight_bytes = model.get_resident_weights_bytes()
    from aisim_core.sdk.fpm_identity import execution_identity

    identity = execution_identity(
        getattr(model, "raw_config", {}),
        decoder_replay=getattr(model.config, "decoder_replay", False),
        backend=backend_name,
        # These are the SDK prediction assumptions; the producer separately
        # verifies actual runtime residency and token-only requests.
        engram_cpu_offload=False,
        input_modality="text",
    )
    prefill_op = FPMForwardOp(
        "prefill", model.config, model.model_path, sol_ops=context_ops, weight_bytes=weight_bytes, execution=identity
    )
    decode_op = FPMForwardOp(
        "decode", model.config, model.model_path, sol_ops=generation_ops, weight_bytes=weight_bytes, execution=identity
    )
    # Compiled text specs omit encoder ops; retain their resident weights there.
    # Python memory accounting still sums encoder_ops separately.
    resident_weights = weight_bytes + float(sum(op.get_weights() for op in model.encoder_ops))
    prefill_op._resident_weight_bytes = resident_weights
    decode_op._resident_weight_bytes = resident_weights
    if has_draft_scheme:
        decode_op._verify_width = int(model.verify_width)
    if draft_context_ops or draft_generation_ops:
        warnings.warn(
            "Hybrid FPM/OP speculative decoding (FPM target verification plus OP-based draft estimation) "
            "is deprecated. Migrate to Option 1: an ordinary non-SD/STP FPM queried with draft_length, "
            "or Option 2: a measured SD-round FPM profile matching the execution identity. "
            "Both options price the complete decode iteration; do not add OP draft cost. "
            "Pure OP-based SD remains supported. The hybrid path remains available until replacements "
            "cover its callers; no removal release is set. See docs/perf-model/methods/whole-forward.md"
            "#hybrid-fpmop-deprecation-and-migration.",
            FutureWarning,
            stacklevel=3,
        )
    model.context_ops = [prefill_op, *draft_context_ops]
    model.generation_ops = [decode_op, *draft_generation_ops]
    model.forward_model = "fpm"
    return model


def _reject_unmodeled_mxfp8(
    raw_config: dict,
    model_config: config.ModelConfig,
    backend_name: str,
    database,
    *,
    check_gemm: bool = True,
    is_moe: bool = True,
    system_spec: dict | None = None,
) -> None:
    """Refuse fp8_block timing for a plain MXFP8 checkpoint outside the SM100 family.

    fp8_block times FP8 tensor cores. vLLM 0.32.0 runs MXFP8 MoE on those
    tensor cores only on SM100-family GPUs (FLASHINFER_TRTLLM and DEEPGEMM
    check is_device_capability_family(100)); elsewhere it falls back to
    weight-only kernels with BF16 activations, logged on H100 as Marlin
    (vllm/vllm-openai:minimax-m3) and Humming (0.32.0). Other backends have no
    verified MXFP8 mapping off SM100. A system without an SM version (b60) is
    refused too; without a database or system spec the GPU is unknown and
    nothing is checked. For dense models (``is_moe=False``) or AFD pools
    executing only one half of the model (``check_gemm=False`` or
    ``is_moe=False``), an unused inferred mode does not trigger the refusal.
    """
    fp8_block = (check_gemm and model_config.gemm_quant_mode == common.GEMMQuantMode.fp8_block) or (
        is_moe and model_config.moe_quant_mode == common.MoEQuantMode.fp8_block
    )
    spec = database.system_spec if database is not None else system_spec
    if raw_config.get("quant_algo") != "mxfp8" or spec is None or not fp8_block:
        return
    sm = spec.get("gpu", {}).get("sm_version")
    if sm is not None and sm // 10 == 10:
        return
    if sm is None:
        where, served = "a GPU without an SM version", "no MXFP8 kernel mapping is verified"
    elif backend_name == "vllm":
        where, served = f"SM{sm}", "vLLM serves it with weight-only kernels (BF16 activations)"
    else:
        where, served = f"SM{sm}", f"{backend_name} has no verified MXFP8 kernel mapping"
    raise InvalidEngineConfigurationError(
        f"a plain MXFP8 checkpoint is timed with the fp8_block profile only on SM100-family GPUs; on {where}, {served}"
    )


def get_model(
    model_path: str,
    model_config: config.ModelConfig,
    backend_name: str,
    backend_version: str | None = None,
    *,
    database: PerfDatabase | None = None,
    model_revision: str | None = None,
    system_spec: dict | None = None,
) -> BaseModel:
    """Build a model from a HuggingFace model path.

    Resolves the model family from the architecture, applies quantization
    defaults, then dispatches to the registered class's ``create()``
    classmethod. A selected database supplies its release and runtime evidence.
    Per-family construction details (MoE prefix args, WideEP
    dispatch, post-construction hooks) live inside each model's
    ``create()``.

    ``model_config.forward_model`` selects the forward-pass modeling mode:
    the default "op_level" returns the granular op lists unchanged; "fpm"
    rewrites each phase list to a single whole-model ``FPMForwardOp``.
    """
    forward_model = getattr(model_config, "forward_model", "op_level") or "op_level"
    # Whole-forward DCP timing needs a measured vLLM cell (the recorded-DCP FPM
    # identity); the op-level path prices the sharded attention itself and is
    # gated per model class by ``supports_dcp`` below.
    if (model_config.dcp_size or 1) > 1 and forward_model == "fpm" and backend_name != "vllm":
        raise NotImplementedError("DCP timing requires measured vLLM FPM interpolation")
    if forward_model not in _FORWARD_MODELS:
        raise InvalidEngineConfigurationError(
            f"Unknown forward_model: {forward_model!r}. Valid values: {', '.join(_FORWARD_MODELS)}"
        )
    if model_config.moe_kernel_source is not None:
        from aisim_core.sdk.config_builders import validate_moe_controls

        if forward_model == "fpm":
            raise InvalidEngineConfigurationError("moe_kernel_source is not supported with forward_model='fpm'")
        validate_moe_controls(
            model_path=model_path,
            moe_backend=model_config.moe_backend,
            moe_kernel_source=model_config.moe_kernel_source,
        )
    if getattr(model_config, "fpm_fmha_quant_mode", None) is not None and forward_model != "fpm":
        raise InvalidEngineConfigurationError("fpm_fmha_quant_mode requires forward_model='fpm'")
    # The Rust engine checks that a set verify selector's graph has a GDN
    # generation operator.
    for field in (
        *(name for name, _phase in _LINEAR_ATTENTION_PHASES),
        "linear_attention_verify_backend",
        "linear_attention_replayssm_spec",
    ):
        if getattr(model_config, field, None) in (None, False):
            continue
        if backend_name != "sglang":
            raise InvalidEngineConfigurationError(f"{field} requires backend=sglang")
        if forward_model == "fpm":
            raise InvalidEngineConfigurationError(f"{field} is not supported with forward_model='fpm'")
    # SGLang ``--cuda-graph-backend-prefill``; the Rust engine checks that the
    # prefill host floor prices the same value.
    if getattr(model_config, "cuda_graph_backend_prefill", None) is not None:
        if backend_name != "sglang":
            raise InvalidEngineConfigurationError("cuda_graph_backend_prefill requires backend=sglang")
        if forward_model == "fpm":
            raise InvalidEngineConfigurationError(
                "cuda_graph_backend_prefill is not supported with forward_model='fpm'"
            )

    if database is not None:
        if database.backend != backend_name:
            raise ValueError(f"Model backend {backend_name} differs from database backend {database.backend}")
        if backend_version is not None and backend_version != database.version:
            raise ValueError(f"Model release {backend_version} differs from database release {database.version}")
        backend_version = database.version
    # Shallow-copy so mutations below don't poison the @cache'd original.
    model_info = dict(
        _get_model_info(model_path, model_revision=model_revision)
        if model_revision is not None
        else _get_model_info(model_path)
    )
    model_info.update(backend_version=backend_version, database=database)
    raw_config = model_info.get("raw_config", {})
    architecture = model_info["architecture"]
    model_family = _architecture_to_model_family(architecture)
    if (model_config.sparse_kv_offload is not None or model_config.spec_state_mode is not None) and (
        backend_name != "trtllm" or forward_model != "op_level" or model_family != "NEMOTRONSHORTCUT"
    ):
        raise InvalidEngineConfigurationError(
            "sparse_kv_offload and spec_state_mode require Nemotron Shortcut TRT-LLM op-level timing"
        )

    # Preserve caller intent before checkpoint defaults fill unset modes.
    # Model-specific mixed-precision splitters use this provenance rather than
    # trying to infer explicitness by comparing enum values after mutation.
    gemm_explicit = getattr(model_config, "_gemm_quant_mode_is_explicit", None)
    if gemm_explicit is None:
        gemm_explicit = model_config.gemm_quant_mode is not None
        model_config._gemm_quant_mode_is_explicit = gemm_explicit
    model_info["gemm_quant_mode_is_explicit"] = gemm_explicit
    moe_explicit = getattr(model_config, "_moe_quant_mode_is_explicit", None)
    if moe_explicit is None:
        moe_explicit = model_config.moe_quant_mode is not None
        model_config._moe_quant_mode_is_explicit = moe_explicit
    model_info["moe_quant_mode_is_explicit"] = moe_explicit
    _apply_model_quant_defaults(model_config, raw_config, architecture, backend_name)
    is_moe = check_is_moe(model_path, model_info=model_info)
    _reject_unmodeled_mxfp8(raw_config, model_config, backend_name, database, is_moe=is_moe, system_spec=system_spec)
    # vLLM (nvfp4_ds_mla) and TRT-LLM store FP4 MLA caches in their own layouts, which nvfp4 doesn't model.
    language = raw_config.get(common.MULTIMODAL_TEXT_CONFIG_KEY.get(architecture)) or raw_config
    if model_config.kvcache_quant_mode == common.KVCacheQuantMode.nvfp4 and (
        language.get("kv_lora_rank") or language.get("compress_ratios")
    ):
        raise InvalidEngineConfigurationError(
            f"{architecture}: an nvfp4 KV cache is modeled only for standard K/V attention, "
            "not for an MLA latent or compressed cache"
        )
    if is_moe:
        try:
            model_config.resolve_moe_parallelism()
        except (ValueError, TypeError, KeyError) as exc:
            raise InvalidEngineConfigurationError(str(exc)) from exc

    if model_config.overwrite_num_layers > 0:
        model_info["layers"] = model_config.overwrite_num_layers

    # Enrich model_info with derived fields so create() doesn't need to repeat the work.
    model_info["model_path"] = model_path
    model_info["model_family"] = model_family

    cls = _MODEL_REGISTRY.get(model_family)
    if cls is None:
        raise ValueError(
            f"Unknown model family: {model_family}. Registered families: {', '.join(sorted(_MODEL_REGISTRY.keys()))}"
        )

    # Gate context parallelism BEFORE construction. ``supports_cp`` defaults to
    # False; each CP-capable model class overrides it to declare which backends
    # it supports. GLM-5 DSA handles CP inside ContextDSAModule; dense models
    # use the 1145-style skeleton (seq_split + _cp_attn_comm_ops + zigzag FMHA).
    if model_config.cp_size > 1:
        if not cls.supports_cp(backend_name):
            raise NotImplementedError(
                f"Context parallelism (cp_size={model_config.cp_size}) is not supported for "
                f"model_family={model_family!r} on backend={backend_name!r}. The model class "
                f"must override ``supports_cp`` and implement CP in its op pipeline."
            )
        # sglang CP requires the attention side to be pure CP (no concurrent attn TP/DP).
        if backend_name == "sglang" and (model_config.tp_size != 1 or model_config.attention_dp_size != 1):
            raise InvalidEngineConfigurationError(
                f"sglang CP requires tp_size=1 and attention_dp_size=1 when cp_size>1 "
                f"(CP and attention TP/DP are mutually exclusive on sglang). Got "
                f"tp_size={model_config.tp_size}, attention_dp_size={model_config.attention_dp_size}, "
                f"cp_size={model_config.cp_size}."
            )
        model_config.cp_style = cls._resolve_cp_style(backend_name)
    else:
        model_config.cp_style = "none"

    # Decode context parallelism is a separate modeling capability: the model
    # class must price the KV-sharded decode attention (+ LSE merge comm) before
    # dcp>1 can be estimated. Deployment policy (whether a role may combine
    # prefill CP with DCP) is decided by the topology layer, not here; this only
    # guards against silently wrong numbers.
    if (model_config.dcp_size or 1) > 1 and forward_model != "fpm" and not cls.supports_dcp(backend_name):
        raise NotImplementedError(
            f"Decode context parallelism (dcp_size={model_config.dcp_size}) is not supported for "
            f"model_family={model_family!r} on backend={backend_name!r}. The model class "
            f"must override ``supports_dcp`` and implement the KV-sharded decode path."
        )

    # Resolve the speculative scheme BEFORE construction (an explicit mtp
    # scheme writes its depth back onto nextn, which model families read),
    # attach it after, and gate unsupported (model, backend) combinations.
    from aisim_core.sdk.config_builders import resolve_speculation
    from aisim_core.sdk.speculation import build_spec_scheme
    from aisim_core.sdk.speculation.draft_model import DraftModelScheme
    from aisim_core.sdk.speculation.materialize import materialize_spec_scheme

    # The materialized graph and its cache identity own the same snapshot.
    # Callers may reuse and edit nested speculative inputs for another build.
    if model_config.speculation is not None:
        from aisim_core.sdk.common import DSPARK_ARCHITECTURES

        if model_config.speculation.kind == "mtp" and architecture in DSPARK_ARCHITECTURES:
            raise InvalidEngineConfigurationError(
                f"Explicit MTP modeling is unsupported for {architecture}: its legacy nextn graph models DSPARK"
            )
        model_config = copy.copy(model_config)
        model_config.speculation = copy.deepcopy(model_config.speculation)
    spec_config = resolve_speculation(model_config)
    model = cls.create(model_info, model_config, backend_name)
    # Backend-specific defaults below construction (e.g. the DCP merge
    # collective: a2a on sglang, ag_rs elsewhere) read the backend identity off
    # the model; families whose constructors do not record it get it here.
    if getattr(model, "_backend_name", None) is None:
        model._backend_name = backend_name
    model.spec_scheme = build_spec_scheme(model_config, spec_config)
    if isinstance(model.spec_scheme, DraftModelScheme):
        model.spec_scheme.validate(model, backend_name, backend_version=backend_version, database=database)
    else:
        model.spec_scheme.validate(model, backend_name)
    materialize_spec_scheme(model)
    # Op-level decode CP: rewrite the decode attention (sharded KV stripe +
    # merge collectives) after speculation materialized the draft ops. The
    # whole-forward path prices DCP from the recorded-DCP measured cell instead
    # (the per-rank KV stripe still enters memory via _cp_kv_memory_divisor).
    if (model_config.dcp_size or 1) > 1 and forward_model != "fpm":
        model._apply_decode_context_parallel()
    if model_config.moe_kernel_source is not None:
        for phase, phase_ops in (("context", model.context_ops), ("generation", model.generation_ops)):
            if not any(
                _uses_moe_kernel_source(json.loads(op._spec_json()), model_config.moe_kernel_source) for op in phase_ops
            ):
                raise InvalidEngineConfigurationError(
                    f"moe_kernel_source is not supported: {phase} graph has no compatible MoE operator"
                )
    # An explicit linear-attention lane must reach a GDN operator of its phase:
    # models without Gated DeltaNet (dense, Mamba2, KDA) reject it instead of
    # silently discarding the selection.
    for field, phase in _LINEAR_ATTENTION_PHASES:
        lane = getattr(model_config, field, None)
        if lane is None:
            continue
        phase_ops = model.context_ops if phase == "context" else model.generation_ops
        if not any(_uses_gdn_lane(json.loads(op._spec_json()), phase, lane) for op in phase_ops):
            raise InvalidEngineConfigurationError(
                f"{field} is not supported: {model_family} has no Gated DeltaNet {phase} operator"
            )
    if forward_model == "fpm":
        model = _apply_forward_model_fpm(model, backend_name)
    return model


# Re-export concrete model classes for backward compatibility. Auto-discovery
# above already imported them; we list them here for static analysis / IDE
# support and so wildcard imports work.
from aisim_core.sdk.models.deepseek import DeepSeekModel
from aisim_core.sdk.models.deepseek_v4 import DeepSeekV4Model
from aisim_core.sdk.models.deepseek_v32 import DeepSeekV32Model
from aisim_core.sdk.models.gemma4 import Gemma4MixModel
from aisim_core.sdk.models.gpt import GPTModel
from aisim_core.sdk.models.hybrid_moe import HybridMoEModel
from aisim_core.sdk.models.llama import LLAMAModel
from aisim_core.sdk.models.mistral3 import Mistral3Model
from aisim_core.sdk.models.moe import MOEModel
from aisim_core.sdk.models.nemotron_h import NemotronHModel
from aisim_core.sdk.models.nemotron_nas import NemotronNas
from aisim_core.sdk.models.nemotron_shortcut import NemotronShortcutModel
from aisim_core.sdk.models.qwen3vl import Qwen3VLModel, Qwen3VLMoEModel
from aisim_core.sdk.models.qwen4_exp import Qwen4ExpModel
from aisim_core.sdk.models.qwen35 import Qwen35Model

__all__ = [
    "BaseModel",
    "DeepSeekModel",
    "DeepSeekV4Model",
    "DeepSeekV32Model",
    "GPTModel",
    "Gemma4MixModel",
    "HybridMoEModel",
    "LLAMAModel",
    "MOEModel",
    "Mistral3Model",
    "NemotronHModel",
    "NemotronNas",
    "NemotronShortcutModel",
    "Qwen3VLMoEModel",
    "Qwen3VLModel",
    "Qwen4ExpModel",
    "Qwen35Model",
    "_apply_model_quant_defaults",
    "_architecture_to_model_family",
    "_get_model_info",
    "_infer_quant_modes_from_raw_config",
    "attention_op_keys",
    "check_is_moe",
    "get_model",
    "get_model_family",
    "mtp_scale_factor",
    "resolve_context_fmha_by_data",
    "resolve_dsv4_moe_arch",
    "resolve_dsv4_moe_arch_mode",
    "resolve_kimi_k3_moe_arch_mode",
    "resolve_nvfp4_for_system",
    "resolve_sglang_mla_compute",
    "resolve_vllm_moe_execution_mode",
]
