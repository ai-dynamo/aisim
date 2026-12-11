# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Group-target precedence independently adapts the serving contract cited in THIRD_PARTY_NOTICES.md.

"""Per-layer checkpoint precision for model families with mixed-precision metadata.

A model family declares its decoder layer kinds, the checkpoint modules each op prices
and where its decoder layers live in the checkpoint. This module reads the precision of
every such module per layer from ``quantized_layers``, ``config_groups`` targets and
exclusions, and returns ``{op key: {mode: number of layers}}``. Ops that share a name fold
additively, so pricing each precision bucket for its own layer count keeps the per-layer
cost exact while the op list stays one op per precision.
"""

from __future__ import annotations

import re
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping, Sequence
from fnmatch import translate
from functools import cached_property

from aisim_core.sdk import common
from aisim_core.sdk.models.helpers import (
    _iter_mixed_precision_layer_algos,
    _modelopt_targets_only_layer_maps,
    quant_exclude_patterns,
)
from aisim_core.sdk.perf_database import is_blackwell_system

# Decoder-layer prefixes: HF ``model``, native ``backbone``, and their language_model wrappers.
LAYER_PREFIXES = (
    "model",
    "backbone",
    "language_model.model",
    "language_model.backbone",
    "model.language_model",
)

# ``(layer, module) -> candidate checkpoint paths`` of a module inside one decoder layer.
LayerPaths = Callable[[int, str], list[str]]


def decoder_paths(sublayer: str = "") -> LayerPaths:
    """Candidate checkpoint paths of ``module`` in decoder layer ``layer``, under every known prefix.

    ``sublayer`` is the block that holds the modules, such as Nemotron-H's ``mixer``.
    """
    inner = f".{sublayer}" if sublayer else ""
    return lambda layer, module: [f"{prefix}.layers.{layer}{inner}.{module}" for prefix in LAYER_PREFIXES]


def _target_regex(targets) -> re.Pattern | None:
    """One compiled matcher for ``Linear``, ``re:`` and glob targets."""

    # ``re:`` targets keep re.match prefix semantics; globs match the whole path. A leading
    # global flag group such as ``(?i)`` becomes a scoped group, valid inside the alternation.
    def to_regex(target):
        if target == "Linear":
            return ".*"
        if not target.startswith("re:"):
            return translate(target)
        flags, body = re.fullmatch(r"(?s)(?:\(\?([aiLmsux]+)\))?(.*)", target[3:]).groups()
        return f"(?{flags or ''}:{body}).*"

    parts = [to_regex(t) for t in targets]
    try:
        return re.compile("|".join(f"(?:{part})" for part in parts)) if parts else None
    except re.error as error:
        raise ValueError(f"Invalid quantization target in {targets!r}: {error}") from error


def _is_pattern(target: str) -> bool:
    return target == "Linear" or target.startswith("re:") or any(char in target for char in "*?[")


class CheckpointPrecision:
    """Checkpoint quantization metadata parsed once for per-layer module lookups.

    Group targets apply only without a ``quantized_layers`` listing. Exclusions win.
    """

    def __init__(self, raw: dict) -> None:
        self.raw = raw
        self.listed = False
        listed_entries, group_targets = [], []
        for target, algo, listed in _iter_mixed_precision_layer_algos(raw):
            self.listed |= listed
            (listed_entries if listed else group_targets).append((target, algo))
        # A layer listing is authoritative: group targets only apply without one.
        # One algorithm string per listed path keeps the cached form small; a path
        # listed with two algorithms is rejected only if a modeled module uses it.
        self.exact, self.conflicts, self.patterns = {}, {}, []
        self.group_exact, self.group_patterns, self.group_fallback = {}, [], None
        for order, (target, algo) in enumerate(listed_entries if self.listed else group_targets):
            if algo is None:
                continue
            regex = _target_regex([target]) if _is_pattern(target) else None
            if not self.listed:
                if target == "Linear":
                    if self.group_fallback is None:
                        self.group_fallback = algo
                elif regex is not None:
                    self.group_patterns.append((order, regex, algo))
                else:
                    self.group_exact.setdefault(target, (order, algo))
            if regex is not None:
                self.patterns.append((regex, algo, target == "Linear"))
            elif self.exact.setdefault(target, algo) != algo:
                self.conflicts.setdefault(target, {self.exact[target]}).add(algo)
        # ModelOpt also resolves a module from a listed descendant, such as ``<module>.weight``
        # or ``<experts>.0.up_proj`` (ModelOptMixedPrecisionConfig._resolve_quant_algo, prefix
        # lookup, vLLM v0.31.0). Index every ancestor of a literal listed key once so a module
        # lookup stays a dict hit even for large expert listings.
        self.descendants: dict[str, set[str]] = {}
        for target, algo in self.exact.items():
            parts = target.split(".")
            for end in range(1, len(parts)):
                self.descendants.setdefault(".".join(parts[:end]), set()).add(algo)
        for target, algos in self.conflicts.items():
            parts = target.split(".")
            for end in range(1, len(parts)):
                self.descendants.setdefault(".".join(parts[:end]), set()).update(algos)
        # Same coverage as helpers._modelopt_key_excluded, precompiled for per-layer lookups:
        # a bare module path also excludes its submodules.
        exclusions = quant_exclude_patterns(raw)
        self.excluded_exact = {t for t in exclusions if not _is_pattern(t)}
        # One matcher per pattern keeps each re: target's capture groups and backreferences its own.
        self.excluded_regexes = [_target_regex([t]) for t in exclusions if _is_pattern(t)]

    def module(self, paths: Sequence[str]):
        """``(excluded, algos)`` of one module given its candidate checkpoint paths."""
        if any(self._excluded(path) for path in paths):
            return True, set()
        if not self.listed:
            # Serving chooses the first matching name/regex target, then falls back
            # to the Linear class target. A broad class target is not a conflict.
            # Literal targets stay indexed even for exports with many named modules.
            match = min((self.group_exact[path] for path in paths if path in self.group_exact), default=None)
            for order, regex, algo in self.group_patterns:
                if match is not None and order > match[0]:
                    break
                if any(regex.fullmatch(path) for path in paths):
                    return False, {algo}
            algo = match[1] if match is not None else self.group_fallback
            return False, {algo} if algo is not None else set()
        algos = {self.exact[path] for path in paths if path in self.exact}
        algos.update(algo for path in paths for algo in self.conflicts.get(path, ()))
        if not algos:
            # An exact listing wins; otherwise a listed descendant declares the module's precision.
            algos.update(algo for path in paths for algo in self.descendants.get(path, ()))
        algos.update(algo for regex, algo, _ in self.patterns if any(regex.fullmatch(path) for path in paths))
        return False, algos

    def _excluded(self, path: str) -> bool:
        parts = path.split(".")
        if any(".".join(parts[:end]) in self.excluded_exact for end in range(1, len(parts) + 1)):
            return True
        return any(regex.fullmatch(path) for regex in self.excluded_regexes)

    def rows(
        self,
        layer_kinds: Sequence,
        kinds_to_modules: Mapping,
        layer_paths: LayerPaths,
        resolve: Callable[[str | None, bool], object],
        packed_modules: Mapping[str, str] | None = None,
    ) -> list:
        """``[(layer, kind, key, mode)]`` for every modeled op of every decoder layer.

        ``layer_kinds[i]`` is layer ``i``'s kind; ``kinds_to_modules[kind]`` maps an op key to
        the checkpoint modules it prices. ``resolve(algo or None, excluded)`` is a module's
        effective mode. Conflicting algorithms for one module, or fused modules whose modes differ,
        are rejected. ``packed_modules`` maps an op key to its packed checkpoint module;
        a declared or excluded packed module is resolved before its split names. Otherwise
        listed shards resolve the fused projection before unlisted defaults apply.
        """
        rows = []
        for layer, kind in enumerate(layer_kinds):
            for key, modules in kinds_to_modules.get(kind, {}).items():
                packed = packed_modules.get(key) if packed_modules else None
                if packed:
                    paths = layer_paths(layer, packed)
                    # Serving resolves an explicitly declared packed module before its split
                    # checkpoint names, even when its path pattern also matches a split name.
                    # A ``Linear`` class target is no packed declaration: it would bypass
                    # the split exclusions.
                    if any(
                        self._excluded(path) or path in self.exact or path in self.conflicts or path in self.descendants
                        for path in paths
                    ) or any(
                        not is_class_target and any(map(regex.fullmatch, paths))
                        for regex, _, is_class_target in self.patterns
                    ):
                        modules = (packed,)
                entries = [(module, *self.module(layer_paths(layer, module))) for module in modules]
                if packed and self.listed:
                    # ModelOpt resolves a packed projection from the algorithms of its
                    # listed shards, even when only one shard is listed (vLLM v0.31.0
                    # ModelOptMixedPrecisionConfig._resolve_quant_algo). Explicit
                    # exclusions still participate in precision consistency checks.
                    entries = [entry for entry in entries if entry[1] or entry[2]] or entries
                modes = set()
                for module, excluded, algos in entries:
                    if len(algos) > 1:
                        raise ValueError(
                            f"Conflicting checkpoint precisions for module {module} in layer {layer}: "
                            f"conflicting algorithms {algos}"
                        )
                    modes.add(resolve(next(iter(algos), None), excluded))
                if len(modes) > 1:
                    raise ValueError(f"Fused modules {modules} in layer {layer} disagree on precision: {modes}")
                rows.append((layer, kind, key, modes.pop()))
        return rows

    @cached_property
    def algos(self) -> set[str]:
        """Every algorithm the checkpoint lists or targets."""
        return {*self.exact.values(), *(algo for _, algo, _ in self.patterns)}

    @cached_property
    def targets_only(self) -> bool:
        return self.listed and bool(_modelopt_targets_only_layer_maps(self.raw))


_CHECKPOINT_CACHE: OrderedDict[int, tuple[dict, CheckpointPrecision]] = OrderedDict()


def checkpoint_precision(raw: dict) -> CheckpointPrecision:
    """Parse a checkpoint once per loaded config object; model construction repeats in sweeps."""
    entry = _CHECKPOINT_CACHE.get(id(raw))
    if entry is not None and entry[0] is raw:
        _CHECKPOINT_CACHE.move_to_end(id(raw))
        return entry[1]
    checkpoint = CheckpointPrecision(raw)
    _CHECKPOINT_CACHE[id(raw)] = (raw, checkpoint)
    if len(_CHECKPOINT_CACHE) > 8:
        _CHECKPOINT_CACHE.popitem(last=False)
    return checkpoint


def _nvfp4_lane(system: str | None, systems_path: str | None, native, weight_only):
    # Non-Blackwell systems have no native FP4 tensor cores: NVFP4 runs weight-only, as
    # resolve_nvfp4_for_system does for the global mode. Without a system, keep native NVFP4.
    return weight_only if system and not is_blackwell_system(system, systems_path) else native


def projection_modes(
    checkpoint: CheckpointPrecision,
    layer_kinds: Sequence,
    kinds_to_modules: Mapping,
    layer_paths: LayerPaths,
    default: common.GEMMQuantMode,
    system: str | None = None,
    systems_path: str | None = None,
    packed_modules: Mapping[str, str] | None = None,
) -> dict:
    """``{key: {mode: number of layers}}`` for every modeled GEMM projection of every decoder layer.

    Layers with different precisions get one bucket each. A projection that a listing leaves
    out is BF16 only for a targets-only ModelOpt MIXED_PRECISION export, the contract vLLM and
    SGLang implement (see ``modelopt_mixed_precision_targets``); other metadata keeps
    ``default``. An excluded module is always BF16. Unsupported algorithms are rejected.
    """
    gemm = common.GEMMQuantMode
    modes = {
        # shortcut: the checkpoint-wide quant_dynamic picks the FP8 lane, as for the global mode
        # (helpers._mixed_precision_algo_gemm_mode). Upgrade if an export mixes static and dynamic FP8.
        "fp8": gemm.fp8 if checkpoint.raw.get("quant_dynamic") is True else gemm.fp8_static,
        # MXFP8 takes the fp8_block lane, as the global mode does (helpers._mixed_precision_algo_gemm_mode).
        "mxfp8": gemm.fp8_block,
        "fp8_block": gemm.fp8_block,
        "nvfp4": _nvfp4_lane(system, systems_path, gemm.nvfp4, gemm.nvfp4_wo),
        "w4a16_nvfp4": gemm.w4a16_nvfp4,
    }
    # With a system, an inherited NVFP4 default takes its lane, as listed NVFP4 layers do.
    inherited = modes["nvfp4"] if system and default in (gemm.nvfp4, gemm.nvfp4_wo) else default
    unlisted = gemm.bfloat16 if checkpoint.targets_only else inherited

    def resolve(algo, excluded):
        if excluded:
            return gemm.bfloat16
        if algo is None:
            return unlisted
        if algo not in modes:
            raise ValueError(f"Unsupported mixed precision for a projection: {algo}")
        return modes[algo]

    resolved = {}
    for _, _, key, mode in checkpoint.rows(layer_kinds, kinds_to_modules, layer_paths, resolve, packed_modules):
        resolved.setdefault(key, Counter())[mode] += 1
    return {key: dict(counts) for key, counts in resolved.items()}


def moe_modes(
    checkpoint: CheckpointPrecision,
    layer_kinds: Sequence,
    expert_modules: Mapping,
    layer_paths: LayerPaths,
    default: common.MoEQuantMode,
    system: str | None = None,
    execution_mode: Callable = lambda mode: mode,
    systems_path: str | None = None,
) -> dict:
    """``{mode: number of MoE layers}`` of the routed experts, or ``{}`` when every layer is ``default``.

    ``expert_modules[kind]`` lists the checkpoint modules that carry a MoE layer's routed-expert
    precision. ``execution_mode`` applies the same backend lane mapping as the global mode.
    NVFP4 layers then take the system's lane even when ``default`` is still the unresolved
    native mode, as on the canonical API path. Unlisted experts are BF16 only in a targets-only
    export; an excluded layer is always BF16.

    A layer's precision is read from its declared expert modules (expert 0). When the expert block
    is listed itself or any declared module is unlisted, it is read from the expert block as vLLM
    resolves the FusedMoE prefix: the block's own listing first, else any listed expert
    (ModelOptMixedPrecisionConfig._resolve_quant_algo, vLLM v0.31.0). A layer whose listed
    experts disagree is rejected, since per-expert precision is not modeled.
    """
    moe = common.MoEQuantMode
    nvfp4 = _nvfp4_lane(system, systems_path, moe.nvfp4, moe.nvfp4_wo)
    modes = {
        "fp8": moe.fp8,
        "mxfp8": moe.fp8_block,
        "fp8_block": moe.fp8_block,
        "nvfp4": nvfp4,
        "w4a16_nvfp4": moe.w4a16_nvfp4,
        "w4a16_mxfp4": moe.w4a16_mxfp4,
    }
    unlisted = moe.bfloat16 if checkpoint.targets_only else default

    def resolve(algo, excluded):
        if excluded:
            return moe.bfloat16
        if algo is not None and algo not in modes:
            raise ValueError(f"Unsupported routed-expert precision: {algo}")
        mode = execution_mode(modes[algo]) if algo else unlisted
        return nvfp4 if mode in (moe.nvfp4, moe.nvfp4_wo) else mode

    # A layer is priced from its declared expert modules; reject a layer whose other listed experts disagree.
    # A layer whose declared experts are excluded is BF16 only if no listed expert escapes the exclusion.
    block_modes, block_excluded = {}, set()
    for layer, kind in enumerate(layer_kinds):
        declared = expert_modules.get(kind, ())
        blocks = {module.partition("experts.")[0] + "experts" for module in declared}
        block_paths = [path for block in blocks for path in layer_paths(layer, block)]
        if any(checkpoint._excluded(path) for path in block_paths):
            # vLLM checks exclusions against the fused expert prefix itself; its children are not read.
            block_excluded.add(layer)
            continue
        if any(path in checkpoint.exact or path in checkpoint.conflicts for path in block_paths):
            # An explicit fused-block entry wins before any expert is read, as in vLLM.
            _, algos = checkpoint.module(block_paths)
            if len(algos) > 1:
                raise ValueError(f"Conflicting checkpoint precisions for the experts of layer {layer}: {algos}")
            block_modes[layer] = resolve(algos.pop(), False)
            continue
        if any(checkpoint.module(layer_paths(layer, module))[0] for module in declared):
            prefixes = tuple(f"{path}." for block in blocks for path in layer_paths(layer, block))
            # Rare path: scan the listing only for layers with an excluded expert.
            quantized = {
                path
                for path in (*checkpoint.exact, *checkpoint.conflicts)
                if path.startswith(prefixes) and not checkpoint._excluded(path)
            }
            if quantized:
                raise ValueError(
                    f"Routed experts of layer {layer} disagree on precision: {sorted(quantized)} are not excluded"
                )
            continue
        for block in blocks:
            algos = {algo for path in layer_paths(layer, block) for algo in checkpoint.descendants.get(path, ())}
            if len(algos) > 1:
                raise ValueError(f"Routed experts of layer {layer} disagree on precision: {algos}")
        if declared and not all(checkpoint.module(layer_paths(layer, module))[1] for module in declared):
            _, algos = checkpoint.module(block_paths)
            if len(algos) > 1:
                raise ValueError(f"Conflicting checkpoint precisions for the experts of layer {layer}: {algos}")
            if algos:
                block_modes[layer] = resolve(algos.pop(), False)
    experts = {kind: {"experts": modules} for kind, modules in expert_modules.items()}
    # Block-resolved layers skip the per-module comparison: vLLM reads the fused expert prefix.
    skipped = block_excluded | set(block_modes)
    kinds = [None if layer in skipped else kind for layer, kind in enumerate(layer_kinds)]
    resolved = Counter(mode for *_, mode in checkpoint.rows(kinds, experts, layer_paths, resolve))
    resolved.update(block_modes.values())
    if block_excluded:
        resolved[moe.bfloat16] += len(block_excluded)
    return {} if set(resolved) <= {default} else dict(resolved)
