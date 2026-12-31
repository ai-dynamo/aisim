# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The axis rules, the points manifest and the digest of a grid are re-implemented from ai-dynamo/dynamo
# (Apache-2.0, https://github.com/ai-dynamo/dynamo), components/src/dynamo/vllm/instrumented_scheduler.py and
# benchmark_points.py at b20fe6fe94021b854597965c7305931175e8f482. See THIRD_PARTY_NOTICES.md.

"""Grid primitives of the self-benchmark that the rules of every backend can use: axes, the digest and the
reader of a points manifest.

This module runs inside the pod, where AISim is not installed, and on the collector host, where the rules of a
backend plan a grid again. It uses the standard library only and, of the folder, the contract module, for the
two phase words.

    doubling                ``first, 2 * first, ...`` up to a limit
    graph_axis              the candidate values of an axis that captured graph sizes drive
    limit_uniform           an axis cut to a number of values, evenly by position
    limit_graph_axis        the same cut, which keeps the values above the largest graph size
    grid_digest             the digest of the numbered points of a grid, in the order of the run
    parse_points_manifest   a points manifest checked against its schema, as coordinates in file order
    checked_manifest        the parsed form of a manifest, checked once more

What an engine admits, which axes a phase has, what a point is and how the totals of a manifest point are
split over its requests are the rules of a backend.

No upstream function or block of source is copied. What follows Dynamo is named in the header of this file and
recorded in THIRD_PARTY_NOTICES.md: the candidate rule of a graph-driven axis is ``_cudagraph_axis_points``, the
uniform cut is ``_uniformly_limit_axis`` and the cut that keeps the tail is ``_limit_cudagraph_axis``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence

if __package__:
    # On the collector host this file is a module of a package, and so are the modules beside it.
    from . import selfbench_contract as contract
else:
    # In the pod the files of this folder are staged flat and the folder is on ``sys.path``.
    import selfbench_contract as contract

# ---------------------------------------------------------------------------------------------------------------
# Argument checks
# ---------------------------------------------------------------------------------------------------------------


# An error message does not carry whole a rejected value that can be of any type or size: such a value comes
# from a file or from a caller, and the message is what a caller logs or stores. It is shown through ``_shown``,
# and so is every number of a points manifest. Any other integer that a Python caller handed over, that passed
# its type check and that fails a range check or a page-multiple check (in ``Limits``, for example) is shown in
# full. All of this holds up to the interpreter's limit for converting an integer to text
# (``sys.get_int_max_str_digits()``, 4300 digits by default). An integer with more digits that a message would
# show, alone or inside another value, makes that conversion raise ``ValueError`` ("Exceeds the limit ...") in
# place of the module's own error: the message then names neither the argument nor the value, and it is a
# ``ValueError`` also where the module would raise ``TypeError``. Only a Python caller can hand over such an
# integer; in manifest text it is refused as invalid JSON.
_SHOWN_VALUE_CHARACTERS = 200


def _shown(value: object) -> str:
    """``repr(value)`` for an error message: its first 200 characters and then its total length when longer."""
    text = repr(value)
    if len(text) <= _SHOWN_VALUE_CHARACTERS:
        return text
    return f"{text[:_SHOWN_VALUE_CHARACTERS]}... ({len(text)} characters)"


def _require_int(name: str, value: object) -> int:
    """Return ``value`` when it is exactly an ``int``. ``bool`` is an ``int`` subclass and is refused."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}: {_shown(value)}")
    return value


def doubling(first: int, limit: int) -> list[int]:
    """``first, 2 * first, 4 * first, ...`` up to and including ``limit``."""
    values = []
    value = first
    while value <= limit:
        values.append(value)
        value *= 2
    return values


def _require_max_samples(max_samples: object) -> int:
    if _require_int("max_samples", max_samples) < 2:
        raise ValueError(f"an axis sample cap must be at least 2, got {max_samples}")
    return max_samples


def graph_axis(graph_sizes: Iterable[int], limit: int) -> list[int]:
    """Candidate values, ascending, of an axis driven by captured graph sizes, up to ``limit``.

    A graph of size ``c`` serves every value up to ``c`` by padding, so latency jumps between ``c`` and
    ``c + 1``. Sampling both sides of each size shows the reader where the steps are. Above the largest size
    nothing is padded and the rule adds a doubling tail without the ``+ 1`` values. That is the rule of Dynamo's
    vLLM self-benchmark (``_cudagraph_axis_points``) and it is kept, but for the decode batch axis it is not
    enough for AISim's reader in its default interpolation. The reader treats a collected batch as a rung only
    when ``batch + 1`` was collected too (crates/core/src/perfmodel/perf_database/fpm_forward.rs,
    ``decode_rungs`` of ``FpmForwardCell``), and it prices a batch above the last rung from the row after the
    last rung and the LAST collected row (crates/core/src/perfmodel/operators/fpm_forward.rs
    ``FpmForwardOp::decode_bracket_rows``). In that mode a tail row in between therefore answers a query at
    exactly its own batch size and no other; direct interpolation (``FpmForwardOp::direct_decode_rows``) does
    bracket with the tail rows. Collecting ``batch + 1`` beside each tail value, or a change in the reader,
    would remove this; neither is made here.

    - ``limit < 1``: no values.
    - No graph size (entries below 1 are ignored): the powers of two up to ``limit``, and ``limit``.
    - Otherwise: every size ``c <= limit``; ``c + 1`` for every size ``c < limit``; the doubling tail
      ``2 * largest, 4 * largest, ...`` below ``limit`` (there is none when the largest size is above the
      limit); and always ``limit``.

    AISim's collector host has the same rule as ``collector.fpm_forward.config._dynamo_cudagraph_axis_points``
    (it cannot be imported in the pod); a contract test compares the two on fixed and random cases with limits
    from 1 to 200.
    """
    limit = _require_int("limit", limit)
    sizes = sorted({size for size in graph_sizes if _require_int("graph size", size) >= 1})
    if limit < 1:
        return []
    if not sizes:
        return sorted({*doubling(1, limit), limit})
    values = {limit}
    for size in sizes:
        if size <= limit:
            values.add(size)
        if size < limit:
            values.add(size + 1)
    # The doubling tail above the largest size. It is empty when that size is already above the limit.
    values.update(doubling(2 * sizes[-1], limit))
    return sorted(values)


def limit_uniform(values: Sequence[int], max_samples: int) -> list[int]:
    """Cut an ascending axis to ``max_samples`` values, evenly spaced by POSITION, both ends always kept.

    With ``L`` values and ``m = max_samples < L``, sample ``s`` (``0 .. m - 1``) is the value at index
    ``(s * (L - 1) + (m - 1) // 2) // (m - 1)``: the position ``s * (L - 1) / (m - 1)`` rounded to the nearest
    index, halves up. The result has exactly ``m`` values and is strictly increasing when the input is.
    """
    last_sample = _require_max_samples(max_samples) - 1
    axis = list(values)
    if len(axis) <= max_samples:
        return axis
    last_index = len(axis) - 1
    return [axis[(sample * last_index + last_sample // 2) // last_sample] for sample in range(max_samples)]


def limit_graph_axis(values: Sequence[int], graph_sizes: Iterable[int], max_samples: int) -> list[int]:
    """Cut a graph-driven axis to ``max_samples`` values without losing its tail above the largest graph size.

    The values above the largest graph size are the only samples of the unpadded region. When they are few (at
    most a fifth of the axis) they are all kept and the cap is spent on the graph part; otherwise the whole axis
    is cut with ``limit_uniform``. Exactly:

    - at most ``max_samples`` values: unchanged;
    - no graph size ``>= 1``: ``limit_uniform``;
    - split at ``top = max(graph_sizes)`` into ``graph_part`` (``<= top``) and ``tail`` (``> top``). When the
      tail is non-empty, ``len(tail) * 5 <= len(values)``, the graph part is non-empty and
      ``budget = max_samples - len(tail) >= 1``: the graph part cut to ``budget`` values (its first value alone
      when ``budget == 1``), then the whole tail;
    - in every other case ``limit_uniform`` over the whole axis.
    """
    _require_max_samples(max_samples)
    axis = list(values)
    sizes = [size for size in graph_sizes if _require_int("graph size", size) >= 1]
    if len(axis) <= max_samples:
        return axis
    if not sizes:
        return limit_uniform(axis, max_samples)
    top = max(sizes)
    graph_part = [value for value in axis if value <= top]
    tail = [value for value in axis if value > top]
    budget = max_samples - len(tail)
    if tail and len(tail) * 5 <= len(axis) and graph_part and budget >= 1:
        limited = [graph_part[0]] if budget == 1 else limit_uniform(graph_part, budget)
        return limited + tail
    return limit_uniform(axis, max_samples)


def grid_digest(point_dicts: Sequence[Mapping[str, object]]) -> str:
    """SHA-256 over the numbered point dicts in execution order, as compact JSON with sorted keys.

    Deterministic, and it changes when any point, id or the order changes. AISim only requires a non-empty
    string that is equal across rank files and in the merged file.
    """
    return hashlib.sha256(json.dumps(list(point_dicts), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Points manifest (--benchmark-points-file), schema versions 1 to 3
# ---------------------------------------------------------------------------------------------------------------

_SHOWN_KEYS = 8


def _shown_keys(keys: Iterable[object]) -> str:
    """Rejected keys for an error message: the first 8 in the order of their ``repr``, then how many more."""
    shown = sorted(_shown(key) for key in keys)
    listed = ", ".join(shown[:_SHOWN_KEYS])
    if len(shown) <= _SHOWN_KEYS:
        return listed
    return f"{listed} and {len(shown) - _SHOWN_KEYS} more"


# The two phase lists of a manifest are named by the phase words of the contract.
PREFILL = contract.PHASE_PREFILL
DECODE = contract.PHASE_DECODE

MANIFEST_SCHEMA_VERSIONS = (1, 2, 3)

_MANIFEST_KEYS = ("schema_version", PREFILL, DECODE)
_PREFILL_REQUIRED = ("batch_size", "total_prefill_tokens", "total_kv_read_tokens")
_PREFILL_OPTIONAL = ("partition", "rows")
_DECODE_REQUIRED = ("batch_size", "total_kv_read_tokens")
# AISim's manifest freezer lets a decode point carry ``total_prefill_tokens: 0`` on purpose; nothing else.
_DECODE_OPTIONAL = ("total_prefill_tokens",)


class _ManifestRefusal(ValueError):
    """What the two ``json.loads`` hooks below raise. It never leaves this module.

    ``parse_points_manifest`` passes its message on as a plain ``ValueError`` and reports every other
    ``ValueError`` of ``json.loads`` as invalid JSON. The hooks see one object or one constant and not its
    place, so the message names the manifest and neither the phase nor the index.
    """


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    """``object_pairs_hook``: a JSON object as a dict, refusing a key that appears twice."""
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise _ManifestRefusal(f"benchmark points manifest: duplicate key {_shown(key)}")
        result[key] = value
    return result


def _refuse_constant(name: str) -> None:
    """``parse_constant`` hook: ``NaN``, ``Infinity`` and ``-Infinity`` are not JSON."""
    raise _ManifestRefusal(f"benchmark points manifest: the constant {name} is not allowed")


def _manifest_int(label: str, name: str, value: object) -> int:
    """A manifest number. The manifest is data, so a wrong type is a ``ValueError`` that names the point."""
    if type(value) is not int:
        raise ValueError(f"{label}: {name} must be an integer, got {_shown(value)}")
    return value


def _prefill_coordinate(label: str, batch: object, total_new: object, total_kv: object) -> tuple[int, int, int]:
    batch = _manifest_int(label, "batch_size", batch)
    total_new = _manifest_int(label, "total_prefill_tokens", total_new)
    total_kv = _manifest_int(label, "total_kv_read_tokens", total_kv)
    if batch < 1:
        raise ValueError(f"{label}: batch_size must be >= 1, got {_shown(batch)}")
    if total_new < batch:
        raise ValueError(
            f"{label}: total_prefill_tokens must be >= batch_size, got {_shown(total_new)} for {_shown(batch)}"
        )
    if total_kv < 0:
        raise ValueError(f"{label}: total_kv_read_tokens must be >= 0, got {_shown(total_kv)}")
    return batch, total_new, total_kv


def _decode_coordinate(label: str, batch: object, total_kv: object) -> tuple[int, int]:
    batch = _manifest_int(label, "batch_size", batch)
    total_kv = _manifest_int(label, "total_kv_read_tokens", total_kv)
    if batch < 1:
        raise ValueError(f"{label}: batch_size must be >= 1, got {_shown(batch)}")
    if total_kv < batch:
        raise ValueError(
            f"{label}: total_kv_read_tokens must be >= batch_size, got {_shown(total_kv)} for {_shown(batch)}"
        )
    return batch, total_kv


def _refuse_duplicate(phase: str, index: int, coordinate: tuple[int, ...], seen: dict[tuple[int, ...], int]) -> None:
    """AISim cannot publish two samples at one coordinate, so a repeated point is refused at its later index."""
    if coordinate in seen:
        raise ValueError(f"{phase}[{index}]: duplicate of {phase}[{seen[coordinate]}]: {_shown(coordinate)}")
    seen[coordinate] = index


def _point_keys(label: str, point: Mapping, required: tuple[str, ...], optional: tuple[str, ...]) -> None:
    unknown = [key for key in point if key not in required and key not in optional]
    if unknown:
        raise ValueError(f"{label}: unknown key(s) {_shown_keys(unknown)}")
    missing = [key for key in required if key not in point]
    if missing:
        raise ValueError(f"{label}: missing key(s) {', '.join(missing)}")


def parse_points_manifest(
    raw: str | bytes, check_split: Callable[[str, int, Mapping, tuple[int, int, int]], None]
) -> dict:
    """Check a points manifest against its schema and return its coordinates. No limits are involved.

    Returns ``{"schema_version": v, "prefill": [(b, total_new, total_kv), ...], "decode": [(b, total_kv), ...]}``
    in file order. ``bytes`` must be UTF-8 without a byte-order mark, as AISim's manifest freezer reads the file
    (collector/fpm_forward/config.py ``_freeze_benchmark_points``).

    Raises ``ValueError``. These errors are about the document as a whole; their message starts with
    ``benchmark points manifest`` and names no phase and no index:

    - invalid JSON, which includes bytes in another encoding and an integer literal longer than the
      interpreter's digit limit;
    - a key that appears twice in any object, and a ``NaN`` or ``Infinity`` constant. Both are refused while the
      JSON is read, when the place is not known yet: the message names the key or the constant, not the point
      it is in;
    - a top level that is not an object with exactly ``schema_version``, ``prefill`` and ``decode``;
    - a ``schema_version`` that is not the integer 1, 2 or 3.

    Every other error names the phase and, for a point, its zero-based index (``prefill[3]: ...``):

    - a phase that is not a list of objects;
    - a prefill point with an unknown key, without one of ``batch_size``, ``total_prefill_tokens``,
      ``total_kv_read_tokens``, or with a value that is not an ``int`` (a ``bool`` or a float is not), or with
      ``batch_size < 1``, ``total_prefill_tokens < batch_size`` or ``total_kv_read_tokens < 0``;
    - what ``check_split`` raises for the split of a prefill point (below);
    - a decode point with an unknown key, without ``batch_size`` or ``total_kv_read_tokens``, with a non-``int``
      value, with ``batch_size < 1`` or ``total_kv_read_tokens < batch_size``, or with a
      ``total_prefill_tokens`` that is not the integer 0;
    - a point that repeats an earlier point of its phase (the error names the later index).

    A rejected value is shown in the message cut to about 200 characters, and unknown keys as the first eight
    and a count. Both lists may be empty. Whether a point fits an engine is the backend's to decide, with the
    limits of the engine.

    ``check_split(label, version, point, coordinate)`` is the backend's rule for the two optional keys of a
    prefill point, ``partition`` and ``rows``, which say how the totals of the point are split over its
    requests. It is called once for every prefill point, after its keys and its totals were checked, with the
    ``phase[index]`` label, the schema version, the point object and its coordinate, and it raises
    ``ValueError`` for a split the backend does not take. The parsed form carries the coordinates alone: a
    backend that takes an uneven split reads the two keys of ``point`` there.
    """
    if not isinstance(raw, str | bytes):
        raise TypeError(f"benchmark points manifest must be str or bytes, got {type(raw).__name__}")
    try:
        # Bytes are decoded strictly as UTF-8 first. Given bytes, ``json.loads`` would detect UTF-16, UTF-32 and
        # a byte-order mark by itself and accept files that the freezer refuses.
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        document = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_refuse_constant)
    except _ManifestRefusal as refusal:
        raise ValueError(str(refusal)) from None
    except (ValueError, RecursionError) as error:
        # ``ValueError`` is the base of ``json.JSONDecodeError`` and ``UnicodeDecodeError``, and it is what
        # ``json.loads`` itself raises for an integer literal longer than the interpreter's digit limit.
        raise ValueError(f"benchmark points manifest is not valid JSON: {error}") from error

    if not isinstance(document, dict) or set(document) != set(_MANIFEST_KEYS):
        raise ValueError(
            "benchmark points manifest must be an object with exactly the keys schema_version, prefill and decode"
        )
    version = document["schema_version"]
    if type(version) is not int or version not in MANIFEST_SCHEMA_VERSIONS:
        raise ValueError(f"benchmark points manifest schema_version must be 1, 2 or 3, got {_shown(version)}")

    parsed: dict = {"schema_version": version, PREFILL: [], DECODE: []}
    for phase in (PREFILL, DECODE):
        if not isinstance(document[phase], list):
            raise ValueError(f"{phase}: must be a list of point objects")
        seen: dict[tuple[int, ...], int] = {}
        for index, point in enumerate(document[phase]):
            label = f"{phase}[{index}]"
            if not isinstance(point, dict):
                raise ValueError(f"{label}: must be an object, got {_shown(point)}")
            if phase == PREFILL:
                _point_keys(label, point, _PREFILL_REQUIRED, _PREFILL_OPTIONAL)
                coordinate = _prefill_coordinate(label, *(point[key] for key in _PREFILL_REQUIRED))
                check_split(label, version, point, coordinate)
                _refuse_duplicate(phase, index, coordinate, seen)
            else:
                _point_keys(label, point, _DECODE_REQUIRED, _DECODE_OPTIONAL)
                coordinate = _decode_coordinate(label, *(point[key] for key in _DECODE_REQUIRED))
                if "total_prefill_tokens" in point:
                    value = point["total_prefill_tokens"]
                    if type(value) is not int or value != 0:
                        raise ValueError(
                            f"{label}: a decode point's total_prefill_tokens must be 0, got {_shown(value)}"
                        )
                # With or without ``total_prefill_tokens: 0`` it is the same point.
                _refuse_duplicate(phase, index, coordinate, seen)
            parsed[phase].append(coordinate)
    return parsed


def checked_manifest(manifest: object) -> dict:
    """Re-check the parsed form of ``parse_points_manifest``; it may have crossed a module or JSON boundary.

    Accepts lists as well as tuples for the coordinates and returns them as tuples.
    """
    if not isinstance(manifest, Mapping) or set(manifest) != set(_MANIFEST_KEYS):
        raise ValueError("manifest must be the result of parse_points_manifest: schema_version, prefill and decode")
    version = manifest["schema_version"]
    if type(version) is not int or version not in MANIFEST_SCHEMA_VERSIONS:
        raise ValueError(f"manifest schema_version must be 1, 2 or 3, got {_shown(version)}")
    checked: dict = {"schema_version": version, PREFILL: [], DECODE: []}
    for phase, width in ((PREFILL, 3), (DECODE, 2)):
        if not isinstance(manifest[phase], list | tuple):
            raise ValueError(f"{phase}: must be a list of coordinates")
        seen: dict[tuple[int, ...], int] = {}
        for index, entry in enumerate(manifest[phase]):
            label = f"{phase}[{index}]"
            if not isinstance(entry, list | tuple) or len(entry) != width:
                raise ValueError(f"{label}: must be a coordinate of {width} integers, got {_shown(entry)}")
            coordinate = _prefill_coordinate(label, *entry) if phase == PREFILL else _decode_coordinate(label, *entry)
            _refuse_duplicate(phase, index, coordinate, seen)
            checked[phase].append(coordinate)
    return checked
