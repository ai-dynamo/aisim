# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Case planning for vLLM on Intel XPU systems, the XPU counterpart of collector/skips.py."""

from __future__ import annotations

import functools
import os

from collector.skips import _matches

SYSTEMS = ("b60",)


def get_xpu_system() -> str:
    """The target XPU system: the ``collect.py --gpu`` name, which collect.py exports as ``COLLECTOR_SYSTEM``."""
    system = os.environ.get("COLLECTOR_SYSTEM", "").strip()
    if system not in SYSTEMS:
        raise RuntimeError(
            f"XPU collection needs a target system in {SYSTEMS}: run collect.py with --gpu (e.g. --gpu b60)"
        )
    return system


_ATTENTION_OPS = ["attention_context", "attention_generation"]

# Each entry leaves a case out when ``op``, ``system`` and every other key (a case field) match,
# in the collector/skips.py format; the reason is the comment above it.
XPU_SKIPS: list[dict] = [
    # B60: the vLLM XPU attention sweeps (cases/base_ops/attention_*.yaml, vllm_xpu) declare
    # head_dim 64/128 and windows 0/128; model shapes outside them are not timed.
    {"op": _ATTENTION_OPS, "system": "b60", "head_dim": lambda head_dim: head_dim not in (64, 128)},
    {"op": _ATTENTION_OPS, "system": "b60", "window_size": lambda window: window not in (0, 128)},
    # B60: XPU paged flash attention only supports GQA ratio <= 16.
    {"op": _ATTENTION_OPS, "system": "b60", "q_per_kv": lambda ratio: ratio > 16},
    # B60: sliding-window attention with head_dim 128, kept from the previous XPU enumerator.
    {"op": _ATTENTION_OPS, "system": "b60", "head_dim": 128, "window_size": lambda window: window > 0},
    # B60: vLLM never splits routed experts by TP and EP together (as collector/skips.py's CUDA
    # vLLM entry): a case with tp > 1 and ep > 1 would time that EP layout under the wrong key.
    {"op": "moe", "system": "b60", "parallel": "tp_ep"},
]

_MISSING = object()


def _entry_for(case, op: str, system: str) -> dict | None:
    """The first XPU_SKIPS entry that leaves ``case`` out on ``system``, or None."""
    for entry in XPU_SKIPS:
        if not (_matches(entry["op"], op) and _matches(entry["system"], system)):
            continue
        fields = {key: want for key, want in entry.items() if key not in ("op", "system")}
        if all(
            (value := getattr(case, key, _MISSING)) is not _MISSING and _matches(want, value)
            for key, want in fields.items()
        ):
            return entry
    return None


class _RowView:
    """A list case with named fields, so XPU_SKIPS entries can match them; ``props`` adds derived ones."""

    __slots__ = ("_index", "_props", "row")

    def __init__(self, row, index, props):
        self.row, self._index, self._props = row, index, props

    def __getattr__(self, name):
        position = self._index.get(name)
        if position is not None and position < len(self.row):
            return self.row[position]
        if name in self._props:
            return self._props[name](self)
        raise AttributeError(name)


def xpu_skipped(op: str, fields: tuple[str, ...] = (), props=None):
    """Apply XPU_SKIPS for the target system to an XPU getter's own case list.
    ``fields`` names a list case's positions; ``props`` maps derived field names to functions."""
    index = {name: position for position, name in enumerate(fields)}
    props = dict(props or {})

    def wrap(getter):
        @functools.wraps(getter)
        def cases(*args, **kwargs):
            system = get_xpu_system()
            return [
                row for row in getter(*args, **kwargs) if _entry_for(_RowView(row, index, props), op, system) is None
            ]

        return cases

    return wrap
