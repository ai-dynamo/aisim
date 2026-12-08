# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The parallel layout of a TRT-LLM fake-rank session: rank 0 of a k-GPU layout, run on one GPU.

Standard library only: the session runner imports this file in a TRT-LLM image without AISim, and the AISim-side
table builder imports it to derive the row identity. A layout is given by its sizes, never looked up in a table:

- ``world_size`` k: the GPUs of the layout. TRT-LLM runs every rank of a one-stage, one-CP-group layout as one TP
  group of k ranks (``tensorrt_llm/mapping.py`` ``Mapping``: ``tp_size`` is k with attention DP too).
- ``attention_dp``: attention runs data parallel (each rank its own requests) instead of tensor parallel.
- ``moe_tp`` x ``moe_ep`` = k: how the MoE layers split over the k ranks. A dense model ignores them.

AISim's identity of the same layout writes attention DP as ``tp=1, dp=k`` and attention TP as ``tp=k, dp=1``; MoE
sizes are recorded as given. Only rank 0 is measured: every other rank is a replica of it.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

_SHORT_NAME = re.compile(r"^(tp|tep|dep)([1-9][0-9]*)$")


class LayoutError(ValueError):
    """A layout that TRT-LLM cannot build, or that a fake-rank session cannot measure."""


@dataclass(frozen=True)
class FakeRankLayout:
    world_size: int
    attention_dp: bool
    moe_tp: int
    moe_ep: int
    rank: int = 0

    def __post_init__(self) -> None:
        for name in ("world_size", "moe_tp", "moe_ep", "rank"):
            value = getattr(self, name)
            if type(value) is not int:
                raise LayoutError(f"{name} must be an int, got {value!r}")
        if type(self.attention_dp) is not bool:
            raise LayoutError(f"attention_dp must be a bool, got {self.attention_dp!r}")
        if self.world_size < 1 or self.moe_tp < 1 or self.moe_ep < 1:
            raise LayoutError(f"sizes must be positive: {self}")
        if self.moe_tp * self.moe_ep != self.world_size:
            raise LayoutError(
                f"moe_tp ({self.moe_tp}) x moe_ep ({self.moe_ep}) must equal world_size ({self.world_size})"
            )
        if self.attention_dp and self.world_size == 1:
            raise LayoutError("attention DP needs at least two ranks")
        if self.rank != 0:
            # The shim makes every other rank a replica of rank 0 (gathers return copies of rank 0's data), so only
            # rank 0's view is self-consistent.
            raise LayoutError(f"only rank 0 can be measured, got rank {self.rank}")

    @property
    def name(self) -> str:
        """A label: tp<k>, tep<k> or dep<k> for the common layouts, the sizes otherwise."""
        k = self.world_size
        if k == 1:
            return "tp1"
        if self.attention_dp:
            return f"dep{k}" if self.moe_ep == k else f"adp{k}-moetp{self.moe_tp}-moeep{self.moe_ep}"
        if self.moe_tp == k:
            return f"tp{k}"
        if self.moe_ep == k:
            return f"tep{k}"
        return f"tp{k}-moetp{self.moe_tp}-moeep{self.moe_ep}"

    @classmethod
    def from_name(cls, name: str) -> FakeRankLayout:
        """Parse ``tp<k>`` (attention TP, MoE TP), ``tep<k>`` (attention TP, MoE EP) or ``dep<k>`` (attention DP,
        MoE EP). Other layouts are given by their sizes."""
        match = _SHORT_NAME.match(name)
        if not match:
            raise LayoutError(f"unknown layout name {name!r}: use tp<k>, tep<k>, dep<k> or give the sizes")
        kind, k = match.group(1), int(match.group(2))
        if kind == "tp":
            return cls(world_size=k, attention_dp=False, moe_tp=k, moe_ep=1)
        if kind == "tep":
            return cls(world_size=k, attention_dp=False, moe_tp=1, moe_ep=k)
        return cls(world_size=k, attention_dp=True, moe_tp=1, moe_ep=k)

    def aisim_identity(self) -> dict[str, int]:
        """The topology columns of an AISim FPM row for this layout."""
        k = self.world_size
        return {
            "tp": 1 if self.attention_dp else k,
            "pp": 1,
            "dp": k if self.attention_dp else 1,
            "moe_tp": self.moe_tp,
            "moe_ep": self.moe_ep,
            "cp": 1,
        }

    def trtllm_mapping_kwargs(self) -> dict[str, object]:
        """Keyword arguments of ``tensorrt_llm.mapping.Mapping`` for rank 0 of this layout, on one node."""
        k = self.world_size
        return {
            "world_size": k,
            "rank": self.rank,
            "gpus_per_node": k,
            "tp_size": k,
            "pp_size": 1,
            "cp_size": 1,
            "enable_attention_dp": self.attention_dp,
            "enable_lm_head_tp_in_adp": False,
            "moe_cluster_size": 1,
            "moe_tp_size": self.moe_tp,
            "moe_ep_size": self.moe_ep,
        }

    def to_json(self) -> dict[str, object]:
        return {"name": self.name, **asdict(self)}

    @classmethod
    def from_json(cls, value: object) -> FakeRankLayout:
        """Read ``to_json`` output, or a bare layout name."""
        if isinstance(value, str):
            return cls.from_name(value)
        if not isinstance(value, dict):
            raise LayoutError(f"layout must be an object or a name, got {value!r}")
        fields = {key: value[key] for key in ("world_size", "attention_dp", "moe_tp", "moe_ep") if key in value}
        if len(fields) != 4:
            raise LayoutError(f"layout object lacks sizes: {json.dumps(value, sort_keys=True)}")
        layout = cls(**fields, rank=value.get("rank", 0))
        if "name" in value and value["name"] != layout.name:
            raise LayoutError(f"layout name {value['name']!r} disagrees with its sizes ({layout.name})")
        return layout
