# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select a DeepSeek-V4.1 SILICON calibration from the verified op-latency dataset."""

import hashlib
from pathlib import Path

import yaml

from aisim_core.data.default_systems import default_systems_path
from aisim_core.data.ensure import MissingDataError

_TABLES = {
    "comm/nccl": "nccl_perf",
    "dsv41/sglang": "dsv41_module_perf",
    "gemm/sglang": "gemm_perf",
    "moe/sglang": "moe_perf",
}


def dsv41_systems_path(*, tp_size: int = 4, decoder_replay: bool = False) -> Path:
    """Return a systems root for B300 TP2, or B300 and GB300 TP4.

    Full and bounded measurements use overlapping runtime keys. Never
    substitute another profile or the default tables for a missing root.
    The default op-latency loader handles dataset overrides and offline use.
    """
    if tp_size not in (2, 4):
        raise ValueError("DeepSeek-V4.1 SILICON profiles support TP2 and TP4")
    profile = ("tp2/" if tp_size == 2 else "") + ("decoder_bounded" if decoder_replay else "full")
    root = Path(default_systems_path()) / "op-profiles" / "dsv41" / profile
    systems = ("b300_sxm",) if tp_size == 2 else ("b300_sxm", "gb300")
    for system in systems:
        if not (root / f"{system}.yaml").is_file():
            raise MissingDataError(f"Missing DeepSeek-V4.1 TP{tp_size} {profile} profile for {system} in {root}")
        # The default loader verifies manifests when composing a root. On reuse
        # also reject partial profiles and tables damaged since composition.
        for family, name in _TABLES.items():
            directory = root / "data" / system / family
            tables = list(directory.glob(f"*/{name}.parquet"))
            if len(tables) != 1:
                raise MissingDataError(f"Expected one {name} table in {directory}, found {len(tables)}")
            table = tables[0]
            try:
                sidecar = yaml.safe_load(table.with_name("collection_meta.yaml").read_bytes())
                expected = sidecar["tables"][name]["data_sha256"]
                digest = hashlib.sha256(table.read_bytes()).hexdigest()
            except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
                raise MissingDataError(f"Cannot verify DeepSeek-V4.1 table {table}") from exc
            if digest != expected:
                raise MissingDataError(f"DeepSeek-V4.1 table checksum mismatch: {table}")
    return root
