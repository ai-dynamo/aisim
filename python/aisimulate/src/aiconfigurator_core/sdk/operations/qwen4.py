# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8-Flash-Next module operation descriptors and raw table views."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import aiconfigurator_core._aiconfigurator_core as _core
from aiconfigurator_core.sdk.operations.base import OpShellKit

if TYPE_CHECKING:
    from aiconfigurator_core.sdk.perf_database import PerfDatabase


def _cache_key(database: PerfDatabase) -> tuple:
    return (
        database.systems_root,
        database.system,
        database.backend,
        database.version,
        database.enable_shared_layer,
    )


class _QwenTableShell(OpShellKit):
    _data_cache: ClassVar[dict] = {}
    _database_attr: ClassVar[str]
    _filename_attr: ClassVar[str]

    @classmethod
    def load_data(cls, database: PerfDatabase) -> None:
        from aiconfigurator_core.sdk.engine_table_view import load_view
        from aiconfigurator_core.sdk.perf_database import PerfDataFilename

        key = _cache_key(database)
        if key not in cls._data_cache:
            cls._data_cache[key] = load_view(
                database,
                cls._database_attr,
                getattr(PerfDataFilename, cls._filename_attr),
            )
            cls._record_load()
        if cls._database_attr not in database.__dict__:
            setattr(database, cls._database_attr, cls._data_cache[key])

    @classmethod
    def clear_cache(cls) -> None:
        cls._data_cache.clear()


class QwenQSAModule(_core.QwenQSAModule, _QwenTableShell):
    """Full compressed-QSA self-attention module, excluding TP all-reduce."""

    _database_attr = "_qwen_qsa_data"
    _filename_attr = "qwen_qsa"
    _data_cache: ClassVar[dict] = {}


class QwenHCModule(_core.QwenHCModule, _QwenTableShell):
    """Qwen gated-residual mix or combine module."""

    _database_attr = "_qwen_hc_data"
    _filename_attr = "qwen_hc"
    _data_cache: ClassVar[dict] = {}


class QwenPLEModule(_core.QwenPLEModule, _QwenTableShell):
    """Predictive language embedding module with explicit table placement."""

    _database_attr = "_qwen_ple_data"
    _filename_attr = "qwen_ple"
    _data_cache: ClassVar[dict] = {}
