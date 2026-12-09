# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the op_backend_catalog family-map loader (Collector V3 identity)."""

import importlib.util
from pathlib import Path

import pytest
from collector.op_catalog import family_for_perf_file, load_family_map
from collector.registry_types import PerfFile

pytestmark = pytest.mark.unit

CATALOG = """
schema_version: 1
families:
  - family: attention
    op_files: [context_attention_perf, generation_attention_perf]
  - family: gemm
    op_files: [gemm_perf]
"""


def test_absent_catalog_returns_none(tmp_path):
    assert load_family_map(tmp_path / "op_backend_catalog.yaml") is None


def test_family_map_indexes_tables_by_stem(tmp_path):
    path = tmp_path / "op_backend_catalog.yaml"
    path.write_text(CATALOG, encoding="utf-8")
    family_map = load_family_map(path)
    assert family_map == {
        "context_attention_perf": "attention",
        "generation_attention_perf": "attention",
        "gemm_perf": "gemm",
    }


def test_family_for_perf_file_matches_txt_parquet_and_enum(tmp_path):
    path = tmp_path / "op_backend_catalog.yaml"
    path.write_text(CATALOG, encoding="utf-8")
    family_map = load_family_map(path)
    assert family_for_perf_file("gemm_perf.txt", family_map) == "gemm"
    assert family_for_perf_file("gemm_perf.parquet", family_map) == "gemm"
    assert family_for_perf_file(str(PerfFile.CONTEXT_ATTENTION), family_map) == "attention"
    assert family_for_perf_file("nonexistent_perf.txt", family_map) is None


def test_real_catalog_maps_moe_a2a_table_only():
    family_map = load_family_map()
    assert family_map is not None
    assert family_map["moe_a2a_perf"] == "comm"
    assert "moe_ep_perf" not in family_map
    assert family_for_perf_file(str(PerfFile.MOE_A2A), family_map) == "comm"


@pytest.mark.parametrize("system", ["b200_sxm", "b300_sxm", "gb300", "h200_sxm"])
@pytest.mark.parametrize("family", ["qwen38", "attention"])
def test_pinned_qwen38_tables_require_their_published_family(tmp_path, system, family):
    tool = Path(__file__).resolve().parents[3] / "tools" / "perf_database" / "check_collector_data.py"
    spec = importlib.util.spec_from_file_location("check_collector_data", tool)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    # R4 checks placement, not payloads. Reproduce the four paths named by Full CI.
    table = tmp_path / system / family / "sglang" / "0.5.23" / "qwen38_module_perf.parquet"
    table.parent.mkdir(parents=True)
    table.touch()
    failures = checker.check_r4_family_placement(tmp_path, checker.iter_version_dirs(tmp_path), load_family_map())
    if family == "qwen38":
        assert failures == []
    else:
        assert len(failures) == 1
        assert "belongs to family 'qwen38'" in failures[0]


def test_duplicate_table_across_families_is_rejected(tmp_path):
    path = tmp_path / "op_backend_catalog.yaml"
    path.write_text(
        CATALOG + "  - family: moe\n    op_files: [gemm_perf]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="two families"):
        load_family_map(path)
