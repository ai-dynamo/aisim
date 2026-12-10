# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for common SDK configurations.

Tests supported systems, model families, and other common configurations.
"""

import csv
import json
from pathlib import Path

import pytest

from aisim_core.sdk import common

pytestmark = pytest.mark.unit


def _find_repo_root(start: Path) -> Path:
    """Find repository root.

    In the Docker test image we copy `src/` and `tests/` into `/workspace/` but do
    not copy `pyproject.toml`, so we detect the repo root via `src/aisim/`.
    """
    start = start.resolve()
    for parent in [start, *start.parents]:
        if (parent / "src" / "aisim").is_dir():
            return parent
    raise RuntimeError("Cannot find repository root (expected src/aisim/)")


class TestSupportedSystems:
    """Test supported systems configuration."""

    def test_supported_systems_exists(self):
        """Test that SupportedSystems set exists and has content."""
        assert hasattr(common, "SupportedSystems")
        assert isinstance(common.SupportedSystems, set)
        assert len(common.SupportedSystems) > 0

    def test_supported_systems_matches_yaml_files_and_folders(self):
        """Test that SupportedSystems set matches the YAML files and data folders in systems directory."""
        from aisim_core.data.default_systems import default_systems_path

        systems_dir = Path(default_systems_path())  # packaged specs plus the pinned op-latency data
        data_dir = systems_dir / "data"

        # Get all YAML files in the systems directory (excluding subdirectories)
        yaml_files = list(systems_dir.glob("*.yaml"))

        # Extract system names from YAML filenames (without .yaml extension)
        yaml_system_names = {f.stem for f in yaml_files}

        # Get all folders in the data directory
        data_folders = [f for f in data_dir.iterdir() if f.is_dir()]
        data_folder_names = {f.name for f in data_folders}

        # Assert that the YAML files match SupportedSystems
        assert common.SupportedSystems.issubset(yaml_system_names), (
            "SupportedSystems set does not match YAML files in systems directory.\n"
        )

        # Assert that the data folders match SupportedSystems
        # PCIe/L4/A30 are estimate-only systems with no measured op tables.
        estimate_only = {"h100_pcie", "a100_pcie", "l4", "a30"}
        assert (common.SupportedSystems - estimate_only).issubset(data_folder_names), (
            "SupportedSystems set does not match data folders in systems/data directory.\n"
        )

    def test_pcie_estimate_only_systems_are_registered(self):
        """Cloud/colo PCIe systems should be available for naive and SOL-style estimates."""
        assert {"h100_pcie", "a100_pcie", "l4", "a30"}.issubset(common.SupportedSystems)

    def test_support_matrix_systems_sort_by_display_priority(self):
        """Support matrix systems should sort by product priority before name."""
        systems = [
            "b60",
            "a100_sxm",
            "gb300",
            "h100_sxm",
            "l40s",
            "b200_sxm",
            "rtx_pro_6000_server",
            "gb200",
            "h200_sxm",
            "b300_sxm",
        ]

        assert common.sort_support_matrix_systems(systems) == [
            "b200_sxm",
            "gb200",
            "b300_sxm",
            "gb300",
            "rtx_pro_6000_server",
            "h200_sxm",
            "h100_sxm",
            "l40s",
            "a100_sxm",
            "b60",
        ]


class TestSupportMatrix:
    """Test the layout of the packaged FPE support matrix."""

    def test_support_matrix_files_are_split_by_system(self):
        """Each split support matrix CSV should contain rows for exactly one system."""
        repo_root = _find_repo_root(Path(__file__))
        split_dir = repo_root / "src" / "aisim_core" / "systems" / "fpe_support_matrix"

        assert split_dir.is_dir()

        csv_paths = sorted(split_dir.glob("*.csv"))
        assert csv_paths

        for csv_path in csv_paths:
            with csv_path.open(newline="") as f:
                systems = {row["System"] for row in csv.DictReader(f)}
            assert systems == {csv_path.stem}

    def test_support_matrix_index_uses_display_order(self):
        """The static support-matrix manifest should keep the preferred system order."""
        repo_root = _find_repo_root(Path(__file__))
        index_path = repo_root / "src" / "aisim_core" / "systems" / "fpe_support_matrix" / "index.json"

        with index_path.open() as f:
            files = json.load(f)["files"]

        systems = [Path(file_name).stem for file_name in files]
        assert systems == [
            "b200_sxm",
            "gb200",
            "b300_sxm",
            "gb300",
            "rtx_pro_6000_server",
            "h200_sxm",
            "h100_sxm",
            "l40s",
            "a100_sxm",
            "b60",
        ]
        assert systems == common.sort_support_matrix_systems(systems)


class TestEncoderLatencyColumn:
    """Test encoder_latency column is in ColumnsStatic in the correct position."""

    def test_encoder_latency_in_columns_static(self):
        assert "encoder_latency" in common.ColumnsStatic

    def test_encoder_latency_before_context_latency(self):
        cols = common.ColumnsStatic
        assert cols.index("encoder_latency") < cols.index("context_latency")

    def test_encoder_latency_before_generation_latency(self):
        cols = common.ColumnsStatic
        assert cols.index("encoder_latency") < cols.index("generation_latency")
