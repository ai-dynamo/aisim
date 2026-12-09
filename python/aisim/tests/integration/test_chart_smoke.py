# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the chart smoke search through the real recommendation command."""

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from aisim.config.cli import CorePredictionConfig
from aisim.sweeper import SweepResult

pytestmark = pytest.mark.integration


def test_chart_smoke_search_selects_and_writes_a_recommendation(monkeypatch):
    # Notebook visualization is covered separately by test_sanity_check.py. Only
    # isolate that import; the smoke config, subprocess and search all run as shipped.
    monkeypatch.setitem(sys.modules, "import_ipynb", types.ModuleType("import_ipynb"))
    monkeypatch.setitem(sys.modules, "validate_database", types.ModuleType("validate_database"))
    tool = Path(__file__).resolve().parents[2] / "tools/sanity_check/create_charts.py"
    spec = importlib.util.spec_from_file_location("chart_smoke_integration", tool)
    charts = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, charts)
    spec.loader.exec_module(charts)

    # CI prefetches the pinned operation data. Resolve it before making the
    # command offline: no model metadata, weights or additional tables are needed.
    run_smoke, reason = charts.should_run_cli_smoke_test("h200_sxm", "sglang", "0.5.21")
    assert run_smoke, reason
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    artifacts = {}
    temporary_directory = charts.tempfile.TemporaryDirectory

    @contextmanager
    def capture_smoke_artifacts():
        # Inspect real output before the smoke helper removes its work directory.
        with temporary_directory() as workdir:
            yield workdir
            output = Path(workdir) / "out"
            ledger = output / "recommendation.json"
            if ledger.is_file():
                artifacts["ledger"] = ledger.read_text()
            artifacts["configs"] = [
                yaml.safe_load(path.read_text()) for path in sorted((output / "recommendations").glob("*.yaml"))
            ]

    monkeypatch.setattr(charts.tempfile, "TemporaryDirectory", capture_smoke_artifacts)
    cmd, success, stdout, stderr = charts.run_cli_smoke_test("h200_sxm", "sglang", "0.5.21")

    assert success, f"{cmd}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    result = SweepResult.from_json(artifacts["ledger"])
    selected = result.selected_candidates
    assert selected, "the real search must evaluate and select a feasible candidate"
    assert len(artifacts["configs"]) == len(selected)
    for candidate, raw in zip(selected, artifacts["configs"], strict=True):
        assert raw == candidate.prediction_config
        config = CorePredictionConfig.model_validate(raw)
        assert (config.engine.model, config.engine.hardware, config.engine.backend, config.engine.backend_version) == (
            "Qwen/Qwen3-32B",
            "h200_sxm",
            "sglang",
            "0.5.21",
        )
