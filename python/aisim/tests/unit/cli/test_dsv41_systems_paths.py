# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The prediction YAML passes the selected DeepSeek-V4.1 calibration to the engine."""

import pytest
import yaml

from aisim.compiler import _worker_performance_model_metadata
from aisim.config.engine import EnginePredictionConfig
from aisim.sweeper.forward_pass_estimator import resolve_systems_paths
from aisim_core.data.dsv41 import dsv41_systems_path
from aisim_core.sdk.deepseek_v41 import MODEL_PATH

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("field", ["systems_paths", "systems_path"])
def test_prediction_yaml_preserves_selected_silicon_root(field, monkeypatch):
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    root = str(dsv41_systems_path(tp_size=4, decoder_replay=False))
    settings = {
        "model": MODEL_PATH,
        "hardware": "b300_sxm",
        "backend": "sglang",
        "backend_version": "dev-c4ca651192e5",
        "database_mode": "SILICON",
        "workers": {"aggregated": {"parallelism": {"tensor": 4, "moe_tensor": 4}}},
        field: [root] if field == "systems_paths" else root,
    }
    document = yaml.safe_load(yaml.safe_dump({"engine": settings}))
    engine = EnginePredictionConfig.model_validate(document["engine"])
    metadata = _worker_performance_model_metadata(engine, engine.workers.aggregated)["config"]
    assert metadata["database_mode"] == "SILICON"
    assert metadata["tp_size"] == 4
    assert resolve_systems_paths(metadata["systems_paths"]) == (root,)
