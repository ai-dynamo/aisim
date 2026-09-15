# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from aiconfigurator_core.sdk import engine, models
from aiconfigurator_core.sdk.config import ModelConfig
from aiconfigurator_core.sdk.engine import compile_engine
from aiconfigurator_core.sdk.memory import estimate_kv_cache
from aiconfigurator_core.sdk.perf_database import get_database_view
from aiconfigurator_core.sdk.rust_engine_step import RustForwardPassPerfModel, _engine_config_json
from aiconfigurator_core.sdk.utils import _parse_hf_config_json
from aisimulate import aic

from .test_qwen38_flash_next import _raw_config

pytestmark = pytest.mark.unit


@pytest.fixture
def model_path(monkeypatch):
    raw = _raw_config()
    raw["text_config"]["mamba_ssm_dtype"] = "float32"
    info = _parse_hf_config_json(raw)
    info["raw_config"] = raw
    monkeypatch.setattr(models, "_get_model_info", lambda _: info)
    return "synthetic-qwen-ssm"


@pytest.mark.parametrize("tp", [1, 8])
def test_override_changes_state_memory_and_cache_identity(model_path, tp):
    database = get_database_view("b300_sxm", "sglang", "0.5.17", database_mode="SOL")
    instances = [
        models.get_model(
            model_path,
            ModelConfig(
                tp_size=tp, moe_tp_size=1, moe_ep_size=tp, qwen_ple_placement="resident", mamba_ssm_dtype=dtype
            ),
            "sglang",
        )
        for dtype in (None, "float32", "bfloat16")
    ]
    default, fp32, bf16 = instances
    assert default._mamba_ssm_dtype == fp32._mamba_ssm_dtype == "float32"
    assert bf16._mamba_ssm_dtype == "bfloat16"
    assert default._gdn_state_bytes_per_request() == fp32._gdn_state_bytes_per_request()
    assert fp32._gdn_state_bytes_per_request() - bf16._gdn_state_bytes_per_request() == 36 * (48 // tp) * 128 * 128 * 2
    assert _engine_config_json(fp32, database) != _engine_config_json(bf16, database)


@pytest.mark.parametrize("tp", [1, 8])
def test_public_memory_and_compile_override(model_path, tp):
    common = dict(tp_size=tp, moe_tp_size=1, moe_ep_size=tp, qwen_ple_placement="resident")
    capacities = []
    for dtype in (None, "bfloat16"):
        assert compile_engine(
            model_path, "b300_sxm", "sglang", "0.5.17", **common, mamba_ssm_dtype=dtype, database_mode="SOL"
        )
        result = estimate_kv_cache(
            model_path,
            "b300_sxm",
            "sglang",
            "0.5.17",
            **common,
            mamba_ssm_dtype=dtype,
            qwen_mamba_state_slots=17,
            max_num_tokens=128,
            max_batch_size=2,
            memory_fraction_kind="of_total",
            memory_fraction_value=0.8,
            gpu_memory_capacity_bytes_override=2**40,
        )
        capacities.append(result["total_kv_size_tokens"])
    assert capacities[1] > capacities[0]


@pytest.mark.parametrize("dtype", ["auto", "int8", "BF16", False, 2])
def test_invalid_explicit_dtype_rejected(dtype):
    with pytest.raises(ValueError, match="mamba_ssm_dtype"):
        ModelConfig(mamba_ssm_dtype=dtype)


def test_replay_forwards_override(monkeypatch):
    captured = {}

    def estimate(*args, **kwargs):
        captured.update(kwargs)
        return 123

    monkeypatch.setattr(aic, "estimate_num_gpu_blocks", estimate)
    aic.materialize_aic_num_gpu_blocks(
        {"aic_model_path": "synthetic", "aic_backend": "sglang", "mamba_ssm_dtype": "bfloat16"}
    )
    assert captured["mamba_ssm_dtype"] == "bfloat16"


def test_native_constructor_forwards_override(model_path, monkeypatch):
    captured = {}
    real_compile = engine.compile_engine

    def compile_with_capture(*args, **kwargs):
        captured.update(kwargs)
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(engine, "compile_engine", compile_with_capture)
    predictor = RustForwardPassPerfModel.from_native(
        {
            "schema_version": 1,
            "model_name": model_path,
            "system_name": "b300_sxm",
            "backend": "sglang",
            "backend_version": "0.5.17",
            "tp_size": 8,
            "pp_size": 1,
            "attention_dp_size": 1,
            "moe_tp_size": 1,
            "moe_ep_size": 8,
            "database_mode": "SOL",
            "extra": {"qwen_ple_placement": "resident", "mamba_ssm_dtype": "bfloat16"},
        }
    )
    assert predictor.diagnostics()
    assert captured["mamba_ssm_dtype"] == "bfloat16"
