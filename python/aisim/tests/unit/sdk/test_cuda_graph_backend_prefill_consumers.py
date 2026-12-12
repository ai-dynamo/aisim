# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang ``--cuda-graph-backend-prefill`` survives every SDK, CLI, Sweeper and Replay boundary.

These tests pin configuration transport, validation and the provenance note,
not prediction accuracy. The launch-table selection and its labels are covered
by the Rust ``qwen38`` unit tests and ``test_qwen4_exp_sglang.py``.
"""

import pytest

from aisim.compiler import _worker_engine_args
from aisim.config.engine import EnginePredictionConfig
from aisim.output import format_prediction_stdout
from aisim.runner import _materialize_engine_role
from aisim.sdk.task_v2 import Task
from aisim.sweeper.config import SearchSpace
from aisim_core import _native
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel
from aisim_core.sdk.config import ModelConfig

pytestmark = pytest.mark.unit

FIELD = "cuda_graph_backend_prefill"
QWEN35 = "Qwen/Qwen3.5-35B-A3B"


def test_values_come_from_the_core_and_unset_is_unknown():
    assert _native.CUDA_GRAPH_BACKENDS_PREFILL == ("full", "breakable", "disabled")
    assert ModelConfig().cuda_graph_backend_prefill is None
    for value in _native.CUDA_GRAPH_BACKENDS_PREFILL:
        assert ModelConfig(cuda_graph_backend_prefill=value).cuda_graph_backend_prefill == value
    for invalid in ("tc_piecewise", "Disabled", "", True):
        with pytest.raises(ValueError, match="cuda_graph_backend_prefill must be one of"):
            ModelConfig(cuda_graph_backend_prefill=invalid)


@pytest.mark.parametrize("value", [None, "breakable", "full", "disabled"])
def test_engine_yaml_saved_config_and_replay_preserve_the_backend(value):
    engine = EnginePredictionConfig(
        model=QWEN35,
        hardware="h200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        workers={"aggregated": {"kv_cache": {"capacity": {"type": "fixed", "blocks": 100}}}},
        **({FIELD: value} if value is not None else {}),
    )
    restored = EnginePredictionConfig.model_validate_json(engine.model_dump_json())
    assert restored.cuda_graph_backend_prefill == value
    payload = _worker_engine_args(restored, restored.workers.aggregated, "aggregated", transfer_bytes_per_token=None)
    config = payload["timing_model"]["config"]
    assert config.get(FIELD) == value
    # Unset stays out of the timing payload; it is never filled with a default.
    assert (FIELD in config) == (value is not None)
    role = _materialize_engine_role("sglang", "0.5.23", {}, payload, "aggregated")
    assert role["rank"]["timing_model"]["config"].get(FIELD) == value


def test_engine_yaml_rejects_an_invalid_backend_and_afd():
    with pytest.raises(ValueError, match="cuda_graph_backend_prefill must be one of"):
        EnginePredictionConfig(model=QWEN35, hardware="h200_sxm", cuda_graph_backend_prefill="tc_piecewise")
    from aisim.config.common import AFD_UNSUPPORTED_MODEL_CONTROLS, ENGINE_MODEL_CONTROL_FIELDS

    assert FIELD in ENGINE_MODEL_CONTROL_FIELDS
    assert FIELD in AFD_UNSUPPORTED_MODEL_CONTROLS


@pytest.mark.parametrize("key", [FIELD, f"aic_{FIELD}"])
def test_flat_replay_backend_reaches_timing(key):
    role = _materialize_engine_role(
        "sglang",
        "0.5.23",
        {},
        {"aic_model_path": QWEN35, "aic_system": "h200_sxm", "num_gpu_blocks": 100, key: "disabled"},
        "aggregated",
    )
    assert role["rank"]["timing_model"]["config"][FIELD] == "disabled"
    assert key not in role["rank"]


def test_flat_replay_null_backend_is_unset():
    role = _materialize_engine_role(
        "sglang",
        "0.5.23",
        {},
        {"aic_model_path": QWEN35, "aic_system": "h200_sxm", "num_gpu_blocks": 100, FIELD: None},
        "aggregated",
    )
    assert FIELD not in role["rank"]["timing_model"]["config"]


def test_canonical_config_round_trips_and_rejects_unpriceable_requests():
    base = {
        "model": QWEN35,
        "system": "h200_sxm",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "worker_type": "aggregated",
        "tp": 4,
        "moe_tp_size": 4,
        "moe_ep_size": 1,
        "estimation_mode": "op_level",
    }
    assert FIELD not in ForwardPassPerfModelConfig(**base).to_dict()
    assert ForwardPassPerfModelConfig(**base, cuda_graph_backend_prefill="full").to_dict()[FIELD] == "full"
    for controls, message in [
        ({"backend": "vllm"}, "cuda_graph_backend_prefill requires backend=sglang"),
        ({"estimation_mode": "fpm_interpolation"}, "fpm_interpolation does not support cuda_graph_backend_prefill"),
    ]:
        with pytest.raises(Exception, match=message):
            RustForwardPassPerfModel.best_available({**base, **controls, FIELD: "disabled"})
    with pytest.raises(Exception, match="unknown variant"):
        RustForwardPassPerfModel.best_available({**base, FIELD: "tc_piecewise"})


def test_task_carries_the_backend_to_the_model_config_and_round_trips():
    import yaml

    task = Task(
        serving_mode="agg",
        model_path=QWEN35,
        system_name="h200_sxm",
        backend_name="sglang",
        backend_version="0.5.23",
        cuda_graph_backend_prefill="disabled",
    )
    restored = Task.from_yaml(yaml.safe_load(task.to_yaml()))
    assert restored.cuda_graph_backend_prefill == "disabled"
    assert restored.build_model_config(role="agg").cuda_graph_backend_prefill == "disabled"
    with pytest.raises(ValueError, match="cuda_graph_backend_prefill must be one of"):
        Task(cuda_graph_backend_prefill="eager")
    from aisim.sdk.task_v1_compat import _CONFIG_SCALARS, _TOP_PASSTHROUGH

    assert FIELD in _TOP_PASSTHROUGH
    assert FIELD in _CONFIG_SCALARS


def test_sweeper_fixes_the_backend_for_an_sglang_only_search():
    space = SearchSpace(
        model_name=QWEN35, hardware_sku="h200_sxm", backend=["sglang"], cuda_graph_backend_prefill="full"
    )
    assert SearchSpace.model_validate_json(space.model_dump_json()).cuda_graph_backend_prefill == "full"
    with pytest.raises(ValueError, match="require a search with backend=sglang only"):
        SearchSpace(
            model_name=QWEN35, hardware_sku="h200_sxm", backend=["sglang", "vllm"], cuda_graph_backend_prefill="full"
        )
    with pytest.raises(ValueError, match="cuda_graph_backend_prefill must be one of"):
        SearchSpace(model_name=QWEN35, hardware_sku="h200_sxm", cuda_graph_backend_prefill="eager")


def test_capacity_estimation_carries_the_backend_to_the_model(monkeypatch):
    from aisim_core.sdk import memory

    captured = {}
    original = memory.build_model_config

    def build_config(**kwargs):
        captured["config"] = original(**kwargs)
        raise RuntimeError("stop before database access")

    monkeypatch.setattr(memory, "build_model_config", build_config)
    with pytest.raises(RuntimeError, match="stop before database access"):
        memory.KVCacheEstimator.from_request(
            QWEN35,
            "h200_sxm",
            "sglang",
            max_num_tokens=1,
            max_batch_size=1,
            tp_size=4,
            moe_tp_size=4,
            cuda_graph_backend_prefill="disabled",
        )
    assert captured["config"].cuda_graph_backend_prefill == "disabled"


def test_prediction_output_prints_each_provenance_note():
    note = "context_host_launch: prefill graph backend unknown; priced as breakable"
    summary = {
        "prediction_provenance": {
            "aggregated": {
                "estimator": "op_level",
                "timing_source": "aic",
                "data_version": "0.5.23",
                "database_mode": "HYBRID",
                "notes": [note],
            }
        }
    }
    lines = format_prediction_stdout(summary, "table").splitlines()
    assert lines[-2:] == [
        "Timing (aggregated): estimator=op_level; source=aic; data_version=0.5.23; database_mode=HYBRID",
        f"Timing (aggregated) note: {note}",
    ]
