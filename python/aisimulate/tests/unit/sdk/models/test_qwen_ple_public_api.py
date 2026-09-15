# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public PLE configuration paths using the authored synthetic model fixture."""

import pytest

from aiconfigurator_core.sdk import engine, memory, models
from aiconfigurator_core.sdk.config import ModelConfig
from aiconfigurator_core.sdk.engine import compile_engine
from aiconfigurator_core.sdk.memory import estimate_kv_cache
from aiconfigurator_core.sdk.perf_database import get_database_view
from aiconfigurator_core.sdk.rust_engine_step import RustForwardPassPerfModel, _engine_config_json
from aiconfigurator_core.sdk.utils import _parse_hf_config_json
from aisimulate import aic
from aisimulate.runner import EngineReplayRunnerFactory
from aisimulate.sweeper.replay import BackendDeploymentSpec, ReplaySpec

from .test_qwen38_flash_next import _raw_config

pytestmark = pytest.mark.unit


@pytest.fixture
def model_path(monkeypatch):
    raw = _raw_config()
    info = _parse_hf_config_json(raw)
    info["raw_config"] = raw
    monkeypatch.setattr(models, "_get_model_info", lambda _: info)
    return "synthetic-qwen-ple"


@pytest.mark.parametrize("placement", ["resident", "pinned", "file"])
def test_compile_preserves_placement(model_path, placement):
    encoded = compile_engine(
        model_path,
        "b300_sxm",
        "sglang",
        "0.5.17",
        tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        qwen_ple_placement=placement,
        database_mode="SOL",
    )
    assert encoded


def test_compile_requires_explicit_placement(model_path):
    with pytest.raises(ValueError, match="qwen_ple_placement"):
        compile_engine(model_path, "b300_sxm", "sglang", "0.5.17", tp_size=8, moe_tp_size=1, moe_ep_size=8)


@pytest.mark.parametrize("placement", ["resident", "pinned", "file"])
def test_native_constructor_carries_placement(model_path, placement):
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
            "extra": {"qwen_ple_placement": placement},
        }
    )
    assert predictor.diagnostics()


def test_memory_uses_placement(model_path):
    estimates = {
        placement: estimate_kv_cache(
            model_path,
            "b300_sxm",
            "sglang",
            "0.5.17",
            tp_size=8,
            moe_tp_size=1,
            moe_ep_size=8,
            qwen_ple_placement=placement,
            max_num_tokens=128,
            max_batch_size=2,
            memory_fraction_kind="of_total",
            memory_fraction_value=0.8,
            gpu_memory_capacity_bytes_override=2**40,
        )
        for placement in ("resident", "pinned", "file")
    }
    assert all(result["source"] == "native" for result in estimates.values())
    assert estimates["resident"]["total_kv_size_tokens"] < estimates["pinned"]["total_kv_size_tokens"]
    assert estimates["pinned"]["total_kv_size_tokens"] == estimates["file"]["total_kv_size_tokens"]


def test_placement_changes_engine_cache_identity(model_path):
    database = get_database_view("b300_sxm", "sglang", "0.5.17", database_mode="SOL")
    identities = []
    for placement in ("resident", "pinned", "file"):
        model = models.get_model(
            model_path,
            ModelConfig(
                tp_size=8,
                moe_tp_size=1,
                moe_ep_size=8,
                qwen_ple_placement=placement,
            ),
            "sglang",
        )
        identities.append(_engine_config_json(model, database))
    assert len(set(identities)) == 3


def test_replay_capacity_forwards_placement(monkeypatch):
    captured = {}

    def estimate(*args, **kwargs):
        captured.update(kwargs)
        return 123

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", estimate)
    result = aic.materialize_aic_num_gpu_blocks(
        {
            "aic_backend": "sglang",
            "aic_model_path": "synthetic-qwen-ple",
            "aic_qwen_ple_placement": "pinned",
            "qwen_qsa_request_slots": 257,
            "qwen_qsa_page_size": 64,
            "qwen_mamba_state_slots": 1025,
        }
    )
    assert result["num_gpu_blocks"] == 123
    assert captured["qwen_ple_placement"] == "pinned"
    assert captured["qwen_qsa_request_slots"] == 257
    assert captured["qwen_qsa_page_size"] == 64
    assert captured["qwen_mamba_state_slots"] == 1025


def test_replay_constructor_receives_placement(model_path, monkeypatch):
    # Stop after public replay reaches the real compile path. Op data and GPU
    # measurements are separate qualification gates, so do not invent latency.
    class ReachedCompile(Exception):
        pass

    capacity = {}
    real_estimate = memory.estimate_num_gpu_blocks

    def estimate(*args, **kwargs):
        assert kwargs["qwen_qsa_request_slots"] == 257
        assert kwargs["qwen_qsa_page_size"] == 64
        assert kwargs["qwen_mamba_state_slots"] == 257
        assert kwargs["mamba_ssm_dtype"] == "bfloat16"
        capacity["explicit"] = real_estimate(*args, **kwargs)
        kwargs.pop("qwen_qsa_request_slots")
        kwargs.pop("qwen_qsa_page_size")
        kwargs.pop("qwen_mamba_state_slots")
        capacity["legacy"] = real_estimate(*args, **kwargs)
        return capacity["explicit"]

    def capture(*args, **kwargs):
        assert kwargs["qwen_ple_placement"] == "resident"
        compile_engine(*args, **kwargs)
        raise ReachedCompile("PLE replay compilation reached")

    monkeypatch.setattr(engine, "compile_engine", capture)
    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", estimate)
    spec = ReplaySpec(
        backend_deployment=BackendDeploymentSpec(
            deployment_mode="agg",
            backend="sglang",
            backend_version="0.5.17",
            num_workers=1,
            agg_engine_args={
                "worker_type": "aggregated",
                "engine_type": "sglang",
                "tensor_parallel_size": 8,
                "block_size": 64,
                "max_num_seqs": 2,
                "max_num_batched_tokens": 128,
                "timing_model": {
                    "type": "external",
                    "provider": "aic",
                    "config": {
                        "model": model_path,
                        "system": "b300_sxm",
                        "backend": "sglang",
                        "backend_version": "0.5.17",
                        "tp": 8,
                        "moe_tp_size": 1,
                        "moe_ep_size": 8,
                        "qwen_ple_placement": "resident",
                        "qwen_qsa_request_slots": 257,
                        "qwen_qsa_page_size": 64,
                        "qwen_mamba_state_slots": 257,
                        "mamba_ssm_dtype": "bfloat16",
                    },
                },
            },
        ),
        workload={"isl": 16, "osl": 2, "request_count": 1, "concurrency": 1},
        goal={"target": "throughput"},
    )
    with pytest.raises(Exception, match="PLE replay compilation reached"):
        EngineReplayRunnerFactory().create(worker_id=0).run(spec)
    assert 0 < capacity["explicit"] < capacity["legacy"]
