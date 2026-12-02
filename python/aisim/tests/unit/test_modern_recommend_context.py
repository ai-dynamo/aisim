# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from aisim.compiler import _worker_engine_args
from aisim.config.cli import CoreRecommendationConfig
from aisim.config.engine import EnginePredictionConfig
from aisim.recommend import recommendation_to_sweeper
from aisim.sweeper import model_hw
from aisim.sweeper.deploy import _engine_args_payload
from aisim.sweeper.parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
from aisim.sweeper.sample import unroll_sample

pytestmark = pytest.mark.unit


def _recommendation_config():
    return CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "model": "Qwen/Qwen3-32B",
                "hardware": "h200_sxm",
                "mode": "disaggregated",
                "context_length": 1_000_000,
                "workers": {
                    "prefill": {"context_length": 64_000},
                    "decode": {"context_length": 128_000},
                },
            },
            "optimization": {
                "target": "throughput_per_gpu",
                "constraints": {"max_candidate_gpus": 8},
            },
        }
    )


def test_recommendation_context_limits_reach_search_space():
    search = recommendation_to_sweeper(_recommendation_config())

    assert search.search_space.context_length == 1_000_000
    assert search.search_space.prefill_context_length == 64_000
    assert search.search_space.decode_context_length == 128_000


def test_aggregate_worker_context_limit_must_use_engine_field():
    config = _recommendation_config().model_dump(mode="python")
    config["engine"]["workers"]["aggregated"] = {"context_length": 64_000}

    with pytest.raises(ValueError, match="engine.context_length"):
        CoreRecommendationConfig.model_validate(config)


@pytest.mark.parametrize(
    ("role", "context_length", "minimum"),
    [("prefill", 1023, 1025), ("prefill", 1024, 1025), ("decode", 1151, 1152)],
)
def test_role_context_limits_cover_configured_workload(role, context_length, minimum):
    config = _recommendation_config().model_dump(mode="python")
    config["traffic"] = {
        "source": {"type": "synthetic", "input_tokens": 1024, "output_tokens": 128},
        "load": {"type": "concurrency", "concurrency": 1},
        "stop": {"requests": 1},
    }
    CoreRecommendationConfig.model_validate(config)
    config["engine"]["workers"][role]["context_length"] = context_length

    with pytest.raises(ValueError, match=f"{role}.*{minimum}"):
        CoreRecommendationConfig.model_validate(config)

    config["engine"]["workers"][role]["context_length"] = minimum
    CoreRecommendationConfig.model_validate(config)


def test_role_context_limits_cover_default_workload_without_traffic():
    config = _recommendation_config().model_dump(mode="python")
    config["engine"]["workers"]["prefill"]["context_length"] = 1024

    with pytest.raises(ValueError, match="prefill.*1025"):
        CoreRecommendationConfig.model_validate({**config, "traffic": None})


def test_worker_context_limit_overrides_engine_context_for_prediction():
    engine = EnginePredictionConfig(
        model="Qwen/Qwen3-32B",
        hardware="h200_sxm",
        backend="trtllm",
        context_length=1_000_000,
        workers={"aggregated": {}},
    )
    worker = engine.workers.aggregated
    assert worker is not None
    worker.context_length = 64_000

    payload = _worker_engine_args(engine, worker, "agg", transfer_bytes_per_token=None)

    assert payload["max_model_len"] == 64_000


def test_disagg_sample_preserves_role_context_limits():
    search = recommendation_to_sweeper(_recommendation_config()).search_space
    shape = ParallelShape(tp=1, pp=1, dp=1, moe_tp=1, moe_ep=1)
    parallel = DisaggParallelConfig(
        prefill=ReplicaParallelConfig(shape=shape, replicas=1),
        decode=ReplicaParallelConfig(shape=shape, replicas=1),
    )
    selection = {
        "deployment_mode": "disagg",
        "backend": "vllm",
        "prefill_max_num_batched_tokens": 8192,
        "prefill_max_num_seqs": 1,
        "decode_max_num_batched_tokens": 8192,
        "decode_max_num_seqs": 256,
    }

    sample = unroll_sample(search_space=search, selection=selection, parallel_config=parallel)

    assert sample["prefill_context_length"] == 64_000
    assert sample["decode_context_length"] == 128_000

    payload = _engine_args_payload(sample, "prefill", backend_version="0.24.0")
    assert payload["max_model_len"] == 64_000
    decode_payload = _engine_args_payload(sample, "decode", backend_version="0.24.0")
    assert decode_payload["max_model_len"] == 128_000

    for role in ("prefill", "decode"):
        sample[f"{role}_context_length"] = None
        assert _engine_args_payload(sample, role, backend_version="0.24.0")["max_model_len"] == 1_000_000
    sample["context_length"] = None
    for role in ("prefill", "decode"):
        assert "max_model_len" not in _engine_args_payload(sample, role, backend_version="0.24.0")


def test_role_context_limits_work_without_shared_model_context(monkeypatch):
    shape = ParallelShape(tp=1, pp=1, dp=1, moe_tp=1, moe_ep=1)
    parallel = DisaggParallelConfig(
        prefill=ReplicaParallelConfig(shape=shape, replicas=1),
        decode=ReplicaParallelConfig(shape=shape, replicas=1),
    )
    seen = {}

    monkeypatch.setattr(
        model_hw,
        "resolve_model_hardware",
        lambda *args, **kwargs: SimpleNamespace(max_context=None, is_moe=False, enable_wideep=False),
    )
    monkeypatch.setattr(model_hw, "enumerate_disagg_configs", lambda **kwargs: [parallel])

    def feasible(shapes, **kwargs):
        seen[kwargs["max_seq_len"]] = True
        return dict.fromkeys(shapes, 1)

    monkeypatch.setattr(model_hw, "feasible_shape_tokens", feasible)

    result = model_hw.parallel_configs_for(
        "example/model",
        "example-gpu",
        gpu_budget=2,
        deployment_mode="disagg",
        backend="vllm",
        role_max_seq_len={"prefill": 64_000, "decode": 128_000},
    )

    assert result == [parallel]
    assert seen == {64_000: True, 128_000: True}


@pytest.mark.parametrize("roots", [None, ["default"]])
@pytest.mark.parametrize("pinned", [False, True])
def test_compiled_timing_keeps_request_roots_only_when_a_dataset_is_pinned(monkeypatch, roots, pinned):
    import aisim_core.data.ensure as ensure
    from aisim.sweeper.forward_pass_estimator import request_systems_paths, resolve_systems_paths

    monkeypatch.setattr(ensure, "pin_from_environment", lambda: object() if pinned else None)
    engine = EnginePredictionConfig(
        model="Qwen/Qwen3-32B",
        hardware="h200_sxm",
        backend="trtllm",
        workers={"aggregated": {}},
        **({"systems_paths": roots} if roots is not None else {}),
    )

    payload = _worker_engine_args(engine, engine.workers.aggregated, "agg", transfer_bytes_per_token=None)

    # A pinned dataset is resolved at construction, so compilation must not freeze the packaged default root.
    # Without a pin both forms name the same data; consumers such as Dynamo replay keep reading expanded roots.
    expected = list((request_systems_paths if pinned else resolve_systems_paths)(roots))
    assert not pinned or (roots is None) == ("default" not in expected)  # the token survives only when pinned
    assert payload["timing_model"]["config"]["systems_paths"] == expected
    assert pinned or expected  # unpinned roots are never empty
