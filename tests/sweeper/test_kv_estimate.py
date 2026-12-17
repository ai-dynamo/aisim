# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KV-cache feasibility wrapper around AIC Core's memory estimator."""

import pytest

import aisim.sweeper.kv_estimate as kv_estimate_mod
from aisim.sweeper.kv_estimate import (
    IllegalParallelShape,
    NoPerfDatabase,
    estimate_kv_tokens,
    feasible_shape_tokens,
    memory_fraction_kind,
    resolve_backend_version,
)
from aisim.sweeper.parallel_enum import ParallelShape
from aisim_core.sdk.errors import InvalidEngineConfigurationError, ModelBuildRefusal
from aisim_core.sdk.memory import KVCacheEstimator

_COMMON = {
    "model_name": "m",
    "hardware_sku": "hw",
    "backend": "trtllm",
    "backend_version": "v",
}


def test_memory_fraction_kind():
    assert memory_fraction_kind("trtllm") == "of_free"
    assert memory_fraction_kind("vllm") == "of_total"
    assert memory_fraction_kind("sglang") == "of_total"


def test_estimate_kv_tokens_returns_capacity(monkeypatch):
    monkeypatch.setattr(
        kv_estimate_mod,
        "estimate_kv_cache",
        lambda *args, **kwargs: {"total_kv_size_tokens": 123456},
    )
    sh = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)
    assert estimate_kv_tokens(sh, **_COMMON) == 123456


def test_estimate_kv_tokens_raises_vllm_swa_pipeline_parallelism(monkeypatch):
    def boom(*a, **k):
        raise ValueError(
            "pipeline parallelism is not supported for vLLM SlidingWindowSpec KV capacity "
            "(model=openai/gpt-oss-120b, backend=vllm, pp_size=2)"
        )

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", boom)
    shape = ParallelShape(tp=1, pp=2, dp=1, moe_tp=1, moe_ep=1)
    with pytest.raises(ValueError, match="pipeline parallelism is not supported for vLLM SlidingWindowSpec"):
        estimate_kv_tokens(shape, context_length=4096, **_COMMON)


def test_feasible_skips_swa_pp_and_keeps_other_shapes(monkeypatch, caplog):
    def fake(*_args, **kwargs):
        if kwargs.get("pp_size", 1) > 1:
            raise ValueError(
                "pipeline parallelism is not supported for vLLM SlidingWindowSpec KV capacity "
                "(model=m, backend=trtllm, pp_size=2)"
            )
        if kwargs.get("tp_size") == 8:
            raise ValueError("no KV budget: weights fill VRAM")
        return {"total_kv_size_tokens": 10_000}

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", fake)
    rejected = ParallelShape(tp=1, pp=2, dp=1, moe_tp=1, moe_ep=1)
    exhausted = ParallelShape(tp=8, dp=1, moe_tp=1, moe_ep=1)
    kept = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1)
    with caplog.at_level("WARNING"):
        feasible = feasible_shape_tokens([rejected, exhausted, kept], max_seq_len=1024, **_COMMON)
    assert feasible == {kept: 10_000}
    assert "pipeline parallelism is not supported for vLLM SlidingWindowSpec" in caplog.text


def test_estimate_kv_tokens_oom_returns_none(monkeypatch):
    def boom(*a, **k):
        raise ValueError("no KV budget: non-KV memory (361903882240 bytes) meets/exceeds the KV-cacheable budget")

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", boom)
    sh = ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2)
    assert estimate_kv_tokens(sh, **_COMMON) is None


def test_estimate_kv_tokens_propagates_other_errors(monkeypatch):
    def boom(*a, **k):
        raise ValueError("incompatible memory fraction")

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", boom)
    sh = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1)
    with pytest.raises(ValueError, match="incompatible") as excinfo:
        estimate_kv_tokens(sh, **_COMMON)
    assert not isinstance(excinfo.value, IllegalParallelShape)


def test_feasible_shape_tokens_propagates_other_errors(monkeypatch):
    def boom(*a, **k):
        raise ValueError("incompatible memory fraction")

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", boom)
    with pytest.raises(ValueError, match="incompatible") as excinfo:
        feasible_shape_tokens([ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)], max_seq_len=1024, **_COMMON)
    assert not isinstance(excinfo.value, IllegalParallelShape)


def test_feasible_shape_tokens_filters_short_and_oom_and_dedups(monkeypatch):
    # token capacity == tp_size * 10000; tp_size==1 OOMs (no KV budget).
    calls = []

    def fake(model_path, system, backend, *, tp_size, **k):
        calls.append(tp_size)
        if tp_size == 1:
            raise ValueError("no KV budget: ...")
        return {"total_kv_size_tokens": tp_size * 10000}

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", fake)
    big = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)  # 40000 -> feasible
    small = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)  # 20000 -> < max_seq_len -> dropped
    oom = ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2)  # None -> dropped

    feasible = feasible_shape_tokens(
        [big, big, small, oom],  # big repeated -> deduped
        model_name="m",
        hardware_sku="hw",
        backend="trtllm",
        backend_version="v",
        max_seq_len=25000,
    )
    assert set(feasible) == {big}
    assert feasible[big] == 40000
    assert calls == [4, 2, 1]  # one estimate per distinct shape


def _reject_tp16(model_path, system, backend, *, tp_size, **kwargs):
    # Mirrors the memory estimator wrapping the model builder's head-split assertion.
    if tp_size == 16:
        try:
            raise AssertionError("num_heads 40 should be divisible by tp_size 16 ")
        except AssertionError as cause:
            raise ValueError(
                "unsupported model/backend/GPU for KV-cache estimation: "
                f"model={model_path}, backend={backend}, gpu_sku={system}: {cause}"
            ) from cause
    return {"total_kv_size_tokens": tp_size * 10000}


def test_estimate_kv_tokens_flags_tp_that_does_not_split_heads(monkeypatch):
    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", _reject_tp16)
    with pytest.raises(IllegalParallelShape, match=r"^num_heads 40 should be divisible by tp_size 16$"):
        estimate_kv_tokens(ParallelShape(tp=16, dp=1, moe_tp=1, moe_ep=16), **_COMMON)


@pytest.mark.parametrize("pinned", [True, False])
def test_feasible_shape_tokens_skips_and_logs_illegal_tp(monkeypatch, caplog, pinned):
    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", _reject_tp16)
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    tp8 = ParallelShape(tp=8, dp=1, moe_tp=1, moe_ep=8)
    tp16 = ParallelShape(tp=16, dp=1, moe_tp=1, moe_ep=16)
    tp2 = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)  # 20000 tokens, short of 25000

    feasible = feasible_shape_tokens(
        [tp8, tp16, tp2], pinned_shapes={tp8, tp16, tp2} if pinned else (), max_seq_len=25000, **_COMMON
    )

    assert feasible == {tp8: 80000}
    assert (
        "Skipped 1 parallel shape(s) that m cannot be split into (backend=trtllm): "
        "tp=16 dp=1 moe_tp=1 moe_ep=16: num_heads 40 should be divisible by tp_size 16"
    ) in caplog.text
    assert (
        "Excluded 1 parallel shape(s) whose KV cache cannot hold one 25000-token sequence "
        "(context length; backend=trtllm): tp=2 dp=1 moe_tp=1 moe_ep=2"
    ) in caplog.text


def _reject_data_parallel_and_tp16(model_path, system, backend, *, tp_size, attention_dp_size, **kwargs):
    # Mirrors the memory estimator wrapping a model builder that has no contract for a shape.
    if attention_dp_size != 1:
        try:
            raise NotImplementedError("model m requires attention_dp_size=1 ")
        except NotImplementedError as cause:
            raise ModelBuildRefusal(
                "unsupported model/backend/GPU for KV-cache estimation: "
                f"model={model_path}, backend={backend}, gpu_sku={system}: {cause}"
            ) from cause
    return _reject_tp16(model_path, system, backend, tp_size=tp_size, **kwargs)


def test_feasible_shape_tokens_skips_and_logs_shapes_the_model_builder_refuses(monkeypatch, caplog):
    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", _reject_data_parallel_and_tp16)
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    dp2 = ParallelShape(tp=2, dp=2, moe_tp=1, moe_ep=4)
    tp4 = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)

    # The refused shape comes first: one refusal must not end the enumeration.
    feasible = feasible_shape_tokens([dp2, tp4], max_seq_len=25000, **_COMMON)

    assert feasible == {tp4: 40000}
    assert (
        "Skipped 1 parallel shape(s) that m cannot be split into (backend=trtllm): "
        "tp=2 dp=2 moe_tp=1 moe_ep=4: model m requires attention_dp_size=1"
    ) in caplog.text


def test_feasible_shape_tokens_counts_a_shape_without_kv_budget_as_estimated(monkeypatch):
    def fake(model_path, system, backend, *, tp_size, attention_dp_size, **kwargs):
        if attention_dp_size == 1:
            raise ValueError("no KV budget: ...")
        return _reject_data_parallel_and_tp16(
            model_path, system, backend, tp_size=tp_size, attention_dp_size=attention_dp_size, **kwargs
        )

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", fake)
    shapes = [ParallelShape(tp=2, dp=2, moe_tp=1, moe_ep=4), ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)]

    # The model was built for the second shape, so the first refusal is about the shape.
    assert feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON) == {}


@pytest.mark.parametrize("refused_first", [True, False])
@pytest.mark.parametrize("estimable", [None, "capacity", "no-kv-budget"])
def test_quantized_shard_rejection_does_not_count_as_estimated(monkeypatch, caplog, refused_first, estimable):
    # Use the real estimator wrapper to distinguish a failed build from a
    # successfully built memory model with zero KV capacity.
    invalid_config = ValueError("invalid shared expert configuration")
    invalid_shard = ValueError(
        "Invalid quantized MoE configuration: (moe_intermediate_size=1280 / moe_tp_size=4) "
        "% weight_block_size=128 != 0."
    )

    def build(cls, *args, tp_size, **kwargs):
        if tp_size == 1:
            raise invalid_config
        if tp_size == 4:
            raise invalid_shard
        weights = 100_000 if estimable == "no-kv-budget" else 0
        return cls(
            {
                "weights_bytes": weights,
                "activations_bytes": 0,
                "runtime_overhead_bytes": 0,
                "comm_overhead_bytes": 0,
                "non_kv_bytes": weights,
                "kv_size_per_token_bytes": 1,
                "gpu_memory_capacity_bytes": 100_000,
            }
        )

    monkeypatch.setattr(KVCacheEstimator, "from_request", classmethod(build))
    refused = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1)
    shard = ParallelShape(tp=4, dp=1, moe_tp=4, moe_ep=1)
    good = ParallelShape(tp=2, dp=1, moe_tp=2, moe_ep=1)
    shapes = [refused, shard] if refused_first else [shard, refused]
    if estimable is None:
        with pytest.raises(ModelBuildRefusal, match="invalid shared expert configuration") as error:
            feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)
        assert error.value.__cause__ is invalid_config
        assert "Skipped" not in caplog.text
    else:
        feasible = feasible_shape_tokens([*shapes, good], max_seq_len=1024, **_COMMON)
        assert set(feasible) == ({good} if estimable == "capacity" else set())
        assert "Skipped 2 parallel shape(s)" in caplog.text
        assert str(invalid_shard) in caplog.text


@pytest.mark.parametrize("refused_first", [True, False])
@pytest.mark.parametrize("include_sibling", [True, False])
@pytest.mark.parametrize("pinned", [True, False])
def test_quantized_shard_is_skipped_and_logged_for_pinned_shapes_too(
    monkeypatch, caplog, refused_first, include_sibling, pinned
):
    # A refusal a pinned shape does not propagate: a backend release that
    # cannot split the quantized shard. The shape is skipped with the builder's
    # reason, exactly like an enumerated one, and its sibling is returned.
    invalid_shard = ValueError("Invalid quantized MoE configuration: misaligned expert shard")

    def estimate(*args, moe_tp_size, **kwargs):
        if moe_tp_size == 4:
            try:
                raise invalid_shard
            except ValueError as cause:
                raise ModelBuildRefusal(f"unsupported model/backend/GPU for KV-cache estimation: {cause}") from cause
        return {"total_kv_size_tokens": 40000}

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", estimate)
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    refused = ParallelShape(tp=8, dp=1, moe_tp=4, moe_ep=2)
    good = ParallelShape(tp=4, dp=1, moe_tp=2, moe_ep=2)
    shapes = ([refused, good] if refused_first else [good, refused]) if include_sibling else [refused]

    feasible = feasible_shape_tokens(
        shapes, pinned_shapes={refused, good} if pinned else (), max_seq_len=1024, **_COMMON
    )

    assert feasible == ({good: 40000} if include_sibling else {})
    assert "Skipped 1 parallel shape(s)" in caplog.text
    assert "tp=8 dp=1 moe_tp=4 moe_ep=2: Invalid quantized MoE configuration: misaligned expert shard" in caplog.text


@pytest.mark.parametrize("refused_first", [True, False])
@pytest.mark.parametrize("pin_refused", [True, False])
def test_feasible_shape_tokens_preserves_pin_identity(monkeypatch, caplog, refused_first, pin_refused):
    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", _reject_data_parallel_and_tp16)
    refused = ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2)
    estimable = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)
    shapes = [refused, estimable] if refused_first else [estimable, refused]
    # A successful pin must not authorize skipping another refused pin. Conversely,
    # a pin elsewhere in the enumeration must not prevent skipping an automatic shape.
    pinned = {refused, estimable} if pin_refused else {estimable}
    if pin_refused:
        with pytest.raises(
            ValueError,
            match=r"^unsupported model/backend/GPU for KV-cache estimation: .*: model m requires attention_dp_size=1 $",
        ) as excinfo:
            feasible_shape_tokens(shapes, pinned_shapes=pinned, max_seq_len=1024, **_COMMON)
        assert isinstance(excinfo.value.__cause__, NotImplementedError)
        assert "Skipped" not in caplog.text
    else:
        assert feasible_shape_tokens(shapes, pinned_shapes=pinned, max_seq_len=1024, **_COMMON) == {estimable: 40000}


@pytest.mark.parametrize("sibling_tokens", [None, 512, 40000])
def test_cached_estimates_reapply_each_groups_refusal_policy(monkeypatch, sibling_tokens):
    refused = ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2)
    estimable = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)
    cause = NotImplementedError("model requires attention_dp_size=1")
    calls = []

    def estimate(shape, **kwargs):
        calls.append(shape)
        if shape == refused:
            raise ModelBuildRefusal(str(cause)) from cause
        return sibling_tokens

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_tokens", estimate)
    cache = {}
    expected = {estimable: sibling_tokens} if sibling_tokens is not None and sibling_tokens > 1024 else {}
    assert feasible_shape_tokens([refused, estimable], shape_estimates=cache, max_seq_len=1024, **_COMMON) == expected
    # A cached successful sibling outside this group cannot hide all-refused
    # automatic shapes; an authored refusal must also propagate on reuse.
    with pytest.raises(ModelBuildRefusal) as automatic:
        feasible_shape_tokens([refused], shape_estimates=cache, max_seq_len=1024, **_COMMON)
    with pytest.raises(ModelBuildRefusal) as authored:
        feasible_shape_tokens(
            [estimable, refused], pinned_shapes={refused}, shape_estimates=cache, max_seq_len=1024, **_COMMON
        )
    assert automatic.value is authored.value
    assert authored.value.__cause__ is cause
    assert calls == [refused, estimable]


@pytest.mark.parametrize(
    "shapes",
    [
        [ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2), ParallelShape(tp=2, dp=2, moe_tp=1, moe_ep=4)],
        # A tensor-parallel size the model cannot be split into does not show that it can be built.
        [ParallelShape(tp=16, dp=1, moe_tp=1, moe_ep=16), ParallelShape(tp=2, dp=2, moe_tp=1, moe_ep=4)],
    ],
    ids=["every-shape-refused", "refused-and-illegal-tp"],
)
def test_feasible_shape_tokens_raises_the_refusal_when_no_shape_can_be_estimated(monkeypatch, caplog, shapes):
    refusals = []

    def estimate(*args, **kwargs):
        try:
            return _reject_data_parallel_and_tp16(*args, **kwargs)
        except ModelBuildRefusal as exc:
            refusals.append(exc)
            raise

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", estimate)
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")

    with pytest.raises(
        ValueError,
        match=r"^unsupported model/backend/GPU for KV-cache estimation: .*: model m requires attention_dp_size=1 $",
    ) as excinfo:
        feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)

    assert excinfo.value is refusals[0]
    assert not isinstance(excinfo.value, IllegalParallelShape)
    assert isinstance(excinfo.value.__cause__, NotImplementedError)
    assert "Skipped" not in caplog.text


def test_feasible_shape_tokens_propagates_other_errors_after_an_estimated_shape(monkeypatch):
    def fake(model_path, system, backend, *, tp_size, **kwargs):
        if tp_size == 2:
            raise ValueError("incompatible memory fraction")
        return {"total_kv_size_tokens": tp_size * 10000}

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", fake)
    shapes = [ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)]

    with pytest.raises(ValueError, match="incompatible") as excinfo:
        feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)
    assert not isinstance(excinfo.value, IllegalParallelShape)


@pytest.mark.parametrize("failure_first", [True, False])
@pytest.mark.parametrize(
    "error_type",
    [
        KeyError,
        TypeError,
        RuntimeError,
        AssertionError,
        InvalidEngineConfigurationError,
        ValueError,
        NotImplementedError,
    ],
)
def test_feasible_shape_tokens_classifies_native_build_errors(monkeypatch, caplog, failure_first, error_type):
    # Exercise the real estimator's broad ValueError wrapper, not a hand-built
    # approximation of it. Plain builder validation/capability rejections are
    # distinct from unexpected faults and specialized caller-control errors.
    cause = error_type("native build failed")
    calls = []

    def build(cls, *args, tp_size, **kwargs):
        calls.append(tp_size)
        if tp_size == 2:
            raise cause
        # Synthetic memory with ample capacity; no prediction value is asserted.
        return cls(
            {
                "weights_bytes": 0,
                "activations_bytes": 0,
                "runtime_overhead_bytes": 0,
                "comm_overhead_bytes": 0,
                "non_kv_bytes": 0,
                "kv_size_per_token_bytes": 1,
                "gpu_memory_capacity_bytes": 100_000,
            }
        )

    monkeypatch.setattr(KVCacheEstimator, "from_request", classmethod(build))
    failed = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)
    estimable = ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4)
    shapes = [failed, estimable] if failure_first else [estimable, failed]

    if error_type in (ValueError, NotImplementedError):
        assert set(feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)) == {estimable}
        assert "Skipped 1 parallel shape(s)" in caplog.text
        assert calls == [shape.tp for shape in shapes]
    else:
        with pytest.raises(ValueError, match="^unsupported model/backend/GPU for KV-cache estimation:") as excinfo:
            feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)
        assert excinfo.value.__cause__ is cause
        assert calls == ([2] if failure_first else [4, 2])
        assert "Skipped" not in caplog.text


def test_feasible_shape_tokens_does_not_trust_a_refusal_prefix(monkeypatch):
    cause = NotImplementedError("unsupported shape")
    wrapper = ValueError(f"unsupported model/backend/GPU for KV-cache estimation: {cause}")

    def estimate(*args, tp_size, **kwargs):
        if tp_size == 2:
            raise wrapper from cause
        return {"total_kv_size_tokens": 10000}

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", estimate)
    shapes = [ParallelShape(tp=4, dp=1, moe_tp=1, moe_ep=4), ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)]
    with pytest.raises(ValueError) as excinfo:
        feasible_shape_tokens(shapes, max_seq_len=1024, **_COMMON)
    assert excinfo.value is wrapper
    assert excinfo.value.__cause__ is cause


def test_feasible_shape_tokens_resolves_version_when_missing(monkeypatch):
    monkeypatch.setattr(
        "aisim.sweeper.kv_estimate.get_latest_database_version",
        lambda *a, **k: None,
    )
    with pytest.raises(NoPerfDatabase):
        feasible_shape_tokens(
            [ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=1)],
            model_name="m",
            hardware_sku="nosuch_sku",
            backend="trtllm",
            max_seq_len=8192,
        )


def test_resolve_backend_version_missing(monkeypatch):
    monkeypatch.setattr(
        "aisim.sweeper.kv_estimate.get_latest_database_version",
        lambda *a, **k: None,
    )
    with pytest.raises(NoPerfDatabase):
        resolve_backend_version("nosuch_sku", "trtllm")


def test_feasible_shape_tokens_always_forwards_context_and_block_size(monkeypatch):
    """No-profile feasibility must pass context_length and kv_block_size like kv_load."""
    seen = []

    def fake(*args, **kwargs):
        seen.append(kwargs)
        return {"total_kv_size_tokens": 100_000}

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", fake)
    shape = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)
    feasible = feasible_shape_tokens(
        [shape],
        model_name="m",
        hardware_sku="hw",
        backend="vllm",
        backend_version="0.19.0",
        max_seq_len=2048,
        kv_block_size=64,
    )
    assert feasible[shape] == 100_000
    assert seen[0]["context_length"] == 2048
    assert seen[0]["kv_block_size"] == 64


def test_feasible_gpt_oss_swa_matches_kv_load_capacity(tmp_path, monkeypatch):
    """No-profile SWA feasibility capacity equals kv_load for the same shape/context/block."""
    from aisim.config.engine import resolve_block_size
    from aisim.sweeper import kv_load as kv_load_mod
    from aisim.sweeper.config import Workload
    from aisim.sweeper.kv_load import resolve_kv_load
    from aisim.sweeper.parallel_enum import ReplicaParallelConfig
    from aisim_core.sdk import memory

    gib = 1 << 30
    kv_budget_bytes = 8 * gib

    class _StubBackend:
        def _get_memory_usage(self, *a, **k):
            return {"weights": 0.0, "activations": 0.0, "others": 0.0, "nccl": 0.0, "kvcache": 0.0}

    class _StubDB:
        def __init__(self):
            self.backend = "vllm"
            self.version = "0.19.0"
            self.system_spec = {"gpu": {"mem_capacity": kv_budget_bytes}}

    monkeypatch.setattr(memory, "get_backend", lambda backend: _StubBackend())
    monkeypatch.setattr(memory.perf_database, "get_database", lambda *a, **k: _StubDB())

    shape = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1)
    model_name = "openai/gpt-oss-120b"
    context_length = 128
    block_size = resolve_block_size("vllm", None)
    common = dict(
        model_name=model_name,
        hardware_sku="h200_sxm",
        backend="vllm",
        backend_version="0.19.0",
        max_num_tokens=8192,
        max_batch_size=256,
        memory_fraction=1.0,
    )
    feasible = feasible_shape_tokens(
        [shape],
        max_seq_len=context_length,
        kv_block_size=block_size,
        **common,
    )
    systems_root = tmp_path / "systems"
    systems_root.mkdir()
    sample = {
        "deployment_mode": "agg",
        "model_name": model_name,
        "hardware_sku": "h200_sxm",
        "backend": "vllm",
        "aic_nextn": None,
        "context_length": context_length,
        "agg_block_size": None,
        "agg_max_num_batched_tokens": 8192,
        "agg_max_num_seqs": 256,
        "agg_gpu_memory_utilization": 1.0,
        "forward_pass_estimators": {"agg": {"config": {"systems_paths": [str(systems_root)]}}},
    }
    kv_load_mod._per_rank_capacity_tokens.cache_clear()
    try:
        load = resolve_kv_load(
            sample,
            workload=Workload(isl=32, osl=32, kv_load_ratio=1.0, request_count=1),
            parallel_config=ReplicaParallelConfig(shape, replicas=1),
            ratio=1.0,
            backend_version="0.19.0",
        )
    finally:
        kv_load_mod._per_rank_capacity_tokens.cache_clear()

    # Feasibility returns raw estimate tokens; load floors to whole engine pages.
    assert shape in feasible
    assert (feasible[shape] // block_size) * block_size == load.role_capacity_tokens["agg"] == 93_184


def test_ngram_shape_survives_the_two_batch_threshold(monkeypatch):
    """vLLM 0.32 at 1.5 GiB and context 32768: one in-flight batch fits, two do not.

    Ngram forces the one-batch reservation, so the shape stays. The same shape
    without ngram stays excluded.
    """
    import aisim_core.sdk.memory as memory

    gib = 1 << 30

    class _StubBackend:
        def _get_memory_usage(self, *a, **k):
            return {"weights": 0.0, "activations": 0.0, "others": 0.0, "nccl": 0.0, "kvcache": 0.0}

    class _StubDB:
        def __init__(self):
            self.backend = "vllm"
            self.version = "0.32.0"
            self.system_spec = {"gpu": {"mem_capacity": int(1.5 * gib)}}

    monkeypatch.setattr(memory, "get_backend", lambda backend: _StubBackend())
    monkeypatch.setattr(memory.perf_database, "get_database", lambda *a, **k: _StubDB())

    shape = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1)
    common = dict(
        model_name="openai/gpt-oss-120b",
        hardware_sku="h200_sxm",
        backend="vllm",
        backend_version="0.32.0",
        max_num_tokens=8192,
        max_batch_size=256,
        memory_fraction=1.0,
        max_seq_len=32768,
        kv_block_size=64,
    )
    ngram = feasible_shape_tokens([shape], speculation={"kind": "ngram"}, **common)
    plain = feasible_shape_tokens([shape], **common)
    assert shape in ngram
    assert shape not in plain


def test_timing_model_ngram_keeps_the_one_batch_shape(monkeypatch):
    """Ngram only under timing_model.config.speculation still forces one in-flight batch."""
    import aisim_core.sdk.memory as memory

    gib = 1 << 30

    class _StubBackend:
        def _get_memory_usage(self, *a, **k):
            return {"weights": 0.0, "activations": 0.0, "others": 0.0, "nccl": 0.0, "kvcache": 0.0}

    class _StubDB:
        def __init__(self):
            self.backend = "vllm"
            self.version = "0.32.0"
            self.system_spec = {"gpu": {"mem_capacity": int(1.5 * gib)}}

    monkeypatch.setattr(memory, "get_backend", lambda backend: _StubBackend())
    monkeypatch.setattr(memory.perf_database, "get_database", lambda *a, **k: _StubDB())

    shape = ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1)
    common = dict(
        model_name="openai/gpt-oss-120b",
        hardware_sku="h200_sxm",
        backend="vllm",
        backend_version="0.32.0",
        max_num_tokens=8192,
        max_batch_size=256,
        memory_fraction=1.0,
        max_seq_len=32768,
        kv_block_size=64,
    )
    timing_model = {"type": "external", "provider": "aic", "config": {"speculation": {"kind": "ngram"}}}
    kept = feasible_shape_tokens([shape], timing_model=timing_model, **common)
    plain = feasible_shape_tokens([shape], **common)
    assert shape in kept
    assert shape not in plain


def test_pp2_swa_load_keeps_the_pipeline_reason(tmp_path, monkeypatch):
    """A context-bound PP=2 SlidingWindowSpec shape keeps its rejection, not an empty budget."""
    import aisim_core.sdk.memory as memory
    from aisim.sweeper import kv_load as kv_load_mod
    from aisim.sweeper.config import Workload
    from aisim.sweeper.kv_load import InfeasibleKVCapacity, resolve_kv_load
    from aisim.sweeper.parallel_enum import ReplicaParallelConfig

    gib = 1 << 30

    class _StubBackend:
        def _get_memory_usage(self, *a, **k):
            return {"weights": 0.0, "activations": 0.0, "others": 0.0, "nccl": 0.0, "kvcache": 0.0}

    class _StubDB:
        def __init__(self):
            self.backend = "vllm"
            self.version = "0.32.0"
            self.system_spec = {"gpu": {"mem_capacity": 8 * gib}}

    monkeypatch.setattr(memory, "get_backend", lambda backend: _StubBackend())
    monkeypatch.setattr(memory.perf_database, "get_database", lambda *a, **k: _StubDB())

    shape = ParallelShape(tp=1, pp=2, dp=1, moe_tp=1, moe_ep=1)
    context_length = 4096
    assert (
        feasible_shape_tokens(
            [shape],
            model_name="openai/gpt-oss-120b",
            hardware_sku="h200_sxm",
            backend="vllm",
            backend_version="0.32.0",
            max_seq_len=context_length,
            max_num_tokens=8192,
            max_batch_size=256,
            memory_fraction=1.0,
            kv_block_size=64,
        )
        == {}
    )
    systems_root = tmp_path / "systems"
    systems_root.mkdir()
    sample = {
        "deployment_mode": "agg",
        "model_name": "openai/gpt-oss-120b",
        "hardware_sku": "h200_sxm",
        "backend": "vllm",
        "aic_nextn": None,
        "context_length": context_length,
        "agg_block_size": None,
        "agg_max_num_batched_tokens": 8192,
        "agg_max_num_seqs": 256,
        "agg_gpu_memory_utilization": 1.0,
        "forward_pass_estimators": {"agg": {"config": {"systems_paths": [str(systems_root)]}}},
    }
    kv_load_mod._per_rank_capacity_tokens.cache_clear()
    try:
        with pytest.raises(InfeasibleKVCapacity, match="pipeline parallelism is not supported") as excinfo:
            resolve_kv_load(
                sample,
                workload=Workload(isl=32, osl=32, kv_load_ratio=1.0, request_count=1),
                parallel_config=ReplicaParallelConfig(shape, replicas=1),
                ratio=1.0,
                backend_version="0.32.0",
            )
    finally:
        kv_load_mod._per_rank_capacity_tokens.cache_clear()
    assert "SlidingWindowSpec" in str(excinfo.value)
    assert "no KV budget" not in str(excinfo.value)


# --- integration: real AIC Core estimate ---


@pytest.mark.model("Qwen/Qwen3-32B")
def test_real_estimate_dense_qwen_feasible():
    ver = resolve_backend_version("h200_sxm", "trtllm")
    sh = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=1)  # dense Qwen3-32B
    tokens = estimate_kv_tokens(
        sh,
        model_name="Qwen/Qwen3-32B",
        hardware_sku="h200_sxm",
        backend="trtllm",
        backend_version=ver,
    )
    assert tokens is not None and tokens > 0


@pytest.mark.model("deepseek-ai/DeepSeek-V3")
def test_real_estimate_deepseek_two_gpus_oom():
    ver = resolve_backend_version("gb200", "trtllm")
    sh = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)  # MoE TEP at 2 GPUs
    tokens = estimate_kv_tokens(
        sh,
        model_name="deepseek-ai/DeepSeek-V3",
        hardware_sku="gb200",
        backend="trtllm",
        backend_version=ver,
    )
    assert tokens is None  # 2 GPUs cannot hold DeepSeek-V3 -> no KV budget
