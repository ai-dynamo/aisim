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


def test_feasible_shape_tokens_skips_and_logs_illegal_tp(monkeypatch, caplog):
    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", _reject_tp16)
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    tp8 = ParallelShape(tp=8, dp=1, moe_tp=1, moe_ep=8)
    tp16 = ParallelShape(tp=16, dp=1, moe_tp=1, moe_ep=16)
    tp2 = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)  # 20000 tokens, short of 25000

    feasible = feasible_shape_tokens([tp8, tp16, tp2], max_seq_len=25000, **_COMMON)

    assert feasible == {tp8: 80000}
    assert (
        "Skipped 1 parallel shape(s) that m cannot be modelled as (backend=trtllm): "
        "tp=16 dp=1 moe_tp=1 moe_ep=16: num_heads 40 should be divisible by tp_size 16"
    ) in caplog.text
    assert (
        "Excluded 1 parallel shape(s) whose KV cache cannot hold one 25000-token sequence "
        "(context length; backend=trtllm): tp=2 dp=1 moe_tp=1 moe_ep=2"
    ) in caplog.text


_GLM_DP_ATTENTION_REJECTION = (
    "GLM-5.3-Flash requires TP1/2/4/8 attention with DP=PP=CP=1 and MoE TP x EP = TP; "
    "data-parallel attention is not supported"
)
_DEEPSEEK_DP_ATTENTION_REJECTION = (
    "DeepSeek-V4.1 text baseline requires attention_dp_size=1, pp_size=1 and cp_size=1; "
    "DP Engram collectives and PP cache ownership need separate contracts"
)


def _reject_parallel_topology(reason):
    # Mirrors a model builder rejecting the shape inside the estimator, wrapped
    # by the memory estimator.
    def reject(model_path, system, backend, *, tp_size, attention_dp_size, **kwargs):
        if attention_dp_size > 1:
            try:
                raise NotImplementedError(reason)
            except NotImplementedError as cause:
                raise ValueError(
                    "unsupported model/backend/GPU for KV-cache estimation: "
                    f"model={model_path}, backend={backend}, gpu_sku={system}: {cause}"
                ) from cause
        return {"total_kv_size_tokens": tp_size * 1000000}

    return reject


@pytest.mark.parametrize(
    "reason",
    [_GLM_DP_ATTENTION_REJECTION, _DEEPSEEK_DP_ATTENTION_REJECTION],
    ids=["glm53flash", "deepseek_v41"],
)
def test_estimate_kv_tokens_flags_rejected_parallel_topology(monkeypatch, reason):
    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", _reject_parallel_topology(reason))
    with pytest.raises(IllegalParallelShape) as excinfo:
        estimate_kv_tokens(ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2), **_COMMON)
    # The inner builder reason is kept, not the estimator's wrapper text.
    assert str(excinfo.value) == reason


def test_feasible_shape_tokens_keeps_tp_when_dp_attention_is_rejected(monkeypatch, caplog):
    monkeypatch.setattr(
        kv_estimate_mod,
        "estimate_kv_cache",
        _reject_parallel_topology(_GLM_DP_ATTENTION_REJECTION),
    )
    caplog.set_level("WARNING", logger="aisim.sweeper.kv_estimate")
    dp2 = ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2)
    tp2 = ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2)

    feasible = feasible_shape_tokens([dp2, tp2], max_seq_len=1024, **_COMMON)

    assert feasible == {tp2: 2000000}
    assert "data-parallel attention is not supported" in caplog.text


def test_estimate_kv_tokens_propagates_combination_level_rejection(monkeypatch):
    # An unsupported backend is a property of the (model, backend) combination,
    # not of a parallel shape, so it must not be skipped as IllegalParallelShape.
    def reject_backend(model_path, system, backend, **kwargs):
        try:
            raise NotImplementedError("GLM-5.3-Flash currently supports vLLM and SGLang")
        except NotImplementedError as cause:
            raise ValueError(
                "unsupported model/backend/GPU for KV-cache estimation: "
                f"model={model_path}, backend={backend}, gpu_sku={system}: {cause}"
            ) from cause

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", reject_backend)
    with pytest.raises(ValueError, match="currently supports vLLM and SGLang") as excinfo:
        estimate_kv_tokens(ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2), **_COMMON)
    assert not isinstance(excinfo.value, IllegalParallelShape)


def test_estimate_kv_tokens_propagates_context_parallelism_rejection(monkeypatch):
    # CP is not a sweeper dimension. Its wrapper's inner text names
    # attention_dp_size=1, but the rejection is combination-level, not a shape.
    def reject_cp(model_path, system, backend, **kwargs):
        raise ValueError(
            "context parallelism is not supported for KV-cache estimation of this "
            f"model/backend (model={model_path}, backend={backend}, cp_size=2, dcp_size=1): "
            "sglang CP requires tp_size=1 and attention_dp_size=1 when cp_size>1"
        )

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", reject_cp)
    with pytest.raises(ValueError, match="context parallelism is not supported") as excinfo:
        estimate_kv_tokens(ParallelShape(tp=2, dp=1, moe_tp=1, moe_ep=2), **_COMMON)
    assert not isinstance(excinfo.value, IllegalParallelShape)


@pytest.mark.parametrize("name", ["cp_size", "pp_size", "attention_dp_size"])
def test_estimate_kv_tokens_propagates_parallel_size_validation_error(monkeypatch, name):
    # A positivity check is bad input, not a shape rejection. The builder names
    # the knob before construction, but the sweeper must not swallow the error.
    def reject_invalid_size(model_path, system, backend, **kwargs):
        raise ValueError(f"{name} must be a positive integer, got 0")

    monkeypatch.setattr(kv_estimate_mod, "estimate_kv_cache", reject_invalid_size)
    with pytest.raises(ValueError, match=f"{name} must be a positive integer") as excinfo:
        estimate_kv_tokens(ParallelShape(tp=1, dp=2, moe_tp=1, moe_ep=2), **_COMMON)
    assert not isinstance(excinfo.value, IllegalParallelShape)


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
