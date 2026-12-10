# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import inspect
import os
import sys
import types
from pathlib import Path

import pytest
from collector import case_generator, skips
from collector.op_plans import MoeCase

pytestmark = pytest.mark.unit

COLLECTOR_ROOT = Path(__file__).resolve().parents[4] / "collector"
_CUDA_SMS = (80, 86, 89, 90, 100, 103, 120)
_SYSTEM_ENTRIES = [entry for entry in skips.SKIPS if "system" in entry]


def _noop(*_args, **_kwargs):
    return None


def _stub_module(monkeypatch, name: str, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _install_xpu_stubs(monkeypatch):
    """Stand-ins for the framework imports of the vLLM XPU collectors; the getters stay real."""
    torch = _stub_module(
        monkeypatch,
        "torch",
        Tensor=object,
        float8_e4m3fn="float8_e4m3fn",
        xpu=types.SimpleNamespace(is_available=lambda: False),
    )
    torch.nn = _stub_module(monkeypatch, "torch.nn")
    torch.nn.functional = _stub_module(monkeypatch, "torch.nn.functional")
    for name in (
        "vllm",
        "vllm.attention",
        "vllm.attention.backends",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.fused_moe",
        "vllm.utils",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
    ):
        _stub_module(monkeypatch, name)
    _stub_module(monkeypatch, "vllm.attention.backends.registry", AttentionBackendEnum=object)
    _stub_module(monkeypatch, "vllm.platforms", current_platform=None, _Backend=object)
    sys.modules["vllm.utils"].__dict__.update(is_torch_equal_or_newer=_noop, resolve_obj_by_qualname=_noop)
    _stub_module(monkeypatch, "vllm.v1.attention.backends.utils", set_kv_cache_layout=_noop)
    _stub_module(monkeypatch, "vllm.version", __version__="0.28.0")
    _stub_module(monkeypatch, "vllm.config", set_current_vllm_config=_noop)
    _stub_module(monkeypatch, "vllm.model_executor.layers.fused_moe.layer", determine_expert_map=_noop)
    _stub_module(
        monkeypatch,
        "collector.helper",
        balanced_logits=_noop,
        benchmark_with_power=_noop,
        get_device_module=_noop,
        log_perf=_noop,
        power_law_logits_v3=_noop,
        xpu_graph_measure_enabled=_noop,
    )
    _stub_module(
        monkeypatch,
        "collector.vllm.utils_xpu",
        BatchSpec=object,
        create_and_prepopulate_kv_cache=_noop,
        create_common_attn_metadata=_noop,
        create_standard_kv_cache_spec=_noop,
        create_vllm_config=_noop,
        get_attention_backend=_noop,
        with_exit_stack=lambda function: function,
    )
    # The B60 case lists are planned on an XPU host, where sink shapes win the shared dedup.
    monkeypatch.setattr(case_generator, "_xpu_available", lambda: True)


def _load(monkeypatch, name: str):
    module_name = f"collector.vllm.{name}"
    spec = importlib.util.spec_from_file_location(module_name, COLLECTOR_ROOT / "vllm" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def xpu(monkeypatch):
    _install_xpu_stubs(monkeypatch)
    monkeypatch.delenv("COLLECTOR_MODEL_PATH", raising=False)
    return types.SimpleNamespace(attn=_load(monkeypatch, "collect_attn_xpu"), moe=_load(monkeypatch, "collect_moe_xpu"))


def _b60(cases, op):
    """What collect.py queues on a B60 run: the getter's cases after collector/skips.py."""
    kept, _skipped = skips.filter_cases(cases, backend="vllm", op=op, sm_version=None, system="b60")
    return kept


@pytest.mark.parametrize("value", [None, "", "b200_sxm"])
def test_xpu_collection_needs_a_known_system(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("COLLECTOR_SYSTEM", raising=False)
    else:
        monkeypatch.setenv("COLLECTOR_SYSTEM", value)
    with pytest.raises(RuntimeError, match="--gpu"):
        skips.xpu_system()


def test_collect_exports_the_gpu_name_as_the_system(monkeypatch):
    from collector.collect import export_collector_system

    monkeypatch.delenv("COLLECTOR_SYSTEM", raising=False)
    export_collector_system(None)
    assert "COLLECTOR_SYSTEM" not in os.environ
    export_collector_system("b60")
    assert skips.xpu_system() == "b60"


@pytest.mark.parametrize(
    "entry",
    [
        {"op": "moe", "system": "cri"},
        {"op": "moe", "system": "b60", "sm": [90]},
        {"op": "moe", "system": "b60", "sm_except": [90]},
    ],
)
def test_a_system_entry_names_a_known_xpu_system_and_no_sm(entry):
    with pytest.raises(ValueError, match="system"):
        skips._check([entry])


@pytest.mark.parametrize("sm", [*_CUDA_SMS, None])
def test_system_entries_apply_only_to_a_run_of_that_system(sm):
    assert _SYSTEM_ENTRIES
    for entry in _SYSTEM_ENTRIES:
        for op in skips._values(entry["op"]):
            assert not skips._applies(entry, "vllm", op, sm)
            assert not skips._applies(entry, "vllm", op, sm, "cri")
            assert skips._applies(entry, "vllm", op, None, "b60")


def test_xpu_rows_are_the_runner_arguments_in_list_form(xpu):
    # Entries match a row by field name, so each field must be the runner argument at that position.
    attention = list(inspect.signature(xpu.attn.run_attention_torch).parameters)[1:]  # after exit_stack
    assert tuple(attention[: len(xpu.attn.XpuAttentionCase._fields)]) == xpu.attn.XpuAttentionCase._fields
    moe = list(inspect.signature(xpu.moe.run_moe_torch).parameters)[: len(MoeCase._fields)]
    assert dict(zip(MoeCase._fields, moe, strict=True)) == {
        "moe_type": "moe_type",
        "num_tokens": "num_tokens_lists",
        "hidden_size": "hidden_size",
        "inter_size": "inter_size",
        "topk": "topk",
        "num_experts": "num_experts",
        "tp": "moe_tp_size",
        "ep": "moe_ep_size",
        "model_name": "model_name",
        "distribution": "distributed",
        "power_law_alpha": "power_law_alpha",
    }
    # Case IDs, checkpoints and --case-filter keep matching the list form the getters returned before.
    row = [1, 64, 8, 8, 128, True, False, 128, False]
    assert str(xpu.attn.XpuAttentionCase(*row)) == str(row)
    moe_row = ["fp8", [1, 2], 2048, 768, 8, 128, 1, 2, "Qwen/Qwen3-30B-A3B", "balanced", 0.0]
    assert str(MoeCase(moe_row[0], tuple(moe_row[1]), *moe_row[2:])) == str(moe_row)


_KEPT = {(8, 8, 128, 0), (8, 2, 64, 128)}
_LEFT_OUT = {(8, 8, 256, 0), (8, 8, 64, 1024), (64, 2, 128, 0), (8, 8, 128, 128)}
_SWEEPS = {
    "context": {
        "batch_sizes": [1, 2],
        "sequence_lengths": [16, 32],
        "max_tokens_self_attention": 1 << 20,
        "max_tokens_grouped_query_attention": 1 << 20,
        "max_kv_elements": 1 << 40,
    },
    "generation": {
        "batch_sizes": [1, 2],
        "sequence_lengths": [16, 32],
        "max_mha_tokens_per_step": 1 << 20,
        "max_xqa_tokens_per_step": 1 << 20,
        "min_batch_options_per_sequence": 1,
        "drop_largest_sequence_for_batch_at_least": 1 << 20,
    },
}


def _shape(case):
    return case.num_heads, case.num_kv_heads, case.head_dim, case.window_size


@pytest.mark.parametrize("phase", ["context", "generation"])
def test_b60_skips_leave_out_unsupported_attention_head_configs(xpu, monkeypatch, phase):
    heads = [
        types.SimpleNamespace(num_heads=n, num_kv_heads=kv, head_dim=hd, window_size=w, has_attention_sink=False)
        for n, kv, hd, w in [*_KEPT, *_LEFT_OUT]
    ]
    monkeypatch.setattr(xpu.attn, f"get_attention_{phase}_shape_sweeps", lambda _backend: [_SWEEPS[phase]])
    monkeypatch.setattr(xpu.attn, "get_attention_head_configs", lambda *_args, **_kwargs: heads)
    cases = getattr(xpu.attn, f"get_{phase}_attention_test_cases")()
    assert {_shape(case) for case in cases} == _KEPT | _LEFT_OUT
    assert _b60(cases, f"attention_{phase}") == [case for case in cases if _shape(case) in _KEPT]
    # Without the system (a CUDA plan or an unset --gpu) no system entry applies.
    assert skips.filter_cases(cases, backend="vllm", op=f"attention_{phase}", sm_version=None)[0] == cases


def test_b60_attention_plan_keeps_every_case(xpu):
    # The B60 grid on main: 14294 context and 24532 generation cases.
    for op, getter, count in (
        ("attention_context", xpu.attn.get_context_attention_test_cases, 14294),
        ("attention_generation", xpu.attn.get_generation_attention_test_cases, 24532),
    ):
        cases = _b60(getter(), op)
        assert len(cases) == count
        assert all(c.head_dim in (64, 128) and c.window_size in (0, 128) and c.q_per_kv <= 16 for c in cases)


def test_b60_moe_plan_leaves_out_tp_and_ep_together_and_keeps_balanced_routing(xpu):
    cases = xpu.moe.get_moe_test_cases()
    assert any(case.parallel == "tp_ep" for case in cases)
    kept = _b60(cases, "moe")
    assert kept == [case for case in cases if case.parallel != "tp_ep"]
    # The previous 152 power-law cases plus 76 balanced ones, which reach run_moe_torch as distributed="balanced".
    assert len(kept) == 228
    assert sum(case.distribution == "balanced" for case in kept) == 76
