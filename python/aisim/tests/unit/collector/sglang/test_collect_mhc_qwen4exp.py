# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SGLang mHC collector's Qwen3.8-Flash-Next (GatedResidual) route: routing by
architecture, the kernel identity of each row-count branch, and graph-legal stream use."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytestmark = pytest.mark.unit

MODULE_PATH = Path(__file__).resolve().parents[4] / "collector" / "sglang" / "collect_mhc_module.py"
ARCH = "Qwen4ExpForConditionalGeneration"
FP8 = "Qwen/Qwen3.8-Flash-Next-FP8"


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append((self.name, "waits", other.name))


def _install(monkeypatch, log):
    torch = ModuleType("torch")
    torch.bfloat16, torch.float16 = "bfloat16", "float16"
    torch.OutOfMemoryError = type("OutOfMemoryError", (Exception,), {})
    main = _Stream("main", log)
    torch.cuda = SimpleNamespace(
        OutOfMemoryError=type("CudaOutOfMemoryError", (Exception,), {}),
        empty_cache=lambda: None,
        synchronize=lambda: None,
        current_stream=lambda: main,
    )
    torch.no_grad = lambda: __import__("contextlib").nullcontext()
    monkeypatch.setitem(sys.modules, "torch", torch)
    hc_mix = ModuleType("sglang.kernels.ops.gemm.hc_mix")
    hc_mix.fused_hc_mix_supported = lambda normed, _down, _up: normed.shape[0] <= 16
    for name in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.gemm"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, hc_mix.__name__, hc_mix)


def _load(monkeypatch):
    spec = importlib.util.spec_from_file_location("mhc_qwen4exp_target", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Tensor:
    def __init__(self, rows, dtype="bfloat16"):
        self.shape = (rows, 10240)
        self.dtype = dtype
        self.is_cuda = True


def _gated_residual(log, *, sm10x: bool):
    """A GatedResidual's dispatch attributes as layers/hyperconnection.py:121-196 sets them."""
    attn = SimpleNamespace(
        hc_count=4,
        hidden_size=2560,
        _jit_mix_ok=sm10x,
        _jit_combine_ok=True,
        _split_combine_ok=True,
        _gate_stream=_Stream("gate", log) if sm10x else None,
        hc_norm=lambda hyper_input: _Tensor(hyper_input.shape[0]),
        input_mix_weight_down=SimpleNamespace(weight=None),
        input_mix_weight_up=SimpleNamespace(weight=None),
    )
    attn.hc_norm._jit_group_size = 2560
    return attn


class _Norm:
    _jit_group_size = 2560
    group_size = 2560
    weight = SimpleNamespace(dtype="bfloat16")

    def __call__(self, hyper_input):
        return _Tensor(hyper_input.shape[0])


@pytest.mark.parametrize(
    ("sm10x", "op", "rows", "expected"),
    [
        (True, "mix", 1, "grouped_gemma_rmsnorm_jit+hc_mix_splitk+hc_combine_gate"),
        (True, "mix", 24, "grouped_gemma_rmsnorm_jit+hc_mix_splitk"),
        (True, "mix", 25, "grouped_gemma_rmsnorm_jit+torch_compile_mix"),
        (True, "mix_prenormed", 1, "hc_mix_splitk+hc_combine_gate"),
        (False, "mix", 16, "grouped_gemma_rmsnorm_jit+fused_hc_mix"),
        (False, "mix", 17, "grouped_gemma_rmsnorm_jit+torch_compile_mix"),
        (True, "combine", 1, "hc_combine_apply"),
        (True, "combine_and_normalize", 1, "hc_combine_apply_norm"),
        (False, "combine", 32, "hc_combine_split"),
        (False, "combine", 33, "hc_combine"),
        (False, "combine_and_normalize", 1, "hc_combine_split+no_norm"),
    ],
)
def test_kernel_source_names_the_branch_gated_residual_takes(monkeypatch, sm10x, op, rows, expected):
    log = []
    _install(monkeypatch, log)
    module = _load(monkeypatch)
    attn = _gated_residual(log, sm10x=sm10x)
    attn.hc_norm = _Norm()
    source = module._qwen4exp_kernel_source(attn, op, rows, _Tensor(rows), _Tensor(rows), _Norm())
    assert source == f"sglang.gated_residual.{expected}"


def test_one_row_mix_joins_the_gate_stream_it_forks_and_combine_forks_the_one_it_joins(monkeypatch):
    log = []
    _install(monkeypatch, log)
    module = _load(monkeypatch)
    attn = _gated_residual(log, sm10x=True)
    attn.mix = lambda hyper_input, **_kw: ("mixed", (hyper_input, "normed", "partials"))
    attn.combine = lambda block_output, residuals: log.append(("combine", residuals[2]))

    module._qwen4exp_kernel(attn, None, "mix", _Tensor(1), _Tensor(1))()
    assert log == [("main", "waits", "gate")]

    log.clear()
    kernel = module._qwen4exp_kernel(attn, None, "combine", _Tensor(1), _Tensor(1))
    log.clear()  # the untimed mix that produces the residuals
    kernel()
    assert log == [("gate", "waits", "main"), ("combine", "partials")]


def test_multi_row_calls_leave_the_gate_stream_alone(monkeypatch):
    log = []
    _install(monkeypatch, log)
    module = _load(monkeypatch)
    attn = _gated_residual(log, sm10x=True)
    attn.mix = lambda hyper_input, **_kw: ("mixed", (hyper_input, "normed", None))
    attn.combine = lambda block_output, residuals: log.append(("combine", residuals[2]))

    module._qwen4exp_kernel(attn, None, "mix", _Tensor(8), _Tensor(8))()
    module._qwen4exp_kernel(attn, None, "combine", _Tensor(8), _Tensor(8))()
    assert log == [("combine", None)]


@pytest.mark.parametrize("used_cuda_graph", [True, False])
def test_a_row_times_graph_calls_back_to_back_in_one_captured_graph(monkeypatch, used_cuda_graph):
    """One call per graph times graph.replay()'s host cost wherever the call is shorter (about 4-8 us)."""
    _install(monkeypatch, [])
    sys.modules["torch"].device = lambda name: ("device", name)
    module = _load(monkeypatch)
    calls, seen = [], {}

    @__import__("contextlib").contextmanager
    def benchmark_with_power(**kwargs):
        seen.update(kwargs)
        for _ in range(kwargs["repeat_n"]):  # the capture: repeat_n calls, back to back
            kwargs["kernel_func"]()
        yield {"latency_ms": 0.0035, "used_cuda_graph": used_cuda_graph}

    monkeypatch.setattr(module, "benchmark_with_power", benchmark_with_power)
    run = lambda: module._benchmark_mhc_kernel(
        device="cuda:0", kernel_func=lambda: calls.append(1), num_warmup=5, num_iterations=20
    )
    if not used_cuda_graph:
        with pytest.raises(RuntimeError, match="did not use CUDA Graph"):
            run()
        return
    assert run()["latency_ms"] == 0.0035
    assert module._GRAPH_CALLS == 32 and len(calls) == 32
    assert {k: seen[k] for k in ("repeat_n", "use_cuda_graph", "allow_graph_fail", "num_warmups", "num_runs")} == {
        "repeat_n": 32,
        "use_cuda_graph": True,
        "allow_graph_fail": False,
        "num_warmups": 5,
        "num_runs": 20,
    }


def test_worker_routes_the_qwen4exp_architecture_to_the_gated_residual_sweep(monkeypatch):
    _install(monkeypatch, [])
    module = _load(monkeypatch)
    monkeypatch.setattr(module, "get_version", lambda _package: "0.5.23")
    routed = []
    monkeypatch.setattr(module, "_run_qwen4exp_hc_module", lambda **kwargs: routed.append(kwargs))
    monkeypatch.setattr(module, "run_mhc_module", lambda **_kwargs: pytest.fail("DSV4 sweep ran for Qwen4-Exp"))

    module.run_mhc_module_worker("combine_and_normalize", FP8, ARCH, perf_filename="/tmp/out/mhc_module_perf.txt")

    assert routed == [
        {
            "op": "combine_and_normalize",
            "model_path": FP8,
            "device": "cuda:0",
            "output_path": "/tmp/out",
            "perf_filename": "mhc_module_perf.txt",
        }
    ]
    assert module._ARCHITECTURE_COMPAT[ARCH] == "sglang==0.5.23"
