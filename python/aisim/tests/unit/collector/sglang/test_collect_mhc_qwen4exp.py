# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SGLang mHC collector's Qwen3.8-Flash-Next (GatedResidual) route: routing by
architecture, the kernel identity of each row-count branch, graph-legal stream use,
and the chained-call timing (each call on the previous call's output)."""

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
        synchronize=lambda *_device: None,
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


class _Out:
    """A tensor stand-in that names the call that wrote it."""

    def __init__(self, name, rows=1):
        self.name, self.shape, self.dtype = name, (rows, 10240), "bfloat16"

    def __repr__(self):
        return self.name


def _recording_module(log, *, rows: int, prepares_norm: bool):
    """A GatedResidual whose calls log the tensors they read and name the ones they write."""
    attn = _gated_residual(log, sm10x=rows == 1)
    count = iter(range(1, 1000))
    attn.hc_norm = lambda hyper: log.append(("hc_norm", hyper.name)) or _Out(f"norm{next(count)}", rows)

    def mix(hyper, normalized_input=None):
        log.append(("mix", hyper.name))
        normed = _Out(f"mixnorm{next(count)}", rows)
        return _Out("mixed", rows), (hyper, normed, "partials" if rows == 1 else None)

    def combine(block_output, residuals):
        log.append(("combine", residuals[0].name, residuals[1].name, residuals[2]))
        return _Out(f"stream{next(count)}", rows)

    def combine_and_normalize(block_output, residuals, next_norm):
        log.append(("combine_and_normalize", residuals[0].name, residuals[1].name, residuals[2]))
        n = next(count)
        return _Out(f"stream{n}", rows), _Out(f"prepared{n}", rows) if prepares_norm else None

    attn.mix, attn.combine, attn.combine_and_normalize = mix, combine, combine_and_normalize
    return attn, SimpleNamespace(hc_norm="ffn_norm")


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("hc_norm", [("hc_norm", "input"), ("hc_norm", "norm1"), ("hc_norm", "norm2")]),
        ("mix", [("mix", "input"), ("mix", "mixnorm1"), ("mix", "mixnorm2")]),
        (
            "combine",
            [
                ("combine", "input", "mixnorm1", None),
                ("combine", "stream2", "mixnorm1", None),
                ("combine", "stream3", "mixnorm1", None),
            ],
        ),
        (
            "combine_and_normalize",
            [
                ("combine_and_normalize", "input", "mixnorm1", None),
                ("combine_and_normalize", "stream2", "mixnorm1", None),
                ("combine_and_normalize", "stream3", "mixnorm1", None),
            ],
        ),
    ],
)
def test_each_chained_call_reads_the_previous_calls_output(monkeypatch, op, expected):
    log = []
    _install(monkeypatch, log)
    module = _load(monkeypatch)
    attn, ffn = _recording_module(log, rows=8, prepares_norm=False)
    step = module._qwen4exp_chain(attn, ffn, op, _Out("input", 8), _Out("block", 8))
    log.clear()  # the untimed mix that produces a combine's residuals
    for _ in range(3):
        step()
    assert log == expected


def test_one_row_combine_and_normalize_chains_the_streams_and_keeps_the_reads_norm(monkeypatch):
    """hc_combine_apply_norm reads the streams and the partials, not the residuals' norm
    (hyperconnection.py:329), so the prepared norm is not fed back into the chain."""
    log = []
    _install(monkeypatch, log)
    module = _load(monkeypatch)
    attn, ffn = _recording_module(log, rows=1, prepares_norm=True)
    step = module._qwen4exp_chain(attn, ffn, "combine_and_normalize", _Out("input"), _Out("block"))
    log.clear()
    step()
    step()
    assert log == [
        ("gate", "waits", "main"),
        ("combine_and_normalize", "input", "mixnorm1", "partials"),
        ("gate", "waits", "main"),
        ("combine_and_normalize", "stream2", "mixnorm1", "partials"),
    ]


def test_restart_points_the_chain_back_at_its_first_input(monkeypatch):
    log = []
    _install(monkeypatch, log)
    module = _load(monkeypatch)
    attn, ffn = _recording_module(log, rows=8, prepares_norm=False)
    step = module._qwen4exp_chain(attn, ffn, "combine", _Out("input", 8), _Out("block", 8))
    step()
    step.restart()
    log.clear()
    step()
    assert log == [("combine", "input", "mixnorm1", None)]


def test_one_row_mix_joins_the_gate_stream_it_forks_and_combine_forks_the_one_it_joins(monkeypatch):
    log = []
    _install(monkeypatch, log)
    module = _load(monkeypatch)
    attn, ffn = _recording_module(log, rows=1, prepares_norm=False)

    step = module._qwen4exp_chain(attn, ffn, "mix", _Out("input"), _Out("block"))
    step()
    step()
    assert log == [("mix", "input"), ("main", "waits", "gate"), ("mix", "mixnorm1"), ("main", "waits", "gate")]

    step = module._qwen4exp_chain(attn, ffn, "combine", _Out("input"), _Out("block"))
    log.clear()  # the untimed mix that produces the residuals
    step()
    assert log == [("gate", "waits", "main"), ("combine", "input", "mixnorm3", "partials")]


def test_multi_row_chains_leave_the_gate_stream_alone(monkeypatch):
    log = []
    _install(monkeypatch, log)
    module = _load(monkeypatch)
    attn, ffn = _recording_module(log, rows=8, prepares_norm=False)
    module._qwen4exp_chain(attn, ffn, "mix", _Out("input", 8), _Out("block", 8))()
    module._qwen4exp_chain(attn, ffn, "combine", _Out("input", 8), _Out("block", 8))()
    assert all(entry[1] != "waits" for entry in log)


def test_chained_calls_are_captured_once_and_timed_by_their_median_replay(monkeypatch):
    log = []
    _install(monkeypatch, log)
    module = _load(monkeypatch)
    torch = sys.modules["torch"]
    replays = iter([4.0] + [64.0, 32.0, 96.0])  # the warmup estimate, then three timed replays

    class _Graph:
        def replay(self):
            log.append("replay")

        def reset(self):
            log.append("reset")

    class _Capture:
        def __init__(self, graph):
            pass

        def __enter__(self):
            log.append("capture")

        def __exit__(self, *_exc):
            log.append("captured")

    class _Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def elapsed_time(self, _end):
            return next(replays)

    torch.device = lambda name: name
    torch.cuda.CUDAGraph, torch.cuda.graph, torch.cuda.Event = _Graph, _Capture, _Event
    monkeypatch.setattr(module, "worker_heartbeat", lambda: None)
    monkeypatch.setattr(module, "power_monitoring_only", lambda _device: __import__("contextlib").nullcontext())

    def step():
        log.append("call")

    step.restart = lambda: log.append("restart")
    result = module._time_chained_calls(device="cuda:0", step=step, num_warmup=1, num_iterations=3)

    calls = module._CHAIN_CALLS
    assert calls >= 16
    assert log == ["call", "restart", "capture", *["call"] * calls, "captured", *["replay"] * 4, "reset"]
    assert result == {"latency_ms": 64.0 / calls, "power_stats": None, "used_cuda_graph": True}


@pytest.mark.parametrize(("mix_ms", "norm_ms", "logged"), [(0.010, 0.004, 0.006), (0.004, 0.004, None)])
def test_mix_prenormed_row_is_the_mix_chain_minus_the_hc_norm_chain(monkeypatch, mix_ms, norm_ms, logged):
    _install(monkeypatch, [])
    module = _load(monkeypatch)
    torch = sys.modules["torch"]
    torch.device = lambda name: name
    torch.randn = lambda rows, _cols, **_kw: _Out("input", rows)
    torch.cuda.set_device = lambda _device: None
    torch.cuda.get_device_name = lambda _device: "B200"
    monkeypatch.setattr(module, "get_version", lambda _package: "0.5.23")
    monkeypatch.setattr(module, "_default_num_tokens", lambda _model: [4])
    attn = _gated_residual([], sm10x=True)
    ffn = SimpleNamespace(hc_norm=_Norm())
    monkeypatch.setattr(module, "_qwen4exp_hyper_connections", lambda _model, _device: (attn, ffn))
    monkeypatch.setattr(module, "_qwen4exp_kernel_source", lambda *_args: "sglang.gated_residual.hc_mix_splitk")
    monkeypatch.setattr(module, "_qwen4exp_chain", lambda _attn, _ffn, op, *_tensors: op)
    timings = {"mix": mix_ms, "hc_norm": norm_ms}
    monkeypatch.setattr(
        module,
        "_time_chained_calls",
        lambda *, step, **_kw: {"latency_ms": timings[step], "power_stats": "p", "used_cuda_graph": True},
    )
    rows = []
    monkeypatch.setattr(module, "_log_result", lambda **kwargs: rows.append(kwargs))

    def run():
        module._run_qwen4exp_hc_module(
            op="mix_prenormed", model_path=FP8, device="cuda:0", output_path="/tmp", perf_filename="mhc.txt"
        )

    if logged is None:
        with pytest.raises(RuntimeError, match="sweep failed"):
            run()
        assert rows == []
        return
    run()
    assert [(row["op"], row["num_tokens"], row["power_stats"]) for row in rows] == [("mix_prenormed", 4, None)]
    assert rows[0]["latency_ms"] == pytest.approx(logged)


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
