# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang GDN speculative target-verify rows (collector/sglang/collect_gdn.py run_gdn_verify_benchmark).

The SGLang kernels are replaced by recorders, so the tests check which kernel each
verify lane times, the rows it writes and the serving-shaped inputs it hands each
kernel, without a GPU or SGLang. A recording fake torch covers the lanes, rows and
allocations; the stride and layout checks borrow real torch on CPU (skipped where
torch is not installed).
"""

import ast
import gc
import sys
import types
from pathlib import Path

import pytest

from tests.unit.collector._real_torch import real_torch

pytestmark = pytest.mark.unit
SOURCE_PATH = Path(__file__).resolve().parents[4] / "collector" / "sglang" / "collect_gdn.py"

_VERIFY_FUNCTIONS = (
    "_gdn_state_dtype",
    "_gdn_verify_default_lane",
    "_check_gdn_verify_lane",
    "_gdn_verify_split",
    "run_gdn_verify_benchmark",
)
_VERIFY_CONSTANTS = ("GDN_VERIFY_LANES", "_FUSED_QKVZBA_RATIOS_CUDA", "_REPLAYSSM_CACHE_LEN")
QWEN38_TP1_CONV = 2 * 16 * 128 + 48 * 128  # packed q|k|v width of a 16/48-head shard


def _load_verify_namespace(namespace: dict) -> dict:
    """Execute the verify helpers and constants of collect_gdn.py in ``namespace``."""
    tree = ast.parse(SOURCE_PATH.read_text(encoding="utf-8"), filename=str(SOURCE_PATH))
    body = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in _VERIFY_FUNCTIONS)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in _VERIFY_CONSTANTS for target in node.targets)
        )
    ]
    assert len(body) == len(_VERIFY_FUNCTIONS) + len(_VERIFY_CONSTANTS)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE_PATH), "exec"), namespace)
    return namespace


# --- fakes ------------------------------------------------------------------------


class _FakeCuda:
    @staticmethod
    def set_device(_device):
        pass

    @staticmethod
    def get_device_name(_device):
        return "fake-gpu"

    @staticmethod
    def empty_cache():
        pass


class _FakeTensor:
    """Any view or reshape of a fake tensor is another fake tensor."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *_args, **_kwargs: _FakeTensor()

    def __getitem__(self, _index):
        return _FakeTensor()

    def stride(self, dim=None):
        return 7 if dim is not None else (7,)

    def data_ptr(self):
        return 4096  # 32-byte aligned, as torch's caching allocator aligns blocks


class _FakeTorch:
    """Records every allocation as (kind, shape or arguments, dtype)."""

    bfloat16 = "bfloat16"
    float16 = "float16"
    float32 = "float32"
    int8 = "int8"
    int32 = "int32"
    int64 = "int64"
    cuda = _FakeCuda()

    def __init__(self):
        self.allocations = []

    def _allocate(self, kind, args, kwargs):
        self.allocations.append((kind, args, kwargs.get("dtype")))
        return _FakeTensor()

    def zeros(self, *args, **kwargs):
        return self._allocate("zeros", args, kwargs)

    def randn(self, *args, **kwargs):
        return self._allocate("randn", args, kwargs)

    def ones(self, *args, **kwargs):
        return self._allocate("ones", args, kwargs)

    def full(self, *args, **kwargs):
        return self._allocate("full", args, kwargs)

    def arange(self, *args, **kwargs):
        return self._allocate("arange", args, kwargs)

    def empty(self, *args, **kwargs):
        return self._allocate("empty", args, kwargs)

    @staticmethod
    def empty_like(_tensor):
        return _FakeTensor()

    @staticmethod
    def device(value):
        return value

    @staticmethod
    def set_default_device(_device):
        pass

    @staticmethod
    def split(_tensor, sizes, dim=-1):
        assert dim == -1
        return tuple(_FakeTensor() for _ in sizes)

    def zeros_of(self, dtype=None):
        return (
            [(args, allocated) for kind, args, allocated in self.allocations if kind == "zeros"]
            if dtype is None
            else [args for kind, args, allocated in self.allocations if kind == "zeros" and allocated == dtype]
        )


class _CpuTorch:
    """Real torch for the tensors, a fake CUDA namespace for the device calls."""

    cuda = _FakeCuda()

    def __init__(self, torch):
        self._torch = torch

    def __getattr__(self, name):
        return getattr(self._torch, name)

    @staticmethod
    def set_default_device(_device):
        pass


class _FakeBenchmark:
    def __init__(self, kernel_func):
        self._kernel_func = kernel_func

    def __enter__(self):
        self._kernel_func()
        return {"latency_ms": 1.0, "power_stats": None}

    def __exit__(self, *_args):
        return False


def _module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


class _Recorder:
    """Records the SGLang kernel calls a verify point makes, on a fake or a real torch."""

    def __init__(self, torch, real):
        self.torch = torch
        self.real = real
        self.calls = []
        self.logged = []
        self.rows = []

    def fused_qkvzba_split(self, projected_qkvz, projected_ba, num_heads_qk, num_heads_v, head_qk, head_v):
        self.calls.append(("fused_qkvzba_split_reshape_cat_contiguous", (num_heads_qk, num_heads_v, head_qk, head_v)))
        if not self.real:
            return _FakeTensor(), _FakeTensor(), _FakeTensor(), _FakeTensor()
        conv_channels = 2 * num_heads_qk * head_qk + num_heads_v * head_v
        z = projected_qkvz[:, conv_channels:].reshape(projected_qkvz.shape[0], num_heads_v, head_v)
        b, a = projected_ba.split([num_heads_v, num_heads_v], dim=-1)
        return projected_qkvz[:, :conv_channels].contiguous(), z, b.contiguous(), a.contiguous()

    def conv_update(self, x, conv_state, weight, bias, activation, **kwargs):
        self.calls.append(("causal_conv1d_update", {"x": x, "conv_state": conv_state, "bias": bias, **kwargs}))
        return self.torch.empty_like(x)

    def qkv_split(self, mixed_qkv, num_q_heads, num_k_heads, num_v_heads, head_q, head_k, head_v):
        self.calls.append(("fused_qkv_split_gdn_prefill", (num_q_heads, num_k_heads, num_v_heads)))
        return _FakeTensor(), _FakeTensor(), _FakeTensor()

    def replayssm(self, **kwargs):
        self.calls.append(("gdn_replayssm_spec_decode", kwargs))
        return kwargs["out"]

    def log_perf(self, **kwargs):
        self.logged.append(kwargs["kernel_source"])
        self.rows.extend({**row, "kernel_source": kwargs["kernel_source"]} for row in kwargs["item_list"])
        return True

    def call(self, name):
        """The arguments of the first call to ``name`` (the conv also runs once untimed, to feed the recurrence)."""
        return next(kwargs for called, kwargs in self.calls if called == name)


class _TargetVerifyKernel:
    def __init__(self, recorder, name):
        self._recorder = recorder
        self._name = name

    def target_verify(self, **kwargs):
        self._recorder.calls.append((self._name, kwargs))


def _run_verify(
    monkeypatch,
    torch=None,
    *,
    sm_version,
    lane,
    dtype,
    num_k_heads=16,
    num_v_heads=48,
    requests=(2,),
    draft_tokens=(4,),
    flashinfer_error=None,
    recorders=None,
):
    real = torch is not None
    torch = torch or _FakeTorch()
    recorder = _Recorder(torch, real)
    if recorders is not None:
        recorders.append(recorder)
    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.attention.triton_gdn_fused_proj",
        _module(
            "triton_gdn_fused_proj",
            fused_qkvzba_split_reshape_cat_contiguous=recorder.fused_qkvzba_split,
            fused_qkv_split_gdn_prefill=recorder.qkv_split,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.attention.linear.gdn_backend",
        _module("gdn_backend", MAX_FUSED_QKV_SPLIT_DIM=8192),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.attention.linear.kernels.gdn_triton",
        _module("gdn_triton", TritonGDNKernel=lambda: _TargetVerifyKernel(recorder, "TritonGDNKernel.target_verify")),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode",
        _module("gdn_replayssm_spec_decode", gdn_replayssm_spec_decode=recorder.replayssm),
    )

    def build_flashinfer():
        if flashinfer_error is not None:
            return None, flashinfer_error
        return _TargetVerifyKernel(recorder, "FlashInferGDNKernel.target_verify"), None

    namespace = _load_verify_namespace(
        {
            "torch": _CpuTorch(torch) if real else torch,
            "gc": gc,
            "aic_debug": 0,
            "get_sm_version": lambda: sm_version,
            "causal_conv1d_update": recorder.conv_update,
            "_build_flashinfer_gdn_verify_kernel": build_flashinfer,
            "benchmark_with_power": lambda *, kernel_func, **_kwargs: _FakeBenchmark(kernel_func),
            "log_perf": recorder.log_perf,
        }
    )
    namespace["run_gdn_verify_benchmark"](
        d_model=2560,
        d_conv=4,
        num_k_heads=num_k_heads,
        head_k_dim=128,
        num_v_heads=num_v_heads,
        head_v_dim=128,
        batch_size_list=list(requests),
        draft_token_list=list(draft_tokens),
        model_name="Qwen/Qwen3.8-Flash-Next-FP8",
        perf_filename="unused.parquet",
        sglang_version="0.5.23",
        device="cpu",
        mamba_ssm_dtype=dtype,
        verify_backend=lane,
    )
    return recorder, torch


SPLIT, CONV = "fused_qkvzba_split_reshape_cat_contiguous", "causal_conv1d_update"


# --- lanes and rows ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sm_version", "dtype", "lane", "heads", "expected"),
    [
        # B200 default: FlashInfer MTP; packed q/k/v is 10240 wide at TP1, so no post-conv split.
        (100, "bfloat16", "flashinfer", (16, 48), [SPLIT, CONV, "flashinfer_gated_delta_rule_mtp"]),
        # ReplaySSM is a flag lane next to the default: only its recurrence.
        (103, "bfloat16", "replayssm", (16, 48), ["gdn_replayssm_spec_decode"]),
        (90, "float32", "replayssm", (8, 24), ["gdn_replayssm_spec_decode"]),
        # SM90 float32 default: Triton; FlashInfer (H200 decode flag) copies q/k/v out at TP2 (5120 wide).
        (90, "float32", "triton", (8, 24), [SPLIT, CONV, "fused_sigmoid_gating_delta_rule_update"]),
        (90, "float32", "flashinfer", (8, 24), ["fused_qkv_split_gdn_prefill", "flashinfer_gated_delta_rule_mtp"]),
        (100, "float32", "triton", (4, 12), [SPLIT, CONV, "fused_sigmoid_gating_delta_rule_update"]),
    ],
)
def test_each_verify_lane_times_its_serving_kernels(monkeypatch, sm_version, dtype, lane, heads, expected):
    recorder, _torch = _run_verify(
        monkeypatch, sm_version=sm_version, lane=lane, dtype=dtype, num_k_heads=heads[0], num_v_heads=heads[1]
    )

    assert recorder.logged == expected
    assert {(row["phase"], row["batch_size"], row["seq_len"], row["num_tokens"]) for row in recorder.rows} == {
        ("verify", 2, 4, 8)
    }
    assert {row["mamba_ssm_dtype"] for row in recorder.rows} == {dtype}
    assert {(row["num_k_heads"], row["num_v_heads"]) for row in recorder.rows} == {heads}


def test_verify_rows_cover_every_request_and_draft_width(monkeypatch):
    recorder, _torch = _run_verify(
        monkeypatch, sm_version=100, lane="replayssm", dtype="bfloat16", requests=(1, 3), draft_tokens=(3, 4)
    )

    assert [(row["batch_size"], row["seq_len"], row["num_tokens"]) for row in recorder.rows] == [
        (1, 3, 3),
        (1, 4, 4),
        (3, 3, 9),
        (3, 4, 12),
    ]


def test_missing_flashinfer_verify_kernel_fails_after_the_shared_rows(monkeypatch):
    error = "SM100: FlashInfer GDN verify kernel unavailable -- a collection environment gap"
    recorders = []

    with pytest.raises(RuntimeError, match="strict completeness.*FlashInfer GDN verify kernel unavailable"):
        _run_verify(
            monkeypatch,
            sm_version=100,
            lane="flashinfer",
            dtype="bfloat16",
            flashinfer_error=error,
            recorders=recorders,
        )

    # The default lane's split and conv rows are written; no recurrence is timed in its place.
    assert recorders[0].logged == [SPLIT, CONV]


def test_verify_lane_mismatch_raises_before_any_kernel(monkeypatch):
    with pytest.raises(ValueError, match="default verify lane there is FlashInfer"):
        _run_verify(monkeypatch, sm_version=103, lane="triton", dtype="bfloat16")


# --- serving-shaped inputs -------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_replayssm_verify_gets_the_spec_ring_and_cursors_serving_allocates(monkeypatch, dtype):
    recorder, torch = _run_verify(monkeypatch, sm_version=103, lane="replayssm", dtype=dtype, requests=(5,))
    kwargs = recorder.call("gdn_replayssm_spec_decode")

    slots = 6  # one per request plus the pool's padding row
    assert kwargs["launch_mode"] == "verify"
    assert kwargs["null_block_id"] == -1
    assert (kwargs["max_cache_len"], kwargs["max_spec_len"]) == (16, 4)
    assert kwargs["beta_cache"] is None
    assert kwargs["use_qk_l2norm_in_kernel"] is True
    # Checkpoint in the state dtype; compact d/k rings and their low parts in the activation
    # dtype (key ring on the TP-local key heads), g ring float32.
    assert (slots, 48, 128, 128) in torch.zeros_of(dtype)
    assert torch.zeros_of("bfloat16").count((slots, 48, 16, 128)) == 2
    assert torch.zeros_of("bfloat16").count((slots, 16, 16, 128)) == 2
    assert (slots, 48, 16) in torch.zeros_of("float32")
    # A verify sees is_flush 0. A bfloat16 state folds on every commit, so write_pos is 0;
    # a float32 state's write_pos lies in [0, L - 2T] and the rows take the midpoint.
    write_pos = 0 if dtype == "bfloat16" else 4
    assert ("full", ((slots,), write_pos), "int32") in torch.allocations
    assert (slots,) in torch.zeros_of("int8")
    assert ("arange", (5,), "int64") in torch.allocations  # replay_indices = req_pool_indices
    # No per-draft state scratch: the spec pool does not allocate it.
    assert not [shape for shape, _dtype in torch.zeros_of() if len(shape) == 5]


@pytest.mark.parametrize("lane", ["triton", "flashinfer"])
def test_recurrent_verify_lanes_get_the_per_draft_state_scratch(monkeypatch, lane):
    recorder, torch = _run_verify(monkeypatch, sm_version=90, lane=lane, dtype="float32", requests=(3,))
    name = "TritonGDNKernel.target_verify" if lane == "triton" else "FlashInferGDNKernel.target_verify"
    kwargs = recorder.call(name)

    assert kwargs["cache_steps"] == 4
    assert kwargs["retrieve_parent_token"] is None
    assert kwargs["stable_rows"] is False
    # The pool's temporal state and the per-draft scratch, both float32 on this lane.
    assert (4, 48, 128, 128) in torch.zeros_of("float32")
    assert (4, 4, 48, 128, 128) in torch.zeros_of("float32")
    assert ("arange", (4,), "int32") in torch.allocations  # intermediate_state_indices over the pool
    assert ("arange", (0, 13, 4), "int32") in torch.allocations  # query_start_loc


def test_verify_conv_gets_the_pool_state_and_the_deduplicated_windows(monkeypatch):
    recorder, torch = _run_verify(monkeypatch, sm_version=100, lane="flashinfer", dtype="bfloat16", requests=(3,))
    conv = recorder.call("causal_conv1d_update")

    assert conv["bias"] is None
    assert {"conv_state_indices", "intermediate_conv_window", "intermediate_state_indices"} <= set(conv)
    assert "retrieve_next_token" not in conv
    # [slots, conv_dim, d_conv - 1] pool state; one [slots, conv_dim, T + d_conv - 2] window buffer.
    assert (4, QWEN38_TP1_CONV, 3) in torch.zeros_of("bfloat16")
    assert (4, QWEN38_TP1_CONV, 6) in torch.zeros_of("bfloat16")


# --- strides and layouts (real torch on CPU) -----------------------------------------------


def test_verify_views_keep_serving_strides(monkeypatch):
    with real_torch() as torch:
        recorder, _torch = _run_verify(monkeypatch, torch, sm_version=103, lane="replayssm", dtype="bfloat16")
        replay = recorder.call("gdn_replayssm_spec_decode")
        conv = recorder.call("causal_conv1d_update")

        # q/k/v reach ReplaySSM as strided per-token views of the conv output (no copy).
        assert replay["q"].shape == (8, 16, 128)
        assert replay["q"].stride(0) == QWEN38_TP1_CONV
        assert replay["v"].shape == (8, 48, 128)
        assert replay["a"].shape == replay["b"].shape == (8, 48)
        assert replay["query_start_loc"].tolist() == [0, 4, 8]
        assert replay["write_pos"].tolist() == [0, 0, 0]  # bfloat16 folds on every commit
        # The conv reads [R, conv_dim, T] and writes T overlapping (d_conv - 1)-wide windows.
        assert conv["x"].shape == (2, QWEN38_TP1_CONV, 4)
        window = conv["intermediate_conv_window"]
        assert window.shape == (3, 4, QWEN38_TP1_CONV, 3)
        assert window.stride() == (QWEN38_TP1_CONV * 6, 1, 6, 1)
        assert conv["conv_state_indices"].tolist() == [0, 1]


def test_unfused_verify_split_matches_the_fused_kernel_layout():
    """Head ratios outside (1, 2, 3, 4) run fix_query_key_value_ordering + torch.cat
    (models/qwen3_5.py:675-695, 1053-1064): the same [q|k|v], z, b, a as the fused kernel."""
    with real_torch() as torch:
        split = _load_verify_namespace({"torch": torch})["_gdn_verify_split"]
        tokens, heads_k, heads_v, dim = 5, 2, 16, 4
        conv_channels = 2 * heads_k * dim + heads_v * dim
        qkvz = torch.randn(tokens, conv_channels + heads_v * dim)
        ba = torch.randn(tokens, 2 * heads_v)

        source, unfused = split(heads_k, dim, heads_v, dim, fused_split=None)
        mixed_qkv, z, b, a = unfused(qkvz, ba)

        assert source == "fix_query_key_value_ordering"
        assert torch.equal(mixed_qkv, qkvz[:, :conv_channels])
        assert torch.equal(z, qkvz[:, conv_channels:].reshape(tokens, heads_v, dim))
        assert torch.equal(b, ba[:, :heads_v]) and b.is_contiguous()
        assert torch.equal(a, ba[:, heads_v:]) and a.is_contiguous()


# --- lane resolution and split selection ------------------------------------------------


def _lane_check(sm_version):
    return _load_verify_namespace({"torch": None, "get_sm_version": lambda: sm_version})["_check_gdn_verify_lane"]


@pytest.mark.parametrize(
    ("sm_version", "dtype", "lane", "is_default"),
    [
        (100, "bfloat16", "flashinfer", True),
        (103, "bfloat16", "replayssm", False),
        (100, "float32", "triton", True),
        (90, "float32", "triton", True),
        (90, "float32", "flashinfer", False),
        (90, "bfloat16", "replayssm", False),
        (120, "bfloat16", "triton", True),
    ],
)
def test_verify_lane_check_names_the_default_lane(sm_version, dtype, lane, is_default):
    assert _lane_check(sm_version)(dtype, lane) is is_default


@pytest.mark.parametrize(
    ("sm_version", "dtype", "lane", "message"),
    [
        (100, "float32", "flashinfer", "SM100/103 with a bfloat16 state or SM90 with a float32 state"),
        (90, "bfloat16", "flashinfer", "SM100/103 with a bfloat16 state or SM90 with a float32 state"),
        (120, "bfloat16", "flashinfer", "SM100/103 with a bfloat16 state or SM90 with a float32 state"),
        (103, "bfloat16", "triton", "default verify lane there is FlashInfer"),
        (100, "bfloat16", None, "needs a verify lane"),
        (100, "bfloat16", "auto", "needs a verify lane"),
    ],
)
def test_verify_lane_check_refuses_lanes_serving_cannot_select(sm_version, dtype, lane, message):
    with pytest.raises(ValueError, match=message):
        _lane_check(sm_version)(dtype, lane)


@pytest.mark.parametrize(("heads_k", "heads_v"), [(16, 16), (16, 32), (16, 48), (16, 64), (4, 12)])
def test_fused_verify_split_runs_for_the_cuda_head_ratios(heads_k, heads_v):
    calls = []
    split = _load_verify_namespace({"torch": None})["_gdn_verify_split"]
    source, fused = split(heads_k, 128, heads_v, 128, lambda *args: calls.append(args))

    fused("qkvz", "ba")

    assert source == "fused_qkvzba_split_reshape_cat_contiguous"
    assert calls == [("qkvz", "ba", heads_k, heads_v, 128, 128)]


def test_qwen38_max_head_ratio_takes_the_unfused_split():
    # Qwen3.8-2.4T-A95B: 16 key heads, 128 value heads (ratio 8).
    split = _load_verify_namespace({"torch": None})["_gdn_verify_split"]
    source, _split = split(16, 128, 128, 128, fused_split=None)
    assert source == "fix_query_key_value_ordering"
