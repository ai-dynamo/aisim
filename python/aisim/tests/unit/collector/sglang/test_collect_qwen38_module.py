# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SGLang Qwen3.8-Flash-Next module collector: plan rows, TP emulation, the
qwen38_module_perf row schema, and refusals before allocation."""

import contextlib
import importlib.util
import json
import os
import shlex
import sys
import types
from decimal import Decimal
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

FP8 = "Qwen/Qwen3.8-Flash-Next-FP8"
MODULE_PATH = Path(__file__).resolve().parents[4] / "collector" / "sglang" / "collect_qwen38_module.py"

# The checkpoint geometry the model row declares (no checkpoint file is read here).
CONFIG = {
    "hidden_size": 2560,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "indexer_n_heads": 4,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
    "max_position_embeddings": 262144,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 12,
    "ple_layer_ids": [2],
    "hc_count": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 20000000,
    "ple_embed_dim": 2560,
}

ROW_COLUMNS = [
    "model",
    "architecture",
    "component",
    "phase",
    "role",
    "tp_size",
    "hidden_size",
    "num_heads",
    "num_kv_heads",
    "head_dim",
    "indexer_n_heads",
    "indexer_head_dim",
    "indexer_budget",
    "indexer_compress_ratio",
    "kv_cache_dtype",
    "indexer_dtype",
    "ple_table_dtype",
    "batch_size",
    "prefix",
    "x",
    "seq_len",
    "used_cuda_graph",
    "measurement_scope",
    "latency",
    "indexer_latency",
    "topk_latency",
]


def _import_module(monkeypatch, sm: int = 100):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
        set_device=lambda *_: None,
        get_device_name=lambda *_: "GPU",
        OutOfMemoryError=MemoryError,
    )
    torch.OutOfMemoryError = MemoryError
    torch.Tensor = object
    monkeypatch.setitem(sys.modules, "torch", torch)
    import collector.op_plans  # noqa: F401  (imported once, before the module under test)

    mod_name = "collector.sglang.collect_qwen38_module"
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    spec = importlib.util.spec_from_file_location(mod_name, MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod_name, mod)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "get_sm_version", lambda: sm)
    return mod


@pytest.fixture(autouse=True)
def _full_plan(monkeypatch):
    monkeypatch.delenv("COLLECTOR_MODEL_PATH", raising=False)
    # A collection never runs under probe.trace_case (collect.py refuses it).
    monkeypatch.delenv("AIS_TRACE_CHILD_DIR", raising=False)


def test_getter_queues_the_op_plan_rows(monkeypatch):
    from collector.op_plans import plan

    mod = _import_module(monkeypatch)
    rows = mod.get_qwen38_module_test_cases()
    assert rows and rows == plan("qwen38_module", "sglang", 100).rows
    # run_qwen38_module_worker's fields: component, phase, role, tp, kv, indexer, ple table, model, points
    assert {len(row) for row in rows} == {9}


@pytest.mark.parametrize(("tp", "heads"), [(1, (24, 2)), (2, (12, 1)), (4, (6, 1))])
def test_qsa_build_emulates_one_attention_tp_rank_at_the_first_qsa_layer(monkeypatch, tp, heads):
    mod = _import_module(monkeypatch)
    layer, overrides = mod._qsa_overrides(CONFIG, tp)
    assert layer == 3
    assert overrides["num_hidden_layers"] == 4
    assert overrides["layer_types"][-1] == "full_attention"
    assert (overrides["num_attention_heads"], overrides["num_key_value_heads"]) == heads
    assert overrides["ple_layer_ids"] == []


def test_ple_builds_end_at_the_ple_layer_and_only_the_consume_build_shrinks_the_table(monkeypatch):
    mod = _import_module(monkeypatch)
    layer, consume = mod._ple_overrides(CONFIG, "ple")
    gather_layer, gather = mod._ple_overrides(CONFIG, "ple_gather")
    assert layer == gather_layer == 1
    # Through the PLE layer (1) and the first QSA layer (3), whichever is later.
    assert consume["num_hidden_layers"] == gather["num_hidden_layers"] == 4
    assert consume["ngram_vocab_size_base"] < CONFIG["ngram_vocab_size_base"]
    assert "ngram_vocab_size_base" not in gather


def test_a_checkpoint_disagreeing_with_its_declared_row_fails_loudly(monkeypatch):
    mod = _import_module(monkeypatch)
    monkeypatch.setattr(mod, "pinned_revision", lambda _path: "rev")
    monkeypatch.setattr(mod, "checkpoint_config", lambda _path: {"text_config": {**CONFIG, "indexer_budget": 512}})
    with pytest.raises(ValueError, match="indexer_budget"):
        mod._checked_text_config(FP8)
    monkeypatch.setattr(mod, "checkpoint_config", lambda _path: {"text_config": dict(CONFIG)})
    assert mod._checked_text_config(FP8)["indexer_budget"] == 2048


@pytest.mark.parametrize(
    ("component", "phase", "prefix", "x", "seq_len"),
    [
        # seq_len is the query tokens per request: x new ones in prefill, one in decode,
        # the draft width x - prefix in MTP verify (as gdn_perf and kda_perf verify rows).
        ("qsa", "context", 4096, 1024, 1024),
        ("qsa", "generation", 0, 4096, 1),
        ("qsa", "verify", 16380, 16384, 4),
        ("ple", "generation", 0, 1, 1),
        ("ple_gather", "context", 0, 16, 16),
    ],
)
def test_rows_carry_the_contract_columns(monkeypatch, component, phase, prefix, x, seq_len):
    mod = _import_module(monkeypatch)
    logged = []
    monkeypatch.setattr(mod, "get_version", lambda _pkg: "0.5.23")
    monkeypatch.setattr(mod, "log_perf", lambda **kwargs: logged.append(kwargs) or True)
    qsa = component == "qsa"
    verify = phase == "verify"
    mod._log_row(
        perf_filename="/tmp/qwen38_module_perf.txt",
        model_path=FP8,
        config=CONFIG,
        component=component,
        phase=phase,
        role="target",
        tp_size=2,
        kv_cache_dtype="fp8" if qsa else "none",
        indexer_dtype="fp8_e4m3" if qsa else "none",
        ple_table_dtype="none" if qsa else "float8_e4m3fn",
        batch_size=8,
        prefix=prefix,
        x=x,
        used_cuda_graph=True,
        latency_ms=0.5,
        kernel_source="k",
        device_name="GPU",
        power_stats=None,
        sub_times=(0.12, 0.03) if verify else None,
    )
    (call,) = logged
    (row,) = call["item_list"]
    assert list(row) == ROW_COLUMNS
    # Only verify rows carry the indexer and top-k sub-times; the others leave them empty.
    expected = ("0.1200", "0.0300") if verify else ("", "")
    assert (row["latency"], row["indexer_latency"], row["topk_latency"]) == ("0.5000", *expected)
    assert call["op_name"] == "qwen38_module"
    assert row["architecture"] == "Qwen4ExpForConditionalGeneration"
    assert row["measurement_scope"] == "local_compute"
    assert (row["phase"], row["prefix"], row["x"], row["seq_len"]) == (phase, prefix, x, seq_len)
    attention = [row[key] for key in ROW_COLUMNS[7:14]]
    if qsa:
        # Global head counts, not the rank's.
        assert attention == [24, 2, 256, 4, 128, 2048, 4]
    else:
        assert attention == [0] * 7


def test_an_unknown_phase_has_no_query_width(monkeypatch):
    mod = _import_module(monkeypatch)
    with pytest.raises(ValueError, match="unknown qwen38_module phase"):
        mod._query_tokens_per_request("draft_extend", 0, 4)


@pytest.mark.parametrize(
    ("levels", "label"),
    [([256], "ctas256"), ([16, 16], "ctas16"), ([1], "ctas1"), ([256, 16], "ctas256+ctas16")],
)
def test_the_cta_label_names_each_level_the_mqa_kernel_ran(monkeypatch, levels, label):
    mod = _import_module(monkeypatch)
    assert mod._ctas_label(levels) == label


def test_a_verify_probe_without_the_tilelang_mqa_kernel_has_no_cta_label(monkeypatch):
    mod = _import_module(monkeypatch)
    with pytest.raises(RuntimeError, match="no TileLang decode MQA kernel"):
        mod._ctas_label([])


def _fake_qsa_modules(monkeypatch, choose_ctas):
    """Stand-ins for the SGLang modules _QsaKernelSpy wraps (no SGLang in unit tests)."""
    names = (
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.attention",
        "sglang.srt.layers.attention.qsa",
    )
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    backend_module = types.ModuleType("sglang.srt.layers.attention.qwen_sparse_attn_backend")
    backend_module._resolve_flash_attn_varlen_func = lambda: (lambda *args, **kwargs: None)
    mqa = types.ModuleType("sglang.srt.layers.attention.qsa.mqa")
    mqa._decode_ctas_per_row = choose_ctas
    monkeypatch.setitem(sys.modules, backend_module.__name__, backend_module)
    monkeypatch.setitem(sys.modules, mqa.__name__, mqa)

    class SparseBackend:
        def _forward_trtllm_sparse(self, *args, **kwargs):
            return None

    return mqa, SparseBackend()


def test_the_spy_records_the_cta_level_the_mqa_kernel_receives(monkeypatch):
    mod = _import_module(monkeypatch)

    def choose_ctas(rows, device):
        # SGLang's selection on a 148-SM device (qsa/mqa.py _decode_ctas_per_row).
        wanted = -(-4 * 148 // rows)
        return next((level for level in (1, 16, 256) if level >= wanted), 256)

    mqa, backend = _fake_qsa_modules(monkeypatch, choose_ctas)
    with mod._QsaKernelSpy(backend, record_ctas=True) as spy:
        assert mqa._decode_ctas_per_row(40, None) == 16
        backend._forward_trtllm_sparse(new_kv=("k", "v", "loc", 4))
    assert spy.ctas_label() == "ctas16"
    assert spy.label() == "trtllm_sparse_fused_kv"
    assert mqa._decode_ctas_per_row is choose_ctas
    with mod._QsaKernelSpy(backend, record_ctas=True) as spy:
        assert mqa._decode_ctas_per_row(36, None) == 256
    assert spy.ctas_label() == "ctas256"
    # The prefill and decode probes leave the MQA kernel unwrapped and their labels unchanged.
    with mod._QsaKernelSpy(backend) as spy:
        assert mqa._decode_ctas_per_row is choose_ctas
        backend._forward_trtllm_sparse()
    assert spy.label() == "trtllm_sparse" and spy.ctas == []


# --- QSA verify sub-times ---------------------------------------------------------

TOPK_KERNEL = "void sglang::fast_topk_detail::fast_topk_kernel<512, true>(sglang::fast_topk_detail::FastTopKParams)"


def _call_kernels(indexer_us, topk_us, *, device=0):
    """The chrome-trace kernel events of one verify call: the indexer and top-k kernels among
    the call's other kernels (projections, sparse attention), as the torch profiler exports them."""
    return [
        {"cat": "kernel", "name": "nvjet_gemm_qkv", "dur": 21.0, "args": {"device": device}},
        {"cat": "kernel", "name": "kernel_kernel", "dur": indexer_us, "args": {"device": device}},
        {"cat": "kernel", "name": TOPK_KERNEL, "dur": topk_us, "args": {"device": device}},
        {"cat": "kernel", "name": "_sparse_gqa_fwd_kernel", "dur": 40.0, "args": {"device": device}},
        {"cat": "cuda_runtime", "name": "cudaGraphLaunch", "dur": 5.0, "args": {}},
    ]


def test_sub_kernel_times_average_the_indexer_and_topk_kernels_per_call(monkeypatch):
    mod = _import_module(monkeypatch)
    events = [*_call_kernels(50.0, 13.0), *_call_kernels(52.0, 15.0), *_call_kernels(51.0, 14.0)]
    # A kernel of another device is not the call's; the mangled top-k name is the same kernel.
    events.append({"cat": "kernel", "name": "kernel_kernel", "dur": 900.0, "args": {"device": 1}})
    indexer, topk = mod._qsa_sub_kernel_times(events, 3, 0)
    assert (indexer, topk) == pytest.approx((0.051, 0.014))
    mangled = [
        {**event, "name": "_ZN6sglang16fast_topk_detail16fast_topk_kernelILi512ELb1EEEvNS0_14FastTopKParamsE"}
        if event["name"] == TOPK_KERNEL
        else event
        for event in _call_kernels(50.0, 13.0)
    ]
    assert mod._qsa_sub_kernel_times(mangled, 1, 0) == pytest.approx((0.050, 0.013))


def test_sub_kernel_times_refuse_a_trace_whose_names_do_not_identify_one_kernel_per_call(monkeypatch):
    mod = _import_module(monkeypatch)
    # Two TileLang kernels per call (another kernel_kernel) cannot be told apart by name.
    doubled = [*_call_kernels(50.0, 13.0), {"cat": "kernel", "name": "kernel_kernel", "dur": 9.0, "args": {}}]
    with pytest.raises(RuntimeError, match="recorded 2 indexer kernels over 1 calls"):
        mod._qsa_sub_kernel_times(doubled, 1, 0)
    no_topk = [event for event in _call_kernels(50.0, 13.0) if event["name"] != TOPK_KERNEL]
    with pytest.raises(RuntimeError, match="recorded 0 top-k kernels over 1 calls"):
        mod._qsa_sub_kernel_times(no_topk, 1, 0)
    # A profile without any kernel activity (CUPTI recorded nothing in this process).
    with pytest.raises(RuntimeError, match="recorded no CUDA kernel"):
        mod._qsa_sub_kernel_times([{"cat": "cuda_runtime", "name": "cudaGraphLaunch", "dur": 5.0}], 1, 0)


def _fake_gpu(monkeypatch, mod, kernels_per_call):
    """Stand-ins for torch.profiler and CUDA graphs: the QSA call, captured once, replays its
    body; every run of it while the profiler is active adds that call's kernels to the trace
    the profiler exports."""
    state = {"profiling": False, "capturing": False, "events": [], "captures": 0, "runs": 0}

    def kernel_func():
        if state["capturing"]:
            state["body"] = kernel_func
            return
        state["runs"] += 1
        if state["profiling"]:
            state["events"].extend(kernels_per_call())

    class Graph:
        def replay(self):
            state["body"]()

    @contextlib.contextmanager
    def capture(_graph):
        state["captures"] += 1
        state["capturing"] = True
        try:
            yield
        finally:
            state["capturing"] = False

    class Profile:
        def __init__(self, activities):
            assert activities == ["cuda"]

        def __enter__(self):
            state["profiling"] = True
            return self

        def __exit__(self, *exc):
            state["profiling"] = False
            return False

        def export_chrome_trace(self, path):
            Path(path).write_text(json.dumps({"traceEvents": state["events"]}))

    profiler = types.ModuleType("torch.profiler")
    profiler.ProfilerActivity = types.SimpleNamespace(CUDA="cuda")
    profiler.profile = Profile
    monkeypatch.setitem(sys.modules, "torch.profiler", profiler)
    for name, value in (
        ("CUDAGraph", Graph),
        ("graph", capture),
        ("synchronize", lambda: None),
        ("current_device", lambda: 0),
    ):
        monkeypatch.setattr(mod.torch.cuda, name, value, raising=False)
    return state, kernel_func


def test_verify_sub_times_and_the_rest_add_up_to_the_whole_call(monkeypatch):
    """The timing path with the GPU mocked: the call is captured once, warmed up, profiled over
    _SUB_TIME_REPLAYS replays, and its row's indexer, top-k and rest add up to its latency."""
    mod = _import_module(monkeypatch)
    state, kernel_func = _fake_gpu(monkeypatch, mod, lambda: _call_kernels(50.9, 13.9))
    sub_times = mod._profile_qsa_sub_times(kernel_func, use_graph=True)
    assert state["captures"] == 1
    assert state["runs"] == mod._SUB_TIME_WARMUPS + mod._SUB_TIME_REPLAYS
    assert sub_times == pytest.approx((0.0509, 0.0139))

    columns = mod._latency_columns("qsa", "verify", 0.1582, sub_times)
    whole, indexer, topk = (Decimal(columns[name]) for name in ("latency", "indexer_latency", "topk_latency"))
    rest = whole - indexer - topk
    assert (indexer, topk, rest) == (Decimal("0.0509"), Decimal("0.0139"), Decimal("0.0934"))
    assert indexer + topk + rest == whole

    # Eagerly (decode graphs disabled) the call runs as itself, uncaptured.
    state.update(events=[], captures=0, runs=0)
    assert mod._profile_qsa_sub_times(kernel_func, use_graph=False) == pytest.approx((0.0509, 0.0139))
    assert (state["captures"], state["runs"]) == (0, mod._SUB_TIME_WARMUPS + mod._SUB_TIME_REPLAYS)


@pytest.mark.parametrize(
    ("latency", "sub_times"),
    [
        (0.0600, (0.0509, 0.0139)),  # the two kernels exceed the call they ran in
        (0.1582, (0.0, 0.0139)),  # an indexer that rounds to no time
    ],
)
def test_a_verify_row_whose_sub_times_do_not_fit_the_call_is_refused(monkeypatch, latency, sub_times):
    mod = _import_module(monkeypatch)
    with pytest.raises(RuntimeError, match="do not fit the call"):
        mod._latency_columns("qsa", "verify", latency, sub_times)
    # Exactly the whole call still fits: the rest is then zero.
    assert mod._latency_columns("qsa", "verify", 0.0648, (0.0509, 0.0139))["latency"] == "0.0648"


def test_sub_times_belong_to_qsa_verify_rows_only(monkeypatch):
    mod = _import_module(monkeypatch)
    with pytest.raises(ValueError, match="carries its indexer and top-k sub-times"):
        mod._latency_columns("qsa", "verify", 0.1582, None)
    with pytest.raises(ValueError, match="only QSA verify rows carry"):
        mod._latency_columns("qsa", "generation", 0.1582, (0.05, 0.01))
    assert mod._latency_columns("ple", "context", 0.02, None) == {
        "latency": "0.0200",
        "indexer_latency": "",
        "topk_latency": "",
    }


@pytest.mark.parametrize("under", ["trace_case", "active_profiler"])
def test_under_another_profiler_the_sub_times_are_skipped_not_nested(monkeypatch, capsys, under):
    """probe.trace_case runs the measurement child inside a torch profiler
    (probes/_traced_child.py); a nested profile() would raise "Profiler is already enabled".
    The sub-time profile is skipped with one log line, and only then may a verify row (which
    trace_case discards) carry no sub-times."""
    mod = _import_module(monkeypatch)
    state, kernel_func = _fake_gpu(monkeypatch, mod, lambda: _call_kernels(50.9, 13.9))
    assert mod._sub_time_profile_blocked() is None
    if under == "trace_case":
        monkeypatch.setenv("AIS_TRACE_CHILD_DIR", "/tmp/trace")
        reason = "AIS_TRACE_CHILD_DIR is set (probe.trace_case)"
    else:
        monkeypatch.setattr(mod.torch, "autograd", types.SimpleNamespace(_profiler_enabled=lambda: True), raising=False)
        reason = "a torch profiler is already active"
    assert mod._sub_time_profile_blocked() == reason

    assert mod._profile_qsa_sub_times(kernel_func, use_graph=True) is None
    assert (state["captures"], state["runs"]) == (0, 0)
    assert capsys.readouterr().out.count("QSA verify sub-times not profiled") == 1
    assert mod._latency_columns("qsa", "verify", 0.1582, None) == {
        "latency": "0.1582",
        "indexer_latency": "",
        "topk_latency": "",
    }
    # Measured sub-times are still checked against the call.
    with pytest.raises(RuntimeError, match="do not fit the call"):
        mod._latency_columns("qsa", "verify", 0.0600, (0.0509, 0.0139))


def _runner(monkeypatch, *, device_chunk=8192):
    mod = _import_module(monkeypatch)
    timed = {"points": [], "rows": []}
    runner = types.SimpleNamespace(model=types.SimpleNamespace(model=types.SimpleNamespace(layers=[None] * 4)))
    monkeypatch.setattr(mod, "_checked_text_config", lambda _path: dict(CONFIG))
    monkeypatch.setattr(mod, "pinned_revision", lambda _path: "rev")
    monkeypatch.setattr(mod, "serving_memory_defaults", lambda tp_size: (device_chunk, 256))
    monkeypatch.setattr(mod, "cleanup_distributed", lambda: None)
    monkeypatch.setattr(mod, "load_model_runner", lambda *args, **kwargs: timed.update(load=(args, kwargs)) or runner)
    monkeypatch.setattr(mod, "_validate_qsa_layer", lambda *_args: None)
    monkeypatch.setattr(mod, "runtime_chunk_size", lambda _runner: device_chunk)
    monkeypatch.setattr(mod, "kv_pool_capacity_tokens", lambda _runner: None)
    monkeypatch.setattr(mod, "kv_pool_page_size", lambda _runner: 64)
    monkeypatch.setattr(
        mod,
        "_run_qsa_context_point",
        lambda _runner, _layer, _config, b, p, x, **_kw: timed["points"].append((b, p, x)) or (1.0, None, "k", False),
    )
    # The module's own _log_row stays reachable for a test that persists through it.
    timed["log_row"] = mod._log_row
    monkeypatch.setattr(mod, "_log_row", lambda **kwargs: timed["rows"].append(kwargs))
    monkeypatch.setattr(mod.gc, "collect", lambda: None)
    return mod, timed


def test_prefills_beyond_the_serving_chunk_are_refused_with_a_classified_reason(monkeypatch):
    mod, timed = _runner(monkeypatch, device_chunk=8192)
    with pytest.raises(RuntimeError, match=r"^FIXME\(kernel-limit\): 1/3 point\(s\) refused"):
        mod.run_qwen38_module(
            "qsa",
            "context",
            "target",
            2,
            "bfloat16",
            "bfloat16",
            "none",
            FP8,
            [[1, 0, 8192], [1, 0, 16384], [2, 4096, 4096]],
            0,
        )
    assert timed["points"] == [(1, 0, 8192), (2, 4096, 4096)]
    assert [(row["batch_size"], row["prefix"], row["x"]) for row in timed["rows"]] == [(1, 0, 8192), (2, 4096, 4096)]
    args, _kwargs = timed["load"]
    # The QSA build: TP-2 rank of the first QSA layer, the row's KV and indexer dtypes.
    assert args[1]["num_attention_heads"] == 12 and args[3:5] == ("bfloat16", "bfloat16")


def test_verify_points_beyond_the_kv_pool_are_refused_with_a_classified_reason(monkeypatch):
    mod, timed = _runner(monkeypatch)
    # One QSA layer's pool for 16 requests at 256k (4 Mi KV slots) does not fit; 16k does.
    monkeypatch.setattr(mod, "kv_pool_capacity_tokens", lambda _runner: 1 << 20)
    monkeypatch.setattr(
        mod,
        "_run_qsa_verify_point",
        lambda _runner, _layer, _config, b, p, x, tp, _state, **_kw: timed["points"].append((b, p, x, tp))
        or (1.0, None, "k", True, (0.3, 0.1)),
    )
    with pytest.raises(RuntimeError, match=r"^FIXME\(kernel-limit\): 1/2 point\(s\) refused.*does not fit"):
        mod.run_qwen38_module(
            "qsa",
            "verify",
            "target",
            2,
            "bfloat16",
            "bfloat16",
            "none",
            FP8,
            [[16, 262140, 262144], [16, 16380, 16384]],
            0,
        )
    assert timed["points"] == [(16, 16380, 16384, 2)]
    assert [(row["phase"], row["batch_size"], row["prefix"], row["x"], row["sub_times"]) for row in timed["rows"]] == [
        ("verify", 16, 16380, 16384, (0.3, 0.1))
    ]
    args, _kwargs = timed["load"]
    # The pool is sized for x slots per request (x - q_len cached plus q_len drafts), whole
    # 64-token pages, plus 5 % slack; at most 16 running requests.
    assert args[5] == 16 * 262144 + 16 * 262144 // 20 and args[6] == 16


def test_a_verify_point_whose_sub_times_exceed_its_call_is_recorded_and_not_persisted(monkeypatch):
    mod, timed = _runner(monkeypatch)
    persisted = []
    monkeypatch.setattr(mod, "_log_row", timed["log_row"])
    monkeypatch.setattr(mod, "get_version", lambda _pkg: "0.5.23")
    monkeypatch.setattr(mod, "log_perf", lambda **kwargs: persisted.extend(kwargs["item_list"]) or True)
    monkeypatch.setattr(mod, "_resolve_perf_path", lambda _out, _basename=None: "/tmp/qwen38_module_perf.txt")
    # Batch 8 profiles sub-times inside its call; batch 10's sum exceeds its call.
    sub_times = {8: (0.0509, 0.0139), 10: (0.2, 0.1)}
    monkeypatch.setattr(
        mod,
        "_run_qsa_verify_point",
        lambda _runner, _layer, _config, b, p, x, tp, _state, **_kw: (0.1582, None, "k", True, sub_times[b]),
    )
    with pytest.raises(RuntimeError, match=r"(?s)failed strict completeness: ok=1 error=1.*do not fit the call"):
        mod.run_qwen38_module(
            "qsa",
            "verify",
            "target",
            1,
            "fp8",
            "bfloat16",
            "none",
            FP8,
            [[8, 16380, 16384], [10, 16380, 16384]],
            0,
        )
    assert [(row["batch_size"], row["latency"], row["indexer_latency"], row["topk_latency"]) for row in persisted] == [
        (8, "0.1582", "0.0509", "0.0139")
    ]


@pytest.mark.parametrize(
    ("component", "phase", "points", "message"),
    [
        ("ple", "verify", [[1, 12, 16]], "only the QSA module has a verify phase"),
        ("qsa", "verify", [[1, 0, 4]], "at least one cached and one draft token"),
        ("qsa", "verify", [[1, 16, 16]], "at least one cached and one draft token"),
        ("qsa", "verify", [[1, 16380, 16384], [1, 16381, 16384]], r"one draft width, got q_len \[3, 4\]"),
        ("qsa", "generation", [[32, 123900, 123904]], "prefix 0"),
        ("qsa", "draft_extend", [[1, 0, 4]], "unknown qwen38_module phase"),
        ("qsa_indexer", "verify", [[40, 2048, 8192]], "generation rows"),
        ("qsa_indexer", "generation", [[42, 2048, 8192]], "4 rows per request"),
        ("qsa_indexer", "generation", [[40, 8192, 2048]], "L_short <= L_long"),
    ],
)
def test_malformed_points_are_rejected_before_the_build(monkeypatch, component, phase, points, message):
    mod, timed = _runner(monkeypatch)
    dtypes = {
        "qsa": ("bfloat16", "bfloat16", "none"),
        "qsa_indexer": ("fp8", "bfloat16", "none"),
    }.get(component, ("none", "none", "float8_e4m3fn"))
    with pytest.raises(ValueError, match=message):
        mod.run_qwen38_module(component, phase, "target", 1, *dtypes, FP8, points, 0)
    assert "load" not in timed


def _cli_args(**overrides):
    args = {
        "component": "qsa",
        "phase": "verify",
        "model": FP8,
        "tp_size": None,
        "kv_cache_dtype": None,
        "indexer_dtype": None,
        "points": None,
    }
    return types.SimpleNamespace(**{**args, **overrides})


def test_cli_runs_no_qsa_verify_case_while_skips_leave_them_out(monkeypatch):
    from collector.op_plans import plan

    mod = _import_module(monkeypatch)
    rows = plan("qwen38_module", "sglang", 103).rows
    assert "verify" not in {row[1] for row in rows}
    # The CLI selects from the plan, so it cannot time a skipped case, --points or not.
    for points in (None, ["8,118780,118784"]):
        with pytest.raises(ValueError, match="no qsa verify plan row matches; collector/skips.py"):
            mod._cli_rows(
                rows, _cli_args(tp_size=1, kv_cache_dtype="bfloat16", indexer_dtype="bfloat16", points=points)
            )


def test_points_on_the_fp8_decode_key_take_its_one_module_build(monkeypatch):
    """The regular and wide QSA decode rows share a module key; a --points run builds the
    module for its own points, so either row's key is the build, and two keys still raise."""
    from collector.op_plans import plan

    mod = _import_module(monkeypatch)
    rows = plan("qwen38_module", "sglang", 103).rows
    key = ["qsa", "generation", "target", 1, "fp8", "bfloat16", "none", FP8]
    selection = {"phase": "generation", "tp_size": 1, "kv_cache_dtype": "fp8", "points": ["448,0,65536"]}
    assert len([row for row in rows if row[:8] == key]) == 24
    (row,) = mod._cli_rows(rows, _cli_args(**selection, indexer_dtype="bfloat16"))
    assert row[:8] == key and row[8] == mod._parse_points(["448,0,65536"])
    with pytest.raises(ValueError, match="2 module keys match"):
        mod._cli_rows(rows, _cli_args(**selection))


@pytest.mark.parametrize(
    ("selection", "rows"),
    [
        ({"phase": "generation", "tp_size": 2, "kv_cache_dtype": "fp8", "indexer_dtype": "bfloat16"}, 1),
        # The TP 1 FP8-KV BF16-indexer decode key is its regular row, 16 wide-batch rows and 7
        # rows past the KV-token budget.
        ({"phase": "generation", "tp_size": 1, "kv_cache_dtype": "fp8", "indexer_dtype": "bfloat16"}, 24),
        # A QSA prefill key is one row per batch size: the filter keeps all of them.
        ({"phase": "context", "tp_size": 1, "kv_cache_dtype": "bfloat16", "indexer_dtype": "bfloat16"}, 4),
        ({"phase": "generation", "tp_size": 1}, 27),
        ({"component": "ple", "phase": "context"}, 3),
        # The QSA indexer kernel grid is one row per TP shard and KV-cache label (3 x 2); an
        # H200 TP2 deployment's (BF16 KV) is one of them.
        ({"component": "qsa_indexer", "phase": "generation"}, 6),
        ({"component": "qsa_indexer", "phase": "generation", "tp_size": 2, "kv_cache_dtype": "bfloat16"}, 1),
    ],
)
def test_a_cli_collection_hands_exactly_its_plan_rows_to_collect_py(monkeypatch, selection, rows):
    """Without --points the CLI is a collection: collect.py runs it, keeping the plan rows its
    --case-filter fragments match (any fragment in the row's string), which are the rows the
    CLI selected, and writes their record in the output path."""
    from collector.op_plans import plan

    mod = _import_module(monkeypatch)
    planned = plan("qwen38_module", "sglang", 100).rows
    selected = mod._cli_rows(planned, _cli_args(**selection))
    assert len(selected) == rows
    command = mod._collect_command(selected)
    assert command[0] == sys.executable and command[1] == str(MODULE_PATH.parents[1] / "collect.py")
    assert command[2:7] == ["--backend", "sglang", "--model-cases-full", "--ops", "qwen38_module"]
    fragments = command[8::2]
    assert command[7::2] == ["--case-filter"] * len(fragments)
    assert [row for row in planned if any(fragment in str(row) for fragment in fragments)] == selected

    calls = []
    monkeypatch.setattr(
        mod.subprocess, "run", lambda cmd, **kwargs: calls.append((cmd, kwargs)) or types.SimpleNamespace(returncode=3)
    )
    assert mod._collect_rows(selected, "/tmp/qwen38-collection") == 3
    ((cmd, kwargs),) = calls
    assert cmd == command and kwargs["cwd"] == "/tmp/qwen38-collection"


def test_a_points_run_is_a_diagnosis_with_its_own_record(monkeypatch, tmp_path):
    """--points times explicit points, which are not plan cases: like a collect.py failure
    replay it needs a directory without earlier results, keeps its rows under a name
    collect.py's finalization never takes for staging, and records the collector, the
    runtime, the row, the points and the outcome."""
    from collector.helper import find_perf_csv_outputs

    mod, _timed = _runner(monkeypatch)
    monkeypatch.setattr(mod, "get_version", lambda _pkg: "0.5.23")
    monkeypatch.setattr(mod, "_log_row", _timed["log_row"])
    monkeypatch.setenv("AISIM_COLLECTOR_REF", "abc123")
    monkeypatch.setattr(
        mod,
        "_run_qsa_decode_point",
        lambda _runner, _layer, _config, b, x, *_args, **_kw: (1.0, None, "k", True)
        if b == 1
        else (_ for _ in ()).throw(RuntimeError("stubbed kernel failure")),
    )
    row = ["qsa", "generation", "target", 2, "bfloat16", "bfloat16", "none", FP8, [[1, 0, 4096], [8, 0, 4096]]]
    out = tmp_path / "points"
    with pytest.raises(RuntimeError, match="failed strict completeness"):
        mod._run_points(row, 0, str(out))
    record = json.loads((out / mod.POINTS_RECORD).read_text())
    assert record["collector_hash"].startswith("sha256:") and record["collector_ref"] == "abc123"
    assert (record["framework"], record["version"]) == ("SGLang", "0.5.23")
    assert (record["row"], record["points"]) == (row[:8], row[8])
    assert record["result"] == "failed" and record["rows"] == mod.POINTS_ROWS
    assert "b=8, prefix=0, x=4096: RuntimeError: stubbed kernel failure" in record["error"]
    # The batch-1 row is in the diagnosis file, which collect.py's finalization never finds.
    assert "qsa,generation,target,2" in (out / mod.POINTS_ROWS).read_text()
    assert find_perf_csv_outputs(out) == []
    assert not list(out.glob("*.parquet")) and not (out / "collection_meta.yaml").exists()
    # A second diagnosis in the same directory is refused before anything runs.
    with pytest.raises(SystemExit, match="holds an earlier run's results"):
        mod._run_points(row, 0, str(out))


@pytest.mark.parametrize(
    "earlier",
    ["collector_points.json", "qwen38_module_points.csv", "qwen38_module_perf.txt", "gemm_perf.parquet"],
)
def test_a_cli_collection_refuses_a_directory_with_an_earlier_run(monkeypatch, tmp_path, earlier):
    """A collection in a directory holding a diagnosis or a table's staging would finalize
    their rows under its own record (collect.py finalizes every staging file a run touches)."""
    mod = _import_module(monkeypatch)
    (tmp_path / earlier).write_text("x\n")
    monkeypatch.setattr(mod.subprocess, "run", lambda *_args, **_kwargs: pytest.fail("collect.py must not run"))
    row = ["qsa", "generation", "target", 2, "bfloat16", "bfloat16", "none", FP8, [[1, 0, 4096]]]
    with pytest.raises(SystemExit, match=f"holds an earlier run's results \\({earlier}\\)"):
        mod._collect_rows([row], str(tmp_path))


def _summary(root, total_errors, stamp="20261202_000000"):
    logs = root / f"model_cases_full_{stamp}"
    logs.mkdir(exist_ok=True)
    summary = logs / "collection_summary_sglang.json"
    summary.write_text(json.dumps({"summary": {"total_errors": total_errors}}))
    return summary


@pytest.mark.parametrize(
    ("returncode", "errors", "table", "expected", "message"),
    [
        (0, 0, True, 0, None),
        (0, 1, True, 1, "1 failure record"),
        # Every selected row failed: collect.py exits 0 and finalizes nothing.
        (0, 2, False, 1, "2 failure record"),
        (0, 0, False, 1, "finalized no qwen38_module_perf table"),
        (0, None, False, 1, "wrote no collection summary"),
        (5, 0, True, 5, None),
    ],
)
def test_a_cli_collection_fails_unless_every_selected_row_was_collected(
    monkeypatch, tmp_path, capsys, returncode, errors, table, expected, message
):
    mod = _import_module(monkeypatch)
    row = ["qsa", "generation", "target", 2, "bfloat16", "bfloat16", "none", FP8, [[1, 0, 4096]]]

    def collect(_command, cwd, check):
        if errors is not None:
            _summary(tmp_path, errors)
        if table:
            (tmp_path / "qwen38_module_perf.parquet").write_text("")
            (tmp_path / "collection_meta.yaml").write_text("tables:\n  qwen38_module_perf: {status: complete}\n")
        return types.SimpleNamespace(returncode=returncode)

    monkeypatch.setattr(mod.subprocess, "run", collect)
    assert mod._collect_rows([row], str(tmp_path)) == expected
    if message:
        assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("rerun_stamp", "rerun_errors", "table", "expected", "message"),
    [
        # The fixed rerun collects every row: the first run's failures are not its own.
        ("20261202_000000", 0, True, 0, None),
        # The rerun started in the same second and rewrote the first run's log directory.
        ("20261201_000000", 0, True, 0, None),
        ("20261202_000000", 1, True, 1, "1 failure record"),
        # The rerun wrote no summary: the first run's does not stand in for it.
        (None, None, False, 1, "wrote no collection summary"),
    ],
)
def test_a_rerun_after_a_run_whose_every_row_failed_reads_only_its_own_summary(
    monkeypatch, tmp_path, capsys, rerun_stamp, rerun_errors, table, expected, message
):
    """A run whose every row failed leaves only its log directory (collect.py finalizes
    nothing), so a fixed rerun may use the same root; its exit code follows its own summary."""
    mod = _import_module(monkeypatch)
    row = ["qsa", "generation", "target", 2, "bfloat16", "bfloat16", "none", FP8, [[1, 0, 4096]]]
    first = _summary(tmp_path, 2, stamp="20261201_000000")
    os.utime(first, ns=(first.stat().st_atime_ns, first.stat().st_mtime_ns - 86_400 * 10**9))
    assert mod._earlier_results(str(tmp_path)) == []

    def rerun(_command, cwd, check):
        if rerun_stamp is not None:
            _summary(tmp_path, rerun_errors, stamp=rerun_stamp)
        if table:
            (tmp_path / "qwen38_module_perf.parquet").write_text("")
            (tmp_path / "collection_meta.yaml").write_text("tables:\n  qwen38_module_perf: {status: complete}\n")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", rerun)
    assert mod._collect_rows([row], str(tmp_path)) == expected
    err = capsys.readouterr().err
    if message:
        assert message in err
    if rerun_stamp != "20261201_000000":
        assert "20261201_000000" not in err  # the first run's summary is never cited


def test_the_printed_collect_command_round_trips_through_a_shell(monkeypatch, tmp_path, capsys):
    """The --case-filter values hold spaces, quotes and brackets, and the output root may
    hold spaces: the printed command, run from any directory, is the command the CLI ran."""
    from collector.op_plans import plan

    mod = _import_module(monkeypatch)
    selected = mod._cli_rows(plan("qwen38_module", "sglang", 100).rows, _cli_args(phase="generation", tp_size=1))
    output_root = str(tmp_path / "out dir's root")
    ran = []
    monkeypatch.setattr(
        mod.subprocess, "run", lambda cmd, **_kwargs: ran.append(cmd) or types.SimpleNamespace(returncode=3)
    )
    assert mod._collect_rows(selected, output_root) == 3
    (line,) = [line for line in capsys.readouterr().out.splitlines() if "collect.py command" in line]
    shell = line.split("collect.py command: ", 1)[1]
    assert shlex.split(shell) == ["cd", output_root, "&&", *ran[0]]
    assert any("[" in arg and "'" in arg and " " in arg for arg in ran[0])


def test_a_cli_collection_takes_no_device(monkeypatch):
    """A collection runs on the GPUs CUDA_VISIBLE_DEVICES exposes; --device names a --points run's GPU."""
    mod = _import_module(monkeypatch)
    monkeypatch.setattr(
        sys, "argv", ["collect_qwen38_module", "--component", "qsa", "--phase", "generation", "--device", "cuda:1"]
    )
    with pytest.raises(SystemExit) as raised:
        mod.main()
    assert raised.value.code == 2


@pytest.mark.parametrize(
    ("inherited", "device", "child"),
    [(None, "cuda:1", "1"), ("3,5", "cuda:0", "3"), ("3,5", "cuda:1", "5"), ("GPU-a, GPU-b", "cuda:1", "GPU-b")],
)
def test_the_worker_subprocess_sees_the_workers_own_gpu(monkeypatch, tmp_path, inherited, device, child):
    """collect.py numbers devices over the visible GPUs; under a restricted CUDA_VISIBLE_DEVICES
    the subprocess must get that entry, not the index (physical GPU 1 for device 1)."""
    mod = _import_module(monkeypatch)
    if inherited is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", inherited)
    seen = []
    monkeypatch.setattr(mod, "run_measurement_subprocess", lambda _cmd, env, **_kw: seen.append(env) or (0, b""))
    row = ["qsa", "generation", "target", 2, "bfloat16", "bfloat16", "none", FP8, [[1, 0, 4096]]]
    mod.run_qwen38_module_worker(*row, perf_filename=str(tmp_path / "qwen38_module_perf.txt"), device=device)
    assert seen[0]["CUDA_VISIBLE_DEVICES"] == child
    if inherited is not None:
        with pytest.raises(RuntimeError, match="not among CUDA_VISIBLE_DEVICES"):
            mod.run_qwen38_module_worker(*row, perf_filename=str(tmp_path / "x_perf.txt"), device="cuda:7")


def test_cli_points_run_on_one_plan_rows_build(monkeypatch):
    from collector import skips
    from collector.op_plans import plan

    mod = _import_module(monkeypatch)
    # The verify rows as the plan would hold them without their skips.py entry.
    verify_skip = {"backend": "sglang", "op": "qwen38_module", "phase": "verify"}
    monkeypatch.setattr(skips, "SKIPS", [entry for entry in skips.SKIPS if entry != verify_skip])
    rows = plan("qwen38_module", "sglang", 103).rows
    # An alias of the declared checkpoint selects the declared module rows.
    selected = mod._cli_rows(
        rows,
        _cli_args(
            model="nvidia/Qwen3.8-Flash-Next-NVFP4",
            tp_size=1,
            kv_cache_dtype="bfloat16",
            indexer_dtype="bfloat16",
            points=["8,118780,118784", "10,81916,81920"],
        ),
    )
    assert selected == [
        ["qsa", "verify", "target", 1, "bfloat16", "bfloat16", "none", FP8, [[8, 118780, 118784], [10, 81916, 81920]]]
    ]
    # Without --points the rows run their planned points: one verify row per dtype pair.
    planned = mod._cli_rows(rows, _cli_args(tp_size=1))
    assert {(row[4], row[5]) for row in planned} == {
        (kv, indexer) for kv in ("bfloat16", "fp8") for indexer in ("bfloat16", "fp8_e4m3")
    }
    assert all(len(row[8]) == 16 * 7 for row in planned)
    with pytest.raises(ValueError, match="4 module keys match"):
        mod._cli_rows(rows, _cli_args(tp_size=1, points=["8,118780,118784"]))
    with pytest.raises(ValueError, match="BATCH,PREFIX,X"):
        mod._parse_points(["8:118784"])


def test_the_mtp_draft_role_has_no_native_path(monkeypatch):
    mod, _timed = _runner(monkeypatch)
    with pytest.raises(ValueError, match="no native path"):
        mod.run_qwen38_module(
            "qsa", "generation", "mtp_draft", 1, "bfloat16", "bfloat16", "none", FP8, [[1, 0, 4096]], 0
        )


def test_the_full_ple_table_build_is_refused_before_allocation_when_the_host_cannot_hold_it(monkeypatch):
    mod, timed = _runner(monkeypatch)
    monkeypatch.setattr(mod, "_host_available_bytes", lambda: 10 * 2**30)
    with pytest.raises(RuntimeError, match=r"^FIXME\(kernel-limit\): does not fit"):
        mod.run_qwen38_module(
            "ple_gather", "context", "target", 1, "none", "none", "float8_e4m3fn", FP8, [[1, 0, 16]], 0
        )
    assert "load" not in timed


_V2_STAT_KEYS = ("file", "shmem", "file_dirty", "file_writeback")


def _cgroup_tree(tmp_path, levels, stat=None):
    """A cgroup v2 mount under tmp_path: {relative path: (memory.max, memory.current, clean page cache)}.

    Each limited level's page cache also holds 1 GiB of shared memory, 1 GiB dirty
    and 1 GiB under writeback, none of it reclaimable; ``stat`` replaces the
    memory.stat text."""
    mount = tmp_path / "cgroup"
    for rel, (limit, usage, clean) in levels.items():
        level = mount / rel if rel else mount
        level.mkdir(parents=True, exist_ok=True)
        if limit is not None:
            (level / "memory.max").write_text(f"{limit}\n")
            (level / "memory.current").write_text(f"{usage}\n")
            gib = 2**30
            text = stat or f"anon 1\nfile {clean + 3 * gib}\nshmem {gib}\nfile_dirty {gib}\nfile_writeback {gib}\n"
            (level / "memory.stat").write_text(text)
    return mount


def test_the_cgroup_headroom_is_the_tightest_ancestor_limit(monkeypatch, tmp_path):
    mod = _import_module(monkeypatch)
    gib = 2**30
    # The Slurm job cgroup carries the --mem limit; the step leaf and the root carry none.
    mount = _cgroup_tree(
        tmp_path,
        {
            "": (None, None, None),
            "system.slice/slurmstepd.scope/job_7": (80 * gib, 30 * gib, 14 * gib),
            "system.slice/slurmstepd.scope/job_7/step_0": ("max", 20 * gib, 0),
        },
    )
    (tmp_path / "self_cgroup").write_text("0::/system.slice/slurmstepd.scope/job_7/step_0\n")
    monkeypatch.setattr(mod, "_CGROUP_MOUNTS", (("v2", str(mount), "memory.max", "memory.current", _V2_STAT_KEYS),))
    monkeypatch.setattr(mod, "_PROC_SELF_CGROUP", str(tmp_path / "self_cgroup"))
    # 80 GiB limit - (30 GiB charged - (17 GiB page cache - 1 GiB shared memory
    # - 1 GiB dirty - 1 GiB writeback)).
    assert mod._cgroup_memory_headroom() == 64 * gib
    # A container with its own namespace sees "/" and an unlimited root.
    (tmp_path / "self_cgroup").write_text("0::/\n")
    assert mod._cgroup_memory_headroom() == float("inf")


def test_a_cgroup_stat_without_shared_memory_discounts_no_page_cache(monkeypatch, tmp_path):
    mod = _import_module(monkeypatch)
    gib = 2**30
    # An old v1 kernel reports no total_shmem: tmpfs could hide in total_cache.
    mount = _cgroup_tree(tmp_path, {"": (80 * gib, 30 * gib, 0)}, stat=f"total_cache {20 * gib}\n")
    (tmp_path / "self_cgroup").write_text("0::/\n")
    monkeypatch.setattr(
        mod,
        "_CGROUP_MOUNTS",
        (
            (
                "v2",
                str(mount),
                "memory.max",
                "memory.current",
                ("total_cache", "total_shmem", "total_dirty", "total_writeback"),
            ),
        ),
    )
    monkeypatch.setattr(mod, "_PROC_SELF_CGROUP", str(tmp_path / "self_cgroup"))
    assert mod._cgroup_memory_headroom() == 50 * gib


def test_the_full_table_refusal_honours_the_cgroup_memory_limit(monkeypatch):
    mod, timed = _runner(monkeypatch)
    # The node has 1 TiB available, but the job's cgroup has 64 GiB of headroom.
    monkeypatch.setattr(mod, "_host_available_bytes", lambda: 2**40)
    monkeypatch.setattr(mod, "_cgroup_memory_headroom", lambda: 64 * 2**30)
    with pytest.raises(RuntimeError, match=r"^FIXME\(kernel-limit\): does not fit"):
        mod.run_qwen38_module(
            "ple_gather", "context", "target", 1, "none", "none", "float8_e4m3fn", FP8, [[1, 0, 16]], 0
        )
    assert "load" not in timed


def test_ple_decode_pools_hold_one_compressed_qsa_page_per_request(monkeypatch):
    mod, timed = _runner(monkeypatch)
    table = types.SimpleNamespace(weight=types.SimpleNamespace(dtype="torch.float8_e4m3fn"))
    ple = types.SimpleNamespace(ple_embedding=types.SimpleNamespace(ngram_embedding=table))
    runner = types.SimpleNamespace(
        model=types.SimpleNamespace(model=types.SimpleNamespace(layers=[types.SimpleNamespace(ple=ple)] * 4))
    )
    monkeypatch.setattr(mod, "load_model_runner", lambda *args, **kwargs: timed.update(load=(args, kwargs)) or runner)
    monkeypatch.setattr(mod, "_run_ple_point", lambda *_args, **_kw: (1.0, None, "k", True))
    mod.run_qwen38_module("ple", "generation", "target", 1, "none", "none", "float8_e4m3fn", FP8, [[128, 0, 1]], 0)
    args, _kwargs = timed["load"]
    # 128 requests, each an ngram_size-token prompt plus the decoded token in one 64-token page.
    assert args[5] == 128 * 64 + 1024 and args[6] == 128


@pytest.mark.parametrize(
    ("component", "dtypes"),
    [
        ("qsa", ("none", "bfloat16", "none")),
        ("ple", ("bfloat16", "none", "float8_e4m3fn")),
        ("other", ("none",) * 3),
        # The indexer rows carry a serving KV-cache dtype as a label; their inputs are bfloat16 only.
        ("qsa_indexer", ("none", "bfloat16", "none")),
        ("qsa_indexer", ("fp8", "fp8_e4m3", "none")),
    ],
)
def test_rows_with_another_components_dtypes_are_rejected(monkeypatch, component, dtypes):
    mod = _import_module(monkeypatch)
    with pytest.raises(ValueError):
        mod._check_row_dtypes(component, *dtypes)


def test_host_availability_counts_reclaimable_page_cache(monkeypatch, tmp_path):
    mod = _import_module(monkeypatch)
    meminfo = tmp_path / "meminfo"
    # A node whose page cache holds most of its memory: MemFree is small, MemAvailable large.
    meminfo.write_text("MemTotal: 2147483648 kB\nMemFree: 131072000 kB\nMemAvailable: 2056257536 kB\n")
    monkeypatch.setattr(mod, "_PROC_MEMINFO", str(meminfo))
    assert mod._host_available_bytes() == 2056257536 * 1024


# --- QSA indexer kernel alone (component qsa_indexer) ---------------------------------


def test_the_indexer_layout_is_four_verify_rows_per_request_with_the_long_request_first(monkeypatch):
    mod = _import_module(monkeypatch)
    layout = mod._qsa_indexer_layout(CONFIG, 12, 2048, 8192)
    # 4 indexer heads padded to the kernel's 8; 64-token pages hold 16 compressed keys.
    assert (layout.rows, layout.query_heads, layout.head_dim, layout.compressed_page) == (12, 8, 128, 16)
    # The graph-wide table spans the model's 262,144-token context: 65,536 compressed keys.
    assert layout.max_pages == 4096
    # block_topk = 2048 / 4 = 512 takes fast_topk, which scores no row of at most 512 keys.
    assert layout.min_scored_len == 512
    # Each request's 4 rows at L - 3 .. L tokens, compressed by 4: the long request first.
    assert layout.context_lens == [2047, 2047, 2047, 2048] + [511, 511, 511, 512] * 2
    # Pages from 1 in request order (8192 / 64 = 128, then 32 each), zeros past each request.
    assert [row[:2] for row in layout.page_table[::4]] == [[1, 2], [129, 130], [161, 162]]
    assert layout.page_table[0][127:129] == [128, 0] and layout.page_table[3] == layout.page_table[0]
    assert {len(row) for row in layout.page_table} == {4096}
    assert layout.pages == 193
    with pytest.raises(ValueError, match="exceeds the model's context length"):
        mod._qsa_indexer_layout(CONFIG, 40, 2048, 262145)


def test_an_indexer_point_the_device_cannot_hold_is_refused_before_allocation_without_a_build(monkeypatch):
    mod, timed = _runner(monkeypatch)
    # 512 rows at 131,072 tokens: 128 requests' compressed keys (about 1 GiB) and the
    # 512 x 65,536 float32 logits do not fit in 1 GiB; 40 rows at 2048 / 8192 do.
    big = mod._qsa_indexer_bytes(mod._qsa_indexer_layout(CONFIG, 512, 131072, 262144))
    assert 2**30 < big < 2 * 2**30
    monkeypatch.setattr(mod.torch.cuda, "mem_get_info", lambda *_: (2**30, 80 * 2**30), raising=False)
    monkeypatch.setattr(
        mod,
        "_run_qsa_indexer_point",
        lambda _config, rows, short, long, **_kw: timed["points"].append((rows, short, long)) or (0.2, None, "k", True),
    )
    with pytest.raises(RuntimeError, match=r"^FIXME\(kernel-limit\): 1/2 point\(s\) refused.*does not fit"):
        mod.run_qwen38_module(
            "qsa_indexer",
            "generation",
            "target",
            1,
            "fp8",
            "bfloat16",
            "none",
            FP8,
            [[512, 131072, 262144], [40, 2048, 8192]],
            0,
        )
    assert timed["points"] == [(40, 2048, 8192)]
    assert [(row["component"], row["batch_size"], row["prefix"], row["x"]) for row in timed["rows"]] == [
        ("qsa_indexer", 40, 2048, 8192)
    ]
    # The kernel runs alone: no module is built.
    assert "load" not in timed
    # Explicit points past the model's context are rejected before anything runs.
    with pytest.raises(ValueError, match="L_long <= the model's context length 262144"):
        mod.run_qwen38_module(
            "qsa_indexer", "generation", "target", 1, "fp8", "bfloat16", "none", FP8, [[40, 2048, 262148]], 0
        )


@pytest.mark.parametrize(("tp_size", "kv_cache_dtype"), [(2, "bfloat16"), (4, "bfloat16"), (4, "fp8")])
def test_indexer_rows_at_a_tp_shard_run_the_replicated_kernel_and_carry_its_labels(
    monkeypatch, tp_size, kv_cache_dtype
):
    """The indexer is replicated across attention TP, so a TP-shard row times the same
    kernel on the same inputs, with no build, under the rank's TP size and serving's KV label."""
    mod, timed = _runner(monkeypatch)
    monkeypatch.setattr(mod.torch.cuda, "mem_get_info", lambda *_: (80 * 2**30, 80 * 2**30), raising=False)
    monkeypatch.setattr(
        mod,
        "_run_qsa_indexer_point",
        lambda _config, rows, short, long, **_kw: timed["points"].append((rows, short, long)) or (0.2, None, "k", True),
    )
    mod.run_qwen38_module(
        "qsa_indexer",
        "generation",
        "target",
        tp_size,
        kv_cache_dtype,
        "bfloat16",
        "none",
        FP8,
        [[36, 2048, 8192]],
        0,
    )
    assert timed["points"] == [(36, 2048, 8192)]
    assert "load" not in timed
    assert [(row["tp_size"], row["kv_cache_dtype"], row["batch_size"]) for row in timed["rows"]] == [
        (tp_size, kv_cache_dtype, 36)
    ]


def test_indexer_rows_carry_the_indexer_geometry_and_four_query_rows_per_request(monkeypatch):
    mod = _import_module(monkeypatch)
    logged = []
    monkeypatch.setattr(mod, "get_version", lambda _pkg: "0.5.23")
    monkeypatch.setattr(mod, "log_perf", lambda **kwargs: logged.append(kwargs) or True)
    mod._log_row(
        perf_filename="/tmp/qwen38_module_perf.txt",
        model_path=FP8,
        config=CONFIG,
        component="qsa_indexer",
        phase="generation",
        role="target",
        tp_size=1,
        kv_cache_dtype="fp8",
        indexer_dtype="bfloat16",
        ple_table_dtype="none",
        batch_size=48,
        prefix=32768,
        x=196608,
        used_cuda_graph=True,
        latency_ms=0.2201,
        kernel_source="sglang_qsa_indexer[tilelang_qsa_mqa_decode,ctas16]",
        device_name="GPU",
        power_stats=None,
    )
    (call,) = logged
    (row,) = call["item_list"]
    assert list(row) == ROW_COLUMNS
    # The indexer's geometry, no attention head counts.
    assert [row[key] for key in ROW_COLUMNS[7:14]] == [0, 0, 0, 4, 128, 2048, 4]
    assert (row["batch_size"], row["prefix"], row["x"], row["seq_len"]) == (48, 32768, 196608, 4)
    # The row's latency is the kernel's own time; it carries no sub-times of a call.
    assert (row["latency"], row["indexer_latency"], row["topk_latency"]) == ("0.2201", "", "")
    assert call["kernel_source"].endswith(",ctas16]")


def test_indexer_kernel_durations_are_one_decode_mqa_kernel_per_call(monkeypatch):
    mod = _import_module(monkeypatch)

    def kernel(name, dur, device=0):
        return {"cat": "kernel", "name": name, "dur": dur, "args": {"device": device}}

    events = [kernel("kernel_kernel", 220.0), kernel("kernel_kernel", 218.0), kernel("kernel_kernel", 900.0, device=1)]
    events.append({"cat": "cuda_runtime", "name": "cudaGraphLaunch", "dur": 5.0, "args": {}})
    assert mod._decode_mqa_kernel_durations(events, 2, 0) == pytest.approx([0.220, 0.218])
    # Another kernel in the call (a dtype copy, a logits fill) means it did not run as serving's.
    with pytest.raises(RuntimeError, match="2 decode MQA kernels and 3 kernels in all over 2 calls"):
        mod._decode_mqa_kernel_durations([*events, kernel("fill_kernel", 3.0)], 2, 0)
    # Two kernels over one call cannot be told apart.
    with pytest.raises(RuntimeError, match="2 decode MQA kernels and 2 kernels in all over 1 calls"):
        mod._decode_mqa_kernel_durations(events, 1, 0)
    with pytest.raises(RuntimeError, match="recorded no CUDA kernel"):
        mod._decode_mqa_kernel_durations(events[3:], 2, 0)


def test_an_indexer_row_is_the_median_over_both_key_fills_and_prints_each(monkeypatch):
    mod = _import_module(monkeypatch)
    latency, line = mod._qsa_indexer_latency([[0.20, 0.22, 0.21], [0.23, 0.21, 0.22]], 0.25)
    assert latency == pytest.approx(0.215)
    assert "key fill 0 median 0.2100 ms (min 0.2000, max 0.2200, n=3)" in line
    assert "key fill 1 median 0.2200 ms" in line
    assert "fill 1 vs fill 0 +4.76 %" in line
    assert "key fills agree within their spread" in line
    # A content dependence shows as fills outside each other's spread; it is reported, not refused.
    _latency, differing = mod._qsa_indexer_latency([[0.10, 0.11, 0.10], [0.20, 0.21, 0.20]], 0.25)
    assert "KEY FILLS DIFFER beyond their spread" in differing
    assert line.endswith("graph replay 0.2500 ms per call")
    # Under another profiler (probe.trace_case, rows discarded) the row takes the replay time.
    assert mod._qsa_indexer_latency([None, None], 0.25) == (0.25, "graph replay 0.2500 ms per call")


def test_the_cta_recorder_reads_the_level_the_kernel_receives_and_restores_the_chooser(monkeypatch):
    mod = _import_module(monkeypatch)

    def choose(rows, _device):
        return 16 if rows >= 37 else 256

    mqa = types.SimpleNamespace(_decode_ctas_per_row=choose)
    levels = []
    with mod._recorded_cta_levels(mqa, levels):
        assert mqa._decode_ctas_per_row(48, None) == 16
    assert mqa._decode_ctas_per_row is choose
    assert mod._ctas_label(levels) == "ctas16"


def _fake_indexer_gpu(monkeypatch, mod, *, chooses_ctas=True):
    """Stand-ins for torch, SGLang's mqa module, benchmark_with_power and the profiler, logging
    each step of one qsa_indexer point in order."""
    log = []

    class Generator:
        def __init__(self, device):
            self.seed = None

        def manual_seed(self, seed):
            self.seed = seed
            return self

    class Tensor:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, _key):
            return self

        def normal_(self, generator):
            log.append(("fill", self.name, generator.seed))
            return self

    def tensor(data, **_kw):
        log.append(("table", len(data)))
        return Tensor("table")

    for name, value in {
        "device": lambda spec: spec,
        "Generator": Generator,
        "zeros": lambda *_shape, **_kw: Tensor("q"),
        "empty": lambda *_shape, **_kw: Tensor("k_cache"),
        "tensor": tensor,
        "bfloat16": "bfloat16",
        "int32": "int32",
    }.items():
        monkeypatch.setattr(mod.torch, name, value, raising=False)
    monkeypatch.setattr(mod.torch.cuda, "synchronize", lambda: None, raising=False)
    monkeypatch.setattr(mod.torch.cuda, "current_device", lambda: 0, raising=False)

    def qsa_mqa_decode(q, k_cache, page_table, context_lens, max_model_len, *, min_scored_len):
        if chooses_ctas:  # TileLang path: the kernel's CTA level comes from _decode_ctas_per_row
            mqa._decode_ctas_per_row(40, None)
        log.append(("decode", max_model_len, min_scored_len))

    mqa = types.SimpleNamespace(qsa_mqa_decode=qsa_mqa_decode, _decode_ctas_per_row=lambda rows, _device: 16)
    package = types.ModuleType("sglang.srt.layers.attention.qsa")
    package.mqa = mqa
    for name in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.attention"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.attention.qsa", package)

    @contextlib.contextmanager
    def benchmark_with_power(**kwargs):
        log.append(("benchmark", kwargs["use_cuda_graph"]))
        yield {"latency_ms": 0.25, "power_stats": None, "used_cuda_graph": True}

    durations = iter([[220.0, 224.0, 222.0], [221.0, 223.0, 219.0]])

    def profiled(kernel_func, *, use_graph, warmups, replays):
        kernel_func()
        log.append(("profile", use_graph, replays))
        return [
            {"cat": "kernel", "name": "kernel_kernel", "dur": dur, "args": {"device": 0}} for dur in next(durations)
        ]

    monkeypatch.setattr(mod, "benchmark_with_power", benchmark_with_power)
    monkeypatch.setattr(mod, "_profiled_kernel_events", profiled)
    monkeypatch.setattr(mod, "_QSA_INDEXER_REPLAYS", 3)
    return log


def test_an_indexer_point_probes_the_cta_level_then_times_both_key_fills(monkeypatch):
    mod = _import_module(monkeypatch)
    log = _fake_indexer_gpu(monkeypatch, mod)
    latency, power, source, used_graph = mod._run_qsa_indexer_point(CONFIG, 40, 2048, 8192, device="cuda:0")
    # The query (seed 2) and the first key fill, the probe that reads the CTA level, one
    # benchmark for power and the replay time, then one profile per key fill.
    decode = ("decode", 65536, 512)
    assert log == [
        ("fill", "q", 2),
        ("table", 40),
        ("table", 40),
        ("fill", "k_cache", 0),
        decode,
        ("benchmark", True),
        decode,
        ("profile", True, 3),
        ("fill", "k_cache", 1),
        decode,
        ("profile", True, 3),
    ]
    # The median of both fills' kernel durations (us -> ms).
    assert latency == pytest.approx(0.2215)
    assert (power, source, used_graph) == (None, "sglang_qsa_indexer[tilelang_qsa_mqa_decode,ctas16]", True)


def test_an_indexer_point_whose_call_runs_no_tilelang_kernel_fails_before_timing(monkeypatch):
    mod = _import_module(monkeypatch)
    log = _fake_indexer_gpu(monkeypatch, mod, chooses_ctas=False)
    with pytest.raises(RuntimeError, match="ran no TileLang decode MQA kernel"):
        mod._run_qsa_indexer_point(CONFIG, 40, 2048, 8192, device="cuda:0")
    assert not [entry for entry in log if entry[0] in ("benchmark", "profile")]


# --- GDN gated RMSNorm (component gdn_gated_norm) ---------------------------------

GDN_CONFIG = {
    **CONFIG,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 12,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 16,
    "rms_norm_eps": 1e-6,
    "output_gate_type": "sigmoid",
}


class _FakeTensor:
    def __init__(self, name, shape, strides=None):
        self.name, self.shape = name, tuple(shape)
        self.strides = strides


def _gated_norm_fakes(monkeypatch, mod):
    """SGLang's RMSNormGated and prefill projection views, and the shared chained timer,
    as recording fakes; returns the log they write."""
    log = {"randn": [], "calls": [], "views": [], "timer": []}
    count = iter(range(1, 1000))
    mod.torch.bfloat16 = "bfloat16"
    mod.torch.randn = lambda *shape, **kw: log["randn"].append((shape, kw)) or _FakeTensor(f"randn{next(count)}", shape)

    class RMSNormGated:
        def __init__(self, hidden_size, **kwargs):
            log["init"] = (hidden_size, kwargs)
            self.activation = kwargs.get("activation", "swish")

        def __call__(self, x, z):
            log["calls"].append((x.name, z))
            return _FakeTensor(f"y{next(count)}", x.shape)

    def views(mixed_qkvz, mixed_ba, heads_k, heads_v, head_k, head_v):
        log["views"].append((mixed_qkvz.shape, mixed_ba.shape, heads_k, heads_v, head_k, head_v))
        tokens, width = mixed_qkvz.shape
        return None, _FakeTensor("z_view", (tokens, heads_v, head_v), (width, head_v, 1)), None, None

    def timer(*, device, step, num_warmup, num_iterations, stand_in=None):
        log["timer"].append((device, num_warmup, num_iterations))
        log["stand_in"] = stand_in
        step()
        step()
        step.restart()
        step()
        return {"latency_ms": 0.0021, "power_stats": None, "used_cuda_graph": True}

    gated = types.ModuleType("sglang.kernels.ops.attention.fla.layernorm_gated")
    gated.RMSNorm = RMSNormGated
    proj = types.ModuleType("sglang.kernels.ops.attention.triton_gdn_fused_proj")
    proj.qwen3_5_gdn_prefill_projection_views = views
    mhc = types.ModuleType("collector.sglang.collect_mhc_module")
    mhc.time_chained_calls = timer
    mhc.l2_evicting_stand_in = lambda device: f"stand-in on {device}"
    for name in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.attention"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "sglang.kernels.ops.attention.fla", types.ModuleType("fla"))
    monkeypatch.setitem(sys.modules, gated.__name__, gated)
    monkeypatch.setitem(sys.modules, proj.__name__, proj)
    monkeypatch.setitem(sys.modules, mhc.__name__, mhc)
    return log


@pytest.mark.parametrize(("tp_size", "heads_v", "heads_k"), [(1, 12, 4), (4, 3, 1)])
def test_a_generation_gated_norm_row_chains_the_norm_on_a_contiguous_gate(monkeypatch, tp_size, heads_v, heads_k):
    mod = _import_module(monkeypatch)
    log = _gated_norm_fakes(monkeypatch, mod)
    latency, power, source, used_graph = mod._run_gdn_gated_norm_point(
        GDN_CONFIG, "generation", 8, tp_size, device="cuda:0"
    )
    # SGLang's construction (qwen3_5.py:507-518): one group of head_v_dim, norm before
    # the sigmoid gate, in BF16 on the device.
    assert log["init"] == (
        16,
        {
            "eps": 1e-6,
            "group_size": None,
            "norm_before_gate": True,
            "device": "cuda:0",
            "dtype": "bfloat16",
            "activation": "sigmoid",
        },
    )
    # The rank's value heads are the rows: 8 tokens x heads_v, and a contiguous gate.
    assert [shape for shape, _kw in log["randn"]] == [(8 * heads_v, 16), (8 * heads_v, 16)]
    gate = log["calls"][0][1]
    assert gate.name == "randn2" and gate.shape == (8 * heads_v, 16) and not log["views"]
    # Each call reads the previous call's output; a restart reads the first input again.
    assert [x for x, _z in log["calls"]] == ["randn1", "y3", "randn1"]
    assert {z.name for _x, z in log["calls"]} == {"randn2"}
    assert log["timer"] == [("cuda:0", 5, 20)]
    assert (latency, power, used_graph) == (0.0021, None, True)
    assert source == "sglang.layernorm_gated._layer_norm_fwd_1pass[z=contiguous,activation=sigmoid]"


def test_a_context_gated_norm_row_reads_serving_strided_prefill_gate(monkeypatch):
    mod = _import_module(monkeypatch)
    log = _gated_norm_fakes(monkeypatch, mod)
    *_timing, source, _used = mod._run_gdn_gated_norm_point(GDN_CONFIG, "context", 64, 2, device="cuda:0")
    # TP 2: 2 key heads, 6 value heads; the projection is [q | k | v | z] and [b | a].
    qkv_dim = 2 * 8 * 2 + 6 * 16
    assert log["views"] == [((64, qkv_dim + 6 * 16), (64, 12), 2, 6, 8, 16)]
    gate = log["calls"][0][1]
    assert gate.name == "z_view" and gate.shape == (64, 6, 16) and gate.strides == (qkv_dim + 6 * 16, 16, 1)
    assert source == "sglang.layernorm_gated._layer_norm_fwd_1pass[z=strided,activation=sigmoid]"


def test_gated_norm_heads_must_shard_over_attention_tp(monkeypatch):
    mod = _import_module(monkeypatch)
    _gated_norm_fakes(monkeypatch, mod)
    with pytest.raises(ValueError, match="do not shard over attention TP 8"):
        mod._run_gdn_gated_norm_point(GDN_CONFIG, "generation", 8, 8, device="cuda:0")


@pytest.mark.parametrize(
    ("phase", "points", "match"),
    [
        ("context", [[2, 0, 64]], r"context points are \[1, 0, tokens\]"),
        ("generation", [[8, 0, 2]], r"generation points are \[tokens, 0, 1\]"),
        ("verify", [[8, 4, 8]], "context or generation rows"),
    ],
)
def test_gated_norm_points_are_token_major(monkeypatch, phase, points, match):
    mod = _import_module(monkeypatch)
    with pytest.raises(ValueError, match=match):
        mod._check_points("gdn_gated_norm", phase, points)


def test_a_gated_norm_row_builds_no_module_and_logs_the_gdn_value_geometry(monkeypatch):
    mod, timed = _runner(monkeypatch)
    monkeypatch.setattr(mod, "_checked_text_config", lambda _path: dict(GDN_CONFIG))
    calls = []
    monkeypatch.setattr(
        mod,
        "_run_gdn_gated_norm_point",
        lambda _config, phase, tokens, tp, **_kw: calls.append((phase, tokens, tp)) or (0.002, None, "k", True),
    )
    mod.run_qwen38_module(
        "gdn_gated_norm", "generation", "target", 2, "none", "none", "none", FP8, [[1, 0, 1], [36, 0, 1]], 0
    )
    mod.run_qwen38_module("gdn_gated_norm", "context", "target", 1, "none", "none", "none", FP8, [[1, 0, 2048]], 0)
    assert calls == [("generation", 1, 2), ("generation", 36, 2), ("context", 2048, 1)]
    assert "load" not in timed
    assert [(row["phase"], row["tp_size"], row["batch_size"], row["x"]) for row in timed["rows"]] == [
        ("generation", 2, 1, 1),
        ("generation", 2, 36, 1),
        ("context", 1, 1, 2048),
    ]

    logged = []
    monkeypatch.setattr(mod, "get_version", lambda _pkg: "0.5.23")
    monkeypatch.setattr(mod, "log_perf", lambda **kwargs: logged.append(kwargs) or True)
    timed["log_row"](
        perf_filename="/tmp/qwen38_module_perf.txt",
        model_path=FP8,
        config=GDN_CONFIG,
        component="gdn_gated_norm",
        phase="generation",
        role="target",
        tp_size=2,
        kv_cache_dtype="none",
        indexer_dtype="none",
        ple_table_dtype="none",
        batch_size=36,
        prefix=0,
        x=1,
        used_cuda_graph=True,
        latency_ms=0.0021,
        kernel_source="k",
        device_name="GPU",
        power_stats=None,
    )
    ((row,),) = [call["item_list"] for call in logged]
    # The GDN value heads (global) and their head dim; no attention or indexer geometry.
    assert [row[key] for key in ("num_heads", "num_kv_heads", "head_dim")] == [12, 0, 16]
    assert [row[key] for key in ROW_COLUMNS[10:14]] == [0, 0, 0, 0]
    assert (row["batch_size"], row["x"], row["seq_len"], row["latency"]) == (36, 1, 1, "0.0021")


def test_the_l2evict_timing_puts_the_stand_in_between_generation_calls_only(monkeypatch):
    mod = _import_module(monkeypatch)
    log = _gated_norm_fakes(monkeypatch, mod)
    mod._run_gdn_gated_norm_point(GDN_CONFIG, "generation", 8, 1, device="cuda:0", timing="l2evict")
    assert log["stand_in"] == "stand-in on cuda:0"
    mod._run_gdn_gated_norm_point(GDN_CONFIG, "generation", 8, 1, device="cuda:0")
    assert log["stand_in"] is None
    with pytest.raises(ValueError, match="prefill rows stay chained"):
        mod._run_gdn_gated_norm_point(GDN_CONFIG, "context", 64, 1, device="cuda:0", timing="l2evict")
    with pytest.raises(ValueError, match="unknown gated-norm timing"):
        mod._run_gdn_gated_norm_point(GDN_CONFIG, "generation", 8, 1, device="cuda:0", timing="eager")


def test_a_points_run_records_its_timing_and_passes_it_to_the_gated_norm_rows(monkeypatch, tmp_path):
    mod, timed = _runner(monkeypatch)
    monkeypatch.setattr(mod, "_checked_text_config", lambda _path: dict(GDN_CONFIG))
    monkeypatch.setattr(mod, "get_version", lambda _pkg: "0.5.23")
    monkeypatch.setenv("AISIM_COLLECTOR_REF", "abc123")
    calls = []
    monkeypatch.setattr(
        mod,
        "_run_gdn_gated_norm_point",
        lambda _config, phase, tokens, tp, **kw: calls.append((phase, tokens, tp, kw["timing"]))
        or (0.002, None, "k", True),
    )
    monkeypatch.setattr(mod, "_stand_in_record", lambda device, timing: {"device": device, "timing": timing})
    row = ["gdn_gated_norm", "generation", "target", 2, "none", "none", "none", FP8, [[8, 0, 1], [36, 0, 1]]]
    mod._run_points(row, 0, str(tmp_path), "l2evict")
    assert calls == [("generation", 8, 2, "l2evict"), ("generation", 36, 2, "l2evict")]
    record = json.loads((tmp_path / mod.POINTS_RECORD).read_text())
    assert (record["timing"], record["result"], record["row"][0]) == ("l2evict", "ok", "gdn_gated_norm")
    assert record["stand_in"] == {"device": "cuda:0", "timing": "l2evict"}
    # Another component has no l2evict timing.
    with pytest.raises(ValueError, match="gdn_gated_norm rows only"):
        mod.run_qwen38_module(
            "qsa_indexer",
            "generation",
            "target",
            1,
            "fp8",
            "bfloat16",
            "none",
            FP8,
            [[40, 2048, 8192]],
            0,
            timing="l2evict",
        )


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (["--component", "gdn_gated_norm", "--phase", "generation", "--timing", "l2evict"], "--points runs"),
        (
            ["--component", "gdn_gated_norm", "--phase", "context", "--points", "1,0,64", "--timing", "l2evict"],
            "generation rows only",
        ),
        (["--component", "qsa", "--phase", "generation", "--points", "1,0,64", "--timing", "l2evict"], "rows only"),
    ],
)
def test_the_cli_takes_the_l2evict_timing_for_gated_norm_generation_points_only(monkeypatch, capsys, argv, error):
    mod = _import_module(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["collect_qwen38_module.py", *argv])
    with pytest.raises(SystemExit):
        mod.main()
    assert error in capsys.readouterr().err


def test_the_cli_runs_gated_norm_generation_points_with_the_l2evict_timing(monkeypatch):
    mod = _import_module(monkeypatch)
    runs = []
    monkeypatch.setattr(
        mod, "_run_points", lambda row, gpu_id, output, timing: runs.append((row, gpu_id, output, timing))
    )
    argv = ["--component", "gdn_gated_norm", "--phase", "generation", "--tp-size", "2", "--timing", "l2evict"]
    argv += ["--points", "1,0,1", "36,0,1", "--output-path", "/tmp/gn", "--device", "cuda:1"]
    monkeypatch.setattr(sys, "argv", ["collect_qwen38_module.py", *argv])
    mod.main()
    ((row, gpu_id, output, timing),) = runs
    assert row[:8] == ["gdn_gated_norm", "generation", "target", 2, "none", "none", "none", FP8]
    assert (row[8], gpu_id, output, timing) == ([[1, 0, 1], [36, 0, 1]], 1, "/tmp/gn", "l2evict")


def test_gated_norm_rows_keep_their_microsecond_latency_and_others_four_decimals(monkeypatch):
    mod = _import_module(monkeypatch)
    assert mod._latency_columns("gdn_gated_norm", "generation", 0.00141234567, None)["latency"] == "0.00141234567"
    assert mod._latency_columns("ple", "generation", 0.00141234567, None)["latency"] == "0.0014"
