# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import gc
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
SOURCE_PATH = Path(__file__).resolve().parents[4] / "collector" / "sglang" / "collect_gdn.py"
BACKEND_MAP_PATH = Path(__file__).resolve().parents[4] / "collector" / "kernel_source_backends.yaml"


def test_gdn_causal_conv_mapping_preserves_version_ambiguity_and_exact_siblings():
    import yaml

    mappings = yaml.safe_load(BACKEND_MAP_PATH.read_text(encoding="utf-8"))["mappings"]
    by_source_and_op = {
        (entry["kernel_source"], (entry.get("match") or {}).get("op_file")): entry["backend"]
        for entry in mappings
        if entry["framework"] == "sglang"
    }

    assert by_source_and_op[("causal_conv1d_update", "gdn_perf")] == "unverified"
    assert by_source_and_op[("causal_conv1d_update", "kda_perf")] == "triton"
    assert by_source_and_op[("flashinfer_gated_delta_rule_decode", None)] == "flashinfer"


def test_gdn_context_does_not_silently_drop_fixed_capacity_shapes():
    tree = ast.parse(SOURCE_PATH.read_text(encoding="utf-8"), filename=str(SOURCE_PATH))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_gdn_context_benchmark"
    )
    referenced_names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}

    assert "MAX_GDN_CONTEXT_TOKENS" not in referenced_names
    assert "MAX_GDN_CONTEXT_VALUE_ELEMENTS" not in referenced_names
    assert "skipped_points" not in referenced_names


def test_gdn_context_raises_on_conv_int32_offset_overflow():
    # Verified framework kernel limit, not a silent skip: stock 0.5.14
    # _causal_conv1d_fwd_kernel int32 token-offset overflow at 2**31 packed
    # elements (causal_conv1d_triton.py:398-405; RTX 6000 Pro memcheck
    # 2026-07-06). The guard must RAISE inside the sweep loop so the cell
    # contributes to the failing group summary instead of corrupting the CUDA
    # context and aborting the remaining cells.
    source = SOURCE_PATH.read_text(encoding="utf-8")
    assert "total_tokens * conv_channels >= 2**31" in source
    assert "int32 token-offset overflow" in source
    assert "causal_conv1d_triton.py:398-405" in source
    assert "SGLang causal_conv1d Triton kernel int32 token-offset" in source
    assert "causal_conv1d_triton.py:373-379" in source
    # It must raise the dedicated type, so the sweep can tell a cited kernel
    # limit apart from a genuine collector failure and keep measuring the rest.
    assert "raise SGLangGdnKernelLimit(" in source
    tree = ast.parse(source, filename=str(SOURCE_PATH))
    guard = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SGLangGdnKernelLimit")
    assert {"ValueError"} <= {base.id for base in guard.bases if isinstance(base, ast.Name)}


def _load_kernel_limit_error():
    # Exec both together: _gdn_context_incomplete_error resolves
    # _gdn_context_summary from its globals at call time.
    names = ("_gdn_context_summary", "_gdn_context_incomplete_error")
    tree = ast.parse(SOURCE_PATH.read_text(encoding="utf-8"), filename=str(SOURCE_PATH))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(nodes) == len(names)
    namespace: dict = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE_PATH), "exec"), namespace)
    return namespace["_gdn_context_incomplete_error"]


def test_gdn_kernel_limit_error_is_classified_not_unexpected():
    # The per-cell guard is expected on every rerun of the 0.5.21 grid (two
    # context cases lose 10 and 6 cells to it, 2026-11-02 C3.4 gate), so the
    # failure record must read kernel_limit, not unexpected — otherwise the
    # run looks like a collector defect forever (failure_handling.md).
    # collect._classify_exception keys on exactly this prefix
    # (test_error_classification.py pins that contract); importing collect
    # here would need PYTHONPATH=collector and a torch-bearing image.
    collect_source = (SOURCE_PATH.parents[1] / "collect.py").read_text(encoding="utf-8")
    assert 'KERNEL_LIMIT_PREFIX = "FIXME(kernel-limit)"' in collect_source

    incomplete_error = _load_kernel_limit_error()
    error = incomplete_error(
        successful_points=102,
        failed_points=0,
        kernel_limit_points=10,
        total_points=112,
        kernel_limit_cells=["batch_size=64/seq_len=4096"],
    )

    assert error is not None
    assert str(error).lstrip().startswith("FIXME(kernel-limit)")


def test_gdn_context_kernel_limit_only_case_reports_fixme_and_names_cells():
    incomplete_error = _load_kernel_limit_error()

    error = incomplete_error(
        successful_points=102,
        failed_points=0,
        kernel_limit_points=10,
        total_points=112,
        kernel_limit_cells=["batch_size=64/seq_len=4096", "batch_size=64/seq_len=8192"],
    )

    assert error is not None
    message = str(error)
    assert message.startswith("FIXME(kernel-limit):")
    assert "measured 102/112 cells" in message
    assert "kernel_limit=10" not in message  # the cells are named instead
    assert "batch_size=64/seq_len=4096" in message
    assert "batch_size=64/seq_len=8192" in message
    assert "causal_conv1d_triton.py:373-379" in message


def test_gdn_context_incomplete_error_prefers_real_failure_over_kernel_limit():
    incomplete_error = _load_kernel_limit_error()

    error = incomplete_error(
        successful_points=100,
        failed_points=2,
        kernel_limit_points=10,
        total_points=112,
        kernel_limit_cells=["batch_size=64/seq_len=4096"],
    )

    assert error is not None
    message = str(error)
    assert not message.startswith("FIXME(kernel-limit):")
    assert "strict completeness" in message
    assert "error=2" in message
    assert "kernel_limit=10" in message


def test_gdn_context_complete_case_raises_nothing():
    incomplete_error = _load_kernel_limit_error()

    assert (
        incomplete_error(
            successful_points=112,
            failed_points=0,
            kernel_limit_points=0,
            total_points=112,
            kernel_limit_cells=[],
        )
        is None
    )


def _load_function(source_path: Path, name: str, namespace: dict | None = None):
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    loaded = dict(namespace or {})
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source_path), "exec"), loaded)
    return loaded[name]


def test_gdn_collector_entry_rejects_unplanned_state_dtypes_before_runtime_imports(monkeypatch):
    from collector.case_generator import GDN_SSM_STATE_DTYPES

    run_gdn = _load_function(SOURCE_PATH, "run_gdn_torch", {"GDN_SSM_STATE_DTYPES": GDN_SSM_STATE_DTYPES})
    imported = []
    original_import = __import__

    def recording_import(name, *args, **kwargs):
        imported.append(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", recording_import)

    with pytest.raises(ValueError, match="supports mamba_ssm_dtype in"):
        run_gdn(
            phase="generation",
            d_model=2048,
            d_conv=4,
            num_k_heads=16,
            head_k_dim=128,
            num_v_heads=32,
            head_v_dim=128,
            batch_size_list=[1],
            seq_len_list=None,
            model_name="example/float16-state",
            mamba_ssm_dtype="float16",
            perf_filename="unused.parquet",
        )

    assert imported == []


class TestResolveFlashinferGdnDecode:
    """_resolve_flashinfer_gdn_decode: serving auto-selects
    the FlashInfer bf16-state GDN decode kernel only on capability major 10
    (is_sm100_supported() — sm 100/103 yes, sm 120 NO) AND when the model's
    mamba_ssm_dtype is bfloat16 (server_args.py:4884-4915). An
    import failure must surface as a classified failure the caller raises
    ONLY for bf16-state cases; fp32-state (every bundled Qwen3.5/3.6 config)
    and non-major-10 SMs stay legitimate no-ops even when FlashInfer is
    importable."""

    def _resolve(self, sm_version: int):
        return _load_function(
            SOURCE_PATH,
            "_resolve_flashinfer_gdn_decode",
            {"get_sm_version": lambda: sm_version},
        )

    def test_not_applicable_below_sm100(self):
        resolve = self._resolve(90)

        assert resolve("bfloat16") == (None, None)

    def test_not_applicable_on_sm120_regardless_of_dtype(self):
        # is_sm100_supported() is capability major EXACTLY 10: sm 120
        # (rtx_pro_6000_server) never takes the FlashInfer decode lane, so
        # the resolver must not require (or even attempt) it there.
        resolve = self._resolve(120)

        assert resolve("float32") == (None, None)
        assert resolve("bfloat16") == (None, None)

    def test_boundary_sm100_takes_mandatory_lane_branch_for_bf16(self, monkeypatch):
        # SM100 itself (the boundary) must already take the mandatory-lane
        # branch for a bf16-state case: the guard is `100 <= sm < 110`.
        monkeypatch.setitem(sys.modules, "flashinfer", None)
        monkeypatch.setitem(sys.modules, "flashinfer.gdn_decode", None)
        resolve = self._resolve(100)

        kernel_fn, error_message = resolve("bfloat16")

        assert kernel_fn is None
        assert error_message is not None
        assert "SM100" in error_message

    def test_classified_error_when_unavailable_on_sm100_bf16(self, monkeypatch):
        # Force the package unavailable even in environments that install it.
        # The previous code returned a bare None here (CodeRabbit finding), so
        # the caller happily skipped the row and the case reported success.
        monkeypatch.setitem(sys.modules, "flashinfer", None)
        monkeypatch.setitem(sys.modules, "flashinfer.gdn_decode", None)
        resolve = self._resolve(103)

        kernel_fn, error_message = resolve("bfloat16")

        assert kernel_fn is None
        assert error_message is not None
        assert "SM103" in error_message
        assert "collection environment gap" in error_message

    @pytest.mark.parametrize("error_type", [ImportError, OSError, RuntimeError])
    def test_classifies_all_runtime_import_failures(self, monkeypatch, error_type):
        original_import = __import__

        def failing_import(name, *args, **kwargs):
            if name == "flashinfer.gdn_decode":
                raise error_type("synthetic loader failure")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr("builtins.__import__", failing_import)
        resolve = self._resolve(103)

        kernel_fn, error_message = resolve("bfloat16")

        assert kernel_fn is None
        assert error_message is not None
        assert error_type.__name__ in error_message
        assert "collection environment gap" in error_message

    def test_fp32_state_never_resolves_flashinfer_on_sm100(self, monkeypatch):
        # Serving never selects the FlashInfer backend for an fp32-state
        # model (every bundled Qwen3.5/3.6 config), even when the package is
        # importable in the collection image.
        sentinel = object()
        fake_gdn_decode = types.ModuleType("flashinfer.gdn_decode")
        fake_gdn_decode.gated_delta_rule_decode_pretranspose = sentinel
        fake_flashinfer = types.ModuleType("flashinfer")
        fake_flashinfer.gdn_decode = fake_gdn_decode
        monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
        monkeypatch.setitem(sys.modules, "flashinfer.gdn_decode", fake_gdn_decode)
        resolve = self._resolve(103)

        assert resolve("float32") == (None, None)

    def test_explicit_bf16_fixture_returns_kernel_when_available_on_sm100(self, monkeypatch):
        sentinel = object()
        fake_gdn_decode = types.ModuleType("flashinfer.gdn_decode")
        fake_gdn_decode.gated_delta_rule_decode_pretranspose = sentinel
        fake_flashinfer = types.ModuleType("flashinfer")
        fake_flashinfer.gdn_decode = fake_gdn_decode
        monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
        monkeypatch.setitem(sys.modules, "flashinfer.gdn_decode", fake_gdn_decode)
        resolve = self._resolve(103)

        kernel_fn, error_message = resolve("bfloat16")

        assert kernel_fn is sentinel
        assert error_message is None

    def test_flashinfer_default_lane_resolves_only_for_the_bf16_state_cases(self, monkeypatch):
        from collector.case_generator import get_common_gdn_test_cases

        sentinel = object()
        fake_gdn_decode = types.ModuleType("flashinfer.gdn_decode")
        fake_gdn_decode.gated_delta_rule_decode_pretranspose = sentinel
        fake_flashinfer = types.ModuleType("flashinfer")
        fake_flashinfer.gdn_decode = fake_gdn_decode
        monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
        monkeypatch.setitem(sys.modules, "flashinfer.gdn_decode", fake_gdn_decode)
        resolve = self._resolve(103)

        generation_cases = [case for case in get_common_gdn_test_cases() if case.phase == "generation"]
        selected = [case for case in generation_cases if resolve(case.mamba_ssm_dtype)[0] is not None]

        assert {case.mamba_ssm_dtype for case in generation_cases} == {"float32", "bfloat16"}
        # Only Qwen3.8-Flash-Next declares a bfloat16 state (its Blackwell serving state).
        assert selected
        assert {(case.model_name, case.mamba_ssm_dtype) for case in selected} == {
            ("Qwen/Qwen3.8-Flash-Next-FP8", "bfloat16")
        }


class _FakeTensor:
    def view(self, *_args):
        return self

    def data_ptr(self):
        return 4096  # 32-byte aligned, as torch's caching allocator aligns blocks

    def detach(self):
        return self

    def float(self):
        return self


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


class _FakeTorch:
    bfloat16 = "bfloat16"
    float16 = "float16"
    float32 = "float32"
    int32 = "int32"
    cuda = _FakeCuda()

    @staticmethod
    def device(value):
        return value

    @staticmethod
    def set_default_device(_device):
        pass

    @staticmethod
    def randn(*_args, **_kwargs):
        return _FakeTensor()

    @staticmethod
    def zeros(*_args, **_kwargs):
        return _FakeTensor()

    @staticmethod
    def ones(*_args, **_kwargs):
        return _FakeTensor()

    @staticmethod
    def arange(*_args, **_kwargs):
        return _FakeTensor()

    @staticmethod
    def empty(*_args, **_kwargs):
        return _FakeTensor()

    @staticmethod
    def split(_tensor, _sizes, dim=-1):
        assert dim == -1
        return _FakeTensor(), _FakeTensor(), _FakeTensor()


class _FakeBenchmark:
    def __init__(self, kernel_func):
        self._kernel_func = kernel_func

    def __enter__(self):
        self._kernel_func()
        return {"latency_ms": 1.0, "power_stats": None}

    def __exit__(self, *_args):
        return False


def _run_generation_case(
    *,
    dtype,
    flashinfer_kernel,
    flashinfer_error=None,
    invoked=None,
    logged=None,
    allocations=None,
    resolve=None,
    decode_backend=None,
    extra_namespace=None,
    rows=None,
):
    invoked = [] if invoked is None else invoked
    logged = [] if logged is None else logged
    allocations = [] if allocations is None else allocations
    rows = [] if rows is None else rows
    fake_torch = _FakeTorch()
    original_zeros = fake_torch.zeros

    def recording_zeros(*args, **kwargs):
        allocations.append((args, kwargs.get("dtype")))
        return original_zeros(*args, **kwargs)

    def recording_log_perf(**kwargs):
        logged.append(kwargs["kernel_source"])
        rows.extend(kwargs["item_list"])
        return True

    fake_torch.zeros = recording_zeros
    run_generation = _load_function(
        SOURCE_PATH,
        "run_gdn_generation_benchmark",
        {
            "gc": gc,
            "torch": fake_torch,
            "aic_debug": 0,
            "causal_conv1d_update": lambda *_args, **_kwargs: invoked.append("causal_conv1d_update"),
            "fused_recurrent_gated_delta_rule_packed_decode": lambda **_kwargs: invoked.append(
                "fused_recurrent_gated_delta_rule_packed_decode"
            ),
            "_gdn_state_dtype": _load_function(SOURCE_PATH, "_gdn_state_dtype", {"torch": fake_torch}),
            "_resolve_flashinfer_gdn_decode": resolve or (lambda _dtype: (flashinfer_kernel, flashinfer_error)),
            "_resolve_fused_gdn_decode_conv": lambda: None,  # <0.5.21 split conv lane
            "benchmark_with_power": lambda *, kernel_func, **_kwargs: _FakeBenchmark(kernel_func),
            "log_perf": recording_log_perf,
            **(extra_namespace or {}),
        },
    )

    run_generation(
        d_model=2048,
        d_conv=4,
        num_k_heads=16,
        head_k_dim=128,
        num_v_heads=32,
        head_v_dim=128,
        batch_size_list=[1],
        model_name="explicit-test-fixture",
        perf_filename="unused.txt",
        sglang_version="0.5.14",
        device="cuda:0",
        mamba_ssm_dtype=dtype,
        decode_backend=decode_backend,
    )
    return invoked, logged, allocations


@pytest.mark.parametrize(
    ("dtype", "flashinfer_selected", "expected_decode_source"),
    [
        pytest.param("float32", False, "fused_recurrent_gated_delta_rule_packed_decode", id="sm100-fp32-fla"),
        pytest.param("bfloat16", False, "fused_recurrent_gated_delta_rule_packed_decode", id="sm120-bf16-fla"),
        pytest.param("bfloat16", True, "flashinfer_gated_delta_rule_decode", id="sm100-bf16-flashinfer"),
    ],
)
def test_generation_invokes_and_logs_exactly_one_serving_decode_backend(
    dtype, flashinfer_selected, expected_decode_source
):
    def flashinfer_kernel(**_kwargs):
        invoked_by_flashinfer.append("flashinfer_gated_delta_rule_decode")

    invoked_by_flashinfer = []
    invoked, logged, _allocations = _run_generation_case(
        dtype=dtype,
        flashinfer_kernel=flashinfer_kernel if flashinfer_selected else None,
    )
    invoked += invoked_by_flashinfer

    assert [source for source in invoked if "gated_delta_rule" in source] == [expected_decode_source]
    assert [source for source in logged if "gated_delta_rule" in source] == [expected_decode_source]


def test_generation_missing_selected_flashinfer_raises_classified_failure_without_fla_row():
    error = "SM103 FlashInfer collection environment gap"
    invoked = []
    logged = []

    with pytest.raises(RuntimeError, match=error):
        _run_generation_case(
            dtype="bfloat16",
            flashinfer_kernel=None,
            flashinfer_error=error,
            invoked=invoked,
            logged=logged,
        )

    assert "fused_recurrent_gated_delta_rule_packed_decode" not in invoked
    assert "fused_recurrent_gated_delta_rule_packed_decode" not in logged
    assert logged == ["causal_conv1d_update"]


@pytest.mark.parametrize(
    ("sm_version", "dtype", "flashinfer_selected", "expected_decode_source", "expected_state_dtype"),
    [
        pytest.param(
            100, "float32", False, "fused_recurrent_gated_delta_rule_packed_decode", "float32", id="sm100-fp32-fla"
        ),
        pytest.param(
            103, "float32", False, "fused_recurrent_gated_delta_rule_packed_decode", "float32", id="sm103-fp32-fla"
        ),
        pytest.param(
            120, "bfloat16", False, "fused_recurrent_gated_delta_rule_packed_decode", "bfloat16", id="sm120-bf16-fla"
        ),
        pytest.param(
            90, "float16", False, "fused_recurrent_gated_delta_rule_packed_decode", "float16", id="sm90-fp16-fla"
        ),
        pytest.param(
            103, "bfloat16", True, "flashinfer_gated_delta_rule_decode", "bfloat16", id="sm103-bf16-flashinfer"
        ),
    ],
)
def test_generation_dynamic_dispatch_allocates_serving_state_dtype(
    monkeypatch,
    sm_version,
    dtype,
    flashinfer_selected,
    expected_decode_source,
    expected_state_dtype,
):
    invoked_by_flashinfer = []

    def flashinfer_kernel(**_kwargs):
        invoked_by_flashinfer.append("flashinfer_gated_delta_rule_decode")

    fake_gdn_decode = types.ModuleType("flashinfer.gdn_decode")
    fake_gdn_decode.gated_delta_rule_decode_pretranspose = flashinfer_kernel
    fake_flashinfer = types.ModuleType("flashinfer")
    fake_flashinfer.gdn_decode = fake_gdn_decode
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.gdn_decode", fake_gdn_decode)
    resolve = _load_function(
        SOURCE_PATH,
        "_resolve_flashinfer_gdn_decode",
        {"get_sm_version": lambda: sm_version},
    )

    invoked, logged, allocations = _run_generation_case(
        dtype=dtype,
        flashinfer_kernel=flashinfer_kernel if flashinfer_selected else None,
        resolve=resolve,
    )
    invoked += invoked_by_flashinfer

    assert [source for source in invoked if "gated_delta_rule" in source] == [expected_decode_source]
    assert [source for source in logged if "gated_delta_rule" in source] == [expected_decode_source]
    state_allocations = [allocation_dtype for (shape, allocation_dtype) in allocations if len(shape) == 4]
    assert state_allocations == [expected_state_dtype]


def test_generation_dynamic_missing_flashinfer_raises_without_fla_invocation_or_row(monkeypatch):
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    monkeypatch.setitem(sys.modules, "flashinfer.gdn_decode", None)
    resolve = _load_function(
        SOURCE_PATH,
        "_resolve_flashinfer_gdn_decode",
        {"get_sm_version": lambda: 100},
    )
    invoked = []
    logged = []

    with pytest.raises(RuntimeError, match="FlashInfer bf16 GDN decode lane required but unavailable"):
        _run_generation_case(
            dtype="bfloat16",
            flashinfer_kernel=None,
            resolve=resolve,
            invoked=invoked,
            logged=logged,
        )

    assert "fused_recurrent_gated_delta_rule_packed_decode" not in invoked
    assert "fused_recurrent_gated_delta_rule_packed_decode" not in logged
    assert logged == ["causal_conv1d_update"]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_generation_rows_record_the_state_dtype(dtype):
    rows = []
    _run_generation_case(dtype=dtype, flashinfer_kernel=None, rows=rows)

    assert rows
    assert {row["mamba_ssm_dtype"] for row in rows} == {dtype}


class _FakeExplicitKernel:
    use_state_pool = False

    def __init__(self, invoked):
        self.invoked = invoked

    def decode(self, q, k, v, a, b, **kwargs):
        assert set(kwargs) == {"A_log", "dt_bias", "ssm_states", "cache_indices", "query_start_loc"}
        self.invoked.append("FlashInferGDNKernel.decode")


def test_explicit_sm90_flashinfer_dispatch_times_the_kernel_decode_only():
    """The additional SM90 dispatch times FlashInferGDNKernel.decode on the float32 pool;
    the conv update row belongs to the case's Triton dispatch."""
    invoked, rows = [], []
    kernel = _FakeExplicitKernel(invoked)
    _invoked, logged, allocations = _run_generation_case(
        dtype="float32",
        flashinfer_kernel=None,
        decode_backend="flashinfer",
        extra_namespace={"_resolve_explicit_flashinfer_gdn_decode_sm90": lambda _dtype: (kernel, None)},
        rows=rows,
        invoked=invoked,
    )

    assert logged == ["flashinfer_gated_delta_rule_decode"]
    assert invoked == ["FlashInferGDNKernel.decode"]
    assert {row["mamba_ssm_dtype"] for row in rows} == {"float32"}
    assert [dtype for shape, dtype in allocations if len(shape) == 4] == ["float32"]


def test_triton_dispatch_where_serving_defaults_to_flashinfer_raises():
    with pytest.raises(ValueError, match="does not match this device"):
        _run_generation_case(
            dtype="bfloat16",
            flashinfer_kernel=lambda **_kwargs: None,
            decode_backend="triton",
            extra_namespace={"get_sm_version": lambda: 100},
        )


# --- prefill lanes -------------------------------------------------------------


class _CudaVersion:
    def __init__(self, cuda):
        self.cuda = cuda


def _fake_lanes(invoked):
    def prefill_fn(**_kwargs):
        invoked.append("flashinfer_chunk_gated_delta_rule")
        return None, None

    return {
        "flashinfer_prefill_available": lambda: True,
        "flashinfer_kernels": lambda: (True, prefill_fn, None, None, None),
        "qkv_prepare": lambda q, k, v: (q, k, v),
    }


def _resolve_prefill(sm_version, *, chunk, cuda="13.0", invoked=None):
    torch = types.SimpleNamespace(version=_CudaVersion(cuda))
    return _load_function(
        SOURCE_PATH,
        "_resolve_flashinfer_gdn_prefill",
        {
            "torch": torch,
            "get_sm_version": lambda: sm_version,
            "_sglang_gdn_lanes_0521": lambda: _fake_lanes([] if invoked is None else invoked),
            "serving_memory_defaults": lambda tp_size: (chunk, 512),
        },
    )


def test_sm100_default_prefill_is_triton_at_the_16k_default_chunk_and_explicit_flashinfer_wins():
    resolve = _resolve_prefill(100, chunk=16384)
    assert resolve(128, 128, "bfloat16") is None
    assert resolve(128, 128, "bfloat16", "flashinfer") is not None


@pytest.mark.parametrize(
    ("sm", "dtype", "chunk"), [(100, "bfloat16", 8192), (90, "float32", 16384), (90, "float32", 8192)]
)
def test_default_prefill_is_flashinfer_within_the_chunk_bound(sm, dtype, chunk):
    assert _resolve_prefill(sm, chunk=chunk)(128, 128, dtype) is not None


def test_explicit_flashinfer_prefill_on_sm100_below_cuda_13_raises_like_serving():
    with pytest.raises(RuntimeError, match="needs CUDA 13"):
        _resolve_prefill(100, chunk=16384, cuda="12.9")(128, 128, "bfloat16", "flashinfer")


class _CtxTensor(_FakeTensor):
    dtype = "bfloat16"

    def transpose(self, *_args):
        return self

    def to(self, *_args, **_kwargs):
        return self

    def contiguous(self):
        return self

    def index_copy_(self, *_args):
        return self

    def __getitem__(self, _index):
        return self


class _CtxTorch(_FakeTorch):
    int64 = "int64"
    bool = "bool"
    version = _CudaVersion("13.0")
    nn = types.SimpleNamespace(functional=types.SimpleNamespace(logsigmoid=lambda tensor: tensor))

    @staticmethod
    def randn(*_args, **_kwargs):
        return _CtxTensor()

    @staticmethod
    def zeros(*_args, **_kwargs):
        return _CtxTensor()

    @staticmethod
    def arange(*_args, **_kwargs):
        return _CtxTensor()

    @staticmethod
    def sigmoid(tensor):
        return tensor

    @staticmethod
    def exp(tensor):
        return tensor

    @staticmethod
    def empty_like(tensor):
        return tensor


def _run_context_case(*, sm_version, dtype, prefill_backend, chunk):
    invoked, logged = [], []
    torch = _CtxTorch()
    resolve = _load_function(
        SOURCE_PATH,
        "_resolve_flashinfer_gdn_prefill",
        {
            "torch": torch,
            "get_sm_version": lambda: sm_version,
            "_sglang_gdn_lanes_0521": lambda: _fake_lanes(invoked),
            "serving_memory_defaults": lambda tp_size: (chunk, 512),
        },
    )
    run_context = _load_function(
        SOURCE_PATH,
        "run_gdn_context_benchmark",
        {
            "gc": gc,
            "torch": torch,
            "aic_debug": 0,
            "get_sm_version": lambda: sm_version,
            "causal_conv1d_fn": lambda *_args, **_kwargs: invoked.append("causal_conv1d_fn"),
            "chunk_gated_delta_rule": lambda *_args, **_kwargs: invoked.append("chunk_gated_delta_rule"),
            "_gdn_state_dtype": _load_function(SOURCE_PATH, "_gdn_state_dtype", {"torch": torch}),
            "_resolve_flashinfer_gdn_prefill": resolve,
            "benchmark_with_power": lambda *, kernel_func, **_kwargs: _FakeBenchmark(kernel_func),
            "log_perf": lambda **kwargs: logged.append((kwargs["kernel_source"], kwargs["item_list"][0])) or True,
            "_gdn_context_summary": lambda *_args: "",
            "_gdn_context_incomplete_error": lambda **_kwargs: None,
        },
    )
    run_context(
        d_model=2560,
        d_conv=4,
        num_k_heads=16,
        head_k_dim=128,
        num_v_heads=48,
        head_v_dim=128,
        batch_size_list=[1],
        seq_len_list=[1024],
        model_name="explicit-test-fixture",
        perf_filename="unused.txt",
        sglang_version="0.5.23",
        device="cuda:0",
        mamba_ssm_dtype=dtype,
        prefill_backend=prefill_backend,
    )
    return invoked, logged


def test_sm100_bf16_context_default_lane_is_triton_and_the_explicit_lane_flashinfer():
    """SM100, bf16 state, serving's default 16384-token chunk: the default lane times the
    conv and the Triton FLA scan; the explicit lane times only the FlashInfer scan."""
    invoked, logged = _run_context_case(sm_version=100, dtype="bfloat16", prefill_backend=None, chunk=16384)
    assert invoked == ["causal_conv1d_fn", "chunk_gated_delta_rule"]
    assert [source for source, _row in logged] == ["causal_conv1d_fn", "chunk_gated_delta_rule"]

    invoked, logged = _run_context_case(sm_version=100, dtype="bfloat16", prefill_backend="flashinfer", chunk=16384)
    assert invoked == ["flashinfer_chunk_gated_delta_rule"]
    assert [source for source, _row in logged] == ["flashinfer_chunk_gated_delta_rule"]
    assert {row["mamba_ssm_dtype"] for _source, row in logged} == {"bfloat16"}


def test_explicit_prefill_lane_refuses_to_repeat_a_flashinfer_default():
    with pytest.raises(ValueError, match="would repeat the default lane"):
        _run_context_case(sm_version=100, dtype="bfloat16", prefill_backend="flashinfer", chunk=8192)
