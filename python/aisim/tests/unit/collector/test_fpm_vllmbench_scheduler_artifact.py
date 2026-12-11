# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_vllm_instrumented_scheduler.py at
# 77723136624bbcb3270725443f9026dcd6f45d27. See THIRD_PARTY_NOTICES.md.
"""Unit tests of ``runtime/vllmbench_scheduler.py`` and ``vllmbench_types.py``: what goes into the rank artifact.

Engine provenance, the synchronizer port check, the measurement protocol with its prompt and execution
evidence, the content of measured prompts, and the keys this producer adds to or drops from Dynamo's rank
artifact. The stubs and fixtures shared by the scheduler test modules come from
``test_fpm_vllmbench_scheduler.py``, where the way these tests work is described. They need vLLM and skip as a
whole where it is not installed.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import inspect
import json
import sys
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.unit.collector._real_vllm import require_real_vllm

require_real_vllm()

import torch
import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.config import CUDAGraphMode
from vllm.utils.hashing import sha256
from vllm.v1.kv_cache_interface import KVCacheConfig

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_scheduler as scheduler_module
import vllmbench_types as types_module
from vllmbench_scheduler import (
    EAGER_WARMUP_REASON,
    BenchmarkConfig,
    BenchmarkPoint,
    VllmBenchScheduler,
)

# The two autouse fixtures apply to the tests of this module once they are in its namespace.
from .test_fpm_vllmbench_scheduler import (
    _HAS_KV_CACHE_GROUPS,
    _benchmark_capacity,
    _benchmark_save_stub,
    _digest_stub,
    _install_test_capacity_preflight,
    _isolate_synthetic_content_env,  # noqa: F401
    _make_full_attention_group,
    _vllm_logs_reach_caplog,  # noqa: F401
)
from .test_fpm_vllmbench_scheduler_grid import (
    _prefill_grid_stub,
    _realseed_prefill_stub,
)
from .test_fpm_vllmbench_scheduler_kvwarm import (
    _kvwarm_text_stub,
    _vocab_stub,
)

if not _HAS_KV_CACHE_GROUPS:
    # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU); remove once they ship 0.35.
    from vllm.v1.kv_cache_interface import FullAttentionSpec

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------
# Engine provenance (AIC-1950)
# --------------------------------------------------------------------------


class _ProvenanceBackend(enum.Enum):
    """Stands in for vLLM's AttentionBackendEnum: a plain Enum whose value is
    a class path, so json.dumps() raises on it and only ``.name`` is usable."""

    FLASHINFER_MLA = "vllm.v1.attention.backends.mla.flashinfer.FlashInferMLA"


class _ProvenanceQuantMode(enum.IntEnum):
    """Stands in for KVQuantMode: an IntEnum that would silently serialise as
    a bare integer."""

    FP8_PER_TENSOR = 1


class _ProvenanceDtype:
    """Stands in for a torch dtype: not JSON-serialisable, str() is
    ``torch.<name>``."""

    def __str__(self) -> str:
        return "torch.bfloat16"


class _ProvenanceNumpyScalar:
    """Stands in for a numpy/torch scalar: has ``.item()``, but str() would
    produce a wrapper repr rather than the bare value."""

    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value

    def __str__(self) -> str:
        return f"array({self._value})"


@dataclasses.dataclass
class _ProvenanceEplbConfig:
    window_size: int = 100
    num_redundant_experts: int = 0


class MLAAttentionSpec(SimpleNamespace):
    """The class name is the payload: the provenance block records
    ``type(spec).__name__`` for every KV cache group."""


class UniformTypeKVCacheSpecs(SimpleNamespace):
    """Stands in for vLLM's wrapper spec: same class name as the real type,
    so ``type(spec).__name__`` reports it accurately. Its own dtype/
    head_size/num_kv_heads stay unset -- real values live in the wrapped
    ``kv_cache_specs``."""


class _ExplodingConfig:
    """Any attribute read raises, which getattr(..., default) does not
    swallow: exercises the capture_error path."""

    def __getattr__(self, name):
        raise RuntimeError("boom")


def _provenance_vllm_config(
    *,
    with_indexer: bool = True,
    with_layout: bool = True,
):
    hf_config = SimpleNamespace(model_type="deepseek_v32")
    if with_indexer:
        hf_config.index_topk = 2048
        hf_config.index_n_heads = 64
        hf_config.index_head_dim = 128
    attention_config = SimpleNamespace(
        backend=_ProvenanceBackend.FLASHINFER_MLA,
        backend_per_kind={"mla_attention": _ProvenanceBackend.FLASHINFER_MLA},
        mla_prefill_backend=None,
        flash_attn_version=3,
        use_trtllm_attention=None,
        indexer_kv_dtype="auto",
        resolve_indexer_kv_dtype=lambda default: default,
    )
    cache_config = SimpleNamespace(
        cache_dtype="fp8_ds_mla",
        block_size=64,
        enable_prefix_caching=True,
        num_gpu_blocks=1234,
    )
    spec = MLAAttentionSpec(
        dtype=_ProvenanceDtype(),
        head_size=576,
        num_kv_heads=1,
        block_size=64,
        kv_quant_mode=_ProvenanceQuantMode.FP8_PER_TENSOR,
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)],
        kv_cache_layout="LBNHC" if with_layout else None,
    )
    model_config = SimpleNamespace(
        dtype=_ProvenanceDtype(),
        max_model_len=163840,
        architectures=["DeepseekV32ForCausalLM"],
        model="/weights/dsv32",
        quantization="modelopt_fp4",
        model_arch_config=SimpleNamespace(quantization_config={"quant_method": "modelopt_fp4", "group_size": 16}),
        hf_config=hf_config,
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        cache_config=cache_config,
        attention_config=attention_config,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8192,
            max_num_seqs=256,
            async_scheduling=True,
            enable_chunked_prefill=True,
            long_prefill_token_threshold=0,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=16,
            data_parallel_rank=3,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=False,
            all2all_backend="deepep_low_latency",
            eplb_config=_ProvenanceEplbConfig(),
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
            cudagraph_capture_sizes=[8, 2, 1, 0],
            max_cudagraph_capture_size=8,
        ),
        speculative_config=None,
        quant_config=None,
    )
    return vllm_config, kv_cache_config


def test_json_safe_coerces_enums_dtypes_and_dataclasses():
    coerce = types_module._json_safe

    assert coerce(_ProvenanceBackend.FLASHINFER_MLA) == "FLASHINFER_MLA"
    assert coerce(_ProvenanceQuantMode.FP8_PER_TENSOR) == "FP8_PER_TENSOR"
    assert coerce(_ProvenanceDtype()) == "bfloat16"
    assert coerce(_ProvenanceEplbConfig()) == {
        "window_size": 100,
        "num_redundant_experts": 0,
    }
    assert coerce({"a": [1, _ProvenanceBackend.FLASHINFER_MLA]}) == {"a": [1, "FLASHINFER_MLA"]}
    assert coerce(None) is None
    assert coerce(True) is True
    assert coerce(7) == 7
    assert coerce("plain") == "plain"
    json.dumps(coerce({"nested": _ProvenanceEplbConfig()}))
    # Sets/frozensets: hash order is per-process and would break Task 2's
    # cross-rank equality check, so they must come back sorted.
    assert coerce({3, 1, 2}) == [1, 2, 3]
    assert coerce(frozenset({"b", "a", "c"})) == ["a", "b", "c"]
    # Mixed types aren't mutually comparable (int < str raises); falls back
    # to sorting by str(), still deterministic.
    assert coerce({1, "a"}) == [1, "a"]
    # numpy/torch scalars: .item() before the str() fallback.
    assert coerce(_ProvenanceNumpyScalar(42)) == 42


@pytest.mark.parametrize("hash_lookahead", [None, 0, 3])
def test_bench_capture_engine_records_requested_engine_facts(hash_lookahead):
    vllm_config, kv_cache_config = _provenance_vllm_config()
    if hash_lookahead is not None:
        vllm_config.num_hash_lookahead_tokens = hash_lookahead

    engine = scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="FULL_AND_PIECEWISE",
        cudagraph_capture_sizes=[1, 2, 8],
        # Deliberately different from the fixture's vllm_config.parallel_
        # config.data_parallel_rank (3): proves data_parallel_rank in the
        # emitted block comes from this parameter, not from re-reading
        # parallel_config, which vLLM zeroes for dense-model DP children.
        dp_rank=7,
    )

    assert engine["attention"] == {
        "backend_requested": "FLASHINFER_MLA",
        "backend_per_kind": {"mla_attention": "FLASHINFER_MLA"},
        "mla_prefill_backend_requested": None,
        "flash_attn_version": 3,
        "use_trtllm_attention": None,
        "indexer_kv_dtype": "fp8",
        "indexer_kv_dtype_configured": "auto",
        "backend_resolved": None,
        "mla_prefill_backend_resolved": None,
        "resolution": "pending_worker_probe",
        "indexer": {
            "index_topk": 2048,
            "index_n_heads": 64,
            "index_head_dim": 128,
        },
    }
    assert engine["kv_cache"] == {
        "cache_dtype": "fp8_ds_mla",
        "block_size": 64,
        "enable_prefix_caching": True,
        "num_hash_lookahead_tokens": hash_lookahead or 0,
        "kv_cache_layout": "LBNHC",
        "groups": [
            {
                "type": "MLAAttentionSpec",
                "dtype": "bfloat16",
                "head_size": 576,
                "num_kv_heads": 1,
                "block_size": 64,
                "kv_quant_mode": "FP8_PER_TENSOR",
            }
        ],
    }
    assert engine["quantization"] == {
        "method": "modelopt_fp4",
        "checkpoint_config": {"quant_method": "modelopt_fp4", "group_size": 16},
        "quant_config_class": None,
    }
    assert engine["scheduler"] == {
        "max_num_batched_tokens": 8192,
        "max_num_seqs": 256,
        "async_scheduling": True,
        "enable_chunked_prefill": True,
        "long_prefill_token_threshold": 0,
    }
    assert engine["model"] == {
        "dtype": "bfloat16",
        "model_type": "deepseek_v32",
        "architectures": ["DeepseekV32ForCausalLM"],
        "model": "/weights/dsv32",
    }
    assert engine["parallel"] == {
        "data_parallel_size": 16,
        "data_parallel_rank": 7,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 2,
        "decode_context_parallel_size": 1,
        "enable_expert_parallel": True,
        "enable_eplb": False,
        "all2all_backend": "deepep_low_latency",
        "eplb_config": {"window_size": 100, "num_redundant_experts": 0},
    }
    assert engine["speculative"] is None
    assert engine["graph"] == {
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": [1, 2, 8],
        "resolution": "pre_resolution",
    }
    assert engine["resolved"] is None
    assert engine["resolution"] == "pending_worker_probe"
    assert set(engine["versions"]) == {
        "vllm",
        "vllm_build_commit",
        "python",
    }
    assert isinstance(engine["versions"]["python"], str)
    json.dumps(engine)


@pytest.mark.parametrize("size", [None, 1, 2])
def test_bench_capture_engine_preserves_observed_decode_context_parallel_size(size):
    vllm_config, kv_cache_config = _provenance_vllm_config()
    if size is None:
        del vllm_config.parallel_config.decode_context_parallel_size
    else:
        vllm_config.parallel_config.decode_context_parallel_size = size
    engine = scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="FULL_AND_PIECEWISE",
        cudagraph_capture_sizes=[1, 2, 8],
        dp_rank=7,
    )
    assert engine["parallel"]["decode_context_parallel_size"] == size


def test_bench_capture_engine_omits_absent_optional_blocks():
    """An unresolved kv_cache_layout is omitted, and a model without a sparse
    indexer has no indexer topology."""
    vllm_config, kv_cache_config = _provenance_vllm_config(with_indexer=False, with_layout=False)

    engine = scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="FULL_AND_PIECEWISE",
        cudagraph_capture_sizes=[1, 2, 8],
        dp_rank=7,
    )

    assert "kv_cache_layout" not in engine["kv_cache"]
    assert "indexer" not in engine["attention"]
    assert engine["attention"]["indexer_kv_dtype"] is None


def test_bench_capture_engine_fans_out_uniform_type_kv_cache_specs_wrapper():
    """A group whose spec is vLLM's UniformTypeKVCacheSpecs wrapper has no
    dtype/head_size/num_kv_heads of its own; fan out the wrapped specs into
    a ``specs`` list instead of just recording nulls (M5)."""
    vllm_config, kv_cache_config = _provenance_vllm_config()
    wrapped_a = MLAAttentionSpec(
        dtype=_ProvenanceDtype(),
        head_size=576,
        num_kv_heads=1,
        block_size=64,
        kv_quant_mode=_ProvenanceQuantMode.FP8_PER_TENSOR,
    )
    wrapped_b = MLAAttentionSpec(
        dtype=_ProvenanceDtype(),
        head_size=512,
        num_kv_heads=2,
        block_size=64,
    )
    wrapper = UniformTypeKVCacheSpecs(
        block_size=64,
        kv_cache_specs={"layer.0": wrapped_a, "layer.1": wrapped_b},
    )
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=wrapper)]

    engine = scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="FULL_AND_PIECEWISE",
        cudagraph_capture_sizes=[1, 2, 8],
        dp_rank=7,
    )

    assert engine["kv_cache"]["groups"] == [
        {
            "type": "UniformTypeKVCacheSpecs",
            "dtype": None,
            "head_size": None,
            "num_kv_heads": None,
            "block_size": 64,
            "specs": [
                {
                    "type": "MLAAttentionSpec",
                    "dtype": "bfloat16",
                    "head_size": 576,
                    "num_kv_heads": 1,
                    "block_size": 64,
                    "kv_quant_mode": "FP8_PER_TENSOR",
                },
                {
                    "type": "MLAAttentionSpec",
                    "dtype": "bfloat16",
                    "head_size": 512,
                    "num_kv_heads": 2,
                    "block_size": 64,
                },
            ],
        }
    ]
    json.dumps(engine)


@pytest.mark.parametrize(
    "window,chunk,non_causal",
    [(None, None, False), (512, None, False), (None, 128, False), (None, None, True)],
)
def test_bench_capture_engine_records_full_attention_retention(window, chunk, non_causal):
    vllm_config, kv_cache_config = _provenance_vllm_config()
    if _HAS_KV_CACHE_GROUPS:
        spec = type("FullAttentionSpec", (SimpleNamespace,), {})(
            block_size=16,
            num_kv_heads=2,
            head_size=32,
            dtype=torch.bfloat16,
            sliding_window=window,
            attention_chunk_size=chunk,
            non_causal=non_causal,
        )
    else:
        spec = FullAttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=32,
            dtype=torch.bfloat16,
            sliding_window=window,
            attention_chunk_size=chunk,
            non_causal=non_causal,
        )
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=spec)]
    engine = scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="NONE",
        cudagraph_capture_sizes=[],
        dp_rank=0,
    )
    observed = engine["kv_cache"]["groups"][0]
    assert "capture_error" not in engine
    assert observed["type"] == "FullAttentionSpec"
    assert observed["sliding_window"] == window
    assert observed["attention_chunk_size"] == chunk
    assert observed["non_causal"] is non_causal
    json.dumps(engine)


def test_bench_capture_engine_preserves_absent_and_wrapped_retention():
    vllm_config, kv_cache_config = _provenance_vllm_config()
    if _HAS_KV_CACHE_GROUPS:
        full = type("FullAttentionSpec", (SimpleNamespace,), {})(
            block_size=16,
            num_kv_heads=2,
            head_size=32,
            dtype=torch.bfloat16,
            sliding_window=None,
            attention_chunk_size=None,
            non_causal=False,
        )
    else:
        full = FullAttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.bfloat16)
    older = SimpleNamespace(block_size=16)
    wrapper = UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs={"full": full, "older": older})
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=wrapper)]
    engine = scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="NONE",
        cudagraph_capture_sizes=[],
        dp_rank=0,
    )
    observed = engine["kv_cache"]["groups"][0]
    assert "capture_error" not in engine
    assert observed["specs"][0]["sliding_window"] is None
    assert observed["specs"][0]["attention_chunk_size"] is None
    assert observed["specs"][0]["non_causal"] is False
    for key in ("sliding_window", "attention_chunk_size", "non_causal"):
        assert key not in observed
        assert key not in observed["specs"][1]
    json.dumps(engine)


def test_bench_capture_engine_reports_failed_retention_observation():
    class UnreadableSpec:
        @property
        def sliding_window(self):
            raise RuntimeError("retention unavailable")

    vllm_config, kv_cache_config = _provenance_vllm_config()
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=UnreadableSpec())]
    engine = scheduler_module._bench_capture_engine(
        vllm_config,
        kv_cache_config,
        cudagraph_mode="NONE",
        cudagraph_capture_sizes=[],
        dp_rank=0,
    )
    assert engine["capture_error"] == "retention unavailable"
    json.dumps(engine)


def test_bench_capture_engine_records_capture_error_instead_of_raising():
    engine = scheduler_module._bench_capture_engine(
        _ExplodingConfig(),
        None,
        cudagraph_mode="NONE",
        cudagraph_capture_sizes=[],
        dp_rank=None,
    )

    assert engine == {"capture_error": "boom"}


def test_benchmark_output_includes_engine_and_observed_warmup(tmp_path):
    output_path = tmp_path / "benchmark.json"
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path))
    stub._bench_expected_points = 0
    stub._bench_results = []
    stub._bench_skipped_points = []
    stub._bench_missing_phases = []
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)
    stub._bench_engine = {"versions": {"vllm": "0.28.0"}, "resolved": None}
    stub._bench_begin_warmup("global", {"prompt_lengths": [256], "max_tokens": 5})
    stub._bench_observe_warmup(scheduler_module.ScheduledRequestMetrics(num_prefill_requests=1, sum_prefill_tokens=256))
    stub._bench_forward_index += 1
    stub._bench_finish_warmup()

    VllmBenchScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["schema_version"] == 2
    assert output["engine"] == {"versions": {"vllm": "0.28.0"}, "resolved": None}
    warmup = output["warmup_evidence"]
    assert warmup["status"] == "recorded"
    assert len(warmup["records"]) == 1
    record = warmup["records"][0]
    assert record["observed_forward_count"] == 1
    assert record["first_scheduled_requests"]["sum_prefill_tokens"] == 256
    assert record["last_scheduled_requests"]["num_decode_requests"] == 0
    assert record["forward_index_start"] == 0
    assert record["forward_index_end"] == 1
    assert record["validation"]["status"] == "not_performed"


def test_benchmark_output_omits_engine_block_when_not_captured(tmp_path):
    output_path = tmp_path / "benchmark.json"
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path))
    stub._bench_expected_points = 0
    stub._bench_results = []
    stub._bench_skipped_points = []
    stub._bench_missing_phases = []
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)

    VllmBenchScheduler._bench_write_results(stub)

    assert "engine" not in json.loads(output_path.read_text())


def test_bench_init_wires_engine_capture_into_written_results(tmp_path, monkeypatch):
    """Drives the real ``_bench_init`` (not ``_bench_capture_engine`` called
    directly) end to end into a real ``_bench_write_results``. The other
    engine-provenance tests all call ``_bench_capture_engine`` directly or
    hand-set ``stub._bench_engine``, so none of them would notice if the
    ``_bench_init`` call site were ever deleted; this one would."""
    monkeypatch.setenv("DYN_BENCH_CONTENT_SEED", "accepted-campaign-seed")
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._fpm_dp_rank = 7
    stub.max_num_running_reqs = 8
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False, num_gpu_blocks=64)
    stub.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    output_path = tmp_path / "out.json"
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            data_parallel_master_ip="127.0.0.1",
        ),
        additional_config={"benchmark": {"mode": "agg", "output_path": str(output_path)}},
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
            max_cudagraph_capture_size=0,
        ),
        speculative_config=None,
    )

    VllmBenchScheduler._bench_init(stub, vllm_config)

    assert isinstance(stub._bench_engine, dict)
    assert stub._bench_engine["graph"] == {
        "cudagraph_mode": "NONE",
        "cudagraph_capture_sizes": [],
        "resolution": "pre_resolution",
    }
    # The I2 regression this test exists for: the rank in the capture must
    # equal the same self._fpm_dp_rank the rest of the artifact uses, not a
    # field vLLM may have zeroed on parallel_config.
    assert stub._bench_engine["parallel"]["data_parallel_rank"] == 7
    assert set(stub._bench_engine["versions"]) == {
        "vllm",
        "vllm_build_commit",
        "python",
    }

    stub.max_num_scheduled_tokens = 40
    stub.max_model_len = 128
    stub.block_size = 8

    VllmBenchScheduler._bench_write_results(stub)

    # _bench_init suffixes output_path with "_dp<rank>" for dp_rank > 0, so
    # the actual artifact is not at the original tmp_path / "out.json".
    with open(stub._bench_config.output_path) as f:
        output = json.load(f)
    assert output["engine"]["parallel"]["data_parallel_rank"] == 7
    assert output["engine"]["parallel"]["data_parallel_rank"] == output["dp"]["rank"]
    assert output["measurement_protocol"]["content_seed"] == "accepted-campaign-seed"
    monkeypatch.setenv("DYN_BENCH_CONTENT_SEED", "changed-after-startup")
    assert stub._bench_measurement_protocol()["content_seed"] == "accepted-campaign-seed"


# ---------------------------------------------------------------------------
# Synchronizer port vs. the kernel's ephemeral port range
# ---------------------------------------------------------------------------


def _capture_scheduler_warnings(monkeypatch) -> list:
    """Collect logger.warning calls without depending on logging config."""
    warnings: list = []
    monkeypatch.setattr(
        types_module.logger,
        "warning",
        lambda message, *args, **kwargs: warnings.append(str(message)),
    )
    return warnings


def test_sync_port_warning_fires_once_when_the_port_is_ephemeral(tmp_path, monkeypatch):
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("32768\t60999\n")
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = types_module._warn_if_sync_port_ephemeral(32760 + 16, path=str(range_file))

    assert message is not None
    assert "32776" in message
    assert "32768" in message and "60999" in message
    assert "DYN_FORWARDPASS_METRIC_PORT" in message
    assert warnings == [message]


def test_sync_port_warning_silent_below_the_range(tmp_path, monkeypatch):
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("32768 60999\n")
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = types_module._warn_if_sync_port_ephemeral(types_module.DEFAULT_FPM_PORT + 16, path=str(range_file))

    assert message is None
    assert warnings == []


def test_sync_port_warning_silent_without_the_proc_file(tmp_path, monkeypatch):
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = types_module._warn_if_sync_port_ephemeral(40016, path=str(tmp_path / "absent"))

    assert message is None
    assert warnings == []


def test_sync_port_warning_silent_on_garbage_proc_content(tmp_path, monkeypatch):
    """A readable but unparseable file (corrupt mount, wrong file) must not
    raise and must not warn -- same "cannot check" treatment as a missing
    file."""
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("not-a-port\tnumber\n")
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = types_module._warn_if_sync_port_ephemeral(40016, path=str(range_file))

    assert message is None
    assert warnings == []


@pytest.mark.parametrize(("port", "warns"), [(32767, False), (32768, True), (60999, True), (61000, False)])
def test_sync_port_warning_covers_exactly_the_ephemeral_range(tmp_path, monkeypatch, port, warns):
    """Only the synchronizer port itself is checked, with both ends of the kernel range inside it."""
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("32768\t60999\n")
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = types_module._warn_if_sync_port_ephemeral(port, path=str(range_file))

    assert (message is not None) is warns
    assert warnings == ([message] if warns else [])


def test_sync_port_warning_survives_a_non_int_port(tmp_path, monkeypatch):
    """A malformed port must not propagate past this function. Uses a
    real, parseable range file so the failure is reached inside the
    port-arithmetic try (not short-circuited earlier by
    _ephemeral_port_range returning None for a missing/garbage file) --
    caught, debug-logged, and treated as "cannot evaluate": silent, not a
    raise."""
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("32768\t60999\n")
    warnings = _capture_scheduler_warnings(monkeypatch)

    message = types_module._warn_if_sync_port_ephemeral("not-an-int", path=str(range_file))

    assert message is None
    assert warnings == []


def test_bench_init_checks_the_synchronizer_port_on_rank_zero_only(tmp_path, monkeypatch):
    """Rank 0 binds ``DYN_FORWARDPASS_METRIC_PORT + dp_size``; the other ranks connect and check nothing."""
    monkeypatch.setenv(scheduler_module.ENV_FPM_PORT, "21000")
    monkeypatch.delenv(scheduler_module.ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    checked = []
    monkeypatch.setattr(scheduler_module, "_warn_if_sync_port_ephemeral", checked.append)
    synchronizer = MagicMock()
    synchronizer.return_value.run_id = None
    monkeypatch.setattr(scheduler_module, "_BenchmarkSynchronizer", synchronizer)

    for rank in (0, 1):
        stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
        stub._fpm_dp_rank = rank
        stub.max_num_running_reqs = 8
        stub._bench_hash_block_size = 16
        stub.cache_config = SimpleNamespace(enable_prefix_caching=False, num_gpu_blocks=64)
        stub.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size=2, data_parallel_master_ip="127.0.0.1"),
            additional_config={"benchmark": {"mode": "prefill", "output_path": str(tmp_path / "out.json")}},
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.NONE,
                cudagraph_capture_sizes=[],
                max_cudagraph_capture_size=0,
            ),
            speculative_config=None,
        )
        VllmBenchScheduler._bench_init(stub, vllm_config)
        assert synchronizer.call_args.kwargs["port"] == 21002
        assert synchronizer.call_args.kwargs["dp_rank"] == rank

    assert checked == [21002]


def test_ephemeral_port_range_reads_the_kernel_pair(tmp_path):
    range_file = tmp_path / "ip_local_port_range"
    range_file.write_text("32768\t60999\n")

    assert types_module._ephemeral_port_range(str(range_file)) == (
        32768,
        60999,
    )
    assert types_module._ephemeral_port_range(str(tmp_path / "absent")) is None


# ---------------------------------------------------------------------------
# Benchmark measurement protocol and reproducible subset content
# ---------------------------------------------------------------------------


def _measurement_injection_stub(seq: int, dp_rank: int = 0):
    stub = _vocab_stub(4096, dp_rank=dp_rank)
    stub._bench_seq = seq
    stub._bench_grid_digest = f"grid-{seq}"
    stub._bench_block_hasher = None
    stub._bench_active_req_ids = set()
    stub._bench_config = BenchmarkConfig()
    stub.requests = {}
    stub.running = []
    stub.finished_req_ids = set()
    stub.connector = None
    stub.ec_connector = None
    stub.add_request = MagicMock()
    stub.kv_cache_manager = MagicMock()
    stub.kv_cache_manager.num_kv_cache_groups = 1
    stub.kv_cache_manager.use_eagle = False
    stub.kv_cache_manager.take_new_block_ids.return_value = None
    stub.kv_cache_manager.allocate_slots.return_value.get_block_ids.return_value = ([0, 1],)
    return stub


def _inject_measurement_prompts(stub, phase):
    if phase == "prefill":
        stub._bench_inject_prefill(prompt_lens=[32, 31], max_tokens=1)
        return [args.args[0].prompt_token_ids for args in stub.add_request.call_args_list]
    output = stub._bench_inject_fake_decode(context_lengths=[16, 17])
    return [request.prompt_token_ids for request in output.scheduled_new_reqs]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_measured_prompt_content_is_independent_of_grid_and_request_history(phase):
    full_grid = _measurement_injection_stub(seq=500)
    subset = _measurement_injection_stub(seq=1)
    full_grid._bench_current_point = BenchmarkPoint(phase, benchmark_id=100)
    subset._bench_current_point = BenchmarkPoint(phase, benchmark_id=1)

    actual_full = _inject_measurement_prompts(full_grid, phase)
    actual_subset = _inject_measurement_prompts(subset, phase)

    # This checks real Request/NewRequestData content, not a proposed seed.
    assert actual_full == actual_subset
    assert full_grid._bench_prompt_evidence == subset._bench_prompt_evidence
    assert actual_full[0] != actual_full[1]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_measured_prompt_content_changes_with_rank_or_explicit_seed(phase):
    original = _measurement_injection_stub(seq=0)
    other_rank = _measurement_injection_stub(seq=0, dp_rank=1)
    other_seed = _measurement_injection_stub(seq=0)
    other_seed._bench_content_seed = "campaign-second-draw"

    actual = _inject_measurement_prompts(original, phase)
    assert actual != _inject_measurement_prompts(other_rank, phase)
    assert actual != _inject_measurement_prompts(other_seed, phase)


def test_real_kv_chain_content_does_not_depend_on_grid_selection():
    full_grid = _kvwarm_text_stub()
    subset = _kvwarm_text_stub()
    full_grid._bench_grid_digest = "full-grid"
    subset._bench_grid_digest = "subset"

    assert full_grid._kvwarm_chain_token_ids(1, 20) == subset._kvwarm_chain_token_ids(1, 20)
    prefix = subset._kvwarm_chain_token_ids(1, 7)
    assert prefix == full_grid._kvwarm_chain_token_ids(1, 20)[:7]
    subset._fpm_dp_rank = 1
    subset._kvwarm_token_cache = None
    assert full_grid._kvwarm_chain_token_ids(1, 20) != subset._kvwarm_chain_token_ids(1, 20)


def test_real_seed_measured_tail_is_independent_of_request_history(monkeypatch):
    point = BenchmarkPoint("prefill", total_prefill_tokens=25, total_kv_read_tokens=40, batch_size=3)
    measured = []
    for seq in (0, 500):
        stub, calls = _realseed_prefill_stub(point, monkeypatch, seq=seq)
        del stub._bench_synthetic_token_ids
        stub._bench_vocab_size = 4096
        stub._fpm_dp_rank = 0
        stub._bench_step_prefill()  # stage
        stub._bench_step_prefill()  # same-shape warmup
        stub._bench_step_prefill()  # measurement
        measured.append(calls[-1]["prompt_token_ids_list"])
    assert measured[0] == measured[1]


@pytest.fixture
def realseed_prefix_cache(monkeypatch):
    """Real vLLM request hashes/cache metadata; no model or KV tensors."""
    # Not a module-level import: tests/report_pytest_markers.py collects this file
    # with vLLM stubbed, and a stub for this module would satisfy the vLLM probe
    # in test_vllm_dcp_kv_events.py.
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", sha256("test-root"), raising=False)

    def build(point, *, drop=0, seq=0, block_size=32, hash_lookahead=0):
        if (
            hash_lookahead
            and "num_hash_lookahead_tokens" not in inspect.signature(kv_cache_utils.get_request_block_hasher).parameters
        ):
            pytest.skip("lookahead block hashing requires vLLM 0.33+")
        hash_kwargs = {"num_hash_lookahead_tokens": hash_lookahead} if hash_lookahead else {}
        stub, _ = _realseed_prefill_stub(point, monkeypatch, seq=seq, drop=drop)
        del stub._bench_inject_prefill
        del stub._bench_synthetic_token_ids
        stub.block_size = block_size
        stub._bench_hash_block_size = block_size
        stub._bench_vocab_size = 4096
        stub._bench_content_seed = "0"
        stub._fpm_dp_rank = 0
        stub.num_hash_lookahead_tokens = hash_lookahead
        stub._bench_block_hasher = kv_cache_utils.get_request_block_hasher(block_size, sha256, **hash_kwargs)
        kv_mgr_kwargs = dict(hash_kwargs)
        # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU) accept use_eagle; vLLM 0.35
        # removed EAGLE block dropping (vllm-project/vllm#66234).
        if "use_eagle" in inspect.signature(KVCacheManager.__init__).parameters:
            kv_mgr_kwargs["use_eagle"] = bool(drop)
        elif drop:
            pytest.skip("EAGLE block dropping removed in vLLM 0.35+")
        stub.kv_cache_manager = KVCacheManager(
            KVCacheConfig(
                num_blocks=2048,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    _make_full_attention_group(
                        ["layer"],
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.bfloat16,
                    )
                ],
            ),
            max_model_len=4096,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
            **kv_mgr_kwargs,
        )
        stub.add_request = lambda req: stub.requests.__setitem__(req.request_id, req)
        stub._bench_results = []
        stub._bench_iteration_groups = []
        stub._bench_grid_digest = "test-grid"
        stub._bench_synchronizer = None
        stub._bench_dp_size = 1
        stub._bench_soft_timeout_elapsed = lambda: False
        return stub

    return build


def _complete_realseed_cache_shot(stub):
    """Complete only CPU cache bookkeeping and save a synthetic FPM shape."""
    manager = stub.kv_cache_manager
    requests = list(stub.requests.values())
    hits = []
    for req in requests:
        blocks, num_cached, _ = manager.get_computed_blocks(req)
        hits.append(num_cached)
        assert (
            manager.allocate_slots(
                req,
                req.num_tokens - num_cached,
                num_new_computed_tokens=num_cached,
                new_computed_blocks=blocks,
            )
            is not None
        )
    for req in requests:
        manager.free(req)
    manager.new_step_starts()
    stub.requests.clear()
    stub._bench_active_req_ids.clear()
    point = stub._bench_current_point
    if point is not None:
        stub._bench_current_fpms = [
            {
                "counter_id": point.benchmark_id,
                "dp_rank": 0,
                "wall_time": 0.01,
                "scheduled_requests": {
                    "num_prefill_requests": len(requests),
                    "sum_prefill_tokens": sum(req.num_tokens for req in requests) - sum(hits),
                    "sum_prefill_kv_tokens": sum(hits),
                },
            }
        ]
        stub._bench_save_current_point()
    return requests, hits


@pytest.mark.parametrize("num_spec_tokens", [0, 1, 3])
@pytest.mark.parametrize(
    "rows",
    [
        [[1, 16]],
        [[1, 16], [2, 0]],
        [[1, 0]],
        [[2, 16]],
    ],
)
def test_prefill_grid_excludes_cached_single_token_speculative_admissions(num_spec_tokens, rows):
    grid = _prefill_grid_stub(block_size=16, num_gpu_blocks=2048)
    grid.num_spec_tokens = num_spec_tokens
    grid.num_hash_lookahead_tokens = 0
    grid.kv_cache_manager.use_eagle = False
    padded = num_spec_tokens > 0 and any(new == 1 and kv > 0 for new, kv in rows)

    assert grid._bench_prefill_point_feasible(
        sum(new for new, _ in rows),
        len(rows),
        sum(kv for _, kv in rows),
        rows=rows,
    ) == (not padded)
    assert grid._bench_seed_prompt_len(16) == 16
    assert grid._bench_seed_prompt_len(0) == 0


@pytest.mark.parametrize(
    ("drop", "hash_lookahead", "new_tokens", "kv_read_tokens"),
    [(16, 0, 1, 16), (16, 0, 16, 64), (0, 1, 1, 16), (0, 3, 3, 64)],
)
def test_prefill_grid_rejects_eagle_points_without_a_measurable_tail(drop, hash_lookahead, new_tokens, kv_read_tokens):
    grid = _prefill_grid_stub(block_size=16, num_gpu_blocks=2048)
    grid.max_model_len = 4096
    grid.kv_cache_manager.use_eagle = bool(drop)
    grid.num_hash_lookahead_tokens = hash_lookahead
    _install_test_capacity_preflight(grid, _benchmark_capacity(max_model_len=4096))
    assert not grid._bench_prefill_point_feasible(new_tokens, 1, kv_read_tokens)


@pytest.mark.parametrize(
    ("drop", "hash_lookahead", "new_tokens", "kv_read_tokens"),
    [
        (0, 0, 1, 16),
        (0, 0, 16, 64),
        (16, 0, 17, 16),
        (16, 0, 32, 1024),
        (0, 1, 2, 16),
        (0, 1, 16, 64),
        (0, 3, 4, 64),
        (0, 3, 32, 1024),
    ],
)
def test_prefill_seed_preserves_exact_kv_reads_at_eagle_block_boundary(
    realseed_prefix_cache, kv_read_tokens, drop, hash_lookahead, new_tokens
):
    grid = _prefill_grid_stub(block_size=16, num_gpu_blocks=2048)
    grid.max_model_len = 4096
    grid.kv_cache_manager.use_eagle = bool(drop)
    grid.num_hash_lookahead_tokens = hash_lookahead
    _install_test_capacity_preflight(grid, _benchmark_capacity(max_model_len=4096))
    assert grid._bench_prefill_point_feasible(new_tokens, 1, kv_read_tokens)

    point = BenchmarkPoint(
        "prefill",
        total_prefill_tokens=new_tokens,
        total_kv_read_tokens=kv_read_tokens,
        batch_size=1,
    )
    scheduler = realseed_prefix_cache(point, drop=drop, block_size=16, hash_lookahead=hash_lookahead)
    del scheduler._bench_eagle_cache_drop_tokens
    scheduler._bench_realseed_stage_point(point, [kv_read_tokens], [new_tokens])
    seeded, _ = _complete_realseed_cache_shot(scheduler)
    seed_len = kv_read_tokens + drop + hash_lookahead
    assert [request.num_tokens for request in seeded] == [seed_len]

    shots = []
    for _ in ("warm", "measure"):
        assert scheduler._bench_realseed_pending_step()
        requests, hits = _complete_realseed_cache_shot(scheduler)
        assert hits == [kv_read_tokens]
        assert requests[0].num_tokens - hits[0] == new_tokens
        assert requests[0].prompt_token_ids[:seed_len] == seeded[0].prompt_token_ids
        shots.append(requests[0].prompt_token_ids)

    if hash_lookahead:
        assert shots[0][seed_len:] != shots[1][seed_len:]

    assert scheduler._bench_skipped_points == []
    assert len(scheduler._bench_results) == 1


@pytest.mark.parametrize("hash_lookahead", [0, 1, 3])
def test_fake_prefix_lookahead_preserves_mixed_zero_and_cached_rows(monkeypatch, realseed_prefix_cache, hash_lookahead):
    point = BenchmarkPoint(
        "prefill",
        batch_size=2,
        total_prefill_tokens=48,
        total_kv_read_tokens=32,
        rows=[[16, 0], [32, 32]],
    )
    scheduler = realseed_prefix_cache(point, block_size=16, hash_lookahead=hash_lookahead)
    del scheduler._bench_cache_fake_prefixes
    monkeypatch.setenv("DYN_BENCH_PREFILL_REAL_SEED", "off")
    scheduler._bench_step_prefill()
    requests, hits = _complete_realseed_cache_shot(scheduler)
    assert hits == [0, 32]
    assert [request.num_tokens - hit for request, hit in zip(requests, hits, strict=False)] == [
        16,
        32,
    ]
    assert scheduler._bench_skipped_points == []
    assert len(scheduler._bench_results) == 1


@pytest.mark.parametrize("content", ["random", "zeros", "sharegpt"])
@pytest.mark.parametrize("drop", [0, 32])
def test_real_seed_aligned_zero_kv_repeats_keep_content_and_miss_cache(
    monkeypatch, realseed_prefix_cache, content, drop
):
    """Block alignment can collapse several native points to the same KV=0 row."""
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", content)
    point = BenchmarkPoint("prefill", total_prefill_tokens=8192, total_kv_read_tokens=0, batch_size=4)
    stub = realseed_prefix_cache(point, drop=drop)
    if content == "zeros":
        stub._bench_vocab_size = 1
    elif content == "sharegpt":
        stub._bench_prefill_pool = [7] * 4096
    measured = []
    evidence = []
    salts = []
    for benchmark_id in (11, 12, 13):
        stub._bench_realseed_stage_point(replace(point, benchmark_id=benchmark_id), [0] * 4, [2048] * 4)
        assert stub._bench_realseed_staged is False
        assert stub._bench_realseed_pending_step()  # untimed shape warmup
        warm, warm_hits = _complete_realseed_cache_shot(stub)
        assert warm_hits == [0] * 4
        assert stub._bench_realseed_pending_step()  # measured injection
        assert stub._bench_realseed_ready is None
        assert stub._bench_current_point is not None
        evidence.append(stub._bench_prompt_evidence)
        requests, hits = _complete_realseed_cache_shot(stub)
        assert hits == [0] * 4
        measured.append([req.prompt_token_ids for req in requests])
        salts.extend(req.cache_salt for req in warm + requests)
    assert stub._bench_skipped_points == []
    assert [result.point.benchmark_id for result in stub._bench_results] == [11, 12, 13]
    assert measured[0] == measured[1] == measured[2]
    if content != "random":
        expected = 0 if content == "zeros" else 7
        assert all(set(prompt) == {expected} for prompt in measured[0])
    assert evidence[0] == evidence[1] == evidence[2]
    assert len(set(salts)) == 24  # warm and measured requests are all isolated


@pytest.mark.parametrize("content", ["random", "zeros", "sharegpt"])
@pytest.mark.parametrize(("drop", "hash_lookahead"), [(0, 0), (32, 0), (0, 1), (0, 3)])
def test_real_seed_mixed_slots_isolate_zero_kv_and_reuse_seeded_prefix(
    monkeypatch, realseed_prefix_cache, content, drop, hash_lookahead
):
    monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", content)
    new_tokens = [128, 32 + drop]
    point = BenchmarkPoint(
        "prefill",
        total_prefill_tokens=sum(new_tokens),
        total_kv_read_tokens=64,
        batch_size=2,
        rows=[[new_tokens[0], 0], [new_tokens[1], 64]],
    )
    stub = realseed_prefix_cache(point, drop=drop, hash_lookahead=hash_lookahead)
    if content == "zeros":
        stub._bench_vocab_size = 1
    elif content == "sharegpt":
        stub._bench_prefill_pool = [7] * 4096
    prompts = []
    zero_salts = []
    for benchmark_id in (1, 2, 3):
        stub._bench_realseed_stage_point(replace(point, benchmark_id=benchmark_id), [0, 64], new_tokens)
        if benchmark_id == 1:
            seeded, _ = _complete_realseed_cache_shot(stub)
            assert len(seeded) == 1  # zero-KV slot never seeds an empty prompt
        else:
            assert not stub.requests  # reuse the existing real prefix
        chain = stub._bench_rsc[2]
        for stage in ("warm", "measure"):
            assert stub._bench_realseed_pending_step()
            requests, hits = _complete_realseed_cache_shot(stub)
            assert hits == [0, 64]
            assert requests[1].cache_salt == chain["salts"][1]
            assert requests[0].cache_salt != chain["salts"][0]
            zero_salts.append(requests[0].cache_salt)
            if stage == "measure":
                prompts.append([req.prompt_token_ids for req in requests])
    assert stub._bench_skipped_points == []
    assert [result.point.benchmark_id for result in stub._bench_results] == [1, 2, 3]
    assert prompts[0] == prompts[1] == prompts[2]
    if content != "random":
        expected = 0 if content == "zeros" else 7
        assert all(set(prompt) == {expected} for prompt in prompts[0])
    assert len(set(zero_salts)) == 6


def test_real_seed_mixed_slots_restage_evicted_positive_prefix(realseed_prefix_cache):
    point = BenchmarkPoint(
        "prefill",
        benchmark_id=1,
        total_prefill_tokens=160,
        total_kv_read_tokens=64,
        batch_size=2,
        rows=[[128, 0], [32, 64]],
    )
    stub = realseed_prefix_cache(point)
    stub._bench_realseed_stage_point(point, [0, 64], [128, 32])
    _complete_realseed_cache_shot(stub)  # seed the positive-KV slot
    assert stub._bench_realseed_pending_step()
    warm, _ = _complete_realseed_cache_shot(stub)
    assert stub.kv_cache_manager.reset_prefix_cache()

    assert stub._bench_realseed_pending_step()  # miss: re-stage once
    assert stub._bench_realseed_retried is True
    assert stub._bench_results == []
    assert stub._bench_skipped_points == []
    seeded, _ = _complete_realseed_cache_shot(stub)
    assert len(seeded) == 1
    assert stub._bench_realseed_pending_step()
    retried_warm, warm_hits = _complete_realseed_cache_shot(stub)
    assert warm_hits == [0, 64]
    assert [req.prompt_token_ids for req in warm] == [req.prompt_token_ids for req in retried_warm]
    assert warm[0].cache_salt != retried_warm[0].cache_salt
    assert stub._bench_realseed_pending_step()
    _, hits = _complete_realseed_cache_shot(stub)
    assert hits == [0, 64]
    assert stub._bench_realseed_retried is False
    assert stub._bench_skipped_points == []
    assert [result.point.benchmark_id for result in stub._bench_results] == [1]


def test_benchmark_engine_versions_preserves_unavailable_metadata(monkeypatch):
    class UnavailableMetadata:
        def __getattr__(self, name):
            raise RuntimeError("metadata unavailable")

    monkeypatch.setattr(types_module, "vllm", UnavailableMetadata())
    monkeypatch.setattr(types_module, "vllm_envs", UnavailableMetadata())
    actual = types_module._bench_engine_versions()
    assert actual["vllm"] is None
    assert actual["vllm_build_commit"] is None
    assert "dynamo" not in actual
    assert isinstance(actual["python"], str)


def test_real_seed_eager_warmup_does_not_reuse_measured_tail(monkeypatch):
    point = BenchmarkPoint("prefill", total_prefill_tokens=25, total_kv_read_tokens=40, batch_size=3)
    measured = []
    for reasons in ([], [EAGER_WARMUP_REASON]):
        stub, calls = _realseed_prefill_stub(replace(point, sample_reasons=reasons), monkeypatch)
        del stub._bench_synthetic_token_ids
        stub._bench_vocab_size = 4096
        stub._fpm_dp_rank = 0
        stub._bench_step_prefill()
        stub._bench_step_prefill()
        stub._bench_step_prefill()
        measured.append(calls[-1]["prompt_token_ids_list"])
    for normal, warmup, kv in zip(*measured, [16, 16, 8], strict=True):
        assert normal[:kv] == warmup[:kv]
        assert normal[kv:] != warmup[kv:]


@pytest.mark.parametrize(
    "walls,expected,method,indices",
    [
        ([0.01], 1, "single_step", [0]),
        ([0.1, 0.03], 2, "last_step", [1]),
        ([0.1, 0.03, 0.5, 0.02], 4, "adjacent_upper_median", [1, 2, 3]),
    ],
)
def test_measurement_evidence_preserves_raw_steps_and_stalls(walls, expected, method, indices):
    point = BenchmarkPoint("decode", benchmark_id=7, total_kv_read_tokens=48, batch_size=3)
    fpms = [
        {
            "wall_time": wall,
            "benchmark_sample": {
                "sample_index": index,
                "forward_index": 10 + index,
                "timing": {
                    "basis": "inter_output" if index else "schedule_to_output",
                    "start_monotonic": 100.0 + index,
                    "end_monotonic": 100.0 + index + wall,
                },
                "cudagraph": {
                    "status": "observed",
                    "runtime_mode": f"mode-{index}",
                    "num_unpadded_tokens": 3,
                    "num_padded_tokens": 4,
                    "num_paddings": 1,
                },
            },
            "scheduled_requests": {
                "num_decode_requests": 3,
                "sum_decode_kv_tokens": 48,
            },
        }
        for index, wall in enumerate(walls)
    ]
    stub = _benchmark_save_stub(point, fpms)
    stub._bench_grid_digest = "captured-grid"
    stub._bench_expected_fpms = expected
    stub._bench_record_prompt_evidence([[3, 4], [5, 6], [7, 8]])
    stub._bench_save_current_point()

    retained = stub._bench_results[0].fpms[0]
    evidence = retained["benchmark_measurement"]
    assert [sample["wall_time"] for sample in evidence["raw_fpms"]] == walls
    assert evidence["estimate"] == {"method": method, "raw_sample_indices": indices}
    assert evidence["expected_internal_samples"] == expected
    assert evidence["preparation"]["grid_digest"] == "captured-grid"
    assert all("benchmark_measurement" not in sample for sample in evidence["raw_fpms"])
    assert "benchmark_sample" not in retained
    # The steady-step marker belongs to the retained estimate, not to raw samples.
    assert retained.get("kvwarm_steady_sample", False) is (method != "single_step")
    assert all("kvwarm_steady_sample" not in sample for sample in evidence["raw_fpms"])
    assert [sample["benchmark_sample"]["sample_index"] for sample in evidence["raw_fpms"]] == list(range(len(walls)))
    assert [sample["benchmark_sample"]["cudagraph"]["runtime_mode"] for sample in evidence["raw_fpms"]] == [
        f"mode-{index}" for index in range(len(walls))
    ]
    # Serialization must not recurse when the estimate was a raw sample.
    assert json.loads(json.dumps(stub._bench_iteration_groups))[0]["complete"]
    if expected == 4:
        assert retained["wall_time"] == 0.03
        assert 0.5 in [sample["wall_time"] for sample in evidence["raw_fpms"]]
    # The raw snapshot must not alias later mutations of the retained sample.
    retained["scheduled_requests"]["sum_decode_kv_tokens"] = 999
    assert evidence["raw_fpms"][0]["scheduled_requests"]["sum_decode_kv_tokens"] == 48


def test_prompt_evidence_does_not_claim_observed_decode_continuations():
    stub = _measurement_injection_stub(seq=0)
    output = stub._bench_inject_fake_decode(context_lengths=[16, 17])
    # vLLM's async CPU placeholders are not actual consumed GPU token IDs.
    for request in stub.requests.values():
        request._all_token_ids.append(-1)
    protocol = stub._bench_measurement_protocol()
    assert protocol["input_evidence_scope"] == "injected_prompt_token_ids"
    assert "sampled_continuation_token_ids" in protocol["unobserved"]
    assert "kv_cache_tensors" in protocol["unobserved"]
    assert stub._bench_prompt_evidence["status"] == "recorded"
    assert [row["num_tokens"] for row in stub._bench_prompt_evidence["requests"]] == [
        17,
        18,
    ]
    assert [len(row.prompt_token_ids) for row in output.scheduled_new_reqs] == [17, 18]


@pytest.mark.parametrize("different", ["seed", "content", "pool_tag", "hash_lookahead"])
def test_grid_invariants_include_measurement_content_policy(different, monkeypatch):
    first = _digest_stub(max_num_running_reqs=8)
    first._bench_vocab_size = 4096
    original = first._bench_grid_invariants_digest()
    if different == "seed":
        first._bench_content_seed = "second-content-draw"
    elif different == "content":
        monkeypatch.setenv("DYN_BENCH_PREFILL_CONTENT", "sharegpt")
    elif different == "hash_lookahead":
        first.num_hash_lookahead_tokens = 3
    else:
        monkeypatch.setenv("DYN_BENCH_POOL_TAG", "different-pool")
    assert first._bench_grid_invariants_digest() != original


def test_benchmark_content_key_ignores_grid_annotations_but_keeps_shape():
    point = BenchmarkPoint("prefill", benchmark_id=9, total_prefill_tokens=32, batch_size=2)
    subset = replace(point, benchmark_id=1, sample_reasons=["explicit"])
    key = scheduler_module.benchmark_content_point_key
    assert key(dataclasses.asdict(point)) == key(dataclasses.asdict(subset))
    assert key(dataclasses.asdict(point)) != key(dataclasses.asdict(replace(point, batch_size=4)))
    assert key(dataclasses.asdict(point)) != key(dataclasses.asdict(replace(point, rows=[[1, 0], [31, 0]])))


def test_fake_prefix_content_is_stable_and_matches_measured_request():
    point = BenchmarkPoint("prefill", total_prefill_tokens=25, total_kv_read_tokens=40, batch_size=3)
    prompts = []
    cache_salts = []
    for seq in (0, 500):
        stub = _measurement_injection_stub(seq)
        stub._bench_grid = deque([point])
        stub._bench_drain_pending = False
        stub._bench_current_point = None
        stub._bench_current_fpms = []
        stub._bench_hash_block_size = 8
        stub._bench_skipped_points = []
        stub._schedule_times = deque()
        stub._bench_cached_kv_read_tokens = MagicMock(side_effect=[16, 16, 8])
        stub._bench_step_prefill()
        seeds = [args.args[0] for args in stub.kv_cache_manager.allocate_slots.call_args_list]
        measured = [args.args[0] for args in stub.add_request.call_args_list]
        assert len(seeds) == len(measured) == 3
        for seed, request, kv in zip(seeds, measured, [16, 16, 8], strict=True):
            assert seed.prompt_token_ids == request.prompt_token_ids[:kv]
            assert seed.cache_salt == request.cache_salt
        prompts.append([request.prompt_token_ids for request in measured])
        cache_salts.append([request.cache_salt for request in measured])
    assert prompts[0] == prompts[1]
    assert cache_salts[0] != cache_salts[1], "allocation identities stay independent"


def _record_benchmark_content_salts(stub) -> list[str]:
    """Wrap the stub's real synthetic-prompt generator so every content salt
    it receives is recorded, in call order."""
    salts: list[str] = []
    generate = stub._bench_synthetic_token_ids

    def recording(salt, length):
        salts.append(salt)
        return generate(salt, length)

    stub._bench_synthetic_token_ids = recording
    return salts


def _inject_benchmark_batch(stub, phase, lengths) -> None:
    if phase == "prefill":
        stub._bench_inject_prefill(prompt_lens=lengths, max_tokens=1)
    else:
        stub._bench_inject_fake_decode(context_lengths=lengths)


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_benchmark_seed_digest_keeps_slot_salts_fixed_length(phase):
    """Each slot's content salt carries one fixed-length digest of the batch
    shape. Embedding the shape itself made every salt O(B) long, so seeding a
    batch of B requests did O(B^2) work."""
    salts_by_batch = {}
    for batch in (4, 512):
        lengths = [1] * batch
        stub = _measurement_injection_stub(seq=0)
        salts = _record_benchmark_content_salts(stub)

        _inject_benchmark_batch(stub, phase, lengths)

        shape = json.dumps(lengths, separators=(",", ":"))
        digest = hashlib.sha256(shape.encode()).hexdigest()
        assert salts == [f"{phase}:{digest}:slot{index}" for index in range(batch)]
        salts_by_batch[batch] = salts
    # The same slot in a batch 128 times larger has a salt of the same length.
    assert len(salts_by_batch[512][3]) == len(salts_by_batch[4][3])


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_benchmark_seed_digest_is_deterministic_per_shape_and_slot(phase):
    def salts_for(lengths, seq):
        stub = _measurement_injection_stub(seq=seq)
        salts = _record_benchmark_content_salts(stub)
        _inject_benchmark_batch(stub, phase, lengths)
        return salts

    first = salts_for([32, 31, 30], seq=0)

    # The same shape after an unrelated request history: identical salts.
    assert salts_for([32, 31, 30], seq=500) == first
    # Every slot of a batch has its own salt.
    assert len(set(first)) == 3
    # A different shape changes every slot's salt, even where a length matches.
    other = salts_for([30, 31, 32], seq=0)
    assert all(mine != theirs for mine, theirs in zip(first, other, strict=True))


def test_benchmark_seed_digest_leaves_explicit_prefill_salts_alone():
    """Only the fallback salt carries the digest: explicit content salts (the
    fake-prefix pairing) and cache salts reach the generator unchanged."""
    stub = _measurement_injection_stub(seq=0)
    salts = _record_benchmark_content_salts(stub)

    stub._bench_inject_prefill(
        prompt_lens=[8, 8],
        max_tokens=1,
        cache_salts=["cache-0", "cache-1"],
        content_salts=["content-0", "content-1"],
    )
    stub._bench_inject_prefill(prompt_lens=[8, 8], max_tokens=1, cache_salts=["cache-2", "cache-3"])

    assert salts == ["content-0", "content-1", "cache-2", "cache-3"]


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_benchmark_seed_digest_hashes_the_shape_once_per_batch(phase, monkeypatch):
    """The batch shape is digested once per batch, not once per slot. The salts
    come out the same either way, so count the SHA-256 calls over the shape."""
    lengths = [1] * 64
    shape_bytes = json.dumps(lengths, separators=(",", ":")).encode()
    real_sha256 = hashlib.sha256
    shape_hashes = []

    def counting_sha256(data=b"", *args, **kwargs):
        if data == shape_bytes:
            shape_hashes.append(1)
        return real_sha256(data, *args, **kwargs)

    monkeypatch.setattr(hashlib, "sha256", counting_sha256)
    _inject_benchmark_batch(_measurement_injection_stub(seq=0), phase, lengths)

    assert len(shape_hashes) == 1, "the shape is digested once per batch"


# ---------------------------------------------------------------------------
# What this producer changes in Dynamo's rank artifact and benchmark config
# ---------------------------------------------------------------------------


def _written_rank_artifact(tmp_path, **config):
    output_path = tmp_path / "benchmark.json"
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path), **config)
    stub._bench_expected_points = 0
    stub._bench_results = []
    stub._bench_skipped_points = []
    stub._bench_missing_phases = []
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)
    VllmBenchScheduler._bench_write_results(stub)
    return json.loads(output_path.read_text())


def test_rank_artifact_names_this_producer(tmp_path):
    output = _written_rank_artifact(tmp_path)

    running = types_module.vllm.__version__
    assert output["schema_version"] == 2
    assert output["artifact_type"] == "rank"
    assert output["producer"] == {
        "name": "aisim_vllmbench",
        "artifact_format": 1,
        "written_by": "scheduler",
        "scheduler": "vllmbench_scheduler.VllmBenchScheduler",
        "vllm_version": running,
        "tested_versions": ["0.34.0", "0.35.0"],
        "vllm_version_tested": running in ("0.34.0", "0.35.0"),
    }
    # The host clock is the timing of record.
    assert output["measurement_protocol"]["timing_metric"] == "scheduler_wall_time"
    assert output["measurement_protocol"]["execution_evidence"]["timing_clock"] == "process_local_monotonic"


def test_producer_block_records_an_untested_vllm_release(monkeypatch):
    monkeypatch.setattr(types_module, "vllm", SimpleNamespace(__version__="0.36.1"))

    block = types_module.bench_producer_block()

    assert block["vllm_version"] == "0.36.1"
    assert block["vllm_version_tested"] is False
    assert block["tested_versions"] == list(types_module.TESTED_VERSIONS)


def test_producer_scheduler_path_resolves_to_the_scheduler_class():
    from vllm.utils.import_utils import resolve_obj_by_qualname

    assert resolve_obj_by_qualname(types_module.bench_producer_block()["scheduler"]) is VllmBenchScheduler


def test_rank_artifact_config_carries_every_config_field_and_no_power_window(tmp_path):
    output = _written_rank_artifact(tmp_path, timing_source="host")

    assert output["config"]["timing_source"] == "host"
    assert set(output["config"]) == {member.name for member in dataclasses.fields(BenchmarkConfig)}
    assert "power_window_s" not in output["config"]


def _bench_init_stub(tmp_path, monkeypatch, *, gpu_gate=False, collect_stats=True, **benchmark):
    """A scheduler stub and a FAKE vLLM config for ``_bench_init``.

    ``gpu_gate`` gives the config an open timing gate (``gpu_iteration_timing``, with the engine flag on) and
    the stub ``collect_stats``: the facts under which a vLLM of 0.35.0 or later offers GPU iteration timing.
    """
    monkeypatch.delenv(scheduler_module.ENV_FPM_BENCHMARK_OUTPUT_PATH, raising=False)
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    if gpu_gate:
        stub.collect_stats = collect_stats
    stub._fpm_dp_rank = 0
    stub.max_num_running_reqs = 8
    stub._bench_hash_block_size = 16
    stub.cache_config = SimpleNamespace(enable_prefix_caching=False, num_gpu_blocks=64)
    stub.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_master_ip="127.0.0.1"),
        additional_config={"benchmark": {"mode": "prefill", "output_path": str(tmp_path / "out.json"), **benchmark}},
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE,
            cudagraph_capture_sizes=[],
            max_cudagraph_capture_size=0,
        ),
        speculative_config=None,
    )
    if gpu_gate:
        vllm_config.gpu_iteration_timing = True
        vllm_config.observability_config = SimpleNamespace(enable_logging_iteration_details=True)
    return stub, vllm_config


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ({}, "auto"),
        ({"timing_source": "auto"}, "auto"),
        ({"timing_source": "cuda-event"}, "cuda-event"),
        ({"timing_source": "host"}, "host"),
    ],
)
def test_bench_init_stores_the_timing_source(tmp_path, monkeypatch, configured, expected):
    # A release that times iterations, whatever is installed: an older one refuses ``cuda-event``.
    monkeypatch.setattr(scheduler_module.vllm, "__version__", "0.35.0")
    stub, vllm_config = _bench_init_stub(tmp_path, monkeypatch, gpu_gate=True, **configured)

    VllmBenchScheduler._bench_init(stub, vllm_config)

    assert stub._bench_active is True
    assert stub._bench_config.timing_source == expected
    # Whatever the source says, samples are still stamped on the host clock.
    assert stub._bench_measurement_protocol()["timing_metric"] == "scheduler_wall_time"


# ---------------------------------------------------------------------------
# GPU iteration timing: the decision in _bench_init and the fields of the rank artifact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("requested", ["auto", "cuda-event"])
def test_bench_init_tracks_iteration_records_when_vllm_offers_gpu_timing(tmp_path, monkeypatch, requested):
    monkeypatch.setattr(scheduler_module.vllm, "__version__", "0.35.0")
    stub, vllm_config = _bench_init_stub(tmp_path, monkeypatch, gpu_gate=True, timing_source=requested)

    VllmBenchScheduler._bench_init(stub, vllm_config)

    assert (stub._bench_gpu_decision.requested, stub._bench_gpu_decision.enabled) == (requested, True)
    assert isinstance(stub._bench_gpu, scheduler_module.bench_timing.IterationTracker)
    # One rank runs no dummy batch, so a dummy record is a violation there.
    stub._bench_gpu.ingest([SimpleNamespace(iteration_index=0, is_dummy=True)])
    assert stub._bench_gpu.invalid_reason == "unexpected_dummy_record:index=0"
    # The hand-built steps get iteration details under the parent's own conditions, where the installed vLLM
    # has the classes for them.
    has_details = scheduler_module.IterationDetails is not None
    assert (stub._bench_details_on, stub._bench_details_workload) == (has_details, True)


@pytest.mark.parametrize(
    ("version", "gpu_gate", "collect_stats", "timing_source", "reason"),
    [
        ("0.35.0", True, True, "host", "disabled_by_flag"),
        ("0.34.0", True, True, "auto", "vllm_version_below_0.35.0"),
        ("0.35.0", False, True, "auto", "gate:gpu_iteration_timing_missing"),
        ("0.35.0", True, False, "auto", "gate:collect_stats"),
    ],
)
def test_bench_init_stays_on_the_host_clock_and_says_why(
    tmp_path, monkeypatch, version, gpu_gate, collect_stats, timing_source, reason
):
    monkeypatch.setattr(scheduler_module.vllm, "__version__", version)
    stub, vllm_config = _bench_init_stub(
        tmp_path, monkeypatch, gpu_gate=gpu_gate, collect_stats=collect_stats, timing_source=timing_source
    )

    VllmBenchScheduler._bench_init(stub, vllm_config)

    assert stub._bench_active is True
    assert (stub._bench_gpu_decision.enabled, stub._bench_gpu_decision.reason) == (False, reason)
    assert stub._bench_gpu is None


@pytest.mark.parametrize(
    ("version", "gpu_gate", "failure"),
    [
        ("0.34.0", True, "gpu_timing_unavailable:vllm_version_below_0.35.0"),
        ("0.35.0", False, "gpu_timing_unavailable:gate:gpu_iteration_timing_missing"),
    ],
)
@pytest.mark.parametrize("dp_rank", [0, 1])
def test_bench_init_fails_a_run_that_requires_gpu_timing_vllm_does_not_offer(
    tmp_path, monkeypatch, version, gpu_gate, failure, dp_rank
):
    monkeypatch.setattr(scheduler_module.vllm, "__version__", version)
    stub, vllm_config = _bench_init_stub(tmp_path, monkeypatch, gpu_gate=gpu_gate, timing_source="cuda-event")
    stub._bench_active = False
    stub._fpm_dp_rank = dp_rank
    stub.max_num_scheduled_tokens, stub.max_model_len, stub.block_size = 40, 128, 8
    vllm_config.parallel_config.data_parallel_size = 2
    synchronizer = MagicMock()
    monkeypatch.setattr(scheduler_module, "_BenchmarkSynchronizer", synchronizer)
    # The result file of an earlier run at the rank's path.
    rank_path = tmp_path / ("out.json" if dp_rank == 0 else "out_dp1.json")
    rank_path.write_text("{}")

    with pytest.raises(ValueError, match=failure):
        VllmBenchScheduler._bench_init(stub, vllm_config)

    # The benchmark is off again, and the rank opened no socket to its peers.
    assert stub._bench_active is False
    assert stub._bench_phase is scheduler_module._BenchPhase.IDLE
    synchronizer.assert_not_called()
    # The exception ends the engine start. The rank's failed result file is what tells the launcher why.
    assert sorted(path.name for path in tmp_path.iterdir()) == [rank_path.name]
    written = json.loads(rank_path.read_text())
    assert (written["status"], written["valid"], written["usable"]) == ("failed", False, False)
    assert written["error"] == failure
    assert written["producer"]["written_by"] == "scheduler"
    assert written["dp"] == {"rank": dp_rank, "size": 2}
    assert written["results"] == [] and written["coverage"]["completed_points"] == 0
    assert written["gpu_timing"]["requested"] == "cuda-event"
    assert written["gpu_timing"]["status"] == "unavailable"
    assert f"gpu_timing_unavailable:{written['gpu_timing']['reason']}" == failure
    assert "gpu_timing_diagnostics" not in written


def test_a_failed_result_file_that_cannot_be_written_does_not_hide_the_refusal(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(scheduler_module.vllm, "__version__", "0.34.0")
    stub, vllm_config = _bench_init_stub(tmp_path, monkeypatch, gpu_gate=True, timing_source="cuda-event")
    monkeypatch.setattr(
        VllmBenchScheduler, "_bench_write_results", lambda self: (_ for _ in ()).throw(OSError("read-only"))
    )

    with caplog.at_level("ERROR"), pytest.raises(ValueError, match="gpu_timing_unavailable:vllm_version_below_0.35.0"):
        VllmBenchScheduler._bench_init(stub, vllm_config)

    assert stub._bench_active is False
    assert "Failed to write benchmark failure results" in caplog.text


def test_a_dp_engine_gets_a_tracker_that_accepts_dummy_records(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler_module.vllm, "__version__", "0.35.0")
    stub, vllm_config = _bench_init_stub(tmp_path, monkeypatch, gpu_gate=True)
    vllm_config.parallel_config.data_parallel_size = 2
    monkeypatch.setattr(scheduler_module, "_BenchmarkSynchronizer", MagicMock())
    monkeypatch.setattr(scheduler_module, "_warn_if_sync_port_ephemeral", lambda port: None)

    VllmBenchScheduler._bench_init(stub, vllm_config)

    stub._bench_gpu.ingest([SimpleNamespace(iteration_index=0, is_dummy=True)])
    assert stub._bench_gpu.valid


def _gpu_timed_group(benchmark_id: int, wall_time: float, gpu_time: float) -> tuple[dict, dict]:
    """One saved decode point of one rank as the scheduler holds it: (retained FPM, iteration group)."""
    raw = [
        {
            "counter_id": benchmark_id,
            "dp_rank": 0,
            "wall_time": wall_time,
            "gpu_time": gpu_time,
            "benchmark_sample": {
                "sample_index": 0,
                "forward_index": benchmark_id,
                "gpu_timing": {"iteration_index": benchmark_id, "elapsed_ms": gpu_time * 1000.0},
            },
        }
    ]
    fpm = {
        "counter_id": benchmark_id,
        "dp_rank": 0,
        "wall_time": wall_time,
        "gpu_time": gpu_time,
        "benchmark_measurement": {"raw_fpms": raw, "estimate": {"method": "single_step", "raw_sample_indices": [0]}},
    }
    point = BenchmarkPoint(point_type="decode", benchmark_id=benchmark_id, batch_size=1)
    group = {
        "benchmark_id": benchmark_id,
        "point": dataclasses.asdict(point),
        "expected_dp_ranks": [0],
        "complete": True,
        "wall_time": wall_time,
        "gpu_time": gpu_time,
        "rank_results": [{"dp_rank": 0, "fpms": [fpm]}],
    }
    return fpm, group


def _gpu_timed_write_stub(tmp_path, requested: str = "auto"):
    output_path = tmp_path / "benchmark.json"
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path), timing_source=requested)
    stub._bench_skipped_points = []
    stub._bench_missing_phases = []
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)
    stub._bench_started_at = "2026-01-01T00:00:00Z"
    stub._bench_completed_at = "2026-01-01T00:00:10Z"
    stub._bench_elapsed_seconds = 10.0
    stub._bench_gpu_decision = scheduler_module.bench_timing.TimingDecision(requested=requested, enabled=True)
    stub._bench_gpu = scheduler_module.bench_timing.IterationTracker(allow_dummy=False)
    stub._bench_gpu_flush_steps = {1: 2}
    stub._bench_gpu_wait_seconds = 0.25
    saved = [_gpu_timed_group(1, 0.5, 0.25), _gpu_timed_group(2, 0.75, 0.5)]
    stub._bench_results = [
        scheduler_module.BenchmarkPointResult(point=BenchmarkPoint(**group["point"]), fpms=[fpm])
        for fpm, group in saved
    ]
    stub._bench_iteration_groups = [group for _, group in saved]
    stub._bench_expected_points = 2
    return stub, output_path


def test_rank_artifact_of_a_gpu_timed_run_carries_the_block_the_sums_and_the_diagnostics(tmp_path):
    stub, output_path = _gpu_timed_write_stub(tmp_path)

    VllmBenchScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert output["gpu_timing"] == {
        "requested": "auto",
        "status": "complete",
        "reason": None,
        "source": "vllm_iteration_record",
        "timing_scope": "model_step_cuda",
        "clock": "cuda_event",
        "span": "execute_model_start_to_sample_tokens_return",
    }
    assert output["timing"]["measured_iteration_seconds"] == 1.25
    assert output["timing"]["measured_gpu_iteration_seconds"] == 0.75
    assert [group["gpu_time"] for group in output["iteration_groups"]] == [0.25, 0.5]
    assert [result["fpms"][0]["gpu_time"] for result in output["results"]] == [0.25, 0.5]
    assert output["gpu_timing_diagnostics"]["flush"] == {
        "request": "one_token_prefill",
        "points": 2,
        "steps": 2,
        "steps_per_point": {"1": 2},
        "seconds": 0.25,
    }
    assert output["gpu_timing_diagnostics"]["counters"]["issued_steps"] == 0
    assert output["gpu_timing_diagnostics"]["delivery_lag_steps"] == {}
    # The host clock is untouched.
    assert (output["valid"], output["usable"], output["timing_valid"]) == (True, True, True)
    assert output["measurement_protocol"]["timing_metric"] == "scheduler_wall_time"


@pytest.mark.parametrize("invalid_by", ["tracker", "missing_group_time"])
def test_rank_artifact_of_a_run_whose_gpu_timing_turned_invalid_keeps_no_gpu_field(tmp_path, invalid_by):
    stub, output_path = _gpu_timed_write_stub(tmp_path)
    if invalid_by == "tracker":
        stub._bench_gpu.invalidate("iteration_index_gap:expected=3,got=5")
        reason = "iteration_index_gap:expected=3,got=5"
    else:
        del stub._bench_iteration_groups[1]["gpu_time"]
        reason = "iteration_group_without_gpu_time"

    VllmBenchScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert (output["gpu_timing"]["status"], output["gpu_timing"]["reason"]) == ("invalid", reason)
    assert "measured_gpu_iteration_seconds" not in output["timing"]
    text = output_path.read_text()
    assert '"gpu_time"' not in text
    assert '"elapsed_ms"' not in text
    # Only the block and the diagnostics speak of GPU timing; every host-clock value is as it was.
    assert [result["fpms"][0]["wall_time"] for result in output["results"]] == [0.5, 0.75]
    assert [group["wall_time"] for group in output["iteration_groups"]] == [0.5, 0.75]
    assert output["timing"]["measured_iteration_seconds"] == 1.25
    assert (output["status"], output["valid"], output["usable"]) == ("complete", True, True)
    sample = output["results"][0]["fpms"][0]["benchmark_measurement"]["raw_fpms"][0]["benchmark_sample"]
    assert sample == {"sample_index": 0, "forward_index": 1}


@pytest.mark.parametrize(
    ("requested", "reason"),
    [("host", "disabled_by_flag"), ("auto", "vllm_version_below_0.35.0")],
)
def test_rank_artifact_of_a_host_clock_run_says_why_and_has_no_diagnostics(tmp_path, requested, reason):
    output_path = tmp_path / "benchmark.json"
    stub = VllmBenchScheduler.__new__(VllmBenchScheduler)
    stub._bench_vocab_size = 0
    stub._bench_config = BenchmarkConfig(output_path=str(output_path), timing_source=requested)
    stub._bench_expected_points = 0
    stub._bench_results = []
    stub._bench_skipped_points = []
    stub._bench_missing_phases = []
    stub.max_num_scheduled_tokens = 40
    stub.max_num_running_reqs = 8
    stub.max_model_len = 128
    stub.block_size = 8
    stub.cache_config = SimpleNamespace(num_gpu_blocks=64)
    stub._bench_gpu_decision = scheduler_module.bench_timing.TimingDecision(
        requested=requested, enabled=False, reason=reason
    )

    VllmBenchScheduler._bench_write_results(stub)

    output = json.loads(output_path.read_text())
    assert (output["gpu_timing"]["requested"], output["gpu_timing"]["status"], output["gpu_timing"]["reason"]) == (
        requested,
        "unavailable",
        reason,
    )
    assert "gpu_timing_diagnostics" not in output
    assert "measured_gpu_iteration_seconds" not in output["timing"]


@pytest.mark.parametrize("value", ["gpu", "", "AUTO", "cuda_event", None, 1])
def test_bench_init_rejects_an_unknown_timing_source(tmp_path, monkeypatch, value):
    stub, vllm_config = _bench_init_stub(tmp_path, monkeypatch, timing_source=value)

    with pytest.raises(ValueError, match="benchmark timing_source must be one of auto, cuda-event, or host"):
        VllmBenchScheduler._bench_init(stub, vllm_config)


def test_benchmark_config_has_no_power_field():
    names = {member.name for member in dataclasses.fields(BenchmarkConfig)}

    assert "power_window_s" not in names
    assert "timing_source" in names
    assert BenchmarkConfig().timing_source == "auto"
