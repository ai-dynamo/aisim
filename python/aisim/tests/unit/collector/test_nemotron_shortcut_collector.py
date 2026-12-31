# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from collector.case_generator import get_gemm_case_specs
from collector.framework_manifest import require_collector_runtime, resolve_op_runtime
from collector.op_plans import plan
from collector.trtllm.registry import REGISTRY
from collector.vllm.registry import REGISTRY as VLLM_REGISTRY
from collector.version_resolver import build_collections, resolve_module

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
MODEL = "nvidia/nemotron4-super-nvfp4-aggressive-nvsa-20261118"
OPS = ("gdp", "nvsa_context_module", "nvsa_generation_module", "nemotron_shortcut_moe")


@pytest.fixture(autouse=True)
def _model(monkeypatch):
    monkeypatch.setenv("COLLECTOR_MODEL_PATH", MODEL)


@pytest.mark.parametrize("sm", [100, 103])
def test_model_plans(sm):
    gdp, context, generation, moe = (plan(op, "trtllm", sm) for op in OPS)
    assert [len(p.cases) for p in (gdp, context, generation, moe)] == [300, 1890, 1188, 6786]
    assert not any(p.removed for p in (gdp, context, generation, moe))
    assert {case.write_intermediate_state for case in gdp.cases if case.phase == "verify"} == {True}
    assert {case.write_intermediate_state for case in gdp.cases if case.phase != "verify"} == {False}
    assert {case.seq_len for case in context.cases} >= {2048, 2049}
    assert {case.seq_len for case in generation.cases} >= {2048, 2049}
    assert {case.verify_width for case in context.cases} == {1}
    assert {case.verify_width for case in generation.cases} == {1, 3}
    assert {(case.moe_tp_size, case.moe_ep_size) for case in moe.cases} >= {(1, 1), (1, 256), (32, 8)}
    assert Counter(runner for runs in moe.dispatches for runner in runs) == {
        "flashinfer_masked_nvfp4_eager": 3393,
        "flashinfer_masked_nvfp4_graph": 3393,
        "torch_grouped_mm_bf16": 3393,
    }
    assert len(moe.rows) == 351
    assert sum(len(row[1]) for row in moe.rows) == 10179


@pytest.mark.parametrize("sm", [100, 103])
def test_vllm_model_plans(sm):
    gdp, context, generation, moe = (plan(op, "vllm", sm) for op in OPS)
    assert [len(p.cases) for p in (gdp, context, generation, moe)] == [300, 945, 594, 1218]
    assert gdp.cases == plan("gdp", "trtllm", sm).cases and not gdp.removed
    for nvsa in (context, generation):
        assert [(region.region, region.cases) for region in nvsa.removed] == [("kv_cache_dtype=nvfp4", len(nvsa.cases))]
    assert [region.region for region in moe.removed] == ["dtype=nvfp4", "parallel=tp_ep"]
    assert Counter(runner for runs in moe.dispatches for runner in runs) == {"vllm_flashinfer_cutlass_bf16": 1218}


def test_vllm_moe_runs_tp_8_16_32():
    # The BF16 experts (NemotronShortcutFlashInferExperts) have no 128-alignment check, unlike the MXFP8 CuTe-DSL
    # experts: MoE TP 8, 16 and 32 stay in the plan, and the worker refuses a case only when it does not fit, so a
    # kernel limit at TP 16 or 32 fails and is recorded.
    cases = plan("nemotron_shortcut_moe", "vllm", 103).cases
    per_rank = Counter(case.inter_size // case.moe_tp_size for case in cases if case.moe_tp_size in (8, 16, 32))
    assert set(per_rank) == {896, 448, 224}
    assert per_rank[448] + per_rank[224] == 174
    source = (ROOT / "collector/vllm/collect_nemotron_shortcut_moe.py").read_text()
    assert set(re.findall(r"FIXME\(kernel-limit\): [a-z ]+", source)) == {"FIXME(kernel-limit): does not fit"}


@pytest.mark.parametrize(("backend", "sm"), [("trtllm", 90), ("trtllm", 120), ("vllm", 90), ("sglang", 103)])
@pytest.mark.parametrize("op", OPS)
def test_native_cases_are_skipped_elsewhere(op, backend, sm):
    result = plan(op, backend, sm)
    assert not result.cases
    assert sum(region.cases for region in result.removed) > 0


def test_only_native_ops_activated_and_gemm_shapes_join_stock_plan():
    path = ROOT / "collector/cases/models/Nemotron4ForConditionalGeneration_cases.yaml"
    model = yaml.safe_load(path.read_text())
    assert model["include_base"] is False
    assert set(model["framework_specific_op_cases"]["trtllm"]) == set(OPS)
    assert set(model["framework_specific_op_cases"]["vllm"]) == set(OPS)
    shapes = {(case.n, case.k) for case in get_gemm_case_specs()}
    expected = {
        *((n, 5632) for n in (30880, 15440, 7720, 22528, 11264, 5632, 7168, 3584, 1792)),
        *((5632, k) for k in (2560, 1280, 640, 22528, 11264, 5632, 7168, 3584, 1792)),
        *((n, 5632) for n in (8192, 4096, 2048, 256, 128, 1536, 262272, 131136, 65568, 512)),
        *((5632, k) for k in (8192, 4096, 2048, 1536, 11264)),
        *((n, 2048) for n in (6144, 2048, 12288, 5632)),
        *((2048, k) for k in (6144, 8192)),
    }
    assert expected <= shapes


def test_model_runtime_and_stock_runtime_are_isolated():
    version = "1.4.0rc7.dev202612120007"
    runtime = require_collector_runtime("trtllm", version, requested_ops=set(OPS), model_path=MODEL)
    assert runtime.version == version
    assert runtime.source_commit is None
    assert runtime.image() == (
        "nvcr.io/nvidia/tensorrt-llm/release:1.4.0rc7.dev202612120007"
        "@sha256:f490dbcd3693e407050f15045bab1f93c558617a823396f2db0fae6882687358"
    )
    assert resolve_op_runtime("trtllm", "gdp").version == "1.4.0rc2"
    native = [entry for entry in REGISTRY if entry.op in OPS]
    assert all(not entry.unverified and entry.unverified_sms == (100,) for entry in native)
    assert all(resolve_module(entry, "1.4.0rc2") is None for entry in native)
    assert all(resolve_module(entry, version) for entry in native)
    assert {entry["type"] for entry in build_collections(REGISTRY, "trtllm", version, list(OPS))} == set(OPS)
    with pytest.raises(RuntimeError, match="Nemotron Shortcut requires"):
        build_collections(REGISTRY, "trtllm", "1.4.0rc7", list(OPS))
    collections = build_collections(REGISTRY, "trtllm", "1.4.0rc2")
    assert not ({collection["type"] for collection in collections} & set(OPS))


def test_vllm_model_runtime_and_stock_runtime_are_isolated():
    assert require_collector_runtime("vllm", "0.35.0", requested_ops=set(OPS), model_path=MODEL).version == "0.35.0"
    native = [entry for entry in VLLM_REGISTRY if entry.op in OPS]
    assert all(not entry.unverified and entry.unverified_sms == (100,) for entry in native)
    assert {entry["type"] for entry in build_collections(VLLM_REGISTRY, "vllm", "0.35.0", list(OPS))} == set(OPS)
    for version in {resolve_op_runtime("vllm", op).version for op in OPS}:
        assert not {entry["type"] for entry in build_collections(VLLM_REGISTRY, "vllm", version)} & set(OPS)


@pytest.mark.parametrize("backend", ["trtllm", "vllm"])
@pytest.mark.parametrize(
    ("module", "required"),
    [
        (
            "collect_gdp",
            {
                "phase",
                "batch_size",
                "seq_len",
                "verify_width",
                "write_intermediate_state",
                "d_model",
                "d_conv",
                "num_heads",
                "num_groups",
                "head_v_dim",
                "head_k_dim",
                "num_householder",
                "latency",
                "model_name",
            },
        ),
        (
            "collect_nvsa_module",
            {
                "architecture",
                "kv_cache_dtype",
                "fmha_quant_mode",
                "num_heads",
                "num_kv_heads",
                "head_dim",
                "index_n_heads",
                "index_kv_heads",
                "index_head_dim",
                "verify_width",
                "index_topk",
                "batch_size",
                "seq_len",
                "prefix",
                "latency",
            },
        ),
        (
            "collect_nemotron_shortcut_moe",
            {
                "moe_dtype",
                "num_tokens",
                "hidden_size",
                "inter_size",
                "topk",
                "num_experts",
                "moe_tp_size",
                "moe_ep_size",
                "distribution",
                "default_eligible",
                "latency",
            },
        ),
    ],
)
def test_persisted_row_columns(module, required, backend):
    # Each backend's rows carry the same columns, which the Rust loaders read.
    source = (ROOT / f"collector/{backend}/{module}.py").read_text()
    tree = ast.parse(source)
    rows = [
        {key.value for key in node.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)}
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
    ]
    assert [row for row in rows if "latency" in row] == [required]
    calls = [
        node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "log_perf"
    ]
    assert len(calls) == 1
    assert {"kernel_source", "power_stats"} <= {kw.arg for kw in calls[0].keywords}
    rust_root = ROOT.parents[1] / "crates/core/src/perfmodel/perf_database"
    filename, start, end = {
        "collect_gdp": ("state_space.rs", "fn load_gdp_parquet(", "fn load_kda_parquet("),
        "collect_nvsa_module": ("nvsa.rs", "fn load(", "#[cfg(test)]"),
        "collect_nemotron_shortcut_moe": ("moe.rs", "fn load_moe_parquet(", "#[cfg(test)]"),
    }[module]
    rust = (rust_root / filename).read_text().split(start, 1)[1].split(end, 1)[0]
    read_columns = set(re.findall(r'reader\.col(?:_optional)?\("([^"]+)"\)', rust))
    supplied = required | {"framework", "version", "device", "op_name", "kernel_source", "power", "power_limit"}
    assert read_columns <= supplied


def _nvsa_functions(*names):
    """The NVSA collector's own functions and classes, compiled from its source without vLLM: torch is stubbed with
    numpy arrays."""
    source = ROOT / "collector/vllm/collect_nvsa_module.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    namespace = {"np": np, "torch": SimpleNamespace(Tensor=np.ndarray)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(source), "exec"), namespace)
    return [namespace[name] for name in names]


class _Rows(np.ndarray):
    def new_zeros(self, shape):
        return np.zeros(shape, self.dtype).view(_Rows)


def test_nvsa_prefill_gathers_every_rank_selections_in_rank_order():
    # TP 2, batch 1, 512 tokens, no prefix, index_topk 2048: vLLM splits the 4 query tiles [0, 2, 4] and rank 1 holds
    # the most key tiles. With 16 heads per rank, the union core takes groups of 8 tokens; every query selects all of
    # its causal keys (512 < 2048), so a group's union is the keys before its last query's end.
    prefill_tile_runs, one_rank = _nvsa_functions("_prefill_tile_runs", "_OneRank")
    runs, work = prefill_tile_runs([512], [512], 2)
    assert runs.tolist() == [0, 2, 4] and int(np.argmax(work)) == 1
    group, keys, words = 8, 512, 512 // 32
    ends = group * np.arange(1, 512 // group + 1)
    unions = np.where(np.arange(keys) < ends[:, None], np.arange(keys), -1).astype(np.int32)
    causal = np.arange(keys) <= np.arange(512)[:, None]  # each query's keys, at 32 per mask word
    masks = (causal.reshape(512, words, 32).astype(np.uint64) << np.arange(32, dtype=np.uint64)).sum(-1)
    masks = masks.astype(np.uint32).view(np.int32)
    groups, queries = 128 // group * runs, 128 * runs  # each rank's first group and query
    counts = ends.astype(np.int32)
    sends = [  # each rank's own groups and queries
        (
            [unions[groups[r] : groups[r + 1]].view(_Rows), counts[groups[r] : groups[r + 1]].view(_Rows)],
            masks[queries[r] : queries[r + 1]].view(_Rows),
        )
        for r in range(2)
    ]
    rank_unions, rank_queries = np.diff(groups).tolist(), np.diff(queries).tolist()
    gathered = []
    for rank in (1, 0):  # the timed rank fills first, as in the worker
        filler = one_rank(2, rank, gathered, fill=True)
        filler.all_gatherv(sends[rank][0], sizes=rank_unions)
        filler.all_gatherv(sends[rank][1], sizes=rank_queries)
    timed = one_rank(2, 1, gathered, fill=False)
    for _ in range(2):  # every forward of the timed rank gets the same buffers back
        got_unions, got_counts = timed.all_gatherv(sends[1][0], sizes=rank_unions)
        got_masks = timed.all_gatherv(sends[1][1], sizes=rank_queries)
        # The unsplit selections: the first group sees 8 keys (the busiest rank's own first group sees 264), and the
        # union sizes add up to 16,640.
        assert got_counts.tolist() == ends.tolist() and int(got_counts.sum()) == 16640
        assert np.array_equal(got_unions, unions) and np.array_equal(got_masks, masks)


def test_nvsa_decode_gathers_every_rank_rows_in_rank_order():
    # 3 decode requests over TP 2: rank 0 sends requests 0 and 1, rank 1 request 2 and a padding row.
    (one_rank,) = _nvsa_functions("_OneRank")
    rows = np.arange(4 * 2048, dtype=np.int32).reshape(4, 2048).view(np.float32)
    gathered = []
    for rank in (0, 1):
        one_rank(2, rank, gathered, fill=True).sp_all_gather(rows[2 * rank : 2 * rank + 2].view(_Rows))
    timed = one_rank(2, 0, gathered, fill=False).sp_all_gather(rows[:2].view(_Rows))
    assert np.array_equal(timed.view(np.int32), rows.view(np.int32))


@pytest.mark.parametrize(("core", "backend"), [("union", "fa4"), ("token", "flashinfer_trtllm_gen")])
def test_nvsa_rows_name_the_core_vllm_selected(core, backend, monkeypatch):
    # vLLM's selector (sdsa/prefill.py:SdsaConfig.prefill) takes the union core for at most 32 heads per rank and a
    # context of at most 64 keys per step row, and the token core for 33-64 heads or a longer context.
    (kernel_source,) = _nvsa_functions("_kernel_source")
    spec = importlib.util.spec_from_file_location("backend_facts", ROOT / "tools/perf_database/backend_facts.py")
    facts = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, facts)
    spec.loader.exec_module(facts)
    mappings = yaml.safe_load((ROOT / "collector/kernel_source_backends.yaml").read_text())["mappings"]
    label = kernel_source(core, "bf16")
    assert facts.translate(mappings, "vllm", "nvsa_context_module_perf", {}, label) == backend
