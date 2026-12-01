# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SGLang Qwen3.8-Flash-Next module collector: plan rows, TP emulation, the
qwen38_module_perf row schema, and refusals before allocation."""

import importlib.util
import sys
import types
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
    "used_cuda_graph",
    "measurement_scope",
    "latency",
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


@pytest.mark.parametrize("component", ["qsa", "ple", "ple_gather"])
def test_rows_carry_the_contract_columns(monkeypatch, component):
    mod = _import_module(monkeypatch)
    logged = []
    monkeypatch.setattr(mod, "get_version", lambda _pkg: "0.5.23")
    monkeypatch.setattr(mod, "log_perf", lambda **kwargs: logged.append(kwargs) or True)
    qsa = component == "qsa"
    mod._log_row(
        perf_filename="/tmp/qwen38_module_perf.txt",
        model_path=FP8,
        config=CONFIG,
        component=component,
        phase="generation",
        role="target",
        tp_size=2,
        kv_cache_dtype="fp8" if qsa else "none",
        indexer_dtype="fp8_e4m3" if qsa else "none",
        ple_table_dtype="none" if qsa else "float8_e4m3fn",
        batch_size=8,
        prefix=0,
        x=4096 if qsa else 1,
        used_cuda_graph=True,
        latency_ms=0.5,
        kernel_source="k",
        device_name="GPU",
        power_stats=None,
    )
    (call,) = logged
    (row,) = call["item_list"]
    assert list(row) == ROW_COLUMNS
    assert call["op_name"] == "qwen38_module"
    assert row["architecture"] == "Qwen4ExpForConditionalGeneration"
    assert row["measurement_scope"] == "local_compute"
    attention = [row[key] for key in ROW_COLUMNS[7:14]]
    if qsa:
        # Global head counts, not the rank's.
        assert attention == [24, 2, 256, 4, 128, 2048, 4]
    else:
        assert attention == [0] * 7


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
    [("qsa", ("none", "bfloat16", "none")), ("ple", ("bfloat16", "none", "float8_e4m3fn")), ("other", ("none",) * 3)],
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
