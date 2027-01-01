# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from ai-dynamo/dynamo (Apache-2.0, https://github.com/ai-dynamo/dynamo),
# components/src/dynamo/vllm/tests/test_vllm_instrumented_scheduler.py at
# 77723136624bbcb3270725443f9026dcd6f45d27 (the tests of the engine provenance, their stand-ins included). See
# THIRD_PARTY_NOTICES.md.
"""Unit tests of ``runtime/vllmbench_engine.py``, and of the dataclasses in ``runtime/vllmbench_types.py``.

The block of a result is built from JSON data, so its tests run without vLLM. The tests that read a vLLM config,
real or a stand-in, take the fixture ``real_vllm`` and skip where vLLM is not installed. No engine is started and
no GPU is used.
"""

from __future__ import annotations

import copy
import dataclasses
import enum
import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit.collector._real_vllm import require_real_vllm

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# In the pod the runtime files lie flat in one directory and import each other by bare name. The directory goes
# to the END of sys.path, so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import selfbench_contract as contract
import vllmbench_engine as engine_module
import vllmbench_rules as rules

pytestmark = pytest.mark.unit

ARGV = ["--model", "/models/example", "--kv-cache-dtype", "bfloat16"]
LAUNCHER = {"distributed_executor_backend": "mp"}
PLANNING = {
    "limits": {},
    "cache": {},
    "graphs": {},
    "splits": None,
    "warmup": {"strategy": "none", "skip_reason": None},
}


@pytest.fixture
def real_vllm(monkeypatch):
    version = require_real_vllm()
    monkeypatch.setenv("VLLM_NO_USAGE_STATS", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return version


def _request(*, dp: int = 1, tp: int = 1, moe: bool = False, clock: str = "auto", kv: str = "bfloat16", **engine):
    return contract.read_request(
        {
            "schema": contract.REQUEST_SCHEMA,
            "schema_version": 1,
            "run": {"cell_id": "cell", "plan_sha256": "a" * 64, "attempt_id": "attempt-0", "time_budget_seconds": 60},
            "target": {
                "backend": "vllm",
                "backend_version": "0.35.0",
                "model": {
                    "path": "/models/example",
                    "served_name": "example",
                    "revision": None,
                    "has_expert_layers": moe,
                },
                "layout": {
                    "tp": tp,
                    "pp": 1,
                    "dp": dp,
                    "cp": 1,
                    "moe_tp": 1,
                    "moe_ep": tp * dp if moe else 1,
                    "nodes": 1,
                },
            },
            "engine": {"kv_cache_dtype": kv, "options": {"vllm": {}}, **engine},
            "workload": {"phases": ["decode"], "points": {}},
            "measurement": {"clock": clock},
        }
    )


def _facts(*, ranks: int = 1, tp: int = 1, moe: bool = False) -> list[dict]:
    """The ``facts`` reports of a run, as the launcher reads them back from their lines."""
    sizes = [1, 2, 4, 8, 16, 32]
    engine = {
        "scheduler": {
            "max_num_batched_tokens": 128,
            "max_num_seqs": 16,
            "async_scheduling": True,
            "enable_chunked_prefill": True,
            "long_prefill_token_threshold": 0,
        },
        "parallel": {
            "data_parallel_size": ranks,
            "tensor_parallel_size": tp,
            "pipeline_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            "decode_context_parallel_size": 1,
            "enable_expert_parallel": moe,
            "enable_eplb": False,
            "all2all_backend": "allgather_reducescatter",
            "eplb_config": None,
        },
        "attention": {
            "backend_requested": None,
            "backend_resolved": None,
            "mla_prefill_backend_resolved": None,
            "resolution": "pending_worker_probe",
        },
        "quantization": {"method": None, "checkpoint_config": None, "quant_config_class": None},
        "kv_cache": {
            "cache_dtype": "bfloat16",
            "block_size": 16,
            "enable_prefix_caching": True,
            "num_hash_lookahead_tokens": 0,
            "groups": [{"type": "AttentionSpec", "dtype": "bfloat16", "block_size": 16}],
        },
        "model": {
            "model": "/models/example",
            "model_type": "example",
            "architectures": ["ExampleForCausalLM"],
            "dtype": "bfloat16",
            "has_expert_layers": moe,
            "has_state_layers": False,
        },
        "graph": {
            "mode": "FULL_AND_PIECEWISE",
            "prefill_mode": "PIECEWISE",
            "decode_mode": "FULL",
            "max_capture_size": 32,
            "capture_sizes": sizes,
            "prefill_capture_sizes": sizes,
            "decode_capture_sizes": sizes,
            "resolution": "pre_resolution",
        },
        "speculative": None,
        "recurrent_state": engine_module.recurrent_state_block("native"),
        "versions": {"vllm": "0.35.0", "vllm_build_commit": "unknown", "python": "3.12.3"},
    }
    report = {
        "kind": "facts",
        "limits": {
            "max_model_len": 512,
            "max_num_scheduled_tokens": 128,
            "max_num_running_reqs": 16,
            "num_gpu_blocks": 400,
        },
        "block_tokens": 16,
        "vocab_size": 1000,
        "engine": engine,
        "timing": {"enabled": True, "reason": None},
    }
    return [json.loads(json.dumps({**report, "rank": rank})) for rank in range(ranks)]


def _answer(dp_rank: int = 0, worker_rank: int = 0, **changed) -> dict:
    return {
        "tp_rank": worker_rank,
        "pp_rank": 0,
        "pcp_rank": 0,
        "worker_rank": worker_rank,
        "dp_rank": dp_rank,
        "attention_backends": {"model.layers.0.self_attn.attn": "FLASH_ATTN"},
        "mla_prefill_backend": None,
        "cudagraph_mode_resolved": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes_resolved": [1, 2, 4],
        "capture_errors": {},
        "host": {"gpu_model": "Example GPU", "torch": "2.13.0", "cuda": "13.0"},
        **changed,
    }


def _build(facts: list[dict], per_engine: list, request: dict | None = None, argv: list[str] = ARGV) -> dict:
    parallel = facts[0]["engine"]["parallel"]
    answers = engine_module.worker_answers(
        per_engine, ranks=len(facts), per_rank=parallel["tensor_parallel_size"] * parallel["pipeline_parallel_size"]
    )
    request = request or _request(
        dp=len(facts), tp=parallel["tensor_parallel_size"], moe=facts[0]["engine"]["model"]["has_expert_layers"]
    )
    block = engine_module.build_block(request, facts, answers, argv=argv, launcher=LAUNCHER)
    rules.validate_native(block["native"])
    return block


# ---------------------------------------------------------------------------
# The block of a result
# ---------------------------------------------------------------------------


def test_the_block_of_one_rank():
    facts = _facts()
    before = copy.deepcopy(facts)
    block = _build(facts, [[_answer()]])

    assert facts == before
    assert {key: value for key, value in block.items() if key != "native"} == {
        "name": "vllm",
        "version": "0.35.0",
        "build": "unknown",
        "argv": ARGV,
        "layout": {"tp": 1, "pp": 1, "dp": 1, "cp": 1, "moe_tp": 1, "moe_ep": 1, "dp_size": 1},
        "limits": {
            "max_num_batched_tokens": 128,
            "max_num_seqs": 16,
            "context_length": 512,
            "max_kv_tokens": 6400,
            "kv_block_tokens": 16,
            "scope": "identical",
        },
        "graphs": {
            "prefill_token_sizes": [1, 2, 4, 8, 16, 32],
            "decode_batch_sizes": [1, 2, 4, 8, 16],
            "resolution": "configured",
        },
        "kv_cache": {"dtype": "bfloat16", "stored_dtype": "bfloat16", "argument": "bfloat16", "prefix_cache": True},
        "model": {
            "path": "/models/example",
            "architectures": ["ExampleForCausalLM"],
            "dtype": "bfloat16",
            "has_expert_layers": False,
        },
        "host": {"gpu_model": "Example GPU", "gpu_count": 1, "torch": "2.13.0", "cuda": "13.0"},
    }
    native = block["native"]
    assert native["graph"]["decode_capture_sizes"] == [1, 2, 4, 8, 16]
    assert native["graph"]["capture_sizes"] == [1, 2, 4, 8, 16, 32]
    assert native["planning"] is None
    assert native["ranks"] == [
        {"dp_rank": 0, "limits": facts[0]["limits"], "timing": {"enabled": True, "reason": None}, "end": None}
    ]
    assert native["workers"] == [_answer()] and native["unobserved_ranks"] == []
    assert native["launcher"] == LAUNCHER
    assert {row["verdict"] for row in rules.fact_checks(_request(), block)} == {"pass"}
    json.dumps(block, allow_nan=False)


def test_the_snapshot_keys_lead_the_native_keys():
    assert rules.NATIVE_KEYS[:10] == engine_module.SNAPSHOT_KEYS


def test_the_limits_of_a_group_are_the_smallest_of_its_ranks():
    facts = _facts(ranks=2, moe=True)
    facts[0]["limits"]["num_gpu_blocks"] = 390
    facts[1]["limits"].update(max_model_len=480, max_num_running_reqs=6)
    block = _build(facts, [[_answer(0)], [_answer(1)]])

    assert block["limits"] == {
        "max_num_batched_tokens": 128,
        "max_num_seqs": 6,
        "context_length": 480,
        "max_kv_tokens": 390 * 16,
        "kv_block_tokens": 16,
        "scope": "common_minimum",
    }
    # No rank reports a list that depends on its own limit; the block cuts them once, at the common one.
    assert block["graphs"]["decode_batch_sizes"] == block["native"]["graph"]["decode_capture_sizes"] == [1, 2, 4]
    assert block["layout"]["moe_ep"] == 2 and block["layout"]["dp_size"] == 2
    assert [entry["limits"] for entry in block["native"]["ranks"]] == [report["limits"] for report in facts]
    assert block["host"]["gpu_count"] == 2


def test_a_layout_with_several_kv_groups_has_no_token_capacity():
    """A request takes blocks of every group from one pool, so blocks times block size says too much."""
    facts = _facts()
    facts[0]["engine"]["kv_cache"]["groups"] *= 2
    limits = _build(facts, [[_answer()]])["limits"]
    assert (limits["max_kv_tokens"], limits["kv_block_tokens"]) == (None, 16)


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (lambda report: report["engine"]["kv_cache"].update(block_size=32), "engine.kv_cache"),
        (lambda report: report["engine"]["versions"].update(python="3.11.0"), "engine.versions"),
        (lambda report: report.update(block_tokens=32), "block_tokens"),
        (lambda report: report.update(vocab_size=1001), "vocab_size"),
    ],
)
def test_ranks_with_different_engines_are_refused(change, named):
    facts = _facts(ranks=3, moe=True)
    change(facts[2])
    with pytest.raises(engine_module.RankMismatch, match=f"rank 2 .* than rank 0: {named}$") as refused:
        engine_module.build_block(_request(dp=3, moe=True), facts, ([], [0, 1, 2]), argv=ARGV, launcher=LAUNCHER)
    assert refused.value.reason == "vllm:rank_grid_mismatch"


@pytest.mark.parametrize("ranks", [[], [1, 0], [0, 0], [0]])
def test_the_facts_of_every_rank_are_needed_in_order(ranks):
    facts = [{**_facts(ranks=2, moe=True)[0], "rank": rank} for rank in ranks]
    with pytest.raises(ValueError, match="facts: "):
        engine_module.build_block(_request(dp=2, moe=True), facts, ([], [0, 1]), argv=ARGV, launcher=LAUNCHER)


@pytest.mark.parametrize(
    ("reasons", "reason"),
    [
        ([None, None], None),
        (["gate:collect_stats", "gate:collect_stats"], "gate:collect_stats"),
        ([None, "gate:collect_stats"], "rank 1: gpu_timing_unavailable"),
        (["gate:collect_stats", "disabled_by_flag"], "rank 0: gpu_timing_unavailable"),
    ],
)
def test_one_reason_says_why_a_group_has_no_gpu_clock(reasons, reason):
    facts = _facts(ranks=2, moe=True)
    for report, own in zip(facts, reasons, strict=True):
        report["timing"] = {"enabled": own is None, "reason": own}
    native = _build(facts, [[_answer(0)], [_answer(1)]], _request(dp=2, moe=True, clock="gpu"))["native"]

    identity = rules.TIMING_IDENTITY if reason is None else dict.fromkeys(rules.TIMING_IDENTITY)
    assert native["timing"] == {"requested": "gpu", "enabled": reason is None, "reason": reason, **identity}
    assert [entry["timing"]["reason"] for entry in native["ranks"]] == reasons


@pytest.mark.parametrize(
    ("groups", "stored"),
    [
        ([], None),
        ([{"type": "AttentionSpec", "dtype": "uint8"}, {"type": "MambaSpec", "dtype": None}], "uint8"),
        ([{"type": "AttentionSpec", "dtype": "uint8"}, {"type": "MLAAttentionSpec", "dtype": "bfloat16"}], None),
        (
            [
                {
                    "type": "UniformTypeKVCacheSpecs",
                    "dtype": None,
                    "specs": [{"type": "AttentionSpec", "dtype": "bfloat16"}] * 2,
                }
            ],
            "bfloat16",
        ),
        ([{"type": "MambaSpec", "dtype": None}], None),
    ],
)
def test_the_stored_dtype_is_that_of_the_attention_groups(groups, stored):
    facts = _facts()
    facts[0]["engine"]["kv_cache"]["groups"] = groups
    assert _build(facts, [[_answer()]])["kv_cache"]["stored_dtype"] == stored


def test_what_the_run_fixes_later_goes_into_a_new_block():
    block = _build(_facts(ranks=3, moe=True), [[_answer(rank)] for rank in range(3)])
    before = copy.deepcopy(block)
    planned = engine_module.with_planning(block, PLANNING)
    end = {
        "timing": {"status": "complete", "reason": None, "counters": None, "delivery_lag_steps": None, "flush": None},
        "warmup_records": [],
        "kvwarm": {"stages": []},
        "elapsed_seconds": 1.5,
    }
    ended = engine_module.with_end(
        planned,
        [
            {"kind": "end", "rank": 2, "run_id": "a", "seq": 9, "at": 1.0, **end},
            {"kind": "failed", "rank": 0, "end": end, "reason": "x"},
            {"kind": "aborted", "rank": 1, "end": None, "text": "x"},
        ],
    )

    assert block == before
    assert planned["native"]["planning"] == PLANNING and block["native"]["planning"] is None
    assert [entry["end"] for entry in ended["native"]["ranks"]] == [end, None, end]
    assert [entry["end"] for entry in planned["native"]["ranks"]] == [None] * 3
    assert ended["native"]["planning"] == PLANNING
    rules.validate_native(ended["native"])


@pytest.mark.parametrize(
    ("word", "block"),
    [
        ("native", {"initialization": "unchanged", "policy": None, "uniform_bound": None}),
        ("hybrid_live", {"initialization": "hybrid_live", "policy": None, "uniform_bound": None}),
        (
            "random",
            {"initialization": "random", "policy": "uniform-request-layer-rank-v1", "uniform_bound": 0.01},
        ),
    ],
)
def test_how_recurrent_states_come_to_exist(word, block):
    assert engine_module.recurrent_state_block(word) == block


def test_an_unknown_word_for_the_recurrent_state_is_refused():
    with pytest.raises(ValueError, match="'live' is not one of native, random, hybrid_live"):
        engine_module.recurrent_state_block("live")


@pytest.mark.parametrize(
    ("statement", "folder"),
    [
        ("import vllmbench_engine", RUNTIME),
        ("import collector.fpm_forward.runtime.vllmbench_engine", RUNTIME.parents[2]),
    ],
)
def test_the_module_loads_without_vllm(statement, folder):
    """Flat in the pod and as a module of the package on the host. ``-S`` leaves every installed package out."""
    child = (
        f"import sys; sys.path.insert(0, sys.argv[1]); {statement}; assert not {{'vllm', 'torch'}} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-S", "-B", "-c", child, str(folder)], check=True, timeout=60)


# ---------------------------------------------------------------------------
# What the model workers answer
# ---------------------------------------------------------------------------


def test_the_answers_are_sorted_by_rank():
    per_engine = [[_answer(1, 1), _answer(1, 0)], [_answer(0, 0), _answer(0, 1)]]
    workers, unobserved = engine_module.worker_answers(per_engine, ranks=2, per_rank=2)
    assert [(worker["dp_rank"], worker["worker_rank"]) for worker in workers] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert tuple(workers[0]) == engine_module.WORKER_KEYS
    assert unobserved == []


@pytest.mark.parametrize(
    "answer",
    [
        None,
        "timeout",
        {key: value for key, value in _answer().items() if key != "host"},
        _answer(extra=1),
        _answer(dp_rank=1),
        _answer(dp_rank=True),
        _answer(worker_rank=1),
        _answer(tp_rank=-1),
        _answer(pp_rank=None),
        _answer(attention_backends=["FLASH_ATTN"]),
        _answer(attention_backends={"layer": ""}),
        _answer(mla_prefill_backend=1),
        _answer(cudagraph_capture_sizes_resolved=[0]),
        _answer(cudagraph_capture_sizes_resolved=None),
        _answer(capture_errors={"layer": None}),
        _answer(host={"gpu_model": "Example GPU"}),
        _answer(host={"gpu_model": 1, "torch": None, "cuda": None}),
    ],
)
def test_a_malformed_answer_leaves_its_rank_unobserved(answer, caplog):
    with caplog.at_level(logging.WARNING, logger=engine_module.logger.name):
        engine_module.logger.addHandler(caplog.handler)
        try:
            answers = engine_module.worker_answers([[answer]], ranks=1, per_rank=1)
        finally:
            engine_module.logger.removeHandler(caplog.handler)
    assert answers == ([], [0])
    assert "engine 0" in caplog.text


@pytest.mark.parametrize("per_engine", [[], [None], [[]], [[_answer(0)]]])
def test_a_rank_that_did_not_answer_is_named(per_engine):
    workers, unobserved = engine_module.worker_answers(per_engine, ranks=2, per_rank=1)
    assert unobserved == ([1] if workers else [0, 1])


def test_two_answers_under_one_identity_are_no_evidence():
    per_engine = [[_answer(0, 0), _answer(0, 1)], [_answer(0, 0), _answer(1, 1)]]
    workers, unobserved = engine_module.worker_answers(per_engine, ranks=2, per_rank=2)
    assert [(worker["dp_rank"], worker["worker_rank"]) for worker in workers] == [(0, 1), (1, 1)]
    assert unobserved == [0, 1]


def test_a_run_without_an_answer_has_no_host_facts():
    block = _build(_facts(), [[]])
    assert block["host"] == {"gpu_model": None, "gpu_count": None, "torch": None, "cuda": None}
    assert block["native"]["unobserved_ranks"] == [0]
    assert block["native"]["attention"]["resolution"] == "worker_probe_partial"


def test_a_worker_whose_ranks_do_not_fit_the_layout_is_left_out():
    block = _build(_facts(tp=2), [[_answer(0, 0), _answer(0, 1, tp_rank=0)]])
    assert [worker["worker_rank"] for worker in block["native"]["workers"]] == [0]
    assert block["native"]["unobserved_ranks"] == [0]


@pytest.mark.parametrize(
    ("second", "backend", "prefill", "resolution"),
    [
        ({}, "FLASH_ATTN", None, "worker_probe"),
        # Another stage of a pipeline owns other layers.
        ({"attention_backends": {"model.layers.1.self_attn.attn": "FLASH_ATTN"}}, "FLASH_ATTN", None, "worker_probe"),
        (
            {"attention_backends": {"model.layers.0.self_attn.attn": "XFORMERS"}},
            None,
            None,
            "worker_probe_mixed",
        ),
        ({"cudagraph_mode_resolved": "FULL"}, "FLASH_ATTN", None, "worker_probe_mixed"),
        ({"cudagraph_capture_sizes_resolved": [1]}, "FLASH_ATTN", None, "worker_probe_mixed"),
        # A worker without an MLA layer names no prefill backend: nothing is contradicted, and nothing is common.
        ({"mla_prefill_backend": "FlashInferPrefill"}, "FLASH_ATTN", None, "worker_probe"),
        ({"capture_errors": {"broken": "RuntimeError: x"}}, "FLASH_ATTN", None, "worker_probe_partial"),
        (None, "FLASH_ATTN", None, "worker_probe_partial"),
    ],
)
def test_what_the_workers_say_about_the_attention_backend(second, backend, prefill, resolution):
    answers = [_answer(0, 0)] + ([] if second is None else [_answer(0, 1, **second)])
    attention = _build(_facts(tp=2), [answers])["native"]["attention"]
    assert attention == {
        "backend_requested": None,
        "backend_resolved": backend,
        "mla_prefill_backend_resolved": prefill,
        "resolution": resolution,
    }


# ---------------------------------------------------------------------------
# What EngineCore and the launcher read of a real vLLM config
# ---------------------------------------------------------------------------


def _engine_config(folder: Path, *, moe: bool = False, **engine_args):
    """The config vLLM makes of a small model without weights, as in the launcher and in EngineCore."""
    from vllm.engine.arg_utils import EngineArgs

    model = {
        "architectures": ["Qwen3MoeForCausalLM" if moe else "Qwen3ForCausalLM"],
        "model_type": "qwen3_moe" if moe else "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "head_dim": 16,
        "vocab_size": 1000,
        "max_position_embeddings": 4096,
        "torch_dtype": "bfloat16",
    }
    if moe:
        model |= {"num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 64}
    (folder / "config.json").write_text(json.dumps(model))
    return EngineArgs(
        model=str(folder),
        skip_tokenizer_init=True,
        load_format="dummy",
        max_model_len=512,
        distributed_executor_backend="mp",
        **engine_args,
    ).create_engine_config()


def _kv_cache_config():
    """The KV cache of a model with a group of full attention and one with a window, on either KV API."""
    import torch
    from vllm.v1.kv_cache_interface import KVCacheConfig

    layout = {"block_size": 16, "num_kv_heads": 2, "head_size": 16, "dtype": torch.bfloat16}
    try:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
        from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, ManagerConfig

        spec, other = AttentionSpec(**layout), AttentionSpec(**{**layout, "num_kv_heads": 1})
        window = ManagerConfig(SlidingWindowManager, SlidingWindowManager.Params(sliding_window=128))
        groups = [
            KVCacheGroup(
                {"0": spec, "1": other}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), 16
            ),
            KVCacheGroup({"2": spec}, window, 16),
        ]
    except ImportError:
        from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec, SlidingWindowSpec

        groups = [
            KVCacheGroupSpec(["0", "1"], FullAttentionSpec(**layout)),
            KVCacheGroupSpec(["2"], SlidingWindowSpec(**layout, sliding_window=128)),
        ]
    return KVCacheConfig(num_blocks=400, kv_cache_tensors=[], kv_cache_groups=groups)


def test_a_block_from_the_config_objects_of_vllm(real_vllm, tmp_path):
    """The whole way: the snapshot of a rank, its line in a report, the block, and what the rules say of it."""
    config = _engine_config(tmp_path, max_num_seqs=8, max_num_batched_tokens=512, kv_cache_dtype="fp8")
    graph = engine_module.graph_block(config.compilation_config)
    model_config = config.model_config
    snapshot = engine_module.snapshot(
        config,
        _kv_cache_config(),
        graph=graph,
        recurrent_state=engine_module.recurrent_state_block("native"),
        has_expert_layers=rules.has_expert_layers(model_config.hf_config, model_config.hf_text_config),
        has_state_layers=bool(model_config.is_hybrid or model_config.is_attention_free),
    )
    assert tuple(snapshot) == engine_module.SNAPSHOT_KEYS
    assert snapshot["versions"]["vllm"] == real_vllm
    assert snapshot["model"] == {
        "model": str(tmp_path),
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "dtype": "bfloat16",
        "has_expert_layers": False,
        "has_state_layers": False,
    }
    first, second = snapshot["kv_cache"]["groups"]
    if "manager" in first:
        assert (first["manager"], second["manager"]) == ("FullAttentionManager", "SlidingWindowManager")
        assert (first["sliding_window_reach"], second["sliding_window_reach"]) == (0, 127)
        assert [spec["num_kv_heads"] for spec in first["specs"]] == [2, 1]
        assert second["manager_params"]["sliding_window"] == 128
    else:
        assert (first["type"], second["type"]) == ("FullAttentionSpec", "SlidingWindowSpec")
        assert second["sliding_window"] == 128

    facts = _facts()
    facts[0]["engine"] = json.loads(json.dumps(snapshot, allow_nan=False))
    facts[0]["engine"]["versions"]["vllm"] = "0.35.0"
    facts[0]["limits"].update(max_num_scheduled_tokens=512, max_num_running_reqs=8)
    limits = {"max_num_batched_tokens": 512, "max_num_seqs": 8, "context_length": 512}
    request = _request(kv="fp8", limits=limits)
    argv = ["--model", str(tmp_path), "--kv-cache-dtype", "fp8"]
    block = _build(facts, [[_answer()]], request, argv)
    assert block["kv_cache"] == {
        "dtype": "fp8",
        "stored_dtype": "bfloat16",
        "argument": "fp8",
        "prefix_cache": True,
    }
    assert {row["verdict"] for row in rules.fact_checks(request, block)} == {"pass"}

    partial = engine_module.partial_block(request, config, "0.35.0", argv, LAUNCHER)
    assert {row["verdict"] for row in rules.fact_checks(request, partial)} == {"pass"}
    for key in ("name", "version", "argv", "layout", "graphs", "model"):
        assert partial[key] == block[key]
    assert partial["limits"] == {key: block["limits"][key] for key in limits}
    assert set(partial["kv_cache"]) == {"dtype", "argument", "prefix_cache"}
    # What the snapshot reads of the config alone is read before the engine is built.
    for key in ("scheduler", "parallel", "attention", "quantization", "versions"):
        assert partial["native"][key] == snapshot[key]
    assert "host" not in partial and "timing" not in partial["native"]
    json.dumps(partial, allow_nan=False)


@pytest.mark.parametrize(
    ("arguments", "argument"),
    [
        (["--kv-cache-dtype", "bfloat16"], "bfloat16"),
        (["--kv-cache-dtype=fp8"], "fp8"),
        (["--kv_cache_dtype", "fp8"], "fp8"),
        (["--kv-cache-dtype", "fp8", "--kv-cache-dtype", "bfloat16"], "bfloat16"),
        ([], "auto"),
    ],
)
def test_the_kv_cache_argument_is_what_vllm_was_given(arguments, argument):
    facts = _facts()
    facts[0]["engine"]["kv_cache"]["cache_dtype"] = "auto"
    block = _build(facts, [[_answer()]], argv=["--model", "/models/example", *arguments, "--seed", "0"])
    assert block["kv_cache"]["argument"] == argument
    assert block["native"]["kv_cache"]["cache_dtype"] == "auto"
    verdicts = {row["rule"]: row["verdict"] for row in rules.fact_checks(_request(), block)}
    assert verdicts["kv_cache.argument"] == ("pass" if argument == "bfloat16" else "fail")


def test_the_partial_block_of_a_group_of_ranks(real_vllm, tmp_path):
    config = _engine_config(tmp_path, moe=True, data_parallel_size=2, enable_expert_parallel=True, max_num_seqs=8)
    partial = engine_module.partial_block(_request(dp=2, moe=True), config, "0.35.0", ARGV, LAUNCHER)
    assert partial["model"]["has_expert_layers"] is True is config.model_config.is_moe
    assert partial["layout"] == {"tp": 1, "pp": 1, "dp": 2, "cp": 1, "moe_tp": 1, "moe_ep": 2, "dp_size": 2}
    assert max(partial["graphs"]["decode_batch_sizes"]) <= 8 < max(partial["graphs"]["prefill_token_sizes"])


@pytest.mark.parametrize(
    ("mode", "prefill", "decode"),
    [
        ("NONE", "NONE", "NONE"),
        ("PIECEWISE", "PIECEWISE", "PIECEWISE"),
        ("FULL", "FULL", "FULL"),
        ("FULL_DECODE_ONLY", "NONE", "FULL"),
        ("FULL_AND_PIECEWISE", "PIECEWISE", "FULL"),
        (None, "NONE", "NONE"),
    ],
)
def test_the_graph_modes_of_vllm(real_vllm, mode, prefill, decode):
    from vllm.config import CUDAGraphMode

    compilation = SimpleNamespace(
        cudagraph_mode=mode and CUDAGraphMode[mode],
        cudagraph_capture_sizes=None if mode in ("NONE", None) else [8, 2, 1, 0, 2],
        max_cudagraph_capture_size=None,
    )
    sizes = [] if mode in ("NONE", None) else [1, 2, 8]
    block = engine_module.graph_block(compilation)
    assert tuple(block) == rules.GRAPH_KEYS
    assert block == {
        "mode": mode or "NONE",
        "prefill_mode": prefill,
        "decode_mode": decode,
        "max_capture_size": sizes[-1] if sizes else 0,
        "capture_sizes": sizes,
        "prefill_capture_sizes": sizes if prefill != "NONE" else [],
        "decode_capture_sizes": sizes if decode != "NONE" else [],
        "resolution": "pre_resolution",
    }


@pytest.mark.parametrize(
    ("mode", "decode"),
    [("FULL_AND_PIECEWISE", [1, 3]), ("FULL_DECODE_ONLY", [1, 3]), ("PIECEWISE", [1, 4, 16]), ("FULL", [1, 4, 16])],
)
def test_each_phase_has_its_own_capture_sizes_and_one_mode_for_every_step_has_those_of_prefill(real_vllm, mode, decode):
    from vllm.config import CUDAGraphMode

    compilation = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode[mode],
        cudagraph_capture_sizes=[1, 3, 4, 16],
        prefill_cudagraph_capture_token_sizes=[16, 4, 1],
        decode_cudagraph_capture_request_sizes=[3, 1],
        max_cudagraph_capture_size=16,
    )
    block = engine_module.graph_block(compilation)
    assert block["capture_sizes"] == [1, 3, 4, 16]
    assert block["prefill_capture_sizes"] == ([] if mode == "FULL_DECODE_ONLY" else [1, 4, 16])
    assert block["decode_capture_sizes"] == decode


def test_the_sizes_vllm_makes_of_one_list_for_a_running_limit_that_is_not_in_it(real_vllm, tmp_path):
    config = _engine_config(
        tmp_path,
        max_num_seqs=6,
        max_num_batched_tokens=512,
        compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 16], "cudagraph_mode": "FULL_AND_PIECEWISE"},
    )
    block = rules.cut_decode_sizes(engine_module.graph_block(config.compilation_config), 6)
    assert block["prefill_capture_sizes"] == [1, 2, 4, 16]
    if hasattr(config.compilation_config, "decode_cudagraph_capture_request_sizes"):
        assert (block["decode_capture_sizes"], block["capture_sizes"]) == ([1, 2, 4, 6], [1, 2, 4, 6, 16])
    else:
        assert (block["decode_capture_sizes"], block["capture_sizes"]) == ([1, 2, 4], [1, 2, 4, 16])


# ---------------------------------------------------------------------------
# What a snapshot records, on stand-ins for configs that a small model does not have
# ---------------------------------------------------------------------------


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
        if isinstance(self._value, list):
            raise ValueError("can only convert an array of size 1 to a Python scalar")
        return self._value

    def __str__(self) -> str:
        return f"array({self._value})"


@dataclasses.dataclass
class _ProvenanceEplbConfig:
    window_size: int = 100
    num_redundant_experts: int = 0


class MLAAttentionSpec(SimpleNamespace):
    """The class name is the payload: the snapshot records
    ``type(spec).__name__`` for every KV cache group."""


class UniformTypeKVCacheSpecs(SimpleNamespace):
    """Stands in for vLLM's wrapper spec: same class name as the real type,
    so ``type(spec).__name__`` reports it accurately. Its own dtype/
    head_size/num_kv_heads stay unset -- real values live in the wrapped
    ``kv_cache_specs``."""


def _provenance_vllm_config(*, with_indexer: bool = True, with_layout: bool = True):
    hf_config = SimpleNamespace(model_type="deepseek_v32")
    if with_indexer:
        hf_config.index_topk = 2048
        hf_config.index_n_heads = 64
        hf_config.index_head_dim = 128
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
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=_ProvenanceDtype(),
            architectures=["DeepseekV32ForCausalLM"],
            model="/weights/dsv32",
            quantization="modelopt_fp4",
            model_arch_config=SimpleNamespace(quantization_config={"quant_method": "modelopt_fp4", "group_size": 16}),
            hf_config=hf_config,
        ),
        cache_config=SimpleNamespace(cache_dtype="fp8_ds_mla", block_size=64, enable_prefix_caching=True),
        attention_config=SimpleNamespace(
            backend=_ProvenanceBackend.FLASHINFER_MLA,
            backend_per_kind={"mla_attention": _ProvenanceBackend.FLASHINFER_MLA},
            mla_prefill_backend=None,
            flash_attn_version=3,
            use_trtllm_attention=None,
            indexer_kv_dtype="auto",
            resolve_indexer_kv_dtype=lambda default: default,
        ),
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
        speculative_config=None,
        quant_config=None,
    )
    return vllm_config, kv_cache_config


def _snapshot(vllm_config, kv_cache_config) -> dict:
    taken = engine_module.snapshot(
        vllm_config,
        kv_cache_config,
        graph={"mode": "NONE"},
        recurrent_state={"initialization": "unchanged"},
        has_expert_layers=True,
        has_state_layers=False,
    )
    json.dumps(taken, allow_nan=False)
    return taken


def test_json_safe_coerces_enums_dtypes_and_dataclasses():
    coerce = engine_module._json_safe

    assert coerce(_ProvenanceBackend.FLASHINFER_MLA) == "FLASHINFER_MLA"
    assert coerce(_ProvenanceQuantMode.FP8_PER_TENSOR) == "FP8_PER_TENSOR"
    assert coerce(_ProvenanceDtype()) == "bfloat16"
    assert coerce(_ProvenanceEplbConfig()) == {"window_size": 100, "num_redundant_experts": 0}
    assert coerce({"a": [1, _ProvenanceBackend.FLASHINFER_MLA]}) == {"a": [1, "FLASHINFER_MLA"]}
    assert coerce(None) is None
    assert coerce(True) is True
    assert coerce(7) == 7
    assert coerce("plain") == "plain"
    # Sets/frozensets: hash order is per-process and would break the
    # comparison of the ranks, so they must come back sorted.
    assert coerce({3, 1, 2}) == [1, 2, 3]
    assert coerce(frozenset({"b", "a", "c"})) == ["a", "b", "c"]
    # Mixed types aren't mutually comparable (int < str raises); falls back
    # to sorting by str(), still deterministic.
    assert coerce({1, "a"}) == [1, "a"]
    # numpy/torch scalars: .item() before the str() fallback.
    assert coerce(_ProvenanceNumpyScalar(42)) == 42
    assert coerce(_ProvenanceNumpyScalar([1, 2])) == "array([1, 2])"


@pytest.mark.parametrize("hash_lookahead", [None, 0, 3])
def test_the_snapshot_records_requested_engine_facts(real_vllm, hash_lookahead):
    vllm_config, kv_cache_config = _provenance_vllm_config()
    if hash_lookahead is not None:
        vllm_config.num_hash_lookahead_tokens = hash_lookahead

    engine = _snapshot(vllm_config, kv_cache_config)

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
        "indexer": {"index_topk": 2048, "index_n_heads": 64, "index_head_dim": 128},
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
        "has_expert_layers": True,
        "has_state_layers": False,
    }
    # Without the data-parallel rank: the ranks of a run compare their snapshots.
    assert engine["parallel"] == {
        "data_parallel_size": 16,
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
    assert engine["graph"] == {"mode": "NONE"} and engine["recurrent_state"] == {"initialization": "unchanged"}
    assert set(engine["versions"]) == {"vllm", "vllm_build_commit", "python"}


def test_the_snapshot_records_the_speculative_config(real_vllm):
    vllm_config, kv_cache_config = _provenance_vllm_config()
    fields = {"method": "mtp", "model": None, "num_speculative_tokens": 1, "draft_tensor_parallel_size": None}
    vllm_config.speculative_config = SimpleNamespace(**fields, draft_model_config=object())
    assert _snapshot(vllm_config, kv_cache_config)["speculative"] == fields


def test_the_snapshot_omits_absent_optional_blocks(real_vllm):
    """An unresolved kv_cache_layout is omitted, and a model without a sparse
    indexer has no indexer topology."""
    engine = _snapshot(*_provenance_vllm_config(with_indexer=False, with_layout=False))

    assert "kv_cache_layout" not in engine["kv_cache"]
    assert "indexer" not in engine["attention"]
    assert engine["attention"]["indexer_kv_dtype"] is None


def test_the_snapshot_fans_out_a_uniform_type_kv_cache_specs_wrapper(real_vllm):
    """A group whose spec is vLLM's UniformTypeKVCacheSpecs wrapper has no
    dtype/head_size/num_kv_heads of its own; fan out the wrapped specs into
    a ``specs`` list instead of just recording nulls."""
    vllm_config, kv_cache_config = _provenance_vllm_config()
    layout = {"dtype": _ProvenanceDtype(), "block_size": 64}
    quantized = MLAAttentionSpec(
        **layout, head_size=576, num_kv_heads=1, kv_quant_mode=_ProvenanceQuantMode.FP8_PER_TENSOR
    )
    plain = MLAAttentionSpec(**layout, head_size=512, num_kv_heads=2)
    wrapper = UniformTypeKVCacheSpecs(block_size=64, kv_cache_specs={"layer.0": quantized, "layer.1": plain})
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=wrapper)]

    recorded = {"type": "MLAAttentionSpec", "dtype": "bfloat16", "block_size": 64}
    assert _snapshot(vllm_config, kv_cache_config)["kv_cache"]["groups"] == [
        {
            "type": "UniformTypeKVCacheSpecs",
            "dtype": None,
            "head_size": None,
            "num_kv_heads": None,
            "block_size": 64,
            "specs": [
                {**recorded, "head_size": 576, "num_kv_heads": 1, "kv_quant_mode": "FP8_PER_TENSOR"},
                {**recorded, "head_size": 512, "num_kv_heads": 2},
            ],
        }
    ]


@pytest.mark.parametrize(
    "retention",
    [
        {},
        {"sliding_window": None, "attention_chunk_size": None, "non_causal": False},
        {"sliding_window": 512, "attention_chunk_size": None, "non_causal": False},
        {"sliding_window": None, "attention_chunk_size": 128, "non_causal": True},
    ],
)
def test_the_snapshot_keeps_absent_retention_apart_from_none(real_vllm, retention):
    vllm_config, kv_cache_config = _provenance_vllm_config()
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=16, **retention))]
    group = _snapshot(vllm_config, kv_cache_config)["kv_cache"]["groups"][0]
    assert {key: group[key] for key in ("sliding_window", "attention_chunk_size", "non_causal") if key in group} == (
        retention
    )


def test_a_fact_that_cannot_be_read_leaves_the_snapshot(real_vllm):
    """The rows of a run are published under these facts, so none of them is replaced by a null."""

    class UnreadableSpec:
        @property
        def sliding_window(self):
            raise RuntimeError("retention unavailable")

    vllm_config, kv_cache_config = _provenance_vllm_config()
    kv_cache_config.kv_cache_groups = [SimpleNamespace(kv_cache_spec=UnreadableSpec())]
    with pytest.raises(RuntimeError, match="retention unavailable"):
        _snapshot(vllm_config, kv_cache_config)

    vllm_config, kv_cache_config = _provenance_vllm_config()
    del vllm_config.parallel_config.decode_context_parallel_size
    with pytest.raises(AttributeError, match="decode_context_parallel_size"):
        _snapshot(vllm_config, kv_cache_config)


# ---------------------------------------------------------------------------
# The dataclasses of the scheduler (vllmbench_types.py)
# ---------------------------------------------------------------------------


def _benchmark() -> dict:
    return {
        "run_id": "a" * 32,
        "request": _request(),
        "deadline": 100.5,
        "reports": "/results/vllmbench-reports/run",
        "clock": "auto",
        "clock_reason": None,
        "dataset": None,
        "dataset_problem": None,
        "sync_endpoint": None,
        "gc": {"policy": "default", "freeze_interval_seconds": 60.0},
    }


def test_the_benchmark_config_has_exactly_the_keys_of_the_launcher(real_vllm):
    from vllmbench_types import BenchmarkConfig

    config = BenchmarkConfig.from_dict(_benchmark())
    assert {member.name: getattr(config, member.name) for member in dataclasses.fields(config)} == _benchmark()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.deadline = 1.0

    missing = _benchmark()
    del missing["clock"]
    with pytest.raises(ValueError, match=r"missing \['clock'\], unknown \[\]"):
        BenchmarkConfig.from_dict(missing)
    with pytest.raises(ValueError, match=r"missing \[\], unknown \['mode'\]"):
        BenchmarkConfig.from_dict({**_benchmark(), "mode": "decode"})
    with pytest.raises(ValueError, match="must be an object, is NoneType"):
        BenchmarkConfig.from_dict(None)


def test_a_point_of_the_scheduler_is_the_planned_point(real_vllm):
    import vllmbench_types as types_module

    planned = {
        "point_type": "decode",
        "benchmark_id": 3,
        "batch_size": 2,
        "total_prefill_tokens": 0,
        "total_kv_read_tokens": 64,
        "sample_reasons": ["capture"],
    }
    point = types_module.BenchmarkPoint.from_dict(planned)
    assert list(dataclasses.asdict(point).items()) == list(planned.items())

    digest = types_module._benchmark_point_digest(planned)
    point.sample_reasons.append("kvwarm_real_kv")
    assert planned["sample_reasons"] == ["capture"]
    assert types_module._benchmark_point_digest(dataclasses.asdict(point)) == digest
    assert types_module._benchmark_point_digest({**planned, "sample_reasons": ["capture", "engine_limit"]}) != digest
    assert types_module._benchmark_point_digest({**planned, "benchmark_id": 4}) != digest


def test_the_content_key_of_a_point_does_not_move(real_vllm):
    """It chooses the prompts of a point, so results stay comparable with those collected before."""
    from vllmbench_types import benchmark_content_point_key

    point = {
        "point_type": "prefill",
        "benchmark_id": 9,
        "batch_size": 2,
        "total_prefill_tokens": 17,
        "total_kv_read_tokens": 32,
        "sample_reasons": ["capture"],
    }
    assert benchmark_content_point_key(point) == "de5e8674f132f7e5489c46b8473bca477b3db94cb0ff9457c12c6f68531a47d5"


def test_the_graph_dispatch_of_a_pass_is_copied_or_absent(real_vllm):
    from vllm.compilation.cuda_graph import CUDAGraphStat
    from vllmbench_types import _bench_observed_cudagraph

    stats = CUDAGraphStat(num_unpadded_tokens=5, num_padded_tokens=8, num_paddings=3, runtime_mode="FULL")
    assert _bench_observed_cudagraph(stats) == {
        "mode": "FULL",
        "unpadded_tokens": 5,
        "padded_tokens": 8,
        "paddings": 3,
    }
    assert _bench_observed_cudagraph(None) is None
    # A structure without all of its fields does not say which graph ran.
    assert _bench_observed_cudagraph(SimpleNamespace(runtime_mode="FULL")) is None


def test_a_warmup_record_is_json_data(real_vllm):
    from vllmbench_fpm import ScheduledRequestMetrics
    from vllmbench_types import _BenchmarkWarmupEvidence

    record = _BenchmarkWarmupEvidence("global", {"prompt_lengths": [256], "max_tokens": 5}, 0, 0)
    record.first_scheduled_requests = ScheduledRequestMetrics(num_prefill_requests=1, sum_prefill_tokens=256)
    written = record.as_dict()
    json.dumps(written, allow_nan=False)
    assert set(written) == {
        "kind",
        "requested_shape",
        "forward_index_start",
        "forward_index_end",
        "completed_points_before",
        "status",
        "validation",
        "observed_forward_count",
        "first_scheduled_requests",
        "last_scheduled_requests",
    }
    assert written["first_scheduled_requests"]["sum_prefill_tokens"] == 256
    assert written["last_scheduled_requests"] is None
