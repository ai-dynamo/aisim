# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TRT-LLM fake-rank FPM collection, on CPU and without TRT-LLM.

The runtime modules (``collector/fpm_forward/runtime/trtllm_fake_rank_*.py``) run in a TRT-LLM image and import
each other flat, so they are imported here the same way. Tensor semantics use numpy arrays with
``np.concatenate`` in place of ``torch.cat``; the TRT-LLM patches themselves need a GPU and are covered by the
smoke in ``docs/perf-model/fpm-self-service/implementation.md``.

``fixtures/trtllm_fake_rank_tp2_session.log`` holds real lines of a pilot session (Qwen3.8-Flash-Next-NVFP4, tp2,
MTP, TRT-LLM 1.4.0rc6.dev202612040007 on one GB300): the engine_start marker, two warm-up iterations, the
engine_up marker, workloads 4 and 5 (single and chunked 8192-token prefills) and the batch-1 instance of the
decode sweep (workload 16). Each ``[metrics]`` line is cut after ``loop_sequence``; the parser reads nothing
after it. The pilot ran an earlier shim whose done marker had no audit, so the fixture has no done marker.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from collector.fpm_forward import trtllm_fake_rank as builder

RUNTIME = Path(builder.__file__).resolve().parent / "runtime"
# The runtime directory goes to the END of sys.path, so none of its files can shadow an installed module.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import trtllm_fake_rank_collectives as collectives
import trtllm_fake_rank_session as session_runner
import trtllm_fake_rank_shim as shim
from trtllm_fake_rank_layout import FakeRankLayout, LayoutError

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).parent / "fixtures" / "trtllm_fake_rank_tp2_session.log"
VERIFIED = next(iter(shim.VERIFIED_TRTLLM))


def cat(parts):
    return np.concatenate(list(parts), axis=0)


# ------------------------------------------------------------------------------------------------ layout


@pytest.mark.parametrize(
    ("name", "sizes", "identity"),
    [
        ("tp1", (1, False, 1, 1), (1, 1, 1, 1)),
        ("tp2", (2, False, 2, 1), (2, 1, 2, 1)),
        ("tep4", (4, False, 1, 4), (4, 1, 1, 4)),
        ("dep4", (4, True, 1, 4), (1, 4, 1, 4)),
        ("dep8", (8, True, 1, 8), (1, 8, 1, 8)),
    ],
)
def test_layout_names_sizes_and_identity(name, sizes, identity):
    layout = FakeRankLayout.from_name(name)
    assert (layout.world_size, layout.attention_dp, layout.moe_tp, layout.moe_ep) == sizes
    assert layout.name == name
    columns = layout.aisim_identity()
    assert (columns["tp"], columns["dp"], columns["moe_tp"], columns["moe_ep"]) == identity
    assert columns["pp"] == columns["cp"] == 1
    mapping = layout.trtllm_mapping_kwargs()
    assert mapping["world_size"] == mapping["tp_size"] == sizes[0]
    assert mapping["rank"] == 0 and mapping["enable_attention_dp"] is sizes[1]
    assert (mapping["moe_tp_size"], mapping["moe_ep_size"]) == sizes[2:]
    assert FakeRankLayout.from_json(layout.to_json()) == layout
    assert FakeRankLayout.from_json(name) == layout


def test_layout_from_sizes_has_no_fixed_table():
    assert FakeRankLayout(8, False, 2, 4).name == "tp8-moetp2-moeep4"
    assert FakeRankLayout(4, True, 2, 2).name == "adp4-moetp2-moeep2"
    assert FakeRankLayout(16, True, 1, 16).aisim_identity()["dp"] == 16


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"world_size": 4, "attention_dp": False, "moe_tp": 2, "moe_ep": 1}, "must equal world_size"),
        ({"world_size": 0, "attention_dp": False, "moe_tp": 0, "moe_ep": 1}, "positive"),
        ({"world_size": 1, "attention_dp": True, "moe_tp": 1, "moe_ep": 1}, "at least two ranks"),
        ({"world_size": 2, "attention_dp": False, "moe_tp": 2, "moe_ep": 1, "rank": 1}, "only rank 0"),
        ({"world_size": 2.0, "attention_dp": False, "moe_tp": 2, "moe_ep": 1}, "must be an int"),
        ({"world_size": True, "attention_dp": False, "moe_tp": 1, "moe_ep": 1}, "must be an int"),
        ({"world_size": 2, "attention_dp": 1, "moe_tp": 2, "moe_ep": 1}, "must be a bool"),
    ],
)
def test_layout_rejects_invalid_sizes(kwargs, message):
    with pytest.raises(LayoutError, match=message):
        FakeRankLayout(**kwargs)


@pytest.mark.parametrize("name", ["tp0", "ep2", "tp2x", "TP2", "dep", "tp02"])
def test_layout_rejects_unknown_names(name):
    with pytest.raises(LayoutError, match="unknown layout name"):
        FakeRankLayout.from_name(name)


def test_layout_json_must_agree_with_its_name():
    payload = FakeRankLayout.from_name("tep2").to_json()
    with pytest.raises(LayoutError, match="disagrees"):
        FakeRankLayout.from_json({**payload, "name": "tp2"})
    with pytest.raises(LayoutError, match="lacks sizes"):
        FakeRankLayout.from_json({"name": "tp2", "world_size": 2})


# ------------------------------------------------------------------------------------- collective stand-ins


def test_allreduce_returns_rank0_input_and_refuses_fused_epilogues():
    x = np.arange(12.0).reshape(4, 3)
    (out,) = collectives.allreduce_plain(x, collectives.FUSION_NONE)
    assert out is x
    with pytest.raises(collectives.FakeRankRefusal, match="fusion op 1"):
        collectives.allreduce_plain(x, 1)


def test_allgather_replicates_rank0_rows_to_the_gathered_shape():
    x = np.arange(6.0).reshape(3, 2)
    assert collectives.allgather_replicas(x, None, 4, cat).shape == (12, 2)
    out = collectives.allgather_replicas(x, [3, 5, 1], 3, cat)
    assert out.shape == (9, 2)
    np.testing.assert_array_equal(out[:3], x)
    np.testing.assert_array_equal(out[3:8], np.concatenate([x, x[:2]]))
    np.testing.assert_array_equal(out[8:], x[:1])
    with pytest.raises(collectives.FakeRankRefusal, match="do not match the group"):
        collectives.allgather_replicas(x, [3, 3], 4, cat)
    with pytest.raises(collectives.FakeRankRefusal, match="empty"):
        collectives.allgather_replicas(x[:0], [0, 2], 2, cat)


def test_reducescatter_returns_rank0_slice():
    x = np.arange(16.0).reshape(8, 2)
    assert collectives.reducescatter_rank0(x, None, 4).shape == (2, 2)
    np.testing.assert_array_equal(collectives.reducescatter_rank0(x, [5, 3], 2), x[:5])
    with pytest.raises(collectives.FakeRankRefusal, match="without sizes"):
        collectives.reducescatter_rank0(x, None, 3)
    with pytest.raises(collectives.FakeRankRefusal, match="do not split"):
        collectives.reducescatter_rank0(x, [4, 3], 2)


def test_registry_is_consistent_and_names_the_verified_stubs():
    names = [stub.name for stub in collectives.STUBS]
    assert len(names) == len(set(names))
    assert not set(names) & (set(collectives.REFUSED) | set(collectives.PASSTHROUGH))
    assert {stub.name for stub in collectives.STUBS if stub.gpu_verified} == {"allreduce", "allgather", "reducescatter"}
    # AllReduce.forward reaches the real kernel through autotuned_allreduce under AUTO, bypassing allreduce.
    assert "autotuned_allreduce" in names
    with pytest.raises(ValueError, match="unknown semantics"):
        collectives.CollectiveStub("x", ("input",), "no_such_semantics")


def test_classify_flags_unregistered_collectives():
    classes = collectives.classify(
        [
            "trtllm::allreduce",
            "trtllm::moe_a2a_dispatch",
            "trtllm::tunable_allreduce",
            "trtllm::lamport_allgather_v9",
            "trtllm::alltoall_new_moe",
            "trtllm::fp4_quantize",
            "aten::all_gather_into_tensor",
        ]
    )
    assert classes == {
        "allreduce": "stub",
        "alltoall_new_moe": "unclassified",
        "lamport_allgather_v9": "unclassified",
        "moe_a2a_dispatch": "refuse",
        "tunable_allreduce": "passthrough",
    }


class FakeLibrary:
    def __init__(self):
        self.kernels = {}

    def impl(self, name, fn, key):
        assert key == "CUDA"
        self.kernels[name] = fn


def test_install_registers_stubs_counts_calls_and_refuses_unknown_collectives():
    audit = collectives.StubAudit()
    library = FakeLibrary()
    available = ["trtllm::allreduce", "trtllm::allgather", "trtllm::moe_comm", "trtllm::my_new_reduce_scatter"]
    report = collectives.install(library, audit, available, cat)
    assert report["stubbed"] == ["allreduce", "allgather"]
    assert report["refused"] == ["moe_comm"]
    assert report["unclassified"] == ["my_new_reduce_scatter"]
    assert "reducescatter" in report["absent"]

    x = np.ones((4, 8))
    # The op's schema order: input, residual, norm_weight, scale, bias, workspace, group, strategy, op, eps, trigger.
    (out,) = library.kernels["allreduce"](x, None, None, None, None, None, [0, 1], 0, 0, 1e-6, True)
    assert out is x
    assert library.kernels["allgather"](x, None, [0, 1]).shape == (8, 8)
    assert library.kernels["allgather"](input=x, sizes=[1, 3], group=[0, 1]).shape == (4, 8)
    with pytest.raises(collectives.FakeRankRefusal, match="arguments"):
        library.kernels["allgather"](x, None, [0, 1], "extra")
    with pytest.raises(collectives.FakeRankRefusal, match="no registry entry"):
        library.kernels["my_new_reduce_scatter"](x)
    with pytest.raises(collectives.FakeRankRefusal, match="MoE all-to-all"):
        library.kernels["moe_comm"](x)
    assert audit.snapshot() == {
        "allgather": 2,
        "allreduce": 1,
        "refused:moe_comm": 1,
        "refused:my_new_reduce_scatter": 1,
    }


# ----------------------------------------------------------------------------------------------- shim


def test_version_gate():
    assert shim.check_version(VERIFIED, allow_unverified=False) is True
    assert shim.check_version("9.9.9", allow_unverified=True) is False
    with pytest.raises(collectives.FakeRankRefusal, match="not a verified"):
        shim.check_version("9.9.9", allow_unverified=False)
    entry = shim.VERIFIED_TRTLLM[VERIFIED]
    assert len(entry["git_commit"]) == 40 and "@sha256:" in entry["image"]


def test_executor_allreduce_of_replicas():
    max_op = SimpleNamespace(name="MAX")
    assert shim.reduce_replicas(7, max_op, 4) == 7
    assert shim.reduce_replicas(7, "MIN", 4) == 7
    assert shim.reduce_replicas(7, "SUM", 4) == 28
    with pytest.raises(collectives.FakeRankRefusal, match="SUM of list"):
        shim.reduce_replicas([1, 2], "SUM", 4)
    with pytest.raises(collectives.FakeRankRefusal, match="BOR"):
        shim.reduce_replicas(1, "BOR", 4)


class DistributedBase:
    """Stands in for TRT-LLM's abstract ``Distributed``; FakeDist must not need anything from it."""


def test_fake_dist_makes_every_rank_a_copy_of_rank0():
    audit = collectives.StubAudit()
    fake = shim.make_fake_dist_class(DistributedBase, 4, audit)(SimpleNamespace(tp_size=4))
    assert (fake.rank, fake.world_size, fake.local_world_size) == (0, 4, 4)
    state = {"rank": 0, "active": 3}
    assert fake.allgather(state) == [state] * 4
    assert fake.tp_allgather([1, 2], small_payload=True) == [[1, 2]] * 4
    assert fake.cp_allgather(state) == [state]
    assert fake.tp_broadcast(state, root=0) is state
    assert fake.tp_gather(["response"]) == [["response"], [], [], []]
    assert fake.tp_allreduce(5, op=SimpleNamespace(name="MAX")) == 5
    assert fake.barrier() is None
    with pytest.raises(collectives.FakeRankRefusal, match="Distributed.isend"):
        fake.isend()
    assert not hasattr(fake, "__wrapped__")
    counts = audit.snapshot()
    assert counts["dist.get"] == 1 and counts["dist.allgather"] == 1 and counts["dist.tp_gather"] == 1


def test_rank0_admission_places_every_request_on_rank0():
    audit = collectives.StubAudit()
    calls = []

    def get_from_waiting_queue(queue, capacity, **kwargs):
        calls.append((capacity, kwargs))
        return [SimpleNamespace(id=i) for i in queue[:capacity]]

    pop = shim.make_rank0_admission(get_from_waiting_queue, audit)
    executor = SimpleNamespace(max_num_active_requests=4, active_requests=[object()])
    items, placement = pop(executor, [10, 11, 12, 13, 14], total_num_active_requests=9, all_rank_states=None)
    assert [item.id for item in items] == [10, 11, 12]
    assert placement == {10: 0, 11: 0, 12: 0}
    assert calls == [(3, {"enable_attention_dp": False, "max_num_active_requests": 4})]
    assert audit.count("adp.admit_rank0") == 1


# ----------------------------------------------------------------------------------------- session runner


def _args(**overrides):
    values = dict(layout=None, world_size=None, attention=None, moe_tp=None, moe_ep=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def test_session_layout_from_arguments():
    assert session_runner.layout_from_args(_args(layout="dep2")) == FakeRankLayout.from_name("dep2")
    sized = session_runner.layout_from_args(_args(world_size=4, attention="tp", moe_tp=2, moe_ep=2))
    assert sized == FakeRankLayout(4, False, 2, 2)
    with pytest.raises(LayoutError, match="not both"):
        session_runner.layout_from_args(_args(layout="tp2", world_size=2))
    with pytest.raises(LayoutError, match="all of"):
        session_runner.layout_from_args(_args(world_size=2, attention="dp"))


def test_session_engine_config_plan_and_environment_checks():
    assert session_runner.check_engine_config({"max_batch_size": 8})["print_iter_log"] is True
    with pytest.raises(LayoutError, match="tensor_parallel_size"):
        session_runner.check_engine_config({"tensor_parallel_size": 2})
    with pytest.raises(ValueError, match="print_iter_log"):
        session_runner.check_engine_config({"print_iter_log": False})
    with pytest.raises(ValueError, match="unknown kind"):
        session_runner.check_plan({"workloads": [{"kind": "open_loop"}]})
    with pytest.raises(ValueError, match="lacks"):
        session_runner.check_plan({"workloads": [{"kind": "batch", "batches": [1]}]})
    with pytest.raises(ValueError, match="non-empty"):
        session_runner.check_plan({"workloads": []})
    env = {}
    session_runner.set_environment(env)
    assert env == {"TLLM_WORKER_USE_SINGLE_PROCESS": "1", "TLLM_LOG_LEVEL": "INFO"}
    with pytest.raises(ValueError, match="this process"):
        session_runner.set_environment({"TLLM_WORKER_USE_SINGLE_PROCESS": "0"})
    with pytest.raises(ValueError, match="hides"):
        session_runner.set_environment({"TLLM_LOG_LEVEL": "WARNING"})


def test_session_refuses_before_importing_trtllm(tmp_path, capsys):
    (tmp_path / "engine.yaml").write_text("max_batch_size: 8\n")
    (tmp_path / "plan.json").write_text(json.dumps({"workloads": [{"kind": "batch", "batches": [1], "isl": 8}]}))
    out = tmp_path / "out"
    argv = ["--model", "m", "--engine-config", str(tmp_path / "engine.yaml"), "--plan", str(tmp_path / "plan.json")]
    argv += ["--out", str(out), "--layout", "tp2", "--token-id-range", "10", "20"]
    assert session_runner.main(argv) == 2
    assert "lacks ['osl']" in capsys.readouterr().err
    (tmp_path / "plan.json").write_text(json.dumps({"workloads": [{"kind": "profile", "on": True}]}))
    out.mkdir()
    (out / "old").write_text("")
    assert session_runner.main(argv) == 2
    assert "not empty" in capsys.readouterr().err
    assert "tensorrt_llm" not in sys.modules


# ----------------------------------------------------------------------------------- parsing and extraction


def test_parse_real_session_lines():
    parsed = builder.read_session(FIXTURE)
    assert len(parsed.steps) == 76
    assert [step["iter"] for step in parsed.steps if step["warmup"]] == [1, 2]
    assert FakeRankLayout.from_json(parsed.engine_start["layout"]).name == "tp2"
    assert builder.draft_tokens_of(parsed.engine_start["cfg"]) == 3
    assert parsed.done is None
    by_iter = {step["iter"]: step for step in parsed.steps}
    # A loop's device time is reported by its successor (iter 27, loop_sequence 26 -> 27).
    assert by_iter[26]["dev_ms_next"] == pytest.approx(114.5324478149414)
    assert by_iter[26]["wl"] == {"wl": 5, "kind": "batch", "batch": 4, "isl": 8192, "osl": 2}
    assert by_iter[30]["dev_ms_next"] is None  # the next loop in the file is not its successor


def test_chunked_prefill_kv_is_rebuilt_in_first_come_order():
    parsed = builder.read_session(FIXTURE)
    report = Counter()
    builder.reconstruct(parsed.steps, report)
    assert report["instances_reconstructed"] == 4
    kv = {step["iter"]: step.get("prefill_kv") for step in parsed.steps if step["wl"] and step["wl"]["batch"] == 4}
    # Four 8192-token prompts: 8192 | 8192 + 8160 | 32 + 8192. The last chunk's request had 8160 tokens cached.
    assert kv == {26: 0, 27: 0, 28: 8160, 29: None, 30: None}


def test_rows_from_real_session_lines():
    parsed = builder.read_session(FIXTURE)
    rows, report = builder.extract_rows(parsed.steps, draft_tokens=3)
    assert {k: report[k] for k in ("rows_prefill", "rows_decode", "rows_mixed")} == {
        "rows_prefill": 1,
        "rows_decode": 56,
        "rows_mixed": 3,
    }
    # Four single-prompt prefills of 8192 tokens; three started idle and waited (~2.1 s), one is kept.
    (prefill,) = [row for row in rows if row["kind"] == "prefill"]
    assert (prefill["batch"], prefill["prefill"], prefill["kv"]) == (1, 8192, 0)
    assert prefill["latency_ms"] == pytest.approx(114.5324478149414)
    assert report["dropped_idle_start"] == 3
    decode = [row for row in rows if row["kind"] == "decode"]
    assert {row["batch"] for row in decode} == {1}  # 4 generation tokens = 1 request x (3 drafts + 1)
    assert decode[0]["kv"] == 8201 and decode[0]["latency_ms"] == pytest.approx(4.656223773956299)
    assert all(4.0 < row["latency_ms"] < 5.5 for row in decode)
    assert report["dropped_first_steps"] == 3


def test_rows_only_build_of_an_unaudited_session(tmp_path):
    out = tmp_path / "rows"
    assert builder.main(["build", "--rows-only", "--log", str(FIXTURE), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 60
    assert json.loads((out / "build-report.json").read_text())["layout"]["name"] == "tp2"
    # The same session cannot give a table: it has no audited done marker.
    assert builder.main(["build", "--log", str(FIXTURE), "--out", str(tmp_path / "table")]) == 2


# --------------------------------------------------------------------------------------------- tables

MODEL_PATH = "test-org/fake-rank-model"
SYSTEM = "gb300"


def _iter_line(it, sched, prev_ms, states, active, fetched=0):
    prev = "N/A" if prev_ms is None else f"{prev_ms}ms"
    return (
        f"[12/07/2026-16:15:20] [TRT-LLM] [I] [metrics] iter = {it}, global_rank = 0, rank = 0, "
        f"num_scheduled_requests = {sched}, adp_dummy_ctx_tokens = 0, adp_dummy_gen_tokens = 0, kv_cache_util = 0.001, "
        f"kv_reused_blocks = 0, kv_missed_blocks = 0, kv_hit_rate = 0.000, currank_total_requests = 1/1, "
        f"host_step_time = 3.0ms, prev_device_step_time = {prev}, timestamp = 2026-12-07 16:15:20, "
        f"states = {states!r}, num_active = {active}, num_fetched = {fetched}, num_dummy = 0, num_unscheduled = 0, "
        f"loop_sequence = {it - 1}"
    )


def _states(ctx_requests=0, ctx_tokens=0, gen_tokens=0, cached=0):
    return {
        "num_ctx_requests": ctx_requests,
        "num_ctx_tokens": ctx_tokens,
        "num_generation_tokens": gen_tokens,
        "cached_kv_tokens": cached,
    }


def _marker(**fields):
    return "[bench] " + json.dumps(fields)


def synthetic_session(*, layout="tp2", cfg=None, version=VERIFIED, verified=True, status="done", audit=None):
    """A non-speculative session in the runner's marker format: one 64-token prompt, then 7 decode steps.

    Invented timings: prefill 20 ms, decode 5.0 + 0.1 x step ms. Rows: the prefill and decode steps 4-6 (the first
    three decode steps settle in, the last is followed by an idle loop)."""
    layout_json = FakeRankLayout.from_name(layout).to_json()
    cfg = {"max_batch_size": 8, "print_iter_log": True} if cfg is None else cfg
    audit = {"allreduce": 120, "allgather": 4, "dist.get": 2} if audit is None else audit
    lines = [
        _marker(
            phase="engine_start",
            model=MODEL_PATH,
            layout=layout_json,
            cfg=cfg,
            trtllm_version=version,
            trtllm_verified=verified,
            session_id="0123456789abcdef",
            plan_sha256="0" * 64,
        ),
        _iter_line(1, 1, None, _states(1, 8), 1, 1),
        _marker(phase="engine_up", seconds=1.0, kv_capacity="{}"),
        _marker(phase="begin", wl=0, kind="batch", batch=1, isl=64, osl=8),
        _iter_line(2, 1, 1.0, _states(1, 64), 1, 1),
    ]
    prev = 20.0
    for step in range(7):
        lines.append(_iter_line(3 + step, 1, prev, _states(gen_tokens=1, cached=65 + step), 1))
        prev = round(5.0 + 0.1 * step, 3)
    lines.append(_iter_line(10, 0, prev, _states(gen_tokens=1, cached=71), 0))
    lines.append(_marker(phase="end", wl=0, kind="batch", batch=1, tokens=8))
    lines.append(_marker(phase="done", status=status, stub_audit=audit))
    return "\n".join(lines) + "\n"


def _model_config(**overrides):
    from aisim.sdk import common
    from aisim.sdk import config as sdk_config

    values = dict(
        tp_size=2,
        pp_size=1,
        moe_tp_size=2,
        moe_ep_size=1,
        gemm_quant_mode=common.GEMMQuantMode.bfloat16,
        kvcache_quant_mode=common.KVCacheQuantMode.bfloat16,
    )
    values.update(overrides)
    return sdk_config.ModelConfig(**values)


def _query_op(phase, **overrides):
    from aisim.sdk.operations import FPMForwardOp
    from aisim_core.sdk.fpm_identity import LEGACY_EXECUTION_IDENTITY

    return FPMForwardOp(phase, _model_config(**overrides), MODEL_PATH, sol_ops=[], execution=LEGACY_EXECUTION_IDENTITY)


def _identity_flags(op):
    from aisim_core.sdk.operations.fpm_forward import _CELL_MATCH_COLUMNS

    identity = dict(zip(_CELL_MATCH_COLUMNS, op._match_identity, strict=True))
    flags = []
    for name in ("gemm_quant_mode", "kv_cache_dtype", "moe_quant_mode", "fmha_quant_mode", "comm_quant_mode"):
        flags += [f"--{name.replace('_', '-')}", identity[name]]
    return identity, flags


def _build_table(tmp_path, log_text, *, layout="tp2", extra=()):
    log = tmp_path / f"session-{layout}.log"
    log.write_text(log_text)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "vocab_size": 32000}))
    out = tmp_path / "data" / SYSTEM / "trtllm" / VERSION_DIR
    _, flags = _identity_flags(_query_op("decode"))
    argv = ["build", "--log", str(log), "--out", str(out), "--model-path", MODEL_PATH, "--model-config", str(config)]
    argv += ["--system", SYSTEM, *flags, *extra]
    return builder.main(argv), out


VERSION_DIR = VERIFIED


def test_table_is_read_by_the_native_fpm_loader(tmp_path):
    import aisim_core
    from aisim.sdk.perf_database import PerfDatabase
    from aisim_core.data.fpm_library import FpmLibraryRowV7, read_library_metadata
    from aisim_core.sdk.engine import EngineHandle, _fpm_spec_dict

    code, out = _build_table(tmp_path, synthetic_session())
    assert code == 0
    import pyarrow.parquet as pq

    rows = pq.read_table(out / builder.PARQUET_NAME).to_pylist()
    assert [
        (r["workload_kind"], r["batch_size"], r["total_prefill_tokens"], r["total_kv_read_tokens"]) for r in rows
    ] == [
        ("decode", 1, 0, 68),
        ("decode", 1, 0, 69),
        ("decode", 1, 0, 70),
        ("prefill", 1, 64, 0),
    ]
    for row in rows:
        FpmLibraryRowV7.model_validate(row)
        assert row["cell_id"] == "trtllm_fake_rank_v1:tp2:rank0"
        assert row["backend_version"] == VERIFIED
    metadata = read_library_metadata(out / builder.METADATA_NAME)
    assert metadata["row_count"] == 4 and metadata["backend"] == "trtllm"
    provenance = metadata["fake_rank"]
    assert provenance["collectives_in_latency"] is False
    assert provenance["layout"]["name"] == "tp2" and provenance["measured_rank"] == 0
    assert provenance["stubbed_collectives_called"] == ["allgather", "allreduce"]
    assert provenance["sessions"][0]["stub_audit"]["allreduce"] == 120
    assert "moe_a2a_dispatch" in provenance["stub_registry"]["refused"]

    systems = tmp_path
    shutil.copy(Path(aisim_core.__file__).parent / "systems" / f"{SYSTEM}.yaml", systems / f"{SYSTEM}.yaml")
    handle = EngineHandle.for_database(
        PerfDatabase(SYSTEM, "trtllm", VERIFIED, systems_root=str(systems)), systems_path=str(systems)
    )
    for phase, s, expected in (("decode", 69, 5.4), ("prefill", 64, 20.0)):
        op = _fpm_spec_dict(_query_op(phase))
        op["FpmForward"]["interpolation"] = "direct"
        result = handle.evaluate_ops_json(json.dumps([op]), is_context=phase == "prefill", batch_size=1, s=s)
        assert result[0][1] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("layout", "query"),
    [
        ("tp2", {"tp_size": 2, "moe_tp_size": 2, "moe_ep_size": 1}),
        ("tep4", {"tp_size": 4, "moe_tp_size": 1, "moe_ep_size": 4}),
        ("dep4", {"tp_size": 1, "attention_dp_size": 4, "moe_tp_size": 1, "moe_ep_size": 4}),
    ],
)
def test_row_topology_matches_the_prediction_query(layout, query):
    identity, _ = _identity_flags(_query_op("decode", **query))
    rows = builder.table_rows(
        [{"kind": "decode", "batch": 1, "prefill": 0, "kv": 10, "latency_ms": 1.0, "samples": 3}],
        FakeRankLayout.from_name(layout),
        builder.TableIdentity(
            model_path=MODEL_PATH,
            system=SYSTEM,
            backend_version=VERIFIED,
            gemm_quant_mode="bfloat16",
            moe_quant_mode="",
            fmha_quant_mode="",
            comm_quant_mode="",
            kv_cache_dtype="bfloat16",
            execution=("", "full", "none", "text"),
        ),
        "run",
    )
    for column in ("tp", "pp", "dp", "moe_tp", "moe_ep", "cp"):
        assert str(rows[0][column]) == identity[column], column
    assert rows[0]["measurement_reduction"] == "actual_upper_median"


@pytest.mark.parametrize(
    ("kwargs", "extra", "message"),
    [
        ({"cfg": {"speculative_config": {"decoding_type": "MTP", "max_draft_len": 3}}}, (), "speculative decoding"),
        ({"version": "9.9.9", "verified": False}, (), "not a verified build"),
        ({"status": "refused: boom"}, (), "audited done marker"),
        ({"audit": {"allreduce": 3, "refused:moe_comm": 1}}, (), "without a stand-in"),
        ({"audit": {"dist.get": 1}}, (), "no collective went through a stand-in"),
    ],
)
def test_table_refusals(tmp_path, capsys, kwargs, extra, message):
    code, out = _build_table(tmp_path, synthetic_session(**kwargs), extra=extra)
    assert code == 2
    assert message in capsys.readouterr().err
    assert not (out / builder.PARQUET_NAME).exists()


def test_table_needs_one_layout_and_never_overwrites(tmp_path, capsys):
    log_a, log_b = tmp_path / "a.log", tmp_path / "b.log"
    log_a.write_text(synthetic_session(layout="tp2"))
    log_b.write_text(synthetic_session(layout="tep2"))
    assert builder.main(["build", "--rows-only", "--log", str(log_a), str(log_b), "--out", str(tmp_path / "x")]) == 2
    assert "differ in layout" in capsys.readouterr().err
    assert _build_table(tmp_path, synthetic_session())[0] == 0
    assert _build_table(tmp_path, synthetic_session())[0] == 2
    assert "already holds an FPM pair" in capsys.readouterr().err


def test_single_rank_table_needs_no_stub_calls(tmp_path):
    code, out = _build_table(tmp_path, synthetic_session(layout="tp1", audit={}))
    assert code == 0
    assert json.loads((out / builder.METADATA_NAME).read_text())["fake_rank"]["stubbed_collectives_called"] == []
