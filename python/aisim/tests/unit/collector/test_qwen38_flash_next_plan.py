# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Qwen3.8-Flash-Next (Qwen4ExpForConditionalGeneration) collection plan: MoE,
GEMM, GDN (with its SSM state dtype), mHC (GatedResidual) and the qwen38_module op,
each with the model's own shapes and no other model's."""

from collections import Counter

import pytest
from collector import skips
from collector.case_generator import get_common_gdn_test_cases
from collector.framework_manifest import resolve_op_runtime
from collector.op_catalog import family_for_perf_file, load_family_map
from collector.op_plans import OP_PLANS, plan
from collector.registry_types import PerfFile

pytestmark = pytest.mark.unit

ARCH = "Qwen4ExpForConditionalGeneration"
FP8 = "Qwen/Qwen3.8-Flash-Next-FP8"
RADIXARK = "RadixArk/Qwen3.8-Flash-Next-NVFP4"
NVIDIA = "nvidia/Qwen3.8-Flash-Next-NVFP4"
CHECKPOINTS = {FP8, RADIXARK, NVIDIA}


@pytest.fixture(autouse=True)
def _full_plan(monkeypatch):
    monkeypatch.delenv("COLLECTOR_MODEL_PATH", raising=False)


# --- GDN ------------------------------------------------------------------------


def _qwen38_gdn(cases):
    return [case for case in cases if case.model_name == FP8]


def test_gdn_state_dtype_is_part_of_the_case_identity():
    cases = _qwen38_gdn(get_common_gdn_test_cases())
    geometry = Counter(
        (case.phase, case.num_k_heads, case.num_v_heads, case.mamba_ssm_dtype) for case in cases if case.d_model == 2560
    )
    # TP 1, 2, 4 shard 16/48 heads to 16/48, 8/24, 4/12; each geometry once per state dtype.
    expected = {
        (phase, k, v, dtype): 1
        for phase in ("context", "generation", "verify")
        for k, v in ((16, 48), (8, 24), (4, 12))
        for dtype in ("float32", "bfloat16")
    }
    assert dict(geometry) == expected


def test_gdn_plan_rejects_state_dtypes_outside_float32_and_bfloat16(monkeypatch):
    from collector import case_generator

    rows = [
        {
            "model_path": "example/model",
            "d_model": 2048,
            "d_conv": 4,
            "num_k_heads": 16,
            "head_k_dim": 128,
            "num_v_heads": 32,
            "head_v_dim": 128,
            "tensor_parallel_sizes": [1],
            "mamba_ssm_dtype": "float16",
        }
    ]
    monkeypatch.setattr(case_generator, "_model_case_values", lambda op, **_kw: rows if op == "gdn" else [])
    with pytest.raises(ValueError, match="mamba_ssm_dtype must be one of"):
        case_generator.get_common_gdn_test_cases()
    rows[0]["mamba_ssm_dtype"] = "bfloat16"
    assert {case.mamba_ssm_dtype for case in case_generator.get_common_gdn_test_cases()} == {"bfloat16"}


@pytest.mark.parametrize(
    ("sm", "dtype", "dispatches"),
    [
        (90, "float32", ("triton", "flashinfer")),
        (90, "bfloat16", ("triton",)),
        (100, "bfloat16", ("flashinfer",)),
        (103, "bfloat16", ("flashinfer",)),
        (100, "float32", ("triton",)),
        (120, "bfloat16", ("triton",)),
    ],
)
def test_sglang_gdn_decode_dispatch_mirrors_serving(sm, dtype, dispatches):
    op_plan = plan("gdn", "sglang", sm)
    by_case = dict(zip(op_plan.cases, op_plan.dispatches, strict=True))
    generation = [case for case in _qwen38_gdn(op_plan.cases) if case.phase == "generation"]
    assert {by_case[case] for case in generation if case.mamba_ssm_dtype == dtype} == {dispatches}


def test_sglang_gdn_rows_pass_the_state_dtype_and_the_decode_backend():
    rows = [row for row in plan("gdn", "sglang", 90).rows if row[9] == FP8]
    # run_gdn_torch's fields: the case (state dtype last), then the decode backend or verify lane.
    assert {(row[0], row[10], row[11]) for row in rows} == {
        ("context", "float32", None),
        ("context", "bfloat16", None),
        ("generation", "float32", "triton"),
        ("generation", "float32", "flashinfer"),
        ("generation", "bfloat16", "triton"),
        ("verify", "float32", "triton"),
        ("verify", "float32", "flashinfer"),
        ("verify", "float32", "replayssm"),
        ("verify", "bfloat16", "triton"),
        ("verify", "bfloat16", "replayssm"),
    }


# SGLang's speculative CUDA-graph capture batch sizes up to 64 (arg_groups/cuda_graph_hook.py
# generate_decode_cuda_graph_batch_sizes) and --speculative-num-draft-tokens 3 and 4.
VERIFY_REQUESTS = (*range(1, 9), *range(10, 33, 2), *range(40, 65, 4))
VERIFY_DRAFT_TOKENS = (3, 4)


@pytest.mark.parametrize(
    ("sm", "dtype", "lanes"),
    [
        (90, "float32", ("triton", "flashinfer", "replayssm")),
        (90, "bfloat16", ("triton", "replayssm")),
        (100, "bfloat16", ("flashinfer", "replayssm")),
        (103, "bfloat16", ("flashinfer", "replayssm")),
        (100, "float32", ("triton", "replayssm")),
        (103, "float32", ("triton", "replayssm")),
        (120, "bfloat16", ("triton", "replayssm")),
    ],
)
def test_sglang_gdn_verify_dispatch_mirrors_serving(sm, dtype, lanes):
    op_plan = plan("gdn", "sglang", sm)
    by_case = dict(zip(op_plan.cases, op_plan.dispatches, strict=True))
    verify = [case for case in _qwen38_gdn(op_plan.cases) if case.phase == "verify" and case.mamba_ssm_dtype == dtype]
    # TP 1, 2 and 4, each on the default lane first (it also times the split and the conv).
    assert len(verify) == 3
    assert {by_case[case] for case in verify} == {lanes}


def test_sglang_gdn_verify_cases_sweep_requests_and_draft_tokens():
    op_plan = plan("gdn", "sglang", 100)
    verify = [case for case in _qwen38_gdn(op_plan.cases) if case.phase == "verify"]
    assert {(case.num_k_heads, case.num_v_heads, case.mamba_ssm_dtype) for case in verify} == {
        (k, v, dtype) for k, v in ((16, 48), (8, 24), (4, 12)) for dtype in ("float32", "bfloat16")
    }
    for case in verify:
        assert (case.d_model, case.d_conv, case.head_k_dim, case.head_v_dim) == (2560, 4, 128, 128)
        assert case.batch_sizes == VERIFY_REQUESTS
        assert case.seq_lens == VERIFY_DRAFT_TOKENS
    # The verify rows pass the requests and the draft tokens to run_gdn_torch as its two sweeps.
    rows = [row for row in op_plan.rows if row[0] == "verify" and row[9] == FP8]
    assert {(tuple(row[7]), tuple(row[8])) for row in rows} == {(VERIFY_REQUESTS, VERIFY_DRAFT_TOKENS)}
    assert len(rows) == 12  # 3 TP shards x 2 state dtypes x 2 lanes on SM100


@pytest.mark.parametrize("backend", ["trtllm", "vllm"])
def test_backends_without_a_verify_collector_leave_gdn_verify_cases_out(backend):
    op_plan = plan("gdn", backend, 100)
    assert "verify" not in {case.phase for case in op_plan.cases}
    entry = repr({"backend": ["trtllm", "vllm"], "op": "gdn", "phase": "verify"})
    assert any(region.reason == entry and region.cases > 0 for region in op_plan.removed)


@pytest.mark.parametrize("backend", ["trtllm", "vllm"])
def test_backends_without_a_state_dtype_leave_bfloat16_gdn_cases_out(backend):
    op_plan = plan("gdn", backend, 100)
    assert {case.mamba_ssm_dtype for case in op_plan.cases} == {"float32"}
    assert any("mamba_ssm_dtype" in region.reason for region in op_plan.removed)


# --- MoE and GEMM ------------------------------------------------------------------


def _qwen38_moe(op_plan, *, zipf=False):
    """The model's MoE cases: the shared grid's, or (``zipf``) its model sweep's."""
    return [
        case
        for case in op_plan.cases
        if (case.hidden_size, case.inter_size, case.topk, case.num_experts) == (2560, 640, 10, 512)
        and (case.distribution == "zipf") == zipf
    ]


@pytest.mark.parametrize(
    ("sm", "modes", "runner"),
    [
        (90, {"fp8_block": FP8, "bfloat16": RADIXARK}, "triton"),
        (100, {"fp8_block": FP8, "bfloat16": RADIXARK, "nvfp4": RADIXARK}, "flashinfer_trtllm"),
        (103, {"fp8_block": FP8, "bfloat16": RADIXARK, "nvfp4": RADIXARK}, "flashinfer_trtllm"),
    ],
)
def test_moe_plans_each_checkpoint_quant_mode_once_on_the_serving_runner(sm, modes, runner):
    op_plan = plan("moe", "sglang", sm)
    cases = _qwen38_moe(op_plan)
    assert cases
    # One owner per consumer key: the nvidia checkpoint's nvfp4 and fp8_block MTP
    # layers time the same layers as RadixArk's and the FP8 checkpoint's.
    assert {case.moe_type: case.model_name for case in cases} == modes
    by_case = dict(zip(op_plan.cases, op_plan.dispatches, strict=True))
    assert {by_case[case] for case in cases} == {(runner,)}
    # The shared grid gives moe_tp 1/2/4 at EP 1 and moe_ep 2/4 at TP 1.
    parallel = {(case.tp, case.ep) for case in cases}
    assert {(1, 1), (2, 1), (4, 1), (1, 2), (1, 4)} <= parallel


# MTP target verify at 4 tokens a request: every batch to 16, then up to 64 requests
# (256 tokens) and on to 128 requests (512 tokens), and 1 and 2 tokens.
ZIPF_TOKENS = (1, 2, *range(4, 65, 4), 72, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512)
# The serving cells' MoE layouts (moe_tp, moe_ep): H200 FP8 TP2/EP2 and TP4/EP4;
# NVFP4 on B200/B300/GB300 at TP1, B200 TP2 (moe_tp 2) and TP4/EP4.
ZIPF_FP8 = {("fp8_block", 1, 2, FP8), ("fp8_block", 1, 4, FP8)}
ZIPF_NVFP4 = {("nvfp4", 1, 1, NVIDIA), ("nvfp4", 2, 1, NVIDIA), ("nvfp4", 1, 4, NVIDIA)}
# The MTP layer's experts in their own quant mode: FP8 block on the nvidia checkpoint
# (B300/GB300 TP1 and TP4/EP4; the FP8 checkpoint's row owns the moe_ep 4 key), BF16
# on the RadixArk one (B200 TP1 and TP2).
ZIPF_MTP = {("fp8_block", 1, 1, NVIDIA), ("bfloat16", 1, 1, RADIXARK), ("bfloat16", 2, 1, RADIXARK)}


@pytest.mark.parametrize(
    ("sm", "expected", "runner"),
    [
        (90, ZIPF_FP8 | ZIPF_MTP, "triton"),
        (100, ZIPF_FP8 | ZIPF_NVFP4 | ZIPF_MTP, "flashinfer_trtllm"),
        (103, ZIPF_FP8 | ZIPF_NVFP4 | ZIPF_MTP, "flashinfer_trtllm"),
    ],
)
def test_moe_zipf_verify_sweep_plans_the_serving_layouts(sm, expected, runner):
    op_plan = plan("moe", "sglang", sm)
    cases = _qwen38_moe(op_plan, zipf=True)
    assert {(case.moe_type, case.tp, case.ep, case.model_name) for case in cases} == expected
    assert len(cases) == len(expected)
    assert {(case.num_tokens, case.power_law_alpha) for case in cases} == {(ZIPF_TOKENS, 1.04)}
    by_case = dict(zip(op_plan.cases, op_plan.dispatches, strict=True))
    assert {by_case[case] for case in cases} == {(runner,)}
    # run_moe_torch receives the routing and its exponent after the model name.
    rows = [row for row in op_plan.rows if row[9] == "zipf"]
    assert len(rows) == len(expected)
    assert {(row[8], row[10]) for row in rows} == {(model, 1.04) for *_layout, model in expected}


def test_moe_zipf_nvfp4_cases_are_left_out_where_nvfp4_is():
    removed = plan("moe", "sglang", 90).removed
    entry = repr({"dtype": ["nvfp4", "w4a8_mxfp4_mxfp8"], "sm": [80, 86, 89, 90]})
    assert any(region.reason == entry and region.cases > 0 for region in removed)
    assert not [case for case in _qwen38_moe(plan("moe", "sglang", 90), zipf=True) if case.moe_type == "nvfp4"]


@pytest.mark.parametrize("backend", ["trtllm", "vllm"])
def test_backends_that_cannot_build_the_moe_layer_plan_no_zipf_case(backend):
    assert not _qwen38_moe(plan("moe", backend, 100), zipf=True)


def test_moe_model_sweeps_only_add_cases(monkeypatch):
    from collector import op_plans

    with_sweeps = OP_PLANS["moe"].expand()
    monkeypatch.setattr(op_plans, "get_model_sweep_moe_test_cases", lambda: [])
    without = OP_PLANS["moe"].expand()
    added = [case for case in with_sweeps if case not in set(without)]
    assert [case for case in with_sweeps if case not in set(added)] == without
    assert {(case.distribution, case.hidden_size, case.num_experts) for case in added} == {("zipf", 2560, 512)}
    assert len(added) == len(ZIPF_FP8 | ZIPF_NVFP4 | ZIPF_MTP)


@pytest.mark.parametrize("sm", [80, 86, 89, 90, 100, 103, 120])
def test_mtp_expert_zipf_cases_run_on_their_quant_modes_power_law_runner(sm):
    """SGLang runs the MTP draft's MoE on the target's runner, so a quant mode's zipf cases
    run where the model's power-law rows of that mode run, on every SM."""
    op_plan = plan("moe", "sglang", sm)
    runners = dict(zip(op_plan.cases, op_plan.dispatches, strict=True))
    for mode in ("fp8_block", "bfloat16"):
        power_law = {runners[case] for case in _qwen38_moe(op_plan) if case.moe_type == mode}
        zipf = {runners[case] for case in _qwen38_moe(op_plan, zipf=True) if case.moe_type == mode}
        assert zipf == power_law and len(zipf) <= 1, (mode, zipf, power_law)


def test_moe_routes_like_qwen2_moe_sparse_moe_block():
    from collector.case_generator import moe_model_layer

    for model in CHECKPOINTS:
        layer = moe_model_layer(model, 2560, 640, 10, 512)
        assert (layer.sglang_moe_routing_method_type, layer.sglang_moe_renormalize) == ("RenormalizeNaive", True)
        assert layer.sglang_moe_scoring_func == "softmax"


@pytest.mark.parametrize("backend", ["trtllm", "vllm"])
def test_backends_that_cannot_build_the_moe_layer_leave_the_model_out(backend):
    assert not _qwen38_moe(plan("moe", backend, 100))
    assert ARCH in skips.models(backend, "moe", 100)


def test_gemm_plans_the_narrow_qwen38_widths():
    widths = {(case.n, case.k) for case in plan("gemm", "sglang", 100).cases if case.k == 2560}
    assert {(1, 2560), (24, 2560), (48, 2560), (96, 2560)} <= widths


@pytest.mark.parametrize("backend", ["sglang", "trtllm", "vllm"])
@pytest.mark.parametrize("sm", [90, 100, 103])
def test_gemm_plans_the_fused_gdn_input_projection_widths(backend, sm):
    """SGLang runs the GDN in_proj_qkvz and in_proj_ba BF16 weights as one GEMM up to 1024
    tokens (models/qwen3_5.py finalize_fused_in_proj, _forward_input_proj). Its width per
    rank is 2 * nk * hk + 2 * nv * hv + 2 * nv of the rank's GDN heads; every TP shard's width
    is a BF16 GEMM case at K = hidden, at every token count of the decode, verify and
    prefill range and past it."""
    geometry = {
        (case.num_k_heads, case.head_k_dim, case.num_v_heads, case.head_v_dim)
        for case in _qwen38_gdn(get_common_gdn_test_cases())
        if case.d_model == 2560
    }
    fused = {2 * nk * hk + 2 * nv * hv + 2 * nv for nk, hk, nv, hv in geometry}
    assert fused == {16480, 8240, 4120}
    cases = [
        case
        for case in plan("gemm", backend, sm).cases
        if case.gemm_type == "bfloat16" and case.k == 2560 and case.n in fused
    ]
    tokens_by_width = {n: {case.m for case in cases if case.n == n} for n in fused}
    tokens = tokens_by_width[16480]
    assert all(width_tokens == tokens for width_tokens in tokens_by_width.values())
    assert len(cases) == len(fused) * len(tokens)
    assert {*range(1, 18), 32, 64, 128, 256, 512, 1024, 1025, 2048} <= tokens


# --- mHC (GatedResidual) -----------------------------------------------------------


def test_mhc_plans_the_four_gated_residual_sites_on_sglang_only():
    cases = [case for case in plan("mhc_module", "sglang", 100).cases if case.architecture == ARCH]
    assert sorted(case.site for case in cases) == sorted(["mix", "combine", "mix_prenormed", "combine_and_normalize"])
    assert {(case.hidden_size, case.hc_mult, case.model_name) for case in cases} == {(2560, 4, FP8)}
    tokens = set(cases[0].num_tokens)
    assert {1, 2, 4, 8, 16, 17, 24, 25, 32, 33, 64, 128, 16384} <= tokens
    rows = [row for row in plan("mhc_module", "sglang", 100).rows if row["id"].startswith("mhc_qwen4exp_")]
    assert {tuple(row["params"]) for row in rows} == {(site, FP8, ARCH) for site in [case.site for case in cases]}
    for backend in ("trtllm", "vllm"):
        assert not [case for case in plan("mhc_module", backend, 100).cases if case.architecture == ARCH]


def test_dsv4_mhc_sites_are_unchanged():
    sites = {
        (case.site, case.hidden_size)
        for case in plan("mhc_module", "sglang", 100).cases
        if case.architecture == "DeepseekV4ForCausalLM"
    }
    assert {site for site, _hidden in sites} == {"pre", "post"}


# --- qwen38_module ------------------------------------------------------------------


def test_qwen38_module_is_registered_on_its_own_table_family_and_pin():
    from collector.sglang.registry import REGISTRY

    (entry,) = [entry for entry in REGISTRY if entry.op == "qwen38_module"]
    assert entry.perf_filename == PerfFile.QWEN38_MODULE
    assert str(PerfFile.QWEN38_MODULE) == "qwen38_module_perf.txt"
    assert family_for_perf_file("qwen38_module_perf.parquet", load_family_map()) == "qwen38"
    assert resolve_op_runtime("sglang", "qwen38_module").version == "0.5.23"


def _module_cases(sm=100, backend="sglang"):
    return plan("qwen38_module", backend, sm).cases


# The skips.py entry that leaves the QSA verify cases out until a GPU smoke passes.
VERIFY_SKIP = {"backend": "sglang", "op": "qwen38_module", "phase": "verify"}


def _verify_plan(monkeypatch, sm=100):
    """The plan without the verify skips.py entry (the plan a new approval would restore),
    for the tests of the declared verify points. It stays patched for the rest of the test."""
    monkeypatch.setattr(skips, "SKIPS", [entry for entry in skips.SKIPS if entry != VERIFY_SKIP])
    return plan("qwen38_module", "sglang", sm)


# Verify cases the entry leaves out per SM: TP 1, 2, 4 x KV bfloat16, fp8 x indexer bfloat16,
# fp8_e4m3 x 16 batches x 7 contexts. Earlier entries already leave FP8 KV out at SM80/86 and
# the FP8 indexer where SGLang refuses it, so those cases count under them.
SKIPPED_VERIFY_CASES = {80: 3 * 1 * 1 * 112, 89: 3 * 2 * 1 * 112, 90: 1344, 100: 1344, 103: 1344, 120: 3 * 2 * 1 * 112}


@pytest.mark.parametrize("sm", sorted(SKIPPED_VERIFY_CASES))
def test_skips_leave_the_qsa_verify_cases_out_and_count_them(monkeypatch, sm):
    """A full collection plans no verify case: the expansion declares them, and the skips.py
    entry leaves them out, counted under it (--plan-only's removed regions)."""
    assert VERIFY_SKIP in skips.SKIPS
    assert "verify" in {case.phase for case in OP_PLANS["qwen38_module"].expand()}
    op_plan = plan("qwen38_module", "sglang", sm)
    assert "verify" not in {case.phase for case in op_plan.cases}
    (region,) = [region for region in op_plan.removed if region.reason == repr(VERIFY_SKIP)]
    assert (region.region, region.cases) == ("phase=verify", SKIPPED_VERIFY_CASES[sm])
    # Without the entry the plan would hold them, and nothing else changes.
    restored = _verify_plan(monkeypatch, sm)
    assert [case for case in restored.cases if case.phase != "verify"] == op_plan.cases


def test_qwen38_module_plans_only_the_declared_checkpoint():
    assert {case.model_path for case in OP_PLANS["qwen38_module"].expand()} == {FP8}


def test_qsa_cases_cross_every_tp_shard_kv_and_indexer_dtype():
    qsa = [case for case in _module_cases() if case.component == "qsa"]
    assert {(case.tp_size, case.kv_cache_dtype, case.indexer_dtype) for case in qsa} == {
        (tp, kv, indexer) for tp in (1, 2, 4) for kv in ("bfloat16", "fp8") for indexer in ("bfloat16", "fp8_e4m3")
    }
    assert {case.role for case in qsa} == {"target"}
    assert {case.ple_table_dtype for case in qsa} == {"none"}


def test_qsa_context_points_respect_the_budgets_and_cover_cached_prefixes():
    context = [case for case in _module_cases() if (case.component, case.phase) == ("qsa", "context")]
    assert {case.prefix for case in context} == {0, 4096, 32768, 131072}
    assert {case.batch_size for case in context} == {1, 2, 4, 8}
    for case in context:
        assert case.batch_size * case.x <= 16384
        assert case.batch_size * (case.x + case.prefix) <= 1048576
        assert case.prefix + case.x <= 262144


WIDE_DECODE_BATCHES = (192, 256, 384, 512)
DECODE_KV_LENGTHS = (512, 1024, 1536, 2048, 2052, 2560, 3072, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
# The wide batches stop at 131072 (qsa_generation_wide_max_kv_length).
WIDE_KV_LENGTHS = DECODE_KV_LENGTHS[:-1]


WIDE_KEY = (1, "fp8", "bfloat16")


def test_qsa_decode_points_bracket_the_indexer_budget():
    decode = [
        case
        for case in _module_cases()
        if (case.component, case.phase) == ("qsa", "generation")
        and (case.tp_size, case.kv_cache_dtype, case.indexer_dtype) != WIDE_KEY
    ]
    assert {case.prefix for case in decode} == {0}
    assert {2048, 2052, 262144} <= {case.x for case in decode}
    assert {1, 24, 128} <= {case.batch_size for case in decode}
    assert all(case.batch_size * case.x <= 4194304 for case in decode)


def _wide(cases):
    return [
        case
        for case in cases
        if (case.component, case.phase) == ("qsa", "generation") and case.batch_size in WIDE_DECODE_BATCHES
    ]


@pytest.mark.parametrize(("sm", "batches"), [(100, WIDE_DECODE_BATCHES), (103, WIDE_DECODE_BATCHES), (90, (192, 256))])
def test_wide_qsa_decode_cases_take_every_context_on_their_one_key_with_no_budget(sm, batches):
    """Past 128 rows the decode rows carry the verify query rows of large batches: every
    declared context to 131072 on the declared key (TP 1, FP8 KV, BF16 indexer). Where serving's
    decode graph stops at 256 (SM90 below TP 4) the eager batches are left out."""
    wide = _wide(_module_cases(sm))
    assert {(case.role, case.tp_size, case.kv_cache_dtype, case.indexer_dtype) for case in wide} == {
        ("target", 1, "fp8", "bfloat16")
    }
    points = [(case.batch_size, case.prefix, case.x) for case in wide]
    assert len(points) == len(set(points))
    assert set(points) == {(batch, 0, x) for batch in batches for x in WIDE_KV_LENGTHS}


@pytest.mark.parametrize(("sm", "eager"), [(89, WIDE_DECODE_BATCHES), (90, (384, 512)), (120, (384, 512))])
def test_skips_leave_out_the_wide_batches_serving_runs_eagerly(sm, eager):
    """Under 160 GiB below TP 4 serving's decode graph stops short of them; one eager row
    would fail the system's whole qwen38 table (one CUDA-graph mode per component and phase)."""
    op_plan = plan("qwen38_module", "sglang", sm)
    assert not [case for case in _wide(op_plan.cases) if case.batch_size in eager]
    counted = {region.region: region.cases for region in op_plan.removed if "batch_size" in region.region}
    assert counted == {f"component=qsa,phase=generation,tp_size=1,batch_size={batch}": 13 for batch in eager}


def test_sglang_times_the_wide_decode_points_on_builds_of_their_own():
    """Each wide batch's short contexts share a build and each point from 32768 on has its
    own, since collect.py checkpoints per build; the regular decode build keeps its points."""
    rows = [row for row in plan("qwen38_module", "sglang", 103).rows if row[:2] == ["qsa", "generation"]]
    key = ["qsa", "generation", "target", 1, "fp8", "bfloat16", "none", FP8]
    (regular,) = [row for row in rows if row[:8] == key and row[8][0] == [1, 0, 512]]
    assert not {batch for batch, _p, _x in regular[8]} & set(WIDE_DECODE_BATCHES)
    wide = [row for row in rows if row[:8] == key and row[8][0][0] in WIDE_DECODE_BATCHES]
    assert len(regular[8]) == 154
    builds = {(row[8][0][0], tuple(x for _b, _p, x in row[8])) for row in wide}
    short = tuple(x for x in WIDE_KV_LENGTHS if x < 32768)
    assert builds == {(batch, xs) for batch in WIDE_DECODE_BATCHES for xs in (short, (32768,), (65536,), (131072,))}
    assert all(len({batch for batch, _p, _x in row[8]}) == 1 for row in wide)
    # One case filter per wide batch, on the rows' first point, selects the wide builds alone.
    filters = [f"'bfloat16', 'none', '{FP8}', [[{batch}, 0, " for batch in WIDE_DECODE_BATCHES]
    selected = [row for row in rows if any(fragment in str(row) for fragment in filters)]
    assert selected == wide and sum(len(row[8]) for row in selected) == 52


def test_the_wide_key_takes_the_regular_batches_past_the_kv_budget_on_builds_of_their_own():
    """On the declared key, the regular batches also take the contexts the decode KV-token
    budget leaves out, up to 131072, each point in a build of its own; no other key does."""
    op_plan = plan("qwen38_module", "sglang", 103)
    beyond = [
        case
        for case in op_plan.cases
        if (case.component, case.phase) == ("qsa", "generation")
        and case.batch_size not in WIDE_DECODE_BATCHES
        and case.batch_size * case.x > 4194304
    ]
    assert {(case.tp_size, case.kv_cache_dtype, case.indexer_dtype) for case in beyond} == {WIDE_KEY}
    points = sorted((case.batch_size, case.x) for case in beyond)
    assert points == [(40, 131072), (48, 131072), (64, 131072), (96, 65536), (96, 131072), (128, 65536), (128, 131072)]
    key = ["qsa", "generation", "target", 1, "fp8", "bfloat16", "none", FP8]
    solo = [row[8] for row in op_plan.rows if row[:8] == key and len(row[8]) == 1 and row[8][0][0] < 192]
    assert sorted((batch, x) for ((batch, _p, x),) in solo) == points


def test_wide_decode_batches_may_not_repeat_a_decode_batch():
    from collector.op_plans import _qwen38_wide_decode_batches

    with pytest.raises(ValueError, match=r"repeat decode batch sizes \[128\]"):
        _qwen38_wide_decode_batches({"qsa_generation_batch_sizes": [64, 128], "qsa_generation_wide_batch_sizes": [128]})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("qsa_generation_wide_tp_sizes", [8]),
        ("qsa_generation_wide_kv_cache_dtypes", ["fp8_e5m2"]),
        ("qsa_generation_wide_indexer_dtypes", ["float16"]),
    ],
)
def test_a_wide_decode_key_outside_the_decode_rows_raises(field, value):
    from collector.op_plans import _qwen38_wide_decode_keys

    sweep = {
        "kv_cache_dtypes": ["bfloat16", "fp8"],
        "indexer_dtypes": ["bfloat16", "fp8_e4m3"],
        "qsa_generation_wide_tp_sizes": [1],
        "qsa_generation_wide_kv_cache_dtypes": ["fp8"],
        "qsa_generation_wide_indexer_dtypes": ["bfloat16"],
    }
    assert _qwen38_wide_decode_keys(sweep, [1, 2, 4]) == {(1, "fp8", "bfloat16")}
    with pytest.raises(ValueError, match=f"{field} .* must be among the decode rows'"):
        _qwen38_wide_decode_keys({**sweep, field: value}, [1, 2, 4])


VERIFY_BATCHES = tuple(range(1, 17))
VERIFY_KV_LENGTHS = (16384, 32768, 65536, 98304, 131072, 196608, 262144)


@pytest.mark.parametrize("sm", [90, 100, 103])
def test_qsa_verify_cases_time_every_request_count_to_16_at_each_context(monkeypatch, sm):
    decode_keys = {
        (case.tp_size, case.kv_cache_dtype, case.indexer_dtype)
        for case in _module_cases(sm)
        if (case.component, case.phase) == ("qsa", "generation")
    }
    verify = [case for case in _verify_plan(monkeypatch, sm).cases if case.phase == "verify"]
    assert {case.component for case in verify} == {"qsa"}
    assert {case.role for case in verify} == {"target"}
    by_key = Counter((case.tp_size, case.kv_cache_dtype, case.indexer_dtype) for case in verify)
    # Every TP shard, KV dtype and indexer dtype the decode rows declare, 16 x 7 points each.
    assert set(by_key) == decode_keys
    assert {tp for tp, _kv, _indexer in by_key} == {1, 2, 4}
    assert set(by_key.values()) == {16 * 7}
    for key in by_key:
        points = {
            (case.batch_size, case.prefix, case.x)
            for case in verify
            if (case.tp_size, case.kv_cache_dtype, case.indexer_dtype) == key
        }
        # q_len 4 (NEXTN, 3 draft steps): x - 4 cached tokens, the last draft token attends x.
        assert points == {(batch, x - 4, x) for batch in VERIFY_BATCHES for x in VERIFY_KV_LENGTHS}


def test_qsa_verify_cases_are_distinct_from_decode_cases_and_unique(monkeypatch):
    cases = _verify_plan(monkeypatch).cases
    assert len(cases) == len(set(cases)) == len({str(case) for case in cases})
    # The persisted key of a verify row: (tp, dtypes, requests, q_len, x), one case each.
    verify_keys = Counter(
        (case.tp_size, case.kv_cache_dtype, case.indexer_dtype, case.batch_size, case.x - case.prefix, case.x)
        for case in cases
        if case.phase == "verify"
    )
    assert set(verify_keys.values()) == {1}


def _without_verify(sweep):
    return {
        **sweep,
        "qsa_verify_batch_sizes": [],
        "qsa_verify_kv_lengths": [],
        "qsa_verify_query_lengths": [],
    }


@pytest.mark.parametrize("sm", [90, 100, 103])
def test_verify_declarations_leave_the_prefill_decode_and_ple_plan_unchanged(monkeypatch, sm):
    import collector.op_plans as op_plans

    # The skip leaves out only the verify points: the plan is the rest of the unskipped one.
    default = plan("qwen38_module", "sglang", sm)
    with_verify = _verify_plan(monkeypatch, sm)
    assert [case for case in with_verify.cases if case.phase != "verify"] == default.cases
    assert [row for row in with_verify.rows if row[1] != "verify"] == default.rows
    declared = op_plans.get_base_common_case_values
    monkeypatch.setattr(op_plans, "get_base_common_case_values", lambda op: _without_verify(declared(op)))
    without_verify = plan("qwen38_module", "sglang", sm)

    assert not [case for case in without_verify.cases if case.phase == "verify"]
    assert [case for case in with_verify.cases if case.phase != "verify"] == without_verify.cases
    assert [row for row in with_verify.rows if row[1] != "verify"] == without_verify.rows


def test_sglang_verify_rows_hold_one_draft_width_each(monkeypatch):
    import collector.op_plans as op_plans

    rows = [row for row in _verify_plan(monkeypatch, 100).rows if row[1] == "verify"]
    assert len(rows) == 3 * 2 * 2
    for row in rows:
        assert {x - prefix for _batch, prefix, x in row[8]} == {4}
        assert len(row[8]) == 16 * 7
    # A second declared draft width (3: --speculative-num-steps 2) builds its own row.
    declared = op_plans.get_base_common_case_values
    monkeypatch.setattr(
        op_plans,
        "get_base_common_case_values",
        lambda op: {**declared(op), "qsa_verify_query_lengths": [3, 4]},
    )
    rows = [row for row in _verify_plan(monkeypatch, 100).rows if row[1] == "verify"]
    assert len(rows) == 2 * 3 * 2 * 2
    assert sorted(len({x - prefix for _batch, prefix, x in row[8]}) for row in rows) == [1] * len(rows)


def test_ple_rows_are_token_major():
    ple = [case for case in _module_cases() if case.component in ("ple", "ple_gather")]
    for case in ple:
        assert (case.kv_cache_dtype, case.indexer_dtype, case.ple_table_dtype) == ("none", "none", "float8_e4m3fn")
        assert case.prefix == 0
        if case.phase == "context":
            assert case.batch_size == 1
        else:
            assert case.x == 1
    # Every (component, phase, tp) key has one row per token count.
    keys = Counter((case.component, case.phase, case.tp_size, case.batch_size * case.x) for case in ple)
    assert set(keys.values()) == {1}
    assert {case.tp_size for case in ple if case.component == "ple"} == {1, 2, 4}
    assert {case.tp_size for case in ple if case.component == "ple_gather"} == {1}


@pytest.mark.parametrize(("sm", "fp8_indexer"), [(89, False), (90, True), (100, True), (103, True), (120, False)])
def test_fp8_indexer_cases_run_only_where_sglang_accepts_them(sm, fp8_indexer):
    dtypes = {case.indexer_dtype for case in _module_cases(sm) if case.component == "qsa"}
    assert ("fp8_e4m3" in dtypes) == fp8_indexer


def test_sglang_rows_time_every_case_once_on_one_build_per_key(monkeypatch):
    op_plan = _verify_plan(monkeypatch, 100)
    rows = op_plan.rows
    points = Counter()
    for component, phase, role, tp, kv, indexer, ple, model, row_points in rows:
        for batch, prefix, x in row_points:
            points[(component, phase, role, tp, kv, indexer, ple, batch, prefix, x, model)] += 1
    assert set(points.values()) == {1}
    assert len(points) == len(op_plan.cases)
    # A QSA prefill row holds one batch size, a verify row one draft width; a decode
    # group is its regular and its wide row, and a PLE row holds its whole group.
    for component, phase, *_rest, row_points in rows:
        if (component, phase) == ("qsa", "context"):
            assert len({batch for batch, _p, _x in row_points}) == 1
        if phase == "verify":
            assert len({x - prefix for _b, prefix, x in row_points}) == 1


# The QSA indexer kernel grid: rows past the 256 -> 16 CTA switch crossed with the
# (L_short, L_long) pairs, and a 32-row control below the switch at L_short 2048.
INDEXER_ROWS = (36, 40, 48, 64, 96, 128, 192, 256, 384, 512)
INDEXER_LONG = (8192, 32768, 65536, 131072, 196608, 262144)
INDEXER_PAIRS = (
    *((2048, long) for long in INDEXER_LONG),
    *((32768, long) for long in (32768, 65536, 131072, 196608, 262144)),
    *((131072, long) for long in (131072, 196608, 262144)),
)


@pytest.mark.parametrize("sm", [89, 90, 100, 103, 120])
def test_qsa_indexer_cases_are_the_declared_grid_and_its_control_on_every_sm(sm):
    cases = [case for case in _module_cases(sm) if case.component == "qsa_indexer"]
    # Every TP shard (the indexer is replicated across attention TP, so the size labels the
    # rank's row) and both KV-cache dtypes serving runs (labels: the kernel reads no KV cache).
    labels = {(tp, kv) for tp in (1, 2, 4) for kv in ("fp8", "bfloat16")}
    assert {
        (case.phase, case.role, case.tp_size, case.kv_cache_dtype, case.indexer_dtype, case.ple_table_dtype)
        for case in cases
    } == {("generation", "target", tp, kv, "bfloat16", "none") for tp, kv in labels}
    expected = {(rows, short, long) for rows in INDEXER_ROWS for short, long in INDEXER_PAIRS}
    expected |= {(32, 2048, long) for long in INDEXER_LONG}
    assert len(expected) == 146
    for tp, kv in labels:
        points = [
            (case.batch_size, case.prefix, case.x) for case in cases if (case.tp_size, case.kv_cache_dtype) == (tp, kv)
        ]
        assert len(points) == len(set(points)) == len(expected)
        assert set(points) == expected


@pytest.mark.parametrize("sm", [80, 86])
def test_qsa_indexer_cases_follow_the_fp8_kv_skip_where_sglang_has_no_fp8_kv_cache(sm):
    """The rows carry serving's KV-cache dtype as their label, so the entry that leaves
    FP8-KV cases out on SM80/86 leaves the FP8-labelled rows out too; no deployment there
    serves FP8 KV. The BF16-labelled rows stay."""
    cases = [case for case in _module_cases(sm) if case.component == "qsa_indexer"]
    assert cases
    assert {case.kv_cache_dtype for case in cases} == {"bfloat16"}
    assert "fp8" in {case.kv_cache_dtype for case in OP_PLANS["qwen38_module"].expand()}


def test_sglang_times_the_qsa_indexer_cases_in_one_row_per_label_shortest_requests_first():
    rows = [row for row in plan("qwen38_module", "sglang", 103).rows if row[0] == "qsa_indexer"]
    assert sorted(tuple(row[:8]) for row in rows) == sorted(
        ("qsa_indexer", "generation", "target", tp, kv, "bfloat16", "none", FP8)
        for tp in (1, 2, 4)
        for kv in ("fp8", "bfloat16")
    )
    for row in rows:
        assert len(row[8]) == 146
        shorts = [short for _rows, short, _long in row[8]]
        assert shorts == sorted(shorts)


@pytest.mark.parametrize("sm", [90, 100, 103])
def test_qsa_indexer_declarations_leave_the_other_components_unchanged(monkeypatch, sm):
    import collector.op_plans as op_plans

    default = plan("qwen38_module", "sglang", sm)
    declared = op_plans.get_base_common_case_values
    monkeypatch.setattr(op_plans, "get_base_common_case_values", lambda op: {**declared(op), "qsa_indexer_grids": []})
    without = plan("qwen38_module", "sglang", sm)
    assert not [case for case in without.cases if case.component == "qsa_indexer"]
    assert [case for case in default.cases if case.component != "qsa_indexer"] == without.cases
    assert [row for row in default.rows if row[0] != "qsa_indexer"] == without.rows


def test_a_qsa_indexer_pair_whose_short_request_is_the_longer_fails_loudly(monkeypatch):
    import collector.op_plans as op_plans

    declared = op_plans.get_base_common_case_values
    monkeypatch.setattr(
        op_plans,
        "get_base_common_case_values",
        lambda op: {**declared(op), "qsa_indexer_grids": [{"rows": [40], "length_pairs": [[8192, 2048]]}]},
    )
    with pytest.raises(ValueError, match="L_short <= L_long"):
        OP_PLANS["qwen38_module"].expand()


@pytest.mark.parametrize(
    ("sm", "dtype", "dispatches"),
    [
        (100, "bfloat16", ("auto", "flashinfer")),
        (103, "bfloat16", ("auto", "flashinfer")),
        (100, "float32", ("auto",)),
        (90, "float32", ("auto",)),
        (90, "bfloat16", ("auto",)),
        (120, "bfloat16", ("auto",)),
    ],
)
def test_sglang_gdn_prefill_adds_explicit_flashinfer_where_the_default_is_triton(sm, dtype, dispatches):
    op_plan = plan("gdn", "sglang", sm)
    by_case = dict(zip(op_plan.cases, op_plan.dispatches, strict=True))
    context = [case for case in _qwen38_gdn(op_plan.cases) if case.phase == "context" and case.mamba_ssm_dtype == dtype]
    assert context
    assert {by_case[case] for case in context} == {dispatches}


GATED_NORM_GENERATION = (1, 2, 3, 4, 6, 8, 9, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 80)
GATED_NORM_GENERATION += (96, 128, 160, 192, 256, 320, 384, 448, 512)
GATED_NORM_CONTEXT = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)


@pytest.mark.parametrize("sm", [90, 100, 103])
def test_gdn_gated_norm_cases_are_token_major_at_every_tp_shard(sm):
    """The GDN gated RMSNorm runs on the rank's value heads, so every TP shard is a key;
    a generation row is query tokens up to 512, a context row one prefill up to 16384."""
    cases = [case for case in _module_cases(sm) if case.component == "gdn_gated_norm"]
    assert {(case.role, case.kv_cache_dtype, case.indexer_dtype, case.ple_table_dtype) for case in cases} == {
        ("target", "none", "none", "none")
    }
    points: dict[tuple, list] = {}
    for case in cases:
        points.setdefault((case.phase, case.tp_size), []).append((case.batch_size, case.prefix, case.x))
    assert set(points) == {(phase, tp) for phase in ("context", "generation") for tp in (1, 2, 4)}
    for (phase, _tp), shape in points.items():
        expected = (
            [(1, 0, tokens) for tokens in GATED_NORM_CONTEXT]
            if phase == "context"
            else [(tokens, 0, 1) for tokens in GATED_NORM_GENERATION]
        )
        assert sorted(shape) == sorted(expected)


def test_sglang_times_each_gated_norm_shard_and_phase_in_one_row():
    rows = [row for row in plan("qwen38_module", "sglang", 100).rows if row[0] == "gdn_gated_norm"]
    assert sorted((row[1], row[3]) for row in rows) == sorted(
        (phase, tp) for phase in ("context", "generation") for tp in (1, 2, 4)
    )
    assert all(row[4:7] == ["none", "none", "none"] for row in rows)
