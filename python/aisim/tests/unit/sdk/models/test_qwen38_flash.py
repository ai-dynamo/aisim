# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8-Flash-Next graph, precision, MTP and memory contracts.

The Qwen checkpoints are gated under the Qwen Community License and are not
vendored; these tests write a synthetic config with the published geometry.
"""

import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aisim_core.data.default_systems import default_systems_path
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel, common
from aisim_core.sdk.config import ModelConfig
from aisim_core.sdk.models import get_model
from aisim_core.sdk.models.qwen38_flash import Qwen38FlashModel, ple_table_rows
from aisim_core.sdk.perf_database import get_database_view
from aisim_core.sdk.rust_engine_step import estimate_mixed_step_breakdown_with_rust

pytestmark = pytest.mark.unit

LAYERS = 48


def _text_config(**overrides):
    config = {
        "hidden_size": 2560,
        "num_hidden_layers": LAYERS,
        "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(LAYERS)],
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mamba_ssm_dtype": "float32",
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "hc_count": 4,
        "hc_lowrank": 320,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2560,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 20_000_000,
        "make_ngram_vocab_size_divisible_by": 128,
        "mtp_num_hidden_layers": 1,
        "mtp": {"layer_types": ["full_attention"], "num_hidden_layers": 1},
        "rms_norm_eps": 1e-6,
    }
    config.update(overrides)
    return config


VISION = {
    "depth": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 4,
    "out_hidden_size": 2560,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 2304,
    "hidden_act": "gelu_pytorch_tanh",
    "deepstack_visual_indexes": [],
}

FP8_QUANT = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "weight_block_size": [128, 128],
    "modules_to_not_convert": [
        "lm_head",
        "model.language_model.embed_tokens",
        *[f"model.language_model.layers.{i}.linear_attn.in_proj_qkv" for i in range(LAYERS)],
        *[f"model.language_model.layers.{i}.self_attn.q_proj" for i in range(LAYERS)],
        *[f"model.language_model.layers.{i}.mlp.shared_expert.gate_proj" for i in range(LAYERS)],
        *[f"model.language_model.layers.{i}.mlp.gate" for i in range(LAYERS)],
    ],
}

# Synthetic ModelOpt NVFP4 layout: experts quantized; attention, GDN, shared
# experts and the whole MTP head excluded.
NVFP4_RADIX_QUANT = {
    "quant_method": "modelopt",
    "quant_algo": "NVFP4",
    "config_groups": {"group_0": {"targets": ["Linear"]}},
    "ignore": ["mtp.*", "*.self_attn.*", "*.linear_attn.*", "*.mlp.shared_expert.*", "lm_head"],
}


@pytest.fixture
def checkpoint(tmp_path):
    def write(quant=FP8_QUANT, text=None, vision=VISION, name="ckpt", hf_quant=None):
        path = tmp_path / name
        path.mkdir()
        if hf_quant is not None:
            (path / "hf_quant_config.json").write_text(json.dumps(hf_quant))
        config = {
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "text_config": text or _text_config(),
        }
        if vision is not None:
            config["vision_config"] = vision
        if quant is not None:
            config["quantization_config"] = quant
        (path / "config.json").write_text(json.dumps(config))
        return str(path)

    return write


def build(path, tp=2, ep=1, nextn=0, **kwargs):
    moe_tp = tp // ep
    config = ModelConfig(tp_size=tp, moe_tp_size=moe_tp, moe_ep_size=ep, nextn=nextn, **kwargs)
    return get_model(path, config, "sglang")


def _specs(ops):
    return [json.loads(op._spec_json()) for op in ops]


def _kinds(ops, kind):
    return [spec[kind] for spec in _specs(ops) if kind in spec]


def test_fp8_checkpoint_graph_replaces_attention_norms_and_adds_modules(checkpoint):
    model = build(checkpoint(), tp=2)
    assert isinstance(model, Qwen38FlashModel)
    assert model.model_family == "QWEN38FLASH"
    names = {op._name for op in model.context_ops}
    for removed in ("context_attention", "context_qkv_gemm", "context_proj_gemm", "context_gdn_norm"):
        assert removed not in names
    assert not any(name.endswith("_ffn_norm") for name in names)
    (qsa,) = _kinds(model.context_ops, "Qwen38Qsa")
    assert qsa["scale_factor"] == 12 and qsa["is_context"] and qsa["role"] == "target"
    assert (qsa["num_heads"], qsa["num_kv_heads"], qsa["head_dim"], qsa["tp_size"]) == (24, 2, 256, 2)
    assert qsa["indexer_dtype"] == "bfloat16" and qsa["kv_cache_dtype"] == "bfloat16"
    # Routed experts FP8 block; everything the checkpoint excludes stays BF16.
    assert model.config.moe_quant_mode == common.MoEQuantMode.fp8_block
    assert model._projection_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    assert model._shared_expert_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    gdn = [op for op in model.context_ops if op._name.startswith("context_gdn_") and "GDN" in type(op).__name__]
    assert {op._mamba_ssm_dtype for op in gdn} == {"float32"}
    (ple,) = _kinds(model.context_ops, "Qwen38Ple")
    assert ple["placement"] == "pinned" and ple["table_dtype"] == "float8_e4m3fn"
    assert ple["table_rows"] == 320_001_536


def test_gdn_lanes_survive_the_qwen38_graph_rewrite(checkpoint):
    """The QSA/HC/PLE rewrite keeps Qwen3.5's GDN ops and their SGLang lanes."""

    def gdn_lanes(model):
        lanes = {"context": [], "generation": []}

        def walk(spec):
            if isinstance(spec, dict):
                if isinstance(spec.get("Gdn"), dict):
                    lanes[spec["Gdn"]["phase"]].append(spec["Gdn"]["linear_attention_backend"])
                for child in spec.values():
                    walk(child)
            elif isinstance(spec, list):
                for child in spec:
                    walk(child)

        walk(_specs([*model.context_ops, *model.generation_ops]))
        return lanes

    path = checkpoint()
    lanes = gdn_lanes(
        build(
            path,
            tp=2,
            nextn=1,
            linear_attention_prefill_backend="flashinfer",
            linear_attention_decode_backend="triton",
        )
    )
    assert lanes == {"context": ["flashinfer", "flashinfer"], "generation": ["triton", "triton"]}
    assert gdn_lanes(build(path, tp=2)) == {"context": [None, None], "generation": [None, None]}


def test_hyper_connection_sites_follow_norm_fusion(checkpoint):
    path = checkpoint()
    fused = Counter()
    for spec in _kinds(build(path, tp=2, ep=1).generation_ops, "Qwen38Hc"):
        fused[spec["role"]] += spec["scale_factor"]
    # 2 reads and 2 writes per layer plus the final mix. The stack's first
    # read and the PLE layer's attention read are not prenormalized, and the
    # write before the PLE layer hands no norm on.
    assert fused == {
        "mix": 2,
        "mix_prenormed": 2 * LAYERS - 1,
        "combine": 1,
        "combine_and_normalize": 2 * LAYERS - 1,
    }
    unfused = Counter()
    for spec in _kinds(build(path, tp=2, ep=2).generation_ops, "Qwen38Hc"):
        unfused[spec["role"]] += spec["scale_factor"]
    assert unfused == {"mix": 2 * LAYERS + 1, "combine": 2 * LAYERS}


def test_mtp_draft_ops_price_extend_and_decodes_explicitly(checkpoint):
    model = build(checkpoint(), tp=2, nextn=3)
    # No uniform Qwen3.5 layer scaling.
    (qsa,) = [s for s in _kinds(model.generation_ops, "Qwen38Qsa") if s["name"] == "generation_qsa"]
    assert qsa["scale_factor"] == 12
    draft = [spec for spec in _specs(model.generation_ops) if json.dumps(spec).count('"draft_mtp_') > 0]
    extend_qsa = [s["Qwen38Qsa"] for s in draft if "Qwen38Qsa" in s]
    assert extend_qsa == [dict(extend_qsa[0], role="target", scale_factor=1.0)]
    decodes = [s["TokenScale"] for s in draft if "TokenScale" in s and "Qwen38Qsa" in s["TokenScale"]["op"]]
    (decode,) = decodes
    assert (decode["numerator"], decode["denominator"]) == (1, 4)
    assert decode["op"]["Qwen38Qsa"]["role"] == "mtp_draft"
    assert decode["op"]["Qwen38Qsa"]["scale_factor"] == 2
    # The MTP experts of the FP8 checkpoint are FP8 block (the routed MoE
    # sits inside the decode shared/routed overlap).
    assert model._mtp_moe_quant == common.MoEQuantMode.fp8_block
    overlap = [op for op in model.generation_ops if op._name == "draft_mtp_extend_moe_overlap"]
    assert len(overlap) == 1 and '"quant_mode":"fp8_block"' in overlap[0]._spec_json().replace(" ", "")
    # Draft prefill extends over the prompt.
    assert any(op._name == "draft_mtp_prefill_qsa" for op in model.context_ops)


@pytest.mark.parametrize("nextn", [0, 1, 3])
def test_target_qsa_calls_carry_their_query_tokens_per_request(checkpoint, nextn):
    """With MTP every target decode is a verify of nextn + 1 tokens per request, and the
    draft extend runs the same width; the draft decodes and every prefill run one per
    request (decode) or their own extend (prefill)."""
    model = build(checkpoint(), tp=2, nextn=nextn)
    width = {s["name"]: s["query_tokens"] for s in _kinds(model.generation_ops, "Qwen38Qsa")}
    assert width.pop("generation_qsa") == nextn + 1
    if nextn:
        assert width == {"draft_mtp_extend_qsa": nextn + 1}
    else:
        assert width == {}
    decodes = [s["TokenScale"]["op"] for s in _specs(model.generation_ops) if "TokenScale" in s]
    assert [op["Qwen38Qsa"]["query_tokens"] for op in decodes if "Qwen38Qsa" in op] == ([1] if nextn > 1 else [])
    assert {s["query_tokens"] for s in _kinds(model.context_ops, "Qwen38Qsa")} == {1}


def _qsa_systems_root(tmp_path, qsa, verify_rows):
    """The default systems root with a synthetic H200 Qwen3.8 module table for the ``qsa``
    op's key: decode rows at the packed batches 32 and 40 and contexts 8192 and 65536, and
    with ``verify_rows`` target-verify rows (4 query tokens per request) at 8 and 10
    requests whose last query token attends the context plus 3 drafts."""
    default = Path(default_systems_path())
    root = tmp_path / "systems"
    root.mkdir()
    for entry in default.iterdir():
        if entry.name != "data":
            (root / entry.name).symlink_to(entry)
    data = root / "data/h200_sxm"
    data.mkdir(parents=True)
    for entry in (default / "data/h200_sxm").iterdir():
        if entry.name != "qwen38":
            (data / entry.name).symlink_to(entry)
    rows = [
        ("generation", 32, 0, 8192, 1, 0.135),
        ("generation", 32, 0, 65536, 1, 0.189),
        ("generation", 40, 0, 8192, 1, 0.150),
        ("generation", 40, 0, 65536, 1, 0.240),
    ]
    if verify_rows:
        rows += [
            ("verify", 8, 8191, 8195, 4, 0.30),
            ("verify", 8, 65535, 65539, 4, 0.40),
            ("verify", 10, 8191, 8195, 4, 0.35),
            ("verify", 10, 65535, 65539, 4, 0.70),
        ]
    n = len(rows)
    key = {
        name: [qsa[name]] * n
        for name in (
            "tp_size",
            "hidden_size",
            "num_heads",
            "num_kv_heads",
            "head_dim",
            "indexer_n_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
            "indexer_dtype",
        )
    }
    directory = root / "data/h200_sxm/qwen38/sglang/0.5.23"
    directory.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "kernel_source": ["fixture"] * n,
                "architecture": ["Qwen4ExpForConditionalGeneration"] * n,
                "component": ["qsa"] * n,
                "phase": [row[0] for row in rows],
                "role": ["target"] * n,
                **key,
                "kv_cache_dtype": [qsa["kv_cache_dtype"].lower()] * n,
                "ple_table_dtype": ["none"] * n,
                "batch_size": [row[1] for row in rows],
                "prefix": [row[2] for row in rows],
                "x": [row[3] for row in rows],
                "seq_len": [row[4] for row in rows],
                "used_cuda_graph": [True] * n,
                "measurement_scope": ["local_compute"] * n,
                "latency": [row[5] for row in rows],
            }
        ),
        directory / "qwen38_module_perf.parquet",
    )
    return root


def _verify_step(lengths, lists):
    """A decode-only rank of ``lengths`` requests (each including the current token) at
    MTP nextn 3, in the packed operation-graph convention: 4 requests per request at the
    integer mean context, and with ``lists`` each request's past KV once per verified token."""
    requests = 4 * len(lengths)
    scheduled = {
        "num_decode_requests": requests,
        "sum_decode_kv_tokens": requests * (sum(lengths) // len(lengths)),
    }
    if lists:
        scheduled["extend_lengths"] = [1] * requests
        scheduled["past_kv_lengths"] = [length - 1 for length in lengths for _ in range(4)]
    return {"version": 1, "scheduled_requests": scheduled}


@pytest.mark.parametrize("verify_rows", [False, True])
def test_verify_qsa_reads_the_longest_request_past_the_indexer_switch(checkpoint, tmp_path, verify_rows):
    """H200's indexer runs 16 CTAs per query row from 33 rows (132 SMs): an MTP verify of
    10 requests (40 rows) lasts as long as its longest request, 8 requests (32 rows) cost
    their total work. With per-request lengths the target verify and the draft extend
    read the longest context past the switch; with totals only they keep the mean,
    labeled estimated. Without verify rows they read the decode rows at all 40 rows
    (estimated); with them, the verify rows at 10 requests and context + 3."""
    path = checkpoint()
    model = build(path, tp=2, nextn=3)
    (qsa,) = [s for s in _kinds(model.generation_ops, "Qwen38Qsa") if s["name"] == "generation_qsa"]
    root = _qsa_systems_root(tmp_path, qsa, verify_rows)
    config = ForwardPassPerfModelConfig(
        model=path,
        system="h200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        worker_type="aggregated",
        tp=2,
        moe_tp_size=2,
        moe_ep_size=1,
        nextn=3,
        database_mode="HYBRID",
        estimation_mode="op_level",
        fallback_policy="deny",
        systems_paths=(str(root),),
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:

        def priced(lengths, lists):
            detail = estimator.estimate_forward_pass_detailed([_verify_step(lengths, lists)])
            (rank,) = detail["ranks"]
            return detail["latency_ms"], {o["name"]: (o["latency_ms"], o["source"]) for o in rank["operations"]}

        layers = {"generation_qsa": qsa["scale_factor"], "draft_mtp_extend_qsa": 1.0}
        # 10 requests: mean context 8192 (81920 / 10), longest 65536.
        past_switch = [65536, 1824] + [1820] * 8
        # 8 requests: mean 8192 (65536 / 8), longest 32769.
        below_switch = [32769] + [4681] * 7
        longest_ms, longest = priced(past_switch, lists=True)
        mean_ms, mean = priced(past_switch, lists=False)
        below_ms, below = priced(below_switch, lists=True)
        below_totals_ms, below_totals = priced(below_switch, lists=False)
        own = "silicon" if verify_rows else "estimated"
        at = {
            # (longest past the switch, mean past the switch, mean below it), per layer.
            False: (0.240, 0.150, 0.135),
            True: (0.70, 0.35, 0.30),
        }[verify_rows]
        for name, count in layers.items():
            assert longest[name] == (pytest.approx(at[0] * count), own)
            assert mean[name] == (pytest.approx(at[1] * count), "estimated")
            assert below[name] == below_totals[name] == (pytest.approx(at[2] * count), own)
        # Nothing else moves: the draft decode reads its budget-sized selection.
        for name in set(longest) - set(layers):
            assert longest[name] == mean[name]
        assert longest_ms - mean_ms == pytest.approx((at[0] - at[1]) * sum(layers.values()))
        assert below_ms == below_totals_ms
        assert estimator.estimate_forward_pass_time_ms([_verify_step(past_switch, True)]) == pytest.approx(longest_ms)
    finally:
        estimator.close()


@pytest.mark.parametrize(("model", "nextn"), [("Qwen/Qwen3-8B", 0), ("Qwen/Qwen3-8B", 3)])
def test_other_models_ignore_per_request_lengths(model, nextn):
    """Only the Qwen3.8 QSA reads per-request contexts: another model's estimate is the
    same with and without ``past_kv_lengths``, past any CTA switch."""
    config = ForwardPassPerfModelConfig(
        model=model,
        system="h200_sxm",
        backend="sglang",
        worker_type="aggregated",
        nextn=nextn,
        database_mode="SOL",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        width = nextn + 1
        for lengths in ([4096] * 8, [1024] * 63 + [131072]):
            requests = width * len(lengths)
            totals = {
                "num_decode_requests": requests,
                "sum_decode_kv_tokens": requests * (sum(lengths) // len(lengths)),
            }
            lists = totals | {
                "extend_lengths": [1] * requests,
                "past_kv_lengths": [length - 1 for length in lengths for _ in range(width)],
            }
            steps = [[{"version": 1, "scheduled_requests": scheduled}] for scheduled in (totals, lists)]
            assert estimator.estimate_forward_pass_detailed(steps[0]) == estimator.estimate_forward_pass_detailed(
                steps[1]
            )
            assert estimator.estimate_forward_pass_time_ms(steps[0]) == estimator.estimate_forward_pass_time_ms(
                steps[1]
            )
    finally:
        estimator.close()


@pytest.mark.parametrize(("nextn", "kernels"), [(3, 26), (1, 8)])
@pytest.mark.parametrize(("database_mode", "per_kernel_ms"), [("HYBRID", 3e-3), ("SOL", 0.0)])
def test_mtp_draft_graphs_price_their_framework_kernels(checkpoint, nextn, kernels, database_mode, per_kernel_ms):
    """The draft graphs' framework kernels are memory ops of no payload: each costs
    the system's constant latency (3 us in b200_sxm.yaml) at every batch, and nothing
    under SOL. Only the decode round runs them: the draft extend's (without draft
    decodes, nextn 1, SGLang skips the 18 that capture the top-k rows) and 8 per draft
    decode (nextn - 1 of them)."""
    path = checkpoint()
    model = build(path, tp=2, nextn=nextn)
    (glue,) = [s for s in _kinds(model.generation_ops, "Elementwise") if s["name"] == "draft_mtp_extend_glue"]
    assert glue["scale_factor"] == kernels
    assert glue["bytes_per_token"] == 0
    decode_glue = [s for s in _kinds(model.generation_ops, "Elementwise") if s["name"] == "draft_mtp_decode_glue"]
    decode_kernels = 8 * (nextn - 1)
    expected = [(decode_kernels, 0)] if decode_kernels else []
    assert [(s["scale_factor"], s["bytes_per_token"]) for s in decode_glue] == expected
    assert not any("glue" in op._name for op in model.context_ops)
    assert not any("glue" in op._name for op in build(checkpoint(name="plain"), tp=2, nextn=0).generation_ops)
    config = ForwardPassPerfModelConfig(
        model=path,
        system="b200_sxm",
        backend="sglang",
        worker_type="aggregated",
        tp=2,
        moe_tp_size=2,
        moe_ep_size=1,
        nextn=nextn,
        database_mode=database_mode,
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        for batch in (1, 8):
            step = {
                "version": 1,
                "scheduled_requests": {
                    "num_prefill_requests": 0,
                    "sum_prefill_tokens": 0,
                    "var_prefill_length": 0.0,
                    "sum_prefill_kv_tokens": 0,
                    "num_decode_requests": (nextn + 1) * batch,
                    "sum_decode_kv_tokens": (nextn + 1) * batch * 4096,
                    "var_decode_kv_tokens": 0.0,
                },
            }
            detail = estimator.estimate_forward_pass_detailed([step])
            operations = detail["ranks"][detail["max_rank"]]["operations"]
            latency = {o["name"]: o["latency_ms"] for o in operations}
            assert latency["draft_mtp_extend_glue"] == pytest.approx(kernels * per_kernel_ms)
            assert latency.get("draft_mtp_decode_glue", 0.0) == pytest.approx(decode_kernels * per_kernel_ms)
    finally:
        estimator.close()


@pytest.mark.parametrize(("tp", "host_ms"), [(1, 1511 * 20.7e-3), (2, 1632 * 22.7e-3), (4, 0.0)])
def test_prefill_host_floor_combines_with_the_gpu_time(checkpoint, tp, host_ms):
    """SGLang's eager prefill is host-bound when short: the last context op is a host
    floor H (launches x host time per launch, measured for b200_sxm TP1 and TP2, not TP4),
    and the step is max(G + 0.162 H, H) of the other ops' time G. Only MTP
    prefills carry it (the launch counts were measured with MTP on)."""
    path = checkpoint()
    model = build(path, tp=tp, nextn=3)
    assert json.loads(model.context_ops[-1]._spec_json()) == {
        "Qwen38PrefillHost": {"name": "context_host_launch", "tp_size": tp, "moe_ep_size": 1}
    }
    plain = build(checkpoint(name="plain"), tp=tp, nextn=0)
    assert not any(op._name == "context_host_launch" for op in plain.context_ops)
    config = ForwardPassPerfModelConfig(
        model=path,
        system="b200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        worker_type="aggregated",
        tp=tp,
        moe_tp_size=tp,
        moe_ep_size=1,
        nextn=3,
        database_mode="HYBRID",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        step = {
            "version": 1,
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": 64,
                "var_prefill_length": 0.0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
                "var_decode_kv_tokens": 0.0,
            },
        }
        detail = estimator.estimate_forward_pass_detailed([step])
        operations = detail["ranks"][detail["max_rank"]]["operations"]
        assert operations[-1]["name"] == "context_host_launch"
        gpu = sum(o["latency_ms"] for o in operations[:-1])
        step_ms = max(gpu + 0.162 * host_ms, host_ms)
        assert operations[-1]["latency_ms"] == pytest.approx(step_ms - gpu)
        assert estimator.estimate_forward_pass_time_ms([step]) == pytest.approx(step_ms)
    finally:
        estimator.close()
    # The agg estimator composes its prefill steps here, with and without decode
    # requests. Both pay the floor of the prefill, computed on the prefill-only GPU
    # time (SGLang MTP runs the eager prefill and the graphed decode apart), so a
    # decode request never removes it.
    database = get_database_view("b200_sxm", "sglang", "0.5.23", database_mode="HYBRID")
    mixed = {
        gen: estimate_mixed_step_breakdown_with_rust(
            model, database, ctx_tokens=64, gen_tokens=gen, isl=64, osl=2, prefix=0
        )
        for gen in (0, 2)
    }
    floor = {gen: m["per_op_latency_ms"]["context_host_launch"] for gen, m in mixed.items()}
    gpu = mixed[0]["latency_ms"] - floor[0]
    assert floor[0] == pytest.approx(max(gpu + 0.162 * host_ms, host_ms) - gpu)
    assert floor[2] == pytest.approx(floor[0])
    assert mixed[2]["latency_ms"] > mixed[0]["latency_ms"]


@pytest.mark.parametrize(
    ("tp", "ctx", "isl", "host_ms"),
    [(2, 64, 256, 1632 * 22.7e-3), (1, 192, 96, 1511 * 20.7e-3)],
)
def test_composed_prefill_floor_follows_the_chunk_tokens_per_request(checkpoint, tp, ctx, isl, host_ms):
    """A chunked prefill (ctx < isl, host-bound here) and a step of two 96-token prefill
    requests (ctx > isl: 96 new tokens per request, below the 128-token switch although
    the step has 192) take the floor at min(ctx, isl - prefix) new tokens per request;
    decode work never changes the share, even when the prefill is host-bound."""
    model = build(checkpoint(), tp=tp, nextn=3)
    database = get_database_view("b200_sxm", "sglang", "0.5.23", database_mode="HYBRID")
    shares = []
    for gen in (0, 3):
        step = estimate_mixed_step_breakdown_with_rust(
            model, database, ctx_tokens=ctx, gen_tokens=gen, isl=isl, osl=2, prefix=0
        )
        shares.append(step["per_op_latency_ms"]["context_host_launch"])
        if gen == 0:
            gpu = step["latency_ms"] - shares[0]
    assert shares[0] == pytest.approx(max(gpu + 0.162 * host_ms, host_ms) - gpu)
    assert shares[1] == pytest.approx(shares[0])


def test_forward_pass_mixed_rank_prices_no_floor(checkpoint):
    """SGLang MTP never schedules a rank that mixes prefill and decode, so the forward-pass
    estimator prices none there (the agg estimator's composed steps do)."""
    config = ForwardPassPerfModelConfig(
        model=checkpoint(),
        system="b200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        worker_type="aggregated",
        tp=1,
        moe_tp_size=1,
        moe_ep_size=1,
        nextn=3,
        database_mode="HYBRID",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        step = {
            "version": 1,
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": 64,
                "var_prefill_length": 0.0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 4,
                "sum_decode_kv_tokens": 4 * 4096,
                "var_decode_kv_tokens": 0.0,
            },
        }
        detail = estimator.estimate_forward_pass_detailed([step])
        latency = {o["name"]: o["latency_ms"] for o in detail["ranks"][detail["max_rank"]]["operations"]}
        assert latency["context_host_launch"] == 0.0
    finally:
        estimator.close()


@pytest.mark.parametrize(("tokens", "launches"), [(127, 1511), (128, 1695)])
def test_prefill_host_floor_switches_launch_count_at_128_new_tokens(checkpoint, tokens, launches):
    config = ForwardPassPerfModelConfig(
        model=checkpoint(),
        system="b200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        worker_type="aggregated",
        tp=1,
        moe_tp_size=1,
        moe_ep_size=1,
        nextn=3,
        database_mode="HYBRID",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    estimator = RustForwardPassPerfModel.best_available(config)
    try:
        step = {
            "version": 1,
            "scheduled_requests": {
                "num_prefill_requests": 1,
                "sum_prefill_tokens": tokens,
                "var_prefill_length": 0.0,
                "sum_prefill_kv_tokens": 0,
                "num_decode_requests": 0,
                "sum_decode_kv_tokens": 0,
                "var_decode_kv_tokens": 0.0,
            },
        }
        detail = estimator.estimate_forward_pass_detailed([step])
        operations = detail["ranks"][detail["max_rank"]]["operations"]
        gpu = sum(o["latency_ms"] for o in operations[:-1])
        host_ms = launches * 20.7e-3
        assert operations[-1]["latency_ms"] == pytest.approx(max(gpu + 0.162 * host_ms, host_ms) - gpu)
    finally:
        estimator.close()


def test_radixark_nvfp4_keeps_mtp_experts_bf16(checkpoint):
    text = _text_config(ple_embedding_dtype="float8_e4m3fn")
    model = build(checkpoint(quant=NVFP4_RADIX_QUANT, text=text), tp=1, nextn=3)
    assert model.config.moe_quant_mode == common.MoEQuantMode.nvfp4
    assert model._mtp_moe_quant == common.MoEQuantMode.bfloat16
    assert model._projection_gemm_quant_mode == common.GEMMQuantMode.bfloat16
    (ple,) = _kinds(model.context_ops, "Qwen38Ple")
    assert ple["table_dtype"] == "float8_e4m3fn"


_NVIDIA_EXPERTS = [f"model.language_model.layers.{i}.mlp.experts" for i in range(LAYERS)]

# Synthetic nvidia ModelOpt MIXED_PRECISION layout: routed experts NVFP4, MTP
# experts block FP8. config.json names the MTP block-FP8 algorithm FP8_PB_WO
# and hf_quant_config.json FP8_BLOCK_SCALES, as the published checkpoint does.
NVFP4_NVIDIA_QUANT = {
    "quant_method": "modelopt",
    "quant_algo": "MIXED_PRECISION",
    "config_groups": {
        "group_0": {
            "weights": {"num_bits": 4, "type": "float", "group_size": 16},
            "input_activations": {"num_bits": 4, "type": "float", "group_size": 16},
            "targets": _NVIDIA_EXPERTS,
        },
        "group_1": {
            "weights": {"num_bits": 8, "type": "float", "group_size": 128},
            "input_activations": {"num_bits": 8, "type": "float", "group_size": 128, "dynamic": True},
            "targets": ["mtp.layers.0.mlp.experts"],
        },
    },
    "quantized_layers": {
        **{target: {"quant_algo": "NVFP4", "group_size": 16} for target in _NVIDIA_EXPERTS},
        "mtp.layers.0.mlp.experts": {"quant_algo": "FP8_PB_WO", "group_size": 128},
    },
}
NVFP4_NVIDIA_HF_QUANT = {
    "producer": {"name": "modelopt"},
    "quantization": {
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "quantized_layers": {
            **{target: {"quant_algo": "NVFP4", "group_size": 16} for target in _NVIDIA_EXPERTS},
            "mtp.layers.0.mlp.experts": {"quant_algo": "FP8_BLOCK_SCALES", "group_size": 128},
        },
    },
}


@pytest.mark.parametrize("hf_quant", [NVFP4_NVIDIA_HF_QUANT, None], ids=["both_files", "config_only"])
def test_nvidia_nvfp4_reads_both_block_fp8_names_for_mtp_experts(checkpoint, hf_quant):
    # SGLang's _BLOCK_FP8_ALGOS treats FP8_PB_WO and FP8_BLOCK_SCALES as one
    # layout, so the two files agree rather than conflict, and config.json's
    # FP8_PB_WO alone (SGLang reads it without hf_quant_config.json) is block FP8.
    path = checkpoint(quant=NVFP4_NVIDIA_QUANT, hf_quant=hf_quant)
    model = build(path, tp=1, nextn=3)
    assert model.config.moe_quant_mode == common.MoEQuantMode.nvfp4
    assert model._mtp_moe_quant == common.MoEQuantMode.fp8_block
    assert model._projection_gemm_quant_mode == common.GEMMQuantMode.bfloat16


@pytest.mark.parametrize(
    ("tp", "nextn", "kv", "expected"),
    [
        # SGLang at TP1 with MTP on and an FP8 cache: 13 layers (12 QSA + the MTP
        # layer), each with full K/V (2 x 2 KV heads x 256 x 1 B = 1,024, the 13,312
        # B/token of the KV host pool) and one replicated BF16 compressed indexer key
        # per 4 tokens (1 head x 128 x 2 B / 4 = 64, the indexer host pool).
        (1, 3, "fp8", 13 * (1024 + 64)),
        (1, 0, "fp8", 12 * (1024 + 64)),
        (1, 3, "bfloat16", 13 * (2048 + 64)),
        # TP2 and TP4 shard the two KV heads to one per rank; the indexer is replicated.
        (2, 3, "fp8", 13 * (512 + 64)),
        (4, 3, "fp8", 13 * (512 + 64)),
    ],
)
def test_kv_bytes_per_token_counts_only_the_qsa_and_mtp_layers(checkpoint, tp, nextn, kv, expected):
    # GDN and PLE state are per-request pools, so the 36 GDN layers carry no per-token
    # bytes (48 layers of K/V alone would read 49,152 B at TP1 FP8). The value matches
    # the model's own per-token QSA accounting.
    from aisim.capacity import estimate_kv_bytes_per_token

    path = checkpoint()
    value = estimate_kv_bytes_per_token(
        path, tp_size=tp, pp_size=1, kvcache_quant_mode=kv, backend="sglang", backend_version="0.5.23", nextn=nextn
    )
    assert value == expected
    model = build(path, tp=tp, ep=1, nextn=nextn, kvcache_quant_mode=common.KVCacheQuantMode[kv])
    assert model._qsa_kv_bytes_per_token() == expected


def test_kv_and_state_memory(checkpoint):
    model = build(checkpoint(), tp=2)
    # 12 QSA layers x (2 x 1 KV head x 256 x 2 B + 128 x 2 B / 4).
    assert model._qsa_kv_bytes_per_token() == 12 * (1024 + 64)
    assert model.get_kvcache_bytes_per_sequence(1000) - model.get_kvcache_bytes_per_sequence(0) == 1000 * 13056
    with_mtp = build(checkpoint(name="mtp"), tp=2, nextn=3)
    assert with_mtp._qsa_kv_bytes_per_token() == 13 * (1024 + 64)
    # GDN state: 36 layers x (24 v heads x 128 x 128 x 4 B + conv (2*2048+6144)/2 x 3 x 2 B).
    gdn = 36 * (24 * 128 * 128 * 4 + (2 * 2048 + 6144) // 2 * 3 * 2)
    assert model._gdn_state_bytes_per_request() == gdn
    # PLE conv state: 4 x 2560 channels x 9 (conv 4, dilation 3) x 2 B + n-gram context.
    assert model._ple_state_bytes_per_request() == 4 * 2560 * 9 * 2 + 16
    # Pending QSA ring: ratio x (12 layers x 128 x 2 B + 3 x 8 B RoPE).
    assert model._qsa_state_bytes_per_request() == 4 * (12 * 128 * 2 + 24)


def test_pinned_ple_table_stays_off_device_and_vision_is_resident(checkpoint):
    model = build(checkpoint(), tp=2)
    table = (320_001_536 // 2) * 160  # FP8, 16 heads x 160 values per row
    assert model.ple_host_table_bytes() == table
    (ple,) = [op for op in model.context_ops if op._name == "context_ple_2"]
    assert ple.get_weights() < 1e8
    encoder = sum(op.get_weights() for op in model.encoder_ops)
    assert encoder > 0
    target = sum(op.get_weights() for op in model.context_ops)
    assert model.get_resident_weights_bytes() == pytest.approx(target + encoder)
    assert model.encoder_weights_resident


def test_ple_table_rows_follow_the_per_head_primes():
    cfg = common.Qwen38FlashConfig(
        layer_types=(),
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=48,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        ngram_vocab_size_base=100,
        heads_per_ngram=2,
        make_ngram_vocab_size_divisible_by=8,
    )
    # Primes after 99: 101, 103, 107, 109 | 113, 127, 131, 137.
    assert ple_table_rows(cfg, 0) == 424  # 420 padded to 8
    assert ple_table_rows(cfg, 1) == 512  # 508 padded to 8


def test_unsupported_topologies_fail_explicitly(checkpoint):
    path = checkpoint()
    with pytest.raises(NotImplementedError, match="SGLang"):
        get_model(path, ModelConfig(tp_size=2, moe_tp_size=2), "vllm")
    with pytest.raises(NotImplementedError, match="data-parallel"):
        get_model(path, ModelConfig(tp_size=1, attention_dp_size=2, moe_tp_size=1, moe_ep_size=2), "sglang")
    with pytest.raises(NotImplementedError, match="BF16"):
        build(path, tp=2, gemm_quant_mode=common.GEMMQuantMode.fp8_block)


@pytest.mark.parametrize("nextn", [0, 3])
def test_canonical_sol_constructor_prices_prefill_and_decode(checkpoint, nextn):
    config = ForwardPassPerfModelConfig(
        model=checkpoint(),
        system="b200_sxm",
        backend="sglang",
        worker_type="aggregated",
        tp=2,
        moe_tp_size=2,
        moe_ep_size=1,
        nextn=nextn,
        database_mode="SOL",
        estimation_mode="op_level",
        fallback_policy="deny",
    )
    model = RustForwardPassPerfModel.best_available(config)
    try:
        prefill = model.static_phase_latency(batch_size=1, input_tokens=4096, output_tokens=2, prefill=True)
        decode = model.static_phase_latency(batch_size=8, input_tokens=8192, output_tokens=2, prefill=False)
        assert prefill > 0 and decode > 0
    finally:
        model.close()


def test_ple_placement_follows_the_serving_config_attributes(checkpoint):
    resident = build(checkpoint(text=_text_config(ple_offload_embedding=False), name="resident"), tp=4, ep=4)
    pinned = build(checkpoint(name="pinned"), tp=4, ep=4)
    (ple,) = _kinds(resident.context_ops, "Qwen38Ple")
    assert ple["placement"] == "resident" and resident.ple_host_table_bytes() == 0
    table = pinned.ple_host_table_bytes()
    assert table == (320_001_536 // 4) * 160
    assert resident.get_resident_weights_bytes() - pinned.get_resident_weights_bytes() == pytest.approx(table)
    file_backed = build(checkpoint(text=_text_config(ple_offload_backend="file"), name="file"), tp=4, ep=4)
    assert _kinds(file_backed.context_ops, "Qwen38Ple")[0]["placement"] == "file"
    with pytest.raises(ValueError, match="ple_offload_backend"):
        build(checkpoint(text=_text_config(ple_offload_backend="dram"), name="bad"), tp=4, ep=4)


def test_bf16_state_from_config_reaches_gdn_ops(checkpoint):
    model = build(checkpoint(text=_text_config(mamba_ssm_dtype="bfloat16")), tp=1)
    gdn = [op for op in model.generation_ops if "GDN" in type(op).__name__]
    assert gdn and {op._mamba_ssm_dtype for op in gdn} == {"bfloat16"}
    # BF16 state halves the recurrent bytes: 36 x 48 x 128 x 128 x 2 B plus conv.
    assert model._gdn_state_bytes_per_request() == 36 * (48 * 128 * 128 * 2 + (2 * 2048 + 6144) * 3 * 2)


def test_mtp_weights_share_the_target_embedding_and_lm_head(checkpoint):
    path = checkpoint()
    base = build(path, tp=2)
    mtp = build(path, tp=2, nextn=3)
    draft = [op for op in mtp.context_ops if op._name.startswith("draft_")]
    head = [op for op in draft if op._name in ("draft_mtp_prefill_embedding", "draft_mtp_prefill_logits_gemm")]
    assert len(head) == 2 and all(op.get_weights() > 0 for op in head)
    own = sum(op.get_weights() for op in draft) - sum(op.get_weights() for op in head)
    assert mtp.get_resident_weights_bytes() - base.get_resident_weights_bytes() == pytest.approx(own)


def test_ple_gather_is_all_reduced_under_tensor_parallelism(checkpoint):
    path = checkpoint()
    assert not [op for op in build(path, tp=1).context_ops if op._name == "context_ple_2_ar"]
    (ar,) = [op for op in build(path, tp=2).context_ops if op._name == "context_ple_2_ar"]
    assert json.loads(ar._spec_json())["CustomAllReduce"]["tp_size"] == 2
