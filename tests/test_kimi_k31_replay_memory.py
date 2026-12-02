# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""K31 cache requirements survive public configuration and native replay.

The checkpoint extends the bundled K3 fixture, as the model unit tests do.
Manual state sizes below are synthetic scheduler inputs, not native vLLM
allocation measurements or automatic physical-state qualification.
"""

import json
from copy import deepcopy

import pytest

from aisim import _runtime
from aisim.compiler import prediction_to_replay_spec
from aisim.config import CorePredictionConfig
from aisim.runner import EngineReplayRunnerFactory
from aisim_core.sdk.utils import get_model_config_from_model_path

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]

# 24 replicated DSA layers, each with a 656-byte packed latent and a
# 128-byte FP8 index key plus one 4-byte scale. Fixed KDA state is additional.
TOKEN_BYTES = 18_912
BLOCK_BYTES = 64 * TOKEN_BYTES


@pytest.fixture
def k31_checkpoint(tmp_path):
    raw = deepcopy(get_model_config_from_model_path("moonshotai/Kimi-K3")["raw_config"])
    raw["architectures"] = ["KimiK31ForConditionalGeneration"]
    raw["model_type"] = "kimi_k31"
    raw["text_config"]["dsa_config"] = {
        "dsa_layers": list(raw["text_config"]["linear_attn_config"]["full_attn_layers"]),
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_num_heads": 32,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    }
    # No model-family substring in the path: the guard must use resolved
    # checkpoint/compiled architecture, not the caller's model name.
    checkpoint = tmp_path / "renamed-hybrid"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(raw))
    return str(checkpoint)


def _payload(checkpoint, *, state_bytes=None):
    cache = {
        "block_size": 64,
        "bytes_per_token": TOKEN_BYTES,
        "capacity": {"type": "fixed", "blocks": 64},
    }
    if state_bytes is not None:
        cache["state_cache"] = {"bytes_per_request": state_bytes}
    return {
        "engine": {
            "mode": "aggregated",
            "backend": "vllm",
            # Formula-only tests need a runtime identity, not operation tables.
            "backend_version": "0.32.0",
            "model": checkpoint,
            "hardware": "gb300",
            "context_length": 1024,
            "database_mode": "SOL",
            "kvcache_quant_mode": "fp8",
            "attention_backend": "flashmla",
            "workers": {
                "aggregated": {
                    "parallelism": {"tensor": 8, "moe_tensor": 1, "moe_expert": 8},
                    "timing": {"type": "default"},
                    "kv_cache": cache,
                }
            },
        },
        "traffic": {
            "source": {"type": "synthetic", "input_tokens": 32, "output_tokens": 2},
            "load": {"type": "concurrency", "concurrency": 1},
            "stop": {"requests": 2},
        },
    }


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("explicit_moe", [False, True])
def test_k31_compiler_auto_geometry_infers_unsharded_moe(k31_checkpoint, tp, explicit_moe):
    from aisim.compiler import _resolve_kv_bytes_per_token

    payload = _payload(k31_checkpoint)
    parallel = {"tensor": tp}
    if explicit_moe:
        parallel.update(moe_tensor=1, moe_expert=tp)
    payload["engine"]["workers"]["aggregated"]["parallelism"] = parallel
    config = CorePredictionConfig.model_validate(payload)
    # All 24 DSA layers retain the packed latent and index key on every TP rank.
    assert _resolve_kv_bytes_per_token(config.engine, config.engine.workers.aggregated, "auto", role="aggregated") == (
        TOKEN_BYTES
    )


def _saved_spec(payload):
    config = CorePredictionConfig.model_validate(payload)
    restored = CorePredictionConfig.model_validate_json(config.model_dump_json())
    return prediction_to_replay_spec(restored)


class _WireCapture:
    def run_replay_json(self, payload):
        self.payload = payload
        return json.dumps({"duration_ms": 1.0, "completed_requests": 0})


def _tune_regression(model):
    # Synthetic observations exercise resource admission, not prediction accuracy.
    model.tune_with_fpms(
        [
            [
                {
                    "version": 1,
                    "wall_time": 0.01 + index * 0.000001,
                    "scheduled_requests": {
                        "num_prefill_requests": int(index % 3 != 0),
                        "sum_prefill_tokens": 32 * (index + 1) if index % 3 != 0 else 0,
                        "num_decode_requests": 1 + index % 8 if index % 3 != 1 else 0,
                        "sum_decode_kv_tokens": 64 * (index + 1) if index % 3 != 1 else 0,
                    },
                }
            ]
            for index in range(240)
        ]
    )


def _fitted_replay_wire(tmp_path, metadata, *, backend="vllm", speculative=False):
    from aisim_core.sdk import RustForwardPassPerfModel

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(metadata))
    payload = _payload(str(checkpoint))
    engine = payload["engine"]
    engine.pop("attention_backend")
    engine.pop("kvcache_quant_mode")
    engine.update(
        backend=backend,
        backend_version="0.5.23" if backend == "sglang" else "0.32.0",
        estimation_mode="fpm_regression",
        fallback_policy="deny",
        estimator_config={"fpm_regression": {"fit": {"kind": "spline"}}},
    )
    if speculative:
        engine["speculation"] = {"kind": "mtp", "params": {"depth": 2}, "expected_accepted_tokens": 2}
    timing = _saved_spec(payload).backend_deployment.agg_engine_args["timing_model"]["config"]
    model = RustForwardPassPerfModel.best_available(timing)
    _tune_regression(model)
    saved = model.save_state_snapshot(tmp_path / "snapshot")
    engine.update(
        estimator_config=saved["estimator_config"],
        backend_version=saved["backend_version"],
        transfer_policy=saved["transfer_policy"],
    )
    capture = _WireCapture()
    EngineReplayRunnerFactory(runtime=capture).create(0).run(_saved_spec(payload))
    return json.loads(capture.payload)


@pytest.mark.parametrize("direct_native", [False, True])
@pytest.mark.parametrize("host_offload", [False, True])
def test_k31_replay_requires_state_even_with_fixed_token_geometry(k31_checkpoint, direct_native, host_offload):
    payload = _payload(k31_checkpoint)
    if host_offload:
        payload["engine"]["workers"]["aggregated"]["kv_cache"]["host_offload"] = {"num_host_blocks": 100}
    spec = _saved_spec(payload)
    if direct_native:
        capture = _WireCapture()
        EngineReplayRunnerFactory(runtime=capture).create(0).run(spec)
        # Actually execute the saved wire through Rust, bypassing the Python
        # materializer. The capture itself is not a validation result.
        with pytest.raises(RuntimeError, match="requires explicit state_cache geometry"):
            _runtime.run_replay_json(capture.payload)
    else:
        with pytest.raises(RuntimeError, match="requires explicit state_cache geometry"):
            EngineReplayRunnerFactory().create(0).run(spec)


def test_k31_explicit_manual_state_survives_reload_and_native_execution(k31_checkpoint):
    spec = _saved_spec(_payload(k31_checkpoint, state_bytes=2 * BLOCK_BYTES))
    args = spec.backend_deployment.agg_engine_args
    assert args["kv_cache_bytes_per_token"] == TOKEN_BYTES
    assert args["state_cache"] == {"bytes_per_request": 2 * BLOCK_BYTES}
    metrics = EngineReplayRunnerFactory().create(0).run(spec).metrics
    assert metrics["completed_requests"] == 2
    assert metrics["total_input_tokens"] == 64
    assert metrics["total_output_tokens"] == 4


@pytest.mark.parametrize("manual_state", [False, True])
@pytest.mark.parametrize(
    "invalid_metadata, error",
    [
        (None, "readable checkpoint metadata"),
        ({"architectures": ["Qwen3ForCausalLM"]}, None),
        (
            {"architectures": ["Qwen3ForCausalLM"], "text_config": {"architectures": ["Qwen3ForCausalLM"]}},
            None,
        ),
        ({"architectures": ["Qwen3ForCausalLM"], "text_config": {}}, "must be a nonempty object"),
        (
            {"architectures": ["NemotronH_Omni_Reasoning_V3"], "llm_config": {"architectures": ["Qwen3ForCausalLM"]}},
            None,
        ),
        (
            {"architectures": ["NemotronH_Omni_Reasoning_V3"], "text_config": {"architectures": ["Qwen3ForCausalLM"]}},
            "keeps its text decoder under llm_config",
        ),
    ],
)
def test_restored_non_kimi_regression_requires_metadata_or_manual_state(
    tmp_path, manual_state, invalid_metadata, error
):
    from aisim_core.sdk import RustForwardPassPerfModel

    checkpoint = tmp_path / "non-kimi"
    checkpoint.mkdir()
    metadata = checkpoint / "config.json"
    metadata.write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
    payload = _payload(str(checkpoint), state_bytes=BLOCK_BYTES if manual_state else None)
    payload["engine"].pop("attention_backend")
    payload["engine"].pop("kvcache_quant_mode")
    payload["engine"].update(
        estimation_mode="fpm_regression",
        fallback_policy="deny",
        estimator_config={"fpm_regression": {"fit": {"kind": "spline"}}},
    )
    timing = _saved_spec(payload).backend_deployment.agg_engine_args["timing_model"]["config"]
    original = RustForwardPassPerfModel.best_available(timing)
    _tune_regression(original)
    pinned = original.save_state_snapshot(tmp_path / "non-kimi-snapshot")
    payload["engine"].update(
        estimator_config=pinned["estimator_config"],
        backend_version=pinned["backend_version"],
        transfer_policy=pinned["transfer_policy"],
    )
    if invalid_metadata is None:
        metadata.unlink()
    else:
        metadata.write_text(json.dumps(invalid_metadata))
    # Restoring timing is still checkpoint-free; replay additionally verifies
    # the resource architecture, even with the explicit 64-block capacity.
    assert RustForwardPassPerfModel.best_available(pinned).diagnostics()["readiness"] == "ready"
    capture = _WireCapture()
    EngineReplayRunnerFactory(runtime=capture).create(0).run(_saved_spec(payload))
    if manual_state or error is None:
        result = json.loads(_runtime.run_replay_json(capture.payload))
        assert result["completed_requests"] == 2
    else:
        with pytest.raises(RuntimeError, match="cannot verify replay cache architecture.*" + error):
            _runtime.run_replay_json(capture.payload)


@pytest.mark.parametrize(
    "wrapper, decoder",
    [
        ("Qwen3VLForConditionalGeneration", {"model_type": "kimi_k31", "linear_attn_config": {}}),
        ("Qwen3VLForConditionalGeneration", {"architectures": ["Qwen3ForCausalLM"], "linear_attn_config": {}}),
        ("Qwen3ForCausalLM", {"num_hidden_layers": 1}),
        ("KimiK31ForConditionalGeneration", {"model_type": "kimi_k31"}),
    ],
)
def test_fitted_replay_cannot_use_wrapper_to_admit_unidentified_or_stateful_decoder(tmp_path, wrapper, decoder):
    wire = _fitted_replay_wire(tmp_path, {"architectures": [wrapper], "text_config": decoder})
    with pytest.raises(RuntimeError, match="requires explicit state_cache geometry"):
        _runtime.run_replay_json(json.dumps(wire))
    # The same checkpoint remains usable with an explicit manual allocation.
    wire["spec"]["engine"]["rank"].update(
        num_gpu_blocks=64,
        block_size=64,
        kv_cache_bytes_per_token=TOKEN_BYTES,
        state_cache={"bytes_per_request": BLOCK_BYTES},
    )
    result = json.loads(_runtime.run_replay_json(json.dumps(wire)))
    assert result["completed_requests"] == 2
    assert result["total_output_tokens"] == 4


@pytest.mark.parametrize(
    "pool, error",
    [
        (None, "requires explicit state_cache geometry"),
        ({"max_states": 3}, "max_states must fit"),
        ({"max_states": 16}, None),
    ],
)
def test_fitted_sglang_replay_uses_declared_mamba_state_pool(tmp_path, pool, error):
    wire = _fitted_replay_wire(tmp_path, {"architectures": ["Qwen3_5ForCausalLM"]}, backend="sglang")
    rank = wire["spec"]["engine"]["rank"]
    if pool is not None:
        rank.setdefault("sglang", {})["mamba_cache"] = pool
    if error:
        with pytest.raises(RuntimeError, match=error):
            _runtime.run_replay_json(json.dumps(wire))
    else:
        result = json.loads(_runtime.run_replay_json(json.dumps(wire)))
        assert result["completed_requests"] == 2
        assert result["total_input_tokens"] == 64
        assert result["total_output_tokens"] == 4
        # Explicit pools retain the native prefix-caching constraint.
        rank["enable_prefix_caching"] = False
        with pytest.raises(RuntimeError, match="sglang.mamba_cache requires enable_prefix_caching=true"):
            _runtime.run_replay_json(json.dumps(wire))


@pytest.mark.parametrize("fitted", [False, True])
def test_manual_state_replay_resolves_canonical_mtp_before_rank_validation(tmp_path, fitted):
    if fitted:
        wire = _fitted_replay_wire(tmp_path, {"architectures": ["Qwen3_5ForCausalLM"]}, speculative=True)
    else:
        payload = _payload("meta-llama/Meta-Llama-3.1-8B", state_bytes=BLOCK_BYTES)
        payload["engine"].pop("attention_backend")
        payload["engine"].pop("kvcache_quant_mode")
        payload["engine"]["speculation"] = {"kind": "mtp", "params": {"depth": 2}, "expected_accepted_tokens": 2}
        capture = _WireCapture()
        EngineReplayRunnerFactory(runtime=capture).create(0).run(_saved_spec(payload))
        wire = json.loads(capture.payload)
    rank = wire["spec"]["engine"]["rank"]
    rank.update(
        num_gpu_blocks=64,
        block_size=64,
        kv_cache_bytes_per_token=TOKEN_BYTES,
        state_cache={"bytes_per_request": BLOCK_BYTES},
    )
    rank.pop("aic_nextn", None)
    rank["aic_nextn_accept_rates"] = "1,1"
    inferred = json.loads(_runtime.run_replay_json(json.dumps(wire)))
    rank["aic_nextn"] = 2
    explicit = json.loads(_runtime.run_replay_json(json.dumps(wire)))
    assert inferred["completed_requests"] == 2
    assert inferred["total_output_tokens"] == 4
    for metric in ("mean_e2e_latency_ms", "mean_ttft_ms", "mean_tpot_ms"):
        assert inferred[metric] == explicit[metric]
    rank["state_cache"]["num_speculative_states"] = 1
    with pytest.raises(RuntimeError, match="num_speculative_states must match positive aic_nextn"):
        _runtime.run_replay_json(json.dumps(wire))


@pytest.mark.parametrize("state_bytes", [None, 2 * BLOCK_BYTES])
def test_native_k3_fixed_blocks_require_manual_state(tmp_path, state_bytes):
    raw = deepcopy(get_model_config_from_model_path("moonshotai/Kimi-K3")["raw_config"])
    checkpoint = tmp_path / "renamed-k3"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(raw))
    payload = _payload(str(checkpoint), state_bytes=state_bytes)
    payload["engine"].pop("attention_backend")
    spec = _saved_spec(payload)
    capture = _WireCapture()
    EngineReplayRunnerFactory(runtime=capture).create(0).run(spec)
    # Bypass Python's memory guard and execute the real native-only SOL path.
    if state_bytes is None:
        with pytest.raises(RuntimeError, match="requires explicit state_cache geometry"):
            _runtime.run_replay_json(capture.payload)
    else:
        metrics = json.loads(_runtime.run_replay_json(capture.payload))
        assert metrics["completed_requests"] == 2


def test_k31_manual_pd_transfer_charges_one_state_per_request(k31_checkpoint):
    def ttft(state_bytes):
        payload = _payload(k31_checkpoint, state_bytes=state_bytes)
        engine = payload["engine"]
        worker = engine["workers"]["aggregated"]
        engine["mode"] = "disaggregated"
        engine["workers"] = {"prefill": worker, "decode": deepcopy(worker)}
        engine["kv_transfer"] = {
            "bytes_per_token": "auto",
            "bandwidth_gb_per_second": 1e-6,
        }
        payload["traffic"]["stop"]["requests"] = 1
        spec = _saved_spec(payload)
        assert spec.backend_deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == TOKEN_BYTES
        result = EngineReplayRunnerFactory().create(0).run(spec).metrics
        assert result["completed_requests"] == 1
        return result["mean_ttft_ms"]

    # The only changed input is one additional state block. At 1000 B/s,
    # each additional byte contributes one millisecond, once per request.
    assert ttft(2 * BLOCK_BYTES) - ttft(BLOCK_BYTES) == pytest.approx(BLOCK_BYTES)


@pytest.mark.parametrize("conflict", [False, True])
def test_k31_snapshot_controls_compile_and_restore_exact_identity(k31_checkpoint, tmp_path, conflict):
    from aisim.compiler import _resolve_kv_bytes_per_token
    from aisim_core.sdk import RustForwardPassPerfModel

    payload = _payload(k31_checkpoint, state_bytes=2 * BLOCK_BYTES)
    original_config = _saved_spec(payload).backend_deployment.agg_engine_args["timing_model"]["config"]
    original = RustForwardPassPerfModel.best_available(original_config)
    pinned = original.save_state_snapshot(tmp_path / "snapshot")
    engine = payload["engine"]
    engine.pop("kvcache_quant_mode")
    engine.pop("attention_backend")
    engine.update(
        estimator_config=pinned["estimator_config"],
        estimation_mode=pinned["estimation_mode"],
        fallback_policy=pinned["fallback_policy"],
        backend_version=pinned["backend_version"],
        transfer_policy=pinned["transfer_policy"],
    )
    if conflict:
        engine["attention_backend"] = "trtllm_mla"
    args = _saved_spec(payload).backend_deployment.agg_engine_args
    timing = args["timing_model"]["config"]
    assert timing["kvcache_quant_mode"] == "fp8"
    assert timing["attention_backend"] == ("trtllm_mla" if conflict else "flashmla")
    config = CorePredictionConfig.model_validate(payload)
    assert _resolve_kv_bytes_per_token(config.engine, config.engine.workers.aggregated, "auto", role="aggregated") == (
        16_992 if conflict else TOKEN_BYTES
    )
    if conflict:
        with pytest.raises(ValueError, match="attention_backend"):
            RustForwardPassPerfModel.best_available(timing)
    else:
        restored = RustForwardPassPerfModel.best_available(timing)
        rank = [
            {
                "version": 1,
                "wall_time": 0.0,
                "scheduled_requests": {
                    "num_prefill_requests": 0,
                    "sum_prefill_tokens": 0,
                    "num_decode_requests": 1,
                    "sum_decode_kv_tokens": 64,
                },
            }
        ]
        assert restored.estimate_forward_pass_time_ms(rank) == original.estimate_forward_pass_time_ms(rank)


@pytest.mark.parametrize("explicit_eplb", [None, False])
def test_saved_eplb_true_reaches_native_restoration(k31_checkpoint, tmp_path, explicit_eplb):
    from aisim_core.sdk import RustForwardPassPerfModel

    payload = _payload(k31_checkpoint, state_bytes=2 * BLOCK_BYTES)
    payload["engine"]["enable_eplb"] = True
    original_config = _saved_spec(payload).backend_deployment.agg_engine_args["timing_model"]["config"]
    original = RustForwardPassPerfModel.best_available(original_config)
    pinned = original.save_state_snapshot(tmp_path / "eplb-snapshot")
    payload["engine"].update(
        estimator_config=pinned["estimator_config"],
        estimation_mode=pinned["estimation_mode"],
        fallback_policy=pinned["fallback_policy"],
        backend_version=pinned["backend_version"],
        transfer_policy=pinned["transfer_policy"],
    )
    if explicit_eplb is None:
        payload["engine"].pop("enable_eplb")
    else:
        payload["engine"]["enable_eplb"] = explicit_eplb
    timing = _saved_spec(payload).backend_deployment.agg_engine_args["timing_model"]["config"]
    assert timing["enable_eplb"] is (explicit_eplb if explicit_eplb is not None else True)
    if explicit_eplb is False:
        with pytest.raises(ValueError, match="enable_eplb"):
            RustForwardPassPerfModel.best_available(timing)
    else:
        assert RustForwardPassPerfModel.best_available(timing).diagnostics()["readiness"] == "ready"
