# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang linear-attention lane selectors survive every SDK, CLI, Sweeper and Replay boundary.

These tests pin configuration transport and validation, not prediction accuracy.
Lane resolution and the labels each lane reads are covered by the Rust
``state_space`` unit tests.
"""

import json
from types import SimpleNamespace

import pytest

from aisim.compiler import _worker_engine_args
from aisim.config.engine import SGLANG_ENGINE_LAUNCH_FIELDS, EnginePredictionConfig
from aisim.runner import _materialize_engine_role
from aisim.sweeper.config import SearchSpace
from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver
from aisim_core import _native
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel, common
from aisim_core.sdk.config import ModelConfig
from aisim_core.sdk.engine import compile_engine
from aisim_core.sdk.errors import InvalidEngineConfigurationError
from aisim_core.sdk.models import get_model

pytestmark = pytest.mark.unit

QWEN35 = "Qwen/Qwen3.5-35B-A3B"
FIELDS = ("linear_attention_prefill_backend", "linear_attention_decode_backend")
LANES = {"linear_attention_prefill_backend": "flashinfer", "linear_attention_decode_backend": "triton"}
GDN_OPS = {
    "context_gdn_conv1d": "context",
    "context_gdn_scan": "context",
    "generation_gdn_conv1d": "generation",
    "generation_gdn_recurrence": "generation",
}


def _model_config(**kwargs):
    return ModelConfig(
        tp_size=4,
        pp_size=1,
        moe_tp_size=4,
        moe_ep_size=1,
        gemm_quant_mode=common.GEMMQuantMode.bfloat16,
        kvcache_quant_mode=common.KVCacheQuantMode.bfloat16,
        **kwargs,
    )


def _gdn_specs(spec):
    """Every native GDN op spec, including ones nested in composite ops."""
    if isinstance(spec, dict):
        if isinstance(spec.get("Gdn"), dict):
            yield spec["Gdn"]
        for child in spec.values():
            yield from _gdn_specs(child)
    elif isinstance(spec, list):
        for child in spec:
            yield from _gdn_specs(child)


@pytest.mark.parametrize("field", FIELDS)
def test_model_config_accepts_only_sglang_lane_names(field):
    assert getattr(ModelConfig(), field) is None
    for lane in ("triton", "flashinfer"):
        assert getattr(ModelConfig(**{field: lane}), field) == lane
    for invalid in ("Triton", "cutedsl", "", 1):
        with pytest.raises(ValueError, match=f"{field} must be one of 'triton', 'flashinfer' or None"):
            ModelConfig(**{field: invalid})


@pytest.mark.parametrize("nextn", [0, 1])
def test_qwen35_gdn_ops_carry_the_lane_of_their_phase(nextn):
    model = get_model(QWEN35, _model_config(nextn=nextn, **LANES), "sglang")
    ops = {op._name: op for op in (*model.context_ops, *model.generation_ops) if op._name in GDN_OPS}
    assert set(ops) == set(GDN_OPS)
    for name, phase in GDN_OPS.items():
        expected = LANES[
            "linear_attention_prefill_backend" if phase == "context" else "linear_attention_decode_backend"
        ]
        assert ops[name]._linear_attention_backend == expected
        assert json.loads(ops[name]._spec_json())["Gdn"]["linear_attention_backend"] == expected
    # Unset keeps SGLang's default, resolved in Rust.
    default = get_model(QWEN35, _model_config(nextn=nextn), "sglang")
    specs = [
        spec
        for op in (*default.context_ops, *default.generation_ops)
        for spec in _gdn_specs(json.loads(op._spec_json()))
    ]
    assert specs and {spec["linear_attention_backend"] for spec in specs} == {None}


def test_gdn_kernel_pickles_its_lane():
    import pickle

    model = get_model(QWEN35, _model_config(**LANES), "sglang")
    (scan,) = [op for op in model.context_ops if op._name == "context_gdn_scan"]
    restored = pickle.loads(pickle.dumps(scan))
    assert restored._linear_attention_backend == "flashinfer"
    assert restored._spec_json() == scan._spec_json()


@pytest.mark.parametrize(
    ("model_path", "backend", "field", "message"),
    [
        # Dense, Mamba2 and KDA graphs have no GDN operator.
        ("Qwen/Qwen3-32B", "sglang", "linear_attention_prefill_backend", "has no Gated DeltaNet context operator"),
        (
            "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
            "sglang",
            "linear_attention_decode_backend",
            "has no Gated DeltaNet generation operator",
        ),
        (
            "moonshotai/Kimi-K3",
            "sglang",
            "linear_attention_decode_backend",
            "has no Gated DeltaNet generation operator",
        ),
        (QWEN35, "vllm", "linear_attention_prefill_backend", "requires backend=sglang"),
        (QWEN35, "trtllm", "linear_attention_decode_backend", "requires backend=sglang"),
    ],
)
def test_unsupported_lane_is_rejected_at_model_construction(model_path, backend, field, message):
    config = ModelConfig(tp_size=8, moe_tp_size=1, moe_ep_size=8, **{field: "triton"})
    with pytest.raises(InvalidEngineConfigurationError, match=f"{field} .*{message}|{field} {message}"):
        get_model(model_path, config, backend)


def test_whole_forward_fpm_rejects_lanes():
    config = _model_config(forward_model="fpm", linear_attention_decode_backend="flashinfer")
    with pytest.raises(InvalidEngineConfigurationError, match="not supported with forward_model='fpm'"):
        get_model(QWEN35, config, "sglang")


def test_compile_engine_carries_lanes_in_engine_config_and_ops():
    spec = json.loads(
        _native.engine_spec_json_from_bincode(
            compile_engine(QWEN35, "h200_sxm", "sglang", "0.5.23", tp_size=4, moe_tp_size=4, moe_ep_size=1, **LANES)
        )
    )
    for field, lane in LANES.items():
        assert spec["engine"][field] == lane
    phases = {gdn["phase"]: gdn["linear_attention_backend"] for gdn in _gdn_specs(spec)}
    assert phases == {"context": "flashinfer", "generation": "triton"}


def test_compile_engine_rejects_an_invalid_lane_before_the_database():
    with pytest.raises(InvalidEngineConfigurationError, match="linear_attention_decode_backend must be one of"):
        compile_engine(QWEN35, "missing-system", "sglang", linear_attention_decode_backend="cutedsl")


@pytest.mark.parametrize("role", ["a", "f"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        *LANES.items(),
        ("linear_attention_verify_backend", "triton"),
        ("linear_attention_replayssm_spec", True),
        ("cuda_graph_backend_prefill", "full"),
    ],
)
def test_compile_engine_rejects_unsupported_afd_controls(role, field, value):
    with pytest.raises(InvalidEngineConfigurationError, match=rf"{field}.*unsupported for AFD"):
        compile_engine("Qwen/Qwen3-30B-A3B", "h200_sxm", "sglang", "0.5.23", afd_pool_role=role, **{field: value})


def _canonical(**controls):
    return {
        "model": QWEN35,
        "system": "h200_sxm",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "worker_type": "aggregated",
        "tp": 4,
        "moe_tp_size": 4,
        "moe_ep_size": 1,
        "estimation_mode": "op_level",
        **controls,
    }


def test_best_available_preserves_lanes_in_provenance_and_saved_config():
    model = RustForwardPassPerfModel.best_available(_canonical(**LANES))
    try:
        config = model.diagnostics()["provenance"]["config"]
        for field, lane in LANES.items():
            assert config[field] == lane
        restored = ForwardPassPerfModelConfig(**config)
        assert {field: getattr(restored, field) for field in FIELDS} == LANES
        assert all(restored.to_dict()[field] == lane for field, lane in LANES.items())
    finally:
        model.close()
    default = RustForwardPassPerfModel.best_available(_canonical())
    try:
        config = default.diagnostics()["provenance"]["config"]
        assert not set(FIELDS) & set(config)
    finally:
        default.close()
    assert not set(FIELDS) & set(ForwardPassPerfModelConfig(**_canonical()).to_dict())


@pytest.mark.parametrize(
    ("controls", "message"),
    [
        ({"backend": "vllm", "linear_attention_prefill_backend": "triton"}, "requires backend=sglang"),
        ({"linear_attention_decode_backend": "cutedsl"}, "unsupported linear_attention_decode_backend"),
        (
            {"estimation_mode": "fpm_interpolation", "linear_attention_prefill_backend": "triton"},
            "fpm_interpolation does not support linear_attention_prefill_backend",
        ),
    ],
)
def test_best_available_rejects_unsupported_lanes_before_selection(controls, message):
    with pytest.raises(Exception, match=message):
        RustForwardPassPerfModel.best_available(_canonical(**controls))


def test_lanes_change_the_estimate_and_the_default_matches_sglang_on_hopper():
    """End to end through best_available: H200 (SM90, FP32 state, 128/128 heads)
    defaults its GDN prefill to FlashInfer, so the default estimate equals the
    explicit FlashInfer one and differs from the explicit Triton one."""
    from aisim_core.sdk.perf_database import get_database

    if get_database("h200_sxm", "sglang", "0.5.23", allow_unlisted_version=True) is None:
        pytest.skip("h200_sxm/sglang/0.5.23 data missing")
    prefill = {"version": 1, "scheduled_requests": {"num_prefill_requests": 1, "sum_prefill_tokens": 4096}}

    def estimate(**lanes):
        model = RustForwardPassPerfModel.best_available(_canonical(**lanes))
        try:
            return model.estimate_forward_pass_time_ms(prefill)
        finally:
            model.close()

    default = estimate()
    flashinfer = estimate(linear_attention_prefill_backend="flashinfer")
    triton = estimate(linear_attention_prefill_backend="triton")
    assert default is not None and triton is not None
    assert default == flashinfer
    assert triton != default


def test_sglang_refuses_flashinfer_decode_with_fp32_state_on_blackwell():
    # The bundled Qwen3.5 config pins a float32 SSM state; SGLang refuses an
    # explicit FlashInfer decode for it on SM100+, and so does the engine.
    with pytest.raises(Exception, match="requires mamba_ssm_dtype bfloat16"):
        RustForwardPassPerfModel.best_available(
            _canonical(system="b200_sxm", linear_attention_decode_backend="flashinfer")
        )


@pytest.mark.parametrize("lanes", [{}, LANES])
def test_engine_yaml_saved_config_and_replay_preserve_lanes(lanes):
    engine = EnginePredictionConfig(
        model=QWEN35,
        hardware="h200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        workers={"aggregated": {"kv_cache": {"capacity": {"type": "fixed", "blocks": 100}}}},
        **lanes,
    )
    restored = EnginePredictionConfig.model_validate_json(engine.model_dump_json())
    payload = _worker_engine_args(restored, restored.workers.aggregated, "aggregated", transfer_bytes_per_token=None)
    config = payload["timing_model"]["config"]
    role = _materialize_engine_role("sglang", "0.5.23", {}, payload, "aggregated")
    for field in FIELDS:
        assert getattr(restored, field) == lanes.get(field)
        assert config.get(field) == lanes.get(field)
        assert (field in config) == (field in lanes)
        assert role["rank"]["timing_model"]["config"].get(field) == lanes.get(field)


def test_saved_configs_omit_unset_launch_controls_but_keep_an_authored_false():
    """Unset controls leave saved engine configs and searches byte-identical;
    an explicit ReplaySSM false stays so a state snapshot can conflict with it."""
    base = {
        "model": QWEN35,
        "hardware": "h200_sxm",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "workers": {"aggregated": {"kv_cache": {"capacity": {"type": "fixed", "blocks": 100}}}},
    }
    launch = SGLANG_ENGINE_LAUNCH_FIELDS
    assert not set(launch) & set(EnginePredictionConfig(**base).model_dump(mode="json"))
    space = {"model_name": QWEN35, "hardware_sku": "h200_sxm", "backend": ["sglang"]}
    assert not set(launch) & set(SearchSpace(**space).model_dump(mode="json"))

    authored = EnginePredictionConfig(**base, linear_attention_replayssm_spec=False)
    assert authored.model_dump(mode="json")["linear_attention_replayssm_spec"] is False
    restored = EnginePredictionConfig.model_validate_json(authored.model_dump_json())
    assert "linear_attention_replayssm_spec" in restored.model_fields_set
    searched = SearchSpace(**space, linear_attention_replayssm_spec=False)
    assert searched.model_dump(mode="json")["linear_attention_replayssm_spec"] is False


def test_engine_yaml_rejects_invalid_lane_and_afd():
    with pytest.raises(ValueError, match="linear_attention_prefill_backend"):
        EnginePredictionConfig(model=QWEN35, hardware="h200_sxm", linear_attention_prefill_backend="cutedsl")
    with pytest.raises(ValueError, match="engine model controls require default timing"):
        EnginePredictionConfig(
            model=QWEN35,
            hardware="h200_sxm",
            linear_attention_decode_backend="triton",
            workers={"aggregated": {"timing": {"type": "fixed", "prefill_ms": 1, "decode_ms": 1}}},
        )


@pytest.mark.parametrize("field", ["linear_attention_prefill_backend", "aic_linear_attention_decode_backend"])
def test_flat_replay_lane_reaches_timing(field):
    target = field.removeprefix("aic_")
    role = _materialize_engine_role(
        "sglang",
        "0.5.23",
        {},
        {"aic_model_path": QWEN35, "aic_system": "h200_sxm", "num_gpu_blocks": 100, field: "flashinfer"},
        "aggregated",
    )
    assert role["rank"]["timing_model"]["config"][target] == "flashinfer"
    assert field not in role["rank"]


def test_flat_replay_null_lane_is_unset():
    role = _materialize_engine_role(
        "sglang",
        "0.5.23",
        {},
        {
            "aic_model_path": QWEN35,
            "aic_system": "h200_sxm",
            "num_gpu_blocks": 100,
            "linear_attention_prefill_backend": None,
            "aic_linear_attention_prefill_backend": None,
        },
        "aggregated",
    )
    assert "linear_attention_prefill_backend" not in role["rank"]["timing_model"]["config"]


@pytest.mark.parametrize("backends", [["vllm"], ["trtllm"], ["sglang", "vllm"]])
def test_sweeper_rejects_lanes_outside_an_sglang_only_search(backends):
    with pytest.raises(ValueError, match="require a search with backend=sglang only"):
        SearchSpace(
            model_name=QWEN35, hardware_sku="h200_sxm", backend=backends, linear_attention_decode_backend="triton"
        )
    SearchSpace(model_name=QWEN35, hardware_sku="h200_sxm", backend=backends)


def test_python_lane_names_come_from_the_core():
    from aisim_core._native import LINEAR_ATTENTION_BACKENDS

    assert LINEAR_ATTENTION_BACKENDS == ("triton", "flashinfer")


def test_sweeper_rejects_invalid_lane_and_afd_roles():
    with pytest.raises(ValueError, match="linear_attention_prefill_backend"):
        SearchSpace(model_name=QWEN35, hardware_sku="h200_sxm", linear_attention_prefill_backend="cutedsl")
    from aisim.config.common import AFD_UNSUPPORTED_MODEL_CONTROLS, ENGINE_MODEL_CONTROL_FIELDS

    assert set(FIELDS) <= set(ENGINE_MODEL_CONTROL_FIELDS)
    assert set(FIELDS) <= AFD_UNSUPPORTED_MODEL_CONTROLS


def test_capacity_estimation_validates_lanes_through_the_model(monkeypatch):
    from aisim_core.sdk import memory

    captured = {}
    original = memory.build_model_config

    def build_config(**kwargs):
        captured["config"] = original(**kwargs)
        raise RuntimeError("stop before database access")

    monkeypatch.setattr(memory, "build_model_config", build_config)
    with pytest.raises(RuntimeError, match="stop before database access"):
        memory.KVCacheEstimator.from_request(
            QWEN35, "h200_sxm", "sglang", max_num_tokens=1, max_batch_size=1, tp_size=4, moe_tp_size=4, **LANES
        )
    assert {field: getattr(captured["config"], field) for field in FIELDS} == LANES


# --linear-attn-verify-backend and --enable-linear-replayssm-spec: carried to every
# boundary the prefill and decode lanes reach. Qwen3.5 operators do not read them;
# Qwen3.8-Flash-Next's GDN verify operators do (test_qwen4_exp_sglang.py).
VERIFY_FIELDS = ("linear_attention_verify_backend", "linear_attention_replayssm_spec")
VERIFY = {"linear_attention_verify_backend": "flashinfer", "linear_attention_replayssm_spec": True}
VERIFY_DEFAULTS = {"linear_attention_verify_backend": None, "linear_attention_replayssm_spec": False}


def test_model_config_validates_the_verify_selectors():
    assert {field: getattr(ModelConfig(), field) for field in VERIFY_FIELDS} == VERIFY_DEFAULTS
    for lane in ("triton", "flashinfer"):
        assert ModelConfig(linear_attention_verify_backend=lane).linear_attention_verify_backend == lane
    for invalid in ("nv_cutedsl", "Triton", ""):
        with pytest.raises(ValueError, match="linear_attention_verify_backend must be one of 'triton', 'flashinfer'"):
            ModelConfig(linear_attention_verify_backend=invalid)
    assert ModelConfig(linear_attention_replayssm_spec=True).linear_attention_replayssm_spec is True
    for invalid in (1, "true", None):
        with pytest.raises(ValueError, match="linear_attention_replayssm_spec must be a boolean"):
            ModelConfig(linear_attention_replayssm_spec=invalid)


@pytest.mark.parametrize("selectors", [{}, VERIFY])
def test_compile_engine_carries_verify_selectors_in_the_engine_config_only(selectors):
    spec = json.loads(
        _native.engine_spec_json_from_bincode(
            compile_engine(
                QWEN35, "h200_sxm", "sglang", "0.5.23", tp_size=4, moe_tp_size=4, moe_ep_size=1, nextn=1, **selectors
            )
        )
    )
    assert {field: spec["engine"][field] for field in VERIFY_FIELDS} == VERIFY_DEFAULTS | selectors
    # Qwen3.5's GDN ops keep their phase lanes; none of them is a verify op.
    assert {gdn["linear_attention_backend"] for gdn in _gdn_specs(spec)} == {None}


def test_best_available_preserves_verify_selectors_in_provenance_and_saved_config():
    model = RustForwardPassPerfModel.best_available(_canonical(nextn=1, **VERIFY))
    try:
        config = model.diagnostics()["provenance"]["config"]
        assert {field: config[field] for field in VERIFY_FIELDS} == VERIFY
        restored = ForwardPassPerfModelConfig(**config)
        assert {field: getattr(restored, field) for field in VERIFY_FIELDS} == VERIFY
        assert {field: restored.to_dict()[field] for field in VERIFY_FIELDS} == VERIFY
    finally:
        model.close()
    # Unset (or an explicit false) stays out of every serialized identity.
    default = RustForwardPassPerfModel.best_available(_canonical(linear_attention_replayssm_spec=False))
    try:
        assert not set(VERIFY_FIELDS) & set(default.diagnostics()["provenance"]["config"])
    finally:
        default.close()
    unset = ForwardPassPerfModelConfig(**_canonical(linear_attention_replayssm_spec=False))
    assert not set(VERIFY_FIELDS) & set(unset.to_dict())


@pytest.mark.parametrize(
    ("controls", "message"),
    [
        ({"backend": "vllm", "linear_attention_verify_backend": "triton"}, "requires backend=sglang"),
        ({"backend": "trtllm", "linear_attention_replayssm_spec": True}, "requires backend=sglang"),
        ({"linear_attention_verify_backend": "nv_cutedsl"}, "unsupported linear_attention_verify_backend"),
        (
            {"estimation_mode": "fpm_interpolation", "linear_attention_replayssm_spec": True},
            "fpm_interpolation does not support linear_attention_prefill_backend",
        ),
        (
            {
                "model": "Qwen/Qwen3-32B",
                "tp": 1,
                "moe_tp_size": None,
                "moe_ep_size": None,
                "linear_attention_replayssm_spec": True,
            },
            "linear_attention_replayssm_spec is not supported: the model has no Gated DeltaNet generation operator",
        ),
        (
            # The bundled Qwen3.5 config pins a float32 SSM state; SGLang
            # refuses an explicit FlashInfer verify for it on SM100+.
            {"system": "b200_sxm", "linear_attention_verify_backend": "flashinfer"},
            'linear_attention_verify_backend="flashinfer" on SM100\\+ requires mamba_ssm_dtype bfloat16',
        ),
    ],
)
def test_best_available_rejects_unsupported_verify_selectors(controls, message):
    with pytest.raises(Exception, match=message):
        RustForwardPassPerfModel.best_available(_canonical(**controls))


def test_get_model_rejects_verify_selectors_outside_sglang_op_level():
    for backend in ("vllm", "trtllm"):
        with pytest.raises(InvalidEngineConfigurationError, match="linear_attention_verify_backend requires"):
            get_model(QWEN35, _model_config(linear_attention_verify_backend="triton"), backend)
    with pytest.raises(InvalidEngineConfigurationError, match="replayssm_spec is not supported with forward_model"):
        get_model(QWEN35, _model_config(forward_model="fpm", linear_attention_replayssm_spec=True), "sglang")


@pytest.mark.parametrize("selectors", [{}, VERIFY])
def test_engine_yaml_saved_config_and_replay_preserve_verify_selectors(selectors):
    engine = EnginePredictionConfig(
        model=QWEN35,
        hardware="h200_sxm",
        backend="sglang",
        backend_version="0.5.23",
        workers={"aggregated": {"kv_cache": {"capacity": {"type": "fixed", "blocks": 100}}}},
        **selectors,
    )
    restored = EnginePredictionConfig.model_validate_json(engine.model_dump_json())
    payload = _worker_engine_args(restored, restored.workers.aggregated, "aggregated", transfer_bytes_per_token=None)
    config = payload["timing_model"]["config"]
    role = _materialize_engine_role("sglang", "0.5.23", {}, payload, "aggregated")
    for field in VERIFY_FIELDS:
        assert getattr(restored, field) == (VERIFY_DEFAULTS | selectors)[field]
        assert (field in config) == (field in selectors)
        assert config.get(field) == selectors.get(field)
        assert role["rank"]["timing_model"]["config"].get(field) == selectors.get(field)


def test_replayssm_snapshot_supplies_only_an_omitted_engine_switch(tmp_path):
    source = ForwardPassPerfModelConfig(**_canonical(kv_block_size=1, linear_attention_replayssm_spec=True))
    model = RustForwardPassPerfModel.best_available(source)
    try:
        saved = model.save_state_snapshot(tmp_path / "snapshot")
    finally:
        model.close()

    def compiled(**controls):
        engine = EnginePredictionConfig(
            model=source.model,
            hardware=source.system,
            backend=source.backend,
            backend_version=source.backend_version,
            estimation_mode=source.estimation_mode,
            estimator_config=saved["estimator_config"],
            transfer_policy=saved["transfer_policy"],
            database_mode=saved["database_mode"],
            workers={
                "aggregated": {
                    "parallelism": {"tensor": source.tp, "moe_tensor": source.moe_tp_size},
                    "kv_cache": {"block_size": 1, "capacity": {"type": "fixed", "blocks": 100}},
                }
            },
            **controls,
        )
        engine = EnginePredictionConfig.model_validate_json(engine.model_dump_json())
        args = _worker_engine_args(engine, engine.workers.aggregated, "aggregated", transfer_bytes_per_token=None)
        return args["timing_model"]["config"]

    for config in (compiled(), compiled(linear_attention_replayssm_spec=True)):
        assert config["linear_attention_replayssm_spec"] is True
        RustForwardPassPerfModel.best_available(config).close()
    with pytest.raises(ValueError, match="pinned identity at linear_attention_replayssm_spec"):
        RustForwardPassPerfModel.best_available(compiled(linear_attention_replayssm_spec=False))


def test_engine_yaml_rejects_invalid_verify_selectors_and_afd():
    with pytest.raises(ValueError, match="linear_attention_verify_backend"):
        EnginePredictionConfig(model=QWEN35, hardware="h200_sxm", linear_attention_verify_backend="nv_cutedsl")
    with pytest.raises(ValueError, match="linear_attention_replayssm_spec"):
        EnginePredictionConfig(model=QWEN35, hardware="h200_sxm", linear_attention_replayssm_spec="true")
    with pytest.raises(ValueError, match="engine model controls require default timing"):
        EnginePredictionConfig(
            model=QWEN35,
            hardware="h200_sxm",
            linear_attention_replayssm_spec=True,
            workers={"aggregated": {"timing": {"type": "fixed", "prefill_ms": 1, "decode_ms": 1}}},
        )
    from aisim.config.common import AFD_UNSUPPORTED_MODEL_CONTROLS, ENGINE_MODEL_CONTROL_FIELDS

    assert set(VERIFY_FIELDS) <= set(ENGINE_MODEL_CONTROL_FIELDS)
    assert set(VERIFY_FIELDS) <= AFD_UNSUPPORTED_MODEL_CONTROLS


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("linear_attention_verify_backend", "triton"),
        ("aic_linear_attention_verify_backend", "flashinfer"),
        ("linear_attention_replayssm_spec", True),
        ("aic_linear_attention_replayssm_spec", True),
    ],
)
def test_flat_replay_verify_selector_reaches_timing(field, value):
    target = field.removeprefix("aic_")
    role = _materialize_engine_role(
        "sglang",
        "0.5.23",
        {},
        {"aic_model_path": QWEN35, "aic_system": "h200_sxm", "num_gpu_blocks": 100, field: value},
        "aggregated",
    )
    assert role["rank"]["timing_model"]["config"][target] == value
    assert field not in role["rank"]


def test_flat_replay_rejects_a_non_boolean_replayssm_switch():
    with pytest.raises(ValueError, match="linear_attention_replayssm_spec must be a boolean"):
        _materialize_engine_role(
            "sglang",
            "0.5.23",
            {},
            {
                "aic_model_path": QWEN35,
                "aic_system": "h200_sxm",
                "num_gpu_blocks": 100,
                "linear_attention_replayssm_spec": "yes",
            },
            "aggregated",
        )


@pytest.mark.parametrize("controls", [LANES, VERIFY], ids=["prefill-decode", "verify"])
def test_sweeper_fixes_linear_attention_controls_for_every_candidate(monkeypatch, controls):
    space = SearchSpace(model_name=QWEN35, hardware_sku="h200_sxm", backend=["sglang"], **controls)
    space = SearchSpace.model_validate_json(space.model_dump_json())
    assert {field: getattr(space, field) for field in controls} == controls
    resolver = ForwardPassEstimatorResolver(space)
    sample = {
        "backend": "sglang",
        "deployment_mode": "agg",
        "hardware_sku": "h200_sxm",
        "tp": 4,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp": 4,
        "moe_ep": 1,
        "agg_block_size": 1,
    }

    def best_available(request):
        resolved = request.to_dict() | {"backend_version": "0.5.23"}
        return SimpleNamespace(
            diagnostics=lambda: {"readiness": "ready", "provenance": {"config": resolved}}, close=lambda: None
        )

    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", best_available)
    request = resolver._request(sample, "agg")
    assert {field: getattr(request, field) for field in controls} == controls
    config = resolver.resolve_candidate(sample)["agg"].config
    assert {field: config[field] for field in controls} == controls


@pytest.mark.parametrize(
    "selector", [{"linear_attention_verify_backend": "triton"}, {"linear_attention_replayssm_spec": True}]
)
def test_sweeper_rejects_verify_selectors_outside_an_sglang_only_search(selector):
    with pytest.raises(ValueError, match="require a search with backend=sglang only"):
        SearchSpace(model_name=QWEN35, hardware_sku="h200_sxm", backend=["sglang", "vllm"], **selector)
    with pytest.raises(ValueError, match="linear_attention_verify_backend"):
        SearchSpace(model_name=QWEN35, hardware_sku="h200_sxm", linear_attention_verify_backend="nv_cutedsl")
    with pytest.raises(ValueError, match="linear_attention_replayssm_spec"):
        SearchSpace(model_name=QWEN35, hardware_sku="h200_sxm", linear_attention_replayssm_spec=1)
    SearchSpace(
        model_name=QWEN35, hardware_sku="h200_sxm", backend=["sglang", "vllm"], linear_attention_replayssm_spec=False
    )


def test_capacity_estimation_carries_verify_selectors_to_the_model(monkeypatch):
    from aisim_core.sdk import memory

    captured = {}
    original = memory.build_model_config

    def build_config(**kwargs):
        captured["config"] = original(**kwargs)
        raise RuntimeError("stop before database access")

    monkeypatch.setattr(memory, "build_model_config", build_config)
    with pytest.raises(RuntimeError, match="stop before database access"):
        memory.KVCacheEstimator.from_request(
            QWEN35, "h200_sxm", "sglang", max_num_tokens=1, max_batch_size=1, tp_size=4, moe_tp_size=4, **VERIFY
        )
    assert {field: getattr(captured["config"], field) for field in VERIFY_FIELDS} == VERIFY
