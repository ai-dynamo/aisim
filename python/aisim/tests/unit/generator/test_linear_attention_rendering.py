# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang linear-attention lanes reach the generated launch arguments.

The launch template is chosen from the generated config version, which can
differ from the performance-data version a prediction used; a lane the
rendered template cannot emit fails instead of being dropped.
"""

from __future__ import annotations

import shlex

import pytest
import yaml

from aisim.generator.api import generate_backend_artifacts, generate_from_request
from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate, to_legacy_params

pytestmark = pytest.mark.unit

FLAGS = ("--linear-attn-prefill-backend", "--linear-attn-decode-backend")


def _params(
    *,
    version="0.5.23",
    serving_mode="agg",
    prefill=None,
    decode=None,
    verify=None,
    replayssm_spec=False,
) -> dict:
    """Generator input lowered from a Sweeper candidate, as a saved config holds it."""
    lanes = {
        "linear_attention_prefill_backend": prefill,
        "linear_attention_decode_backend": decode,
        "linear_attention_verify_backend": verify,
        "linear_attention_replayssm_spec": replayssm_spec or None,
    }
    fields = {"backend_version": version, **{field: value for field, value in lanes.items() if value is not None}}
    candidate = _sweeper_candidate(**fields) if serving_mode == "agg" else _disagg_sweeper_candidate(**fields)
    return to_legacy_params(_request(candidate))


def _flags(cli_args: str) -> dict[str, str]:
    tokens = shlex.split(cli_args)
    return {flag: tokens[tokens.index(flag) + 1] for flag in FLAGS if flag in tokens}


# 0.5.23 and 0.5.21 floor-match cli_args.0.5.20.j2; 0.5.11 is the first template with the flags.
@pytest.mark.parametrize("version", ["0.5.11", "0.5.15", "0.5.17", "0.5.21", "0.5.23"])
def test_lanes_render_sglang_flags_and_unset_lanes_render_nothing(version):
    result = _params(version=version, prefill="flashinfer", decode="triton")
    assert result["params"]["agg"]["linear_attention_prefill_backend"] == "flashinfer"
    assert result["params"]["agg"]["linear_attention_decode_backend"] == "triton"
    artifacts = generate_backend_artifacts(result, "sglang", backend_version=version, deployment_target="dynamo-j2")
    assert _flags(artifacts["cli_args_agg"]) == {
        "--linear-attn-prefill-backend": "flashinfer",
        "--linear-attn-decode-backend": "triton",
    }

    unset = _params(version=version)
    assert not {"linear_attention_prefill_backend", "linear_attention_decode_backend"} & set(unset["params"]["agg"])
    artifacts = generate_backend_artifacts(unset, "sglang", backend_version=version, deployment_target="dynamo-j2")
    assert _flags(artifacts["cli_args_agg"]) == {}


def test_one_lane_renders_only_its_flag():
    result = _params(decode="flashinfer")
    artifacts = generate_backend_artifacts(result, "sglang", backend_version="0.5.23", deployment_target="dynamo-j2")
    assert _flags(artifacts["cli_args_agg"]) == {"--linear-attn-decode-backend": "flashinfer"}


def test_disaggregated_workers_launch_with_the_engine_wide_lanes_and_role_overrides():
    result = _params(serving_mode="disagg", prefill="triton")
    artifacts = generate_backend_artifacts(result, "sglang", backend_version="0.5.23", deployment_target="dynamo-j2")
    assert _flags(artifacts["cli_args_prefill"]) == _flags(artifacts["cli_args_decode"])
    assert _flags(artifacts["cli_args_prefill"]) == {"--linear-attn-prefill-backend": "triton"}
    # A decode-worker lane in a saved generator config renders on that worker only.
    result["params"]["decode"]["linear_attention_decode_backend"] = "flashinfer"
    artifacts = generate_backend_artifacts(result, "sglang", backend_version="0.5.23", deployment_target="dynamo-j2")
    assert _flags(artifacts["cli_args_prefill"]) == {"--linear-attn-prefill-backend": "triton"}
    assert _flags(artifacts["cli_args_decode"]) == {
        "--linear-attn-prefill-backend": "triton",
        "--linear-attn-decode-backend": "flashinfer",
    }


# (data version the prediction used, generated config version the template is chosen from)
@pytest.mark.parametrize(
    ("data_version", "generated_version"),
    [("0.5.23", "0.5.10.post1"), ("0.5.23", "0.5.9"), ("0.5.23", "0.5.1.post1")],
)
def test_render_fails_when_the_generated_version_template_cannot_emit_a_lane(data_version, generated_version):
    result = _params(version=data_version, prefill="flashinfer")
    with pytest.raises(ValueError, match=r"was not rendered as --linear-attn-prefill-backend.*from SGLang 0\.5\.11"):
        generate_backend_artifacts(result, "sglang", backend_version=generated_version, deployment_target="dynamo-j2")
    # Without a lane the old templates still render.
    unset = _params(version=data_version)
    generate_backend_artifacts(unset, "sglang", backend_version=generated_version, deployment_target="dynamo-j2")


def test_old_data_version_renders_lanes_for_a_newer_generated_version():
    # A100 data exists for SGLang 0.5.10 only; the Dynamo 1.3.0 default renders 0.5.16.
    result = _params(version="0.5.10", prefill="triton", decode="triton")
    artifacts = generate_backend_artifacts(result, "sglang", backend_version="0.5.16", deployment_target="dynamo-j2")
    assert _flags(artifacts["cli_args_agg"]) == {
        "--linear-attn-prefill-backend": "triton",
        "--linear-attn-decode-backend": "triton",
    }


def test_rerendering_a_saved_config_for_another_backend_fails():
    # render-artifacts re-renders a saved generator_config.yaml for any --backend.
    result = _params(decode="flashinfer")
    with pytest.raises(ValueError, match="linear_attention_decode_backend='flashinfer' requires the SGLang backend"):
        generate_backend_artifacts(result, "vllm", backend_version="0.20.1", deployment_target="dynamo-j2")


def test_render_artifacts_cli_checks_the_requested_version(tmp_path, capsys):
    from aisim.generator.main import main as generator_main

    saved = tmp_path / "generator_input.yaml"
    saved.write_text(
        yaml.safe_dump(
            {
                "ServiceConfig": {"model_path": "Qwen/Qwen3-32B-FP8", "served_model_name": "qwen"},
                "K8sConfig": {"k8s_namespace": "test"},
                "WorkerConfig": {"agg_workers": 1},
                "Workers": {"agg": {"tensor_parallel_size": 1, "linear_attention_prefill_backend": "flashinfer"}},
            }
        )
    )
    argv = ["render-artifacts", "--config", str(saved), "--backend", "sglang", "--deployment-target", "dynamo-j2"]
    with pytest.raises(ValueError, match="was not rendered as --linear-attn-prefill-backend"):
        generator_main([*argv, "--version", "0.5.9"])
    generator_main([*argv, "--version", "0.5.23", "--output", str(tmp_path / "out")])
    assert '--linear-attn-prefill-backend \\"flashinfer\\"' in capsys.readouterr().out


def _sweeper_candidate(**overrides):
    config = {
        "deployment_mode": "agg",
        "model_name": "Qwen/Qwen3.5-35B-A3B",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "hardware_sku": "h200_sxm",
        "context_length": 8192,
        "tp": 4,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp": 4,
        "moe_ep": 1,
        "replicas": 1,
        "used_gpus": 4,
        "agg_max_num_batched_tokens": 8192,
        "agg_max_num_seqs": 256,
        "agg_block_size": 64,
        "agg_gpu_memory_utilization": 0.9,
        "agg_enable_prefix_caching": True,
        **overrides,
    }
    return {"config": config, "used_gpus": config["used_gpus"], "score": 1.0, "metrics": {}}


def _sweeper_request(**overrides):
    return _request(_sweeper_candidate(**overrides))


def _disagg_sweeper_candidate(**overrides):
    role = {
        "tp": 4,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp": 4,
        "moe_ep": 1,
        "replicas": 1,
        "max_num_batched_tokens": 8192,
        "block_size": 64,
        "gpu_memory_utilization": 0.9,
        "enable_prefix_caching": True,
    }
    config = {
        "deployment_mode": "disagg",
        "model_name": "Qwen/Qwen3.5-35B-A3B",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "hardware_sku": "h200_sxm",
        "context_length": 8192,
        **{f"prefill_{key}": value for key, value in role.items()},
        "prefill_max_num_seqs": 4,
        **{f"decode_{key}": value for key, value in role.items()},
        "decode_max_num_seqs": 256,
        "used_gpus": 8,
        **overrides,
    }
    return {"config": config, "used_gpus": config["used_gpus"], "score": 1.0, "metrics": {}}


def _request(candidate):
    return from_sweeper_candidate(
        candidate,
        workload={"isl": 4000, "osl": 1000},
        model_facts=ModelFacts(is_moe=True, architecture="Qwen3_5MoeForConditionalGeneration"),
        generator_overrides={"K8sConfig": {"k8s_image": "example/sglang:0.5.23"}},
    )


def test_sweeper_candidate_lanes_reach_every_role():
    request = _sweeper_request(linear_attention_prefill_backend="flashinfer", linear_attention_decode_backend="triton")
    agg = to_legacy_params(request)["params"]["agg"]
    assert (agg["linear_attention_prefill_backend"], agg["linear_attention_decode_backend"]) == ("flashinfer", "triton")
    assert _flags(generate_from_request(request)["cli_args_agg"]) == {
        "--linear-attn-prefill-backend": "flashinfer",
        "--linear-attn-decode-backend": "triton",
    }
    unset = _sweeper_request()
    assert not {"linear_attention_prefill_backend", "linear_attention_decode_backend"} & set(
        to_legacy_params(unset)["params"]["agg"]
    )
    assert _flags(generate_from_request(unset)["cli_args_agg"]) == {}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"backend": "vllm", "backend_version": "0.20.1"}, "requires the SGLang backend"),
        ({}, "must be one of"),
    ],
)
def test_sweeper_candidate_rejects_a_lane_it_cannot_launch(overrides, message):
    lane = "cutedsl" if not overrides else "triton"
    with pytest.raises(SweeperCandidateError, match=message):
        _sweeper_request(linear_attention_decode_backend=lane, **overrides)


@pytest.mark.parametrize(
    "field", ["linear_attention_prefill_backend", "linear_attention_decode_backend", "linear_attention_verify_backend"]
)
def test_sweeper_candidate_rejects_a_false_lane_selector(field):
    # False is not a lane: it fails validation instead of falling back to SGLang's default lane.
    with pytest.raises(SweeperCandidateError, match="must be one of"):
        _sweeper_request(**{field: False})
    # A False ReplaySSM switch is a valid "off" and renders no flag.
    assert (
        "--enable-linear-replayssm-spec"
        not in generate_from_request(_sweeper_request(linear_attention_replayssm_spec=False))["cli_args_agg"]
    )


VERIFY_FLAG = "--linear-attn-verify-backend"
REPLAYSSM_FLAG = "--enable-linear-replayssm-spec"


def _verify_flags(cli_args: str) -> dict[str, str | bool]:
    tokens = shlex.split(cli_args)
    flags: dict[str, str | bool] = {}
    if VERIFY_FLAG in tokens:
        flags[VERIFY_FLAG] = tokens[tokens.index(VERIFY_FLAG) + 1]
    if REPLAYSSM_FLAG in tokens:
        assert tokens.count(REPLAYSSM_FLAG) == 1
        flags[REPLAYSSM_FLAG] = True
    return flags


# 0.5.17-0.5.19 floor-match cli_args.0.5.17.j2, 0.5.20 and later cli_args.0.5.20.j2.
@pytest.mark.parametrize("version", ["0.5.17", "0.5.19", "0.5.21", "0.5.23"])
def test_verify_selectors_render_sglang_flags_and_unset_renders_nothing(version):
    result = _params(version=version, verify="flashinfer", replayssm_spec=True)
    agg = result["params"]["agg"]
    assert (agg["linear_attention_verify_backend"], agg["linear_attention_replayssm_spec"]) == ("flashinfer", True)
    artifacts = generate_backend_artifacts(result, "sglang", backend_version=version, deployment_target="dynamo-j2")
    assert _verify_flags(artifacts["cli_args_agg"]) == {VERIFY_FLAG: "flashinfer", REPLAYSSM_FLAG: True}

    unset = _params(version=version)
    assert not {"linear_attention_verify_backend", "linear_attention_replayssm_spec"} & set(unset["params"]["agg"])
    artifacts = generate_backend_artifacts(unset, "sglang", backend_version=version, deployment_target="dynamo-j2")
    assert _verify_flags(artifacts["cli_args_agg"]) == {}


def test_replayssm_spec_stays_off_the_prefill_worker():
    # SGLang refuses --enable-linear-replayssm-spec on a PD prefill server.
    result = _params(serving_mode="disagg", verify="triton", replayssm_spec=True)
    assert "linear_attention_replayssm_spec" not in result["params"]["prefill"]
    artifacts = generate_backend_artifacts(result, "sglang", backend_version="0.5.23", deployment_target="dynamo-j2")
    assert _verify_flags(artifacts["cli_args_prefill"]) == {VERIFY_FLAG: "triton"}
    assert _verify_flags(artifacts["cli_args_decode"]) == {VERIFY_FLAG: "triton", REPLAYSSM_FLAG: True}
    # A saved generator config that puts it on the prefill worker fails to render.
    result["params"]["prefill"]["linear_attention_replayssm_spec"] = True
    with pytest.raises(ValueError, match="prefill worker: linear_attention_replayssm_spec=True .* PD prefill server"):
        generate_backend_artifacts(result, "sglang", backend_version="0.5.23", deployment_target="dynamo-j2")


# 0.5.15 and 0.5.16 floor-match cli_args.0.5.15.j2, which has neither flag (SGLang adds them in 0.5.17).
@pytest.mark.parametrize("generated_version", ["0.5.16", "0.5.15", "0.5.11"])
@pytest.mark.parametrize(
    ("selectors", "flag"),
    [({"verify": "triton"}, VERIFY_FLAG), ({"replayssm_spec": True}, REPLAYSSM_FLAG)],
)
def test_render_fails_when_the_template_predates_the_verify_flags(generated_version, selectors, flag):
    result = _params(**selectors)
    with pytest.raises(ValueError, match=rf"was not rendered as {flag}.*from SGLang 0\.5\.17"):
        generate_backend_artifacts(result, "sglang", backend_version=generated_version, deployment_target="dynamo-j2")
    # The prefill and decode lanes still render on these templates.
    lanes = _params(prefill="triton")
    generate_backend_artifacts(lanes, "sglang", backend_version=generated_version, deployment_target="dynamo-j2")


@pytest.mark.parametrize(
    ("backend", "selectors", "message"),
    [
        ("vllm", {"verify": "triton"}, "linear_attention_verify_backend='triton' requires the SGLang backend"),
        ("trtllm", {"replayssm_spec": True}, "linear_attention_replayssm_spec=True requires the SGLang backend"),
        ("sglang", {"verify": "nv_cutedsl"}, "must be one of"),
        ("sglang", {"replayssm_spec": "true"}, "must be a boolean"),
    ],
)
def test_sweeper_candidate_rejects_verify_selectors_no_backend_can_launch(backend, selectors, message):
    versions = {"sglang": "0.5.23", "vllm": "0.20.1", "trtllm": "1.3.0rc14"}
    fields = {
        "linear_attention_verify_backend": selectors.get("verify"),
        "linear_attention_replayssm_spec": selectors.get("replayssm_spec"),
    }
    fields = {field: value for field, value in fields.items() if value is not None}
    with pytest.raises(SweeperCandidateError, match=message):
        _sweeper_request(backend=backend, backend_version=versions[backend], **fields)


def test_rerendering_verify_selectors_for_another_backend_fails():
    result = _params(replayssm_spec=True)
    with pytest.raises(ValueError, match="linear_attention_replayssm_spec=True requires the SGLang backend"):
        generate_backend_artifacts(result, "vllm", backend_version="0.20.1", deployment_target="dynamo-j2")


def test_sweeper_candidate_verify_selectors_reach_the_verifying_roles():
    request = _sweeper_request(linear_attention_verify_backend="flashinfer", linear_attention_replayssm_spec=True)
    agg = to_legacy_params(request)["params"]["agg"]
    assert (agg["linear_attention_verify_backend"], agg["linear_attention_replayssm_spec"]) == ("flashinfer", True)
    assert _verify_flags(generate_from_request(request)["cli_args_agg"]) == {
        VERIFY_FLAG: "flashinfer",
        REPLAYSSM_FLAG: True,
    }
    unset = _sweeper_request(linear_attention_replayssm_spec=False)
    assert not {"linear_attention_verify_backend", "linear_attention_replayssm_spec"} & set(
        to_legacy_params(unset)["params"]["agg"]
    )
    with pytest.raises(SweeperCandidateError, match="requires the SGLang backend"):
        _sweeper_request(linear_attention_replayssm_spec=True, backend="vllm", backend_version="0.20.1")
