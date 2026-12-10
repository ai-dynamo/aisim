# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-check generator output with the repository's serving-default oracle.

This suite runs in the contracts shard from the repository root, where the
accuracy scripts and their dependencies are installed.
"""

import copy
import json
import subprocess

import pytest
import yaml

from aisim.generator.api import generate_from_request
from aisim.generator.request import ModelFacts, SweeperCandidateError, from_sweeper_candidate
from python.aisim.tests.unit.generator.test_sweeper_request import _agg_candidate, _disagg_candidate
from python.aisim.tests.unit.generator.test_sweeper_runtime_contracts import _with_identity

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _isolate_checkpoint_cache(monkeypatch, tmp_path):
    from aisim_core.sdk import hf_model_files

    monkeypatch.setattr(hf_model_files, "default_cache_root", lambda: tmp_path / "hf-model-configs")


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["external", "estimator"])
@pytest.mark.parametrize("version", ["0.10.2", "0.11.0"])
@pytest.mark.parametrize("model", ["nvidia/Llama-3.1-70B-Instruct-FP8", "Qwen/Qwen3-32B-FP8"])
def test_vllm_legacy_bf16_checks_checkpoint_auto_precision(mode, source, version, model, tmp_path):
    from aisim_core.sdk.utils import _load_model_config_documents
    from python.aisim.tests.unit.generator.test_sweeper_request import _cli_flag_value

    _, checkpoint = _load_model_config_documents(model, include_processor=False)
    # The ModelOpt sidecar explicitly requests FP8 KV. The block-FP8 weight
    # checkpoint has BF16 compute and no KV quantization declaration.
    quantized_kv = model.startswith("nvidia/")
    if quantized_kv:
        assert checkpoint["hf_quant_config"]["quantization"]["kv_cache_quant_algo"] == "FP8"
    else:
        assert checkpoint["torch_dtype"] == "bfloat16"
        assert "kv_cache_scheme" not in checkpoint["quantization_config"]
    candidate = _with_identity(
        (_agg_candidate if mode == "agg" else _disagg_candidate)(
            model_name=model, backend="vllm", backend_version=version, adapters={}
        ),
        source,
        {"kvcache_quant_mode": "bfloat16"},
    )

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": f"vllm/vllm-openai:v{version}"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture=checkpoint["architectures"][0]),
                output_dir=str(tmp_path / "generated"),
            )
        )

    if quantized_kv and version != "0.11.0":
        with pytest.raises(SweeperCandidateError, match="vLLM cannot preserve evaluated BF16 KV"):
            export()
        assert not (tmp_path / "generated").exists()
    else:
        artifacts = export()
        for role in ("agg",) if mode == "agg" else ("prefill", "decode"):
            assert _cli_flag_value(artifacts[f"cli_args_{role}"], "--kv-cache-dtype") == (
                "bfloat16" if version == "0.11.0" else "auto"
            )
        subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)


@pytest.mark.parametrize("location", ["local", "cached"])
@pytest.mark.parametrize("partial_facts", [False, True])
@pytest.mark.parametrize(
    "version,inline,sidecar,expected",
    [
        ("1.3.0rc21", None, {"kv_cache_quant_algo": "FP8"}, "fp8"),
        ("1.3.0rc21", "FP8", {"quantization": {"kv_cache_quant_algo": "NO_QUANT"}}, "bf16"),
        ("1.3.0rc21", "NO_QUANT", {"quantization": {"kv_cache_quant_algo": "FP8"}}, "fp8"),
        ("1.3.0rc21", "FP8", None, "fp8"),
        ("1.3.0rc14", "FP8", {"quantization": {"kv_cache_quant_algo": "NO_QUANT"}}, "bf16"),
        ("1.3.0rc14", None, {"kv_cache_quant_algo": "FP8"}, None),
    ],
)
def test_trtllm_bf16_uses_available_checkpoint_and_serving_sidecar_precedence(
    location, partial_facts, version, inline, sidecar, expected, monkeypatch, tmp_path
):
    from aisim_core.sdk import hf_model_files, utils
    from scripts.e2e_accuracy.source.defaults.framework_defaults import _effective_auto_kv_dtype

    raw = copy.deepcopy(utils._load_model_config_documents("Qwen/Qwen3-32B", include_processor=False)[1])
    raw["torch_dtype"] = "bfloat16"
    raw["quantization_config"] = {"quant_method": "modelopt", "kv_cache_quant_algo": inline}
    checkpoint = {**raw, "hf_quant_config": sidecar}
    assert _effective_auto_kv_dtype({}, "trtllm", version, checkpoint) == expected
    if location == "local":
        path = tmp_path / "checkpoint"
        path.mkdir()
        (path / "config.json").write_text(json.dumps(raw))
        if sidecar is not None:
            (path / "hf_quant_config.json").write_text(json.dumps(sidecar))
        model = str(path)
    else:
        # Distinct immutable identities keep the loader's process cache from
        # sharing metadata between independently parameterized checkpoints.
        model, sha = f"synthetic/{tmp_path.name}", "a" * 40
        cache = hf_model_files.ModelFileCache()
        cache.write(model, sha, "config.json", json.dumps(raw).encode())
        if sidecar is None:
            cache.mark_absent(model, sha, "hf_quant_config.json")
        else:
            cache.write(model, sha, "hf_quant_config.json", json.dumps(sidecar).encode())
        cache.pin(model, "main", sha)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setattr(hf_model_files, "make_transport", lambda: pytest.fail("checkpoint lookup must use the cache"))
    candidate = _agg_candidate(
        model_name=model, backend="trtllm", backend_version=version, kvcache_quant_mode="bfloat16", adapters={}
    )

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False) if partial_facts else None,
                output_dir=str(tmp_path / "generated"),
            )
        )

    if expected == "bf16":
        artifacts = export()
        assert yaml.safe_load(artifacts["extra_engine_args_agg.yaml"])["kv_cache_config"]["dtype"] == "auto"
        subprocess.run(["bash", "-n", str(tmp_path / "generated/run_0.sh")], check=True)
    else:
        with pytest.raises(SweeperCandidateError, match="cannot preserve evaluated BF16 KV"):
            export()
        assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("source", ["external", "estimator"])
def test_trtllm_bf16_rejects_checkpoint_fp8_default(mode, source, tmp_path):
    from aisim_core.sdk.utils import _load_model_config_documents
    from scripts.e2e_accuracy.source.defaults.framework_defaults import _effective_auto_kv_dtype

    model = "nvidia/Llama-3.1-70B-Instruct-FP8"
    _, checkpoint = _load_model_config_documents(model, include_processor=False)
    # Independent runtime-default resolver: the bundled ModelOpt sidecar wins
    # over BF16 model compute precision when the engine YAML says 'auto'.
    assert _effective_auto_kv_dtype({}, "trtllm", "1.3.0rc21", checkpoint) == "fp8"
    candidate = _with_identity(
        (_agg_candidate if mode == "agg" else _disagg_candidate)(
            model_name=model,
            backend="trtllm",
            backend_version="1.3.0rc21",
            adapters={},
        ),
        source,
        {"kvcache_quant_mode": "bfloat16"},
    )
    with pytest.raises(SweeperCandidateError, match="cannot preserve evaluated BF16 KV.*checkpoint.*'fp8'"):
        generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False, architecture="LlamaForCausalLM"),
                output_dir=str(tmp_path / "generated"),
            )
        )
    assert not (tmp_path / "generated").exists()


@pytest.mark.parametrize(
    "dtype_fields,accepted",
    [
        ({"torch_dtype": "float16"}, False),
        ({"torch_dtype": "bfloat16"}, True),
        ({"torch_dtype": "float16", "dtype": "bfloat16"}, True),
        ({"torch_dtype": "bfloat16", "dtype": "float16"}, False),
        ({"torch_dtype": "bfloat16", "text_config": {"torch_dtype": "float16"}}, False),
        ({"torch_dtype": "float16", "text_config": {"dtype": "bfloat16"}}, True),
        ({}, True),
    ],
)
def test_trtllm_bf16_checks_effective_unquantized_model_dtype(dtype_fields, accepted, tmp_path):
    from aisim_core.sdk.utils import _load_model_config_documents
    from scripts.e2e_accuracy.source.defaults.framework_defaults import _effective_auto_kv_dtype

    raw = copy.deepcopy(_load_model_config_documents("Qwen/Qwen3-32B", include_processor=False)[1])
    for key in ("dtype", "torch_dtype", "text_config"):
        raw.pop(key, None)
    raw.update(dtype_fields)
    raw["quantization_config"] = {"quant_method": "modelopt", "kv_cache_quant_algo": "NO_QUANT"}
    # Independent serving-default resolver, not the generator's validator.
    effective = _effective_auto_kv_dtype({}, "trtllm", "1.3.0rc21", {**raw, "hf_quant_config": None})
    assert (effective == "bf16") == accepted
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(raw))
    candidate = _agg_candidate(
        model_name=str(checkpoint),
        backend="trtllm",
        backend_version="1.3.0rc21",
        kvcache_quant_mode="bfloat16",
        adapters={},
    )

    def export():
        return generate_from_request(
            from_sweeper_candidate(
                candidate,
                generator_overrides={"K8sConfig.k8s_image": "serving:test"},
                workload={"isl": 1024, "osl": 128},
                model_facts=ModelFacts(is_moe=False),
                output_dir=str(tmp_path / "generated"),
            )
        )

    if accepted:
        assert yaml.safe_load(export()["extra_engine_args_agg.yaml"])["kv_cache_config"]["dtype"] == "auto"
    else:
        with pytest.raises(SweeperCandidateError, match="cannot preserve evaluated BF16 KV.*checkpoint model dtype"):
            export()
        assert not (tmp_path / "generated").exists()
