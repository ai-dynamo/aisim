# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Guided onboarding names the self-benchmark of the request's vLLM producer, not Dynamo's for every request."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

import aisim.main as cli
from aisim import fpm_contract, support
from aisim.support.schema import CollectionSpec

from .test_onboard_model_config import _CONFIG, _OVERRIDES, _args, _files, _terminal
from .test_support_cli import _init_args

pytestmark = pytest.mark.unit

_PRODUCERS = (("aisim", ()), ("dynamo", ("--vllm-producer", "dynamo")))
_BENCHMARKS = {"aisim": "AISim's vLLM self-benchmark", "dynamo": "Dynamo self-benchmark"}


def test_the_init_help_does_not_give_the_grid_to_dynamo_alone(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["onboard", "init", "--help"])
    assert stopped.value.code == 0
    # The help formatter wraps lines, also at a hyphen, so compare without white space.
    text = "".join(capsys.readouterr().out.split())
    assert "Dynamoself-benchmarkcombines" not in text
    expected = "the vLLM self-benchmark (AISim's launcher by default, Dynamo's worker with --vllm-producer dynamo)"
    assert "".join(expected.split()) in text


@pytest.mark.parametrize("producer,flags", _PRODUCERS)
def test_the_profile_review_names_the_self_benchmark_of_the_producer(tmp_path, monkeypatch, capsys, producer, flags):
    source, resources = _files(
        tmp_path,
        config=dict(_CONFIG),
        overrides={"fmha_quant_mode": "bfloat16", "comm_quant_mode": "half", "kv_cache_dtype": "bfloat16"},
    )
    _terminal(monkeypatch, ["accept"])
    args = [*_args(tmp_path / "request.yaml", source, resources), "--interactive", *flags]
    assert cli.main(args) == 0
    review = capsys.readouterr().out.rsplit("Review FPM profile before saving:", 1)[1]
    other = _BENCHMARKS["dynamo" if producer == "aisim" else "aisim"]
    assert f"vLLM loads the model and allocates caches; {_BENCHMARKS[producer]} generates and measures the grid." in (
        review
    )
    assert other not in review
    assert "Dynamo combines them" not in review
    assert "The self-benchmark combines them with image sampling defaults" in review


@pytest.mark.parametrize("producer,flags", _PRODUCERS)
def test_the_plan_names_the_self_benchmark_of_the_producer_in_every_sentence(tmp_path, capsys, producer, flags):
    path, root = tmp_path / "request.yaml", tmp_path / "plan"
    assert cli.main([*_init_args(path), *flags]) == 0
    assert cli.main(["onboard", "plan", "-c", str(path), "--output-dir", str(root)]) == 0
    capsys.readouterr()
    text = (root / "support-plan.json").read_text()
    plan = json.loads(text)
    other = _BENCHMARKS["dynamo" if producer == "aisim" else "aisim"]
    assert other not in text
    assert plan["fpm"]["sampling"].startswith(f"{_BENCHMARKS[producer]} generates the prefill/decode grid")
    prerequisite = "a stock vLLM image" if producer == "aisim" else "compatible Dynamo self-benchmark runtime"
    assert prerequisite in text


@pytest.mark.parametrize("producer,flags", _PRODUCERS)
def test_the_plan_of_a_serving_role_names_the_self_benchmark_of_the_producer(tmp_path, capsys, producer, flags):
    path, root = tmp_path / "request.yaml", tmp_path / "plan"
    assert cli.main([*_init_args(path), "--worker-type", "decode", *flags]) == 0
    assert cli.main(["onboard", "plan", "-c", str(path), "--output-dir", str(root)]) == 0
    capsys.readouterr()
    text = (root / "support-plan.json").read_text()
    other = _BENCHMARKS["dynamo" if producer == "aisim" else "aisim"]
    assert other not in text
    assert json.loads(text)["fpm"]["sampling"].startswith(
        f"{_BENCHMARKS[producer]} generates only the decode grid for this accepted role."
    )


# ---------------------------------------------------------------------------------------------------------------
# A text that sends the user to Dynamo's worker names the image that worker needs
# ---------------------------------------------------------------------------------------------------------------

_SUPPORT = Path(support.__file__).parent
_SENDS_TO_DYNAMO = ("vllm_producer: dynamo", "--vllm-producer dynamo")
# The texts that name the selection of Dynamo's worker without the image, by file and a part of the text, each
# with the reason.
_WITHOUT_THE_IMAGE = {
    # The description of onboard init says who generates the grid. The help of --vllm-producer, in the same
    # output, names the image.
    ("cli.py", "Dynamo's worker with --vllm-producer dynamo) combines them"),
}


def _texts(tree: ast.Module):
    """Every string expression of a module, as (line, literal text, interpolated names); docstrings are left out."""
    skipped = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            skipped.update(id(part) for part in ast.walk(node) if part is not node)
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            skipped.add(id(body[0].value))
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        if isinstance(node, ast.JoinedStr):
            literal = "".join(part.value for part in node.values if isinstance(part, ast.Constant))
            names = {ast.unparse(part.value) for part in node.values if isinstance(part, ast.FormattedValue)}
            yield node.lineno, literal, names
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.lineno, node.value, set()


def test_every_text_that_sends_the_user_to_dynamos_worker_names_its_image():
    sending, missing = 0, []
    for path in sorted(_SUPPORT.glob("*.py")):
        for line, literal, names in _texts(ast.parse(path.read_text())):
            if not any(phrase in literal for phrase in _SENDS_TO_DYNAMO):
                continue
            sending += 1
            named = any(name.split(".")[-1] == "FPM_DYNAMO_PRODUCER_IMAGE" for name in names)
            allowed = any(path.name == name and part in literal for name, part in _WITHOUT_THE_IMAGE)
            if not named and not allowed:
                missing.append(f"{path.name}:{line}: {literal[:100]}")
    assert not missing
    # The refusals of the request, of init, of the probe and of the collector command, the memory note, the
    # description of onboard init, the stop of init for a runtime probe and the hint after a collector refusal.
    assert sending >= 8
    assert fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE == "a Dynamo vLLM runtime image whose worker has --benchmark-mode"
    # The refusals of the collector name the image in the same words.
    from collector.fpm_forward import config as collector_config

    assert collector_config.DYNAMO_PRODUCER_IMAGE == fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE


def test_the_help_of_the_producer_option_names_the_image_of_dynamos_worker(capsys):
    with pytest.raises(SystemExit):
        cli.main(["onboard", "init", "--help"])
    text = "".join(capsys.readouterr().out.split())
    expected = f"dynamo: Dynamo's vLLM worker, needed for power, runtime probes and memory observation, the \
GLM-5.3-Flash and DeepSeek-V4.1 adapters and Kimi K3.1; it needs {fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE}."
    assert "".join(expected.split()) in text


def test_the_request_refusal_of_power_names_the_image_of_dynamos_worker():
    with pytest.raises(ValueError) as refusal:
        CollectionSpec.model_validate({"vllm_producer": "aisim", "measure_power": True})
    assert (
        "leave it out, or collect power with vllm_producer: dynamo, which needs "
        f"{fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE}"
    ) in str(refusal.value)


def test_the_plan_of_the_launcher_points_to_the_releases_it_was_run_on(tmp_path, capsys):
    path, root = tmp_path / "request.yaml", tmp_path / "plan"
    assert cli.main(_init_args(path)) == 0
    assert cli.main(["onboard", "plan", "-c", str(path), "--output-dir", str(root)]) == 0
    capsys.readouterr()
    detail = json.loads((root / "support-plan.json").read_text())["prerequisites"][1]["detail"]
    # The oldest release the launcher starts on is not a release it was run on. The plan names neither list of
    # releases; it points to the one page that does.
    assert (
        "a stock vLLM image for AISim's vLLM self-benchmark. The launcher starts on release 0.33.0 or later; the "
        "Image row of the vLLM producers table in python/aisim/collector/README.md names the releases it was run on. "
    ) in detail
    assert "(release 0.33.0 or later)" not in detail
    readme = Path(__file__).parents[2] / "collector" / "README.md"
    assert readme.as_posix().endswith("python/aisim/collector/README.md")
    section = re.split(r"^#+ vLLM producers$", readme.read_text(), maxsplit=1, flags=re.MULTILINE)
    assert len(section) == 2
    table = re.split(r"^#+ ", section[1], maxsplit=1, flags=re.MULTILINE)[0]
    assert any(line.startswith("| Image |") for line in table.splitlines())


# ---------------------------------------------------------------------------------------------------------------
# A text that sends the user to a runtime probe names the worker and the image of the probe
# ---------------------------------------------------------------------------------------------------------------


# The request that names no producer first, then the two producers by name: the probe runs the same worker for each.
@pytest.mark.parametrize(
    "flags", [(), ("--vllm-producer", "aisim"), ("--vllm-producer", "dynamo")], ids=["no-flag", "aisim", "dynamo"]
)
def test_the_stop_for_a_runtime_probe_names_the_worker_and_the_image_of_the_probe(tmp_path, capsys, flags):
    # A recurrent-state marker leaves the cache geometry to the runtime probe, so init stops and saves nothing.
    config = {**_CONFIG, "ssm_cfg": {"d_state": 16}}
    overrides = {
        name: value for name, value in _OVERRIDES.items() if name not in ("kv_bytes_per_token", "cache_layout")
    }
    source, resources = _files(tmp_path, config=config, overrides=overrides)
    path = tmp_path / "request.yaml"
    with pytest.raises(SystemExit) as stopped:
        cli.main([*_args(path, source, resources, framework_version="0.35.0"), *flags])
    assert stopped.value.code == 2
    error = capsys.readouterr().err
    assert "Cache geometry: pending runtime probe" in error and not path.exists()
    assert (
        "The probe runs Dynamo's vLLM worker whatever producer the request names: it needs "
        f"{fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE}, and a draft request that names a producer must name "
        "collection.vllm_producer: dynamo."
    ) in error
    assert error.count("run onboard probe-runtime") == 1


# ---------------------------------------------------------------------------------------------------------------
# A refusal of the collector that names its own producer option gets the field of the request
# ---------------------------------------------------------------------------------------------------------------

_DSV41 = {
    "model": "deepseek-ai/DeepSeek-V4.1-Flash",
    "model_kind": "moe",
    "tensor_parallel": 4,
    "worker_type": "aggregated",
    "gpu": "b200_sxm",
    "framework_version": "0.35.0",
}
_GUIDED_HINT = (
    "onboard collect-fpm takes no --fpm-vllm-producer: the request selects the producer. Set "
    "collection.vllm_producer: dynamo (onboard init --vllm-producer dynamo), which needs "
    f"{fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE}, and plan the request in a new output directory"
)


def _refused_execution(tmp_path, capsys, monkeypatch, observed: str, **init) -> tuple[list[str], str]:
    """Init, plan and preview a request, then execute it on an image of the observed vLLM version.

    Only the revision of the source tree and the version that the image reports are stand-ins. Returns the
    collect-fpm command and the error line of the execution, which the collector's planning refuses.
    """
    from collector.fpm_forward import planner

    from aisim.support import versioning

    monkeypatch.setattr(planner, "_git_revision", lambda: "test-source-revision")
    monkeypatch.setattr(versioning, "detect_runtime_versions", lambda *_, **__: {"backend_version": observed})
    path, root = tmp_path / "request.yaml", tmp_path / "plan"
    assert cli.main(_init_args(path, **init)) == 0
    assert cli.main(["onboard", "plan", "-c", str(path), "--output-dir", str(root)]) == 0
    collect = ["onboard", "collect-fpm", "-c", str(root / "request.yaml"), "--output-dir", str(root)]
    # A request without a profile is previewed without the collector's planning.
    assert cli.main(collect) == 0
    capsys.readouterr()
    with pytest.raises(SystemExit) as stopped:
        cli.main([*collect, "--execute", "--smoke", "--image", f"example/vllm:{observed}"])
    assert stopped.value.code == 2
    (line,) = [line for line in capsys.readouterr().err.splitlines() if "error: " in line]
    return collect, line


@pytest.mark.parametrize("named", [False, True], ids=["no-key", "dynamo"])
def test_a_refusal_of_a_request_of_dynamos_worker_keeps_the_words_of_the_collector(
    tmp_path, capsys, monkeypatch, named
):
    if not named:
        # The request form that was saved before the option existed.
        monkeypatch.setattr("aisim.support.cli.FRESH_REQUEST_VLLM_PRODUCER", None)
    producer = {"vllm_producer": "dynamo"} if named else {}
    _collect, line = _refused_execution(
        tmp_path, capsys, monkeypatch, "0.35.0", **_DSV41, cudagraph_mode="FULL", **producer
    )

    assert line.startswith("python -m collector.fpm_forward: error: ") and "--fpm-enforce-eager" in line
    assert "collection.vllm_producer" not in line and "onboard collect-fpm takes no" not in line


@pytest.mark.parametrize(
    ("observed", "init", "refusal"),
    [
        ("0.35.0", _DSV41, "DeepseekV41ForCausalLM FPM collection is not supported with --fpm-vllm-producer aisim: "),
        (
            "0.32.0",
            {"model": "meta-llama/Meta-Llama-3.1-8B", "framework_version": "0.32.0"},
            "vLLM 0.32.0 is not supported with --fpm-vllm-producer aisim: ",
        ),
    ],
    ids=["model-adapter", "runtime-below-the-launcher"],
)
def test_a_refusal_of_aisims_launcher_gets_the_field_of_the_request(
    tmp_path, capsys, monkeypatch, observed, init, refusal
):
    collect, line = _refused_execution(tmp_path, capsys, monkeypatch, observed, **init)

    # The collector names its own option, which the guided command does not take.
    assert refusal in line and f"--fpm-vllm-producer dynamo needs {fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE}. " in line
    assert line.endswith(_GUIDED_HINT)
    with pytest.raises(SystemExit):
        cli.main([*collect, "--fpm-vllm-producer", "dynamo"])
    assert "unrecognized arguments: --fpm-vllm-producer dynamo" in capsys.readouterr().err


def test_only_a_refusal_that_sends_a_launcher_command_to_the_producer_option_gets_the_hint():
    from argparse import Namespace

    from aisim.support.fpm import _guided_producer_hint

    refusal = (
        "power is not supported with --fpm-vllm-producer aisim: the launcher measures none. "
        f"--fpm-vllm-producer dynamo needs {fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE}"
    )
    # A command that names no producer, and one of Dynamo's worker: the request already selects that worker.
    for producer in (None, "dynamo"):
        assert _guided_producer_hint(Namespace(fpm_vllm_producer=producer), refusal) == ""
    launcher = Namespace(fpm_vllm_producer="aisim")
    # An input error that does not send the user to the other producer.
    assert _guided_producer_hint(launcher, "--fpm-max-num-seqs must be positive") == ""
    assert _guided_producer_hint(launcher, refusal) == ". " + _GUIDED_HINT
