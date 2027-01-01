# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the docs say about the two vLLM producers stays in step with the collector and the launcher.

A page is held to what a reader acts on: a release, an option, a name, a number, an exit code, a command. It is not held
to its wording. The documented commands of the collector are planned by the real planner, with a model configuration of
the repository in the place of a download.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest
import yaml
from collector.fpm_forward import cli, database, vllm_backend
from collector.fpm_forward.config import (
    CONTENT_SOURCES,
    FPM_KV_WARMUP_DEFAULTS,
    SELFBENCH_PLAN_FIELDS,
    TIMING_SOURCES,
    default_vllm_producer,
)
from collector.fpm_forward.runtime import selfbench_contract, vllmbench_grid, vllmbench_rules, vllmbench_timing
from collector.fpm_forward.selfbench_entries import SHELL_REFUSED

from aisim import fpm_contract

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[4]
COLLECTOR_README = "python/aisim/collector/README.md"
IMPLEMENTATION = "docs/perf-model/fpm-self-service/implementation.md"
EXAMPLES = "docs/perf-model/fpm-self-service/examples.md"
WHOLE_FORWARD = "docs/perf-model/methods/whole-forward.md"
# The pages that say which image a producer runs in.
IMAGE_PAGES = (
    COLLECTOR_README,
    IMPLEMENTATION,
    EXAMPLES,
    "docs/perf-model/fpm-self-service/README.md",
    "docs/perf-model/collector/README.md",
    "docs/perf-model/power.md",
    "docs/perf-model/support-matrix.md",
    "docs/glm53flash-fpm.md",
    ".agents/skills/aisim-onboard/SKILL.md",
)
SECTION = "vLLM producers"
MODEL_CONFIGS = Path(__file__).parent / "collector/fixtures/vllmbench_published_rows"


def _text(relative: str) -> str:
    return (REPO / relative).read_text(encoding="utf-8")


def _section(text: str, heading: str) -> str:
    """The text under one heading, up to the next heading of the same or a higher level."""
    match = re.search(rf"^(#+) {re.escape(heading)}\n", text, re.MULTILINE)
    assert match, heading
    following = re.search(rf"^#{{1,{len(match.group(1))}}} ", text[match.end() :], re.MULTILINE)
    return text[match.end() : match.end() + following.start() if following else len(text)]


def _row(section: str, first_cell: str) -> list[str]:
    """The cells of the one table row that starts with ``first_cell``."""
    (row,) = [line for line in section.splitlines() if line.startswith(f"| {first_cell} |")]
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def _names(text: str) -> set[str]:
    return set(re.findall(r"\bDYN_[A-Z0-9_]+\b", text))


def _paragraphs(text: str) -> list[str]:
    """Each table row, and each other block of text as one line."""
    found = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.splitlines()
        found.extend(line for line in lines if line.startswith("|"))
        found.append(" ".join(line.strip() for line in lines if not line.startswith("|")))
    return [paragraph for paragraph in found if paragraph]


@pytest.fixture(scope="module")
def producers() -> str:
    return _section(_text(COLLECTOR_README), SECTION)


def test_the_table_of_the_producers_names_the_default(producers):
    (head,) = [line for line in producers.splitlines() if line.startswith("| |") and "--fpm-vllm-producer" in line]
    (default,) = [cell for cell in head.split("|") if "(default)" in cell]
    assert f"--fpm-vllm-producer {default_vllm_producer()}" in default
    assert default_vllm_producer() == fpm_contract.FPM_VLLM_PRODUCER_AISIM


def test_the_image_row_gives_the_floor_and_every_tested_release(producers):
    _name, aisim, dynamo = _row(producers, "Image")
    floor = ".".join(map(str, vllmbench_rules.MIN_SUPPORTED_RELEASE))
    assert f"release {floor} or later" in aisim
    assert "`TESTED_RELEASES`" in aisim and "`runtime/vllmbench_rules.py`" in aisim
    for release in vllmbench_rules.TESTED_RELEASES:
        assert release in aisim, release
    # The image of the other producer, in the words of its refusals.
    assert fpm_contract.FPM_DYNAMO_PRODUCER_IMAGE.removeprefix("a ") in dynamo.replace("`", "")


@pytest.mark.parametrize("page", IMAGE_PAGES)
def test_a_page_that_names_a_release_for_the_launcher_names_the_floor(page):
    floor = ".".join(map(str, vllmbench_rules.MIN_SUPPORTED_RELEASE))
    for paragraph in _paragraphs(_text(page)):
        for release in re.findall(r"stock vLLM image of release (\d+\.\d+\.\d+) or later", paragraph):
            assert release == floor, paragraph[:200]
        for release in re.findall(r"launcher starts on vLLM (\d+\.\d+\.\d+) or later", paragraph):
            assert release == floor, paragraph[:200]


@pytest.mark.parametrize("page", IMAGE_PAGES)
def test_a_page_that_sends_the_reader_to_dynamos_worker_says_what_image_it_needs(page):
    text = " ".join(_text(page).split())
    if re.search(r"-vllm-producer dynamo", text):
        assert "Dynamo vLLM runtime image whose worker has `--benchmark-mode`" in text


def test_the_clock_table_has_the_words_of_the_option_and_the_first_release_with_gpu_timing(producers):
    clock = producers[producers.index("**The clock.**") : producers.index("**The published rows**")]
    words = re.findall(r"^\| `([a-z-]+)`", clock, re.MULTILINE)
    assert sorted(words) == sorted(TIMING_SOURCES)
    first = ".".join(map(str, vllmbench_timing.MIN_GPU_TIMING_VERSION))
    assert f"{first} or later" in clock
    for reason in (vllmbench_rules.REASON_GPU_TIMING_INVALID, vllmbench_rules.REASON_GPU_TIMING_UNAVAILABLE):
        assert f"`{reason}`" in clock


def test_the_table_of_the_rows_has_both_policies_and_the_columns_of_gpu_timed_rows(producers):
    rows = producers[producers.index("**The published rows**") :]
    _clock, policy, columns = _row(rows, "`cuda-event`")
    assert policy == f"`{database.VLLM_SELFBENCH_CUDA_POLICY}`"
    for column in database._CUDA_ROW_COLUMNS:
        assert f"`{column}`" in columns
    assert f"`{database.GPU_TIMING_SCOPE}`" in columns
    assert f"`{database.SINGLE_SAMPLE_MEASUREMENT_POLICY}`" in _row(rows, "`host`")[1]
    whole_forward = _text(WHOLE_FORWARD)
    for needed in (database.VLLM_SELFBENCH_CUDA_POLICY, "`--distributed-executor-backend mp`"):
        assert needed in whole_forward


def test_the_exit_codes_are_those_of_the_contract(producers):
    codes = {int(code) for code in re.findall(r"^\| (\d+) \| ", producers, re.MULTILINE)}
    assert codes == {
        selfbench_contract.EXIT_COMPLETE,
        selfbench_contract.EXIT_REJECTED,
        selfbench_contract.EXIT_FAILED,
        selfbench_contract.EXIT_TIME_BUDGET,
        selfbench_contract.EXIT_INTERNAL,
    }


def test_the_failures_of_the_text_dataset_are_those_of_the_contract(producers):
    failures = producers[producers.index("- **A failure**") : producers.index("- **A stop**")]
    assert {
        selfbench_contract.REASON_DATASET_UNAVAILABLE,
        selfbench_contract.REASON_DATASET_DIGEST_MISMATCH,
        selfbench_contract.REASON_DATASET_EMPTY,
        selfbench_contract.REASON_TOKENIZER_UNAVAILABLE,
        selfbench_contract.REASON_CONTENT_TOO_SHALLOW,
    } <= set(re.findall(r"`([a-z_]+)`", failures))


def test_the_versions_whose_dense_decode_rows_are_left_out_are_those_of_the_collector(producers):
    contexts = producers[
        producers.index("**A dense model** gets fabricated") : producers.index("**What a cell runs.**")
    ]
    config = json.loads((MODEL_CONFIGS / "qwen3-config.json").read_text())
    named = set(re.findall(r"\b\d+\.\d+\.\d+(?:\+[a-z0-9]+)?", contexts))
    left_out = {version for version in named if database.dense_decode_unqualified(version, config)}
    assert (named, left_out) == ({"0.35.0", "0.35.0+cu130", "0.36.0"}, {"0.35.0+cu130", "0.36.0"})


@pytest.mark.parametrize("page", [COLLECTOR_README, IMPLEMENTATION, EXAMPLES])
def test_the_time_budget_of_the_pages_is_the_default_of_a_request(page):
    text = _text(page) if page == EXAMPLES else _section(_text(page), SECTION)
    assert f"{vllm_backend._TIME_BUDGET_SECONDS:,} seconds" in " ".join(text.split())


def test_the_settings_of_a_cell_are_the_options_of_the_request(producers):
    settings = producers[producers.index("**Settings of a cell.**") : producers.index("**`DYN_*` names.**")]
    assert {option for *_rest, option in SELFBENCH_PLAN_FIELDS} == set(
        re.findall(r"^\| `(--fpm-[a-z-]+)", settings, re.M)
    )
    assert set(re.findall(r"--fpm-engine-option ([a-z_]+)=", settings)) == set(vllmbench_rules.OPERATOR_OPTIONS)
    assert f"`{vllmbench_rules.DEFAULT_REPEAT_THRESHOLD_TOKENS}` by default" in settings
    assert f"`{vllmbench_rules.DEFAULT_GC_FREEZE_INTERVAL_SECONDS:g}` by default" in settings
    assert vllmbench_grid.DEFAULT_DECODE_REPEATS == 3 and "three steady steps" in settings
    assert "seeded_token_ids" in CONTENT_SOURCES and "`seeded_token_ids`" in settings


def test_every_retired_name_stands_in_the_row_of_what_happens_to_it(producers):
    names = producers[producers.index("**`DYN_*` names.**") :]
    every = set(selfbench_contract.RETIRED_ENV_NAMES)
    assert f"none of the {len(every)} `DYN_*` names" in names
    granularities = {name for name in every if name.endswith("_GRANULARITY")}
    assert len(granularities) == 5 and "five `DYN_BENCHMARK_*_GRANULARITY` names" in names

    def row(first_cell: str) -> set[str]:
        return {name for name in _names(_row(names, first_cell)[1]) if name in every}

    taken, refused, without_effect = (
        row(cell) for cell in ("Taken into the request", "Refused", "No effect, reported")
    )
    refused |= granularities
    assert not taken & refused and not taken & without_effect and not refused & without_effect
    assert taken | refused | without_effect == every
    table = vllm_backend._OPERATOR_ENTRIES
    # The collector's list of a prefill cell always sets this cap, so its entry reaches no request.
    always_set = {"DYN_PREFILL_MAX_KV_READ_TOKEN_SAMPLES"}
    assert taken == {name for name, entry in table.items() if entry.field is not None} - always_set


def test_the_names_that_slurm_only_reports_are_those_of_the_table(producers):
    names = producers[producers.index("A name in the pod spec") : producers.index("**Refused when the plan is made**")]
    table = vllm_backend._OPERATOR_ENTRIES
    reported = {name for name, entry in table.items() if entry.shell != SHELL_REFUSED}
    assert _names(names) == reported
    assert set(FPM_KV_WARMUP_DEFAULTS) < reported
    assert f"one of {len(table) - len(reported)} of the names" in " ".join(names.split())


def _commands(page: str, start: str) -> list[list[str]]:
    """The commands of a page's bash blocks that start with ``start``, as words."""
    found = []
    for block in re.findall(r"^```bash\n(.*?)^```", _text(page), re.MULTILINE | re.DOTALL):
        for command in re.split(r"\n(?=\S)", block.replace("\\\n", " ")):
            if command.startswith(start) and '"${' not in command:
                found.append(
                    shlex.split(re.sub(r"<([^<>]*)>", lambda place: place.group(1).replace(" ", "-"), command))
                )
    return found


def _collections() -> list[list[str]]:
    commands = _commands(COLLECTOR_README, "python3 -m collector.fpm_forward ")
    return [words[3:] for words in commands if "--plan-only" in words and "sglang" not in words]


def test_the_collector_readme_has_a_command_for_the_default_producer():
    named = [words[words.index("--model-path") + 1] for words in _collections()]
    assert "Qwen/Qwen3-0.6B" in named


@pytest.mark.parametrize("words", _collections(), ids=lambda words: words[words.index("--model-path") + 1])
def test_a_documented_command_of_the_collector_is_planned(words, tmp_path, capsys, monkeypatch):
    for name in selfbench_contract.RETIRED_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    config = "qwen3-config.json" if "Qwen3" in words[words.index("--model-path") + 1] else "granite-moe-config.json"
    places = ["--checkpoint-dir", str(tmp_path / "checkpoints"), "--fpm-artifact-root", str(tmp_path / "artifacts")]
    assert cli.main([*words, "--fpm-model-config", str(MODEL_CONFIGS / config), *places]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["options"]["vllm_producer"] == default_vllm_producer()
    assert {cell["workload_kind"] for cell in plan["cells"]} == {"prefill", "decode"}
    # The image that the command names is a key the Generator reads.
    (image,) = [word for word in words if word.startswith("K8sConfig.")]
    assert yaml.safe_load(image.split("=", 1)[1])


def test_a_guided_example_names_the_producer_that_its_image_needs():
    text = _text(EXAMPLES)
    examples = {
        heading[0]: body for heading, body in re.findall(r"^## Example (.*?)\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    }
    for letter, dynamo in (("B", True), ("F", True), ("G", False)):
        (arguments,) = re.findall(r"^init_args=\(\n(.*?)^\)", examples[letter], re.M | re.S)
        assert ("--vllm-producer dynamo" in arguments) is dynamo, letter
