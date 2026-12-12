# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the docs and the evidence record claim about AISim's vLLM producer stays in step with the launcher.

The launcher's constants are read from its source files, not imported: the runtime files are written for the pod and
import each other by their plain names. A page is held to names a reader acts on (a flag, a release, a file, a
field, a section of the record that it links), not to its wording. The evidence record is dated: it is held against
itself and its README, never against the runtime files of the tree, which may change after the record was made.
"""

from __future__ import annotations

import ast
import gzip
import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[4]
RUNTIME = "python/aisim/collector/fpm_forward/runtime"
COLLECTOR_README = "python/aisim/collector/README.md"
IMPLEMENTATION = "docs/perf-model/fpm-self-service/implementation.md"
WHOLE_FORWARD = "docs/perf-model/methods/whole-forward.md"
PLAN = "python/aisim/src/aisim/support/plan.py"
PLANNER = "python/aisim/collector/fpm_forward/planner.py"
EVIDENCE = "benchmarks/evidence/fpm_vllmbench_gpu_timing_20261210"
# The pages that say which image the default vLLM producer runs in.
IMAGE_PAGES = (
    COLLECTOR_README,
    IMPLEMENTATION,
    "docs/perf-model/fpm-self-service/README.md",
    "docs/perf-model/fpm-self-service/examples.md",
    "docs/perf-model/collector/README.md",
    ".agents/skills/aisim-onboard/SKILL.md",
)
# The pages that link the evidence record; some send the reader to one of its sections.
RECORD_LINK_PAGES = (
    *IMAGE_PAGES,
    WHOLE_FORWARD,
    "python/aisim/tests/unit/collector/fixtures/vllmbench_qwen3_06b_vllm_0350/README.md",
)
PRODUCER_ROW_LINK = "collector/README.md#vllm-producers"
SHA256 = re.compile(r"[0-9a-f]{64}")
# How the evidence record names an archive of run directories.
ARCHIVE_NAME = re.compile(r"[\w.-]+\.tar\.gz")
# The reason of a rank that gave its GPU timing up because another rank of its group had none.
PEER_WITHOUT_GPU_TIMING = re.compile(r"rank \d+: gpu_timing_unavailable")
EXECUTOR_FLAG = "--distributed-executor-backend"
# The backend words of vLLM's in-process executors: a launcher run with one prints the warning about the host clock.
IN_PROCESS_BACKEND_WORDS = ("uni", "external_launcher")
# How a text gives the oldest release the launcher starts on.
STARTS_ON = re.compile(r"\bstarts on (?:vLLM |release )?(\d+\.\d+\.\d+) or later")
# How a text bounds the releases that the launcher does not start on.
OLDER_THAN = re.compile(r"\b(?:older than|earlier than|before|below) (?:vLLM |release )?(\d+\.\d+\.\d+)", re.IGNORECASE)


def _text(relative: str) -> str:
    return (REPO / relative).read_text(encoding="utf-8")


def _constant(file_name: str, name: str):
    tree = ast.parse(_text(f"{RUNTIME}/{file_name}"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{file_name} assigns no literal {name}")


def _floor() -> str:
    return ".".join(str(part) for part in _constant("vllmbench_launcher.py", "MIN_SUPPORTED_VERSION"))


def _tested() -> tuple[str, ...]:
    return tuple(_constant("vllmbench_artifact.py", "TESTED_VERSIONS"))


def _section(text: str, heading: str) -> str:
    """The text of one heading, up to the next heading of the same or a higher level."""
    match = re.search(rf"^(#+) {re.escape(heading)}\n", text, re.MULTILINE)
    assert match, heading
    level = len(match.group(1))
    following = re.search(rf"^#{{1,{level}}} ", text[match.end() :], re.MULTILINE)
    return text[match.end() : match.end() + following.start() if following else len(text)]


def _producer_table_links(page: str) -> tuple[str, ...]:
    """How a page links the producer table; the page of the table may link it by its anchor alone."""
    return (PRODUCER_ROW_LINK, "(#vllm-producers)") if page == COLLECTOR_README else (PRODUCER_ROW_LINK,)


def _units(text: str) -> list[str]:
    """Paragraphs and list items as one line each; every table row is a unit of its own."""
    units = []
    for block in re.split(r"\n\s*\n", text):
        rows = [line for line in block.splitlines() if line.startswith("|")]
        prose = " ".join(line.strip() for line in block.splitlines() if not line.startswith("|"))
        units.extend(rows)
        if prose:
            units.append(prose)
    return units


def _anchors(markdown: str) -> set[str]:
    """The link targets inside a page: the anchor GitHub gives each heading, and the anchors set by hand."""
    anchors = set(re.findall(r'<a (?:id|name)="([^"]+)"', markdown))
    prose = re.sub(r"^```.*?^```", "", markdown, flags=re.MULTILINE | re.DOTALL)
    seen: dict[str, int] = {}
    for title in re.findall(r"^#+ (.+)$", prose, re.MULTILINE):
        slug = re.sub(r"[^\w\- ]", "", title.strip().lower()).replace(" ", "-")
        # A heading that repeats an earlier one gets a counter.
        anchors.add(f"{slug}-{seen[slug]}" if slug in seen else slug)
        seen[slug] = seen.get(slug, 0) + 1
    return anchors


def _runs_text() -> str:
    """The JSON text of the record's runs, which the repository holds as a gzip file."""
    return gzip.decompress((REPO / EVIDENCE / "runs.json.gz").read_bytes()).decode("utf-8")


def _evidence() -> dict:
    return json.loads(_runs_text())


def _executor_mismatches(run: dict) -> list[str]:
    """The fields of a launcher run that disagree with the run's own command line about the executor.

    The backend of a run is the one its command names, and ``mp`` when it names none. The flag is read as vLLM's
    parser takes it: with dashes or underscores, shortened, and the last one of a command that gives it twice. A
    backend that only a ``--config`` file names is not on the command line, so such a run reads as one that names
    none. Only the words of the in-process executors are held to a warning line: whether the class behind an
    import path runs in process is vLLM's to say. No backend is held to a count of none, because the launcher has
    warnings about other things.
    """
    spelled = re.findall(r"(?<!\S)(--dist[\w-]*)(?:=|\s+)(\S+)", run["command"])
    values = [value for option, value in spelled if EXECUTOR_FLAG.startswith(option.replace("_", "-"))]
    named = values[-1] if values else None
    backend = named.strip("'\"") if named else "mp"
    mismatches = []
    if run["executor"]["distributed_executor_backend_defaulted"] is not (named is None):
        mismatches.append("distributed_executor_backend_defaulted")
    if run["executor"]["distributed_executor_backend"] != backend:
        mismatches.append("distributed_executor_backend")
    if backend in IN_PROCESS_BACKEND_WORDS and run["launcher_warning_lines"] < 1:
        mismatches.append("launcher_warning_lines")
    return mismatches


def _flag(named: str | None, separator: str = " ") -> str:
    """The executor flag in full with a backend, and no text for a command that names none."""
    return "" if named is None else f"{EXECUTOR_FLAG}{separator}{named}"


def _groups(runs: list[dict]) -> list[str]:
    """The groups of the record, in the order in which their first run stands."""
    return list(dict.fromkeys(run["group"] for run in runs))


def _numbers(text: str) -> list[float]:
    """The numbers of a text as the record's README writes them, with a comma between the thousands."""
    return [float(number.replace(",", "")) for number in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]


def _launcher_run(options: str, backend: str, defaulted: bool, warnings: int) -> dict:
    """The fields of a launcher run that say which executor it used, as ``runs.json.gz`` holds them."""
    return {
        "command": f"python vllmbench_launcher.py --benchmark-mode decode {options} --benchmark-output-path out.json",
        "executor": {"distributed_executor_backend": backend, "distributed_executor_backend_defaulted": defaulted},
        "launcher_warning_lines": warnings,
    }


def test_the_producer_table_names_the_floor_the_tested_releases_and_the_marker_of_any_other():
    section = _section(_text(COLLECTOR_README), "vLLM producers")
    (image_row,) = [line for line in section.splitlines() if line.startswith("| Image |")]
    assert f"{_floor()} or later" in image_row
    assert _tested(), "the launcher names no tested release"
    for release in _tested():
        assert release in image_row, release
    untested_minor = _floor().rsplit(".", 1)[0]
    if not any(release.startswith(untested_minor + ".") for release in _tested()):
        # A floor that is no tested release: the row says so in the sentence that names it.
        assert re.search(rf"\b{re.escape(untested_minor)}\b[^.|]*\bnot\b[^.|]*\b(?:run|tested)\b", image_row)
    assert "TESTED_VERSIONS" in image_row
    assert "not a tested version" in image_row
    assert "producer.vllm_version_tested: false" in image_row
    assert "producer_vllm_version_tested: false" in image_row


@pytest.mark.parametrize("page", IMAGE_PAGES)
def test_a_text_that_gives_the_oldest_release_gives_the_floor_and_the_tested_ones_or_the_producer_table(page):
    links = _producer_table_links(page)
    for unit in _units(_text(page)):
        releases = STARTS_ON.findall(unit)
        if not releases:
            continue
        assert set(releases) == {_floor()}, unit[:200]
        names_tested = all(release in unit for release in _tested())
        assert names_tested or any(link in unit for link in links), unit[:200]


def test_the_plan_text_and_the_refusal_list_give_the_floor_of_the_launcher():
    # support/plan.py writes the release into every saved plan, where `check_plan` compares the text.
    for release in STARTS_ON.findall(_text(PLAN)):
        assert release == _floor(), PLAN
    older = re.compile(r"`--fpm-runtime-backend-version`\) older than (\d+\.\d+\.\d+)")
    for unit in _units(_section(_text(COLLECTOR_README), "vLLM producers")):
        for release in older.findall(unit):
            assert release == _floor(), unit[:200]


@pytest.mark.parametrize("page", IMAGE_PAGES)
def test_a_text_on_pending_memory_and_releases_without_audited_observers_gives_the_floor(page):
    # A release that the memory observers are not audited for may be older than the first one the launcher starts
    # on, where no timings are collected: a text on pending memory that speaks of those releases gives the floor,
    # or links the table that does.
    for unit in _units(_text(page)):
        if "pending memory" in unit and "not audited" in unit:
            floor_given = _floor() in OLDER_THAN.findall(unit) + STARTS_ON.findall(unit)
            assert floor_given or any(link in unit for link in _producer_table_links(page)), unit[:200]


def test_both_producer_sections_say_what_image_the_dynamo_producer_needs():
    for page in (COLLECTOR_README, IMPLEMENTATION):
        section = _section(_text(page), "vLLM producers")
        assert "`--benchmark-mode`" in section, page
        # A text that tells of a refusal and of the other producer as the way out names what that producer needs.
        for unit in _units(section):
            if "`--fpm-vllm-producer dynamo`" in unit and "refus" in unit:
                assert "`--benchmark-mode`" in unit, unit[:200]


def test_the_readme_lists_the_backend_pins_that_the_planner_refuses_for_the_aisim_producer():
    # The pins that get the refusal with the other producer as the way out are those its message names.
    message = re.search(r'"an explicit backend identity \(([^)]*)\)', _text(PLANNER))
    section = " ".join(_section(_text(COLLECTOR_README), "vLLM producers").split())
    listed = re.search(r"a pinned backend identity \(([^)]*)\)", section)
    if message and listed:
        option = re.compile(r"--fpm-[a-z-]+")
        assert set(option.findall(listed.group(1))) == set(option.findall(message.group(1)))


def test_the_two_clocks_texts_name_the_executor_and_link_the_evidence_record():
    passage = _section(_text(WHOLE_FORWARD), "Native-CUDA measured rows")
    for needed in (f"{EVIDENCE}/README.md", "`UniProcExecutor`", "`--distributed-executor-backend mp`"):
        assert needed in passage, needed
    units = [u for u in _units(_text(IMPLEMENTATION)) if f"{EVIDENCE}/README.md" in u and "`UniProcExecutor`" in u]
    assert units
    for unit in units:
        assert "`--distributed-executor-backend mp`" in unit, unit[:200]


def test_the_probe_refusal_of_an_aisim_draft_names_the_directory_option_of_the_next_import():
    # The refused import keeps its output directory, and an import refuses a directory that is not fresh.
    for unit in _units(_text(IMPLEMENTATION)):
        if "`cannot be probed`" in unit:
            assert "`--output-dir`" in unit, unit[:200]


def test_every_run_of_the_evidence_record_names_its_group_its_rank_files_and_its_code():
    record = _evidence()
    runs = record["runs"]
    assert len({run["run"] for run in runs}) == len(runs)
    states = record["runtime_states"]
    for run in runs:
        assert run["runtime_state"] in states, run["run"]
        hashes = [rank["rank_file_sha256"] for rank in run["ranks"]] if "ranks" in run else [run["rank_file_sha256"]]
        assert hashes and all(SHA256.fullmatch(value) for value in hashes), run["run"]
    # The record counts the runs of each group where it counts their GPU time.
    for group in {run["group"] for run in runs}:
        counted = record["gpu_seconds"][group]
        entries = sum(run["group"] == group for run in runs)
        assert entries == counted.get("runs", 0) + counted.get("gate_steps", 0), group
    for name, state in states.items():
        files = state["runtime_sha256"]
        if files is None:
            assert state["runtime_sha256_reason"].strip(), name
            continue
        assert {"vllmbench_launcher.py", "vllmbench_scheduler.py", "vllmbench_artifact.py"} <= set(files), name
        assert all(SHA256.fullmatch(value) for value in files.values()), name
        # The runtime files that the collector cells of a state staged are the files of that state.
        staged = state.get("staged_in_collector_cells")
        if staged is not None:
            assert {file: sha for file, sha in staged.items() if file.startswith("vllmbench_")} == files, name
    # The launcher runs by hand kept no code identity; the runs of the final tree name every file they loaded.
    by_hand = {run["runtime_state"] for run in runs if run["group"] == "launcher"}
    assert by_hand and all(states[name]["runtime_sha256"] is None for name in by_hand)
    assert all(states[run["runtime_state"]]["runtime_sha256"] for run in runs if run["group"] == "final-tree")
    # A group that carries the name of a state, alone or behind `two-gpu-`, loaded that state and no other.
    for group in _groups(runs):
        state = group.removeprefix("two-gpu-")
        if state in states:
            assert states[state]["runtime_sha256"], group
            assert {run["runtime_state"] for run in runs if run["group"] == group} == {state}, group
    # Two states that are told apart by name differ in a file.
    recorded = [
        json.dumps(files, sort_keys=True) for files in (state["runtime_sha256"] for state in states.values()) if files
    ]
    assert len(set(recorded)) == len(recorded)


def test_the_evidence_record_names_its_raw_archives_and_counts_its_gpu_time():
    record = _evidence()
    readme = _text(f"{EVIDENCE}/README.md")
    archives = record["raw_archives"]
    assert archives
    for archive in archives:
        assert SHA256.fullmatch(archive["sha256"]) and archive["bytes"] > 0 and archive["location"].strip()
        assert f"`{archive['file']}`" in readme and archive["sha256"] in readme, archive["file"]
    # Every archive has a file name and a sha256 of its own, and the README's row of an archive gives its size.
    assert len({archive["file"] for archive in archives}) == len(archives)
    assert len({archive["sha256"] for archive in archives}) == len(archives)
    for archive in archives:
        (row,) = [line for line in readme.splitlines() if line.startswith("|") and archive["sha256"] in line]
        assert f"`{archive['file']}`" in row and archive["bytes"] in _numbers(row), archive["file"]
    # An archive that a text of the record or of its README names is one of the listed ones, and the record says
    # where it lists them that the run directories are not published.
    named = set(ARCHIVE_NAME.findall(json.dumps(record) + readme))
    assert named == {archive["file"] for archive in archives}, sorted(named ^ {a["file"] for a in archives})
    assert all("not published" in archive["location"] for archive in archives)
    assert "not published" in _section(readme, "Code identity, raw runs and GPU time")
    seconds = record["gpu_seconds"]
    for name, entry in seconds.items():
        assert entry["kind"] in ("measured", "declared", None), name
        assert (entry["gpu_seconds"] is None) == (entry["kind"] is None), name
    runs = record["runs"]
    assert seconds["launcher"]["gpu_seconds"] == pytest.approx(
        sum(run["launcher_wall_seconds"] for run in runs if run["group"] == "launcher"), abs=0.1
    )
    assert seconds["collector-cell"]["gpu_seconds"] == pytest.approx(
        sum(run["gate_step_seconds"] for run in runs if run["group"] == "collector-cell"), abs=0.1
    )
    assert seconds["parity"]["gpu_seconds"] == pytest.approx(
        sum(run["process_seconds"] for run in runs if run["group"] == "parity"), abs=0.1
    )
    assert seconds["two-gpu"]["gpu_seconds"] == seconds["two-gpu"]["allocation_seconds"] * seconds["two-gpu"]["gpus"]
    final = [run for run in runs if run["group"] == "final-tree"]
    assert seconds["final-tree"]["gpu_seconds"] == pytest.approx(
        sum(run.get("launcher_wall_seconds", 0.0) + run.get("gate_step_seconds", 0.0) for run in final), abs=0.1
    )
    for group in _groups(runs):
        entry = seconds[group]
        walls = sum(run.get("launcher_wall_seconds", 0.0) for run in runs if run["group"] == group)
        if "allocation_seconds" in entry:
            # An allocation: its GPUs for its whole time, in which the launchers of its runs ran.
            assert entry["gpu_seconds"] == entry["allocation_seconds"] * entry["gpus"], group
            assert entry["launcher_wall_seconds"] == pytest.approx(walls, abs=0.1), group
            assert walls <= entry["allocation_seconds"], group
        elif "gate_step_seconds" in entry:
            # Launcher runs and collector cells of one state.
            steps = sum(run.get("gate_step_seconds", 0.0) for run in runs if run["group"] == group)
            assert entry["gpu_seconds"] == pytest.approx(walls + steps, abs=0.1), group
    # Every group of runs states the percentile rule of its numbers.
    assert set(record["percentile_rules"]) == {run["group"] for run in runs}
    # The README counts the runs of every group in its first table, and its total is the sum of the entries that
    # the record marks as counted.
    table = readme[readme.index("| Group | Runs |") :].split("\n\n", 1)[0].splitlines()[2:]
    sizes = [sum(run["group"] == group for run in runs) for group in _groups(runs)]
    assert [int(row.split("|")[2]) for row in table] == sizes
    counted = sum(entry["gpu_seconds"] for entry in seconds.values() if entry.get("in_the_total_of_the_readme"))
    (total,) = re.findall(r"That is ([\d,]+) GPU-seconds", readme)
    assert float(total.replace(",", "")) == pytest.approx(counted, abs=0.5)


def test_the_rank_files_that_a_launcher_of_the_evidence_record_merged_agree_on_gpu_timing():
    record = _evidence()
    merged = [run for run in record["runs"] if run.get("merged_file") and len(run.get("ranks", ())) > 1]
    assert merged
    # The launcher merges the rank files of a group that asked for one timing source and ended with one status.
    for run in merged:
        blocks = [rank["gpu_timing"] for rank in run["ranks"]]
        assert all(isinstance(block, dict) for block in blocks), run["run"]
        assert len({(block["requested"], block["status"]) for block in blocks}) == 1, run["run"]
    # A rank file that does not say `complete` gives the reason, and holds no sum of GPU times.
    for run in record["runs"]:
        for rank in run.get("ranks", (run,)):
            block = rank.get("gpu_timing")
            if isinstance(block, dict):
                assert (block["status"] == "complete") == (block["reason"] is None), run["run"]
                if block["status"] != "complete":
                    assert rank.get("measured_gpu_iteration_seconds") is None, run["run"]
    # A page that says the files of a group are merged when one rank had no GPU timing from the start, and gives
    # the reason of a rank that gave its own up, has a run of the record behind it: every rank `unavailable`, the
    # reasons differ, and one of them names the other rank.
    (row,) = [line for line in _text(COLLECTOR_README).splitlines() if line.startswith("| Attention DP |")]
    if "`rank N: gpu_timing_unavailable`" in row and "merges" in row:
        shown = []
        for run in merged:
            reasons = [rank["gpu_timing"]["reason"] for rank in run["ranks"]]
            given_up = [reason for reason in reasons if PEER_WITHOUT_GPU_TIMING.fullmatch(reason or "")]
            if {rank["gpu_timing"]["status"] for rank in run["ranks"]} == {"unavailable"} and given_up:
                shown.append(run)
        assert shown, "no merged run of ranks of which one gave its GPU timing up"
        for run in shown:
            reasons = [rank["gpu_timing"]["reason"] for rank in run["ranks"]]
            assert len(set(reasons)) == len(reasons), run["run"]
            # The capacity that the ranks agreed on names the rank without GPU timing, and that rank gives a
            # reason of its own.
            for rank in run["ranks"]:
                common = rank["capacity_common"]
                assert common["gpu_timing_enabled"] is False, run["run"]
                assert f"rank {common['gpu_timing_off_rank']}: gpu_timing_unavailable" in reasons, run["run"]
            own = [reason for reason in reasons if not PEER_WITHOUT_GPU_TIMING.fullmatch(reason)]
            assert len(own) == 1, run["run"]


def test_the_evidence_record_says_which_executor_its_runs_used():
    record = _evidence()
    readme = _text(f"{EVIDENCE}/README.md")
    flag = EXECUTOR_FLAG
    by_hand = [run for run in record["runs"] if run["group"] == "launcher"]
    cells = [run for run in record["runs"] if run["group"] == "collector-cell"]
    assert not any(flag in run["command"] for run in by_hand)
    assert all(f"{flag} mp" in run["command"] for run in cells)
    # The final tree: what a launcher run records about its executor is what its own command line asks for.
    final = [run for run in record["runs"] if run["group"] == "final-tree" and "launcher_wall_seconds" in run]
    assert final
    for run in final:
        assert _executor_mismatches(run) == [], run["run"]
    # The same holds for every other run that records the executor: beside the run, or with each accepted rank file.
    recorded = 0
    for run in record["runs"]:
        entries = [run["executor"]] if "executor" in run and "launcher_wall_seconds" in run else []
        entries += [rank["launcher_engine"] for rank in run.get("ranks", ()) if "launcher_engine" in rank]
        for entry in entries:
            recorded += 1
            assert _executor_mismatches({**run, "executor": entry}) == [], run["run"]
    assert recorded > len(final)
    assert any(f"{flag} mp" in run["command"] for run in record["runs"] if run["group"] == "parity")
    # The README names the executor of the runs whose command names none, and the flag of the others.
    assert "`UniProcExecutor`" in readme and f"`{flag} mp`" in readme


@pytest.mark.parametrize(
    ("named", "warnings"),
    [
        (None, 0),
        # A warning of the launcher about something else than the executor.
        (None, 1),
        ("mp", 0),
        ("uni", 1),
        ("uni", 2),
        ("external_launcher", 1),
        ("vllm.v1.executor.uniproc_executor.UniProcExecutor", 1),
        ("vllm.v1.executor.multiproc_executor.MultiprocExecutor", 0),
    ],
)
def test_a_run_that_records_the_executor_of_its_command_line_is_taken_whatever_backend_it_names(named, warnings):
    for separator in (" ", "="):
        run = _launcher_run(_flag(named, separator), named or "mp", named is None, warnings)
        assert _executor_mismatches(run) == []


@pytest.mark.parametrize(
    ("options", "backend", "defaulted", "warnings", "fields"),
    [
        # What the parser takes besides the flag in full and one space: other spellings, and the flag given twice.
        ("--distributed_executor_backend uni", "uni", False, 1, []),
        ("--distributed_executor_backend=uni", "uni", False, 1, []),
        ("--distributed-executor uni", "uni", False, 1, []),
        (f"{EXECUTOR_FLAG}  uni", "uni", False, 1, []),
        (f"{EXECUTOR_FLAG} uni {EXECUTOR_FLAG} mp", "mp", False, 0, []),
        (f"{EXECUTOR_FLAG} mp --distributed_executor=uni", "uni", False, 1, []),
        # Another option of vLLM begins as the executor flag does, and names no backend.
        ("--distributed-timeout-seconds 30", "mp", True, 0, []),
        # An entry that passes over such a spelling is named as any other.
        ("--distributed_executor_backend uni", "uni", True, 1, ["distributed_executor_backend_defaulted"]),
        ("--distributed-executor uni", "mp", False, 1, ["distributed_executor_backend"]),
        (f"{EXECUTOR_FLAG} uni {EXECUTOR_FLAG} mp", "uni", False, 1, ["distributed_executor_backend"]),
    ],
)
def test_the_executor_flag_of_a_command_is_read_as_the_parser_of_vllm_takes_it(
    options, backend, defaulted, warnings, fields
):
    assert _executor_mismatches(_launcher_run(options, backend, defaulted, warnings)) == fields


@pytest.mark.parametrize(
    ("named", "backend", "defaulted", "warnings", "field"),
    [
        (None, "uni", True, 0, "distributed_executor_backend"),
        ("vllm.v1.executor.uniproc_executor.UniProcExecutor", "uni", False, 1, "distributed_executor_backend"),
        ("uni", "uni", True, 1, "distributed_executor_backend_defaulted"),
        (None, "mp", False, 0, "distributed_executor_backend_defaulted"),
        ("uni", "uni", False, 0, "launcher_warning_lines"),
        ("external_launcher", "external_launcher", False, 0, "launcher_warning_lines"),
    ],
)
def test_a_run_whose_executor_entry_differs_from_its_command_line_is_named_by_the_field(
    named, backend, defaulted, warnings, field
):
    assert _executor_mismatches(_launcher_run(_flag(named), backend, defaulted, warnings)) == [field]


def test_the_evidence_readme_names_recorded_states_and_what_the_final_tree_did_not_repeat():
    record = _evidence()
    readme = _text(f"{EVIDENCE}/README.md")
    states = set(record["runtime_states"])
    named = set(re.findall(r"\b[Ss]tates?\s+`([^`]+)`", readme))
    assert named <= states, sorted(named - states)
    # A state whose files the record identifies, and that a run loaded, is named in the README.
    for state in {run["runtime_state"] for run in record["runs"]}:
        if record["runtime_states"][state]["runtime_sha256"]:
            assert f"`{state}`" in readme, state
    # The count of functions shared with Dynamo's sources belongs to the state it was made on.
    for item in re.split(r"\n(?=- )|\n\s*\n", readme):
        if "syntax tree" in item:
            assert any(f"`{state}`" in item for state in states), item[:200]
    # While no parity run loaded a state of the final-tree runs, their limits name Dynamo's worker.
    loaded = {
        group: {run["runtime_state"] for run in record["runs"] if run["group"] == group}
        for group in ("parity", "final-tree")
    }
    if not loaded["parity"] & loaded["final-tree"]:
        assert "Dynamo" in _section(readme, "Limits of the final-tree runs")


def test_a_link_to_a_section_of_the_evidence_record_leads_to_an_anchor_of_its_readme():
    # Which runs loaded which state of the runtime files is left to the record, so the links into it must hold
    # when the record is rewritten: a section that moves keeps its heading or an anchor of that name.
    anchors = _anchors(_text(f"{EVIDENCE}/README.md"))
    section_link = re.compile(rf"{re.escape(EVIDENCE)}/README\.md#([^)\s]+)")
    for page in RECORD_LINK_PAGES:
        if (REPO / page).is_file():
            for anchor in section_link.findall(_text(page)):
                assert anchor in anchors, f"{page}: #{anchor}"


def test_the_anchors_of_a_page_are_those_of_its_headings_and_the_ones_set_by_hand():
    page = (
        "# Runs of `wall_time`: two GPUs, vLLM 0.34.0\n\n## Limits\n\n```bash\n# no heading\n```\n\n"
        '## Limits\n\n<a id="kept-name"></a>\n\n### Real-KV warm-up\n'
    )
    assert _anchors(page) == {
        "runs-of-wall_time-two-gpus-vllm-0340",
        "limits",
        "limits-1",
        "kept-name",
        "real-kv-warm-up",
    }


def test_the_evidence_record_names_no_home_directory_and_no_user():
    for name, text in (("README.md", _text(f"{EVIDENCE}/README.md")), ("runs.json.gz", _runs_text())):
        assert not re.search(r"/home/|/Users/|@nvidia\.com", text), name
