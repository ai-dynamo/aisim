# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Relative paths, repeated keys and old estimator fields where config files are read.

Three places read a prediction or recommendation config file: the parent
CLI, the supervised child it starts, and the ``from_yaml`` loaders. Each one
starts the relative paths inside ``engine.ais_perf_model`` at the folder of
the file, rejects a file that writes the key, or a key inside it, twice, and
rejects a config that states old estimator fields, in the file or with
``--set``. Plain validation of Python data accepts the old fields. Serving
validation reads a prediction config with the same check for repeated keys.

The file keeps the name it had when old estimator fields gave a warning.
"""

from __future__ import annotations

import copy
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

import aisim.main as cli
from aisim import supervision
from aisim.compiler import prediction_to_replay_spec
from aisim.config.ais_perf_model_migrate import without_old_fields
from aisim.config.cli import CorePredictionConfig, CoreRecommendationConfig
from aisim.supervision import main as supervised_main
from aisim.support import serving_validation as serving
from aisim.sweeper.replay import RunnerCapabilities
from aisim_core.ais_perf_model import AisPerfModelError

from .test_onboard_model_config import _args as _onboard_args
from .test_onboard_model_config import _files as _onboard_files

# Onboarding fixtures: a reviewed profile, the replay config onboarding writes from it, and serving preparation.
from .test_support_serving_validation import (  # noqa: F401
    _as_an_earlier_release_wrote_it,
    _prepare_without_a_replay,
    materialized_workload,
    serving_case,
)
from .test_support_validation import validation_case as _replay_validation_case  # noqa: F401

pytestmark = pytest.mark.unit

MODEL, SYSTEM = "Qwen/Qwen3-0.6B", "h200_sxm"
TRAFFIC = {
    "source": {"type": "synthetic", "input_tokens": 128, "output_tokens": 16},
    "load": {"type": "concurrency", "concurrency": 4},
    "stop": {"requests": 8},
}
SEARCH = {
    "optimization": {"target": "throughput", "constraints": {"max_candidate_gpus": 2}},
    "optimizer": {"algorithm": "random", "max_trials": 1, "parallelism": 1},
}
ENGINE = {
    "model": MODEL,
    "hardware": SYSTEM,
    "backend": "vllm",
    "context_length": 256,
    "mode": "aggregated",
    "workers": {"aggregated": {}},
}
LOADERS = {"predict": CorePredictionConfig, "recommend": CoreRecommendationConfig}
# The estimator settings every test uses: written as old engine fields, or kept in a template file.
OLD_FIELDS = {"estimation_mode": "op_level", "fallback_policy": "allow"}
OLD_PATHS = "engine.estimation_mode, engine.fallback_policy"
# One relative path to a template file and one relative path to a perf data folder.
ENTRY = {"from": "templates/perf.yaml", "systems_paths": ["perf-data"]}
FIXED_TIMING = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}


def _mapping(command: str, engine_fields: dict[str, Any]) -> dict[str, Any]:
    """A whole config mapping for ``predict`` or ``recommend`` with extra engine fields."""
    sections = SEARCH if command == "recommend" else {}
    return {"traffic": TRAFFIC, "engine": {**ENGINE, **engine_fields}, **sections}


def _write(path: Path, engine_fields: dict[str, Any], command: str = "predict") -> Path:
    path.write_text(yaml.safe_dump(_mapping(command, engine_fields)))
    return path


def _argv(command: str, config: Path, output: Path, overrides: tuple[str, ...]) -> list[str]:
    argv = [command, "--config", str(config), "--output-dir", str(output)]
    for override in overrides:
        argv += ["--set", override]
    return argv


def _supervised(argv: list[str]) -> list[str]:
    """The command the parent CLI starts for ``argv``: the child gets the same arguments, unchanged."""
    return [sys.executable, "-m", "aisim.resource_worker", "cli", *argv]


def _dump(config: CorePredictionConfig | CoreRecommendationConfig) -> dict[str, Any]:
    return config.model_dump(mode="json", exclude_none=True)


def _old_spelling(config_dir: Path) -> dict[str, Any]:
    """The engine fields that ``ENTRY`` stands for when the config file is in ``config_dir``."""
    return {**OLD_FIELDS, "systems_paths": [str(config_dir / "perf-data")]}


def _migrate_hint(config: Path) -> str:
    """Return the fix an error gives for the file ``config``, which names the file as a shell reads it."""
    return f"run 'aisim perf-model migrate {shlex.quote(str(config))}' to convert the file"


def _rejected(old_paths: str, fix: str) -> str:
    """The error for old estimator fields: ``old_paths`` are their names and ``fix`` is what to do."""
    verb = "are old estimator fields and are" if ", " in old_paths else "is an old estimator field and is"
    return f"{old_paths} {verb} no longer accepted; use engine.ais_perf_model ({fix})"


ONBOARD_FIX = (
    "'aisim onboard' wrote this file and rejects it once it is changed, so leave it as it is; "
    "'aisim perf-model migrate' with --output <new file> writes a converted copy"
)


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    """A folder for config files, with a template and a perf data folder; the working directory is elsewhere."""
    folder = Path(os.path.realpath(tmp_path)) / "real" / "configs"
    (folder / "templates").mkdir(parents=True)
    (folder / "perf-data").mkdir()
    (folder / "templates" / "perf.yaml").write_text(yaml.safe_dump(OLD_FIELDS))
    elsewhere = folder.parent.parent / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    return folder


class _Parent:
    """The parent CLI with the supervised child process replaced by a recorder."""

    def __init__(self, monkeypatch, output: Path) -> None:
        self.output = output
        self.child_exit_code = 0
        self.child_commands: list[list[str]] = []
        monkeypatch.setattr(supervision, "run_process", self._child)

    def _child(self, command, *, policy, events_output, output_lock=None):
        del policy, events_output, output_lock
        self.child_commands.append(command)
        return {"status": "completed", "exit_code": self.child_exit_code}

    def run(self, command: str, config: Path, *overrides: str) -> int:
        return supervision.main(_argv(command, config, self.output, overrides))

    def prepared_output(self) -> bool:
        """Whether the parent created the output directory and saved its own report there."""
        return (self.output / "resource-runtime.json").is_file()


@pytest.fixture
def parent(monkeypatch, tmp_path):
    return _Parent(monkeypatch, tmp_path / "parent-output")


class _RecordingRunner:
    """Keeps the replay request the child compiled and stops before any simulation runs."""

    def __init__(self) -> None:
        self.compiled = None

    def run(self, compiled, *, output_requirements=None):
        del output_requirements
        self.compiled = compiled
        raise RuntimeError("stopped after the request was compiled")

    def close(self) -> None:
        pass


class _Factory:
    def __init__(self, runner: _RecordingRunner) -> None:
        self.runner = runner

    def capabilities(self):
        return RunnerCapabilities(supported_backend_topologies=(("vllm", "agg"),))

    def create(self, worker_id: int):
        del worker_id
        return self.runner


@pytest.fixture
def child(monkeypatch, tmp_path):
    """Run the supervised child CLI in process and return the replay request it compiled."""

    def run(config: Path, *overrides: str):
        runner = _RecordingRunner()
        monkeypatch.setattr(cli, "resolve_runner_factory", lambda stack: _Factory(runner))
        # The recording runner stops the run, which the child reports as exit code 1.
        assert cli.main(_argv("predict", config, tmp_path / "child-output", overrides)) == 1
        assert runner.compiled is not None, "the child stopped before it compiled a request"
        return runner.compiled

    return run


def _estimator(compiled) -> dict[str, Any]:
    """The estimator settings of the aggregated worker in a compiled replay request."""
    config = compiled.backend_deployment.agg_engine_args["timing_model"]["config"]
    return {key: config[key] for key in ("estimation_mode", "fallback_policy", "systems_paths")}


def _child_error(capsys, config: Path, *overrides: str, command: str = "predict") -> str:
    """Run the child on a config it must reject and return what it wrote to stderr."""
    with pytest.raises(SystemExit) as stopped:
        cli.main(_argv(command, config, config.parent / "never-created", overrides))
    assert stopped.value.code == 2
    assert not (config.parent / "never-created").exists()
    return capsys.readouterr().err


def _parent_error(parent: _Parent, capsys, command: str, config: Path, *overrides: str) -> str:
    """Run the parent on a config it must reject and return what it wrote to stderr.

    The parent stops before it starts a child and before it prepares the output directory.
    """
    with pytest.raises(SystemExit) as stopped:
        parent.run(command, config, *overrides)
    assert stopped.value.code == 2
    assert parent.child_commands == []
    assert not parent.output.exists()
    return capsys.readouterr().err


# --- Old estimator fields, with ais_perf_model absent ----------------------------------------


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_parent_rejects_old_fields_in_the_file(config_dir, parent, capsys, command):
    path = _write(config_dir / "old.yaml", OLD_FIELDS, command)

    error = _parent_error(parent, capsys, command, path)

    assert error.endswith(f"error: {path}: {_rejected(OLD_PATHS, _migrate_hint(path))}\n")


def test_parent_rejects_old_fields_before_overwrite_removes_the_last_prediction(config_dir, parent, capsys):
    path = _write(config_dir / "old.yaml", OLD_FIELDS)
    parent.output.mkdir()
    last_prediction = parent.output / "prediction.json"
    last_prediction.write_text('{"from": "the run before"}')

    with pytest.raises(SystemExit) as stopped:
        supervision.main([*_argv("predict", path, parent.output, ()), "--overwrite"])

    assert stopped.value.code == 2
    assert _rejected(OLD_PATHS, _migrate_hint(path)) in capsys.readouterr().err
    assert parent.child_commands == []
    assert [entry.name for entry in parent.output.iterdir()] == ["prediction.json"]
    assert last_prediction.read_text() == '{"from": "the run before"}'


def test_parent_fix_is_set_when_only_an_override_states_old_fields(config_dir, parent, capsys):
    path = _write(config_dir / "plain.yaml", {})

    error = _parent_error(parent, capsys, "predict", path, "engine.estimation_mode=op_level")

    fix = "set engine.ais_perf_model.<key> with --set instead"
    assert error.endswith(f"error: {path}: {_rejected('engine.estimation_mode', fix)}\n")
    # The same setting given with the key is accepted.
    assert parent.run("predict", path, "engine.ais_perf_model.estimation_mode=op_level") == 0


def test_parent_fix_is_migrate_when_the_file_and_an_override_state_old_fields(config_dir, parent, capsys):
    path = _write(config_dir / "old.yaml", OLD_FIELDS)

    error = _parent_error(parent, capsys, "predict", path, "engine.estimation_mode=fpm_interpolation")

    assert error.endswith(f"error: {path}: {_rejected(OLD_PATHS, _migrate_hint(path))}\n")


@pytest.mark.parametrize(
    "file_name",
    ["old config.yaml", "it's old.yaml", "old$(whoami);.yaml"],
    ids=["space", "quote", "shell syntax"],
)
def test_parent_fix_is_a_command_that_a_shell_reads_as_naming_the_config_file(config_dir, parent, capsys, file_name):
    path = _write(config_dir / file_name, OLD_FIELDS)

    error = _parent_error(parent, capsys, "predict", path)

    command = error.split("(run '", 1)[1].rsplit("' to convert the file)", 1)[0]
    assert shlex.split(command) == ["aisim", "perf-model", "migrate", str(path)]


def test_parent_reports_another_mistake_of_the_config_before_its_old_fields(config_dir, parent, capsys):
    path = _write(config_dir / "invalid.yaml", {**OLD_FIELDS, "no_such_field": 1})

    error = _parent_error(parent, capsys, "predict", path)

    assert "no_such_field" in error
    assert "old estimator field" not in error


def test_child_rejects_old_fields_as_the_parent_does(config_dir, capsys):
    # The parent stops such a run before it starts a child. A child that is started directly checks too.
    old = _write(config_dir / "old.yaml", OLD_FIELDS)
    plain = _write(config_dir / "plain.yaml", {})

    from_file = _child_error(capsys, old)
    from_override = _child_error(capsys, plain, "engine.estimation_mode=op_level")
    recommend = _child_error(capsys, _write(config_dir / "search.yaml", OLD_FIELDS, "recommend"), command="recommend")

    assert from_file.endswith(f"error: {old}: {_rejected(OLD_PATHS, _migrate_hint(old))}\n")
    fix = "set engine.ais_perf_model.<key> with --set instead"
    assert from_override.endswith(f"error: {plain}: {_rejected('engine.estimation_mode', fix)}\n")
    assert _rejected(OLD_PATHS, _migrate_hint(config_dir / "search.yaml")) in recommend


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_from_yaml_rejects_old_fields_and_model_validate_accepts_them(config_dir, command):
    path = _write(config_dir / "old.yaml", OLD_FIELDS, command)

    with pytest.raises(AisPerfModelError) as failure:
        LOADERS[command].from_yaml(path)
    validated = LOADERS[command].model_validate(yaml.safe_load(path.read_text()))

    assert str(failure.value) == _rejected(OLD_PATHS, _migrate_hint(path))
    assert (validated.engine.estimation_mode, validated.engine.fallback_policy) == ("op_level", "allow")
    # A dump lists the fields, and it is Python data that validates again.
    assert _dump(LOADERS[command].model_validate(_dump(validated))) == _dump(validated)


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_from_yaml_reports_another_mistake_of_the_file_before_its_old_fields(config_dir, command):
    path = _write(config_dir / "invalid.yaml", {**OLD_FIELDS, "no_such_field": 1}, command)

    with pytest.raises(ValidationError, match="no_such_field"):
        LOADERS[command].from_yaml(path)


def test_default_values_written_out_are_accepted(config_dir, parent, child):
    # A key that only repeats the default states nothing, so there is nothing to move into ais_perf_model.
    plain = CorePredictionConfig.model_validate(_mapping("predict", {}))
    saved = _dump(plain)
    assert saved["engine"]["estimation_mode"] == "auto"
    assert saved["engine"]["fallback_policy"] == "deny"
    path = config_dir / "saved.yaml"
    path.write_text(yaml.safe_dump(saved))

    loaded = CorePredictionConfig.from_yaml(path)

    assert _dump(loaded) == saved
    assert parent.run("predict", path) == 0
    assert child(path) == child(_write(config_dir / "plain.yaml", {}))


def test_old_field_is_accepted_in_a_config_the_new_key_cannot_describe(config_dir, parent):
    # ais_perf_model does not cover fixed timing, so the old field is the only way to write this file.
    fields = {"systems_paths": [str(config_dir / "perf-data")], "workers": {"aggregated": {"timing": FIXED_TIMING}}}
    path = _write(config_dir / "fixed-timing.yaml", fields)

    loaded = CorePredictionConfig.from_yaml(path)

    assert loaded.engine.systems_paths == [str(config_dir / "perf-data")]
    assert parent.run("predict", path) == 0


# A decode worker that runs attention and FFN on separate pools (AFD), as each command writes it.
AFD_DECODE = {
    "predict": {"type": "afd", "afd": {"n_a_nodes": 1, "n_f_nodes": 1, "tp_a": 1, "a_batch_size": 8}},
    "recommend": {"type": "afd", "afd": {"a_batch_size": 8}},
}


def _afd_fields(command: str, place: str) -> dict[str, Any]:
    """Engine fields for an AFD decode worker next to an ordinary prefill worker, with ``OLD_FIELDS`` in one place.

    ``place`` is ``engine`` for the engine section, or the worker whose timing holds the fields.
    """
    workers: dict[str, Any] = {"prefill": {}, "decode": copy.deepcopy(AFD_DECODE[command])}
    fields = {"backend": "sglang", "mode": "disaggregated", "workers": workers}
    if place == "engine":
        return {**fields, **OLD_FIELDS}
    workers[place]["timing"] = dict(OLD_FIELDS)
    return fields


@pytest.mark.parametrize("place", ["engine", "decode", "prefill"], ids=["engine section", "AFD worker", "other worker"])
@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_old_fields_are_accepted_in_a_config_with_an_afd_worker(config_dir, parent, command, place):
    # ais_perf_model does not cover AFD, so the old fields are the only way to write this file.
    path = _write(config_dir / "afd.yaml", _afd_fields(command, place), command)

    loaded = LOADERS[command].from_yaml(path)
    assert parent.run(command, path) == 0

    stored = _dump(loaded)["engine"]
    assert (stored if place == "engine" else stored["workers"][place]["timing"])["fallback_policy"] == "allow"
    assert _dump(loaded) == _dump(LOADERS[command].model_validate(yaml.safe_load(path.read_text())))


# --- ais_perf_model in a config file: relative paths -----------------------------------------


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_from_yaml_starts_relative_paths_at_the_folder_of_the_file(config_dir, command):
    path = _write(config_dir / "new.yaml", {"ais_perf_model": ENTRY}, command)
    old = LOADERS[command].model_validate(_mapping(command, _old_spelling(config_dir)))

    loaded = LOADERS[command].from_yaml(path)

    assert _dump(loaded) == _dump(old)
    assert loaded.engine.systems_paths == [str(config_dir / "perf-data")]


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_parent_starts_relative_paths_at_the_folder_of_the_file(config_dir, parent, command):
    path = _write(config_dir / "new.yaml", {"ais_perf_model": ENTRY}, command)

    # Read against the working directory, the template would be missing and the parent would stop with 2.
    assert parent.run(command, path) == 0

    (child_command,) = parent.child_commands
    assert child_command == _supervised(_argv(command, path, parent.output, ()))
    assert parent.prepared_output()


def test_child_starts_relative_paths_at_the_folder_of_the_file(config_dir, child):
    new = _write(config_dir / "new.yaml", {"ais_perf_model": ENTRY})
    # The same settings with nothing to look up: no template, and the folder as an absolute path.
    spelled_out = _write(config_dir / "spelled-out.yaml", {"ais_perf_model": _old_spelling(config_dir)})

    compiled = child(new)

    assert _estimator(compiled) == _old_spelling(config_dir)
    assert compiled == child(spelled_out)


def test_config_opened_through_a_link_starts_paths_at_the_real_folder(config_dir, parent, child):
    # "configs" is reached as "link"; ".." must mean the parent of the real folder, not of the link.
    shared = config_dir.parent / "shared"
    (shared / "perf-data").mkdir(parents=True)
    (shared / "perf.yaml").write_text(yaml.safe_dump(OLD_FIELDS))
    link = config_dir.parent.parent / "link"
    link.symlink_to(config_dir, target_is_directory=True)
    entry = {"from": "../shared/perf.yaml", "systems_paths": ["../shared/perf-data"]}
    _write(config_dir / "new.yaml", {"ais_perf_model": entry})
    expected = {**OLD_FIELDS, "systems_paths": [str(shared / "perf-data")]}

    loaded = CorePredictionConfig.from_yaml(link / "new.yaml")

    assert {key: getattr(loaded.engine, key) for key in expected} == expected
    assert parent.run("predict", link / "new.yaml") == 0
    assert _estimator(child(link / "new.yaml")) == expected


def test_config_path_that_goes_up_from_a_link_starts_paths_at_the_folder_that_holds_the_file(config_dir, parent, child):
    # "link/.." opens the parent of the real "configs" folder. Read as text it would be the folder
    # next to the link, which holds neither the config file nor the template.
    link = config_dir.parent.parent / "link"
    link.symlink_to(config_dir, target_is_directory=True)
    entry = {"from": "configs/templates/perf.yaml", "systems_paths": ["configs/perf-data"]}
    _write(config_dir.parent / "new.yaml", {"ais_perf_model": entry})
    path = link / ".." / "new.yaml"
    expected = _old_spelling(config_dir)

    loaded = CorePredictionConfig.from_yaml(path)

    assert {key: getattr(loaded.engine, key) for key in expected} == expected
    assert parent.run("predict", path) == 0
    assert _estimator(child(path)) == expected


def test_path_in_the_value_that_goes_up_from_a_link_names_the_folder_the_system_opens(config_dir, child):
    # "hop" names far/deep, so for the system "hop/.." is "far". Read as text it would be the folder of
    # the config file, which has a "perf-data" folder of its own and no "perf.yaml".
    far = config_dir / "far"
    (far / "deep").mkdir(parents=True)
    (far / "perf-data").mkdir()
    (far / "perf.yaml").write_text(yaml.safe_dump(OLD_FIELDS))
    (config_dir / "hop").symlink_to(Path("far", "deep"), target_is_directory=True)
    entry = {"from": "hop/../perf.yaml", "systems_paths": ["hop/../perf-data"]}
    new = _write(config_dir / "new.yaml", {"ais_perf_model": entry})
    # The same folder named with the same text, as an absolute path, and no template to look up.
    spelled_out = {**OLD_FIELDS, "systems_paths": [str(config_dir / "hop" / ".." / "perf-data")]}
    absolute = _write(config_dir / "absolute.yaml", {"ais_perf_model": spelled_out})
    expected = {**OLD_FIELDS, "systems_paths": [str(far / "perf-data")]}

    loaded = CorePredictionConfig.from_yaml(new)
    compiled = child(new)

    assert {key: getattr(loaded.engine, key) for key in expected} == expected
    assert _estimator(compiled) == expected
    assert compiled == child(absolute)


# --- ais_perf_model and --set ----------------------------------------------------------------


def test_set_edits_an_entry_after_the_paths_of_the_file_were_anchored(config_dir, child):
    path = _write(config_dir / "new.yaml", {"ais_perf_model": ENTRY})

    compiled = child(path, "engine.ais_perf_model.fallback_policy=deny")

    assert _estimator(compiled) == {**_old_spelling(config_dir), "fallback_policy": "deny"}


def test_set_creates_an_entry_and_its_paths_start_at_the_working_directory(config_dir, child):
    path = _write(config_dir / "plain.yaml", {})
    (Path.cwd() / "cwd-data").mkdir()

    compiled = child(
        path,
        "engine.ais_perf_model.estimation_mode=op_level",
        "engine.ais_perf_model.systems_paths=[cwd-data]",
    )

    assert _estimator(compiled) == {
        "estimation_mode": "op_level",
        "fallback_policy": "deny",
        "systems_paths": [str(Path.cwd() / "cwd-data")],
    }


def test_model_validate_starts_relative_paths_at_the_working_directory(config_dir):
    (Path.cwd() / "cwd-data").mkdir()
    entry = {"systems_paths": ["cwd-data"]}

    config = CorePredictionConfig.model_validate(_mapping("predict", {"ais_perf_model": entry}))

    assert config.engine.systems_paths == [str(Path.cwd() / "cwd-data")]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        (
            "engine.ais_perf_model.fallback_policy=allow",
            "--set path 'engine.ais_perf_model.fallback_policy' crosses a non-mapping value",
        ),
        (
            "engine.ais_perf_model.0.fallback_policy=allow",
            "invalid --set path 'engine.ais_perf_model.0.fallback_policy'; sequence indexes are unsupported",
        ),
    ],
)
def test_set_cannot_edit_inside_a_list_of_entries(config_dir, capsys, override, message):
    entries = [{"worker_type": "aggregated", "estimation_mode": "op_level"}]
    path = _write(config_dir / "list.yaml", {"ais_perf_model": entries})

    assert f"{path}: {message}" in _child_error(capsys, path, override)


def test_set_replaces_a_list_of_entries_whole(config_dir, child):
    entries = [{"worker_type": "aggregated", "estimation_mode": "op_level"}]
    path = _write(config_dir / "list.yaml", {"ais_perf_model": entries})

    compiled = child(path, "engine.ais_perf_model=[{worker_type: aggregated, fallback_policy: allow}]")

    assert _estimator(compiled)["estimation_mode"] == "auto"
    assert _estimator(compiled)["fallback_policy"] == "allow"


def test_set_null_removes_the_entry(config_dir, child):
    new = _write(config_dir / "new.yaml", {"ais_perf_model": ENTRY})
    plain = _write(config_dir / "plain.yaml", {})

    assert child(new, "engine.ais_perf_model=null") == child(plain)


def test_parent_fix_is_to_remove_the_old_fields_when_the_file_states_them_next_to_the_key(config_dir, parent, capsys):
    # The file states every setting twice. migrate does not convert a file that sets the key, so the fix
    # must not send the author there, with the key in place or with the key removed for the run.
    path = _write(config_dir / "both.yaml", {**OLD_FIELDS, "ais_perf_model": OLD_FIELDS})

    as_written = _parent_error(parent, capsys, "predict", path)
    key_removed = _parent_error(parent, capsys, "predict", path, "engine.ais_perf_model=null")

    assert as_written.endswith(f"{_rejected(OLD_PATHS, 'it is already set, so remove the old fields')}\n")
    fix = "the file already sets it, so remove the old fields from the file"
    assert key_removed.endswith(f"{_rejected(OLD_PATHS, fix)}\n")


@pytest.mark.parametrize("given_with", ["file", "--set"])
def test_string_value_is_rejected_the_same_way_from_a_file_and_from_set(config_dir, capsys, given_with):
    if given_with == "file":
        path, overrides = _write(config_dir / "string.yaml", {"ais_perf_model": "templates/perf.yaml"}), ()
    else:
        path, overrides = _write(config_dir / "plain.yaml", {}), ("engine.ais_perf_model=templates/perf.yaml",)

    error = _child_error(capsys, path, *overrides)

    assert "engine.ais_perf_model cannot be a string; write the mapping or 'from: <file>'" in error


# --- ais_perf_model the config file gets wrong -----------------------------------------------


def test_missing_template_stops_the_parent_before_it_prepares_output(config_dir, parent, capsys):
    path = _write(config_dir / "missing.yaml", {"ais_perf_model": {"from": "templates/absent.yaml"}})

    with pytest.raises(SystemExit) as stopped:
        parent.run("predict", path)

    assert stopped.value.code == 2
    error = capsys.readouterr().err
    assert f"error: {path}: " in error
    assert f"cannot read {config_dir / 'templates' / 'absent.yaml'}" in error
    assert parent.child_commands == []
    assert not parent.output.exists()


@pytest.mark.parametrize("given_with", ["file", "--set"])
def test_misspelled_entry_key_stops_the_parent_before_overwrite_removes_the_last_prediction(
    config_dir, parent, capsys, given_with
):
    if given_with == "file":
        path, overrides = _write(config_dir / "misspelled.yaml", {"ais_perf_model": {"estimaton_mode": "op_level"}}), ()
    else:
        path, overrides = _write(config_dir / "plain.yaml", {}), ("engine.ais_perf_model.estimaton_mode=op_level",)
    parent.output.mkdir()
    last_prediction = parent.output / "prediction.json"
    last_prediction.write_text('{"from": "the run before"}')

    with pytest.raises(SystemExit) as stopped:
        supervision.main([*_argv("predict", path, parent.output, overrides), "--overwrite"])

    assert stopped.value.code == 2
    error = capsys.readouterr().err
    assert f"error: {path}: " in error
    assert (
        "engine.ais_perf_model entry for aggregated: "
        "estimaton_mode: not a perf model field (did you mean estimation_mode?)"
    ) in error
    assert parent.child_commands == []
    assert last_prediction.read_text() == '{"from": "the run before"}'


def test_missing_template_is_a_config_error_in_the_child_and_in_from_yaml(config_dir, capsys):
    path = _write(config_dir / "missing.yaml", {"ais_perf_model": {"from": "templates/absent.yaml"}})
    missing = f"cannot read {config_dir / 'templates' / 'absent.yaml'}"

    assert missing in _child_error(capsys, path)
    with pytest.raises(ValidationError, match="cannot use the template named by from"):
        CorePredictionConfig.from_yaml(path)


def test_entry_the_loader_rejects_is_reported_by_the_child(config_dir, parent, capsys):
    path = _write(config_dir / "rejected.yaml", {"ais_perf_model": {"worker_type": "mixed"}})
    problem = 'ais_perf_model: worker_type is "mixed"; use one of: prefill, decode, aggregated'

    # The parent treats the file like one it cannot read: it prepares nothing and lets the child report.
    assert parent.run("predict", path) == 0
    assert len(parent.child_commands) == 1
    assert not parent.output.exists()
    assert f"error: {path}: {problem}" in _child_error(capsys, path)
    with pytest.raises(AisPerfModelError, match="worker_type is"):
        CorePredictionConfig.from_yaml(path)


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        pytest.param({"from": "templates/absent.yaml"}, "cannot use the template named by from", id="missing template"),
        pytest.param({"worker_type": "mixed"}, 'worker_type is "mixed"', id="entry the loader rejects"),
        pytest.param({"estimaton_mode": "auto"}, "estimaton_mode: not a perf model field", id="misspelled key"),
    ],
)
def test_command_line_reports_a_bad_entry_without_a_traceback(config_dir, tmp_path, entry, problem):
    path = _write(config_dir / "bad.yaml", {"ais_perf_model": entry})
    output = tmp_path / "output"

    finished = subprocess.run(
        [sys.executable, "-m", "aisim", *_argv("predict", path, output, ())],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert finished.returncode == 2
    assert problem in finished.stderr
    assert "Traceback" not in finished.stderr
    assert not output.exists()


# --- A key the config file writes twice ------------------------------------------------------

REPEATED_KEY = "the key 'estimation_mode' is written twice (lines 10 and 12); write it once"


def _write_sections(path: Path, command: str, *sections: tuple[str, ...]) -> Path:
    """Write a config file with one engine section for each tuple of extra lines, one below the other."""
    rest = {name: value for name, value in _mapping(command, {}).items() if name != "engine"}
    engine = yaml.safe_dump({"engine": ENGINE})
    text = "".join(engine + "".join(f"  {line}\n" for line in lines) for lines in sections)
    path.write_text(text + yaml.safe_dump(rest))
    return path


def _write_text(path: Path, command: str, *engine_lines: str) -> Path:
    """Write a config file with extra lines in its engine section. A dump cannot write a key twice."""
    return _write_sections(path, command, engine_lines)


def _write_repeated_key(path: Path, command: str = "predict") -> Path:
    """Write a config whose ``engine.ais_perf_model`` gives ``estimation_mode`` twice, on lines 10 and 12."""
    lines = ("ais_perf_model:", "  estimation_mode: op_level", "  fallback_policy: allow", "  estimation_mode: auto")
    _write_text(path, command, *lines)
    # The YAML reader keeps the last value, and the run would follow it without a word.
    assert yaml.safe_load(path.read_text())["engine"]["ais_perf_model"] == {
        "estimation_mode": "auto",
        "fallback_policy": "allow",
    }
    return path


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_from_yaml_rejects_a_key_written_twice_inside_the_key(config_dir, command):
    path = _write_repeated_key(config_dir / "twice.yaml", command)

    with pytest.raises(AisPerfModelError) as failure:
        LOADERS[command].from_yaml(path)

    assert str(failure.value) == f"engine.ais_perf_model in {path}: {REPEATED_KEY}"


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_key_written_twice_inside_the_key_is_reported_by_the_child(config_dir, parent, capsys, command):
    path = _write_repeated_key(config_dir / "twice.yaml", command)

    # The parent treats the file like one it cannot read: it prepares nothing and lets the child report.
    assert parent.run(command, path) == 0
    assert len(parent.child_commands) == 1
    assert not parent.output.exists()
    error = _child_error(capsys, path, command=command)
    assert f"error: {path}: engine.ais_perf_model in {path}: {REPEATED_KEY}" in error


def test_command_line_reports_a_key_written_twice_without_a_traceback(config_dir, tmp_path):
    path = _write_repeated_key(config_dir / "twice.yaml")
    output = tmp_path / "output"

    finished = subprocess.run(
        [sys.executable, "-m", "aisim", *_argv("predict", path, output, ())],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert finished.returncode == 2
    assert f"engine.ais_perf_model in {path}: {REPEATED_KEY}" in finished.stderr
    assert "Traceback" not in finished.stderr
    assert not output.exists()


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_key_repeated_outside_the_key_keeps_its_last_value(config_dir, parent, command):
    # The engine section already gives context_length. It is given again, next to a key that repeats nothing.
    lines = ("ais_perf_model:", "  estimation_mode: op_level", "context_length: 512")
    path = _write_text(config_dir / "outside.yaml", command, *lines)
    assert path.read_text().count("  context_length: ") == 2

    loaded = LOADERS[command].from_yaml(path)
    assert parent.run(command, path) == 0

    assert (loaded.engine.estimation_mode, loaded.engine.context_length) == ("op_level", 512)
    assert parent.prepared_output()


# --- The key itself, or the engine section, written twice ------------------------------------

OP_LEVEL = "ais_perf_model: {estimation_mode: op_level}"
INTERPOLATION = "ais_perf_model: {estimation_mode: fpm_interpolation, fallback_policy: allow}"
OLD_LINES = ("estimation_mode: fpm_interpolation", "fallback_policy: allow")
# The engine sections to write, the estimation mode of the one the YAML reader keeps, and the error.
# Each section starts with the same eight lines, so the first extra line of a config is line 9.
WRITTEN_TWICE = [
    pytest.param(
        ((OP_LEVEL, INTERPOLATION),),
        "fpm_interpolation",
        "the key 'ais_perf_model' is written twice (lines 9 and 10); write it once",
        id="the key twice",
    ),
    pytest.param(
        ((OP_LEVEL,), OLD_LINES),
        "fpm_interpolation",
        "the key 'engine' is written twice (lines 1 and 10); write it once",
        id="the section twice, the key in the first",
    ),
    pytest.param(
        (OLD_LINES, (OP_LEVEL,)),
        "op_level",
        "the key 'engine' is written twice (lines 1 and 11); write it once",
        id="the section twice, the key in the last",
    ),
    pytest.param(
        ((OP_LEVEL,), (INTERPOLATION,)),
        "fpm_interpolation",
        "the key 'engine' is written twice (lines 1 and 10); write it once",
        id="the section twice, the key in both",
    ),
]


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize(("sections", "kept", "problem"), WRITTEN_TWICE)
def test_from_yaml_rejects_the_key_or_its_section_written_twice(config_dir, command, sections, kept, problem):
    path = _write_sections(config_dir / "twice.yaml", command, *sections)
    # The YAML reader keeps the last one, which alone is a config, and the run would follow it without a word.
    assert LOADERS[command].model_validate(yaml.safe_load(path.read_text())).engine.estimation_mode == kept

    # A key written twice is reported before the old fields of the section that the reader keeps.
    with pytest.raises(AisPerfModelError) as failure:
        LOADERS[command].from_yaml(path)

    assert str(failure.value) == f"engine.ais_perf_model in {path}: {problem}"


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize(("sections", "kept", "problem"), WRITTEN_TWICE)
def test_key_or_its_section_written_twice_is_reported_by_the_child(
    config_dir, parent, capsys, command, sections, kept, problem
):
    del kept
    path = _write_sections(config_dir / "twice.yaml", command, *sections)

    # As for a key written twice inside the key: the parent prepares nothing and lets the child report.
    assert parent.run(command, path) == 0
    assert len(parent.child_commands) == 1
    assert not parent.output.exists()
    error = _child_error(capsys, path, command=command)
    assert f"error: {path}: engine.ais_perf_model in {path}: {problem}" in error


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize(("sections", "kept", "problem"), WRITTEN_TWICE[:2])
def test_command_line_reports_the_key_or_its_section_written_twice_and_keeps_the_last_prediction(
    config_dir, tmp_path, command, sections, kept, problem
):
    del kept
    path = _write_sections(config_dir / "twice.yaml", command, *sections)
    output = tmp_path / "output"
    output.mkdir()
    last_prediction = output / "prediction.json"
    last_prediction.write_text('{"from": "the run before"}')

    finished = subprocess.run(
        [sys.executable, "-m", "aisim", *_argv(command, path, output, ()), "--overwrite"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert finished.returncode == 2
    assert f"engine.ais_perf_model in {path}: {problem}" in finished.stderr
    assert "Traceback" not in finished.stderr
    # --overwrite removes what the run before left only once the config is accepted.
    assert [entry.name for entry in output.iterdir()] == ["prediction.json"]
    assert last_prediction.read_text() == '{"from": "the run before"}'


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_engine_section_written_twice_without_the_key_keeps_its_last_value(config_dir, parent, child, command):
    # Neither section writes ais_perf_model, so the file reads as it did before the key existed:
    # the first section is dropped, old field included, and no error names it.
    sections = (("estimation_mode: op_level",), ("context_length: 512",))
    path = _write_sections(config_dir / "sections.yaml", command, *sections)
    assert path.read_text().count("engine:\n") == 2
    last_alone = _write(config_dir / "last.yaml", {"context_length": 512}, command)

    loaded = LOADERS[command].from_yaml(path)
    assert parent.run(command, path) == 0

    assert _dump(loaded) == _dump(LOADERS[command].from_yaml(last_alone))
    assert parent.prepared_output()
    if command == "predict":
        assert child(path) == child(last_alone)


STRICT_DIRECT_FPM = (
    "{estimation_mode: fpm_interpolation, fallback_policy: deny, "
    "estimator_config: {fpm_interpolation: {method: direct}}}"
)
PLAIN_WORKER = "workers: {aggregated: {}}"


def _write_serving_config(folder: Path, *sections: tuple[str, ...]) -> tuple[Path, Path]:
    """Write a prediction config for serving validation, and its trace.

    The config has one engine section for each tuple of extra lines. Each section starts with the
    same four lines, so the first extra line of a config is line 5.
    """
    trace = folder / "trace.json"
    trace.write_text("{}\n")
    engine = "engine:\n  model: example/model\n  hardware: h200_sxm\n  backend: sglang\n"
    source = {"type": "trace", "format": "weka", "paths": [str(trace)]}
    traffic = {"traffic": {"source": source, "load": {"type": "trace_timestamps", "agentic_lanes": 1}}}
    config = folder / "predict.yaml"
    text = "".join(engine + "".join(f"  {line}\n" for line in lines) for lines in sections)
    config.write_text(text + yaml.safe_dump(traffic))
    return config, trace


@pytest.mark.parametrize(
    ("sections", "problem"),
    [
        pytest.param(
            (("ais_perf_model: {estimation_mode: auto}", f"ais_perf_model: {STRICT_DIRECT_FPM}", PLAIN_WORKER),),
            "the key 'ais_perf_model' is written twice (lines 5 and 6); write it once",
            id="the key twice",
        ),
        pytest.param(
            (
                ("ais_perf_model: {estimation_mode: auto}", PLAIN_WORKER),
                (f"workers: {{aggregated: {{timing: {STRICT_DIRECT_FPM}}}}}",),
            ),
            "the key 'engine' is written twice (lines 1 and 7); write it once",
            id="the section twice, the key in the first",
        ),
        pytest.param(
            ((PLAIN_WORKER,), (f"ais_perf_model: {STRICT_DIRECT_FPM}", PLAIN_WORKER)),
            "the key 'engine' is written twice (lines 1 and 6); write it once",
            id="the section twice, the key in the last",
        ),
    ],
)
def test_serving_validation_rejects_the_key_or_its_section_written_twice(tmp_path, sections, problem):
    config, trace = _write_serving_config(tmp_path, *sections)
    # The YAML reader keeps the last one, which alone would be accepted.
    assert serving._scope(yaml.safe_load(config.read_text()), trace)

    with pytest.raises(AisPerfModelError) as from_the_reader:
        serving._read_prediction_config(config)
    with pytest.raises(AisPerfModelError) as from_preparation:
        _prepare_without_a_replay(tmp_path, config, trace)

    assert str(from_the_reader.value) == f"engine.ais_perf_model in {config}: {problem}"
    assert str(from_preparation.value) == str(from_the_reader.value)
    assert not (tmp_path / "serving").exists()


def test_serving_validation_reads_an_engine_section_written_twice_without_the_key_as_before(tmp_path):
    sections = ((PLAIN_WORKER,), (f"workers: {{aggregated: {{timing: {STRICT_DIRECT_FPM}}}}}",))
    config, trace = _write_serving_config(tmp_path, *sections)

    prediction = serving._read_prediction_config(config)

    assert prediction == yaml.safe_load(config.read_text())
    assert prediction["engine"]["workers"]["aggregated"]["timing"]["estimation_mode"] == "fpm_interpolation"
    assert serving._scope(prediction, trace)


# --- Configs that AISim writes itself ---------------------------------------------------


def test_saved_dump_of_a_config_with_the_new_key_is_a_file_only_in_its_file_form(config_dir):
    # A dump holds the old fields the entry was lowered to, so written to a file as it is, it is an old file.
    path = _write(config_dir / "new.yaml", {"ais_perf_model": ENTRY})
    config = CorePredictionConfig.from_yaml(path)
    saved = config_dir / "saved.yaml"
    saved.write_text(yaml.safe_dump(_dump(config)))

    with pytest.raises(AisPerfModelError) as failure:
        CorePredictionConfig.from_yaml(saved)

    assert str(failure.value) == _rejected(f"{OLD_PATHS}, engine.systems_paths", _migrate_hint(saved))
    # The dump is Python data, and AISim writes its file form, which states the key.
    assert _dump(CorePredictionConfig.model_validate(_dump(config))) == _dump(config)
    saved.write_text(yaml.safe_dump(without_old_fields(_dump(config), "predict", config_dir=config_dir)))
    assert _dump(CorePredictionConfig.from_yaml(saved)) == _dump(config)


def _child_in_process(command, *, policy, events_output, output_lock=None):
    """Stand in for the supervised process: run the child CLI here and report its exit code."""
    del policy, events_output, output_lock
    return {"status": "completed", "exit_code": cli.main(command[command.index("cli") + 1 :])}


def test_replay_configs_of_onboarding_are_read_back_and_those_of_an_earlier_release_are_rejected(
    request, monkeypatch, tmp_path, capsys
):
    *_, validation_output = request.getfixturevalue("_replay_validation_case")
    predictions: list[str] = []

    def parent_cli(argv):
        predictions.append(argv[argv.index("--config") + 1])
        return supervised_main(argv)

    # Onboarding predicts in process through the parent CLI, which is where old fields are rejected.
    monkeypatch.setattr(supervision, "main", parent_cli)
    monkeypatch.setattr(supervision, "run_process", _child_in_process)

    # Replay validation, then serving preparation: each predicts from a config that onboarding wrote.
    request.getfixturevalue("serving_case")

    replay_config = validation_output / "predict.yaml"
    assert len(predictions) == 2
    assert predictions[0] == str(replay_config)

    # Neither file states an old field, so a person can give one to the CLI or to from_yaml.
    matched_config = Path(predictions[1])
    assert matched_config.parent.name == "matched"
    assert parent_cli(_argv("predict", replay_config, tmp_path / "by-hand-new", ())) == 0
    current = [CorePredictionConfig.from_yaml(config) for config in (replay_config, matched_config)]

    # Onboarding of an earlier release wrote the estimator under engine and timing. Those files are rejected.
    # The error does not send the person to convert the file where it is: onboarding compares each file with
    # its record and rejects a converted one.
    records = (
        (replay_config, validation_output / "validation.json", ("prediction_config",)),
        (matched_config, matched_config.parent.parent / "recipe.json", ("matched_workload", "prediction_config")),
    )
    for config, report_path, keys in records:
        earlier = _as_an_earlier_release_wrote_it(yaml.safe_load(config.read_text()), config.parent)
        config.write_text(yaml.safe_dump(earlier, sort_keys=False))
        # Onboarding records the size and the hash of the file it wrote.
        report = json.loads(report_path.read_text())
        holder = report
        for key in keys[:-1]:
            holder = holder[key]
        holder[keys[-1]] = serving._identity(config)
        report_path.write_text(json.dumps(report))
    capsys.readouterr()
    with pytest.raises(SystemExit) as stopped:
        parent_cli(_argv("predict", replay_config, tmp_path / "by-hand", ()))
    assert stopped.value.code == 2
    assert not (tmp_path / "by-hand").exists()
    messages = [capsys.readouterr().err.strip()]
    for config in (replay_config, matched_config):
        with pytest.raises(AisPerfModelError) as failure:
            CorePredictionConfig.from_yaml(config)
        messages.append(str(failure.value))
    for message in messages:
        assert "engine.workers.aggregated.timing.estimation_mode" in message
        assert message.endswith(f"no longer accepted; use engine.ais_perf_model ({ONBOARD_FIX})")

    # The way out the error names: migrate writes a converted copy to a new file and leaves the file alone.
    for config, now in zip((replay_config, matched_config), current, strict=True):
        recorded = config.read_bytes()
        converted = tmp_path / f"converted-{config.parent.name}.yaml"
        assert supervised_main(["perf-model", "migrate", str(config), "--output", str(converted)]) == 0
        with pytest.raises(SystemExit) as stopped:
            supervised_main(["perf-model", "migrate", str(config), "--output", str(config)])
        assert stopped.value.code == 2
        assert config.read_bytes() == recorded
        # The copy reads back, and it asks for the replay that this release writes for the same case.
        assert prediction_to_replay_spec(CorePredictionConfig.from_yaml(converted)) == prediction_to_replay_spec(now)

    # A copy in a folder of the person's own is a file onboarding does not look at, so it can be converted.
    own_copy = tmp_path / "own" / "predict.yaml"
    own_copy.parent.mkdir()
    shutil.copy(replay_config, own_copy)
    with pytest.raises(AisPerfModelError) as failure:
        CorePredictionConfig.from_yaml(own_copy)
    assert str(failure.value).endswith(f"use engine.ais_perf_model ({_migrate_hint(own_copy)})")


def test_plan_configs_of_onboarding_are_read_back_and_those_of_an_earlier_release_are_rejected(monkeypatch, tmp_path):
    from aisim.support import plan as plan_module

    source, resources = _onboard_files(tmp_path)
    request_file = tmp_path / "request.yaml"
    assert cli.main(_onboard_args(request_file, source, resources, model=str(tmp_path))) == 0

    def plan_into(folder: Path) -> tuple[Path, Path]:
        assert cli.main(["onboard", "plan", "--config", str(request_file), "--output-dir", str(folder)]) == 0
        return folder / "predict/pilot.yaml", folder / "recommend/pilot.yaml"

    prediction, recommendation = plan_into(tmp_path / "plan")
    CorePredictionConfig.from_yaml(prediction)
    CoreRecommendationConfig.from_yaml(recommendation)

    # An earlier planner wrote the estimator under engine and timing. The plan records the hash of each config
    # and rejects a converted one, so the error does not send the person to convert the file where it is.
    configs = plan_module._configs
    with monkeypatch.context() as earlier:
        earlier.setattr(
            plan_module, "_configs", lambda *args, **kwargs: configs(*args, **{**kwargs, "old_estimator_fields": True})
        )
        prediction, recommendation = plan_into(tmp_path / "earlier-plan")
    for loader, config in ((CorePredictionConfig, prediction), (CoreRecommendationConfig, recommendation)):
        with pytest.raises(AisPerfModelError) as failure:
            loader.from_yaml(config)
        assert "engine.workers.aggregated.timing.estimation_mode" in str(failure.value)
        assert str(failure.value).endswith(f"no longer accepted; use engine.ais_perf_model ({ONBOARD_FIX})")

    # A copy outside the plan, and a plan config that was changed, can be converted.
    own_copy = tmp_path / "own.yaml"
    shutil.copy(prediction, own_copy)
    prediction.write_text(prediction.read_text() + "# edited\n")
    for changed in (own_copy, prediction):
        with pytest.raises(AisPerfModelError) as failure:
            CorePredictionConfig.from_yaml(changed)
        assert str(failure.value).endswith(f"use engine.ais_perf_model ({_migrate_hint(changed)})")
