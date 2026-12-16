# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Name and version that the `aisim` command reports, however it is started."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import aisim
from aisim import supervision
from aisim.cli_args import build_parser

pytestmark = pytest.mark.unit


def _parsers(parser, path=()):
    yield path, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                yield from _parsers(child, (*path, name))


COMMAND_PATHS = tuple(path for path, _ in _parsers(build_parser()))


# AISim 0.15.0 is the last release that ships the `aisimulate` command. Every other way to reach
# the parser, such as a supervised worker whose argv[0] is a module path, reports `aisim`.
@pytest.mark.parametrize(
    "argv0",
    [
        "/venv/bin/aisim",
        "/venv/Scripts/aisim.exe",
        "/venv/bin/aisim-script.py",
        "/site-packages/aisim/__main__.py",
        "/site-packages/aisim/resource_worker.py",
        "/venv/bin/aisimulate",
        "",
    ],
)
def test_parser_names_aisim_whatever_started_the_process(monkeypatch, argv0):
    monkeypatch.setattr(sys, "argv", [argv0])
    programs = {path: parser.prog for path, parser in _parsers(build_parser())}
    assert {(), ("predict",), ("recommend",), ("onboard",), ("perf-model",)} <= programs.keys()
    assert programs == {path: " ".join(("aisim", *path)) for path in programs}


def test_supervised_worker_reports_parser_errors_as_aisim(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["/venv/bin/aisim"])
    monkeypatch.setattr(supervision, "discover_host", lambda: SimpleNamespace(process_memory_bytes=0))
    monkeypatch.setattr(supervision, "resolve_budget", lambda _policy, _host: {"memory_limit_bytes": 1})
    seen = {}
    real_popen = subprocess.Popen

    class StopWorker(Exception):
        pass

    def popen(command, *, env, start_new_session, pass_fds=()):
        del pass_fds
        # Execute the actual parser in a child with the supervisor's environment
        # and the worker's argv[0], before substituting resource enforcement.
        with monkeypatch.context() as child:
            child.setattr(subprocess, "Popen", real_popen)
            worker = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; sys.argv[0] = '/site-packages/aisim/resource_worker.py'; "
                    "from aisim.cli_args import build_parser; build_parser().parse_args(['unknown-command'])",
                ],
                env={**env, "PYTHONPATH": str(Path(aisim.__file__).resolve().parent.parent)},
                capture_output=True,
                text=True,
                timeout=30,
            )
        assert worker.returncode == 2, worker.stdout + worker.stderr
        seen["worker_error"] = worker.stderr
        raise StopWorker

    monkeypatch.setattr(supervision.subprocess, "Popen", popen)
    with pytest.raises(StopWorker):
        supervision._run_process(
            ["worker"], policy=supervision.ResourceConfig(), timeout=None, events_output=None, directory=tmp_path
        )
    assert seen["worker_error"].startswith("usage: aisim ")
    assert "aisim: error:" in seen["worker_error"]


@pytest.mark.parametrize("path", COMMAND_PATHS, ids=lambda p: " ".join(p) or "root")
def test_help_is_available_for_every_command(capsys, path):
    with pytest.raises(SystemExit) as exited:
        supervision.main([*path, "--help"])
    assert exited.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.startswith(f"usage: {' '.join(('aisim', *path))} ")
    assert captured.err == ""


def test_argument_errors_name_the_command(capsys):
    with pytest.raises(SystemExit) as exited:
        supervision.main(["unknown-command"])
    assert exited.value.code == 2
    assert "aisim: error:" in capsys.readouterr().err


def _launch(mode, arguments, tmp_path):
    if mode == "console":
        argv = [str(Path(sys.executable).parent / "aisim"), *arguments]
    else:
        argv = [sys.executable, "-m", "aisim", *arguments]
    env = dict(os.environ)
    # Exercise this checkout in local runs and the exact installed wheel in CI.
    env["PYTHONPATH"] = str(Path(aisim.__file__).resolve().parent.parent)
    return subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)


launchers = pytest.mark.parametrize("mode", ["console", "module"], ids=["console-aisim", "module-aisim"])


@launchers
def test_real_launchers_report_the_distribution_version(mode, tmp_path):
    result = _launch(mode, ["--version"], tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == f"aisim {aisim.__version__}\n"
    assert result.stderr == ""


@pytest.mark.parametrize(
    "path",
    [(), ("predict",), ("recommend",), ("onboard",), ("perf-model",)],
    ids=["root", "predict", "recommend", "onboard", "perf-model"],
)
@launchers
def test_real_launchers_preserve_command_identity(mode, path, tmp_path):
    result = _launch(mode, [*path, "--help"], tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith(f"usage: {' '.join(('aisim', *path))} ")
    assert result.stderr == ""
