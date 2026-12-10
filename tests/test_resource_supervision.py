# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import psutil
import pytest
import yaml

from aisim.config.common import ResourceConfig
from aisim.resources import GB, MIB, HostResources
from aisim.supervision import run_process


def _policy(extra_mib=64, **kwargs):
    # Account for the pytest coordinator rather than allocating a large fixture.
    return ResourceConfig(
        memory_limit_gb=(psutil.Process().memory_info().rss + extra_mib * MIB) / GB,
        cpu_limit=1,
        reserve_memory_gb=0.0,
        reserve_memory_fraction=0.0,
        **kwargs,
    )


def _run_script(tmp_path, source, *, policy=None, timeout=5):
    script = tmp_path / "worker.py"
    script.write_text(source)
    return run_process([sys.executable, str(script)], policy=policy or _policy(), timeout=timeout)


def test_large_calibration_checkpoint_survives_supervised_export(tmp_path):
    output = tmp_path / "events.jsonl"
    script = tmp_path / "worker.py"
    script.write_text(
        "from aisim.supervision import checkpoint\n"
        "checkpoint('candidate_completed', {'calibration': 'x' * (2 * 1024 * 1024)})\n"
    )
    report = run_process(
        [sys.executable, str(script)], policy=_policy(extra_mib=160), timeout=10, events_output=str(output)
    )
    assert report["status"] == "completed"
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert records == [{"event": "candidate_completed", "value": {"calibration": "x" * (2 * 1024 * 1024)}}]


def test_calibration_checkpoint_keeps_record_and_total_bounds(tmp_path, monkeypatch):
    from aisim import supervision
    from aisim.resources import ResourceLimitError

    path = tmp_path / "events.jsonl"
    monkeypatch.setattr(supervision, "runtime_budget", lambda: {"events_path": str(path)})
    with pytest.raises(ResourceLimitError, match="checkpoint budget"):
        supervision.checkpoint("candidate_completed", {"calibration": "x" * supervision._CHECKPOINT_RECORD_BYTES})
    assert not path.exists()

    # The complete JSONL record, including its envelope and newline, fits exactly.
    envelope = len(json.dumps({"event": "candidate_completed", "value": {"calibration": ""}})) + 1
    value = {"calibration": "x" * (supervision._CHECKPOINT_RECORD_BYTES - envelope)}
    count = supervision._CHECKPOINT_TOTAL_BYTES // supervision._CHECKPOINT_RECORD_BYTES
    for index in range(count):
        supervision.checkpoint("candidate_completed", value)
        assert path.stat().st_size == (index + 1) * supervision._CHECKPOINT_RECORD_BYTES
    with path.open(encoding="utf-8") as source:
        for _ in range(count):
            assert json.loads(source.readline()) == {"event": "candidate_completed", "value": value}
        assert source.read() == ""
    with pytest.raises(ResourceLimitError, match="checkpoint budget"):
        supervision.checkpoint("candidate_completed", {"score": 1})
    assert path.stat().st_size == supervision._CHECKPOINT_TOTAL_BYTES


@pytest.mark.parametrize("full_budget", [False, True], ids=["2mib-event", "64mib-log"])
def test_resource_limited_recommendation_retains_large_partial_events(tmp_path, monkeypatch, full_budget):
    from aisim import supervision
    from aisim.config import CoreRecommendationConfig
    from aisim.resources import ResourceLimitError

    envelope = len(json.dumps({"event": "candidate_completed", "value": {"calibration": ""}})) + 1
    payload_size = supervision._CHECKPOINT_RECORD_BYTES - envelope if full_budget else 2 * MIB
    count = supervision._CHECKPOINT_TOTAL_BYTES // supervision._CHECKPOINT_RECORD_BYTES if full_budget else 1
    script = tmp_path / "checkpoint_worker.py"
    script.write_text(
        "from aisim.supervision import checkpoint\n"
        f"for _ in range({count}):\n"
        f"    checkpoint('candidate_completed', {{'calibration': 'x' * {payload_size}}})\n"
        "raise SystemExit(3)\n"
    )

    def run_checkpoint_worker(command, *, policy, events_output):
        # Replace only the workload; use the real writer, supervisor and exporter.
        assert command[1:4] == ["-m", "aisim.resource_worker", "recommend"]
        report = run_process([sys.executable, str(script)], policy=policy, timeout=10, events_output=events_output)
        assert Path(events_output).stat().st_size == count * (payload_size + envelope)
        # Model ample transfer headroom after the real worker has stopped,
        # without requiring the test host to have a multi-GiB execution budget.
        report["budget"] = {**report["budget"], "memory_limit_bytes": 8 * GB}
        monkeypatch.setattr(supervision, "discover_host", lambda: HostResources(16 * GB, 8 * GB, 4))
        return report

    monkeypatch.setattr(supervision, "run_process", run_checkpoint_worker)
    raw = yaml.safe_load(_small_cli_config(tmp_path, "recommend").read_text())
    raw["execution"] = {"resources": _policy(extra_mib=256).model_dump()}
    config = CoreRecommendationConfig.model_validate(raw)
    with pytest.raises(ResourceLimitError) as caught:
        supervision.supervised_recommendation(config, {})

    report = caught.value.plan
    assert report["status"] == "resource_limited"
    assert report["exit_code"] == 3
    assert report["termination_complete"] is True
    assert "partial_evidence_truncated" not in report
    assert len(report["partial_events"]) == count
    expected = {"event": "candidate_completed", "value": {"calibration": "x" * payload_size}}
    assert all(event == expected for event in report["partial_events"])


def _recover_partial_events(tmp_path, monkeypatch, lines, *, host, budget):
    from aisim import supervision
    from aisim.config import CoreRecommendationConfig
    from aisim.resources import ResourceLimitError

    def limited_worker(command, *, policy, events_output):
        assert command[1:4] == ["-m", "aisim.resource_worker", "recommend"]
        with Path(events_output).open("w", encoding="utf-8") as target:
            target.writelines(lines)
        return {"status": "resource_limited", "reason": "worker memory limit", "budget": budget}

    monkeypatch.setattr(supervision, "run_process", limited_worker)
    monkeypatch.setattr(supervision, "discover_host", lambda: host)
    config = CoreRecommendationConfig.model_validate(
        yaml.safe_load(_small_cli_config(tmp_path, "recommend").read_text())
    )
    with pytest.raises(ResourceLimitError, match="worker memory limit") as caught:
        supervision.supervised_recommendation(config, {})
    assert caught.value.plan["status"] == "resource_limited"
    return caught.value.plan


@pytest.mark.parametrize("tail", ["complete", "incomplete", "oversized"])
def test_partial_event_recovery_preserves_export_truncation(tmp_path, monkeypatch, tail):
    from aisim import supervision
    from aisim.config import CoreRecommendationConfig
    from aisim.resources import ResourceLimitError

    prefix = {"event": "candidate_completed", "value": {"score": 1}}
    tails = {
        "complete": "''",
        "incomplete": "'{\"event\":'",
        "oversized": "' ' * (_CHECKPOINT_RECORD_BYTES + 1) + '\\n'",
    }
    script = tmp_path / "checkpoint_worker.py"
    script.write_text(
        "from pathlib import Path\n"
        "from aisim.supervision import _CHECKPOINT_RECORD_BYTES, checkpoint, runtime_budget\n"
        "checkpoint('candidate_completed', {'score': 1})\n"
        "with Path(runtime_budget()['events_path']).open('a', encoding='utf-8') as target:\n"
        f"    target.write({tails[tail]})\n"
        "raise SystemExit(3)\n"
    )

    def run_checkpoint_worker(command, *, policy, events_output):
        assert command[1:4] == ["-m", "aisim.resource_worker", "recommend"]
        report = run_process([sys.executable, str(script)], policy=policy, timeout=10, events_output=events_output)
        assert report["status"] == "resource_limited"
        assert report["exit_code"] == 3
        assert report.get("partial_evidence_truncated", False) is (tail != "complete")
        assert Path(events_output).read_text() == json.dumps(prefix) + "\n"
        report["budget"] = {**report["budget"], "memory_limit_bytes": 8 * GB}
        monkeypatch.setattr(supervision, "discover_host", lambda: HostResources(16 * GB, 8 * GB, 4))
        return report

    monkeypatch.setattr(supervision, "run_process", run_checkpoint_worker)
    raw = yaml.safe_load(_small_cli_config(tmp_path, "recommend").read_text())
    raw["execution"] = {"resources": _policy(extra_mib=160).model_dump()}
    config = CoreRecommendationConfig.model_validate(raw)
    with pytest.raises(ResourceLimitError) as caught:
        supervision.supervised_recommendation(config, {})
    assert caught.value.plan["partial_events"] == [prefix]
    assert caught.value.plan["termination_complete"] is True
    assert caught.value.plan.get("partial_evidence_truncated", False) is (tail != "complete")


@pytest.mark.parametrize("tail", ["oversized", "incomplete", "total-budget"])
def test_partial_event_reader_excludes_invalid_tail(tmp_path, monkeypatch, tail):
    from aisim import supervision

    prefix = {"event": "candidate_completed", "value": {"score": 1}}
    prefix_line = json.dumps(prefix) + "\n"
    if tail == "total-budget":
        envelope = len(json.dumps({"event": "candidate_completed", "value": {"calibration": ""}})) + 1
        prefix = {
            "event": "candidate_completed",
            "value": {"calibration": "x" * (supervision._CHECKPOINT_RECORD_BYTES - envelope)},
        }
        prefix_line = json.dumps(prefix) + "\n"
        count = supervision._CHECKPOINT_TOTAL_BYTES // len(prefix_line)
        assert len(prefix_line) == supervision._CHECKPOINT_RECORD_BYTES
        assert count * len(prefix_line) == supervision._CHECKPOINT_TOTAL_BYTES
        invalid_tail = json.dumps({"event": "candidate_completed", "value": {"score": 2}}) + "\n"
    else:
        count = 1
        # Both tails are valid JSON; only their framing/size makes them unsafe.
        invalid_tail = json.dumps({"event": "candidate_completed", "value": {"score": 2}})
        if tail == "oversized":
            invalid_tail += " " * (supervision._CHECKPOINT_RECORD_BYTES - len(invalid_tail)) + "\n"
            assert len(invalid_tail) == supervision._CHECKPOINT_RECORD_BYTES + 1

    report = _recover_partial_events(
        tmp_path,
        monkeypatch,
        [prefix_line] * count + [invalid_tail],
        host=HostResources(16 * GB, 8 * GB, 4, process_memory_bytes=32 * MIB),
        budget={"reserved_host_memory_bytes": GB, "memory_limit_bytes": 8 * GB},
    )
    assert report["partial_events"] == [prefix] * count
    assert report["partial_evidence_truncated"] is True


@pytest.mark.parametrize(
    "constraint,retained",
    [("host", 2), ("parent", 2), ("host-exhausted", 0), ("parent-exhausted", 0), ("exact", 3)],
)
def test_partial_event_reader_respects_parent_transfer_allowance(tmp_path, monkeypatch, constraint, retained):
    # Numeric arrays exercise JSON object expansion as well as serialized size.
    event = {"event": "candidate_completed", "value": {"calibration": [0] * 4096}}
    line = json.dumps(event) + "\n"
    reserve = 16 * MIB
    parent_rss = 32 * MIB
    available = memory_limit = GB
    partial_headroom = (2 * len(line) + len(line) // 2) * 64
    if constraint == "host":
        available = reserve + partial_headroom
    elif constraint == "parent":
        memory_limit = parent_rss + partial_headroom
    elif constraint == "host-exhausted":
        available = reserve - 1
    elif constraint == "parent-exhausted":
        memory_limit = parent_rss - 1
    else:
        available = reserve + 3 * len(line) * 64
        memory_limit = parent_rss + 3 * len(line) * 64

    report = _recover_partial_events(
        tmp_path,
        monkeypatch,
        [line] * 3,
        host=HostResources(16 * GB, available, 4, process_memory_bytes=parent_rss),
        budget={"reserved_host_memory_bytes": reserve, "memory_limit_bytes": memory_limit},
    )
    assert report["partial_events"] == [event] * retained
    if retained < 3:
        assert report["partial_evidence_truncated"] is True
    else:
        assert "partial_evidence_truncated" not in report


def test_partial_event_recovery_preserves_report_when_host_discovery_fails(tmp_path, monkeypatch):
    from aisim import supervision
    from aisim.config import CoreRecommendationConfig
    from aisim.resources import ResourceLimitError

    original = {
        "status": "resource_limited",
        "reason": "worker memory limit",
        "termination_complete": True,
        "budget": {"reserved_host_memory_bytes": GB, "memory_limit_bytes": 8 * GB},
    }

    def limited_worker(command, *, policy, events_output):
        Path(events_output).write_text(json.dumps({"event": "candidate_completed"}) + "\n", encoding="utf-8")
        return original.copy()

    def discovery_fails():
        raise ResourceLimitError("cannot discover execution-host resources")

    monkeypatch.setattr(supervision, "run_process", limited_worker)
    monkeypatch.setattr(supervision, "discover_host", discovery_fails)
    config = CoreRecommendationConfig.model_validate(
        yaml.safe_load(_small_cli_config(tmp_path, "recommend").read_text())
    )
    with pytest.raises(ResourceLimitError, match="worker memory limit") as caught:
        supervision.supervised_recommendation(config, {})

    assert caught.value.plan == {**original, "partial_events": [], "partial_evidence_truncated": True}


def test_watchdog_stops_small_allocation_and_reaps_child(tmp_path):
    pidfile = tmp_path / "pid"
    result = _run_script(
        tmp_path,
        f"""
import os, time
from pathlib import Path
Path({str(pidfile)!r}).write_text(str(os.getpid()))
chunks = []
for _ in range(32):
    chunks.append(bytearray(4 * 1024 * 1024))
    time.sleep(0.05)
""",
        policy=_policy(extra_mib=48),
    )
    assert result["status"] == "resource_limited"
    assert result["peak_observed_rss_bytes"] > result["budget"]["memory_limit_bytes"]
    assert result["termination_complete"] is True
    assert not psutil.pid_exists(int(pidfile.read_text()))


def test_timeout_kills_term_resistant_descendant(tmp_path):
    parent_pid = tmp_path / "parent"
    child_pid = tmp_path / "child"
    child_source = f"""import os, signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path({str(child_pid)!r}).write_text(str(os.getpid()))
time.sleep(30)
"""
    result = _run_script(
        tmp_path,
        f"""
import os, signal, subprocess, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path({str(parent_pid)!r}).write_text(str(os.getpid()))
subprocess.Popen([sys.executable, "-c", {child_source!r}])
time.sleep(30)
""",
        timeout=0.5,
    )
    assert result["status"] == "timed_out"
    assert result["termination_complete"]
    assert not psutil.pid_exists(int(parent_pid.read_text()))
    child = int(child_pid.read_text())
    assert not psutil.pid_exists(child) or psutil.Process(child).status() == psutil.STATUS_ZOMBIE


def test_runtime_threads_are_limited_before_import(tmp_path):
    output = tmp_path / "threads.json"
    result = _run_script(
        tmp_path,
        f"""
import json, os
from pathlib import Path
keys = ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS")
Path({str(output)!r}).write_text(json.dumps({{key: os.environ[key] for key in keys}}))
""",
    )
    assert result["status"] == "completed"
    assert set(json.loads(output.read_text()).values()) == {"1"}


def test_initialization_has_a_separate_deadline(tmp_path):
    result = _run_script(tmp_path, "import time; time.sleep(30)", policy=_policy(initialization_timeout_seconds=0.2))
    assert result["status"] == "timed_out"
    assert result["reason"] == "execution initialization timed out"


def test_a_dataset_download_restarts_the_initialization_deadline(tmp_path):
    from aisim_core.data.default_systems import DOWNLOAD_MARKER_ENV

    result = _run_script(
        tmp_path,
        f"""
import os, time
from pathlib import Path
marker = Path(os.environ[{DOWNLOAD_MARKER_ENV!r}])
marker.touch()
time.sleep(1.5)
marker.unlink()
time.sleep(30)
""",
        policy=_policy(initialization_timeout_seconds=1.0),
    )
    assert result["status"] == "timed_out"
    assert result["reason"] == "execution initialization timed out"
    assert result["wall_seconds"] > 2.0  # 1.5 s of download, then a fresh 1 s deadline


def test_child_exit_code_is_preserved(tmp_path):
    result = _run_script(tmp_path, "raise SystemExit(3)")
    assert result["status"] == "resource_limited"
    assert result["exit_code"] == 3


@pytest.mark.parametrize("same_identity", [False, True])
def test_parent_lifetime_binding_checks_identity_and_is_not_inherited(tmp_path, monkeypatch, same_identity):
    from aisim.supervision import PARENT_PROCESS_ENVIRONMENT

    parent = psutil.Process()
    created = parent.create_time() if same_identity else parent.create_time() - 1
    monkeypatch.setenv(PARENT_PROCESS_ENVIRONMENT, json.dumps((parent.pid, created)))
    result = _run_script(tmp_path, f"import os; assert {PARENT_PROCESS_ENVIRONMENT!r} not in os.environ")
    assert result["status"] == ("completed" if same_identity else "cancelled")
    assert result["termination_complete"] is True
    if not same_identity:
        assert result["reason"] == "execution parent exited"


@pytest.mark.parametrize("cancelled", [False, True])
def test_cancellation_marker_checks_startup_and_is_not_inherited(tmp_path, monkeypatch, cancelled):
    from aisim.supervision import CANCELLATION_FILE_ENVIRONMENT

    marker = tmp_path / "cancel"
    if cancelled:
        marker.touch()
    monkeypatch.setenv(CANCELLATION_FILE_ENVIRONMENT, str(marker))
    result = _run_script(
        tmp_path,
        f"import os, time; assert {CANCELLATION_FILE_ENVIRONMENT!r} not in os.environ; "
        f"time.sleep({30 if cancelled else 0})",
    )
    assert result["status"] == ("cancelled" if cancelled else "completed")
    assert result["termination_complete"] is True
    if cancelled:
        assert result["reason"] == "execution cancelled"


@pytest.mark.skipif(sys.platform == "win32", reason="launch ownership uses inherited POSIX file descriptors")
def test_worker_launch_registration_preserves_identity_and_closes_writer(tmp_path, monkeypatch):
    import select

    from aisim.supervision import WORKER_REGISTRATION_FD_ENVIRONMENT

    reader, writer = os.pipe()
    monkeypatch.setenv(WORKER_REGISTRATION_FD_ENVIRONMENT, str(writer))
    identity = tmp_path / "identity.json"
    try:
        result = _run_script(
            tmp_path,
            "import json, os, psutil; from pathlib import Path; "
            f"assert {WORKER_REGISTRATION_FD_ENVIRONMENT!r} not in os.environ; "
            f"Path({str(identity)!r}).write_text(json.dumps((os.getpid(), psutil.Process().create_time())))",
        )
        assert result["status"] == "completed"
        poller = select.poll()
        poller.register(reader, select.POLLIN | select.POLLHUP)
        assert poller.poll(1000), "worker did not register"
        assert json.loads(os.read(reader, 4096)) == json.loads(identity.read_text())
        assert poller.poll(1000), "a supervisor or workload retained the registration writer"
        assert os.read(reader, 4096) == b""
    finally:
        os.close(reader)
        # run_process consumes the inherited writer, including on launch errors.
        try:
            os.close(writer)
        except OSError:
            pass


@pytest.mark.parametrize("failure", ["missing", "malformed", "override", "resources"])
@pytest.mark.parametrize("stack", ["engine", "missing-stack"])
@pytest.mark.parametrize("suffix", [".yaml", ".json"])
def test_invalid_cli_input_preserves_outputs_and_stack_error_order(tmp_path, failure, stack, suffix):
    import subprocess

    config = tmp_path / f"config{suffix}"
    if failure != "missing":
        serialize = json.dumps if suffix == ".json" else yaml.safe_dump
        config.write_text(
            "[" if failure == "malformed" else serialize({"execution": {"resources": {"memory_limit_gb": -1}}})
        )
    output = tmp_path / "output"
    output.mkdir()
    original = {"prediction.json": '{"old":true}', "resource-runtime.json": '{"old_runtime":true}'}
    for name, contents in original.items():
        (output / name).write_text(contents)
    command = [
        sys.executable,
        "-m",
        "aisim",
        "predict",
        "--config",
        str(config),
        "--stack",
        stack,
        "--output-dir",
        str(output),
        "--overwrite",
    ]
    if failure == "override":
        command += ["--set", "invalid-assignment"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    assert result.returncode == 2, result.stderr
    assert {path.name: path.read_text() for path in output.iterdir()} == original
    if stack == "missing-stack":
        assert "missing-stack" in result.stderr
        assert "could not read configuration" not in result.stderr
        assert "malformed YAML" not in result.stderr
        assert "malformed JSON" not in result.stderr
        assert "invalid --set" not in result.stderr


@pytest.mark.parametrize(
    "name,section,error",
    [
        ("traffic", {}, "collides"),
        ("placement", {}, "collides"),
        ("bad.name", {}, "invalid --output name"),
        ("missing", {}, "requires a top-level"),
        ("artifact", [], "must be a mapping"),
    ],
)
def test_recommend_output_validation_preserves_outputs(tmp_path, name, section, error):
    import os
    import subprocess

    raw = {
        "engine": {
            "mode": "aggregated",
            "model": "example/model",
            "hardware": "h200_sxm",
            "context_length": 4096,
            "workers": {"aggregated": {}},
        },
        "optimization": {
            "target": "throughput",
            "constraints": {"max_candidate_gpus": 1},
        },
    }
    if name != "missing":
        raw[name] = section
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw))
    # Metadata discovery must reject this collision without loading its provider.
    metadata = tmp_path / "test_config_adapter-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: test-config-adapter\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text(
        "[aisim.config_adapters]\nengine.placement = nonexistent_adapter:factory\n"
    )
    output = tmp_path / "output"
    (output / "recommendations").mkdir(parents=True)
    original = {
        "recommendation.json": "old result",
        "recommendation.csv": "old candidates",
        "recommendations/0001.yaml": "old config",
        "resource-runtime.json": "old diagnostics",
        "keep.txt": "unrelated file",
    }
    for filename, contents in original.items():
        (output / filename).write_text(contents)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(tmp_path), env.get("PYTHONPATH"))))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "aisim",
            "recommend",
            "--config",
            str(config),
            "--output",
            name,
            "--output-dir",
            str(output),
            "--overwrite",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2, result.stderr
    assert error in result.stderr
    assert {str(path.relative_to(output)): path.read_text() for path in output.rglob("*") if path.is_file()} == original


def _cli_arguments(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("engine:\n  model: example/model\n  hardware: h200_sxm\n  workers:\n    aggregated: {}\n")
    return ["predict", "--config", str(config), "--output-dir", str(tmp_path / "output")]


@pytest.mark.parametrize(
    "extra,backend,message",
    [
        (["--telemetry-sample-interval-ms", "0"], "vllm", "finite and positive"),
        (["--telemetry-sample-interval-ms", "-1"], "vllm", "finite and positive"),
        (["--telemetry-sample-interval-ms", "nan"], "vllm", "finite and positive"),
        (["--telemetry-sample-interval-ms", "inf"], "vllm", "finite and positive"),
        (["--online"], "vllm", "telemetry capture requires offline --stack engine"),
        (["--stack", "legacy"], "vllm", "telemetry capture requires offline --stack engine"),
        ([], "trtllm", "telemetry capture requires offline native vLLM/SGLang"),
    ],
)
@pytest.mark.parametrize("capture_flag", ["--capture-telemetry", "--export-html"])
def test_supervisor_rejects_invalid_telemetry_before_overwrite(
    tmp_path, monkeypatch, capsys, extra, backend, message, capture_flag
):
    from aisim import cli_args, supervision

    prior = {
        name: f"prior {name}\n"
        for name in (
            "prediction.json",
            "report.html",
            "telemetry-requests.jsonl",
            "telemetry-samples.jsonl",
            "keep.txt",
        )
    }
    for name, contents in prior.items():
        (tmp_path / name).write_text(contents)
    raw = {
        "engine": {
            "model": "example/model",
            "hardware": "h200_sxm",
            "backend": backend,
            "workers": {"aggregated": {}},
        }
    }
    monkeypatch.setattr(cli_args, "_load_mapping", lambda _: raw)
    monkeypatch.setattr(supervision, "_installed_names", lambda _: ["legacy"])

    def forbidden_run(*args, **kwargs):
        pytest.fail("invalid telemetry options reached execution")

    monkeypatch.setattr(supervision, "run_process", forbidden_run)
    with pytest.raises(SystemExit) as exc:
        supervision.main(
            [
                "predict",
                "-c",
                "unused.yaml",
                capture_flag,
                "--output-dir",
                str(tmp_path),
                "--overwrite",
                *extra,
            ]
        )
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert {path.name: path.read_text() for path in tmp_path.iterdir()} == prior


@pytest.mark.parametrize("probe", ["discover_host", "resolve_budget"])
@pytest.mark.parametrize("detailed_plan", [False, True])
def test_early_resource_failure_keeps_a_complete_runtime_envelope(tmp_path, monkeypatch, probe, detailed_plan):
    from aisim import supervision
    from aisim.resources import HostResources, ResourceLimitError

    details = {"budget": {"memory_limit_bytes": 100}, "peak_observed_rss_bytes": 90} if detailed_plan else {}

    def refuse(*args, **kwargs):
        raise ResourceLimitError(
            "resource probe failed", plan={"status": "resource_limited", "reason": "probe", **details}
        )

    monkeypatch.setattr(supervision, "discover_host", lambda: HostResources(16 * GB, 8 * GB, 4))
    monkeypatch.setattr(supervision, probe, refuse)
    assert supervision.main(_cli_arguments(tmp_path)) == 3
    plan = json.loads((tmp_path / "output/resource-plan.json").read_text())
    assert plan["schema_version"] == 1
    assert plan["status"] == "resource_limited"
    assert plan["reason"] == "probe"
    assert plan["estimate"] is None
    assert plan["budget"] == details.get("budget")
    assert plan["requested_resources"] == ResourceConfig().model_dump(mode="json")
    if probe == "discover_host":
        assert plan["host"] is None
    else:
        assert plan["host"]["available_memory_bytes"] == 8 * GB
    report = json.loads((tmp_path / "output/resource-runtime.json").read_text())
    assert report["schema_version"] == 1
    assert report["status"] == "resource_limited"
    assert report["reason"] == "probe"
    assert report["requested_resources"] == ResourceConfig().model_dump(mode="json")
    for key in (
        "exit_code",
        "budget",
        "peak_observed_rss_bytes",
        "wall_seconds",
        "thread_limit_per_runtime",
        "termination_complete",
    ):
        assert report[key] == details.get(key)


@pytest.mark.parametrize("child_code,expected", [(-9, 1), (-15, 1), (2, 2)])
def test_cli_normalizes_signal_exit_but_retains_raw_diagnostics(tmp_path, monkeypatch, child_code, expected):
    from aisim import supervision

    monkeypatch.setattr(
        supervision,
        "run_process",
        lambda *args, **kwargs: {"status": "failed", "reason": "child failed", "exit_code": child_code},
    )
    assert supervision.main(_cli_arguments(tmp_path)) == expected
    report = json.loads((tmp_path / "output/resource-runtime.json").read_text())
    assert report["exit_code"] == child_code


def test_overwrite_clears_stale_results_before_early_resource_refusal(tmp_path):
    import subprocess

    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "engine": {
                    "mode": "aggregated",
                    "model": "example/model",
                    "hardware": "h200_sxm",
                    "workers": {"aggregated": {}},
                },
                "optimization": {"target": "throughput"},
                "execution": {"resources": {"memory_limit_gb": 0.000001}},
            }
        )
    )
    output = tmp_path / "output"
    recommendations = output / "recommendations"
    recommendations.mkdir(parents=True)
    (output / "recommendation.json").write_text('{"old":true}')
    (recommendations / "0001.yaml").write_text("old: true\n")
    (output / "notes.txt").write_text("keep")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "aisim",
            "recommend",
            "--config",
            str(config),
            "--output-dir",
            str(output),
            "--overwrite",
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 3, result.stderr
    assert not (output / "recommendation.json").exists()
    assert not (recommendations / "0001.yaml").exists()
    assert (output / "notes.txt").read_text() == "keep"
    assert json.loads((output / "resource-runtime.json").read_text())["status"] == "resource_limited"
    plan = json.loads((output / "resource-plan.json").read_text())
    assert plan["status"] == "resource_limited"
    assert plan["budget"]["memory_limit_bytes"] == 1000
    assert plan["host"]["process_memory_bytes"] > 1000
    assert plan["estimate"] is None


def test_public_cli_runs_small_native_prediction_with_resource_evidence(tmp_path):
    import subprocess

    config = tmp_path / "predict.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "engine": {
                    "model": "example/model",
                    "hardware": "h200_sxm",
                    "context_length": 1024,
                    "workers": {
                        "aggregated": {
                            "kv_cache": {"capacity": {"type": "fixed", "blocks": 128}},
                            "timing": {"type": "fixed", "prefill_ms": 1, "decode_ms": 1},
                        }
                    },
                },
                "traffic": {
                    "source": {"type": "synthetic", "input_tokens": 8, "output_tokens": 2},
                    "load": {"type": "concurrency", "concurrency": 2},
                    "stop": {"requests": 4},
                },
                "execution": {"resources": {"cpu_limit": 1}},
            }
        )
    )
    output = tmp_path / "output"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "aisim",
            "predict",
            "--config",
            str(config),
            "--output-dir",
            str(output),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert (output / "prediction.json").is_file()
    runtime = json.loads((output / "resource-runtime.json").read_text())
    assert runtime["status"] == "completed"
    assert runtime["budget"]["cpu_limit"] == 1
    assert runtime["peak_observed_rss_bytes"] > 0
    events = [json.loads(line) for line in (output / "execution-events.jsonl").read_text().splitlines()]
    assert any(event["event"] == "resource_plan" for event in events)


@pytest.mark.parametrize("profile", [{}, {"duration_seconds": 86400}])
def test_public_cli_profile_uses_unqualified_supervised_resource_plan(tmp_path, profile):
    import subprocess

    trace = tmp_path / "play.json"
    trace.write_text(
        json.dumps(
            {
                "id": "play",
                "models": ["model"],
                "block_size": 4,
                "hash_id_scope": "local",
                "requests": [{"t": 0, "type": "s", "model": "model", "in": 4, "out": 1, "hash_ids": [1]}],
            }
        )
    )
    config = tmp_path / "profile.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "engine": {
                    "model": "example/model",
                    "hardware": "h200_sxm",
                    "context_length": 1024,
                    "workers": {
                        "aggregated": {
                            "kv_cache": {"block_size": 4, "capacity": {"type": "fixed", "blocks": 128}},
                            "timing": {"type": "fixed", "prefill_ms": 600000, "decode_ms": 1},
                        }
                    },
                },
                "traffic": {
                    "source": {"type": "trace", "format": "weka", "paths": [str(trace)]},
                    "load": {
                        "type": "trace_timestamps",
                        "agentic_lanes": 1,
                        "agentic_snapshot": {"seed": 42},
                        "agentic_profile": profile,
                    },
                },
            }
        )
    )
    output = tmp_path / "output"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "aisim",
            "predict",
            "--config",
            str(config),
            "--output-dir",
            str(output),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    runtime = json.loads((output / "resource-runtime.json").read_text())
    assert runtime["status"] == "completed"
    assert runtime["peak_observed_rss_bytes"] > 0
    events = [json.loads(line) for line in (output / "execution-events.jsonl").read_text().splitlines()]
    plan = next(event["value"] for event in events if event["event"] == "resource_plan")
    assert plan["effective_parallelism"] == 1
    assert plan["estimate"]["estimated_peak_bytes"] is None
    assert plan["estimate"]["allocation_model"] == "agentic-profile-unqualified-v1"
    report = json.loads((output / "prediction.json").read_text())["agentic_profile"]
    assert report["options"]["duration_seconds"] == profile.get("duration_seconds", 3600)
    assert report["plays_started"] > 1
    assert report["successful_responses"] > 0


def test_sdk_recommendation_is_supervised_and_refuses_oversized_input():
    from aisim.config import CoreRecommendationConfig
    from aisim.recommend import run_recommendation
    from aisim.runner import EngineReplayRunnerFactory

    raw = yaml.safe_load(
        Path("tests/e2e/configs/unified_cli/recommend/engine/01-default-preset-throughput.yaml").read_text()
    )
    raw["traffic"] = {
        "source": {"type": "synthetic", "input_tokens": 10240, "output_tokens": 1024},
        "load": {"type": "concurrency", "concurrency": 64512},
        "stop": {"requests_per_load_unit": 100},
    }
    raw["optimizer"].update(max_trials=1, parallelism=1)
    raw["execution"] = {"resources": {"memory_limit_gb": 2.0}}
    config = CoreRecommendationConfig.model_validate(raw)
    result = run_recommendation(config, stack="engine", runner_factory=EngineReplayRunnerFactory(), show_progress=False)
    assert result.counts.resource_limited == 1
    assert result.counts.evaluated == 0
    assert result.candidates[0].status == "resource_limited"
    assert result.execution_resources["termination_complete"]
    assert result.execution_resources["peak_observed_rss_bytes"] > 0


@contextmanager
def _child_with_grandchild():
    """Yield a child and its detached grandchild's PID; the child exits when its stdin closes."""
    import subprocess

    source = """import subprocess, sys
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
print(child.pid, flush=True)
sys.stdin.readline()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", source], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    grandchild = None
    try:
        grandchild = int(process.stdout.readline())
        yield process, grandchild
    finally:
        if grandchild is not None and psutil.pid_exists(grandchild):
            psutil.Process(grandchild).kill()
        process.kill()
        process.wait()
        process.stdin.close()
        process.stdout.close()


@pytest.mark.parametrize("proc_children", [True, False])
def test_owned_tree_close_stops_an_observed_descendant_after_its_parent_exits(monkeypatch, proc_children):
    from aisim import resources
    from aisim.supervision import OwnedTree

    if proc_children and not resources._PROC_CHILDREN:
        pytest.skip("this kernel has no /proc/<pid>/task/<tid>/children files")
    monkeypatch.setattr(resources, "_PROC_CHILDREN", proc_children)
    # The grandchild leaves the session and outlives its parent, so neither the
    # process group nor a later discovery reaches it; only its observed identity does.
    with _child_with_grandchild() as (process, grandchild):
        tree = OwnedTree(process)
        tree.sample()
        process.stdin.close()
        process.wait(timeout=5)
        tree.sample()
        assert grandchild in {pid for pid, _ in tree.known}
        tree.close()
        assert not psutil.pid_exists(grandchild) or psutil.Process(grandchild).status() == psutil.STATUS_ZOMBIE


def test_descendants_fall_back_instead_of_dropping_an_unreadable_subtree(monkeypatch):
    import errno

    from aisim import resources

    if not resources._PROC_CHILDREN:
        pytest.skip("this kernel has no /proc/<pid>/task/<tid>/children files")
    iterdir = Path.iterdir
    with _child_with_grandchild() as (process, grandchild):
        unreadable = Path(f"/proc/{process.pid}/task")

        def fail(path):
            if path == unreadable:
                raise OSError(errno.EMFILE, "Too many open files")
            return iterdir(path)

        monkeypatch.setattr(Path, "iterdir", fail)
        # A live child whose threads cannot be listed must not hide its subtree.
        assert grandchild in {child.pid for child in resources.descendants_of(psutil.Process())}


def test_pool_termination_reaps_before_shutdown_returns():
    import multiprocessing
    import time

    from aisim.supervision import terminate_pool

    worker = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(30,))
    worker.start()

    class Pool:
        def __init__(self):
            self._processes = {worker.pid: worker}
            self.closed = False

        def shutdown(self, *, wait, cancel_futures):
            assert wait and cancel_futures
            assert not worker.is_alive()
            assert worker.exitcode is not None
            self.closed = True

    pool = Pool()
    terminate_pool(pool)
    assert pool.closed
    assert not psutil.pid_exists(worker.pid)


def test_completed_events_survive_interruption(tmp_path):
    output = tmp_path / "events.jsonl"
    script = tmp_path / "worker.py"
    script.write_text("""
import json, os, time
from pathlib import Path
budget = json.loads(os.environ["_AISIM_SUPERVISED_BUDGET"])
Path(budget["ready_path"]).touch()
Path(budget["events_path"]).write_text('{"event":"candidate_completed","value":{"score":1}}\\n' + '{"event":')
time.sleep(30)
""")
    report = run_process([sys.executable, str(script)], policy=_policy(), timeout=0.5, events_output=str(output))
    assert report["status"] == "timed_out"
    assert [json.loads(line) for line in output.read_text().splitlines()] == [
        {"event": "candidate_completed", "value": {"score": 1}}
    ]


def test_cancellation_cleans_only_the_owned_process_tree(tmp_path, monkeypatch):
    import subprocess

    import aisim.supervision as supervision

    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    original = supervision.discover_host
    calls = 0
    owned = tmp_path / "pid"

    def interrupt():
        nonlocal calls
        calls += 1
        if calls == 5:
            raise KeyboardInterrupt
        return original()

    monkeypatch.setattr(supervision, "discover_host", interrupt)
    try:
        result = _run_script(
            tmp_path,
            f"""
import os, time
from pathlib import Path
Path({str(owned)!r}).write_text(str(os.getpid()))
time.sleep(30)
""",
        )
        assert result["status"] == "cancelled"
        assert not psutil.pid_exists(int(owned.read_text()))
        assert unrelated.poll() is None
    finally:
        unrelated.terminate()
        unrelated.wait()


@pytest.mark.parametrize(
    "signal_name",
    [
        "SIGTERM",
        pytest.param("SIGHUP", marks=pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")),
    ],
)
def test_sigterm_cancels_the_run_and_stops_the_owned_process_tree(tmp_path, signal_name):
    import os
    import signal
    import subprocess
    import time

    import aisim.supervision as supervision

    owned = tmp_path / "pid"
    report = tmp_path / "report.json"
    worker = tmp_path / "worker.py"
    worker.write_text(f"""
import os, time
from pathlib import Path
Path({str(owned)!r}).write_text(str(os.getpid()))
time.sleep(30)
""")
    supervisor = tmp_path / "supervisor.py"
    supervisor.write_text(f"""
import json, sys
from pathlib import Path
from aisim.config.common import ResourceConfig
from aisim.supervision import run_process
policy = ResourceConfig(cpu_limit=1, reserve_memory_gb=0.0, reserve_memory_fraction=0.0)
result = run_process([sys.executable, {str(worker)!r}], policy=policy, timeout=30)
Path({str(report)!r}).write_text(json.dumps(result))
""")
    package_root = str(Path(supervision.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [package_root, os.environ.get("PYTHONPATH")]))}
    process = subprocess.Popen([sys.executable, str(supervisor)], env=env)
    worker = None
    try:
        deadline = time.monotonic() + 20
        while not owned.exists() or not owned.read_text():
            assert process.poll() is None, "supervisor exited before its worker started"
            assert time.monotonic() < deadline, "worker did not start"
            time.sleep(0.05)
        worker_pid = int(owned.read_text())
        # Keep the worker's identity (pid plus start time) so cleanup cannot hit a reused pid.
        worker = psutil.Process(worker_pid)
        process.send_signal(getattr(signal, signal_name))
        assert process.wait(timeout=20) == 0
        result = json.loads(report.read_text())
        assert result["status"] == "cancelled"
        assert result["reason"] == "execution cancelled"
        assert result["termination_complete"] is True
        assert not psutil.pid_exists(worker_pid) or psutil.Process(worker_pid).status() == psutil.STATUS_ZOMBIE
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        # The worker runs in its own session, so a supervisor that died from the signal leaves it behind.
        if worker is not None and worker.is_running():
            worker.kill()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGHUP"])
def test_inherited_ignored_signal_keeps_the_run_going(tmp_path, signal_name):
    import os
    import signal
    import subprocess
    import time

    import aisim.supervision as supervision

    started = tmp_path / "started"
    report = tmp_path / "report.json"
    worker = tmp_path / "worker.py"
    worker.write_text(f"""
import time
from pathlib import Path
Path({str(started)!r}).write_text("1")
time.sleep(2)
""")
    supervisor = tmp_path / "supervisor.py"
    supervisor.write_text(f"""
import json, signal, sys
from pathlib import Path
from aisim.config.common import ResourceConfig
from aisim.supervision import run_process
policy = ResourceConfig(cpu_limit=1, reserve_memory_gb=0.0, reserve_memory_fraction=0.0)
result = run_process([sys.executable, {str(worker)!r}], policy=policy, timeout=30)
result["ignored_after"] = signal.getsignal(signal.{signal_name}) is signal.SIG_IGN
Path({str(report)!r}).write_text(json.dumps(result))
""")
    package_root = str(Path(supervision.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [package_root, os.environ.get("PYTHONPATH")]))}
    signum = getattr(signal, signal_name)
    # nohup starts the command with SIGHUP ignored (a launcher can do the same for SIGTERM);
    # preexec_fn reproduces that disposition.
    process = subprocess.Popen(
        [sys.executable, str(supervisor)],
        env=env,
        preexec_fn=lambda: signal.signal(signum, signal.SIG_IGN),
    )
    try:
        deadline = time.monotonic() + 20
        while not started.exists():
            assert process.poll() is None, "supervisor exited before its worker started"
            assert time.monotonic() < deadline, "worker did not start"
            time.sleep(0.05)
        process.send_signal(signum)
        assert process.wait(timeout=30) == 0
        result = json.loads(report.read_text())
        assert result["status"] == "completed"
        assert result["ignored_after"] is True
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGHUP"])
def test_signal_reaches_an_application_callback_after_the_owned_tree_is_closed(tmp_path, signal_name):
    import os
    import signal
    import subprocess
    import time

    import aisim.supervision as supervision

    owned = tmp_path / "pid"
    calls = tmp_path / "calls"
    report = tmp_path / "report.json"
    worker = tmp_path / "worker.py"
    worker.write_text(f"""
import os, time
from pathlib import Path
Path({str(owned)!r}).write_text(str(os.getpid()))
time.sleep(30)
""")
    supervisor = tmp_path / "supervisor.py"
    supervisor.write_text(f"""
import json, signal, sys
from pathlib import Path
import psutil
from aisim.config.common import ResourceConfig
from aisim.supervision import run_process

def callback(signum, frame):
    # Record each delivery and whether the owned worker was still running at that point.
    worker_pid = int(Path({str(owned)!r}).read_text())
    alive = psutil.pid_exists(worker_pid) and psutil.Process(worker_pid).status() != psutil.STATUS_ZOMBIE
    with open({str(calls)!r}, "a") as handle:
        handle.write(f"{{signum}} {{int(alive)}}\\n")

signal.signal(signal.{signal_name}, callback)
policy = ResourceConfig(cpu_limit=1, reserve_memory_gb=0.0, reserve_memory_fraction=0.0)
result = run_process([sys.executable, {str(worker)!r}], policy=policy, timeout=30)
result["callback_after"] = signal.getsignal(signal.{signal_name}) is callback
Path({str(report)!r}).write_text(json.dumps(result))
""")
    package_root = str(Path(supervision.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [package_root, os.environ.get("PYTHONPATH")]))}
    signum = getattr(signal, signal_name)
    process = subprocess.Popen([sys.executable, str(supervisor)], env=env)
    worker = None
    try:
        deadline = time.monotonic() + 20
        while not owned.exists() or not owned.read_text():
            assert process.poll() is None, "supervisor exited before its worker started"
            assert time.monotonic() < deadline, "worker did not start"
            time.sleep(0.05)
        worker = psutil.Process(int(owned.read_text()))
        process.send_signal(signum)
        assert process.wait(timeout=20) == 0
        result = json.loads(report.read_text())
        assert result["status"] == "cancelled"
        assert result["termination_complete"] is True
        assert result["callback_after"] is True
        # Delivered exactly once, and only after the worker tree was gone.
        assert calls.read_text().splitlines() == [f"{int(signum)} 0"]
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if worker is not None and worker.is_running():
            worker.kill()


def test_previous_handlers_get_nothing_without_a_stop_request(tmp_path):
    import signal

    from aisim.supervision import _TerminationSignal

    received = []

    def previous(signum, frame):
        received.append(signum)

    original = {signum: signal.signal(signum, previous) for signum in _TerminationSignal.SIGNALS}
    try:
        result = _run_script(tmp_path, "pass")
        assert result["status"] == "completed"
        assert received == []
    finally:
        for signum, handler in original.items():
            signal.signal(signum, handler)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_run_process_off_the_main_thread_leaves_signal_handlers_alone(tmp_path):
    import signal
    import threading
    import time

    from aisim.supervision import _TerminationSignal

    def previous(signum, frame):
        pass

    original = {signum: signal.signal(signum, previous) for signum in _TerminationSignal.SIGNALS}
    outcome = {}

    def run():
        try:
            outcome["result"] = _run_script(tmp_path, "import time\ntime.sleep(0.5)\n")
        except BaseException as error:  # surfaced by the assertions below
            outcome["error"] = error

    try:
        # signal.signal() raises ValueError off the main thread; the run must not try.
        thread = threading.Thread(target=run)
        thread.start()
        while thread.is_alive():
            for signum in _TerminationSignal.SIGNALS:
                assert signal.getsignal(signum) is previous
            time.sleep(0.01)
        thread.join()
        assert "error" not in outcome, outcome.get("error")
        assert outcome["result"]["status"] == "completed"
        for signum in _TerminationSignal.SIGNALS:
            assert signal.getsignal(signum) is previous
    finally:
        for signum, handler in original.items():
            signal.signal(signum, handler)


def test_run_process_restores_the_previous_sigterm_handler(tmp_path):
    import signal

    from aisim.supervision import _TerminationSignal

    def previous(signum, frame):
        pass

    original = {signum: signal.signal(signum, previous) for signum in _TerminationSignal.SIGNALS}
    try:
        result = _run_script(tmp_path, "pass")
        assert result["status"] == "completed"
        for signum in _TerminationSignal.SIGNALS:
            assert signal.getsignal(signum) is previous
    finally:
        for signum, handler in original.items():
            signal.signal(signum, handler)


def test_sigterm_during_finalization_reports_the_run_as_cancelled(tmp_path, monkeypatch):
    import signal

    import aisim.supervision as supervision

    close = supervision.OwnedTree.close

    def close_then_sigterm(self):
        close(self)
        # The worker already exited and the poll loop ended; the stop request lands during cleanup.
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(supervision.OwnedTree, "close", close_then_sigterm)
    previous = signal.getsignal(signal.SIGTERM)
    result = _run_script(tmp_path, "pass")
    assert result["status"] == "cancelled"
    assert result["reason"] == "execution cancelled"
    assert result["exit_code"] == 0
    assert signal.getsignal(signal.SIGTERM) is previous


def test_sigterm_during_finalization_keeps_a_timeout_status(tmp_path, monkeypatch):
    import signal

    import aisim.supervision as supervision

    close = supervision.OwnedTree.close

    def close_then_sigterm(self):
        close(self)
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(supervision.OwnedTree, "close", close_then_sigterm)
    result = _run_script(tmp_path, "import time\ntime.sleep(30)\n", timeout=0.5)
    assert result["status"] == "timed_out"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_sigterm_in_the_poll_where_initialization_times_out_reports_the_run_as_cancelled(tmp_path, monkeypatch):
    import signal
    import time

    import aisim.supervision as supervision

    discover_host = supervision.discover_host
    calls = []

    def discover_then_sigterm(*args, **kwargs):
        host = discover_host(*args, **kwargs)
        calls.append(True)
        if len(calls) == 2:
            # First in-loop sample: the loop-top check already ran. Let the initialization deadline
            # pass and record the stop request before the timeout branch is reached.
            time.sleep(0.3)
            signal.raise_signal(signal.SIGTERM)
        return host

    monkeypatch.setattr(supervision, "discover_host", discover_then_sigterm)
    result = _run_script(
        tmp_path, "import time\ntime.sleep(30)\n", policy=_policy(initialization_timeout_seconds=0.1), timeout=10
    )
    assert len(calls) >= 2
    assert result["status"] == "cancelled"
    assert result["reason"] == "execution cancelled"


def test_sigterm_during_finalization_keeps_a_worker_resource_refusal(tmp_path, monkeypatch):
    import signal

    import aisim.supervision as supervision

    close = supervision.OwnedTree.close

    def close_then_sigterm(self):
        close(self)
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(supervision.OwnedTree, "close", close_then_sigterm)
    result = _run_script(tmp_path, "raise SystemExit(3)\n")
    assert result["status"] == "resource_limited"
    assert result["exit_code"] == 3


def test_sigterm_during_finalization_keeps_a_worker_failure(tmp_path, monkeypatch):
    import signal

    import aisim.supervision as supervision

    close = supervision.OwnedTree.close

    def close_then_sigterm(self):
        close(self)
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(supervision.OwnedTree, "close", close_then_sigterm)
    result = _run_script(tmp_path, "raise SystemExit(1)\n")
    assert result["status"] == "failed"
    assert result["exit_code"] == 1


def _sigterm_when_the_worker_exit_is_observed(monkeypatch):
    import signal
    import subprocess

    poll = subprocess.Popen.poll
    sent = []

    def poll_then_sigterm(self):
        code = poll(self)
        if code is not None and not sent:
            # The loop-top check already ran; the stop request lands as the worker exit is observed.
            sent.append(True)
            signal.raise_signal(signal.SIGTERM)
        return code

    monkeypatch.setattr(subprocess.Popen, "poll", poll_then_sigterm)
    return sent


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_worker_killed_by_the_same_sigterm_reports_the_run_as_cancelled(tmp_path, monkeypatch):
    import signal

    sent = _sigterm_when_the_worker_exit_is_observed(monkeypatch)
    previous = signal.getsignal(signal.SIGTERM)
    result = _run_script(tmp_path, "import os, signal\nos.kill(os.getpid(), signal.SIGTERM)\n")
    assert sent
    assert result["status"] == "cancelled"
    assert result["reason"] == "execution cancelled"
    assert result["exit_code"] == -signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is previous


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_worker_killed_before_the_supervisor_receives_the_same_sigterm_reports_the_run_as_cancelled(
    tmp_path, monkeypatch
):
    import signal
    import tempfile

    cleanup = tempfile.TemporaryDirectory.cleanup
    sent = []

    def cleanup_then_sigterm(self):
        cleanup(self)
        # The worker died from its copy first and its exit was already classified as a failure;
        # the supervisor's copy lands only while the monitor directory is removed.
        if Path(self.name).name.startswith("aisim-monitor-") and not sent:
            sent.append(True)
            signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", cleanup_then_sigterm)
    previous = signal.getsignal(signal.SIGTERM)
    result = _run_script(tmp_path, "import os, signal\nos.kill(os.getpid(), signal.SIGTERM)\n")
    assert sent
    assert result["status"] == "cancelled"
    assert result["reason"] == "execution cancelled"
    assert result["exit_code"] == -signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is previous


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_worker_killed_by_a_signal_without_a_stop_request_still_fails(tmp_path):
    import signal

    result = _run_script(tmp_path, "import os, signal\nos.kill(os.getpid(), signal.SIGTERM)\n")
    assert result["status"] == "failed"
    assert result["exit_code"] == -signal.SIGTERM


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("worker_signal", ["SIGSEGV", "SIGKILL"])
def test_worker_killed_by_a_different_signal_during_a_stop_request_still_fails(tmp_path, monkeypatch, worker_signal):
    import signal

    # The supervisor records SIGTERM as the worker exit is observed, but the worker died from
    # another signal; that is a crash or a kill, not the stop request.
    sent = _sigterm_when_the_worker_exit_is_observed(monkeypatch)
    previous = signal.getsignal(signal.SIGTERM)
    result = _run_script(tmp_path, f"import os, signal\nos.kill(os.getpid(), signal.{worker_signal})\n")
    assert sent
    assert result["status"] == "failed"
    assert result["exit_code"] == -getattr(signal, worker_signal)
    assert signal.getsignal(signal.SIGTERM) is previous


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize(("worker_signal", "status"), [("SIGKILL", "failed"), ("SIGTERM", "cancelled")])
def test_a_stop_request_after_the_worker_died_keeps_the_exit_classification(
    tmp_path, monkeypatch, worker_signal, status
):
    import signal
    import time

    import psutil

    import aisim.supervision as supervision

    # The worker dies while the supervisor sleeps between polls, and SIGTERM reaches the
    # supervisor before the next loop-top check, so that check sees the stop request first.
    # The worker waits for the sleep callback to release it, so it cannot exit before the
    # supervisor has polled it once and gone to sleep.
    dying = tmp_path / "dying"
    release = tmp_path / "release"
    sleep = time.sleep
    sent = []

    def sleep_then_sigterm(seconds):
        sleep(seconds)
        if sent or not dying.exists():
            return
        worker = psutil.Process(int(dying.read_text()))
        release.touch()
        deadline = time.monotonic() + 5
        while worker.status() != psutil.STATUS_ZOMBIE and time.monotonic() < deadline:
            sleep(0.01)
        # Record whether the worker had already exited, so a wait that expires while it is
        # still alive fails the test instead of exercising a stop-before-death ordering.
        sent.append(worker.status() == psutil.STATUS_ZOMBIE)
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(supervision.time, "sleep", sleep_then_sigterm)
    previous = signal.getsignal(signal.SIGTERM)
    result = _run_script(
        tmp_path,
        "import os, signal, time\nfrom pathlib import Path\n"
        f"Path({str(dying)!r}).write_text(str(os.getpid()))\n"
        f"while not Path({str(release)!r}).exists():\n"
        "    time.sleep(0.01)\n"
        f"os.kill(os.getpid(), signal.{worker_signal})\n",
    )
    assert sent == [True], "the worker must have exited before the supervisor received SIGTERM"
    assert result["status"] == status
    assert result["exit_code"] == -getattr(signal, worker_signal)
    assert signal.getsignal(signal.SIGTERM) is previous


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_a_handler_installed_outside_python_is_left_in_place(tmp_path, monkeypatch):
    import signal

    # signal.getsignal reports a handler installed outside Python (an embedding host) as None,
    # and signal.signal returns None for it and cannot restore it. Simulate that for SIGTERM.
    real_getsignal, real_signal = signal.getsignal, signal.signal
    installed = []

    def getsignal(signum):
        return None if signum == signal.SIGTERM else real_getsignal(signum)

    def install(signum, handler):
        installed.append(signum)
        previous = real_signal(signum, handler)
        return None if signum == signal.SIGTERM else previous

    previous = real_getsignal(signal.SIGTERM)
    monkeypatch.setattr(signal, "getsignal", getsignal)
    monkeypatch.setattr(signal, "signal", install)
    try:
        result = _run_script(tmp_path, "pass\n")
    finally:
        monkeypatch.undo()
        current = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, previous)
    assert result["status"] == "completed"
    assert signal.SIGTERM not in installed
    assert current is previous


@pytest.mark.parametrize(
    "stop_request",
    [False, pytest.param(True, marks=pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals"))],
)
def test_worker_exit_status_one_still_fails(tmp_path, monkeypatch, stop_request):
    if stop_request:
        _sigterm_when_the_worker_exit_is_observed(monkeypatch)
    result = _run_script(tmp_path, "raise SystemExit(1)\n")
    assert result["status"] == "failed"
    assert result["reason"] == "execution process exited with status 1"
    assert result["exit_code"] == 1


def test_sigterm_during_report_serialization_reports_the_run_as_cancelled(tmp_path, monkeypatch):
    import signal

    from aisim.config.common import ResourceConfig

    dump = ResourceConfig.model_dump
    raised = []

    def dump_then_sigterm(self, *args, **kwargs):
        # The poll loop and cleanup are done; the stop request lands while the report is built.
        if not raised:
            raised.append(True)
            signal.raise_signal(signal.SIGTERM)
            # The supervisor's handler took it; the previous one only gets it after run_process is done.
            assert received == [], "SIGTERM reached the previous handler instead of the supervisor"
        return dump(self, *args, **kwargs)

    received = []

    def previous(signum, frame):
        received.append(signum)

    monkeypatch.setattr(ResourceConfig, "model_dump", dump_then_sigterm)
    original = signal.signal(signal.SIGTERM, previous)
    try:
        result = _run_script(tmp_path, "pass")
        assert raised
        assert result["status"] == "cancelled"
        assert result["reason"] == "execution cancelled"
        assert result["exit_code"] == 0
        assert signal.getsignal(signal.SIGTERM) is previous
        assert received == [signal.SIGTERM]
    finally:
        signal.signal(signal.SIGTERM, original)


@pytest.mark.parametrize(
    "script,timeout,status",
    [("pass", 5, "cancelled"), ("import time\ntime.sleep(30)\n", 0.5, "timed_out")],
    ids=["completed", "timed-out"],
)
def test_sigterm_during_monitor_directory_cleanup_reaches_the_supervisor(
    tmp_path, monkeypatch, script, timeout, status
):
    import signal
    import tempfile

    cleanup = tempfile.TemporaryDirectory.cleanup
    raised = []

    def cleanup_then_sigterm(self):
        cleanup(self)
        # The worker exited and its exit was classified; the stop request lands while the monitor directory goes.
        if Path(self.name).name.startswith("aisim-monitor-") and not raised:
            raised.append(True)
            signal.raise_signal(signal.SIGTERM)
            assert received == [], "SIGTERM reached the previous handler during monitor directory cleanup"

    received = []

    def previous(signum, frame):
        received.append(signum)

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", cleanup_then_sigterm)
    original = signal.signal(signal.SIGTERM, previous)
    try:
        result = _run_script(tmp_path, script, timeout=timeout)
        assert raised
        # A completed run becomes cancelled; an already-selected timeout is kept.
        assert result["status"] == status
        assert signal.getsignal(signal.SIGTERM) is previous
        # Delivered once, after the owned tree is closed and the handler is back.
        assert received == [signal.SIGTERM]
    finally:
        signal.signal(signal.SIGTERM, original)


def _supervisor_sigterm_worker(tmp_path, signal_name="SIGTERM"):
    """A stub execution process that sends ``signal_name`` to its supervisor and waits to be stopped."""
    owned = tmp_path / "worker.pid"
    script = tmp_path / "sigterm_supervisor.py"
    script.write_text(f"""
import json, os, signal, time
from pathlib import Path
budget = json.loads(os.environ["_AISIM_SUPERVISED_BUDGET"])
Path({str(owned)!r}).write_text(str(os.getpid()))
Path(budget["ready_path"]).touch()
os.kill(budget["supervisor_pid"], signal.{signal_name})
time.sleep(30)
""")
    return script, owned


def _assert_stopped(owned):
    pid = int(owned.read_text())
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGHUP"])
def test_predict_cli_exits_130_and_records_cancellation_when_the_supervisor_gets_sigterm(
    tmp_path, monkeypatch, capsys, signal_name
):
    import signal

    from aisim import supervision

    script, owned = _supervisor_sigterm_worker(tmp_path, signal_name)
    run_process = supervision.run_process
    commands = []

    def run_stub_worker(command, **kwargs):
        commands.append(command)
        return run_process([sys.executable, str(script)], **kwargs)

    monkeypatch.setattr(supervision, "run_process", run_stub_worker)
    previous = signal.getsignal(getattr(signal, signal_name))
    assert supervision.main(_cli_arguments(tmp_path)) == 130
    assert [command[2] for command in commands] == ["aisim.resource_worker"]
    report = json.loads((tmp_path / "output/resource-runtime.json").read_text())
    assert report["status"] == "cancelled"
    assert report["reason"] == "execution cancelled"
    assert report["termination_complete"] is True
    assert "aisim: execution cancelled" in capsys.readouterr().err
    _assert_stopped(owned)
    assert signal.getsignal(getattr(signal, signal_name)) is previous
    _assert_output_directory_unlocked(tmp_path / "output")


def _assert_output_directory_unlocked(root):
    """Take the output-directory lock from this process; a descriptor the supervisor leaked would block it."""
    import fcntl

    descriptor = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(descriptor)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGHUP"])
def test_warmup_support_probe_exits_130_and_keeps_outputs_when_the_supervisor_gets_sigterm(
    tmp_path, monkeypatch, capsys, signal_name
):
    from aisim import cli_args, supervision

    raw = {
        "engine": {"model": "example/model", "hardware": "h200_sxm", "workers": {"aggregated": {}}},
        "traffic": {
            "source": {"type": "trace", "paths": ["corpus"], "format": "weka"},
            "load": {
                "type": "trace_timestamps",
                "agentic_lanes": 2,
                "agentic_snapshot": {"seed": 42},
                "agentic_warmup": True,
                "agentic_warmup_policy": "live_trajectory_v1",
                "agentic_profile": {},
            },
        },
    }
    monkeypatch.setattr(cli_args, "_load_mapping", lambda _: raw)
    monkeypatch.setattr(supervision, "_installed_names", lambda _: ["legacy"])
    script, owned = _supervisor_sigterm_worker(tmp_path, signal_name)
    run_process = supervision.run_process
    commands = []

    def run_stub_probe(command, **kwargs):
        commands.append(command)
        return run_process([sys.executable, str(script)], **kwargs)

    monkeypatch.setattr(supervision, "run_process", run_stub_probe)
    output = tmp_path / "output"
    output.mkdir()
    prior = output / "prediction.json"
    prior.write_text("previous valid results")
    code = supervision.main(
        ["predict", "--config", "unused.yaml", "--stack", "legacy", "--output-dir", str(output), "--overwrite"]
    )
    assert code == 130
    # Only the probe ran; the cancelled probe stops the command before cleanup and execution.
    assert len(commands) == 1 and "warmup-support" in commands[0]
    assert list(output.iterdir()) == [prior]
    assert prior.read_text() == "previous valid results"
    assert "aisim: execution cancelled" in capsys.readouterr().err
    _assert_stopped(owned)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGHUP"])
@pytest.mark.parametrize("partial_error_json", [False, True], ids=["no-error-json", "partial-error-json"])
def test_sdk_recommendation_raises_keyboard_interrupt_when_the_supervisor_gets_sigterm(
    tmp_path, monkeypatch, signal_name, partial_error_json
):
    import signal

    from aisim import supervision
    from aisim.config import CoreRecommendationConfig
    from aisim.recommend import run_recommendation
    from aisim.runner import EngineReplayRunnerFactory

    path = Path("tests/e2e/configs/unified_cli/recommend/engine/01-default-preset-throughput.yaml")
    raw = yaml.safe_load(path.read_text())
    raw["optimizer"].update(max_trials=1, parallelism=1)
    config = CoreRecommendationConfig.model_validate(raw)
    script, owned = _supervisor_sigterm_worker(tmp_path, signal_name)
    run_process = supervision.run_process
    commands = []

    def run_stub_worker(command, **kwargs):
        commands.append(command)
        if partial_error_json:
            # A worker stopped mid-write leaves truncated diagnostics; cancellation must win over parsing them.
            (Path(command[-1]) / "error.json").write_text('{"message": "interrupted while wri')
        return run_process([sys.executable, str(script)], **kwargs)

    monkeypatch.setattr(supervision, "run_process", run_stub_worker)
    previous = signal.getsignal(getattr(signal, signal_name))
    with pytest.raises(KeyboardInterrupt):
        run_recommendation(config, stack="engine", runner_factory=EngineReplayRunnerFactory(), show_progress=False)
    assert [command[2:4] for command in commands] == [["aisim.resource_worker", "recommend"]]
    _assert_stopped(owned)
    assert signal.getsignal(getattr(signal, signal_name)) is previous


def test_sdk_completes_real_recommendation_and_preserves_resource_evidence():
    from aisim.config import CoreRecommendationConfig
    from aisim.recommend import run_recommendation
    from aisim.runner import EngineReplayRunnerFactory

    path = Path("tests/e2e/configs/unified_cli/recommend/engine/01-default-preset-throughput.yaml")
    raw = yaml.safe_load(path.read_text())
    raw["optimizer"].update(max_trials=1, parallelism=1)
    result = run_recommendation(
        CoreRecommendationConfig.model_validate(raw),
        stack="engine",
        runner_factory=EngineReplayRunnerFactory(),
        show_progress=False,
    )
    assert result.counts.feasible == 1
    assert result.execution_resources["status"] == "completed"
    assert result.execution_resources["termination_complete"]
    assert result.execution_resources["peak_observed_rss_bytes"] > 0
    assert result.selected_candidates


def test_shrinking_host_headroom_stops_new_work(tmp_path, monkeypatch):
    import dataclasses

    import aisim.supervision as supervision

    original = supervision.discover_host
    calls = 0

    def pressure():
        nonlocal calls
        calls += 1
        host = original()
        return dataclasses.replace(host, available_memory_bytes=0) if calls >= 5 else host

    monkeypatch.setattr(supervision, "discover_host", pressure)
    policy = _policy().model_copy(update={"reserve_memory_gb": 0.01})
    report = _run_script(tmp_path, "import time; time.sleep(30)", policy=policy)
    assert report["status"] == "resource_limited"
    assert "reserved headroom" in report["reason"]
    assert report["termination_complete"]


def test_shutdown_deadline_stops_a_hung_finalizer(tmp_path):
    result = _run_script(
        tmp_path,
        """
import json, os, time
from pathlib import Path
budget = json.loads(os.environ["_AISIM_SUPERVISED_BUDGET"])
Path(budget["ready_path"]).write_text("shutdown")
time.sleep(30)
""",
        policy=_policy(shutdown_timeout_seconds=0.2),
    )
    assert result["status"] == "timed_out"
    assert result["reason"] == "execution shutdown timed out"
    assert result["termination_complete"]


def test_sdk_accepts_a_factory_defined_in_a_guarded_script(tmp_path):
    import subprocess

    script = tmp_path / "sdk.py"
    script.write_text("""
import json
from pathlib import Path
import yaml
from aisim.config import CoreRecommendationConfig
from aisim.recommend import run_recommendation
from aisim.runner import EngineReplayRunnerFactory

class ScriptFactory(EngineReplayRunnerFactory):
    pass

if __name__ == "__main__":
    path = Path("tests/e2e/configs/unified_cli/recommend/engine/01-default-preset-throughput.yaml")
    raw = yaml.safe_load(path.read_text())
    raw["optimizer"].update(max_trials=1, parallelism=1)
    result = run_recommendation(CoreRecommendationConfig.model_validate(raw), stack="engine",
                                runner_factory=ScriptFactory(), show_progress=False)
    print(json.dumps({"feasible": result.counts.feasible, "status": result.execution_resources["status"]}))
""")
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"feasible": 1, "status": "completed"}


def test_supervised_recommendation_joins_publisher_before_final_writer(tmp_path):
    import subprocess

    events = tmp_path / "lifecycle-events.txt"
    output = tmp_path / "output"
    script = tmp_path / "lifecycle.py"
    script.write_text("""
import sys
import threading
from pathlib import Path

import yaml

from aisim.config import CoreRecommendationConfig
from aisim.output_adapter import (
    OUTPUT_ADAPTER_API_VERSION,
    RecommendationOutputCallbacks,
    write_output_adapters,
)
from aisim.runner import EngineReplayRunnerFactory
from aisim.supervision import supervised_recommendation


class LifecycleProbeAdapter:
    name = "lifecycle-probe"
    api_version = OUTPUT_ADAPTER_API_VERSION

    @staticmethod
    def append(path, event):
        with Path(path).open("a", encoding="utf-8") as target:
            target.write(event + "\\n")

    def subscribe(self, config):
        events = config["events"]
        stop = threading.Event()
        publisher = threading.Thread(target=stop.wait, args=(10,), daemon=False)
        publisher.start()
        self.append(events, "publisher_started")

        def finish(event):
            self.append(events, event)
            stop.set()
            publisher.join(timeout=2)
            if publisher.is_alive():
                raise RuntimeError("publisher did not stop")
            self.append(events, "publisher_joined")

        return RecommendationOutputCallbacks(
            on_complete=lambda: finish("complete"),
            on_failure=lambda error: finish("failure"),
        )

    def write(self, config, *, result, output_dir):
        del result
        events = Path(config["events"])
        if events.read_text(encoding="utf-8").splitlines()[-1] != "publisher_joined":
            raise RuntimeError("final writer ran before publisher shutdown")
        self.append(events, "final_write")
        artifact = Path("lifecycle-probe.txt")
        (output_dir / artifact).write_text("complete\\n", encoding="utf-8")
        return [artifact]


if __name__ == "__main__":
    events = Path(sys.argv[1])
    output = Path(sys.argv[2])
    output.mkdir()
    path = Path("tests/e2e/configs/unified_cli/recommend/engine/01-default-preset-throughput.yaml")
    raw = yaml.safe_load(path.read_text())
    raw["optimizer"].update(max_trials=1, parallelism=1)
    config = CoreRecommendationConfig.model_validate(raw)
    output_configs = {"lifecycle-probe": {"events": str(events)}}
    result = supervised_recommendation(
        config,
        {
            "stack": "engine",
            "runner_factory": EngineReplayRunnerFactory(),
            "output_configs": output_configs,
            "output_adapters": {"lifecycle-probe": LifecycleProbeAdapter()},
            "show_progress": False,
        },
    )
    write_output_adapters(
        {"lifecycle-probe": LifecycleProbeAdapter()},
        output_configs,
        result=result,
        output_dir=output,
    )
""")

    result = subprocess.run(
        [sys.executable, str(script), str(events), str(output)],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert events.read_text(encoding="utf-8").splitlines() == [
        "publisher_started",
        "complete",
        "publisher_joined",
        "final_write",
    ]


def test_supervisor_argument_and_output_setup_do_not_import_runtime():
    import subprocess

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import aisim.supervision, aisim.cli_args, aisim.output
aisim.cli_args.build_parser()
aisim.cli_args._extract_output_configs({'artifact': {}}, ['artifact'], stack='engine')

runtime = ('aisim._runtime', 'aisim.sweeper', 'numpy', 'pandas')
assert not any(name == root or name.startswith(root + '.') for name in sys.modules for root in runtime)
# Profile validation needs only lightweight metadata before resource admission. The perf model
# loader is the standard library only; the config rules take the estimator key names from it.
allowed_core = {'aisim_core', 'aisim_core.ais_perf_model', 'aisim_core.fpm_profile',
                'aisim_core.quantization'}
loaded_core = {name for name in sys.modules if name == 'aisim_core' or name.startswith('aisim_core.')}
assert loaded_core <= allowed_core, loaded_core - allowed_core
""",
        ],
        check=True,
        timeout=15,
    )


_TINY_MODEL = Path(__file__).parent / "e2e/configs/unified_cli/fixtures/tiny-model"


def _small_cli_config(tmp_path, command):
    raw = {
        "engine": {
            "mode": "aggregated",
            "model": str(_TINY_MODEL),
            "hardware": "h200_sxm",
            "context_length": 1024,
            "workers": {
                "aggregated": {
                    "kv_cache": {"capacity": {"type": "fixed", "blocks": 128}},
                    "timing": {"type": "fixed", "prefill_ms": 1, "decode_ms": 1},
                }
            },
        },
        "traffic": {
            "source": {"type": "synthetic", "input_tokens": 8, "output_tokens": 2},
            "load": {"type": "concurrency", "concurrency": 2},
            "stop": {"requests": 4},
        },
    }
    if command == "recommend":
        raw["optimization"] = {"target": "throughput", "constraints": {"max_candidate_gpus": 1}}
        raw["optimizer"] = {"algorithm": "random", "max_trials": 1, "parallelism": 1, "seed": 1}
    config = tmp_path / f"{command}.yaml"
    config.write_text(yaml.safe_dump(raw))
    return config


def _output_bytes(output):
    return {str(path.relative_to(output)): path.read_bytes() for path in output.rglob("*") if path.is_file()}


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize(
    "extra,error",
    [
        (["--set", "foo.bar=1"], "unknown top-level section 'foo'"),
        (["--set", "foo=1"], "unknown top-level section 'foo'"),
        (["--set", "trafic.stop.requests=2"], "unknown top-level section 'trafic' (did you mean 'traffic'?)"),
        (["--stack", "missing-stack"], "missing-stack"),
    ],
)
def test_invalid_rerun_with_overwrite_keeps_previous_results_byte_identical(tmp_path, command, extra, error):
    import subprocess

    config = _small_cli_config(tmp_path, command)
    output = tmp_path / "output"
    base = [sys.executable, "-m", "aisim", command, "--config", str(config), "--output-dir", str(output)]
    first = subprocess.run([*base, "--format", "json"], capture_output=True, text=True, timeout=60)
    assert first.returncode == 0, first.stderr
    (output / "notes.txt").write_text("unrelated file")
    before = _output_bytes(output)
    expected = "prediction.json" if command == "predict" else "recommendations/0001.yaml"
    assert expected in before
    assert "execution-events.jsonl" in before

    rerun = subprocess.run([*base, *extra, "--overwrite"], capture_output=True, text=True, timeout=60)
    assert rerun.returncode == 2, rerun.stderr
    assert _output_bytes(output) == before
    assert error in rerun.stderr


def test_invalid_predict_rerun_with_recommendation_section_keeps_previous_results(tmp_path):
    # _require_known_sections skips recommendation-only sections and leaves the
    # predict restriction to split_config_sections, which must still run before the clear.
    import subprocess

    config = _small_cli_config(tmp_path, "predict")
    output = tmp_path / "output"
    base = [sys.executable, "-m", "aisim", "predict", "--config", str(config), "--output-dir", str(output)]
    first = subprocess.run([*base, "--format", "json"], capture_output=True, text=True, timeout=60)
    assert first.returncode == 0, first.stderr
    before = _output_bytes(output)
    assert "prediction.json" in before

    raw = yaml.safe_load(config.read_text())
    raw["optimization"] = {"target": "throughput"}
    config.write_text(yaml.safe_dump(raw))

    rerun = subprocess.run([*base, "--overwrite"], capture_output=True, text=True, timeout=60)
    assert rerun.returncode == 2, rerun.stderr
    assert _output_bytes(output) == before
    assert "predict does not accept ['optimization']" in rerun.stderr


def test_unavailable_output_adapter_with_overwrite_keeps_previous_results(tmp_path):
    import subprocess

    config = tmp_path / "recommend.yaml"
    raw = yaml.safe_load(_small_cli_config(tmp_path, "recommend").read_text())
    raw["artifact"] = {"name": "example"}
    config.write_text(yaml.safe_dump(raw))
    output = tmp_path / "output"
    (output / "recommendations").mkdir(parents=True)
    original = {
        "recommendation.json": b"old result",
        "recommendation.csv": b"old candidates",
        "execution-events.jsonl": b"old events\n",
        "recommendations/0001.yaml": b"old config",
    }
    for filename, contents in original.items():
        (output / filename).write_bytes(contents)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "aisim",
            "recommend",
            "--config",
            str(config),
            "--output",
            "artifact",
            "--output-dir",
            str(output),
            "--overwrite",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 2, result.stderr
    assert "output adapter 'artifact' is unavailable" in result.stderr
    assert _output_bytes(output) == original


def test_supervisor_entry_point_groups_match_their_resolvers():
    from aisim import supervision
    from aisim.output_adapter import OUTPUT_ADAPTER_ENTRY_POINT_GROUP
    from aisim.stack import RUNNER_FACTORY_ENTRY_POINT_GROUP, resolve_runner_factory

    assert supervision._STACK_GROUP == RUNNER_FACTORY_ENTRY_POINT_GROUP
    assert supervision._OUTPUT_ADAPTER_GROUP == OUTPUT_ADAPTER_ENTRY_POINT_GROUP
    for stack in supervision._BUILTIN_STACKS:
        resolve_runner_factory(stack, entry_points=[])
