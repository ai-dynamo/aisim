# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import py_compile
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest
import replay
import scheduler_prefill
from replay import archive_gpu_allocation, archive_provenance, assemble, check_provenance, digest, native_source_digest


@pytest.fixture
def manifest():
    return {
        f"{role}_{name}_sha256": digest(f"{role}-{name}".encode())
        for role in ("base", "source")
        for name in ("validator", "database", "native_source")
    } | {"release_wheel_sha256": digest(b"release wheel")}


def test_scheduler_snapshot_excludes_timestamp_valid_bytecode(tmp_path, monkeypatch):
    v1 = tmp_path / "vllm/v1"
    v1.mkdir(parents=True)
    request = v1 / "request.py"
    request.write_bytes(b"length = 64\n")
    stamp = request.stat().st_mtime_ns
    py_compile.compile(str(request), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    request.write_bytes(b"length = 96\n")
    os.utime(request, ns=(stamp, stamp))

    def imported_length(path):
        spec = spec_from_file_location("request", path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.length

    assert imported_length(request) == 64
    (v1 / "kv_cache_interface.py").touch()
    (v1 / "outputs.py").touch()
    pin = hashlib.sha256()
    for path in sorted(v1.glob("*.py")):
        pin.update(path.relative_to(tmp_path).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    monkeypatch.setattr(scheduler_prefill, "SCHEDULER_CACHE_SOURCES_SHA256", pin.hexdigest())
    pinned = scheduler_prefill.snapshot_scheduler_sources(tmp_path, tmp_path / "snapshot")
    request.write_bytes(b"length = 32\n")
    assert imported_length(pinned["vllm.v1.request"]) == 96


@pytest.mark.parametrize("installed", [False, True])
def test_replay_imports_writer_and_validator_from_source_with_stale_bytecode(tmp_path, monkeypatch, installed):
    package = tmp_path / ("site" if installed else "python/aisim")
    forward = package / "collector/fpm_forward"
    forward.mkdir(parents=True)
    (forward.parent / "__init__.py").touch()
    (forward / "__init__.py").touch()
    cache = str(tmp_path / "shared-cache")
    monkeypatch.setattr(sys, "pycache_prefix", cache)
    for name in ("database", "native_artifact"):
        source = forward / f"{name}.py"
        source.write_bytes(b"limit = 11\n")
        stamp = source.stat().st_mtime_ns
        py_compile.compile(str(source), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
        source.write_bytes(b"limit = 10\n")
        os.utime(source, ns=(stamp, stamp))

    env = {
        **os.environ,
        "PYTHONPYCACHEPREFIX": cache,
        "PYTHONPATH": os.pathsep.join(map(str, (package, Path(replay.__file__).parent))),
    }
    plain = "from collector.fpm_forward import database, native_artifact; print(database.limit, native_artifact.limit)"
    assert subprocess.check_output([sys.executable, "-B", "-c", plain], env=env, text=True).strip() == "11 11"
    observe = """
import replay
def observe(package, database, validator, **kwargs):
    print(database.limit, validator.limit)
    raise SystemExit(0)
replay.run_provenance = observe
replay.main()
"""
    args = [sys.executable, "-B", "-c", observe, "--checkout", str(tmp_path)]
    if installed:
        args.append("--installed")
    assert subprocess.check_output(args, env=env, text=True).strip() == "10 10"


def test_source_report_cannot_replace_the_wheel_run(tmp_path, manifest):
    reports = []
    for label in ("base", "source"):
        path = tmp_path / f"{label}.json"
        path.write_text(
            json.dumps(
                {
                    "mode": "source",
                    "validator_sha256": manifest[f"{label}_validator_sha256"],
                    "database_sha256": manifest[f"{label}_database_sha256"],
                    "native_source_sha256": manifest[f"{label}_native_source_sha256"],
                }
            )
        )
        reports.append(path)
    output = tmp_path / "comparison.json"
    with pytest.raises(ValueError, match="wheel comparison requires installed mode"):
        assemble(manifest, [*reports, reports[1]], output)
    assert not output.exists()


def test_recorded_source_validator_sha256_matches_checkout():
    comparison = Path(__file__).resolve().with_name("comparison.json")
    validator = comparison.parents[4] / "python/aisim/collector/fpm_forward/native_artifact.py"
    assert json.loads(comparison.read_bytes())["source_validator_sha256"] == digest(validator.read_bytes())


def test_portable_wheel_comparison_checks_the_implementation_and_assembly_checks_the_archive(manifest):
    run = {
        "mode": "installed",
        "validator_sha256": manifest["source_validator_sha256"],
        "database_sha256": manifest["source_database_sha256"],
        "native_source_sha256": manifest["source_native_source_sha256"],
    }
    check_provenance(manifest, "wheel", run)
    with pytest.raises(ValueError, match="matching --wheel-file"):
        check_provenance(manifest, "wheel", run, assemble=True)
    with pytest.raises(ValueError, match="validator differs"):
        check_provenance(manifest, "wheel", {**run, "validator_sha256": manifest["base_validator_sha256"]})
    with pytest.raises(ValueError, match="native_source differs"):
        check_provenance(manifest, "wheel", {**run, "native_source_sha256": manifest["base_native_source_sha256"]})


@pytest.mark.parametrize("role", ["base", "source", "wheel"])
@pytest.mark.parametrize("expected", ["accept", "reject"])
def test_assemble_checks_each_recorded_case_outcome(tmp_path, manifest, role, expected):
    row = {"row_sha256": digest(b"row"), "columns": 52, "latency_ms": 10.1}
    reject = {"reject": "incompatible history"}
    correct, opposite = (row, reject) if expected == "accept" else (reject, row)
    manifest.update(cases=[{"id": "control", "expected": expected}], archives=[])
    files = []
    for label in ("base", "source", "wheel"):
        revision = "base" if label == "base" else "source"
        path = tmp_path / f"{label}.json"
        report = {
            "mode": "installed" if label == "wheel" else "source",
            **{
                key: manifest[f"{revision}_{key}"]
                for key in ("validator_sha256", "database_sha256", "native_source_sha256")
            },
            "wheel_sha256": manifest["release_wheel_sha256"],
            "cases": {"control": opposite if label == role else correct},
            "archives": {},
        }
        path.write_text(json.dumps(report))
        files.append(path)
    output = tmp_path / "comparison.json"
    if role == "base":
        assemble(manifest, files, output)
        generated = json.loads(output.read_bytes())
        assert generated["outcomes"][generated["cases"][0]["base"]] == opposite
    else:
        with pytest.raises(ValueError, match=f"{role} case control expected {expected}"):
            assemble(manifest, files, output)
        assert not output.exists()


@pytest.mark.parametrize("installed", [False, True])
def test_replay_without_compare_refuses_an_unexpected_publication(tmp_path, monkeypatch, installed):
    reference = json.loads(Path(__file__).with_name("comparison.json").read_bytes())
    case = next(c for c in reference["cases"] if c["expected"] == "reject")
    scene = case["scenario"]
    (tmp_path / "comparison.json").write_text(
        json.dumps({"cases": [case], "scenarios": {scene: reference["scenarios"][scene]}})
    )
    output = tmp_path / "report.json"
    args = ["replay", "--checkout", str(Path(__file__).resolve().parents[4]), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", args + (["--installed"] if installed else []))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(replay, "__file__", str(tmp_path / "replay.py"))
    monkeypatch.setattr(replay, "run_provenance", lambda *args, **kwargs: {})
    monkeypatch.setattr(replay, "publish", lambda *args: reference["outcomes"][case["base"]])
    role = "wheel" if installed else "source"
    with pytest.raises(ValueError, match=f"{role} case {case['id']} expected reject"):
        replay.main()
    assert not output.exists()


def test_archive_gpu_count_uses_the_cells_slurm_allocation(tmp_path):
    run = tmp_path / "run"
    cell = run / "cell"
    cell.mkdir(parents=True)
    assert archive_gpu_allocation(cell, run)["gpu_count"] is None
    (cell / "slurm-cpu-allocation.json").write_text('{"job_id":"123"}')
    snapshot = tmp_path / "logs/run-smoke-123/allocation.txt"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("JobId=123 ReqTRES=gres/gpu=4 AllocTRES=node=1,gres/gpu=8 RunTime=00:00:15")
    result = archive_gpu_allocation(cell, run)
    assert result["gpu_count"] == 8 and result["slurm_allocation_sha256"] == digest(snapshot.read_bytes())
    assert result["gpu_wall_seconds"] is None and result["gpu_seconds"] is None
    snapshot.write_text("JobId=123 ReqTRES=gres/gpu=4")
    assert archive_gpu_allocation(cell, run)["gpu_count"] is None
    snapshot.write_text("JobId=124 AllocTRES=gres/gpu=8")
    with pytest.raises(ValueError, match="job ID"):
        archive_gpu_allocation(cell, run)


@pytest.mark.parametrize("change", ["modify", "add", "remove", "add_linked_directory", "unreadable_linked_directory"])
def test_source_native_inventory_matches_all_build_inputs(tmp_path, monkeypatch, change):
    built = {}
    for name in (
        "Cargo.toml",
        "Cargo.lock",
        "crates/core/Cargo.toml",
        "crates/core/build.rs",
        "crates/core/src/lib.rs",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        built[name] = digest(name.encode())
    runtime = SimpleNamespace(_build_source_files_json=lambda: json.dumps(built))
    assert native_source_digest(runtime, tmp_path) == digest(json.dumps(built, sort_keys=True).encode())

    library = tmp_path / "crates/core/src/lib.rs"
    error = pytest.raises(ValueError, match="built from different sources")
    if change == "modify":
        library.write_text("different source")
    elif change == "add":
        library.with_name("new.rs").touch()
    elif change == "remove":
        library.unlink()
    else:
        external = tmp_path / "more"
        external.mkdir()
        (external / "new.rs").touch()
        link = library.with_name("more")
        try:
            link.symlink_to(external, target_is_directory=True)
        except OSError:
            pytest.skip("creating directory symlinks is unavailable")
        if change == "unreadable_linked_directory":
            scandir = os.scandir

            def deny_link(path):
                if os.fspath(path) == str(link):
                    raise PermissionError("cannot scan linked directory")
                return scandir(path)

            monkeypatch.setattr(os, "scandir", deny_link)
            error = pytest.raises(PermissionError, match="cannot scan linked directory")
    with error:
        native_source_digest(runtime, tmp_path)


@pytest.mark.parametrize("role", ["base", "source", "wheel", "reference"])
@pytest.mark.parametrize("change", ["missing", "extra", "duplicate", "phase", "time", "boolean_id"])
def test_assemble_requires_each_archived_median_once_in_every_role(tmp_path, manifest, role, change):
    original = json.loads(Path(__file__).with_name("comparison.json").read_bytes())
    archive = original["archives"][0]
    rank = archive["rank_sha256"]
    manifest.update(cases=[], archives=[archive])
    files = []
    for label in ("base", "source", "wheel"):
        version = "base" if label == "base" else "source"
        points = [
            {"benchmark_id": p["benchmark_id"], "phase": p["phase"], "seconds": p[label + "_seconds"]}
            for p in reversed(archive["points"])
        ]
        report = {
            "mode": "installed" if label == "wheel" else "source",
            **{
                f"{name}_sha256": manifest[f"{version}_{name}_sha256"]
                for name in ("database", "validator", "native_source")
            },
            "wheel_sha256": manifest["release_wheel_sha256"],
            "cases": {},
            "archives": {rank: {**archive, "aggregate_cell": {"rows": 0}, "points": points}},
        }
        path = tmp_path / (label + ".json")
        path.write_text(json.dumps(report))
        files.append(path)
    if role == "reference":
        points = archive["points"]
        seconds_key = "base_seconds"
    else:
        path = tmp_path / (role + ".json")
        report = json.loads(path.read_bytes())
        points = report["archives"][rank]["points"]
        seconds_key = "seconds"
    if change == "missing":
        points.pop()
    elif change == "extra":
        points.append(dict(points[0], benchmark_id=123))
    elif change == "duplicate":
        points.append(dict(points[0], **{seconds_key: 123.456}))
    elif change == "phase":
        points[0]["phase"] = "decode" if points[0]["phase"] == "prefill" else "prefill"
    elif change == "time":
        points[0][seconds_key] = 123.456
    else:
        points[0]["benchmark_id"] = bool(points[0]["benchmark_id"])
    if role != "reference":
        path.write_text(json.dumps(report))
    output = tmp_path / "comparison.json"
    with pytest.raises(ValueError, match="benchmark IDs, phases or medians"):
        assemble(manifest, files, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("file", "field"),
    [
        ("glm53flash_prefix_scheduler.py", "overlay_sha256"),
        ("runtime-source-sha256.json", "runtime_source_manifest_sha256"),
    ],
)
@pytest.mark.parametrize("missing", [False, True])
def test_archive_requires_both_staged_producer_files(tmp_path, file, field, missing):
    cell = tmp_path / "cells" / "test"
    rank = cell / "raw/node0000/benchmark.json"
    stage = cell / "slurm-runtime"
    stage.mkdir(parents=True)
    for name in ("glm53flash_prefix_scheduler.py", "runtime-source-sha256.json"):
        (stage / name).write_text(name)
    producer = {
        "overlay_sha256": digest(b"glm53flash_prefix_scheduler.py"),
        "runtime_source_manifest_sha256": digest(b"runtime-source-sha256.json"),
    }
    if missing:
        (stage / file).unlink()
        with pytest.raises(FileNotFoundError, match=file):
            archive_provenance(rank, {}, producer)
    else:
        producer[field] = digest(b"different")
        with pytest.raises(ValueError, match="staged GLM producer differs"):
            archive_provenance(rank, {}, producer)
