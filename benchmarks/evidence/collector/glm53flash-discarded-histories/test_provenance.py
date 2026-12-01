# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from replay import archive_provenance, assemble, check_provenance, digest, native_source_digest


@pytest.fixture
def manifest():
    return {
        f"{role}_{name}_sha256": digest(f"{role}-{name}".encode())
        for role in ("base", "source")
        for name in ("validator", "database", "native_source")
    } | {"release_wheel_sha256": digest(b"release wheel")}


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
