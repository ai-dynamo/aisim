# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from types import SimpleNamespace

import pytest
from replay import assemble, check_provenance, digest, native_source_digest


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
