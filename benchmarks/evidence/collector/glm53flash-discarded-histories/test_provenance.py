# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
from replay import assemble, check_provenance


def test_source_report_cannot_replace_the_wheel_run(tmp_path):
    manifest = json.loads(Path(__file__).with_name("comparison.json").read_bytes())
    reports = []
    for label in ("base", "source"):
        path = tmp_path / f"{label}.json"
        path.write_text(
            json.dumps(
                {
                    "mode": "source",
                    "validator_sha256": manifest[f"{label}_validator_sha256"],
                    "database_sha256": manifest[f"{label}_database_sha256"],
                }
            )
        )
        reports.append(path)
    output = tmp_path / "comparison.json"
    with pytest.raises(ValueError, match="wheel comparison requires installed mode"):
        assemble(manifest, [*reports, reports[1]], output)
    assert not output.exists()


def test_portable_wheel_comparison_checks_the_implementation_and_assembly_checks_the_archive():
    manifest = json.loads(Path(__file__).with_name("comparison.json").read_bytes())
    run = {
        "mode": "installed",
        "validator_sha256": manifest["source_validator_sha256"],
        "database_sha256": manifest["source_database_sha256"],
    }
    check_provenance(manifest, "wheel", run)
    with pytest.raises(ValueError, match="matching --wheel-file"):
        check_provenance(manifest, "wheel", run, assemble=True)
    with pytest.raises(ValueError, match="validator differs"):
        check_provenance(manifest, "wheel", {**run, "validator_sha256": manifest["base_validator_sha256"]})
