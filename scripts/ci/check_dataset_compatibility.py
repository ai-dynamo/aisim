# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare two hydrated AISim datasets without executing anything from either tree.

This is the ordinary contribution lane, not the release process. Compare against
published contracts, not the potentially newer schema generator in this checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from aisim_core.data import (
    Artifact,
    CategoryIndex,
    DatasetIndex,
    Manifest,
    _plain_file,
    _verified_bytes,
    catalog,
    configuration_id,
)
from aisim_core.data.fpm_layout import storage_path
from aisim_core.data.hygiene import bounded_json_bytes, json_sidecar_value, yaml_sidecar_value
from aisim_core.data.names_check import _identity_findings

DATASET = "catalog/dataset.json"
SCHEMA_KEYS = (b"aisim.schema", b"aisim.schema_minor", b"schema_id", b"schema_version")


@dataclass
class Snapshot:
    files: dict[str, str] = field(default_factory=dict)
    configurations: set[tuple[str, str]] = field(default_factory=set)
    references: set[str] = field(default_factory=set)
    coverage_drift: dict[str, tuple[str | None, str | None]] = field(default_factory=dict)
    # Family, role, declared schema and physical layout. A category can contain
    # many valid layouts (e.g. GEMM vs attention under aisim-op-latency/v1).
    contracts: dict[str, tuple] = field(default_factory=dict)


def _inventory(root: Path) -> dict[str, str]:
    files = {}

    def fail(error: OSError) -> None:
        raise error

    for top in ("catalog", "data"):
        directory = root / top
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"expected dataset directory: {directory}")
        for parent, dirs, names in os.walk(directory, onerror=fail):
            for name in dirs + names:
                path = Path(parent, name)
                if path.is_symlink():
                    raise ValueError(f"symlink: {path}")
            for name in names:
                path = Path(parent, name)
                if not path.is_file():
                    raise ValueError(f"not a regular file: {path}")
                with path.open("rb") as stream:
                    if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
                        raise ValueError(f"unhydrated Git LFS object: {path}")
                    stream.seek(0)
                    files[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def _layout(path: Path, rows: int | None = None) -> tuple:
    with pq.ParquetFile(path) as table:
        if rows is not None and table.metadata.num_rows != rows:
            raise ValueError(f"row count mismatch: {path}")
        schema = table.schema_arrow
        metadata = schema.metadata or {}
        # Keep field metadata, nullability, order and nested fields. Do not bind
        # source-dependent file metadata (e.g. a digest of the input rows).
        return schema.remove_metadata().serialize().to_pybytes(), tuple(metadata.get(k) for k in SCHEMA_KEYS)


def check_coverage(root: Path, snapshot: Snapshot) -> None:
    """Record both sides of a mismatch so a stale shard cannot hide a second regression."""
    with tempfile.TemporaryDirectory() as temp:
        fresh = Path(temp)
        catalog._write(fresh, catalog.build_catalog(root, write=False), catalog.known_system_specs())
        expected = {file.relative_to(fresh).as_posix() for file in catalog.catalog_files(fresh)}
        actual = {file.relative_to(root).as_posix() for file in catalog.catalog_files(root)}
        for path in sorted(expected | actual):
            if path in expected and path in actual:
                rebuilt = pq.ParquetFile(fresh / path).read()
                if rebuilt.equals(pq.ParquetFile(root / path).read(), check_metadata=True):
                    continue
            digest = hashlib.sha256((fresh / path).read_bytes()).hexdigest() if path in expected else None
            snapshot.coverage_drift[path] = (snapshot.files.get(path), digest)


def _check_changed_payload(path: Path) -> None:
    """Verify readability independently of the producer's declared size, digest and footer."""
    try:
        if path.suffix == ".json":
            json_sidecar_value(bounded_json_bytes(path))
        elif path.suffix == ".yaml":
            yaml_sidecar_value(bounded_json_bytes(path))
        elif path.suffix == ".parquet":
            with pq.ParquetFile(path, page_checksum_verification=True) as table:
                rows = 0
                for batch in table.iter_batches(batch_size=4096, use_threads=False):
                    batch.validate(full=True)
                    rows += batch.num_rows
                if rows != table.metadata.num_rows:
                    raise ValueError("decoded row count differs from footer")
    except (OSError, ValueError, RecursionError, OverflowError, pa.ArrowException) as exc:
        raise ValueError(f"invalid changed payload: {path}: {exc}") from exc


def inspect_tree(root: Path, *, baseline: Snapshot | None = None) -> Snapshot:
    snapshot = Snapshot(files=_inventory(root))
    if baseline is not None:
        for path, digest in snapshot.files.items():
            if baseline.files.get(path) != digest:
                _check_changed_payload(root / path)
    index = DatasetIndex.model_validate_json(_plain_file(root, DATASET).read_bytes())
    if index.dataset_id != "ai-dynamo/aisim-data" or not index.categories:
        raise ValueError("expected a nonempty ai-dynamo/aisim-data catalog")
    roots = {name: ref.root for name, ref in index.categories.items()}
    snapshot.references.add(DATASET)

    def record(artifact: Artifact, category: str, family: str | None = None) -> None:
        path = storage_path(artifact.path, roots)
        file = _plain_file(root, path)
        if snapshot.files.get(path) != artifact.sha256 or file.stat().st_size != artifact.bytes:
            raise ValueError(f"artifact integrity mismatch: {path}")
        contract = (category, family, artifact.role, artifact.format, artifact.artifact_schema)
        if artifact.format == "parquet":
            if artifact.rows is None or not path.endswith(".parquet"):
                raise ValueError(f"invalid Parquet declaration: {path}")
            contract += _layout(file, artifact.rows)
        else:
            with file.open("rb") as stream:
                if path.endswith(".parquet") or stream.read(4) == b"PAR1":
                    raise ValueError(f"undeclared Parquet table: {path}")
        if snapshot.contracts.setdefault(path, contract) != contract:
            raise ValueError(f"conflicting contracts: {path}")
        snapshot.references.add(path)

    for category, ref in index.categories.items():
        if ref.index.format != "json" or ref.index.artifact_schema != "aisim-category-index/v1":
            raise ValueError(f"invalid index declaration: {ref.index.path}")
        entries = CategoryIndex.model_validate_json(_verified_bytes(root, ref.index))
        if entries.category != category or ref.root != f"data/{category}" or not ref.index.path.startswith("catalog/"):
            raise ValueError(f"category mismatch: {category}")
        snapshot.references.add(ref.index.path)
        for support in entries.support:
            record(support, category)
        for entry in entries.entries:
            path = storage_path(entry.manifest.path, roots)
            if (
                not path.startswith(ref.root + "/")
                or entry.manifest.format != "json"
                or entry.manifest.artifact_schema != "aisim-artifact-manifest/v1"
            ):
                raise ValueError(f"invalid manifest declaration: {path}")
            manifest = Manifest.model_validate_json(_verified_bytes(root, entry.manifest))
            expected = configuration_id(category, manifest.purpose, manifest.identity)
            key = (category, expected)
            if (
                key in snapshot.configurations
                or manifest.category != category
                or entry.identity != manifest.identity
                or entry.purpose != manifest.purpose
                or not (entry.configuration_id == manifest.configuration_id == expected)
            ):
                raise ValueError(f"duplicate or mismatched configuration: {path}")
            if findings := _identity_findings(manifest):
                raise ValueError(f"{path}: {findings[0]}")
            snapshot.configurations.add(key)
            snapshot.references.add(path)
            for artifact in manifest.artifacts:
                record(artifact, category, manifest.identity.operation_family)

    # Only discovery tables checked by the catalog rebuild can omit an envelope.
    for file in catalog.catalog_files(root):
        path = file.relative_to(root).as_posix()
        if path not in snapshot.contracts:
            snapshot.contracts[path] = ("catalog", str(file.parent.relative_to(root)), *_layout(file))
            snapshot.references.add(path)
    return snapshot


def compare(base: Snapshot, candidate: Snapshot) -> list[str]:
    errors = []
    for path, mismatch in candidate.coverage_drift.items():
        if base.coverage_drift.get(path) != mismatch:
            errors.append(f"stale or missing discovery table: {path}")
    for category, identity in sorted(base.configurations - candidate.configurations):
        errors.append(f"removed configuration: {category}/{identity}")
    for path in sorted(base.references - candidate.references):
        errors.append(f"removed reference: {path}")
    known = set(base.contracts.values())
    for path in sorted(base.files.keys() | candidate.files.keys()):
        if path.startswith("catalog/schemas/") and base.files.get(path) != candidate.files.get(path):
            errors.append(f"schema snapshot changed; requires separate release and legal review: {path}")
        elif path not in candidate.files:
            errors.append(f"removed file: {path}")
        elif path in base.files and path not in base.references and candidate.files[path] != base.files[path]:
            errors.append(f"changed previously unindexed file; review the original bytes first: {path}")
        elif path not in candidate.references and candidate.files[path] != base.files.get(path):
            errors.append(f"unindexed change: {path}")
        if path in base.contracts:
            if candidate.contracts.get(path) != base.contracts[path]:
                errors.append(f"changed artifact contract or columns: {path}")
        elif path in candidate.contracts and candidate.contracts[path] not in known:
            errors.append(f"new artifact contract or columns; requires release review: {path}")
    return errors


def comparison_report(base: Snapshot, candidate: Snapshot) -> dict:
    return {
        "base_configurations": len(base.configurations),
        "candidate_configurations": len(candidate.configurations),
        "candidate_contracts": len(candidate.contracts),
        "base_coverage_drift": sorted(base.coverage_drift),
        "candidate_coverage_drift": sorted(candidate.coverage_drift),
        "errors": compare(base, candidate),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        base = inspect_tree(args.base)
        candidate = inspect_tree(args.candidate, baseline=base)
        check_coverage(args.base, base)
        check_coverage(args.candidate, candidate)
        result = comparison_report(base, candidate)
    except (OSError, ValueError) as exc:
        result = {"errors": [str(exc)]}
    print(json.dumps(result, indent=2))
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
