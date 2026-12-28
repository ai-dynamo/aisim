# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the ordinary contribution lane with fully re-pinned synthetic catalogs."""

import hashlib
import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aisim_core.data import Identity, configuration_id
from scripts.ci import check_dataset_compatibility as gate

SCHEMA = "catalog/schemas/ops.v1.json"
STAMPS = {b"aisim.schema": b"aisim-op-latency/v1"}
FIELDS = [pa.field("size", pa.int64()), pa.field("latency_us", pa.float64())]


def build(root, *hardware, fields=None, stamps=None, value=1, defect=None, damage_page=False):
    """Pin every reference after the mutation, including incorrect declarations."""
    (root / "catalog/schemas").mkdir(parents=True)
    (root / SCHEMA).write_text('{"version": 1}')

    def write(path, role, schema, doc):
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(doc, pa.Table):
            pq.write_table(doc, file)
            if damage_page:
                # Damage the first page header before pinning every digest. Keep the footer intact.
                with file.open("r+b") as stream:
                    stream.seek(4)
                    stream.write(bytes(8))
            fmt, rows = "parquet", doc.num_rows
        else:
            file.write_text(json.dumps(doc))
            fmt, rows = "json", None
        data = file.read_bytes()
        return dict(
            path=path,
            artifact_id=role,
            role=role,
            schema=schema,
            format=fmt,
            rows=rows,
            sha256=hashlib.sha256(data).hexdigest(),
            bytes=len(data),
        )

    entries = []
    for hw in hardware or ("h200_sxm",):
        identity = Identity(
            hardware=hw,
            framework="vllm",
            framework_version="0.1",
            operation_family="gemm",
            model=None,
            effective_settings={},
            unresolved_identity=None,
        )
        category, purpose = "op-latency", "operation-tables"
        entry = dict(
            configuration_id=configuration_id(category, purpose, identity),
            purpose=purpose,
            identity=identity.model_dump(),
        )
        prefix = f"data/op-latency/{hw}"
        schema = pa.schema(fields or FIELDS, metadata=stamps or STAMPS)
        table = pa.Table.from_pylist([dict.fromkeys(schema.names, value)], schema=schema)
        ref = write(f"{prefix}/ops.parquet", "operation-measurements", "aisim-op-latency/v1", table)
        ref.update(defect or {})
        manifest = dict(
            schema_version="aisim-artifact-manifest/v1",
            category=category,
            **entry,
            requested_settings=None,
            artifacts=[ref],
            provenance={},
            evidence_gaps=[],
        )
        entry["manifest"] = write(f"{prefix}/manifest.json", "manifest", manifest["schema_version"], manifest)
        entries.append(entry)
    index = dict(schema_version="aisim-category-index/v1", category="op-latency", entries=entries)
    ref = write("catalog/op-latency.json", "index", index["schema_version"], index)
    category_ref = dict(root="data/op-latency", index=ref, layout="category")
    (root / gate.DATASET).write_text(
        json.dumps(
            dict(
                schema_version="aisim-dataset-index/v1",
                dataset_id="ai-dynamo/aisim-data",
                categories={"op-latency": category_ref},
            )
        )
    )
    return root


def test_same_layout_new_gpu_and_updated_values(tmp_path):
    base = gate.inspect_tree(build(tmp_path / "base"))
    candidate = gate.inspect_tree(build(tmp_path / "candidate", "h200_sxm", "b200_sxm", value=3), baseline=base)
    assert not gate.compare(base, candidate)
    errors = gate.compare(candidate, base)
    for expected in ("removed configuration", "removed reference", "removed file"):
        assert any(expected in e for e in errors)


def test_reject_repinned_damaged_pages_with_valid_footer(tmp_path):
    base = gate.inspect_tree(build(tmp_path / "base"))
    root = build(tmp_path / "candidate", damage_page=True)
    assert not gate.compare(base, gate.inspect_tree(root))  # Metadata and pins alone match.
    with pytest.raises(ValueError, match="invalid changed payload: .*ops.parquet"):
        gate.inspect_tree(root, baseline=base)


def test_unsupported_decoder_returns_structured_failure(tmp_path, monkeypatch, capsys):
    base = build(tmp_path / "base")
    candidate = build(tmp_path / "candidate", value=3)
    read = pq.ParquetFile

    def unsupported(*args, **kwargs):
        if kwargs.get("page_checksum_verification"):
            raise pa.ArrowNotImplementedError("unsupported decoder")
        return read(*args, **kwargs)

    monkeypatch.setattr(pq, "ParquetFile", unsupported)
    monkeypatch.setattr(sys, "argv", ["compare", str(base), str(candidate)])
    assert gate.main() == 1
    assert "unsupported decoder" in json.loads(capsys.readouterr().out)["errors"][0]


@pytest.mark.parametrize(
    "name,content",
    [
        ("bad.json", b'{"n":1,"n":2}'),
        ("bad.json", b'{"latency":NaN}'),
        ("bad.json", b'{"latency":1e500}'),
        ("bad.json", b'"\xff"'),
        ("bad.yaml", b"a: 1\na: 2"),
        ("bad.yaml", b"n: .inf"),
        ("bad.yaml", b"a: &cycle [*cycle]"),
    ],
)
def test_strict_changed_sidecars(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(ValueError, match=f"invalid changed payload: .*{name}"):
        gate._check_changed_payload(path)


def test_inherited_oversize_is_not_an_exemption_for_new_content(tmp_path):
    root = build(tmp_path)
    path = root / "data/legacy.json"
    path.write_bytes(b"[]" + b" " * (4 * 1024 * 1024))
    base = gate.inspect_tree(root)
    assert not gate.compare(base, gate.inspect_tree(root, baseline=base))
    path.write_bytes(b"{}" + b" " * (4 * 1024 * 1024))
    with pytest.raises(ValueError, match="legacy.json: .*limit"):
        gate.inspect_tree(root, baseline=base)


@pytest.mark.parametrize(
    "change",
    [
        {"fields": [*FIELDS, pa.field("new", pa.int32())]},
        {"fields": FIELDS[:1]},
        {"fields": FIELDS[::-1]},
        {"fields": [FIELDS[0], pa.field("latency_us", pa.float32())]},
        {"fields": [FIELDS[0], FIELDS[1].with_nullable(False)]},
        {"fields": [FIELDS[0], FIELDS[1].with_metadata({"unit": "ms"})]},
        {"stamps": {**STAMPS, b"aisim.schema_minor": b"2"}},
        {"stamps": {b"aisim.schema": b"aisim-op-latency/v2"}},
        {"defect": {"schema": "aisim-op-latency/v2"}},
    ],
)
def test_layout_changes_block_existing_and_new_paths(tmp_path, change):
    base = gate.inspect_tree(build(tmp_path / "base"))
    candidate = gate.inspect_tree(build(tmp_path / "candidate", "h200_sxm", "b200_sxm", **change))
    errors = gate.compare(base, candidate)
    assert any("changed artifact contract" in e for e in errors)
    assert any("new artifact contract" in e for e in errors)


@pytest.mark.parametrize("change", ["add", "remove", "edit"])
def test_snapshot_freeze(tmp_path, change):
    root = build(tmp_path)
    base = gate.inspect_tree(root)
    path = root / SCHEMA
    if change == "remove":
        path.unlink()
    else:
        (path if change == "edit" else path.with_name("ops.v2.json")).write_text("{}")
    assert any("schema snapshot changed" in e for e in gate.compare(base, gate.inspect_tree(root)))


@pytest.mark.parametrize(
    "defect,reason",
    [
        ({"rows": 999}, "row count"),
        ({"bytes": 0}, "integrity"),
        ({"sha256": "0" * 64}, "integrity"),
        ({"format": "json"}, "undeclared Parquet"),
    ],
)
def test_reject_dishonest_declarations(tmp_path, defect, reason):
    with pytest.raises(ValueError, match=reason):
        gate.inspect_tree(build(tmp_path, defect=defect))


@pytest.mark.parametrize(
    "hardware,reason",
    [
        (("h200_sxm", "h200_sxm"), "duplicate"),
        (("H200",), "non-canonical hardware"),
    ],
)
def test_reject_invalid_identity(tmp_path, hardware, reason):
    with pytest.raises(ValueError, match=reason):
        gate.inspect_tree(build(tmp_path, *hardware))


def test_reject_unindexed_changes_pointers_and_symlinks(tmp_path):
    root = build(tmp_path)
    base = gate.inspect_tree(root)
    draft = root / "data/draft.json"
    draft.write_text("{}")
    assert gate.compare(base, gate.inspect_tree(root)) == ["unindexed change: data/draft.json"]
    draft.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="unhydrated"):
        gate.inspect_tree(root)
    draft.unlink()
    draft.symlink_to(root / SCHEMA)
    with pytest.raises(ValueError, match="symlink"):
        gate.inspect_tree(root)


def test_unowned_copy_of_generated_table_is_not_discovery(tmp_path, monkeypatch, capsys):
    base = build(tmp_path / "base")
    candidate = build(tmp_path / "candidate")
    for root in (base, candidate):
        gate.catalog.build_catalog(root)
    copy = candidate / "catalog/unowned.parquet"
    copy.write_bytes((candidate / "catalog/systems.parquet").read_bytes())
    monkeypatch.setattr(sys, "argv", ["compare", str(base), str(candidate)])
    assert gate.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["candidate_coverage_drift"]
    assert report["errors"] == ["unindexed change: catalog/unowned.parquet"]


def test_adopting_unindexed_data_does_not_authorize_rewriting_it(tmp_path):
    root = build(tmp_path / "base")
    candidate = build(tmp_path / "candidate", "h200_sxm", "b200_sxm")
    path = "data/op-latency/b200_sxm/ops.parquet"
    original = root / path
    original.parent.mkdir()
    original.write_bytes((candidate / path).read_bytes())
    base = gate.inspect_tree(root)
    assert path not in base.references
    assert not gate.compare(base, gate.inspect_tree(candidate, baseline=base))
    changed = build(tmp_path / "changed", "h200_sxm", "b200_sxm", value=2)
    errors = gate.compare(base, gate.inspect_tree(changed, baseline=base))
    assert errors == [f"changed previously unindexed file; review the original bytes first: {path}"]


def test_cli_checks_real_coverage_and_digest_chain(tmp_path, monkeypatch, capsys):
    base = build(tmp_path / "base")
    candidate = build(tmp_path / "candidate")
    for root in (base, candidate):
        gate.catalog.build_catalog(root)
    monkeypatch.setattr(sys, "argv", ["compare", str(base), str(candidate)])
    assert gate.main() == 0
    assert json.loads(capsys.readouterr().out)["candidate_coverage_drift"] == []
    table = candidate / "catalog/systems.parquet"
    pq.write_table(pq.read_table(table).slice(1), table)
    assert gate.main() == 1
    assert json.loads(capsys.readouterr().out)["candidate_coverage_drift"] == ["catalog/systems.parquet"]
    (candidate / "catalog/op-latency.json").write_text("{}")
    assert gate.main() == 1
    assert "integrity" in json.loads(capsys.readouterr().out)["errors"][0]
