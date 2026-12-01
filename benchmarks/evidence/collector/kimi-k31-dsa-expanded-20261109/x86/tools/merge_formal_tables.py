# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact union of disjoint canonical TP tables; preserve source collection events."""

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from collector.provenance import append_collection_event, render_collection_meta, validate_collection_meta_for_update

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from consumer_keys import require, validate_union

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--receipt", type=Path, required=True)
parser.add_argument("sources", type=Path, nargs="+")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
metas = [yaml.safe_load((p / "collection_meta.yaml").read_text()) for p in args.sources]
require(
    all(m["runtime"] == metas[0]["runtime"] for m in metas),
    'validation failed: all(m["runtime"] == metas[0]["runtime"] for m in metas)',
)
names = sorted(set.union(*(set(m["tables"]) for m in metas)))
for m in metas:
    validate_collection_meta_for_update(m, tables_to_update=set(m["tables"]))
output_tables = {}
counts = {}
for name in names:
    indexes = [i for i, m in enumerate(metas) if name in m["tables"]]
    parts = [pq.read_table(args.sources[i] / f"{name}.parquet") for i in indexes]
    require(
        all(t.schema == parts[0].schema for t in parts),
        "validation failed: all(t.schema == parts[0].schema for t in parts)",
    )
    validate_union(parts, name)
    combined = pa.concat_tables(parts)
    target = args.output / f"{name}.parquet"
    pq.write_table(combined, target, compression="zstd")
    canonical = lambda rows: Counter(json.dumps(row, sort_keys=True) for row in rows)
    require(
        canonical(pq.read_table(target).to_pylist()) == canonical([r for p in parts for r in p.to_pylist()]),
        "written table changed the source row multiset",
    )
    table = copy.deepcopy(metas[indexes[0]]["tables"][name])
    count = parts[0].num_rows
    for index in indexes[1:]:
        source = metas[index]["tables"][name]
        for event in source.get("collections", [source]):
            count += event["rows"]
            table = append_collection_event(table, event, table=name, merged_rows=count)
    require(count == combined.num_rows, (name, count, combined.num_rows))
    output_tables[name] = table
    counts[name] = combined.num_rows
(args.output / "collection_meta.yaml").write_bytes(render_collection_meta(metas[0]["runtime"], output_tables))


def files(p):
    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(p.iterdir())
        if f.name == "collection_meta.yaml" or f.suffix == ".parquet"
    }


receipt = {
    "schema": "disjoint-canonical-tp-union-v1",
    "sources": [{"path": str(p.resolve()), "files": files(p)} for p in args.sources],
    "output": str(args.output.resolve()),
    "output_files": files(args.output),
    "counts": counts,
    "validation": {
        "all_column_rows_preserved": True,
        "source_collection_events_preserved": True,
        "disjoint_measurement_keys": True,
    },
    "consumer_keys_sha256": hashlib.sha256(
        (Path(__file__).resolve().parents[2] / "consumer_keys.py").read_bytes()
    ).hexdigest(),
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps({"counts": counts, "output": str(args.output)}))
