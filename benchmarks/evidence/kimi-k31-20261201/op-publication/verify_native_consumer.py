# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recheck native K31 exports against pinned dataset row hashes and the real consumer.

Only small JSON/YAML metadata is downloaded. Parquet inputs are reconstructed
from archived Git exports, checked against the pin's Arrow content hashes, and
explicitly distinguished from the published Parquet file bytes in the receipt.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from aisim import _runtime
from aisim_core.data.op_schema import OP_TABLE_SCHEMA_ID, table_content_sha256
from aisim_core.data.parquet import write_parquet
from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
from aisim_core.sdk import common
from aisim_core.sdk.engine import EngineHandle, _ops_json
from aisim_core.sdk.operations.dsa import ContextDSAModule, GenerationDSAModule
from aisim_core.sdk.perf_database import get_database


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not os.environ.get("AIC_ALLOW_UNLISTED_VERSIONS"), "unlisted-runtime escape must be disabled")
    repo = Path(__file__).resolve().parents[4]
    campaign = repo / "benchmarks/evidence/collector/kimi-k31-dsa-expanded-20261109"
    pin = json.loads((repo / "python/aisim/src/aisim_core/data/op_latency_pin.json").read_text())
    candidate = json.loads((Path(__file__).parent / "candidate.json").read_text())
    require(pin["revision"] == candidate["revision"], "candidate is not the code's dataset pin")
    source_revision = "c8c2f448c83e1bcf67b4d84a8f24493de0d6771f"
    downloaded = 0
    verified_metadata = {}
    source_files = {}
    tables = []
    args.work_dir.mkdir(parents=True, exist_ok=False)

    def download(path, artifact=None):
        nonlocal downloaded
        require(path.endswith((".json", ".yaml")), "only metadata downloads are allowed")
        url = f"https://huggingface.co/datasets/{pin['repo_id']}/resolve/{pin['revision']}/{path}"
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read(2 * 1024**2)
        downloaded += len(data)
        require(downloaded < 2 * 1024**2, "metadata download budget exceeded")
        digest = hashlib.sha256(data).hexdigest()
        expected = artifact["sha256"] if artifact else candidate["sha256"][path]
        require(digest == expected, f"metadata hash mismatch: {path}")
        if artifact:
            require(len(data) == artifact["bytes"], f"metadata size mismatch: {path}")
        verified_metadata[path] = digest
        return data

    index = json.loads(download("catalog/op-latency.json"))
    source_root = args.work_dir.resolve() / "systems"
    source_root.mkdir()
    shutil.copy2(PACKAGED_SYSTEMS_DIR / "query_versions.yaml", source_root)
    systems = []
    for entry in index["entries"]:
        identity = entry["identity"]
        version = identity["framework_version"]
        if identity["framework"] != "sglang" or not version.startswith("0.0.0.dev1+"):
            continue
        system = identity["hardware"]
        require(system in {"b200_sxm", "b300_sxm", "gb200", "gb300", "h100_sxm", "h200_sxm"}, system)
        manifest = json.loads(download(entry["manifest"]["path"], entry["manifest"]))
        require(manifest["identity"] == identity, "manifest identity mismatch")
        if system == "gb200":
            sources = [campaign / "arm/gb200/union"]
        elif system == "gb300":
            sources = [campaign / "arm/gb300/tp1248/tables"]
        elif system == "b300_sxm":
            sources = [campaign / f"x86/original/{system}/{label}" for label in ("published-72", "tp8")]
        else:
            sources = [campaign / f"x86/original/{system}/tp{tp}" for tp in (1, 2, 4, 8)]
        leaf = source_root / "data" / system / "sparse_attention" / "sglang" / version
        leaf.mkdir(parents=True)
        for artifact in manifest["artifacts"]:
            name = artifact["artifact_id"]
            require(
                name
                in {"collection_meta.yaml", "dsa_context_module_perf.parquet", "dsa_generation_module_perf.parquet"},
                name,
            )
            if name == "collection_meta.yaml":
                (leaf / name).write_bytes(download(artifact["path"], artifact))
                continue
            inputs = []
            for source in sources:
                path = source / name
                relative = str(path.relative_to(repo))
                original = subprocess.check_output(["git", "show", f"{source_revision}:{relative}"], cwd=repo)
                source_files[relative] = hashlib.sha256(original).hexdigest()
                if path.exists():
                    require(sha(path) == source_files[relative], f"modified export: {path}")
                inputs.append(pq.read_table(pa.BufferReader(original)))
            table = pa.concat_tables(inputs)
            provenance = next(
                item for item in manifest["provenance"]["source_to_destination"] if item["artifact_id"] == name
            )
            content = table_content_sha256(table)
            require(content == provenance["source_content_sha256"], f"pinned row content differs: {system}/{name}")
            require(table.num_rows == artifact["rows"], f"pinned row count differs: {system}/{name}")
            write_parquet(table, leaf / name, OP_TABLE_SCHEMA_ID)
            tables.append(
                {
                    "path": artifact["path"],
                    "rows": table.num_rows,
                    "arrow_content_sha256": content,
                    "published_file_sha256": artifact["sha256"],
                    "consumed_file_sha256": sha(leaf / name),
                }
            )
        shutil.copy2(PACKAGED_SYSTEMS_DIR / f"{system}.yaml", source_root)
        db = get_database(
            system, "sglang", "current", systems_paths=str(source_root), database_mode="SILICON", strict_provenance=True
        )
        engine = EngineHandle.for_database(db, systems_path=str(source_root))
        count = 0
        for phase in ("context", "generation"):
            for row in pq.read_table(leaf / f"dsa_{phase}_module_perf.parquet").to_pylist():
                positional = ("k31", 1.0, row["num_heads"], common.KVCacheQuantMode.fp8)
                kwargs = {"architecture": row["architecture"], "attention_backend": "flashmla"}
                op = (
                    ContextDSAModule(
                        *positional, common.FMHAQuantMode.bfloat16, common.GEMMQuantMode.bfloat16, **kwargs
                    )
                    if phase == "context"
                    else GenerationDSAModule(*positional, common.GEMMQuantMode.bfloat16, **kwargs)
                )
                result = engine.evaluate_ops_json(
                    _ops_json([op]),
                    is_context=phase == "context",
                    batch_size=row["batch_size"],
                    s=row["isl"] if phase == "context" else row["isl"] + row["step"],
                    prefix=row["step"] if phase == "context" else 0,
                )[0]
                require(result[3] == "silicon" and result[1] == row["latency"], (system, row, result))
                count += 1
        systems.append(
            {
                "system": system,
                "rows": count,
                "slot": "current",
                "resolved_version": db.version,
                "mode": "SILICON",
                "strict_provenance": True,
                "unlisted_runtime_escape": False,
            }
        )
    require(len(systems) == 6 and sum(item["rows"] for item in systems) == 576, "incomplete native coverage")
    report = {
        "dataset_repository": pin["repo_id"],
        "dataset_revision": pin["revision"],
        "materialization": (
            "Retained Git exports, Arrow-row-hash matched to manifests at dataset_revision; pinned YAML sidecars. "
            "Published Parquet bytes were not downloaded or verified by this run."
        ),
        "export_repository": "https://github.com/ai-dynamo/aisim",
        "export_revision": source_revision,
        "source_root": str(source_root),
        "verifier_invocation": [sys.executable, *sys.argv],
        "verifier_sha256": sha(Path(__file__)),
        "native_sha256": sha(Path(_runtime.__file__)),
        "downloaded_metadata_bytes": downloaded,
        "verified_metadata": verified_metadata,
        "source_files": source_files,
        "tables": tables,
        "systems_config_files": {path.name: sha(path) for path in sorted(source_root.glob("*.yaml"))},
        "verified_rows": 576,
        "systems": systems,
        "scope": (
            "Exact native SILICON retrieval of row-equivalent pinned data; "
            "not a dataset download audit, new GPU collection, or serving accuracy claim."
        ),
        "replaces": (
            "New verification. The earlier receipt did not retain its source revision; "
            "no revision is retroactively attributed to that run."
        ),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({"dataset_revision": pin["revision"], "verified_rows": 576, "downloaded_metadata_bytes": downloaded})
    )


if __name__ == "__main__":
    main()
