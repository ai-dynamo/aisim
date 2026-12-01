# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The portable K31 evidence validators must fail closed, including under python -O."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

pytestmark = pytest.mark.unit
CAMPAIGN = Path(__file__).resolve().parents[5] / "benchmarks/evidence/collector/kimi-k31-dsa-expanded-20261109"


def _keys():
    spec = importlib.util.spec_from_file_location("kimi_consumer_keys", CAMPAIGN / "consumer_keys.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_union_rejects_collisions_but_keeps_distinct_cache_layouts():
    table = pq.read_table(CAMPAIGN / "x86/original/b200_sxm/tp1/dsa_context_module_perf.parquet").slice(0, 1)
    with pytest.raises(ValueError, match="overlapping DSA consumer key"):
        _keys().validate_union([table, table], "dsa_context_module_perf")
    raw = table.to_pylist()
    raw[0]["kernel_source"] = raw[0]["kernel_source"].replace("_kv_flashmla_packed", "_kv_raw_fp8")
    _keys().validate_union([table, pa.Table.from_pylist(raw, schema=table.schema)], "dsa_context_module_perf")


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("architecture", ["arm", "x86"])
@pytest.mark.parametrize("corruption", [None, "collision", "runtime", "preservation"])
def test_portable_merge_validates_with_optimization(tmp_path, optimized, architecture, corruption):
    sources = []
    for tp in (1, 1 if corruption == "collision" else 2):
        target = tmp_path / f"source{len(sources)}"
        shutil.copytree(CAMPAIGN / f"x86/original/b200_sxm/tp{tp}", target)
        sources.append(target)
    if corruption == "runtime":
        path = sources[1] / "collection_meta.yaml"
        meta = yaml.safe_load(path.read_text())
        meta["runtime"]["version"] = "0.0.0.dev1+other"
        path.write_text(yaml.safe_dump(meta))
    script = CAMPAIGN / architecture / "tools/merge_formal_tables.py"
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import runpy, sys\nimport pyarrow.parquet as pq\n"
        "write = pq.write_table\n"
        "def corrupt(table, path, **kwargs):\n"
        "    write(table.slice(0, max(0, table.num_rows - 1)), path, **kwargs)\n"
        + ("pq.write_table = corrupt\n" if corruption == "preservation" else "")
        + "script = sys.argv.pop(1)\nrunpy.run_path(script, run_name='__main__')\n"
    )
    command = [
        sys.executable,
        *(["-O"] if optimized else []),
        str(driver),
        str(script),
        "--output",
        str(tmp_path / "out"),
        "--receipt",
        str(tmp_path / "receipt.json"),
        *map(str, sources),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if corruption:
        assert result.returncode != 0, result.stdout
        assert "ValueError" in result.stderr, result.stderr
        assert not (tmp_path / "receipt.json").exists()
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads((tmp_path / "receipt.json").read_text())["counts"]["dsa_context_module_perf"] == 26


def test_raw_failure_accounting_rejects_mixed_attempts(tmp_path):
    key = ("context", 96, 1, 128, 0)
    error = {
        "error_type": "FullNodeCaseFailure",
        "module": "sglang.kimi_k31_dsa_context_module",
        "task_params": str((128, 1, 96, "fp8", "bfloat16", "bfloat16", "moonshotai/Kimi-K3.1-Pro", 0)),
        "timestamp": "2026-11-09T01:00:00",
    }
    (tmp_path / "collection_summary_sglang.json").write_text(json.dumps({"errors": [error]}))
    failed, events = _keys().collect_failed_cases(tmp_path, {key}, set())
    assert failed == {key} and events == [error]
    with pytest.raises(ValueError, match="multiple attempts"):
        _keys().collect_failed_cases(tmp_path, {key}, {key})
    second = tmp_path / "retry"
    second.mkdir()
    (second / "collection_summary_sglang.json").write_text(json.dumps({"errors": [error]}))
    with pytest.raises(ValueError, match="multiple attempts"):
        _keys().collect_failed_cases(tmp_path, {key}, set())


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("mismatch", [False, True])
def test_native_lookup_verifier_checks_results_with_optimization(tmp_path, optimized, mismatch):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    source = tmp_path / "source/0.0.0.dev1+ge79de62d2.d20261104"
    source.mkdir(parents=True)
    for name in ("collection_meta.yaml", "dsa_context_module_perf.parquet", "dsa_generation_module_perf.parquet"):
        shutil.copy2(CAMPAIGN / "arm/gb300/tp1248/tables" / name, source / name)
    root = tmp_path / "systems"
    root.mkdir()
    for name in ("query_versions.yaml", "gb300.yaml"):
        shutil.copy2(PACKAGED_SYSTEMS_DIR / name, root / name)
    script = CAMPAIGN / "arm/tools/verify_arm_current_slot.py"
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import runpy, sys\nfrom aisim_core.sdk import engine\n"
        "original = engine.EngineHandle\n"
        "class CorruptedHandle:\n"
        "    @classmethod\n"
        "    def for_database(cls, *args, **kwargs):\n"
        "        proxy = cls()\n"
        "        proxy.handle = original.for_database(*args, **kwargs)\n"
        "        return proxy\n"
        "    def evaluate_ops_json(self, *args, **kwargs):\n"
        "        result = [list(row) for row in self.handle.evaluate_ops_json(*args, **kwargs)]\n"
        "        result[0][1] += 1.0\n"
        "        return result\n"
        + ("engine.EngineHandle = CorruptedHandle\n" if mismatch else "")
        + "script = sys.argv.pop(1)\nrunpy.run_path(script, run_name='__main__')\n"
    )
    output = tmp_path / "receipt.json"
    result = subprocess.run(
        [
            sys.executable,
            *(["-O"] if optimized else []),
            str(driver),
            str(script),
            "--system",
            "gb300",
            "--source-leaf",
            str(source),
            "--systems-root",
            str(root),
            "--snapshot-head",
            "16fe5071fe618fca1370ef3d1997c46913ba7843",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if mismatch:
        assert result.returncode != 0 and "ValueError" in result.stderr, result.stderr
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert len(json.loads(output.read_text())["checks"]) == 2
