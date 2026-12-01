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


def _table(phase, tp):
    context = phase == "context"
    return pa.table(
        {
            "op_name": [f"dsa_{phase}_module"],
            "kernel_source": ["sglang_dsa_indexer_flashmla_kv_kv_flashmla_packed_eager"],
            "architecture": ["KimiK31ForConditionalGeneration"],
            "mla_dtype": ["bfloat16"],
            "kv_cache_dtype": ["fp8"],
            "gemm_type": ["bfloat16"],
            "num_heads": [96 // tp],
            "tp_size": [tp],
            "batch_size": [1],
            "isl": [128 if context else 1],
            "step": [0 if context else 127],
            "latency": [0.5 if context else 0.25],
        }
    )


def _write_tables(target, metadata_dir, tp):
    target.mkdir(parents=True)
    meta = yaml.safe_load((CAMPAIGN / metadata_dir / "collection_meta.yaml").read_text())
    for phase in ("context", "generation"):
        name = f"dsa_{phase}_module_perf"
        table = _table(phase, tp)
        pq.write_table(table, target / f"{name}.parquet")
        meta["tables"][name]["rows"] = table.num_rows
    (target / "collection_meta.yaml").write_text(yaml.safe_dump(meta))


def test_union_rejects_collisions_but_keeps_distinct_cache_layouts():
    table = _table("context", 1)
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
        _write_tables(target, f"x86/original/b200_sxm/tp{tp}", tp)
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
        assert json.loads((tmp_path / "receipt.json").read_text())["counts"]["dsa_context_module_perf"] == 2


def test_raw_failure_accounting_rejects_mixed_attempts(tmp_path):
    key = ("context", 96, 1, 128, 0)
    expected = {key: ("moonshotai/Kimi-K3.1-Pro", "fp8", "bfloat16", "bfloat16")}
    error = {
        "error_type": "FullNodeCaseFailure",
        "module": "sglang.kimi_k31_dsa_context_module",
        "task_params": str((128, 1, 96, "fp8", "bfloat16", "bfloat16", "moonshotai/Kimi-K3.1-Pro", 0)),
        "timestamp": "2026-11-09T01:00:00",
    }
    (tmp_path / "collection_summary_sglang.json").write_text(json.dumps({"errors": [error]}))
    failed, events = _keys().collect_failed_cases(tmp_path, expected, set())
    assert failed == {key} and events == [error]
    with pytest.raises(ValueError, match="multiple attempts"):
        _keys().collect_failed_cases(tmp_path, expected, {key})
    second = tmp_path / "retry"
    second.mkdir()
    (second / "collection_summary_sglang.json").write_text(json.dumps({"errors": [error]}))
    with pytest.raises(ValueError, match="multiple attempts"):
        _keys().collect_failed_cases(tmp_path, expected, set())


@pytest.mark.parametrize("phase", ["context", "generation"])
@pytest.mark.parametrize("field", ["model", "kv", "compute", "gemm"])
def test_raw_failure_accounting_rejects_foreign_identity(tmp_path, phase, field):
    identity = {"model": "moonshotai/Kimi-K3.1-Pro", "kv": "fp8", "compute": "bfloat16", "gemm": "bfloat16"}
    key = (phase, 96, 1, 128 if phase == "context" else 1, 0 if phase == "context" else 127)
    expected = {key: tuple(identity.values())}
    identity[field] = "foreign"
    error = {
        "error_type": "FullNodeCaseFailure",
        "module": f"sglang.kimi_k31_dsa_{phase}_module",
        "task_params": str((128, 1, 96, identity["kv"], identity["compute"], identity["gemm"], identity["model"], 0)),
    }
    (tmp_path / "collection_summary_sglang.json").write_text(json.dumps({"errors": [error]}))
    with pytest.raises(ValueError, match="failure identity differs from planned case"):
        _keys().collect_failed_cases(tmp_path, expected, set())


@pytest.mark.parametrize("field", [None, "model", "kv", "compute", "gemm"])
@pytest.mark.parametrize("optimized", [False, True])
def test_native_verifier_binds_failures_to_planned_identity(tmp_path, field, optimized):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    source = tmp_path / "source"
    _write_tables(source, "x86/original/b200_sxm/tp1", 1)
    success = [128, 1, 96, "fp8", "bfloat16", "bfloat16", "moonshotai/Kimi-K3.1-Pro", 0]
    plan = {f"kimi_k31_dsa_{phase}_module": [{"case": success}] for phase in ("context", "generation")}
    case = [128, 2, 96, "fp8", "bfloat16", "bfloat16", "moonshotai/Kimi-K3.1-Pro", 0]
    plan["kimi_k31_dsa_context_module"].append({"case": case})
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    observed = list(case)
    if field:
        observed[{"model": 6, "kv": 3, "compute": 4, "gemm": 5}[field]] = "foreign"
    error = {
        "error_type": "FullNodeCaseFailure",
        "module": "sglang.kimi_k31_dsa_context_module",
        "task_params": str(tuple(observed)),
    }
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "collection_summary_sglang.json").write_text(json.dumps({"errors": [error]}))
    evidence = tmp_path / "evidence"
    result = subprocess.run(
        [
            sys.executable,
            *(["-O"] if optimized else []),
            str(CAMPAIGN / "x86/tools/verify_native_rows.py"),
            "--source",
            str(source),
            "--evidence",
            str(evidence),
            "--system-yaml",
            str(PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml"),
            "--plan",
            str(plan_path),
            "--raw-root",
            str(raw),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    report = evidence / "consumer-report.json"
    if field:
        assert result.returncode != 0 and "failure identity differs from planned case" in result.stderr, result.stderr
        assert not report.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads(report.read_text())["failed_events"] == [error]


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("mismatch", [False, True])
def test_native_lookup_verifier_checks_results_with_optimization(tmp_path, optimized, mismatch):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    source = tmp_path / "source/0.0.0.dev1+ge79de62d2.d20261104"
    _write_tables(source, "arm/gb300/tp1248/tables", 8)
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
