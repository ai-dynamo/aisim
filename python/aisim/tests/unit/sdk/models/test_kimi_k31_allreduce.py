# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
from aisim_core.sdk.errors import InvalidEngineConfigurationError
from aisim_core.sdk.models import kimi_k31_allreduce as ar

pytestmark = pytest.mark.unit


def test_calibration_only_replaces_qualified_graph_scope(tmp_path):
    engine = {
        "system_name": "gb300",
        "backend": "sglang",
        "backend_version": "0.5.21",
        "tp_size": 8,
        "pp_size": 1,
        "moe_tp_size": 8,
        "moe_ep_size": 1,
        "attention_dp_size": 1,
        "cp_size": 1,
        "dcp_size": 1,
        "database_mode": "SILICON",
        "moe_dtype": "w4a8_mxfp4_mxfp8",
        "weight_dtype": "bfloat16",
        "activation_dtype": "bfloat16",
        "kv_cache_dtype": "fp8",
        "model_name": "moonshotai/Kimi-K3.1-Pro",
        "extra": {"attention_backend": "flashmla", "comm_quant_mode": "half"},
    }
    covered = [{kind: {"name": name, "scale_factor": count}} for name, (kind, count) in ar._FUSED_OPS.items()]
    others = [{"Elementwise": {"name": "generation_attn_res", "scale_factor": 186}}]
    ops = [*covered, *others]
    root = str(tmp_path)
    assert ar.apply_kimi_fused_allreduce(ops, engine, root) is ops
    card = {
        "schema_version": 1,
        "native_version": ar._NATIVE_VERSION,
        "generation_inventory_sha256": ar.generation_inventory_digest(ops),
        "model": "moonshotai/Kimi-K3.1-Pro",
        "config_sha256": ar._CONFIG_SHA256,
        "native_image_digest": "sha256:3c2b577c398ea3557009b2001fac542473443e86997deb8360bf85a980cda240",
        "execution_mode": "cuda_graph",
        "hardware": "GB300 TP8 NVL72",
        "checkpoint": "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e",
        "sglang_commit": "afcd7d6b487a9cbe73e25941971b4cc107e6f9ae",
        "counts": ar._KERNEL_COUNTS,
        "rows": [{"batch": 1, "past": 512, "exposed_ms": 1.0, "calls": 279}],
    }
    path = tmp_path / "profiles/kimi_k31/gb300/sglang/0.5.21" / ar._PROFILE_NAME
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(card))
    new = ar.apply_kimi_fused_allreduce(ops, engine, root)
    assert new[:-1] == others
    assert new[-1]["Fallback"]["fallback"] == covered
    assert new[-1]["Fallback"]["primary"]["KimiK31FusedAllReduce"]["cells"] == [
        {"batch": 1, "past": 512, "exposed_ms": 1.0}
    ]
    for change in (
        {"model_name": "other/Kimi"},
        *({"system_name": system} for system in ("h100_sxm", "h200_sxm", "b200_sxm", "b300_sxm", "gb200")),
        *({"tp_size": tp, "moe_tp_size": tp} for tp in (1, 2, 4)),
        {"backend_version": "0.5.23"},
        {"moe_ep_size": 2},
        {"nextn": 1},
        {"database_mode": "SOL"},
        {"forward_model": "fpm"},
        {"extra": {"attention_backend": "trtllm", "comm_quant_mode": "half"}},
    ):
        assert ar.apply_kimi_fused_allreduce(ops, {**engine, **change}, root) is ops
    other_layout = [*ops, {"Gemm": {"name": "extra_projection"}}]
    assert ar.apply_kimi_fused_allreduce(other_layout, engine, root) is other_layout
    partial = ops[1:]
    assert ar.apply_kimi_fused_allreduce(partial, engine, root) is partial
    path.write_text(json.dumps({**card, "sglang_commit": "unqualified"}))
    with pytest.raises(InvalidEngineConfigurationError, match="incompatible native"):
        ar.apply_kimi_fused_allreduce(ops, engine, root)


def test_shipped_profile_prices_only_exposed_collective_intervals():
    path = PACKAGED_SYSTEMS_DIR / "profiles/kimi_k31/gb300/sglang/0.5.21" / ar._PROFILE_NAME
    profile = json.loads(path.read_bytes())
    assert profile["n_traces"] == 6 * 3 * 8
    assert profile["counts"] == ar._KERNEL_COUNTS
    cells = {(row["batch"], row["past"]): row for row in profile["rows"]}
    assert set(cells) == {(batch, past) for batch in (1, 4) for past in (512, 2048, 6144)}
    for row in cells.values():
        assert row["calls"] == 279
        assert 0 <= row["overlap_ms"] <= row["union_ms"]
        assert row["exposed_ms"] == pytest.approx(row["union_ms"] - row["overlap_ms"])
