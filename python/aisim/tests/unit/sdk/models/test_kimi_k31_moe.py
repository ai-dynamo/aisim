# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from importlib.resources import files

import pytest

from aisim_core.sdk.errors import InvalidEngineConfigurationError
from aisim_core.sdk.models import kimi_k31_allreduce as ar
from aisim_core.sdk.models import kimi_k31_moe as moe

pytestmark = pytest.mark.unit


def test_moe_curve_uses_the_native_lane_and_requires_its_fused_finalize(tmp_path):
    ar_path = tmp_path / ar._PROFILE_NAME
    ar_path.write_bytes(b"qualified parent graph")
    digest = hashlib.sha256(ar_path.read_bytes()).hexdigest()
    identity = dict.fromkeys(
        ("sglang_commit", "checkpoint", "hardware", "native_version", "native_image_digest", "config_sha256"), "pinned"
    )
    ops = [{kind: {"name": name, "scale_factor": 92}} for name, kind in moe.SCOPE.items()]
    tail = {"Gemm": {"name": "generation_latent_up_gemm", "scale_factor": 92}}
    ops.append(tail)
    assert moe.apply_kimi_fused_moe(ops, ar_path, digest, identity) is ops
    cell = {"batch": 1, "past": 512, "exposed_front_ms": 1.2, "routed_scale": 0.95, "shared_exposed_ms": 0.0}
    (tmp_path / moe.PROFILE_NAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "kimi_k31_moe_fused_compute",
                **identity,
                "model_config_sha256": identity["config_sha256"],
                "allreduce_profile_sha256": digest,
                "moe_table_version": identity["native_version"],
                "moe_kernel_source": moe.KERNEL,
                "moe_layers": 92,
                "rows": [cell],
            }
        )
    )
    rest, priced = moe.apply_kimi_fused_moe(ops, ar_path, digest, identity)
    assert rest == tail
    scope = priced["Fallback"]
    assert scope["fallback"] == ops[:-1]
    primary = scope["primary"]["KimiK31FusedMoe"]
    assert primary["expert"]["moe_kernel_source"] == moe.KERNEL
    assert primary["expert"]["quant_mode"] == "w4a8_mxfp4_mxfp8_trtllm"
    assert primary["cells"] == [cell]
    with pytest.raises(InvalidEngineConfigurationError, match="incompatible native"):
        moe.apply_kimi_fused_moe(ops, ar_path, "different all-reduce boundary", identity)


def test_packaged_moe_calibration_matches_the_allreduce_and_replay_scope():
    root = files("aisim_core").joinpath("systems/profiles/kimi_k31/gb300/sglang/0.5.21")
    ar_bytes = root.joinpath(ar._PROFILE_NAME).read_bytes()
    card = json.loads(root.joinpath(moe.PROFILE_NAME).read_bytes())
    assert card["allreduce_profile_sha256"] == hashlib.sha256(ar_bytes).hexdigest()
    ar_cells = {(row["batch"], row["past"]) for row in json.loads(ar_bytes)["rows"]}
    assert {(row["batch"], row["past"]) for row in card["rows"]} == ar_cells
    assert card["moe_table_version"] == card["native_version"]
    assert card["table_key"]["default_eligible"] is False
    assert card["table_key"]["kernel_source"] == moe.KERNEL
    for row in card["rows"]:
        assert row["routed_scale"] == pytest.approx(row["routed_active_ms"] / row["standalone_lane_ms"])
        predicted = row["exposed_front_ms"] + row["routed_scale"] * row["standalone_lane_ms"] + row["shared_exposed_ms"]
        assert predicted == pytest.approx(row["group_union_ms"])
