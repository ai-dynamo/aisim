# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pin the worker topologies and model configurations the FPE planner gets for a matrix cell.

The expected values were recorded on the shipped perf data from the AIC ``Task`` that
``MatrixTask`` replaced, so a change here is a change of what the FPE matrix probes.
"""

from collections import Counter

import pytest
from tools.support_matrix.fpe_support_matrix import STATUS_BUILD_FAILED, build_probe_plans
from tools.support_matrix.support_matrix import SupportMatrix, TestConstraints, _get_test_constraints

pytestmark = pytest.mark.unit

GB200_TRTLLM = ("gb200", "trtllm", "1.4.0rc2")
GB200_VLLM = ("gb200", "vllm", "0.30.0")
H200_SGLANG = ("h200_sxm", "sglang", "0.5.23")

FUSED = [1, 2, 4, 8, 16]
TO_32 = [*FUSED, 32]
TO_64 = [*TO_32, 64]
TO_128 = [*TO_64, 128]
CP = [1, 2, 4, 8]

# (model, cell, mode, role) -> (topology count, distinct [tp, pp, dp, moe_tp, moe_ep, cp] sizes, outcomes).
# An outcome is "gemm/moe/kvcache/fmha[ context+generation comm backend]" or the error a topology raises.
CELLS = {
    # Dense model: one TP ladder, 16 wide on GB200, with the prefill-CP sweep on SGLang.
    ("Qwen/Qwen3-32B", GB200_TRTLLM, "agg", "agg"): (
        5,
        [FUSED, [1], [1], [1], [1], [1]],
        {"bfloat16/bfloat16/bfloat16/bfloat16": 5},
    ),
    ("Qwen/Qwen3-32B", H200_SGLANG, "agg", "agg"): (
        10,
        [CP, [1], [1], [1], [1], CP],
        {"bfloat16/bfloat16/bfloat16/bfloat16": 10},
    ),
    # Muse on SGLang: no topology mixes attention TP with CP.
    ("meta-models/Muse-Glimmer-30B", H200_SGLANG, "agg", "agg"): (
        7,
        [CP, [1], [1], [1], [1], CP],
        {"bfloat16/bfloat16/bfloat16/bfloat16": 7},
    ),
    # MoE with large-EP data: multi-node EP ladder, PP=2 workers on Blackwell, and an inferred
    # fp8 FMHA that falls back to bfloat16 on the roles that run context attention.
    ("deepseek-ai/DeepSeek-V3.2", GB200_TRTLLM, "agg", "agg"): (
        73,
        [FUSED, [1, 2], TO_64, FUSED, TO_64, [1]],
        {
            "fp8_block/fp8_block/fp8/bfloat16": 47,
            "fp8_block/fp8_block/fp8/bfloat16 nvlink_two_sided+nvlink_two_sided": 2,
            "fp8_block/fp8_block/fp8/bfloat16 trtllm_deepep_ht+trtllm_deepep_ll": 9,
            "ValueError": 11,
            "PerfDataNotAvailableError": 4,
        },
    ),
    ("deepseek-ai/DeepSeek-V3.2", GB200_TRTLLM, "disagg", "prefill"): (
        63,
        [FUSED, [1, 2], TO_32, FUSED, TO_32, [1]],
        {
            "fp8_block/fp8_block/fp8/bfloat16": 44,
            "fp8_block/fp8_block/fp8/bfloat16 nvlink_two_sided+nvlink_two_sided": 2,
            "fp8_block/fp8_block/fp8/bfloat16 trtllm_deepep_ht+trtllm_deepep_ll": 7,
            "ValueError": 6,
            "PerfDataNotAvailableError": 4,
        },
    ),
    ("deepseek-ai/DeepSeek-V3.2", GB200_TRTLLM, "disagg", "decode"): (
        73,
        [FUSED, [1, 2], TO_64, FUSED, TO_64, [1]],
        {
            "fp8_block/fp8_block/fp8/fp8": 47,
            "fp8_block/fp8_block/fp8/fp8 nvlink_two_sided+nvlink_two_sided": 2,
            "fp8_block/fp8_block/fp8/fp8 trtllm_deepep_ht+trtllm_deepep_ll": 9,
            "ValueError": 11,
            "PerfDataNotAvailableError": 4,
        },
    ),
    # SGLang large EP: the CP sweep stays off the decode worker, and a topology that resolves
    # DeepEP takes the fp8_block FMHA of the large-EP attention tables.
    ("deepseek-ai/DeepSeek-R1", H200_SGLANG, "agg", "agg"): (
        315,
        [FUSED, [1], TO_64, FUSED, TO_64, CP],
        {
            "fp8_block/fp8_block/fp8/bfloat16": 200,
            "fp8_block/fp8_block/fp8/fp8_block deepep_ht+deepep_ll": 60,
            "ValueError": 55,
        },
    ),
    ("deepseek-ai/DeepSeek-R1", H200_SGLANG, "disagg", "decode"): (
        105,
        [FUSED, [1], TO_64, FUSED, TO_64, [1]],
        {
            "fp8_block/fp8_block/fp8/fp8": 71,
            "fp8_block/fp8_block/fp8/fp8_block deepep_ht+deepep_ll": 19,
            "ValueError": 15,
        },
    ),
    # vLLM has no static multi-node ladder: it is the EP sizes the data covers.
    ("deepseek-ai/DeepSeek-R1", GB200_VLLM, "agg", "agg"): (
        44,
        [FUSED, [1], TO_128, FUSED, TO_128, [1]],
        {
            "fp8_block/fp8_block/fp8/bfloat16": 17,
            "fp8_block/fp8_block/fp8/bfloat16 deepep_ht+deepep_ll": 27,
        },
    ),
    # Native FP4 weights run as weight-only FP4 off Blackwell.
    ("nvidia/DeepSeek-V3.2-NVFP4", H200_SGLANG, "agg", "agg"): (
        135,
        [FUSED, [1], FUSED, FUSED, FUSED, CP],
        {"nvfp4_wo/nvfp4_wo/fp8/fp8": 121, "PerfDataNotAvailableError": 14},
    ),
    # GPT-OSS experts run as MXFP4 weights with MXFP8 activations on Blackwell TRT-LLM only.
    ("openai/gpt-oss-120b", GB200_TRTLLM, "agg", "agg"): (
        29,
        [FUSED, [1], FUSED, FUSED, FUSED, [1]],
        {"bfloat16/w4a8_mxfp4_mxfp8/bfloat16/bfloat16": 23, "PerfDataNotAvailableError": 4, "ValueError": 2},
    ),
    ("openai/gpt-oss-120b", GB200_VLLM, "agg", "agg"): (
        29,
        [FUSED, [1], FUSED, FUSED, FUSED, [1]],
        {"bfloat16/w4a16_mxfp4/bfloat16/bfloat16": 20, "PerfDataNotAvailableError": 9},
    ),
}


def _create_task(model, cell, mode):
    system, backend, version = cell
    return SupportMatrix._create_task(
        mode=mode,
        model=model,
        system=system,
        backend=backend,
        version=version,
        constraints=_get_test_constraints(model),
        database_mode="SILICON",
    )


@pytest.mark.parametrize(
    ("model", "cell", "mode", "role"),
    CELLS,
    ids=[f"{model.split('/')[-1]}-{'-'.join(cell)}-{role}" for model, cell, _mode, role in CELLS],
)
def test_matrix_cell_topologies_and_model_configs(model, cell, mode, role):
    task = _create_task(model, cell, mode)
    topologies = [tuple(choice) for choice in task.iter_parallel(role)]
    outcomes = Counter()
    for topology in topologies:
        try:
            config = task.build_model_config(role=role, parallel=topology)
        except Exception as error:
            outcomes[type(error).__name__] += 1
            continue
        quant_modes = (
            config.gemm_quant_mode,
            config.moe_quant_mode,
            config.kvcache_quant_mode,
            config.fmha_quant_mode,
        )
        outcome = "/".join(quant_mode.name for quant_mode in quant_modes)
        if config.moe_comm_backend:
            outcome += " " + "+".join(config.moe_comm_backend[phase] for phase in sorted(config.moe_comm_backend))
        outcomes[outcome] += 1

    sizes = [sorted(set(dimension)) for dimension in zip(*topologies, strict=True)]
    assert (len(topologies), sizes, dict(outcomes)) == CELLS[model, cell, mode, role]


def test_large_ep_topology_resolves_deepep_and_the_one_gpu_topology_stays_fused():
    # The outcome counts of a cell survive a swap between two of its topologies, so pin two.
    task = _create_task("deepseek-ai/DeepSeek-R1", H200_SGLANG, "agg")
    large_ep = task.build_model_config(role="agg", parallel=(1, 1, 16, 1, 16, 1))
    fused = task.build_model_config(role="agg", parallel=(1, 1, 1, 1, 1, 1))
    assert large_ep.moe_comm_backend == {"context": "deepep_ht", "generation": "deepep_ll"}
    assert not fused.moe_comm_backend


@pytest.mark.parametrize("mode", ["agg", "disagg"])
def test_native_fp4_deepseek_v4_is_rejected_on_hopper(mode):
    with pytest.raises(ValueError, match=r"not supported on Hopper systems\. Use sgl-project/DeepSeek-V4-Pro-FP8"):
        _create_task("deepseek-ai/DeepSeek-V4-Pro", H200_SGLANG, mode)


# total_gpus -> (roles, planning status, planning error) of each plan of a dense cell. Disaggregated
# serving needs two workers: under that budget the mode is one failed row, never a worker topology.
SMALL_BUDGETS = {
    1: [
        (("agg",), "", ""),
        (("prefill", "decode"), STATUS_BUILD_FAILED, "total_gpus must be greater than 2 for disagg, got 1"),
    ],
    0: [(("prefill", "decode"), STATUS_BUILD_FAILED, "total_gpus must be greater than 2 for disagg, got 0")],
    -1: [
        (("agg",), STATUS_BUILD_FAILED, "total_gpus of agg must be no smaller than 0, got -1"),
        (("prefill", "decode"), STATUS_BUILD_FAILED, "total_gpus must be greater than 2 for disagg, got -1"),
    ],
}


@pytest.mark.parametrize("total_gpus", SMALL_BUDGETS)
def test_gpu_budget_under_the_minimum_fails_the_serving_mode(total_gpus):
    system, backend, version = GB200_TRTLLM
    plans = build_probe_plans(
        models={"Qwen/Qwen3-32B"},
        systems={system},
        backends={backend},
        backend_versions={version},
        constraints_for_model=lambda _model: TestConstraints(
            total_gpus=total_gpus, isl=256, osl=256, prefix=128, ttft=1500.0, tpot=50.0
        ),
    )
    rows = [(plan.roles, plan.planning_status, plan.planning_error_message) for plan in plans]
    assert rows == SMALL_BUDGETS[total_gpus]
