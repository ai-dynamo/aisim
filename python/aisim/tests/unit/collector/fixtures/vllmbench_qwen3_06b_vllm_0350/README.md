<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Result files of AISim's vLLM self-benchmark from a real engine

The files of this folder were written by AISim's vLLM launcher
(`collector/fpm_forward/runtime/vllmbench_*.py`) on a real vLLM engine. They are
a frozen input of `tests/unit/collector/test_fpm_vllmbench_real_fixture.py`,
which reads them with the collector, publishes them and prices the rows with
the Rust loader. No test regenerates them, and the reader checks what they
hold, so they are kept byte for byte: do not reformat them.

| File | What it is |
| --- | --- |
| `benchmark-points.json` | The points manifest of the campaign: three prefill points and three decode points |
| `fpm-model-profile.json` | The model profile that `aisim onboard` wrote for the request of the campaign. It pins the model revision, which the reader needs for an engine that loaded the model offline |
| `prefill/benchmark.json`, `decode/benchmark.json` | The rank file of each cell |
| `prefill/benchmark_merged.json`, `decode/benchmark_merged.json` | The merged file that the launcher wrote beside it |
| `prefill/benchmark_merged_worker_probe.json`, `decode/benchmark_merged_worker_probe.json` | The worker-probe sidecar |

A collector cell is a prefill cell or a decode cell, and the reader refuses a
rank file of another mode. The folder therefore holds one launcher run per
phase, both on the same manifest, not one run of both phases.

## Where the files come from

| | |
| --- | --- |
| Date | 10 December 2026 |
| Campaign | `python3 -m collector.fpm_forward --backend vllm --model-path Qwen/Qwen3-0.6B --gpu l40s ... --fpm-benchmark-points-file benchmark-points.json` with the default vLLM producer. The collector rendered both cells, staged the runtime files and the manifest, started the cells and published their six rows. The `c-it2-manifest-*` records of the evidence record hold the command of each cell |
| Engine | vLLM 0.35.0, `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`, one NVIDIA RTX 6000 Ada Generation, tensor parallelism 1. The system name of the plan is `l40s`, because no packaged system describes that GPU |
| Clock | `cuda-event`: every recorded step carries `gpu_time` beside the host-clock `wall_time` |
| Cell | The collector's Slurm executor with stand-ins for `srun` and the container runtime. Each cell ran in a container made from a local base image with the vLLM virtual environment mounted; no vLLM container image was pulled, and the container held no Dynamo package |
| Runtime files | The `vllmbench_*.py` files that the cells staged are the state `second-intermediate-tree` of the evidence record, which lists the sha256 of each |
| Evidence record | [`benchmarks/evidence/fpm_vllmbench_gpu_timing_20261210`](../../../../../../../benchmarks/evidence/fpm_vllmbench_gpu_timing_20261210/README.md#collector-cells-on-the-second-intermediate-state) |

The paths inside the files are those of the container: `/results` for the
result files, `/tmp/fpm-bench` for the staged runtime files and
`/models/hub` for the Hugging Face cache. No file was edited after the
launcher wrote it. The collector's own files of the two cells (the provenance
file, the rendered scripts, the logs) are not part of the fixture: the test
plans the campaign again and writes the provenance of its own plan.

## sha256

```text
92081a1d6b2cc7b6b99c6d1ce8e931a2226dc7bfb04ff8e21b4d396490a5f9e5  benchmark-points.json
da21fbca36916d0fb44bd2fea3fbef53cba2e19e181623c87816f5eab088cf9a  fpm-model-profile.json
b9c5699370a9c10024ca725d588446b49f1746cb233629c2892cfaf3990dee2e  prefill/benchmark.json
7d1ad1c8768a7cd5985c5e357f7056e5ce95fe0138f6fd23cc92ad45d81e8837  prefill/benchmark_merged.json
5588dbcf50872137105484ca0bed8216d83af033289b94cceb9c6977c6ac01b0  prefill/benchmark_merged_worker_probe.json
a0726943e466e6658681e449ba2c21217d19657847ed569231237e999e225a2f  decode/benchmark.json
9e5aa75c8462a05a76c35298cdd444304b5f8b6055c2e4856e73be3485af71d3  decode/benchmark_merged.json
fc3d740d502b3a8f45299e17cf00ee0e569bea7468accf68980d91e9d6e29625  decode/benchmark_merged_worker_probe.json
```
