<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Recorded forward passes of a vLLM 0.35.0 engine

The rank files of this folder hold every forward pass of six points, measured
on a real vLLM engine with GPU iteration timing. They are the recorded input of
`collector/fpm_forward/runtime/vllmbench_record.py`:
`tests/unit/collector/test_fpm_vllmbench_real_fixture.py` builds step records
from the passes and compares them with the recorded ones. The tests of the
publication read them as well. Their form (result version 2) is not that of a
self-benchmark result (schema version 4), and no code reads them as results. No
test makes the files again. They are kept byte for byte: do not reformat them.

| File | What it is |
| --- | --- |
| `benchmark-points.json` | The points manifest of the campaign: three prefill points and three decode points |
| `fpm-model-profile.json` | The model profile that `aisim onboard` wrote for the request of the campaign. It pins the model revision |
| `prefill/benchmark.json`, `decode/benchmark.json` | The rank file of each cell |

A collector cell is a prefill cell or a decode cell. The folder therefore holds
one launcher run per phase, both on the same manifest, not one run of both
phases.

## Where the files come from

| | |
| --- | --- |
| Date | 10 December 2026 |
| Campaign | `python3 -m collector.fpm_forward --backend vllm --model-path Qwen/Qwen3-0.6B --gpu l40s ... --fpm-benchmark-points-file benchmark-points.json` with the default vLLM producer. The collector rendered both cells, staged the runtime files and the manifest, started the cells and published their six rows |
| Engine | vLLM 0.35.0, `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`, one NVIDIA RTX 6000 Ada Generation, tensor parallelism 1. The system name of the plan is `l40s`, because no packaged system describes that GPU |
| Clock | `cuda-event`: every recorded step carries `gpu_time` beside the host-clock `wall_time` |
| Cell | The collector's Slurm executor with stand-ins for `srun` and the container runtime. Each cell ran in a container made from a local base image with the vLLM virtual environment mounted; no vLLM container image was pulled, and the container held no Dynamo package |

The paths inside the files are those of the container: `/results` for the
result files, `/tmp/fpm-bench` for the staged runtime files and
`/models/hub` for the Hugging Face cache. No file was edited after the
launcher wrote it. The other files of the two cells (the merged results, the
provenance file, the rendered scripts, the logs) are not part of the fixture.

## sha256

```text
92081a1d6b2cc7b6b99c6d1ce8e931a2226dc7bfb04ff8e21b4d396490a5f9e5  benchmark-points.json
da21fbca36916d0fb44bd2fea3fbef53cba2e19e181623c87816f5eab088cf9a  fpm-model-profile.json
b9c5699370a9c10024ca725d588446b49f1746cb233629c2892cfaf3990dee2e  prefill/benchmark.json
a0726943e466e6658681e449ba2c21217d19657847ed569231237e999e225a2f  decode/benchmark.json
```
