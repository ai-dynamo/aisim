<!--
SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Two cells of AISim's vLLM self-benchmark, measured on a real engine

Each folder is the cell folder of one cell, as the collector left it: the request
file, the record of the launch and the files of the pod (self-benchmark result,
schema version 4). `tests/unit/collector/test_fpm_vllm_real_result.py` holds them to
the readers of the host and compares the rows that they give. The other tests of
those readers make their results with a FAKE engine; these files show that the
readers take what a real engine reports of itself. Do not reformat them. When a
change of the contract needs new files, collect the cells again.

| | |
| --- | --- |
| Date | 2027-01-01 |
| Campaign | `python3 -m collector.fpm_forward --backend vllm --model-path Qwen/Qwen3-0.6B --gpu l40s ... --fpm-benchmark-points-file benchmark-points.json`, with the profile and the points file of [`vllmbench_qwen3_06b_vllm_0350`](../vllmbench_qwen3_06b_vllm_0350/README.md) |
| Engine | vLLM 0.35.0, `Qwen/Qwen3-0.6B` at `c1899de289a04d12100db370d81485cdf75e47ca`, one NVIDIA RTX 6000 Ada Generation, tensor parallelism 1, GPU clock |
| Cell | The collector's Kubernetes runner with a stand-in for `kubectl` that started a local container with the vLLM environment mounted |
| Evidence record | [`benchmarks/evidence/fpm_vllmbench_selfbench_api_20270101`](../../../../../../../benchmarks/evidence/fpm_vllmbench_selfbench_api_20270101/README.md), campaign `g8-points-file` |

The paths inside the files are those of the container. The observer files, the logs
and the launch that the Generator wrote are not part of the fixture; the test writes
what the readers look up of that launch.

## sha256

```text
82ab96be6026b3bed1b866a96d26cf8ed013ff625f65a53d0f1b7e0f5f0bda80  decode/launch.json
8ee0b934d4c832f4a9364a2ce23e48c8a9cceeda298ba0b83bf6aff2d844ccc6  decode/raw/pod/benchmark.json
118cff4728c41b9b3ae2d22a3acfe0616e2bc197d64e4c2f85ac85b17ee4bd63  decode/raw/pod/benchmark_merged.json
42956c81fcd73509a42280cb9bd5b8abde90f45eac158784b4da42c4aacc4c2e  decode/raw/pod/collector-provenance.json
75b338ad9786dac91d2d13fb2eb60377f770bd15771a0ea70cfe9cd6ec38c02f  decode/request.json
999a5d315bf3838bd03aa01f76cfee49de1c1f16a6142b0cbf908456676ed60a  prefill/launch.json
cd46fcfa35f17ed628d53d72487b4a814668a0dbc9111f6da07fd96b4ff7bce7  prefill/raw/pod/benchmark.json
024897acf868f6c3b442c12c48496db03d45a3f700c46f531b9e6895423abd3d  prefill/raw/pod/benchmark_merged.json
17c7aff3d924bf102f2b7aa6092e181d9ef18a4219e985cfeddd0a810e1ca92a  prefill/raw/pod/collector-provenance.json
96a92346ca078b797c11dc54124190b10c0a3205d281c120cd8a30de61985063  prefill/request.json
```
