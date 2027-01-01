<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Published rows of AISim's vLLM self-benchmark from recorded runs

An earlier state of AISim's vLLM launcher wrote result version 2 and had a
reader and a publication of its own. `rows.json` holds what that code published
from files it had recorded on real vLLM engines.
`tests/unit/collector/test_fpm_vllm_publication_parity.py` gives the launcher of
today the same recorded runs as its engine and compares every published column
and the sidecar. The code that made the rows is not part of this repository, so
no test makes this folder again. Do not edit a value to make a test pass.

| File | What it is |
| --- | --- |
| `rows.json` | By case: the arguments of the collector's command, the recorded rank files of each cell, the columns of the published table with their types, the values that every row has, the others row by row, and the sidecar |
| `granite-dep-decode.json` | The rank files of a decode cell on two data-parallel ranks |
| `granite-single-decode.json` | The rank file of a decode cell on one GPU |
| `granite-moe-config.json`, `qwen3-config.json` | The facts of the two models that a plan reads from a `config.json` |

`{fixtures}` in an argument stands for the folder above this one. The three
columns that name the producer of a row or its plan are left out of the rows
(`cell_id`, `source_plan_sha256` and `runtime_grid_digest`), and so are the
fields of the sidecar that follow from them. `dense_cells` says how many cells
the sidecar lists under `kv_seed_classification`.

## The cases

| Case | Recorded run |
| --- | --- |
| `dense, GPU clock` | The prefill cell and the decode cell of `../vllmbench_qwen3_06b_vllm_0350` |
| `dense, host clock` | The same files without their GPU times |
| `two ranks, GPU clock` | `granite-dep-decode.json` |
| `two ranks, host clock` | The same files without their GPU times |
| `one GPU with experts, GPU clock` | `granite-single-decode.json`. This run was started by hand with prefix caching, which the collector switches off for a decode cell on one GPU |

A file without its GPU times is what the same run leaves on the host clock: no
step has a `gpu_time`, and the clock of the run is `host`.

## Where the Granite recordings come from

| | |
| --- | --- |
| Date | December 2026 |
| Engine | vLLM 0.35.0, `ibm-granite/granite-3.1-1b-a400m-instruct` at `0da7a48b0276d500ce5922fd2b33944091fc6c09` |
| Clock | vLLM's GPU iteration timing: every recorded step carries its GPU time beside the host-clock interval |
| Layout | One GPU for `granite-single-decode.json`. Two GPUs for `granite-dep-decode.json`, with two data-parallel ranks and expert parallelism |
| Contexts | Real forward passes on a text dataset built the decode contexts (`kvwarm_real_kv`). In the run on one GPU, five of the nine points kept a stand-in (`kvwarm_fake_fallback`) |

The measured values are those of the launcher. Two things differ from the files
it wrote. `iteration_groups` is left out: it held the results of every rank a
second time. The folders of the machine are replaced in `engine.model.model`,
`config.output_path` and `kvwarm.dataset.path`.
