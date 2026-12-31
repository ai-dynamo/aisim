<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FPM cell fixtures

`vllm/0.20.1/single-node.yaml` is the static, complete expectation for one vLLM FPM cell: the three artifacts of the single-node request in `tests/unit/generator/test_fpm_artifacts.py` (`_params()`), checked by `tests/unit/generator/test_fpm_stored_cells.py` for the rendered texts and for the files the writer leaves on disk. YAML literal blocks preserve every emitted byte, including final newlines.

The value tests of that file do not fix the set of lines of a cell: an added export in `run.sh`, a dropped toleration or a dropped engine flag such as `--trust-remote-code` passes them. This fixture does, for the lines of this one cell.

What it holds and what it does not. Of the multi-node forms it holds only the text that every cell carries (the discovery cascade of `fpm_env.sh`, the multi-node block of `run.sh`). It does not hold the LeaderWorkerSet and Grove manifests, the engine command of other layouts, per-pod counts other than 4 GPUs, hardware profiles other than `b200`, flags this request does not set, or refusals. The request is the test fixture's, not one a collection builds: here the Generator derives `--max-model-len`, `--max-num-seqs` and `--max-num-batched-tokens` from the request and writes `--block-size`; in a collection it writes none of these, and the collector passes its own limits and `--trust-remote-code` as engine arguments. Flags the template writes only for a collection's options (`--kv-cache-dtype`, `--enable-expert-parallel`, `--gpu-memory-utilization`) are not in this cell. The first test renders with the template of version 0.20.1; the second sends no version, as a collection does, and so holds the unversioned template for the same lines.

Tests never refresh this file or read production templates as expected values. Change it by hand, in the same change that alters the rendered text of this cell (a comment or a blank line counts, and so does an edit of `_params()`), and review the two against each other. The fixture is generated-code regression evidence, not a GPU or cluster qualification.
