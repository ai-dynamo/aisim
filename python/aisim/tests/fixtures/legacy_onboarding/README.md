<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

These synthetic requests and checkpoint were serialized with the actual
`SupportRequest` and `Checkpoint` implementations at pre-rename commit
`4d961bab6164b18c0752d7b5f67ceb2ac8e3e933` in this repository, using the synthetic
profile from `tests/unit/test_onboard_checkpoint.py`. They are not measured data
or a real user's approval. The two configurations exercise persisted v1 and v2
requests, accepted-profile hashes, request-file hashes and collection-context
hashes. `collection.json` is a synthetic immutable artifact.

Keep these bytes and hashes independent of the current writer. Resume tests
copy them to a new directory and exercise both public module entry points.

`plans-v2.json` and `policy-v1.json` / `policy-v2.json` were emitted by the
original plan and validation-policy writers at
`ba02b3071c1ed09e65c7d8682e959c292dedb677`. Plan fixtures cover aggregated,
prefill, decode and unresolved-runtime-version campaigns. Only the original
writer's package-resource lookup was pointed at the moved, byte-identical
hardware YAML files. The fixed plan-root placeholder makes these outputs
portable; tests substitute a temporary absolute root and recompute only the
generated-file hashes affected by that substitution. They never regenerate
the expected plan with the current writer.

`hardware-override-plan.json` was emitted by the plan and command writers at
pre-PR commit `582e54b5f85f628c25a6406e76ed1d139f8b76b5`. It uses the synthetic
aggregated request above retargeted to B200, with an SDK hardware root declaring
200,000,000,000 bytes of GPU memory. The historical writer saves the packaged
B200 YAML but prices memory with the SDK capacity. The test relocates paths and
their file hashes only, verifies the unchanged saved plan without operation
data, and rejects edited capacity evidence. These are synthetic declarations,
not measured hardware or serving results.
