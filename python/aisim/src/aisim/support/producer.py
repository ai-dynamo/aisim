# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What AISim's own vLLM launcher cannot collect, by the facts that an onboarding request holds.

A vLLM request has one of two producers (``collection.vllm_producer``): AISim's launcher in a stock vLLM image, or
Dynamo's vLLM worker. The collector refuses what the launcher cannot measure when it plans the cells, and names its own
options. Onboarding says so earlier and by the field of the request: when the request is made, planned or checked.

Planning must not import the collector, so the names and release numbers below repeat the collector's, and tests keep
the copies equal. What a request does not say is left to the collector: the architecture of a model without an FPM
profile, and the vLLM version of an image that nobody has read yet.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import yaml

from aisim.fpm_contract import FPM_DYNAMO_PRODUCER_IMAGE

from .config_profile import packaged_hardware_path

if TYPE_CHECKING:
    from .schema import SupportRequest

# The oldest vLLM release the launcher starts on: collector.fpm_forward.runtime.vllmbench_rules.MIN_SUPPORTED_RELEASE.
LAUNCHER_MIN_VERSION = (0, 33, 0)
# The first vLLM release with GPU iteration timing: runtime.vllmbench_timing.MIN_GPU_TIMING_VERSION.
LAUNCHER_GPU_TIMING_VERSION = (0, 35, 0)
LAUNCHER_ONE_NODE = "AISim's vLLM launcher runs on one node"
LAUNCHER_STARTS_ON = f"AISim's vLLM launcher starts on vLLM {'.'.join(map(str, LAUNCHER_MIN_VERSION))} or later"

# The models whose collection runs an adapter or a policy of Dynamo's worker: vllm_backend._refuse_dynamo_bound_model.
DYNAMO_BOUND_MODELS = {
    "DeepseekV41ForCausalLM": "DeepSeek-V4.1",
    "Glm5NextForConditionalGeneration": "GLM-5.3-Flash",
    "KimiK31ForConditionalGeneration": "Kimi K3.1",
}

# An image that fits the launcher, as an example of its name. It makes no statement about the release.
LAUNCHER_IMAGE = "a stock vLLM image, for example vllm/vllm-openai:v0.35.0"
# The way out of every refusal below. The request names the producer, and onboard init writes it.
USE_DYNAMO = (
    "set collection.vllm_producer: dynamo (onboard init --vllm-producer dynamo), which needs "
    f"{FPM_DYNAMO_PRODUCER_IMAGE}"
)

# The version texts of runtime/vllmbench_timing.py ``_parse_version``.
_VERSION_RELEASE = re.compile(r"^v?(\d+(?:\.\d+)*)(.*)$")
_VERSION_MARKER = re.compile(r"[.\-_]?(alpha|beta|preview|pre|post|rev|dev|rc|a|b|c|r)[.\-_]?\d*")
_VERSION_LOCAL = re.compile(r"^[a-z0-9]+(?:[.\-_][a-z0-9]+)*$")
_AFTER_RELEASE = ("post", "rev", "r")


def _parse_version(version: object) -> tuple[tuple[int, ...], bool] | None:
    """The release numbers of a version text, at least three of them, and whether it is a build before that release."""
    if not isinstance(version, str):
        return None
    match = _VERSION_RELEASE.match(version.strip().lower())
    if match is None:
        return None
    suffix, plus, local = match.group(2).partition("+")
    if plus and _VERSION_LOCAL.match(local) is None:
        return None
    before_release = False
    while suffix:
        marker = _VERSION_MARKER.match(suffix)
        if marker is None:
            return None
        before_release = before_release or marker.group(1) not in _AFTER_RELEASE
        suffix = suffix[marker.end() :]
    release = tuple(int(part) for part in match.group(1).split("."))
    return release + (0,) * (3 - len(release)), before_release


def release_numbers(version: object) -> tuple[int, ...] | None:
    """The release numbers of a version text, or None when it is not a version. A suffix is left out."""
    parsed = _parse_version(version)
    return None if parsed is None else parsed[0]


def supports_gpu_timing(version: object) -> bool:
    """Whether a vLLM version times its iterations on the GPU; a build before the first such release does not."""
    parsed = _parse_version(version)
    if parsed is None:
        return False
    release, before_release = parsed
    first = LAUNCHER_GPU_TIMING_VERSION + (0,) * (len(release) - len(LAUNCHER_GPU_TIMING_VERSION))
    return release > first or (release == first and not before_release)


def collection_summary(request: SupportRequest) -> str:
    """Who collects the cells of this request, and in which image."""
    if request.system_spec is not None:
        return "Collected by a launcher of your own for the supplied system."
    if request.collection.producer == "aisim":
        return f"Collected by AISim's vLLM launcher in {LAUNCHER_IMAGE}."
    return f"Collected by Dynamo's vLLM worker in {FPM_DYNAMO_PRODUCER_IMAGE}."


def needs_runtime_version(request: SupportRequest) -> bool:
    """Whether the collector cannot plan this request yet, because it names no observed vLLM version.

    The launcher is planned for one release, and only the image says which (``versioning.resolve_runtime_request``). A
    request can be made, planned and checked without it. Dynamo's worker is planned without the version too, and an
    external launcher collects for a caller-supplied system.
    """
    return (
        request.collection.producer == "aisim"
        and request.system_spec is None
        and request.identity.runtime_framework_version is None
    )


def _probe_refusal(request: SupportRequest) -> str | None:
    from .runtime import runtime_probe_manifest

    if runtime_probe_manifest(request) is None:
        return None
    return (
        "collection.vllm_producer: aisim cannot collect a profile that holds an accepted runtime probe: the probe ran "
        "Dynamo's vLLM worker with an instrumentation bundle, which AISim's launcher does not start, and the "
        f"collection is held against that probe; {USE_DYNAMO}"
    )


def bound_model_refusal(architecture: str | None) -> str | None:
    """Why the launcher cannot collect a model that is bound to Dynamo's worker, or None for every other one."""
    if architecture not in DYNAMO_BOUND_MODELS:
        return None
    return (
        f"collection.vllm_producer: aisim cannot collect {DYNAMO_BOUND_MODELS[architecture]} ({architecture}): its "
        f"collection runs in Dynamo's vLLM worker only; {USE_DYNAMO}"
    )


def _model_refusal(request: SupportRequest) -> str | None:
    if request.fpm_profile is None:
        return None
    refusal = bound_model_refusal(request.fpm_profile.architecture)
    if refusal is not None:
        return refusal
    pinned = request.profile_deployment().moe_backend
    if pinned != "auto":
        return (
            f"collection.vllm_producer: aisim cannot collect a profile with moe_backend: {pinned}: the collector "
            "checks a pinned engine setting in a file that Dynamo's vLLM worker writes and AISim's launcher does not; "
            f"{USE_DYNAMO}"
        )
    return None


def node_refusal(request: SupportRequest) -> str | None:
    """Why one node cannot hold the worker of a request of AISim's launcher, or None."""
    gpus, system = request.worker_gpus, request.identity.gpu
    path = packaged_hardware_path(system)
    if gpus == 1 or not path.is_file():
        return None
    node = yaml.safe_load(path.read_bytes()).get("node")
    per_node = node.get("num_gpus_per_node") if isinstance(node, dict) else None
    if type(per_node) is not int or gpus <= per_node:
        return None
    return (
        f"collection.vllm_producer: aisim cannot collect a worker of {gpus} GPUs on {system}, whose nodes hold "
        f"{per_node}: {LAUNCHER_ONE_NODE}; select a topology of at most {per_node} GPUs, or {USE_DYNAMO}"
    )


def _version_refusal(request: SupportRequest) -> str | None:
    version = request.identity.runtime_framework_version
    if version is None:
        return None
    release = release_numbers(version)
    if release is None or release < LAUNCHER_MIN_VERSION:
        why = f"{version!r} is no release number" if release is None else f"the image runs vLLM {version}"
        return (
            f"collection.vllm_producer: aisim cannot collect on this image: {LAUNCHER_STARTS_ON}, and {why}; use "
            f"another image, or {USE_DYNAMO}"
        )
    if request.collection.timing_source == "cuda-event" and not supports_gpu_timing(version):
        first = ".".join(map(str, LAUNCHER_GPU_TIMING_VERSION))
        return (
            f"collection.timing_source: cuda-event cannot be used on vLLM {version}: vLLM times its iterations on the "
            f"GPU from release {first} on; leave timing_source out, or set collection.timing_source: host "
            "(onboard init --timing-source host)"
        )
    return None


def launcher_refusal(request: SupportRequest) -> str | None:
    """Why AISim's vLLM launcher cannot collect this request, or None.

    None too for a request of Dynamo's worker, and for a caller-supplied system, whose timings an external launcher
    collects. A request without an observed vLLM version is accepted (``needs_runtime_version``).
    """
    if request.collection.producer != "aisim":
        return None
    refusal = _probe_refusal(request)
    if refusal is not None or request.system_spec is not None:
        return refusal
    return _model_refusal(request) or node_refusal(request) or _version_refusal(request)


def require_launcher_support(request: SupportRequest) -> None:
    """Refuse a request that AISim's vLLM launcher cannot collect."""
    refusal = launcher_refusal(request)
    if refusal is not None:
        raise ValueError(refusal)
