# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Qwen3.8-Flash-Next (Qwen4ExpForConditionalGeneration) checkpoint configs.

The checkpoints are gated under the Qwen Community License, so the repository
packages none of their configs (src/aisim_core/model_configs has no entry). The
SGLang collectors that build Qwen4-Exp modules read ``config.json`` (and
``hf_quant_config.json`` when the checkpoint ships one) from the Hugging Face
Hub at run time, at the exact revision pinned below, and never their weights:
every collector loads dummy weights. Access needs a token with the license
accepted (``HF_TOKEN``); an already populated Hugging Face cache resolves the
pinned revision offline.

A model path without a pin here raises: the plan names only pinned checkpoints,
and a floating revision could change the module a row measures.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import tempfile

QWEN4EXP_ARCHITECTURE = "Qwen4ExpForConditionalGeneration"

# The checkpoint revisions the Qwen3.8-Flash-Next plan measures (one commit each).
QWEN38_CHECKPOINT_REVISIONS = {
    # H200 serving checkpoint: routed experts FP8 block-128, everything else BF16.
    "Qwen/Qwen3.8-Flash-Next-FP8": "7fb48d708ca6cd8eeed8f4db0433be18af96984f",
    # B200 serving checkpoint: routed experts NVFP4; mtp.* left BF16.
    "RadixArk/Qwen3.8-Flash-Next-NVFP4": "7b719225242aacd3dbd3f9407468c2ee9a9d2594",
    # B300/GB300 serving checkpoint: routed experts NVFP4, MTP experts FP8 block.
    "nvidia/Qwen3.8-Flash-Next-NVFP4": "fc694b54fb0174e0913e6adf86691ef85a4ead47",
}

_OPTIONAL_FILES = ("hf_quant_config.json",)
# huggingface_hub's "no such file at this revision" errors across its releases.
_MISSING_FILE_ERRORS = ("EntryNotFoundError", "RemoteEntryNotFoundError", "LocalEntryNotFoundError")


def pinned_revision(model_path: str) -> str:
    try:
        return QWEN38_CHECKPOINT_REVISIONS[model_path]
    except KeyError:
        raise ValueError(
            f"{model_path!r} is not a pinned Qwen3.8-Flash-Next checkpoint "
            f"(collector/sglang/qwen38_checkpoints.py pins {sorted(QWEN38_CHECKPOINT_REVISIONS)})"
        ) from None


def checkpoint_config_dir(model_path: str) -> str:
    """The local snapshot directory holding the pinned checkpoint's config files."""
    revision = pinned_revision(model_path)
    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(repo_id=model_path, filename="config.json", revision=revision)
    for filename in _OPTIONAL_FILES:
        try:
            hf_hub_download(repo_id=model_path, filename=filename, revision=revision)
        except Exception as error:  # the checkpoint ships no such file
            if type(error).__name__ not in _MISSING_FILE_ERRORS:
                raise
    return os.path.dirname(config_path)


def checkpoint_config(model_path: str) -> dict:
    """The pinned checkpoint's full ``config.json``."""
    with open(os.path.join(checkpoint_config_dir(model_path), "config.json")) as f:
        config = json.load(f)
    if config.get("architectures") != [QWEN4EXP_ARCHITECTURE]:
        raise ValueError(
            f"{model_path}@{pinned_revision(model_path)} declares architectures={config.get('architectures')!r}; "
            f"expected [{QWEN4EXP_ARCHITECTURE!r}]"
        )
    return config


def text_config(config: dict) -> dict:
    """The Qwen4-Exp text config (nested ``text_config``, as configs/qwen4_exp.py:137-163 reads it)."""
    return config.get("text_config") or config


def write_patched_checkpoint_dir(model_path: str, text_overrides: dict, tag: str) -> str:
    """A temporary model directory with the pinned config and these ``text_config`` overrides.

    Only config files are copied (the collectors load dummy weights). The overrides
    are written into the nested text config, the one SGLang builds the decoder from
    (configs/qwen4_exp.py:158-163); every other field stays checkpoint-verbatim.
    """
    source_dir = checkpoint_config_dir(model_path)
    config = checkpoint_config(model_path)
    nested = config.get("text_config")
    if not isinstance(nested, dict):
        raise ValueError(f"{model_path} has no nested text_config")
    nested.update(text_overrides)

    target_dir = tempfile.mkdtemp(prefix=f"aic_qwen38_{tag}_{model_path}_".replace("/", "_"))
    # SGLang keeps the model path on the runner for the worker's lifetime.
    atexit.register(shutil.rmtree, target_dir, ignore_errors=True)
    with open(os.path.join(target_dir, "config.json"), "w") as f:
        json.dump(config, f)
    for filename in _OPTIONAL_FILES:
        source = os.path.join(source_dir, filename)
        if os.path.exists(source):
            with open(source) as src, open(os.path.join(target_dir, filename), "w") as dst:
                dst.write(src.read())
    return target_dir
