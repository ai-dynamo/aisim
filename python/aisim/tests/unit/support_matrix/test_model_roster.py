# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv
from pathlib import Path

import pytest
from tools.support_matrix.support_matrix import SupportMatrix

from aisim_core.sdk import common
from aisim_core.sdk.utils import get_model_config_from_model_path

pytestmark = pytest.mark.unit

FPE_SUPPORT_MATRIX_ROOT = Path(__file__).resolve().parents[3] / "src" / "aisim_core" / "systems" / "fpe_support_matrix"

QWEN3_VL_MODELS = (
    "Qwen/Qwen3-VL-2B-Instruct",
    "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "Qwen/Qwen3-VL-32B-Instruct",
    "Qwen/Qwen3-VL-32B-Thinking",
    "Qwen/Qwen3-VL-235B-A22B-Instruct",
)


def test_qwen3_vl_acceptance_list_covers_the_default_roster():
    roster_variants = {model for model in common.SupportMatrixHFModels if model.startswith("Qwen/Qwen3-VL-")}

    assert roster_variants == set(QWEN3_VL_MODELS)


@pytest.mark.parametrize("model", QWEN3_VL_MODELS)
def test_default_qwen3_vl_variants_have_encoder_implementations(model):
    model_config = get_model_config_from_model_path(model)

    assert model_config["raw_config"]["vision_config"]
    assert isinstance(model_config["extra_params"], common.VisionEncoderConfig)


def test_retired_models_are_excluded_only_from_default_matrix_generation():
    assert common.RetiredSupportMatrixHFModels
    assert common.RetiredSupportMatrixHFModels <= common.DefaultHFModels
    assert common.RetiredSupportMatrixHFModels.isdisjoint(common.SupportMatrixHFModels)
    assert common.SupportMatrixHFModels | common.RetiredSupportMatrixHFModels == common.DefaultHFModels

    matrix = SupportMatrix.__new__(SupportMatrix)
    assert matrix.get_models() == common.SupportMatrixHFModels


def test_retired_models_are_absent_from_checked_in_support_matrix():
    checked_in_models = set()
    for path in FPE_SUPPORT_MATRIX_ROOT.glob("*.csv"):
        with path.open(encoding="utf-8", newline="") as f:
            checked_in_models.update(row["HuggingFaceID"] for row in csv.DictReader(f))

    assert checked_in_models
    assert common.RetiredSupportMatrixHFModels.isdisjoint(checked_in_models)


@pytest.mark.parametrize("model", sorted(common.RetiredSupportMatrixHFModels))
def test_retired_matrix_models_keep_bundled_offline_configs(model, monkeypatch):
    def fail_network(*_args, **_kwargs):
        raise AssertionError("retired bundled model unexpectedly attempted a network download")

    monkeypatch.setattr("aisim_core.sdk.utils._download_hf_config", fail_network)
    get_model_config_from_model_path.cache_clear()

    try:
        model_config = get_model_config_from_model_path(model)
        assert model_config["architecture"] in common.ARCHITECTURE_TO_MODEL_FAMILY
    finally:
        get_model_config_from_model_path.cache_clear()
