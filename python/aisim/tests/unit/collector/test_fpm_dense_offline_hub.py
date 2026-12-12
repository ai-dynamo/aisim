# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A dense decode cell keeps its regime when an offline engine names the Hub snapshot of the launched model."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from collector.fpm_forward.config import with_kv_warmup_defaults
from collector.fpm_forward.execution_evidence import _matches_pinned_hub_snapshot, _pinned_hub_snapshot_commit
from collector.fpm_forward.planner import _canonical_hash

from .test_fpm_dense_synthetic_kv import _dense_cell, _regimes

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("dynamo_vllm_producer")]

_COMMIT = "c1899de289a04d12100db370d81485cdf75e47ca"
_OTHER_COMMIT = "0" * 40
_DENSE = {"skip:dense_model_content_insensitive"}
_FALLBACK = {"fake_fallback"}


def _snapshot(repository="org/model", commit=_COMMIT, root="/models/hub"):
    return f"{root}/models--{repository.replace('/', '--')}/snapshots/{commit}"


def _offline_cell(tmp_path, *, observed, profile_revision=_COMMIT, launch_revision=None):
    """A dense decode cell launched with the plan's Hub ID whose engine block names ``observed`` as its model."""
    case = _dense_cell(tmp_path / "campaign/cells", native_skip=True)
    plan, _cell, directory, path = case
    overrides: dict = {"K8sConfig": {}}
    plan.generator_config_sha256 = _canonical_hash(with_kv_warmup_defaults(overrides))
    (directory.parent.parent / "generator-overrides.json").write_text(json.dumps(overrides))
    for name in ("fpm_env.sh", "collector-runtime-env.sh"):
        (directory / name).write_text("")
    (directory / "generator-request.json").write_text(json.dumps({"ServiceConfig": {"model_path": plan.model_path}}))
    revision = f" --revision {launch_revision}" if launch_revision is not None else ""
    (directory / "run.sh").write_text(f"engine_command=(python3 -m dynamo.vllm --model {plan.model_path}{revision})\n")
    if profile_revision is not None:
        plan.fpm_profile = SimpleNamespace(model_revision=profile_revision)
        plan.deployment_profile = lambda cell: None
    payload = json.loads(path.read_text())
    payload["engine"]["model"]["model"] = observed
    path.write_text(json.dumps(payload))
    return case


def test_the_hub_snapshot_of_the_launched_model_at_the_pinned_revision_keeps_the_dense_regime(tmp_path):
    assert _regimes(_offline_cell(tmp_path, observed=_snapshot())) == _DENSE


def test_the_launch_revision_alone_pins_the_snapshot(tmp_path):
    case = _offline_cell(tmp_path, observed=_snapshot(), profile_revision=None, launch_revision=_COMMIT)
    assert _regimes(case) == _DENSE


def test_a_snapshot_without_any_pinned_revision_stays_fake_fallback(tmp_path):
    assert _regimes(_offline_cell(tmp_path, observed=_snapshot(), profile_revision=None)) == _FALLBACK


@pytest.mark.parametrize(
    "observed,profile_revision,launch_revision",
    [
        pytest.param(_snapshot(commit=_OTHER_COMMIT), _COMMIT, None, id="another-commit"),
        pytest.param(_snapshot(), "main", None, id="moving-revision-label"),
        pytest.param(_snapshot(), _COMMIT, _OTHER_COMMIT, id="launch-revision-disagrees"),
        pytest.param(_snapshot(repository="org/another-model"), _COMMIT, None, id="another-repository"),
        pytest.param(_snapshot(repository="another-org/model"), _COMMIT, None, id="another-organization"),
        pytest.param(f"/models/hub/model/snapshots/{_COMMIT}", _COMMIT, None, id="no-repository-identity"),
        pytest.param(f"/models/checkpoints/{_COMMIT}", _COMMIT, None, id="local-alias"),
        pytest.param(_snapshot(root="models/hub"), _COMMIT, None, id="relative-path"),
        pytest.param(_snapshot() + "/", _COMMIT, None, id="trailing-separator"),
        pytest.param(_snapshot(root="/models/../hub"), _COMMIT, None, id="parent-segment"),
        pytest.param(None, _COMMIT, None, id="unreported-model"),
    ],
)
def test_any_other_model_identity_stays_fake_fallback(tmp_path, observed, profile_revision, launch_revision):
    case = _offline_cell(
        tmp_path, observed=observed, profile_revision=profile_revision, launch_revision=launch_revision
    )
    assert _regimes(case) == _FALLBACK


def test_a_launch_that_cannot_be_read_stays_fake_fallback(tmp_path):
    case = _offline_cell(tmp_path, observed=_snapshot())
    (case[2] / "run.sh").unlink()
    assert _regimes(case) == _FALLBACK


def test_the_snapshot_commit_is_returned_only_for_the_named_repository_at_every_pin():
    assert _pinned_hub_snapshot_commit("org/model", _snapshot(), {_COMMIT}) == _COMMIT
    assert _pinned_hub_snapshot_commit("org/model", _snapshot(), {_COMMIT, _COMMIT.upper()}) == _COMMIT
    assert _pinned_hub_snapshot_commit("org/model", _snapshot(), set()) is None
    assert _pinned_hub_snapshot_commit("org/model", _snapshot(), {_COMMIT, _OTHER_COMMIT}) is None
    assert _pinned_hub_snapshot_commit("/models/checkpoint", "/models/checkpoint", {_COMMIT}) is None
    assert _pinned_hub_snapshot_commit("org/model", None, {_COMMIT}) is None
    assert _pinned_hub_snapshot_commit(None, _snapshot(), {_COMMIT}) is None


@pytest.mark.parametrize(
    "loaded,native,expected",
    [
        pytest.param(_COMMIT, None, True, id="loaded-config-commit"),
        pytest.param(_OTHER_COMMIT, None, False, id="another-loaded-config-commit"),
        pytest.param(None, None, False, id="no-loaded-config-commit"),
        pytest.param(None, {"model": _snapshot(), "loaded_config_commit_hash": _COMMIT}, True, id="native-worker"),
    ],
)
def test_worker_evidence_still_requires_the_loaded_config_commit(loaded, native, expected):
    model = {"model": _snapshot()}
    if loaded is not None:
        model["loaded_config_commit_hash"] = loaded
    assert _matches_pinned_hub_snapshot("org/model", model, {_COMMIT}, native) is expected
