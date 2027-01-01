# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The guard of the tests that need a real vLLM takes no namesake for vLLM."""

from __future__ import annotations

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.unit.collector import _real_vllm
from tests.unit.collector._real_vllm import REAL_VLLM_REQUIRED, real_vllm_version, require_real_vllm

pytestmark = pytest.mark.unit

TESTS = Path(__file__).resolve().parents[2]
COLLECTOR = TESTS.parent / "collector"
INVENTORY = TESTS.parents[2] / ".github/application-test-inventory.json"


def test_a_stand_in_or_a_directory_named_vllm_is_not_vllm(monkeypatch):
    """What other collector tests and the op-level collector leave in a process that has no vLLM."""
    if real_vllm_version() is not None:
        pytest.skip("vLLM is installed for this interpreter")
    # The guard as it is without a demand of the session: a missing vLLM is a skip.
    monkeypatch.delenv(_real_vllm.ENV_REQUIRE_REAL_VLLM, raising=False)
    # A stand-in in sys.modules. Setting it first makes monkeypatch restore the entry as it was before the test.
    monkeypatch.setitem(sys.modules, "vllm", MagicMock())
    assert real_vllm_version() is None

    # The directory collector/vllm as a namespace package, once collector/ is on the path.
    del sys.modules["vllm"]
    monkeypatch.syspath_prepend(str(COLLECTOR))
    namesake = importlib.import_module("vllm")
    assert getattr(namesake, "__file__", None) is None
    assert not hasattr(namesake, "__version__")
    assert real_vllm_version() is None
    with pytest.raises(pytest.skip.Exception, match=re.escape(REAL_VLLM_REQUIRED)):
        require_real_vllm()


@pytest.mark.parametrize("value", [None, "", "0", "false", "no", "off", "2"])
def test_without_the_demand_a_missing_vllm_is_a_skip(monkeypatch, value):
    """The guard as it was before the variable existed, and with a value that demands nothing."""
    monkeypatch.setattr(_real_vllm, "real_vllm_version", lambda: None)
    monkeypatch.delenv("AISIM_REQUIRE_REAL_VLLM", raising=False)
    if value is not None:
        monkeypatch.setenv("AISIM_REQUIRE_REAL_VLLM", value)

    with pytest.raises(pytest.skip.Exception, match=re.escape(REAL_VLLM_REQUIRED)) as raised:
        require_real_vllm()

    assert raised.value.allow_module_level is True


@pytest.mark.parametrize("value", ["1", "true", " TRUE ", "yes", "on"])
def test_where_vllm_is_demanded_a_missing_vllm_is_a_failure_and_no_skip(monkeypatch, value):
    monkeypatch.setattr(_real_vllm, "real_vllm_version", lambda: None)
    monkeypatch.setenv("AISIM_REQUIRE_REAL_VLLM", value)

    # Both outcomes are caught: a skip that left this test would make the test itself a skip, not a failure.
    with pytest.raises((pytest.fail.Exception, pytest.skip.Exception)) as raised:
        require_real_vllm()

    assert isinstance(raised.value, pytest.fail.Exception)
    assert str(raised.value) == f"{REAL_VLLM_REQUIRED}, and AISIM_REQUIRE_REAL_VLLM demands one"
    assert raised.value.pytrace is False


def test_the_demand_changes_nothing_where_vllm_is_installed(monkeypatch):
    monkeypatch.setattr(_real_vllm, "real_vllm_version", lambda: "0.35.0")
    monkeypatch.setenv("AISIM_REQUIRE_REAL_VLLM", "1")

    assert require_real_vllm() == "0.35.0"


_A_MODULE_THAT_NEEDS_VLLM = """
import pytest

from tests.unit.collector import _real_vllm

_real_vllm.real_vllm_version = lambda: None
_real_vllm.require_real_vllm()


def test_never_collected():
    raise AssertionError("collected although the guard stands at the top of the module")
"""


@pytest.mark.parametrize(("demand", "outcome"), [(None, "skipped"), ("1", "error")])
def test_a_module_whose_guard_stands_at_import_time_is_skipped_or_fails_its_collection(tmp_path, demand, outcome):
    """A pytest run of its own over a module with the guard at its top, in an interpreter where the guard finds
    no vLLM: without the demand the module is a collection skip, with it the run fails."""
    (tmp_path / "test_needs_vllm.py").write_text(_A_MODULE_THAT_NEEDS_VLLM)
    # A configuration file of the inner run's own: its directory is where pytest starts to collect.
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    environ = {name: value for name, value in os.environ.items() if name != "AISIM_REQUIRE_REAL_VLLM"}
    if demand is not None:
        environ["AISIM_REQUIRE_REAL_VLLM"] = demand
    environ["PYTHONPATH"] = os.pathsep.join([str(TESTS.parent), environ.get("PYTHONPATH", "")])
    # The inner run needs no plugin of the environment.
    environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"

    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--noconftest", "-q", "-rs"]
        + ["-c", str(tmp_path / "pytest.ini"), str(tmp_path / "test_needs_vllm.py")],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    summary = done.stdout.strip().splitlines()[-1]
    if outcome == "skipped":
        # pytest's exit status 5: no test was collected.
        assert done.returncode == 5, done.stdout + done.stderr
        assert "1 skipped" in summary
        assert REAL_VLLM_REQUIRED in done.stdout
    else:
        assert done.returncode == 2, done.stdout + done.stderr
        assert "1 error" in summary and "skipped" not in summary
        assert f"{REAL_VLLM_REQUIRED}, and AISIM_REQUIRE_REAL_VLLM demands one" in done.stdout
    assert "never_collected" not in done.stdout


def test_where_vllm_is_installed_the_guard_lets_the_real_package_through():
    """Guarded as every test of the real vLLM is: a skip without vLLM, and a failure where vLLM is demanded."""
    version = require_real_vllm()
    import vllm

    assert version
    assert isinstance(vllm.__version__, str)
    assert vllm.__file__ is not None


def test_the_gpu_test_counts_only_the_compute_processes_its_own_run_left(tmp_path, monkeypatch):
    """The opt-in GPU test of the launcher asserts that a run leaves no process on the GPUs. That check runs
    only where a GPU is, so its rule is held here with a stand-in ``nvidia-smi`` that prints what a file holds:
    a process that was on the GPUs before the run is not the run's."""
    import importlib.util
    import stat

    spec = importlib.util.spec_from_file_location(
        "aisim_vllmbench_gpu_test", TESTS / "e2e/collector/test_fpm_vllmbench_gpu.py"
    )
    gpu_test = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu_test)
    listing = tmp_path / "pids"
    tool = tmp_path / "bin" / "nvidia-smi"
    tool.parent.mkdir()
    tool.write_text(f"#!/bin/sh\ncat {listing}\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{tool.parent}{os.pathsep}{os.environ['PATH']}")

    # A process of someone else is there when the test begins.
    listing.write_text("4242\n")
    before = gpu_test._gpu_processes()
    assert before == {"4242"}
    assert gpu_test._left_on_gpu(before) == set()
    # The run added one and left it.
    listing.write_text("4242\n5151\n")
    assert gpu_test._left_on_gpu(before) == {"5151"}
    # The foreign process ended meanwhile: nothing is left, and nothing is missed.
    listing.write_text("\n")
    assert gpu_test._left_on_gpu(before) == set()
    # Where nvidia-smi could not be asked, before or after, nothing is counted.
    assert gpu_test._left_on_gpu(None) == set()
    tool.write_text("#!/bin/sh\nexit 9\n")
    assert gpu_test._gpu_processes() is None
    assert gpu_test._left_on_gpu(before) == set()


def test_every_module_that_needs_vllm_at_import_time_is_a_declared_ci_collection_skip():
    """Full CI has no vLLM: a module-level skip that the inventory does not expect fails its contracts shard."""
    if not INVENTORY.is_file():
        pytest.skip("the repository's CI inventory is not part of this tree")
    declared = {
        path
        for path, reason in json.loads(INVENTORY.read_text())["optional_collection_skips"].items()
        if reason in REAL_VLLM_REQUIRED
    }
    at_import_time = {
        path.relative_to(TESTS.parent).as_posix()
        for path in TESTS.rglob("test_*.py")
        if re.search(r"^require_real_vllm\(\)", path.read_text(), flags=re.MULTILINE)
    }

    assert at_import_time
    assert declared == at_import_time
