# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of ``runtime/vllmbench_preflight.py``, the preflight of the vLLM self-benchmark. No GPU, no engine.

The file has two parts.

Without vLLM
    Everything that stands in for vLLM is FAKE and is named so. ``fake_world`` puts a FAKE ``vllm`` package tree
    into ``sys.modules``, built from the seam rows themselves: every module a row names, holding the name as
    the kind the row gives. It also puts FAKE modules in the place of the benchmark modules that import vLLM
    (the scheduler, the worker and what they import), holding the names the preflight looks up. The launcher
    and what it imports are the real ones; they need no vLLM at import. A test then takes
    one thing away and reads what the preflight says. Like the module under test, the tests type no vLLM name
    of their own apart from the root package.

    Three tests read the source of the benchmark's modules instead: every vLLM name a module imports must have
    a seam row, so that a row cannot be forgotten when an import is added, and the keyword arguments the
    scheduler lists for the vLLM classes it builds by hand are the ones its calls pass.

With vLLM
    Guarded with ``require_real_vllm()``: the preflight against the installed vLLM, with the real
    scheduler and worker modules, in this process and as the shipped file started in a process of its
    own.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from tests.unit.collector._real_vllm import require_real_vllm

RUNTIME = Path(__file__).resolve().parents[3] / "collector/fpm_forward/runtime"
# The pod holds the runtime files flat in one directory and imports them by their plain names. The directory
# goes to the END of the path so that it shadows nothing.
if str(RUNTIME) not in sys.path:
    sys.path.append(str(RUNTIME))

import vllmbench_launcher as launcher
import vllmbench_points as points_module
import vllmbench_preflight as preflight
import vllmbench_rules as rules
import vllmbench_timing as timing

pytestmark = pytest.mark.unit

MODULE_PATH = RUNTIME / "vllmbench_preflight.py"
SCHEDULER_PATH = RUNTIME / "vllmbench_scheduler.py"

# The benchmark modules that import vLLM, torch or msgspec at module level. The tests without vLLM put FAKE modules in
# their place.
HEAVY_MODULES = [
    "vllmbench_fpm",
    "vllmbench_kv_groups",
    "vllmbench_scheduler",
    "vllmbench_sync",
    "vllmbench_types",
    "vllmbench_worker",
]

ALWAYS_ROWS = [
    *preflight.RUNTIME_SEAM_NAMES,
    *launcher.VLLM_SEAM_NAMES,
]
GPU_TIMING_ROWS = [
    *preflight.RUNTIME_GPU_TIMING_SEAM_NAMES,
    *launcher.VLLM_GPU_TIMING_SEAM_NAMES,
]
ALL_ROWS = [*ALWAYS_ROWS, *GPU_TIMING_ROWS]
ROOT_PACKAGE = "vllm"


# ---------------------------------------------------------------------------------------------------------------
# The FAKE world
# ---------------------------------------------------------------------------------------------------------------


def _fake_module(modules: dict, name: str) -> types.ModuleType:
    """The FAKE module ``name`` of ``modules``, made with its parent packages when it is not there yet."""
    if name not in modules:
        modules[name] = types.ModuleType(name)
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(_fake_module(modules, parent), child, modules[name])
    return modules[name]


# The kinds of rows that name a member of a class, and the ones among them that name a dataclass field.
MEMBER_KINDS = ("attribute", "field", "optional_field", "instance_attribute")
FIELD_KINDS = ("field", "optional_field")


def _fake_owner(
    module: types.ModuleType,
    owner_name: str,
    fields: list[str],
    attributes: list[str],
    instance_attributes: list[str] | tuple[str, ...] = (),
    required_fields: list[str] | tuple[str, ...] = (),
) -> None:
    """A FAKE class of a FAKE module: a dataclass with ``fields`` and with ``attributes`` as plain attributes.

    Every field has a default but those of ``required_fields``. ``instance_attributes`` are set by an
    ``__init__`` of the class's own, as vLLM's request class sets its token lists: the class does not hold them.
    """
    # A dataclass takes its fields without a default first.
    fields = [
        *(field for field in fields if field in required_fields),
        *(f for f in fields if f not in required_fields),
    ]
    namespace: dict = {"__annotations__": dict.fromkeys(fields, object)}
    namespace.update(dict.fromkeys(field for field in fields if field not in required_fields))
    namespace.update({attribute: (lambda *args, **kwargs: None) for attribute in attributes})
    if instance_attributes:
        source = "def __init__(self):\n" + "".join(f"    self.{name} = None\n" for name in instance_attributes)
        scope: dict = {}
        exec(source, scope)
        # A dataclass keeps an ``__init__`` its class defines.
        namespace["__init__"] = scope["__init__"]
    owner = dataclasses.dataclass(type(owner_name, (), namespace))
    owner.__module__ = module.__name__
    owner.__fake_instance_attributes__ = tuple(instance_attributes)
    setattr(module, owner_name, owner)


def _fake_tree(rows: list[tuple[str, str, str]], version: str) -> dict:
    """A FAKE package tree that holds every name of ``rows`` as the kind its row gives."""
    modules: dict = {}
    members: dict[tuple[str, str], dict[str, list[str]]] = {}
    for module_name, name, kind in rows:
        module = _fake_module(modules, module_name)
        if kind == "name":
            setattr(module, name, object() if name != "__version__" else version)
        elif kind == "class":
            members.setdefault((module_name, name), {member_kind: [] for member_kind in MEMBER_KINDS})
        else:
            owner, _, member = name.partition(".")
            members.setdefault((module_name, owner), {member_kind: [] for member_kind in MEMBER_KINDS})[kind].append(
                member
            )
    for (module_name, owner), parts in members.items():
        _fake_owner(
            modules[module_name],
            owner,
            [*parts["field"], *parts["optional_field"]],
            parts["attribute"],
            parts["instance_attribute"],
        )
    _fake_module(modules, ROOT_PACKAGE).__version__ = version
    return modules


def _fake_benchmark_modules() -> dict:
    """FAKE modules in the place of the benchmark modules that import vLLM, with the names of ``REQUIRED_NAMES``."""
    modules = {name: types.ModuleType(name) for name in HEAVY_MODULES}
    members: dict[tuple[str, str], list[str]] = {}
    for module_name, name, kind in preflight.REQUIRED_NAMES:
        if module_name not in modules:
            continue
        if kind == "name":
            setattr(modules[module_name], name, lambda *args, **kwargs: None)
        elif kind == "class":
            members.setdefault((module_name, name), [])
        else:
            owner, _, member = name.partition(".")
            members.setdefault((module_name, owner), []).append(member)
    for (module_name, owner), attributes in members.items():
        _fake_owner(modules[module_name], owner, [], attributes)
    return modules


class FakeWorld:
    """The FAKE vLLM and the FAKE benchmark modules of one test, installed in ``sys.modules``."""

    def __init__(self, monkeypatch, version: str = "0.35.0", rows: list | None = None) -> None:
        self._monkeypatch = monkeypatch
        self.vllm = _fake_tree(ALL_ROWS if rows is None else rows, version)
        self.benchmark = _fake_benchmark_modules()
        for name in [name for name in sys.modules if name == ROOT_PACKAGE or name.startswith(f"{ROOT_PACKAGE}.")]:
            monkeypatch.delitem(sys.modules, name)
        for name, module in {**self.vllm, **self.benchmark}.items():
            monkeypatch.setitem(sys.modules, name, module)

    def remove(self, module_name: str, name: str, kind: str) -> None:
        """Take what one row names out of the FAKE tree."""
        module = self.vllm[module_name]
        owner_name, _, member = name.partition(".")
        if kind in ("name", "class"):
            delattr(module, name)
        elif kind == "attribute":
            delattr(getattr(module, owner_name), member)
        else:
            self.rebuild(module_name, owner_name, without=member)

    def rebuild(self, module_name: str, owner_name: str, *, without: str | None = None, required: str | None = None):
        """Make a FAKE class again, without one field or instance attribute, or with one field that has no default."""
        module = self.vllm[module_name]
        owner = getattr(module, owner_name)
        fields = [field.name for field in dataclasses.fields(owner) if field.name != without]
        attributes = [key for key, value in vars(owner).items() if callable(value) and not key.startswith("__")]
        instance_attributes = [name for name in owner.__fake_instance_attributes__ if name != without]
        _fake_owner(module, owner_name, fields, attributes, instance_attributes, [required] if required else ())

    def forbid(self, module_name: str) -> None:
        """Make the import of one module raise ImportError."""
        self._monkeypatch.setitem(sys.modules, module_name, None)


@pytest.fixture
def fake_world(monkeypatch):
    return FakeWorld(monkeypatch)


@pytest.fixture(scope="session")
def requests(tmp_path_factory):
    """Write a request and return its path."""
    folder = tmp_path_factory.mktemp("requests")

    def write(clock: str = "auto", options: dict | None = None) -> str:
        document = {
            "schema": "aisim.selfbench.request",
            "schema_version": 1,
            "run": {"cell_id": "cell", "plan_sha256": "a" * 64, "attempt_id": "attempt-0"},
            "target": {
                "backend": "vllm",
                "backend_version": "0.35.0",
                "model": {"path": "/m", "served_name": "m", "revision": None, "has_expert_layers": False},
                "layout": {"tp": 1, "pp": 1, "dp": 1, "cp": 1, "moe_tp": 1, "moe_ep": 1, "nodes": 1},
            },
            "engine": {"kv_cache_dtype": "auto", "options": options or {}},
            "workload": {"phases": ["decode"]},
            "measurement": {"clock": clock},
        }
        path = folder / f"request-{len(list(folder.iterdir()))}.json"
        path.write_text(json.dumps(document))
        return str(path)

    return write


@pytest.fixture
def run(requests):
    def checks(clock: str = "auto", options: dict | None = None) -> dict:
        return preflight.run_checks(["--request", requests(clock, options)])

    return checks


# ---------------------------------------------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rows",
    [
        preflight.REQUIRED_NAMES,
        preflight.RUNTIME_SEAM_NAMES,
        preflight.RUNTIME_GPU_TIMING_SEAM_NAMES,
        launcher.VLLM_SEAM_NAMES,
        launcher.VLLM_GPU_TIMING_SEAM_NAMES,
    ],
    ids=["required", "runtime", "runtime-gpu-timing", "launcher", "launcher-gpu-timing"],
)
def test_every_row_is_a_module_a_name_and_a_known_kind_and_no_row_is_there_twice(rows):
    assert isinstance(rows, tuple) and rows
    for row in rows:
        assert isinstance(row, tuple) and len(row) == 3
        module_name, name, kind = row
        assert all(isinstance(part, str) and part for part in row)
        assert kind in preflight._KIND_PROBLEMS
        assert ("." in name) is (kind in MEMBER_KINDS), row
    assert len(set(rows)) == len(rows)
    # One row for one name: a field is not looked up as a field and again as a field with a default.
    assert len({(module_name, name) for module_name, name, _ in rows}) == len(rows)


def test_the_rows_of_vllm_name_modules_of_vllm_and_the_required_names_modules_of_the_benchmark():
    assert all(module_name.split(".")[0] == ROOT_PACKAGE for module_name, _, _ in ALL_ROWS)
    assert all(module_name in preflight.REQUIRED_MODULES for module_name, _, _ in preflight.REQUIRED_NAMES)
    assert {path.rpartition(".")[0] for path in _class_paths()} <= set(preflight.REQUIRED_MODULES)
    for path in _class_paths():
        module_name, _, name = path.rpartition(".")
        assert (module_name, name, "class") in preflight.REQUIRED_NAMES, path


def _class_paths() -> list[str]:
    """The classes vLLM resolves by the qualified names the launcher hands it."""
    return [
        points_module.BENCHMARK_SCHEDULER,
        points_module.BENCHMARK_WORKER_EXTENSION,
        points_module.RANDOM_KDA_WORKER,
    ]


def _vllm_imports(path: Path, *, everywhere: bool) -> set[tuple[str, str]]:
    """The ``(module, name)`` pairs a file imports from vLLM with ``from ... import``.

    ``everywhere`` takes the imports of every depth. Without it only the statements of the module body count:
    those run whenever the module is imported, while an import under ``try`` or ``if TYPE_CHECKING`` may fail
    or never run.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = ast.walk(tree) if everywhere else tree.body
    found = set()
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == ROOT_PACKAGE:
            found.update((node.module, alias.name) for alias in node.names)
    return found


def _rows_that_cover(pair: tuple[str, str], rows: list) -> list:
    module_name, name = pair
    return [row for row in rows if row[0] == module_name and row[1].partition(".")[0] == name]


@pytest.mark.parametrize("module", HEAVY_MODULES)
def test_every_vllm_name_a_benchmark_module_imports_at_module_level_has_a_seam_row(module):
    """A row that is missing here is a name the preflight would not look up before the engine is started."""
    imported = _vllm_imports(RUNTIME / f"{module}.py", everywhere=False)

    missing = sorted(pair for pair in imported if not _rows_that_cover(pair, list(preflight.RUNTIME_SEAM_NAMES)))

    assert missing == []


def test_every_method_the_scheduler_calls_on_its_parent_and_on_the_kv_cache_has_a_seam_row():
    """One that is gone would fail a hand-built step, or the end of the run after its whole sweep."""
    tree = ast.parse(SCHEDULER_PATH.read_text(encoding="utf-8"))
    (scheduler,) = (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "VllmBenchScheduler")
    own = {node.name for node in scheduler.body if isinstance(node, ast.FunctionDef)}
    owners = {
        "super()": "AsyncScheduler",
        "self": "AsyncScheduler",
        "self.kv_cache_manager": "KVCacheManager",
        "manager": "KVCacheManager",
        "self.kv_cache_manager.block_pool": "BlockPool",
        "manager.block_pool": "BlockPool",
        "block_pool": "BlockPool",
    }
    called = set()
    for node in ast.walk(scheduler):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            receiver = ast.unparse(node.func.value)
            if receiver in owners and not (receiver == "self" and node.func.attr in own):
                called.add(f"{owners[receiver]}.{node.func.attr}")

    assert {name.partition(".")[0] for name in called} == set(owners.values())
    rows = {name for _module, name, _kind in ALL_ROWS}
    assert sorted(called - rows - {"AsyncScheduler.__init__"}) == []


def test_every_vllm_name_the_launcher_imports_has_a_seam_row_of_its_own():
    imported = _vllm_imports(RUNTIME / "vllmbench_launcher.py", everywhere=True)
    rows = [*launcher.VLLM_SEAM_NAMES, *launcher.VLLM_GPU_TIMING_SEAM_NAMES]

    assert imported
    assert sorted(pair for pair in imported if not _rows_that_cover(pair, rows)) == []


def test_the_call_that_reaches_every_data_parallel_engine_is_a_row():
    """The public ``collective_rpc`` of ``AsyncLLM`` answers for the first data-parallel engine only."""
    rows = {name: (module, kind) for module, name, kind in launcher.VLLM_SEAM_NAMES}

    assert rows["AsyncMPClient.call_utility_all_async"] == ("vllm.v1.engine.core_client", "attribute")
    assert rows[f"EngineCore.{launcher.PROBE_UTILITY}"] == ("vllm.v1.engine.core", "attribute")
    assert rows["AsyncLLM.engine_core"] == ("vllm.v1.engine.async_llm", "instance_attribute")
    assert ("vllmbench_worker", f"FpmBenchmarkWorkerExtension.{launcher.PROBE_METHOD}", "attribute") in (
        preflight.REQUIRED_NAMES
    )
    assert "AsyncLLM.collective_rpc" not in rows


def test_the_modules_are_the_files_of_the_two_families():
    """A module that is missing here is imported all the same when it is staged, but nobody notices when it is not."""
    files = {path.stem for pattern in preflight.MODULE_PATTERNS for path in RUNTIME.glob(pattern)}
    assert set(preflight.REQUIRED_MODULES) == files - {"vllmbench_preflight", "selfbench_api"}


HAND_BUILT_OWNERS = ("SchedulerOutput", "NewRequestData", "CachedRequestData")


def _module_value(tree: ast.Module, name: str) -> ast.expr:
    """The value a module assigns to ``name`` in its body, once."""
    values = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]
    assert len(values) == 1, name
    return values[0]


def test_the_hand_built_fields_of_the_scheduler_are_what_its_construction_sites_pass():
    """The lists the preflight holds against vLLM's classes are read from the scheduler's source here and
    compared with the calls that build those classes, so that a keyword added to or taken from a call cannot
    leave the lists behind."""
    tree = ast.parse(SCHEDULER_PATH.read_text(encoding="utf-8"))
    constant = _module_value(tree, "HAND_BUILT_FIELDS")
    assert isinstance(constant, ast.Dict)
    assert tuple(ast.literal_eval(key) for key in constant.keys) == HAND_BUILT_OWNERS
    resume_fields = ast.literal_eval(_module_value(tree, "_V1_RESUME_FIELDS"))

    calls: dict[str, list[ast.Call]] = {owner: [] for owner in HAND_BUILT_OWNERS}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in calls:
            calls[node.func.id].append(node)

    for key, value in zip(constant.keys, constant.values, strict=True):
        owner = ast.literal_eval(key)
        assert isinstance(value, ast.Tuple)
        listed = [element.value for element in value.elts if isinstance(element, ast.Constant)]
        conditional = [element for element in value.elts if isinstance(element, ast.Starred)]
        assert len(listed) + len(conditional) == len(value.elts) and len(set(listed)) == len(listed)
        sites = calls[owner]
        # Every object is built by keyword, and the list is what every site passes: a field that one site
        # leaves out is one vLLM must have a default for.
        assert sites and not any(site.args for site in sites), owner
        passed = [{keyword.arg for keyword in site.keywords if keyword.arg is not None} for site in sites]
        assert set.intersection(*passed) == set(listed), owner
        # A keyword that only some sites pass is not in the list, so the row of the list does not look it up.
        # It has a row of its own in the rows that are always looked up: a field, for the sites that pass
        # it, with a default, for the sites that leave it out.
        for keyword in sorted(set.union(*passed) - set(listed)):
            row = ("vllm.v1.core.sched.output", f"{owner}.{keyword}", "optional_field")
            assert row in preflight.RUNTIME_SEAM_NAMES, row
        # What a site passes only where the installed vLLM has the fields is spread from a dict there.
        spread = [keyword for site in sites for keyword in site.keywords if keyword.arg is None]
        assert len(conditional) == len(spread) == (owner == "CachedRequestData"), owner

    # That dict has the fields of the conditional part.
    dicts = [
        tuple(getattr(key, "value", None) for key in node.keys) for node in ast.walk(tree) if isinstance(node, ast.Dict)
    ]
    assert resume_fields in dicts

    # The rows the preflight reads are made from the constant and from nothing else.
    rows = ast.unparse(_module_value(tree, "VLLM_SEAM_NAMES"))
    assert "HAND_BUILT_FIELDS.items()" in rows and "'hand_built'" in rows


def test_the_module_needs_the_standard_library_only_at_import(tmp_path):
    program = (
        "import sys; sys.path.append(sys.argv[1]); import vllmbench_preflight; "
        "assert not [name for name in sys.modules if name.split('.')[0] == 'vllm'], sys.modules; print('imported')"
    )

    done = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", program, str(RUNTIME)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert (done.returncode, done.stdout.strip(), done.stderr) == (0, "imported", "")


# ---------------------------------------------------------------------------------------------------------------
# The checks, in a FAKE world
# ---------------------------------------------------------------------------------------------------------------


def test_a_complete_image_passes_and_the_audit_names_everything_that_was_looked_up(fake_world, run):
    audit = run()

    assert audit["status"] == "passed"
    assert audit["failures"] == []
    assert audit["schema_version"] == 1
    assert audit["runtime_contract"] == "vllmbench_launcher_seam_v2"
    assert audit["runtime_modules"][: len(preflight.REQUIRED_MODULES)] == list(preflight.REQUIRED_MODULES)
    assert "vllmbench_preflight" not in audit["runtime_modules"]
    assert (audit["vllm_version"], audit["vllm_version_tested"], audit["tested_versions"]) == (
        "0.35.0",
        "0.35.0" in rules.TESTED_RELEASES,
        list(rules.TESTED_RELEASES),
    )
    assert audit["minimum_version"] == "0.33.0"
    assert audit["gpu_timing"] == {"requested": "auto", "available": True, "reason": None}
    looked_up = [(row["module"], row["name"], row["kind"]) for row in audit["seam_names"]]
    assert looked_up == [*preflight.REQUIRED_NAMES, *ALWAYS_ROWS, *GPU_TIMING_ROWS]
    assert all(row["found"] for row in audit["seam_names"])
    sources = [row["source"] for row in audit["seam_names"]]
    assert sorted(set(sources)) == [
        "vllmbench_launcher.VLLM_GPU_TIMING_SEAM_NAMES",
        "vllmbench_launcher.VLLM_SEAM_NAMES",
        "vllmbench_preflight.REQUIRED_NAMES",
        "vllmbench_preflight.RUNTIME_GPU_TIMING_SEAM_NAMES",
        "vllmbench_preflight.RUNTIME_SEAM_NAMES",
    ]
    json.dumps(audit)


@pytest.mark.parametrize("row", ALWAYS_ROWS, ids=lambda row: f"{row[0]}:{row[1]}")
def test_a_name_that_is_gone_fails_and_names_its_row(fake_world, row, run):
    module_name, name, kind = row
    fake_world.remove(module_name, name, kind)

    audit = run()

    assert audit["status"] == "failed"
    assert [failure for failure in audit["failures"] if failure.startswith(f"{module_name}: {kind} {name} is missing")]
    # Everything else is still looked up: one start reports everything that is wrong with an image. Without a
    # version nothing says whether the release has GPU timing, so its names are then left out.
    without_version = row == (ROOT_PACKAGE, "__version__", "name")
    expected = len(preflight.REQUIRED_NAMES) + len(ALWAYS_ROWS if without_version else ALL_ROWS)
    assert len(audit["seam_names"]) == expected
    assert not [
        record
        for record in audit["seam_names"]
        if (record["module"], record["name"]) == (module_name, name) and record["found"]
    ]


@pytest.mark.parametrize("row", GPU_TIMING_ROWS, ids=lambda row: f"{row[0]}:{row[1]}")
def test_a_gpu_timing_name_that_is_gone_fails_on_a_release_that_has_gpu_timing(monkeypatch, row, run):
    world = FakeWorld(monkeypatch, version="0.35.0")
    world.remove(*row)

    audit = run()

    assert audit["status"] == "failed"
    assert audit["gpu_timing"] == {"requested": "auto", "available": False, "reason": "names_missing"}
    assert any(row[1].partition(".")[0] in failure for failure in audit["failures"])


def test_a_release_without_gpu_timing_passes_on_the_host_clock_and_its_gpu_names_are_not_looked_up(monkeypatch, run):
    FakeWorld(monkeypatch, version="0.34.0", rows=ALWAYS_ROWS)

    audit = run()

    assert audit["status"] == "passed"
    assert audit["gpu_timing"] == {"requested": "auto", "available": False, "reason": "vllm_version_below_0.35.0"}
    assert audit["vllm_version"] == "0.34.0"
    assert len(audit["seam_names"]) == len(preflight.REQUIRED_NAMES) + len(ALWAYS_ROWS)


def test_a_request_for_the_gpu_clock_fails_on_a_release_without_it(monkeypatch, run):
    FakeWorld(monkeypatch, version="0.34.0", rows=ALWAYS_ROWS)

    audit = run("gpu")

    assert audit["status"] == "failed"
    assert audit["failures"] == [
        "the request asks for the gpu clock, and vLLM 0.34.0 has none: vllm_version_below_0.35.0"
    ]
    assert audit["gpu_timing"]["requested"] == "gpu"


@pytest.mark.parametrize(
    ("clock", "available", "reason"),
    [("auto", True, None), ("gpu", True, None), ("host", False, "disabled_by_flag")],
)
def test_the_clock_of_the_request_decides_which_names_are_looked_up(fake_world, run, clock, available, reason):
    audit = run(clock)

    assert audit["status"] == "passed"
    assert audit["gpu_timing"] == {"requested": clock, "available": available, "reason": reason}
    # On the host clock the GPU-timing names are not needed and not looked up.
    expected = len(preflight.REQUIRED_NAMES) + len(ALWAYS_ROWS) + (len(GPU_TIMING_ROWS) if available else 0)
    assert len(audit["seam_names"]) == expected


def test_a_command_without_a_request_or_with_a_broken_one_fails(fake_world, tmp_path):
    usage = "usage: vllmbench_preflight.py --request <request file>"
    for argv in ([], ["--request"], ["--benchmark-timing-source", "host"], ["--request", "a", "--"]):
        assert preflight.run_checks(argv)["failures"] == [usage]

    path = tmp_path / "request.json"
    [failure] = preflight.run_checks(["--request", str(path)])["failures"]
    assert failure.startswith(f"cannot read the request {path}: FileNotFoundError")
    path.write_text("{}")
    audit = preflight.run_checks(["--request", str(path)])
    [failure] = audit["failures"]
    assert failure.startswith(f"cannot read the request {path}: ValueError")
    # Everything else is still looked up, as for a request that leaves the clock open.
    assert audit["gpu_timing"]["requested"] == "auto"
    assert len(audit["seam_names"]) == len(preflight.REQUIRED_NAMES) + len(ALL_ROWS)


@pytest.mark.parametrize("observer", rules.OBSERVERS)
def test_the_classes_of_an_observer_are_looked_up_when_the_request_names_one(fake_world, run, monkeypatch, observer):
    rows = [(*path.rpartition(".")[::2], "class") for path in rules.OBSERVERS[observer]]
    for module_name, name, _kind in rows:
        module = types.ModuleType(module_name)
        setattr(module, name, type(name, (), {}))
        monkeypatch.setitem(sys.modules, module_name, module)
    options = {"vllm": {"observer": observer}}

    audit = run(options=options)
    found = [row for row in audit["seam_names"] if row["source"] == "vllmbench_rules.OBSERVERS"]
    assert audit["failures"] == []
    assert [(row["module"], row["name"], row["kind"]) for row in found] == rows

    monkeypatch.setitem(sys.modules, "fpm_memory_worker", None)
    assert any(failure.startswith("cannot import fpm_memory_worker: ") for failure in run(options=options)["failures"])
    assert run()["failures"] == []


@pytest.mark.parametrize(
    ("version", "failure"),
    [
        ("0.35.0", None),
        ("0.34.0", None),
        ("0.36.2", None),
        ("0.33.0", None),
        ("0.32.4", "vLLM 0.32.4 is older than 0.33.0, the oldest release the benchmark supports"),
        ("dev", "vLLM dev is no release: the benchmark needs 0.33.0 or later"),
    ],
)
def test_the_version_is_held_against_the_supported_and_the_tested_releases(monkeypatch, run, version, failure):
    monkeypatch.setattr(rules, "TESTED_RELEASES", ("0.35.0",))
    FakeWorld(monkeypatch, version=version, rows=ALL_ROWS if version >= "0.35" and failure is None else ALWAYS_ROWS)

    audit = run()

    assert audit["vllm_version_tested"] is (version == "0.35.0")
    assert audit["failures"] == ([] if failure is None else [failure])


def test_a_vllm_without_a_version_fails(fake_world, run):
    del fake_world.vllm[ROOT_PACKAGE].__version__

    audit = run()

    assert audit["vllm_version"] is None
    assert any(failure.startswith("cannot read the vLLM version: AttributeError") for failure in audit["failures"])
    assert audit["gpu_timing"]["available"] is False


@pytest.mark.parametrize("module", ["vllmbench_scheduler", "vllmbench_worker", "vllmbench_types"])
def test_a_benchmark_module_that_does_not_import_fails_once_and_the_rest_is_still_checked(fake_world, module, run):
    fake_world.forbid(module)

    audit = run()

    assert audit["status"] == "failed"
    assert sum(failure.startswith(f"cannot import {module}: ") for failure in audit["failures"]) == 1
    assert len(audit["seam_names"]) == len(preflight.REQUIRED_NAMES) + len(ALL_ROWS)
    lost = [row for row in audit["seam_names"] if row["module"] == module]
    assert not any(row["found"] for row in lost)
    assert all(row["found"] for row in audit["seam_names"] if row["module"] != module)


def test_a_module_that_ends_the_interpreter_at_import_is_a_failure_not_an_exit(fake_world, monkeypatch, tmp_path, run):
    """A module that calls ``sys.exit(0)`` while it is imported must not end the preflight as passed."""
    (tmp_path / "vllmbench_exits.py").write_text("import sys\nsys.exit(0)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(
        preflight, "_runtime_module_names", lambda directory: [*preflight.REQUIRED_MODULES, "vllmbench_exits"]
    )
    monkeypatch.delitem(sys.modules, "vllmbench_exits", raising=False)

    audit = run()

    assert audit["failures"] == ["cannot import vllmbench_exits: SystemExit: 0"]


@pytest.mark.parametrize("row", preflight.REQUIRED_NAMES, ids=lambda row: f"{row[0]}:{row[1]}")
def test_a_name_of_the_benchmark_that_is_gone_fails(fake_world, monkeypatch, row, run):
    module_name, name, kind = row
    owner_name, _, member = name.partition(".")
    if module_name in fake_world.benchmark:
        module = fake_world.benchmark[module_name]
        if kind == "attribute":
            delattr(getattr(module, owner_name), member)
        else:
            delattr(module, name)
    else:
        # A real module of the benchmark: a FAKE copy without the name takes its place.
        real = sys.modules[module_name]
        copy = types.ModuleType(module_name)
        copy.__dict__.update({key: value for key, value in vars(real).items() if key != name})
        monkeypatch.setitem(sys.modules, module_name, copy)

    audit = run()

    assert audit["status"] == "failed"
    assert any(failure.startswith(f"{module_name}: {kind} {name} is missing") for failure in audit["failures"])


def test_a_scheduler_that_is_not_a_class_fails(fake_world, run):
    fake_world.benchmark["vllmbench_scheduler"].VllmBenchScheduler = "vllmbench_scheduler.VllmBenchScheduler"

    audit = run()

    assert audit["failures"] == ["vllmbench_scheduler: class VllmBenchScheduler is not a class"]


@pytest.mark.parametrize(
    ("rows", "failure"),
    [
        ((), "vllmbench_launcher.VLLM_SEAM_NAMES is not a tuple of rows"),
        ([("vllm", "__version__", "name")], "vllmbench_launcher.VLLM_SEAM_NAMES is not a tuple of rows"),
        (
            (("vllm", "__version__"),),
            "vllmbench_launcher.VLLM_SEAM_NAMES holds the row ('vllm', '__version__'), which is not",
        ),
        (
            (("vllm", "", "name"),),
            "vllmbench_launcher.VLLM_SEAM_NAMES holds the row ('vllm', '', 'name'), which is not",
        ),
        (
            (("vllm", "__version__", "method"),),
            "vllmbench_launcher.VLLM_SEAM_NAMES gives vllm __version__ the unknown kind",
        ),
        ((("vllm", "__version__", "field"),), "vllm: field __version__ does not have the form Owner.field"),
        ((("vllm", "__version__", "attribute"),), "vllm: attribute __version__ does not have the form Owner.attribute"),
    ],
)
def test_a_constant_of_rows_that_is_malformed_fails(fake_world, monkeypatch, rows, failure, run):
    monkeypatch.setattr(launcher, "VLLM_SEAM_NAMES", rows)

    audit = run()

    assert [text for text in audit["failures"] if text.startswith(failure)], audit["failures"]


def test_a_field_row_needs_a_dataclass(fake_world, run):
    module_name, name, _ = next(row for row in ALWAYS_ROWS if row[2] == "field")
    owner = name.partition(".")[0]
    setattr(fake_world.vllm[module_name], owner, type(owner, (), {name.partition(".")[2]: None}))

    audit = run()

    assert f"{module_name}: field {name} cannot be looked up: {owner} is not a dataclass" in audit["failures"]


OPTIONAL_FIELD_ROW = ("vllm.v1.core.sched.output", "SchedulerOutput.kv_connector_block_state", "optional_field")
INSTANCE_ATTRIBUTE_ROW = ("vllm.v1.request", "Request._all_token_ids", "instance_attribute")


def test_the_two_guards_of_dynamos_api_contract_test_that_no_other_kind_can_express_are_rows():
    """Dynamo's ``test_scheduler_output_new_connector_field_remains_optional`` and
    ``test_request_exposes_all_token_ids``: the scheduler builds ``SchedulerOutput`` without the one and reads
    the other from every request it turns into a hand-built step."""
    assert OPTIONAL_FIELD_ROW in preflight.RUNTIME_SEAM_NAMES
    assert INSTANCE_ATTRIBUTE_ROW in preflight.RUNTIME_SEAM_NAMES
    # The field is a name the scheduler never writes: it leaves it to its default in every step it builds.
    assert "kv_connector_block_state" not in SCHEDULER_PATH.read_text(encoding="utf-8")


@pytest.mark.parametrize("row", [row for row in ALWAYS_ROWS if row[2] == "optional_field"], ids=lambda row: row[1])
def test_a_field_the_benchmark_leaves_out_fails_when_it_has_no_default(fake_world, row, run):
    """A field no hand-built step passes, and a field that only some of them pass."""
    module_name, name, kind = row
    owner, _, member = name.partition(".")
    fake_world.rebuild(module_name, owner, required=member)
    rebuilt = getattr(fake_world.vllm[module_name], owner)
    assert member in {field.name for field in dataclasses.fields(rebuilt)}

    audit = run()

    assert audit["status"] == "failed"
    assert audit["failures"] == [
        f"{module_name}: {kind} {name} has no default: the benchmark builds the object without it"
    ]
    record = next(row for row in audit["seam_names"] if row["name"] == name)
    assert (record["kind"], record["found"]) == (kind, False)


def test_a_field_with_a_default_factory_is_a_field_the_benchmark_may_leave_out():
    module = types.ModuleType("vllm.fake")
    module.Output = dataclasses.make_dataclass(
        "Output", [("required", int), ("made", list, dataclasses.field(default_factory=list)), ("plain", int, 0)]
    )

    assert preflight._optional_field_problem(module, "Output.made") is None
    assert preflight._optional_field_problem(module, "Output.plain") is None
    assert preflight._optional_field_problem(module, "Output.required") == (
        "has no default: the benchmark builds the object without it"
    )
    assert preflight._optional_field_problem(module, "Output.gone") == "is missing"
    assert preflight._optional_field_problem(module, "Output") == "does not have the form Owner.field"


def test_an_attribute_the_init_no_longer_sets_fails_although_the_class_is_there(fake_world, run):
    module_name, name, kind = INSTANCE_ATTRIBUTE_ROW
    owner, _, member = name.partition(".")
    before = getattr(fake_world.vllm[module_name], owner)
    # As in vLLM: the objects hold the attribute, the class does not.
    assert not hasattr(before, member) and hasattr(before(), member)
    fake_world.rebuild(module_name, owner, without=member)

    audit = run()

    assert audit["status"] == "failed"
    assert audit["failures"] == [
        f"{module_name}: {kind} {name} is missing: no __init__ of {owner} or of a class it inherits from sets it"
    ]


def test_an_instance_attribute_is_found_in_the_init_of_a_parent_and_as_a_name_of_the_class():
    module = types.ModuleType("vllm.fake")

    class Parent:
        def __init__(self) -> None:
            self._tokens = []
            other = types.SimpleNamespace()
            other._elsewhere = 1

    class Child(Parent):
        def __init__(self) -> None:
            super().__init__()
            self.size = len(self._tokens) + len(self._only_read)

    class WithProperty:
        @property
        def _tokens(self) -> list:
            return []

    class FromArgument:
        # A local and the object are loaded by one instruction on newer interpreters. The object is whatever
        # the first parameter is called.
        def __init__(this, tokens: list) -> None:  # noqa: N805
            this._from_argument = tokens

    class ReadByNestedFunction:
        # The object is a cell of ``__init__`` here, and is loaded as one.
        def __init__(self) -> None:
            self._kept = []
            self.count = lambda: len(self._kept)

    class NoObject:
        def __init__(*args) -> None:
            args[0]._unseen = 1

    class AfterLocalStore:
        # Each store on the object comes right after the store of a local, its value made before both. Newer
        # interpreters store that local and load the object with one instruction.
        def __init__(self, pair: tuple) -> None:
            head, self._tail = pair
            kept = self._chained = []
            self._named = (count := len(kept))
            other = types.SimpleNamespace()
            again = other._chained_elsewhere = head
            self.total = count + again

    module.Parent, module.Child, module.WithProperty, module.number = Parent, Child, WithProperty, 3
    module.FromArgument, module.ReadByNestedFunction, module.NoObject = FromArgument, ReadByNestedFunction, NoObject
    module.AfterLocalStore = AfterLocalStore
    problem = preflight._instance_attribute_problem

    assert problem(module, "Parent._tokens") is None
    assert problem(module, "Child._tokens") is None
    assert problem(module, "Child.size") is None
    assert problem(module, "WithProperty._tokens") is None
    assert problem(module, "FromArgument._from_argument") is None
    assert problem(module, "ReadByNestedFunction._kept") is None
    assert problem(module, "ReadByNestedFunction.count") is None
    built = AfterLocalStore((1, 2))
    for member in ("_tail", "_chained", "_named"):
        assert hasattr(built, member) and not hasattr(AfterLocalStore, member)
        assert problem(module, f"AfterLocalStore.{member}") is None, member
    # Stored on another object: the objects of the class do not hold it.
    assert not hasattr(Parent(), "_elsewhere")
    assert problem(module, "Parent._elsewhere").startswith("is missing: no __init__ of Parent")
    assert problem(module, "Child._elsewhere").startswith("is missing: no __init__ of Child")
    assert not hasattr(built, "_chained_elsewhere")
    assert problem(module, "AfterLocalStore._chained_elsewhere").startswith(
        "is missing: no __init__ of AfterLocalStore"
    )
    # An ``__init__`` without a first parameter names no object the store could be told by.
    assert problem(module, "NoObject._unseen").startswith("is missing: no __init__ of NoObject")
    # Read in ``__init__`` and never set.
    assert problem(module, "Child._only_read").startswith("is missing: no __init__ of Child")
    assert problem(module, "Child._gone").startswith("is missing: no __init__ of Child")
    assert problem(module, "Gone._tokens") == "is missing: the module has no Gone"
    assert problem(module, "number._tokens") == "cannot be looked up: number is not a class"
    assert problem(module, "Parent") == "does not have the form Owner.attribute"


@pytest.mark.parametrize(
    ("opname", "argval", "stored"),
    [
        ("LOAD_FAST", "self", True),
        ("LOAD_DEREF", "self", True),
        ("LOAD_FAST_LOAD_FAST", ("tokens", "self"), True),
        ("STORE_FAST_LOAD_FAST", ("head", "self"), True),
        # The load of a local as a borrowed reference, alone and joined with the load before it, and the load
        # that checks that the local is bound.
        ("LOAD_FAST_BORROW", "self", True),
        ("LOAD_FAST_BORROW_LOAD_FAST_BORROW", ("tokens", "self"), True),
        ("LOAD_FAST_CHECK", "self", True),
        ("LOAD_FAST", "other", False),
        ("LOAD_DEREF", "other", False),
        ("LOAD_FAST_LOAD_FAST", ("self", "other"), False),
        ("STORE_FAST_LOAD_FAST", ("self", "other"), False),
        ("LOAD_FAST_BORROW", "other", False),
        ("LOAD_FAST_BORROW_LOAD_FAST_BORROW", ("self", "other"), False),
        ("LOAD_FAST_CHECK", "other", False),
        # Two stores of locals load nothing; a global of the parameter's name is another object.
        ("STORE_FAST_STORE_FAST", ("head", "self"), False),
        ("LOAD_GLOBAL", "self", False),
    ],
)
def test_a_store_counts_when_the_instruction_before_it_ends_in_the_load_of_the_first_parameter(
    monkeypatch, opname, argval, stored
):
    """The instruction forms by name, on a FAKE instruction stream: which of them the running interpreter
    emits depends on its version, and the answer must not."""
    stream = [
        types.SimpleNamespace(opname="RESUME", argval=0),
        types.SimpleNamespace(opname=opname, argval=argval),
        types.SimpleNamespace(opname="STORE_ATTR", argval="_kept"),
    ]
    monkeypatch.setattr(preflight, "dis", types.SimpleNamespace(get_instructions=lambda code: stream))
    code = types.SimpleNamespace(co_argcount=1, co_varnames=("self", "head", "tokens", "other"))

    assert preflight._stores_on_first_parameter(code, "_kept") is stored
    assert preflight._stores_on_first_parameter(code, "_other_name") is False


def test_a_hand_built_row_needs_every_listed_field_and_every_field_without_a_default_listed():
    module = types.ModuleType("vllm.fake")
    module.Step = dataclasses.make_dataclass(
        "Step",
        [
            ("first", int),
            ("second", list),
            ("made", list, dataclasses.field(default_factory=list)),
            ("plain", int, 0),
            ("derived", int, dataclasses.field(init=False, default=0)),
        ],
    )
    module.number = 3
    problem = preflight._hand_built_problem

    assert problem(module, "Step(first, second)") is None
    assert problem(module, "Step(second,first,plain)") is None
    # The case the kind is for: vLLM gave the class a field without a default that the benchmark does not pass.
    assert problem(module, "Step(first)") == "cannot be built: Step needs second, which the benchmark does not pass"
    assert problem(module, "Step()") == "cannot be built: Step needs first, second, which the benchmark does not pass"
    # A keyword the class does not take, a field its constructor does not take among them.
    assert problem(module, "Step(first, second, gone)") == "cannot be built: Step takes no gone"
    assert problem(module, "Step(first, second, derived)") == "cannot be built: Step takes no derived"
    assert problem(module, "Gone(first)") == "is missing: the module has no Gone"
    assert problem(module, "number(first)") == "cannot be looked up: number is not a dataclass"
    for name in ("Step", "Step.first", "Step(first", "Step first)"):
        assert problem(module, name) == "does not have the form Owner(field, ...)"


def test_a_step_class_with_a_new_field_without_a_default_fails_the_preflight(fake_world, run):
    """A row as the scheduler holds one for every class it builds by hand, on a FAKE of such a class."""
    extra = types.ModuleType("vllm.extra")
    extra.Step = dataclasses.make_dataclass("Step", [("tokens", int), ("blocks", list, None)])
    fake_world.vllm["vllm.extra"] = extra
    sys.modules["vllm.extra"] = extra
    row = ("vllm.extra", "Step(tokens)", "hand_built")
    fake_world.benchmark["vllmbench_scheduler"].VLLM_SEAM_NAMES = (row,)
    try:
        passed = run()
        # The same class once vLLM gives it a field without a default.
        extra.Step = dataclasses.make_dataclass("Step", [("tokens", int), ("epoch", int), ("blocks", list, None)])
        failed = run()
    finally:
        del sys.modules["vllm.extra"]

    assert passed["status"] == "passed"
    assert [record for record in passed["seam_names"] if record["kind"] == "hand_built"] == [
        {
            "source": "vllmbench_scheduler.VLLM_SEAM_NAMES",
            "module": "vllm.extra",
            "name": "Step(tokens)",
            "kind": "hand_built",
            "found": True,
        }
    ]
    assert failed["status"] == "failed"
    assert failed["failures"] == [
        "vllm.extra: hand_built Step(tokens) cannot be built: Step needs epoch, which the benchmark does not pass"
    ]


def test_a_benchmark_module_may_hold_rows_of_its_own(fake_world, run):
    extra = types.ModuleType("vllm.extra")
    extra.Thing = type("Thing", (), {"go": lambda self: None})
    fake_world.vllm["vllm.extra"] = extra
    sys.modules["vllm.extra"] = extra
    try:
        fake_world.benchmark["vllmbench_scheduler"].VLLM_SEAM_NAMES = (("vllm.extra", "Thing.go", "attribute"),)
        fake_world.benchmark["vllmbench_scheduler"].VLLM_GPU_TIMING_SEAM_NAMES = (
            ("vllm.extra", "Thing.stop", "attribute"),
        )

        audit = run()
    finally:
        del sys.modules["vllm.extra"]

    records = {row["source"]: row for row in audit["seam_names"] if row["module"] == "vllm.extra"}
    assert records["vllmbench_scheduler.VLLM_SEAM_NAMES"]["found"] is True
    assert records["vllmbench_scheduler.VLLM_GPU_TIMING_SEAM_NAMES"]["found"] is False
    assert audit["failures"] == ["vllm.extra: attribute Thing.stop is missing"]
    assert audit["gpu_timing"] == {"requested": "auto", "available": False, "reason": "names_missing"}


# ---------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------


def test_main_writes_the_audit_and_says_one_line_when_nothing_failed(
    fake_world, monkeypatch, tmp_path, capsys, run, requests
):
    monkeypatch.setattr(preflight, "_AUDIT_PATH", tmp_path / "runtime-preflight.json")

    assert preflight.main(["--request", requests()]) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    names = len(preflight.REQUIRED_NAMES) + len(ALL_ROWS)
    assert captured.out.splitlines()[-1] + "\n" == (
        f"[vllmbench] preflight passed: vLLM 0.35.0, {names} names found; GPU iteration timing is available\n"
    )
    audit = json.loads((tmp_path / "runtime-preflight.json").read_text())
    assert audit["status"] == "passed"
    assert audit == run()


def test_main_says_the_host_clock_and_an_untested_version(monkeypatch, tmp_path, capsys, requests):
    FakeWorld(monkeypatch, version="0.34.1", rows=ALWAYS_ROWS)
    monkeypatch.setattr(rules, "TESTED_RELEASES", ("0.35.0",))
    monkeypatch.setattr(preflight, "_AUDIT_PATH", tmp_path / "runtime-preflight.json")

    assert preflight.main(["--request", requests()]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "[vllmbench] vLLM 0.34.1 is not a tested release (tested: 0.35.0)"
    assert lines[1].startswith("[vllmbench] preflight passed: vLLM 0.34.1, ")
    assert lines[1].endswith(
        "GPU iteration timing is not available (vllm_version_below_0.35.0): the run uses the host clock"
    )


def test_main_does_not_speak_of_a_missing_gpu_timing_when_the_request_wants_the_host_clock(
    fake_world, monkeypatch, tmp_path, capsys, requests
):
    monkeypatch.setattr(preflight, "_AUDIT_PATH", tmp_path / "runtime-preflight.json")

    assert preflight.main(["--request", requests("host")]) == 0

    assert capsys.readouterr().out.endswith(" names found; the request asks for the host clock\n")


def test_main_prints_one_line_per_failure_and_exits_1(fake_world, monkeypatch, tmp_path, capsys, requests):
    monkeypatch.setattr(preflight, "_AUDIT_PATH", tmp_path / "runtime-preflight.json")
    first, second = (
        ALWAYS_ROWS[0],
        next(row for row in ALWAYS_ROWS if row[0] != ALWAYS_ROWS[0][0] and row[2] == "class"),
    )
    fake_world.remove(*first)
    fake_world.remove(*second)

    assert preflight.main(["--request", requests()]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    audit = json.loads((tmp_path / "runtime-preflight.json").read_text())
    assert audit["status"] == "failed"
    assert lines == [f"[vllmbench] preflight FAILED: {failure}" for failure in audit["failures"]]
    assert len(lines) >= 2


def test_an_audit_that_cannot_be_written_fails_the_preflight(fake_world, monkeypatch, tmp_path, capsys, requests):
    monkeypatch.setattr(preflight, "_AUDIT_PATH", tmp_path / "no-such-directory" / "runtime-preflight.json")

    assert preflight.main(["--request", requests()]) == 1

    assert "[vllmbench] preflight FAILED: cannot write " in capsys.readouterr().err


def test_the_audit_goes_to_the_results_directory_of_the_pod():
    assert Path("/results/runtime-preflight.json") == preflight._AUDIT_PATH


# ---------------------------------------------------------------------------------------------------------------
# With vLLM
# ---------------------------------------------------------------------------------------------------------------


def test_the_installed_vllm_passes_with_the_real_benchmark_modules(run):
    require_real_vllm()
    import vllm

    audit = run()

    assert audit["failures"] == []
    assert audit["status"] == "passed"
    assert audit["vllm_version"] == vllm.__version__
    assert audit["vllm_version_tested"] is (vllm.__version__ in rules.TESTED_RELEASES)
    assert all(row["found"] for row in audit["seam_names"])
    has_gpu_timing = timing.supports_gpu_timing(vllm.__version__)
    assert audit["gpu_timing"]["available"] is has_gpu_timing
    looked_up = {(row["module"], row["name"], row["kind"]) for row in audit["seam_names"]}
    assert set(ALWAYS_ROWS) | set(preflight.REQUIRED_NAMES) <= looked_up
    assert (set(GPU_TIMING_ROWS) <= looked_up) is has_gpu_timing
    # Every runtime file was imported for real: the scheduler, the worker and what they import.
    for name in audit["runtime_modules"]:
        assert Path(sys.modules[name].__file__).resolve() == RUNTIME / f"{name}.py"
    # The scheduler's own rows: the classes it builds by hand take what it passes.
    scheduler = sys.modules["vllmbench_scheduler"]
    hand_built = [row for row in audit["seam_names"] if row["source"] == "vllmbench_scheduler.VLLM_SEAM_NAMES"]
    assert [(row["module"], row["name"], row["kind"]) for row in hand_built] == list(scheduler.VLLM_SEAM_NAMES)
    assert [row["name"].partition("(")[0] for row in hand_built] == list(HAND_BUILT_OWNERS)
    assert {row["kind"] for row in hand_built} == {"hand_built"}


def test_the_installed_vllm_needs_every_field_the_scheduler_passes_by_hand():
    """On the installed vLLM the lists are exact for the fields without a default: a list that loses one is
    refused, which is what a vLLM with one such field more would look like."""
    require_real_vllm()
    import vllmbench_scheduler as scheduler
    from vllm.v1.core.sched import output

    for owner, fields in scheduler.HAND_BUILT_FIELDS.items():
        required = [
            field.name
            for field in dataclasses.fields(getattr(output, owner))
            if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
        ]
        assert set(required) <= set(fields), owner
        assert preflight._hand_built_problem(output, f"{owner}({', '.join(fields)})") is None
        for lost in required:
            rest = ", ".join(field for field in fields if field != lost)
            assert preflight._hand_built_problem(output, f"{owner}({rest})") == (
                f"cannot be built: {owner} needs {lost}, which the benchmark does not pass"
            )


def test_the_installed_vllm_holds_the_two_names_the_class_itself_does_not_show():
    """What the two kinds look at, on the installed vLLM: an attribute its request class sets in ``__init__``
    and does not hold itself, and a field of a scheduler step that has a default."""
    require_real_vllm()
    from vllm.v1.core.sched import output
    from vllm.v1.request import Request

    assert not hasattr(Request, "_all_token_ids")
    assert preflight._attribute_problem(sys.modules["vllm.v1.request"], "Request._all_token_ids") == "is missing"
    assert preflight._instance_attribute_problem(sys.modules["vllm.v1.request"], "Request._all_token_ids") is None
    assert preflight._instance_attribute_problem(sys.modules["vllm.v1.request"], "Request._no_such_tokens")
    # vLLM 0.34.0 and 0.35.0 store this name in ``Request.__init__`` on another object, not on the request.
    assert not hasattr(Request, "reasoning_ended")
    assert preflight._instance_attribute_problem(sys.modules["vllm.v1.request"], "Request.reasoning_ended")
    assert preflight._optional_field_problem(output, "SchedulerOutput.kv_connector_block_state") is None
    # A field of the same class that vLLM requires: the kind tells the two apart.
    required = next(
        field.name
        for field in dataclasses.fields(output.SchedulerOutput)
        if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
    )
    assert preflight._field_problem(output, f"SchedulerOutput.{required}") is None
    assert preflight._optional_field_problem(output, f"SchedulerOutput.{required}") == (
        "has no default: the benchmark builds the object without it"
    )


def test_the_installed_vllm_passes_on_the_host_clock_without_its_gpu_timing_names(run):
    require_real_vllm()

    audit = run("host")

    assert audit["status"] == "passed"
    assert audit["gpu_timing"] == {"requested": "host", "available": False, "reason": "disabled_by_flag"}
    assert not {(row["module"], row["name"], row["kind"]) for row in audit["seam_names"]} & set(GPU_TIMING_ROWS)


def test_the_shipped_file_runs_in_a_process_of_its_own(tmp_path, requests):
    """Started as the gate starts it, by path, from another directory. The audit path is the one thing that
    is changed: the pod's results directory does not exist here."""
    require_real_vllm()
    audit_path = tmp_path / "runtime-preflight.json"
    program = (
        "import sys; from pathlib import Path; sys.path.insert(0, str(Path(sys.argv[1]).parent)); "
        "import vllmbench_preflight as preflight; preflight._AUDIT_PATH = Path(sys.argv[2]); "
        "sys.exit(preflight.main(sys.argv[3:]))"
    )

    done = subprocess.run(
        [sys.executable, "-c", program, str(MODULE_PATH), str(audit_path), "--request", requests()],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1].startswith("[vllmbench] preflight passed: vLLM ")
    assert json.loads(audit_path.read_text())["status"] == "passed"
