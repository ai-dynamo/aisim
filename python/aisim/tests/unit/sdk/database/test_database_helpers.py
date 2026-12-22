# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def perf_database():
    """Use the test environment's package, including its native runtime."""
    import aisim_core.sdk.perf_database as perf_database

    return perf_database


@pytest.fixture
def temp_systems_dir(tmp_path: Path) -> Path:
    return tmp_path


def setup_mock_filesystem(systems_dir: Path, layout: dict) -> None:
    for system_name, backends in layout.items():
        data_dir_name = f"data_{system_name}"
        data_dir = systems_dir / data_dir_name
        data_dir.mkdir(parents=True, exist_ok=True)

        (systems_dir / f"{system_name}.yaml").write_text(yaml.safe_dump({"data_dir": data_dir_name}))

        for backend_name, versions in backends.items():
            backend_dir = data_dir / "gemm" / backend_name
            backend_dir.mkdir(parents=True, exist_ok=True)
            for version in versions:
                # Hidden dirs should be ignored by implementation
                if version.startswith("."):
                    (backend_dir / version).mkdir(exist_ok=True)
                else:
                    version_dir = backend_dir / version
                    version_dir.mkdir(exist_ok=True)
                    (version_dir / "gemm_perf.parquet").write_text("placeholder\n", encoding="utf-8")


# ----------------------------- get_supported_databases -----------------------------


def test_get_supported_databases_basic(temp_systems_dir: Path, perf_database):
    setup_mock_filesystem(
        temp_systems_dir,
        {
            "h100": {"trtllm": ["1.0.0", "1.1.0", ".hidden"], "vllm": ["0.5.0"]},
            "h200": {"trtllm": ["1.2.0", "1.3.0rc2"]},
        },
    )

    result = perf_database.get_supported_databases(str(temp_systems_dir))

    assert "h100" in result and "h200" in result
    assert result["h100"]["trtllm"] == ["1.0.0", "1.1.0"]
    assert result["h100"]["vllm"] == ["0.5.0"]
    assert result["h200"]["trtllm"] == ["1.2.0", "1.3.0rc2"]


@pytest.mark.parametrize(
    ("marker", "replacement"),
    [("INCOMPLETE.txt", "collection_meta.yaml"), ("SHARED_LAYER_REUSE.txt", "reuse.yaml")],
)
def test_get_supported_databases_rejects_retired_marker_files(
    temp_systems_dir: Path, perf_database, marker, replacement
):
    setup_mock_filesystem(temp_systems_dir, {"h100": {"vllm": ["0.14.0", "0.22.0"]}})
    assert perf_database.get_supported_databases(str(temp_systems_dir))["h100"]["vllm"] == ["0.14.0", "0.22.0"]
    version_dir = temp_systems_dir / "data_h100" / "gemm" / "vllm" / "0.22.0"
    (version_dir / marker).write_text("left over from an older collector\n", encoding="utf-8")

    for lookup in (
        lambda: perf_database.get_supported_databases(str(temp_systems_dir)),
        lambda: perf_database.get_latest_database_version("h100", "vllm", systems_paths=str(temp_systems_dir)),
    ):
        with pytest.raises(perf_database.RetiredPerfDataLayoutError) as excinfo:
            lookup()
        assert str(excinfo.value).startswith(f"{version_dir}: {marker} is a retired marker file")
        assert f"record the same state in {replacement}" in str(excinfo.value)


def _declare_reuse(version_dir: Path, from_version: str) -> None:
    """Declare a version whose gemm rows come from another version."""
    version_dir.mkdir(parents=True)
    (version_dir / "reuse.yaml").write_text(
        yaml.safe_dump(
            {
                "reuse": [
                    {
                        "table": "gemm_perf",
                        "from_version": from_version,
                        "reason": "kernels unchanged",
                        "approved_by": "reviewer",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_get_supported_databases_includes_declared_reuse_versions(temp_systems_dir: Path, perf_database):
    setup_mock_filesystem(temp_systems_dir, {"h100": {"vllm": ["0.19.0"]}})
    _declare_reuse(temp_systems_dir / "data_h100" / "gemm" / "vllm" / "0.22.0", "0.19.0")
    (temp_systems_dir / "data_h100" / "gemm" / "vllm" / "0.23.0").mkdir(parents=True)

    result = perf_database.get_supported_databases(str(temp_systems_dir))

    assert result["h100"]["vllm"] == ["0.19.0", "0.22.0"]


def test_get_latest_database_version_skips_marker_only_versions_by_default(temp_systems_dir: Path, perf_database):
    setup_mock_filesystem(temp_systems_dir, {"h100": {"vllm": ["0.19.0"]}})
    _declare_reuse(temp_systems_dir / "data_h100" / "gemm" / "vllm" / "0.22.0", "0.19.0")

    assert perf_database.get_latest_database_version("h100", "vllm", systems_paths=str(temp_systems_dir)) == "0.19.0"
    assert (
        perf_database.get_latest_database_version(
            "h100",
            "vllm",
            systems_paths=str(temp_systems_dir),
            include_shared_layer_marker_versions=True,
        )
        == "0.22.0"
    )


def test_get_latest_database_version_uses_marked_versions_with_perf_data_by_default(
    temp_systems_dir: Path, perf_database
):
    setup_mock_filesystem(temp_systems_dir, {"h100": {"vllm": ["0.19.0"]}})
    version_dir = temp_systems_dir / "data_h100" / "gemm" / "vllm" / "0.22.0"
    _declare_reuse(version_dir, "0.19.0")
    (version_dir / "generation_attention_perf.parquet").write_text("placeholder\n", encoding="utf-8")

    assert perf_database.get_latest_database_version("h100", "vllm", systems_paths=str(temp_systems_dir)) == "0.22.0"


def test_get_supported_databases_empty_dir(temp_systems_dir: Path, perf_database):
    result = perf_database.get_supported_databases(str(temp_systems_dir))
    # defaultdict, but empty
    assert isinstance(result, dict)
    assert len(result) == 0


def test_get_supported_databases_edge_cases(temp_systems_dir: Path, perf_database):
    """Tests that get_supported_databases handles various edge cases gracefully."""
    # Case 1: Empty directory
    assert perf_database.get_supported_databases(str(temp_systems_dir)) == {}

    # Case 2: Invalid YAML file should be skipped
    (temp_systems_dir / "invalid.yaml").write_text("key: [")
    setup_mock_filesystem(temp_systems_dir, {"h100": {"trtllm": ["1.0.0"]}})
    result = perf_database.get_supported_databases(str(temp_systems_dir))
    assert "invalid" not in result
    assert "h100" in result  # Valid system should still be processed

    # Case 3: System YAML pointing to a non-existent data_dir
    (temp_systems_dir / "bad_path.yaml").write_text(yaml.safe_dump({"data_dir": "nonexistent_dir"}))
    result = perf_database.get_supported_databases(str(temp_systems_dir))
    assert "bad_path" not in result


def test_get_supported_databases_multiple_paths(temp_systems_dir: Path, perf_database):
    setup_mock_filesystem(temp_systems_dir, {"h100": {"trtllm": ["1.0.0"]}})
    other_dir = temp_systems_dir / "other"
    other_dir.mkdir()
    setup_mock_filesystem(other_dir, {"h200": {"vllm": ["0.6.0"]}})

    result = perf_database.get_supported_databases([str(temp_systems_dir), str(other_dir)])

    assert result["h100"]["trtllm"] == ["1.0.0"]
    assert result["h200"]["vllm"] == ["0.6.0"]


def test_build_no_databases_message_with_missing_path(temp_systems_dir: Path, perf_database):
    custom_systems_dir = temp_systems_dir / "custom_systems"
    custom_systems_dir.mkdir()
    previous_paths = perf_database.get_systems_paths()
    try:
        perf_database.set_systems_paths(str(custom_systems_dir))
        message = perf_database.build_no_databases_message()
        assert "No loadable performance databases found under --systems-paths" in message
        assert "Configured systems paths:" in message
        assert str(custom_systems_dir) in message
        assert "adding `default`" in message
    finally:
        perf_database.set_systems_paths(previous_paths)


def test_build_no_databases_message_with_existing_empty_path(temp_systems_dir: Path, perf_database):
    previous_paths = perf_database.get_systems_paths()
    try:
        perf_database.set_systems_paths("default")
        message = perf_database.build_no_databases_message()
        assert "No loadable performance databases found under --systems-paths" in message
        assert "Configured systems paths:" in message
        assert "already included" in message
    finally:
        perf_database.set_systems_paths(previous_paths)


def test_set_systems_paths_invalid_entry_raises(temp_systems_dir: Path, perf_database):
    missing_path = temp_systems_dir / "missing_systems_path"
    with pytest.raises(ValueError, match="Invalid --systems-paths"):
        perf_database.set_systems_paths(str(missing_path))


def test_estimate_only_database_can_load_without_perf_files(perf_database):
    """SOL/EMPIRICAL modes can instantiate from system specs without silicon files,
    AND a SOL-mode per-call query still answers analytically from the spec: the
    compiled engine tolerates a missing perf-data directory under the SOL view
    (#1552 review finding 8 — perf_database/mod.rs load_with_sources_opts), so
    the estimate-only capability survives the query-stack retirement.
    """

    from aisim_core.sdk import common

    db = perf_database.get_database("h100_pcie", "trtllm", "estimate", allow_missing_data=True)

    assert db is not None
    db.set_default_database_mode(common.DatabaseMode.SOL)
    assert db.get_default_database_mode() == common.DatabaseMode.SOL
    from aisim_core.sdk.engine import _evaluate_single_op
    from aisim_core.sdk.operations.elementwise import ElementWise

    # The retired query_mem_op shim's exact twin, evaluated under the
    # database's live SOL mode through the single-op plumbing.
    mem_twin = ElementWise("mem_op_query", 1.0, -(-(1 << 20) // 2), 0)
    sol_ms = float(_evaluate_single_op(db, mem_twin, is_context=True, batch_size=1, s=1, x=1))
    # bytes / mem_bw * 1000 — pure system-spec arithmetic, no table involved.
    expected = (1 << 20) / db.system_spec["gpu"]["mem_bw"] * 1000
    assert sol_ms == pytest.approx(expected, rel=1e-9)


# ----------------------------- get_latest_database_version -----------------------------


def test_get_latest_database_version_prefers_stable_over_rc(temp_systems_dir: Path, perf_database):
    # With the corrected logic, 2.0.0rc1 is correctly considered newer than 1.1.0
    mock_supported = {"h100": {"trtllm": ["1.1.0", "2.0.0rc1"]}}

    original = perf_database.get_supported_databases
    try:
        perf_database.get_supported_databases = lambda: mock_supported
        latest = perf_database.get_latest_database_version("h100", "trtllm")
        assert latest == "2.0.0rc1"
    finally:
        perf_database.get_supported_databases = original


def test_get_latest_database_version_rc_only(temp_systems_dir: Path, perf_database):
    mock_supported = {"h100": {"trtllm": ["1.0.0rc1", "1.0.0rc2", "1.1.0rc1"]}}

    original = perf_database.get_supported_databases
    try:
        perf_database.get_supported_databases = lambda: mock_supported
        latest = perf_database.get_latest_database_version("h100", "trtllm")
        assert latest == "1.1.0rc1"
    finally:
        perf_database.get_supported_databases = original


def test_get_latest_database_version_nonexistent_returns_none(temp_systems_dir: Path, perf_database):
    mock_supported = {"h100": {"trtllm": ["1.0.0"]}}

    original = perf_database.get_supported_databases
    try:
        perf_database.get_supported_databases = lambda: mock_supported
        assert perf_database.get_latest_database_version("nonexistent", "trtllm") is None
        assert perf_database.get_latest_database_version("h100", "nonexistent") is None
    finally:
        perf_database.get_supported_databases = original


def test_get_latest_database_version_unparseable_versions(temp_systems_dir: Path, perf_database):
    """Tests that it falls back gracefully when versions are unparseable."""
    mock_supported = {"h100": {"trtllm": ["foo", "bar"]}}

    original = perf_database.get_supported_databases
    try:
        perf_database.get_supported_databases = lambda: mock_supported
        # It should return the 'max' of the unparseable strings as a fallback
        latest = perf_database.get_latest_database_version("h100", "trtllm")
        assert latest == "foo"
    finally:
        perf_database.get_supported_databases = original


def test_get_latest_database_version_major_version_rc_is_newer(temp_systems_dir: Path, perf_database):
    """Tests that a v1.0 RC is correctly considered newer than a v0.20 stable."""
    mock_supported = {"h200": {"trtllm": ["0.20.0", "1.0.0rc3"]}}

    original = perf_database.get_supported_databases
    try:
        perf_database.get_supported_databases = lambda: mock_supported
        latest = perf_database.get_latest_database_version("h200", "trtllm")
        assert latest == "1.0.0rc3"
    finally:
        perf_database.get_supported_databases = original


def test_get_latest_database_version_preserves_suffix_order(perf_database):
    mock_supported = {"h100": {"trtllm": ["v0.20_fix0719", "v0.20_fix0720"]}}

    original = perf_database.get_supported_databases
    try:
        perf_database.get_supported_databases = lambda: mock_supported
        latest = perf_database.get_latest_database_version("h100", "trtllm")
        assert latest == "v0.20_fix0720"
    finally:
        perf_database.get_supported_databases = original


def test_get_latest_database_version_two_part_rc_does_not_outrank_stable(perf_database):
    mock_supported = {"h100": {"trtllm": ["1.2.0", "1.2rc1"]}}

    original = perf_database.get_supported_databases
    try:
        perf_database.get_supported_databases = lambda systems_paths=None: mock_supported
        latest = perf_database.get_latest_database_version("h100", "trtllm")
        assert latest == "1.2.0"
    finally:
        perf_database.get_supported_databases = original


def test_get_database_prefers_measured_later_path_over_estimate_fallback(tmp_path: Path, perf_database, monkeypatch):
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    for root in (first_root, second_root):
        root.mkdir()
        (root / "data_sys").mkdir()
        (root / "sys.yaml").write_text(yaml.safe_dump({"data_dir": "data_sys"}), encoding="utf-8")
    (second_root / "data_sys" / "trtllm" / "1.0.0").mkdir(parents=True)

    class FakePerfDatabase:
        def __init__(self, system, backend, version, systems_root, database_mode=None):
            self.systems_root = systems_root

    monkeypatch.setattr(perf_database, "PerfDatabase", FakePerfDatabase)
    cache_snapshot = dict(perf_database.databases_cache)
    try:
        perf_database.databases_cache.clear()

        db = perf_database.get_database(
            "sys",
            "trtllm",
            "1.0.0",
            systems_paths=[str(first_root), str(second_root)],
            allow_missing_data=True,
        )

        assert db.systems_root == str(second_root)
    finally:
        perf_database.databases_cache.clear()
        perf_database.databases_cache.update(cache_snapshot)


@pytest.mark.parametrize(
    ("retired_file", "names"),
    [
        ("gemm/trtllm/1.0.0/INCOMPLETE.txt", "gemm/trtllm/1.0.0: INCOMPLETE.txt is a retired marker file"),
        ("gemm/trtllm/1.0.0/SHARED_LAYER_REUSE.txt", "gemm/trtllm/1.0.0: SHARED_LAYER_REUSE.txt is a retired marker"),
        ("trtllm/1.0.0/gemm_perf.parquet", "data_sys/trtllm/1.0.0: operation tables in a <backend>/<version>"),
        ("trtllm/0.9.0/gemm_perf.parquet", "data_sys/trtllm/0.9.0: operation tables in a <backend>/<version>"),
        ("nccl/2.26.2/nccl_perf.parquet", "data_sys/nccl/2.26.2: operation tables in a <backend>/<version>"),
        ("oneccl/2021.1/oneccl_perf.parquet", "data_sys/oneccl/2021.1: operation tables in a <backend>/<version>"),
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_get_database_stops_at_a_root_in_a_retired_shape(
    tmp_path: Path, perf_database, monkeypatch, retired_file, names, strict
):
    """Data roots are searched in order and a root without data for the
    request hands the search to the next root. A root in a retired shape used
    to answer the request, so it stops the search instead of being skipped:
    the caller must not get the second root's data without a word."""
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    for root in (first_root, second_root):
        (root / "data_sys" / "gemm" / "trtllm" / "1.0.0").mkdir(parents=True)
        (root / "data_sys" / "gemm" / "trtllm" / "1.0.0" / "gemm_perf.parquet").write_bytes(b"PAR1stub")
        (root / "sys.yaml").write_text(yaml.safe_dump({"data_dir": "data_sys"}), encoding="utf-8")

    loaded = []

    class FakePerfDatabase:
        def __init__(self, system, backend, version, systems_root, database_mode=None, strict_provenance=None):
            self.systems_root = systems_root
            loaded.append(systems_root)

    monkeypatch.setattr(perf_database, "PerfDatabase", FakePerfDatabase)
    monkeypatch.setattr(perf_database, "_check_strict_provenance_for_request", lambda *args, **kwargs: None)
    cache_snapshot = dict(perf_database.databases_cache)

    def request():
        perf_database.databases_cache.clear()
        return perf_database.get_database(
            "sys",
            "trtllm",
            "1.0.0",
            systems_paths=[str(first_root), str(second_root)],
            strict_provenance=strict,
        )

    try:
        assert request().systems_root == str(first_root)

        retired_path = first_root / "data_sys" / retired_file
        retired_path.parent.mkdir(parents=True, exist_ok=True)
        retired_path.write_bytes(b"")
        loaded.clear()
        with pytest.raises(perf_database.RetiredPerfDataLayoutError) as excinfo:
            request()
        assert str(first_root / "data_sys") in str(excinfo.value)
        assert names in str(excinfo.value)
        assert loaded == [], "the search must not go on to load another root"

        # The same file under another backend's directory is not this request's business.
        retired_path.unlink()
        other = first_root / "data_sys" / "vllm" / "0.5.0" / "gemm_perf.parquet"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"")
        assert request().systems_root == str(first_root)
    finally:
        perf_database.databases_cache.clear()
        perf_database.databases_cache.update(cache_snapshot)


@pytest.mark.parametrize("marker", ["INCOMPLETE.txt", "SHARED_LAYER_REUSE.txt"])
def test_get_database_stops_at_a_declared_donor_with_a_retired_marker(
    tmp_path: Path, perf_database, monkeypatch, marker
):
    """A load that fails is logged and the search goes on to the next root.
    A retired marker file in a donor directory that the request's own
    ``reuse.yaml`` declares is not such a failure: it stops the search."""
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    for root in (first_root, second_root):
        _declare_reuse(root / "data_sys" / "gemm" / "trtllm" / "1.0.0", "0.9.0")
        for version in ("1.0.0", "0.9.0"):
            table = root / "data_sys" / "gemm" / "trtllm" / version / "gemm_perf.parquet"
            table.parent.mkdir(parents=True, exist_ok=True)
            table.write_bytes(b"PAR1stub")
        (root / "sys.yaml").write_text(yaml.safe_dump({"data_dir": "data_sys"}), encoding="utf-8")

    loaded = []

    class FakePerfDatabase:
        def __init__(self, system, backend, version, systems_root, database_mode=None, strict_provenance=None):
            self.systems_root = systems_root
            loaded.append(systems_root)

    monkeypatch.setattr(perf_database, "PerfDatabase", FakePerfDatabase)
    cache_snapshot = dict(perf_database.databases_cache)

    def request():
        perf_database.databases_cache.clear()
        return perf_database.get_database(
            "sys",
            "trtllm",
            "1.0.0",
            systems_paths=[str(first_root), str(second_root)],
            strict_provenance=False,
        )

    try:
        assert request().systems_root == str(first_root)

        donor_dir = first_root / "data_sys" / "gemm" / "trtllm" / "0.9.0"
        (donor_dir / marker).write_text("left over from an older collector\n", encoding="utf-8")
        loaded.clear()
        with pytest.raises(perf_database.RetiredPerfDataLayoutError) as excinfo:
            request()
        assert str(excinfo.value).startswith(f"{donor_dir}: {marker} is a retired marker file")
        assert loaded == [], "the search must not go on to load another root"
    finally:
        perf_database.databases_cache.clear()
        perf_database.databases_cache.update(cache_snapshot)


def test_get_database_reads_an_fpm_only_backend_first_directory(tmp_path: Path, perf_database, monkeypatch):
    """The FPM table is the one table whose home is ``<backend>/<version>``."""
    root = tmp_path / "root"
    fpm_dir = root / "data_sys" / "trtllm" / "1.0.0"
    fpm_dir.mkdir(parents=True)
    (fpm_dir / "fpm_forward_perf.parquet").write_bytes(b"PAR1stub")
    (fpm_dir / "fpm_forward_perf.metadata.json").write_text("{}", encoding="utf-8")
    (root / "sys.yaml").write_text(yaml.safe_dump({"data_dir": "data_sys"}), encoding="utf-8")

    class FakePerfDatabase:
        def __init__(self, system, backend, version, systems_root, database_mode=None, strict_provenance=None):
            self.systems_root = systems_root

    monkeypatch.setattr(perf_database, "PerfDatabase", FakePerfDatabase)
    cache_snapshot = dict(perf_database.databases_cache)
    try:
        for strict in (False, True):
            perf_database.databases_cache.clear()
            db = perf_database.get_database("sys", "trtllm", "1.0.0", systems_paths=str(root), strict_provenance=strict)
            assert db.systems_root == str(root)
    finally:
        perf_database.databases_cache.clear()
        perf_database.databases_cache.update(cache_snapshot)


def test_perf_database_clear_runtime_caches_clears_lru_state(perf_database):
    # The perf_interp site-index cache this test also covered retired with the
    # Python query math (#1357 PR-5); the lru-eviction contract remains.
    db = object.__new__(perf_database.PerfDatabase)
    cache_clear_calls = []

    def fake_cached_method():
        return None

    fake_cached_method.cache_clear = lambda: cache_clear_calls.append("cleared")
    db.fake_cached_method = fake_cached_method

    db.clear_runtime_caches()

    assert cache_clear_calls == ["cleared"]


@pytest.mark.usefixtures("raw_data_coordinates")
def test_empirical_and_silicon_views_use_distinct_shared_layer_templates(perf_database):
    """Formula-only views must not inherit sibling SILICON rows."""
    empirical = perf_database.get_database_view("b200_sxm", "trtllm", "1.3.0rc20", database_mode="EMPIRICAL")
    silicon = perf_database.get_database_view("b200_sxm", "trtllm", "1.3.0rc20", database_mode="SILICON")

    assert empirical._root_database_template is not silicon._root_database_template
    assert empirical.enable_shared_layer is False
    assert silicon.enable_shared_layer is True


@pytest.mark.usefixtures("raw_data_coordinates")
def test_database_view_configuration_is_isolated_and_same_key_is_reused(perf_database):
    from aisim_core.sdk import common

    template = perf_database.get_database("b200_sxm", "trtllm", "1.3.0rc20", database_mode="SILICON")
    template.set_default_database_mode(common.DatabaseMode.SILICON)
    template.set_transfer_policy(None)
    template.clear_runtime_caches()
    shared_table = {"large": object()}
    template._test_loaded_table = shared_table

    try:
        view = perf_database.get_database_view(
            "b200_sxm",
            "trtllm",
            "1.3.0rc20",
            database_mode="HYBRID",
            transfer_policy="off",
        )
        same_view = perf_database.get_database_view(
            "b200_sxm",
            "trtllm",
            "1.3.0rc20",
            database_mode="HYBRID",
            transfer_policy="off",
        )
        aggressive = perf_database.get_database_view(
            "b200_sxm",
            "trtllm",
            "1.3.0rc20",
            database_mode="HYBRID",
            transfer_policy="aggressive",
        )

        assert view is same_view
        assert aggressive is not view
        assert view is not template
        assert view._root_database_template is template
        assert view._test_loaded_table is shared_table
        assert view.supported_quant_mode._database is view
        assert view.get_default_database_mode() is common.DatabaseMode.HYBRID
        assert view.transfer_policy == frozenset()
        assert aggressive.transfer_policy == common.ALL_TRANSFERS
        assert template.get_default_database_mode() is common.DatabaseMode.SILICON
        assert template.transfer_policy == common.ALL_TRANSFERS

        with pytest.raises(RuntimeError, match="immutable mode/policy"):
            view.set_transfer_policy(None)
        with pytest.raises(RuntimeError, match="immutable mode/policy"):
            view.set_default_database_mode(common.DatabaseMode.SILICON)
    finally:
        del template._test_loaded_table
        template.clear_runtime_caches()


@pytest.mark.usefixtures("raw_data_coordinates")
def test_configured_view_cache_normalizes_keys_and_separates_roots(perf_database):
    import copy

    from aisim_core.sdk import common

    template = perf_database.get_database("b200_sxm", "trtllm", "1.3.0rc20", database_mode="SILICON")
    template.clear_runtime_caches()
    other_template = copy.copy(template)
    other_template._is_query_view = False

    view = perf_database._get_configured_database_view(template, "hybrid", None)
    enum_view = perf_database._get_configured_database_view(
        template,
        common.DatabaseMode.HYBRID,
        common.ALL_TRANSFERS,
    )
    list_view = perf_database._get_configured_database_view(
        template,
        common.DatabaseMode.HYBRID,
        list(common.TransferKind),
    )
    other_view = perf_database._get_configured_database_view(other_template, "HYBRID", "aggressive")

    assert view is enum_view is list_view
    assert other_view is not view
    assert view._root_database_template is template
    assert other_view._root_database_template is other_template
    template.clear_runtime_caches()


@pytest.mark.usefixtures("raw_data_coordinates")
def test_clearing_template_runtime_caches_refreshes_configured_copy(perf_database):
    from aisim_core.sdk import common

    template = perf_database.get_database("b200_sxm", "trtllm", "1.3.0rc20", database_mode="SILICON")
    template.clear_runtime_caches()
    old_marker = object()
    new_marker = object()
    template._configured_view_marker = old_marker

    try:
        first = perf_database._get_configured_database_view(template, common.DatabaseMode.HYBRID, "off")
        template._configured_view_marker = new_marker
        cached = perf_database._get_configured_database_view(template, common.DatabaseMode.HYBRID, "off")

        assert cached is first
        assert cached._configured_view_marker is old_marker

        template.clear_runtime_caches()
        refreshed = perf_database._get_configured_database_view(template, common.DatabaseMode.HYBRID, "off")

        assert refreshed is not first
        assert refreshed._configured_view_marker is new_marker
    finally:
        del template._configured_view_marker
        template.clear_runtime_caches()


@pytest.mark.usefixtures("raw_data_coordinates")
def test_configured_view_rejects_incompatible_shared_layer_template(perf_database):
    from aisim_core.sdk import common

    silicon_template = perf_database.get_database("b200_sxm", "trtllm", "1.3.0rc20", database_mode="SILICON")

    with pytest.raises(ValueError, match="use get_database_view"):
        perf_database._get_configured_database_view(silicon_template, common.DatabaseMode.EMPIRICAL)


# The global util-grid cache (and its eager eviction on in-place mode/policy
# mutation) retired with the estimation math (#1357 PR-5):
# ``util_empirical.clear_grid_cache`` is a compat no-op and the engine owns
# grid state. The surviving lru-cache eviction on mode rotation is pinned in
# tests/unit/sdk/database/test_attention.py::test_default_database_mode.


def test_clear_database_runtime_caches_clears_matching_cached_database_once(perf_database):
    class FakeDatabase:
        def __init__(self):
            self.clear_count = 0

        def clear_runtime_caches(self):
            self.clear_count += 1

    keep_db = FakeDatabase()
    clear_db = FakeDatabase()
    cache_snapshot = dict(perf_database.databases_cache)
    try:
        perf_database.databases_cache.clear()
        perf_database.databases_cache[("root", "system", False, False)]["backend"]["1.0.0"] = clear_db
        perf_database.databases_cache[("root", "system", True, False)]["backend"]["1.0.0"] = clear_db
        perf_database.databases_cache[("root", "system", False, False)]["backend"]["2.0.0"] = keep_db
        perf_database.databases_cache[("root", "other-system", False, False)]["backend"]["1.0.0"] = keep_db

        perf_database.clear_database_runtime_caches("system", "backend", "1.0.0")

        assert clear_db.clear_count == 1
        assert keep_db.clear_count == 0
    finally:
        perf_database.databases_cache.clear()
        perf_database.databases_cache.update(cache_snapshot)


def test_unload_database_removes_matching_database_and_clears_runtime_cache(perf_database):
    class FakeDatabase:
        def __init__(self):
            self.clear_count = 0

        def clear_runtime_caches(self):
            self.clear_count += 1

    keep_db = FakeDatabase()
    unload_db = FakeDatabase()
    cache_snapshot = dict(perf_database.databases_cache)
    try:
        perf_database.databases_cache.clear()
        perf_database.databases_cache[("root", "system", False, False)]["backend"]["1.0.0"] = unload_db
        perf_database.databases_cache[("root", "system", False, False)]["backend"]["2.0.0"] = keep_db
        perf_database.databases_cache[("root", "other-system", False, False)]["backend"]["1.0.0"] = keep_db

        perf_database.unload_database("system", "backend", "1.0.0")

        assert unload_db.clear_count == 1
        assert perf_database.databases_cache[("root", "system", False, False)]["backend"] == {"2.0.0": keep_db}
        assert perf_database.databases_cache[("root", "other-system", False, False)]["backend"]["1.0.0"] is keep_db
    finally:
        perf_database.databases_cache.clear()
        perf_database.databases_cache.update(cache_snapshot)
