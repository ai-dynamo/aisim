# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the attention kernel-lane precedence machinery (AIC-1715/1716).

The per-call Python query stack that used to walk these tables directly
retired with the deprecation-cleanup PR (#1357 PR-5 / Phase 3 PR7); per-op
attention VALUES now come only from the compiled Rust engine, anchored by the
frozen parity goldens (single-oracle rule, see
``.claude/rules/rust-core/parity.md``). What stays Python-owned, and is
tested here, is lane PRECEDENCE RESOLUTION: given a database identity
(backend/version/sm_version), an optional ``attention_backend`` override, and
a loaded table's own kernel_source lanes, compute the concrete walk order
(pinned intent -> requested-version lanes -> shared-only donor lanes, with
each provenance tier ranked by measured coverage).
That order is serialized verbatim onto the op spec and the Rust engine
replays it without any lane-vocabulary knowledge of its own.

Rebase-4 review (AIC-1715/1716, Blocker 1): the donor/leftover density tiers
were inert in production because ``resolved_lane_order_for_op`` read density
off ``database._context_attention_data`` / ``_generation_attention_data`` --
the lane-BLIND ``table_view`` rehydration (enum-keyed top level, first-lane-
wins), never the real by-lane query structure. ``_StubDatabase`` below
mirrors that real collapsed shape (instead of a lane-keyed dict that made the
old tests blind to exactly this bug), and ``resolved_lane_order_for_op``'s
density fetch is routed to the stub's own ``lane_density`` through the same
``fetch_attention_lane_density`` seam production uses (see
``_route_lane_density_through_the_stub`` below) -- so the tests exercise the
real wiring, not just ``lane_walk_order``'s ranking math in isolation.
"""

import copy
import pickle

import pytest

from aisim_core.sdk.common import FMHAQuantMode, KVCacheQuantMode

pytestmark = pytest.mark.unit

# Fixed physical-key components used across tests
QM = FMHAQuantMode.bfloat16
KCD = KVCacheQuantMode.bfloat16
KV_N = 0  # n == kv_n → normalised to 0 by loader
HEAD = 128
WIN = 0
N = 8
B = 1

# ---------------------------------------------------------------------------
# Lane-aware query paths (AIC-1715 Task 3)
# ---------------------------------------------------------------------------

_LANE_DEFAULTS_YAML = """\
# Test fixture: minimal copy of attention_lane_defaults.yaml
sglang:
  "0.5.14":
    90: fa3
    100: triton
    103: triton
    120: flashinfer
"""

# The two lanes carry the SAME grid with latencies differing by a constant
# factor, so any homogeneous interpolation reproduces the ratio exactly.
_SLOW_LATENCY = 1.0
_FAST_LATENCY = 0.25
_LANE_RATIO = _FAST_LATENCY / _SLOW_LATENCY

_CTX_DEPTH = 5  # [fmha][kv][kv_n][head][window]
_GEN_DEPTH = 4  # [kv][kv_n][head][window]

_GRID_N = (8, 16)
_GRID_S = (32, 64, 128)
_GRID_B = (1, 2)


@pytest.fixture
def lane_systems_root(tmp_path):
    """systems_root holding the framework-default lane map (sglang 0.5.14)."""
    root = tmp_path / "systems"
    root.mkdir()
    (root / "attention_lane_defaults.yaml").write_text(_LANE_DEFAULTS_YAML, encoding="utf-8")
    return str(root)


class _LoadedLanes(dict):
    """Minimal stand-in for ``LoadedOpData``: a mapping that is always loaded."""

    loaded = True

    def raise_if_not_loaded(self):
        return None


def _leaf(latency):
    return {"latency": latency, "power": 0.0, "energy": 0.0}


def _ctx_lane(latency, head_size=HEAD):
    """[fmha][kv][kv_n][head][window][n][s][b] slice for one lane."""
    return {
        QM: {
            KCD: {
                KV_N: {
                    head_size: {WIN: {n: {s: {b: _leaf(latency) for b in _GRID_B} for s in _GRID_S} for n in _GRID_N}}
                }
            }
        }
    }


def _gen_lane(latency, head_size=HEAD):
    """[kv][kv_n][head][window][n][b][s] slice for one lane."""
    return {
        KCD: {
            KV_N: {head_size: {WIN: {n: {b: {s: _leaf(latency) for s in _GRID_S} for b in _GRID_B} for n in _GRID_N}}}
        }
    }


def _count_leaves(node) -> int:
    """Number of ``{"latency": ..., ...}`` leaves nested anywhere below ``node``."""
    if isinstance(node, dict) and "latency" in node:
        return 1
    return sum(_count_leaves(child) for child in node.values())


def _slices_at(node, remaining: int) -> list:
    """Every subtree exactly ``remaining`` dict-levels below ``node`` (one entry
    per distinct physical-key coordinate -- a "slice")."""
    if remaining == 0:
        return [node]
    out: list = []
    for child in node.values():
        out.extend(_slices_at(child, remaining - 1))
    return out


def _density(table: dict, depth: int) -> dict[str, tuple[int, int]]:
    """Test-only: ``{lane: (slice_count, row_count)}`` from a lane-keyed
    fixture table, mirroring what the Rust engine's
    ``AttentionTable::context_lanes``/``generation_lanes`` compute from the
    real by-lane query structure (``lane_density<K>`` in
    ``perf_database/attention.rs``). Production gets this from
    ``engine_table_view.fetch_attention_lane_density``; these fixtures build
    it directly from a hand-constructed lane-keyed table instead, since there
    is no live Rust engine in these lightweight unit tests (same reason
    ``conftest.py``'s ``stub_perf_db``/``comprehensive_perf_db`` fixtures
    route ``fetch_table_view`` rather than build a real one).
    """
    out: dict[str, tuple[int, int]] = {}
    for lane, blob in table.items():
        slices = _slices_at(blob, depth)
        out[lane] = (len(slices), sum(_count_leaves(s) for s in slices))
    return out


class _StubDatabase:
    """Minimal PerfDatabase stand-in exercising the real lane-resolution surface.

    ``resolve_lane_order`` reads backend/version/sm_version/systems_root
    (unchanged from before). ``_context_attention_data`` /
    ``_generation_attention_data`` mirror the REAL post-rebase shape: lane-
    BLIND, enum-keyed (first lane wins by construction order) -- exactly the
    ``table_view`` rehydration that made Blocker 1's donor/leftover tiers
    read ``{}`` in production. The REAL by-lane density (mirroring
    ``AttentionTable::context_lanes``/``generation_lanes``) lives separately
    on ``self.lane_density``, reachable only through
    ``fetch_attention_lane_density`` (routed to it by
    ``_route_lane_density_through_the_stub`` below) -- never through the two
    blind attributes, so a regression that reads density off them again
    would make these tests fail exactly like production did.
    """

    def __init__(
        self,
        systems_root,
        context_lanes=None,
        generation_lanes=None,
        *,
        primary_context_lanes=None,
        primary_generation_lanes=None,
        sm_version=103,
    ):
        self.system = "test_system"
        self.backend = "sglang"
        self.version = "0.5.14"
        self.systems_root = systems_root
        self.enable_shared_layer = False
        self.system_spec = {
            "data_dir": "data",
            "gpu": {
                "sm_version": sm_version,
                "mem_bw": 1.0e6,
                "bfloat16_tc_flops": 1.0e6,
                "fp8_tc_flops": 2.0e6,
            },
        }
        context_lanes = context_lanes or {}
        generation_lanes = generation_lanes or {}
        # Lane-blind rehydration stand-in (table_view shape): first lane
        # (dict insertion order) wins per enum-keyed coordinate, exactly like
        # the real collapsed view. Never read for density/ranking.
        self._context_attention_data = _LoadedLanes(next(iter(context_lanes.values()), {}))
        self._generation_attention_data = _LoadedLanes(next(iter(generation_lanes.values()), {}))
        self._raw_generation_attention_data = self._generation_attention_data
        # The REAL by-lane density source, fed through
        # fetch_attention_lane_density by the routing fixture below.
        self.lane_density = {
            "_context_attention_data": _density(context_lanes, _CTX_DEPTH),
            "_generation_attention_data": _density(generation_lanes, _GEN_DEPTH),
        }
        self.primary_lane_density = {
            "_context_attention_data": _density(
                context_lanes if primary_context_lanes is None else primary_context_lanes, _CTX_DEPTH
            ),
            "_generation_attention_data": _density(
                generation_lanes if primary_generation_lanes is None else primary_generation_lanes, _GEN_DEPTH
            ),
        }


@pytest.fixture(autouse=True)
def _route_lane_density_through_the_stub(monkeypatch):
    """``resolved_lane_order_for_op`` fetches density through
    ``engine_table_view.fetch_attention_lane_density`` -> the live Rust
    engine in production. Route ``_StubDatabase`` instances to their own
    ``lane_density`` attribute instead -- the same no-live-engine-in-a-unit-
    test seam ``tests/unit/sdk/database/conftest.py`` already uses for
    ``fetch_table_view`` (``stub_perf_db`` / ``comprehensive_perf_db``).
    """
    import aisim_core.sdk.engine_table_view as _etv

    real_fetch = _etv.fetch_attention_lane_density

    def _fetch(database, attribute, *, shared_layer=None):
        if isinstance(database, _StubDatabase):
            density = database.primary_lane_density if shared_layer is False else database.lane_density
            return density.get(attribute, {})
        return real_fetch(database, attribute, shared_layer=shared_layer)

    monkeypatch.setattr(_etv, "fetch_attention_lane_density", _fetch)


def test_engine_spec_schema_version_includes_kda_dtype_msa_architecture_and_qwen38():
    """KDA recurrent dtype extends the positional op payload (schema 32);
    schema 33 adds the MSA module's per-checkpoint architecture between
    ``scale_factor`` and ``num_heads``; the Qwen3.8 SGLang ops follow (34)."""
    from aisim_core.sdk import engine

    assert engine.ENGINE_SPEC_SCHEMA_VERSION == 34


def test_lanes_outside_the_known_vocabulary_stay_reachable():
    """Collected ``kernel_source`` labels are richer than the resolver's lane
    vocabulary — trtllm ships ``torch_flow*``, vllm ships ``vllm_*``, and neither
    has a ``"default"`` lane. Those rows must still be reachable (they are the
    ONLY rows there), after every named lane in the resolved order."""
    from aisim_core.sdk.operations.attention import lane_walk_order

    raw = {"torch_flow": _ctx_lane(_SLOW_LATENCY), "torch_flow_flashinfer": _ctx_lane(_FAST_LATENCY)}

    # Hand-specified orders are honoured verbatim (no tier split), leftovers
    # ride behind them; the two here are equally dense, so the name breaks the tie.
    order = lane_walk_order(_density(raw, _CTX_DEPTH), ("triton", "default"))
    assert order == ("triton", "default", "torch_flow", "torch_flow_flashinfer")
    assert lane_walk_order({}, ("triton", "default")) == ("triton", "default")


def test_donor_tier_prefers_the_data_richest_lane_over_the_alphabetic_one(lane_systems_root):
    """Gap-fill donors are ranked by measured coverage, not by name.

    On gb200/sglang the resolver's alphabetical donor tier let ``flashinfer``
    (10 slices / 2 584 rows) preempt ``trtllm_mha`` (64 / 31 141) purely because
    "f" < "t". The map-resolved head lane keeps its position; only the donor
    tiers re-order.
    """
    from aisim_core.sdk.operations.attention import lane_walk_order, resolve_lane_order

    sparse = _ctx_lane(_SLOW_LATENCY, head_size=64)  # 1 slice
    dense = _ctx_lane(_FAST_LATENCY, head_size=64)
    for extra_head in (256, 512):
        dense[QM][KCD][KV_N][extra_head] = _ctx_lane(_FAST_LATENCY, head_size=extra_head)[QM][KCD][KV_N][extra_head]

    db = _StubDatabase(lane_systems_root, context_lanes={"flashinfer": sparse, "trtllm_mha": dense})

    order = lane_walk_order(db.lane_density["_context_attention_data"], resolve_lane_order(db))

    assert order[0] == "triton", "the map-resolved head lane keeps its position"
    assert order.index("trtllm_mha") < order.index("flashinfer"), "denser donor must precede the sparser one"
    assert order[-1] == "default", "'default' stays the last resort of the known-lane tier"


def test_ties_on_slice_count_are_broken_by_row_count():
    """vllm's context table carries ``…trtllmprefill`` and ``…trtllmdecode`` with
    an IDENTICAL slice footprint; only the row count identifies the substantive
    lane, and a name tie-break would hand the context table to the decode variant."""
    from aisim_core.sdk.operations.attention import lane_walk_order

    prefill = _ctx_lane(_SLOW_LATENCY)  # full (n, s, b) grid
    decode = _ctx_lane(_FAST_LATENCY)
    # Same single slice, far fewer measured points.
    decode[QM][KCD][KV_N][HEAD][WIN] = {_GRID_N[0]: {_GRID_S[0]: {_GRID_B[0]: _leaf(_FAST_LATENCY)}}}

    raw = {"vllm_flashinfer_trtllmdecode": decode, "vllm_flashinfer_trtllmprefill": prefill}

    order = lane_walk_order(_density(raw, _CTX_DEPTH), ("triton", "default"))
    leftovers = [lane for lane in order if lane.startswith("vllm_")]
    assert leftovers == ["vllm_flashinfer_trtllmprefill", "vllm_flashinfer_trtllmdecode"]


def test_pinned_override_head_is_exempt_from_donor_density_ranking(lane_systems_root):
    """An EXPLICIT ``attention_backend`` override heads the walk even when a
    donor lane is denser — density ranks donors, never the pin.

    Regression (AIC-1715/1716): the tier split used to be reconstructed from the
    flat tuple, and a pin of ``fa3`` is byte-identical to the unpinned
    alphabetical donor tier (``fa3`` sorts first), so the override collapsed into
    the donor tier and the densest lane took the head.
    """
    from aisim_core.sdk.operations.attention import lane_walk_order, resolve_lane_order

    sparse = _ctx_lane(_SLOW_LATENCY, head_size=64)
    dense = _ctx_lane(_FAST_LATENCY, head_size=64)
    for extra_head in (256, 512):
        dense[QM][KCD][KV_N][extra_head] = _ctx_lane(_FAST_LATENCY, head_size=extra_head)[QM][KCD][KV_N][extra_head]
    # sm 999 has no entry in the fixture map: the override is the ONLY pin.
    db = _StubDatabase(lane_systems_root, context_lanes={"fa3": sparse, "trtllm_mha": dense}, sm_version=999)

    order = lane_walk_order(db.lane_density["_context_attention_data"], resolve_lane_order(db, "fa3"))

    assert order[0] == "fa3", f"the explicit override must head the walk; got {order}"
    assert order[1] == "trtllm_mha", f"the denser donor ranks first WITHIN the donor tier; got {order}"


def test_pinned_framework_default_head_is_exempt_from_donor_density_ranking(lane_systems_root):
    """The framework-default map lane heads the walk even when a donor is denser.

    Same regression as the override case, on the sm90 map entry (``fa3``): the
    reconstruction classified the pinned head as donor tier, so the densest lane
    silently replaced the framework default the map exists to express.
    """
    from aisim_core.sdk.operations.attention import lane_walk_order, resolve_lane_order

    sparse = _ctx_lane(_SLOW_LATENCY, head_size=64)
    dense = _ctx_lane(_FAST_LATENCY, head_size=64)
    for extra_head in (256, 512):
        dense[QM][KCD][KV_N][extra_head] = _ctx_lane(_FAST_LATENCY, head_size=extra_head)[QM][KCD][KV_N][extra_head]
    db = _StubDatabase(lane_systems_root, context_lanes={"fa3": sparse, "trtllm_mha": dense}, sm_version=90)

    order = lane_walk_order(db.lane_density["_context_attention_data"], resolve_lane_order(db))

    assert order[0] == "fa3", f"sglang 0.5.14 @ sm90 maps to fa3; it must head the walk; got {order}"
    assert order[1] == "trtllm_mha", f"the denser donor ranks first WITHIN the donor tier; got {order}"
    assert order[-1] == "default", "'default' stays the last resort of the known-lane tier"


# ---------------------------------------------------------------------------
# Production-wiring regressions (rebase-4 review, Blocker 1): the tests above
# probe lane_walk_order's ranking math directly, given a density dict the
# test already computed correctly -- which is exactly why they stayed green
# while the real bug (resolved_lane_order_for_op reading density off the
# lane-blind _context_attention_data/_generation_attention_data instead of
# fetch_attention_lane_density) shipped undetected. These two exercise the
# actual entry point end to end against a lane-blind stub.
# ---------------------------------------------------------------------------


def test_resolved_lane_order_for_op_ranks_donors_from_real_density_not_the_blind_view(lane_systems_root):
    """``resolved_lane_order_for_op`` (called from ``engine.py`` at spec-build
    time) must rank donor lanes from the REAL by-lane density, never from
    ``database._context_attention_data`` directly. That attribute is
    lane-BLIND on this stub (enum-keyed, first-lane-wins) exactly like the
    real post-rebase rehydration; reading it for density yields ``{}`` and
    donors fall back to alphabetical order (``'flashinfer'`` before
    ``'trtllm_mha'``) -- the production bug this guards against.
    """
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    sparse = _ctx_lane(_SLOW_LATENCY, head_size=64)  # 1 slice
    dense = _ctx_lane(_FAST_LATENCY, head_size=64)
    for extra_head in (256, 512):
        dense[QM][KCD][KV_N][extra_head] = _ctx_lane(_FAST_LATENCY, head_size=extra_head)[QM][KCD][KV_N][extra_head]
    db = _StubDatabase(lane_systems_root, context_lanes={"flashinfer": sparse, "trtllm_mha": dense})

    # Structural guard: the stub really does mirror the lane-blind shape.
    assert QM in db._context_attention_data
    assert "flashinfer" not in db._context_attention_data
    assert "trtllm_mha" not in db._context_attention_data

    order = resolved_lane_order_for_op(db, "_context_attention_data")

    assert order[0] == "triton", "the map-resolved head lane keeps its position"
    assert order.index("trtllm_mha") < order.index("flashinfer"), (
        f"denser donor must precede the sparser one; got {order} (alphabetical "
        "order here means density was read from the lane-blind view)"
    )


def test_resolved_lane_order_for_op_fails_closed_on_an_unmapped_backend_version(lane_systems_root):
    """An unmapped (backend, version) with no override resolves NO evidence of
    the framework default (empty pinned head, no map entry), so the walk must
    FAIL CLOSED to ``["default"]`` — the pre-density behavior, relying on the
    Rust-side ``lane_slice`` BTreeMap fallback — rather than density-rank the
    table's lanes and silently crown the densest donor as if it were the
    framework default (PR #1519 review, jasonqinzhou P1: shipped B200 vllm
    0.22.0/0.19.0 tables have no map entry).
    """
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    raw = {"torch_flow": _ctx_lane(_SLOW_LATENCY), "torch_flow_flashinfer": _ctx_lane(_FAST_LATENCY)}
    db = _StubDatabase(lane_systems_root, context_lanes=raw)
    db.version = "0.5.9"  # below every fixture map entry (floor-match misses) -> no framework-default evidence

    order = resolved_lane_order_for_op(db, "_context_attention_data")

    assert order == ["default"], (
        f"an unmapped version must not consult donor density; got {order} "
        "(the Rust lane_slice fallback still reaches the table's own lanes deterministically)"
    )


def test_resolved_lane_order_for_op_fails_closed_on_a_missing_sm_row(lane_systems_root):
    """A mapped backend/version whose map has no row for THIS sm_version is
    just as unmapped as an unknown version: no override, no evidence, fail
    closed to ``["default"]``."""
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    raw = {"flashinfer": _ctx_lane(_SLOW_LATENCY), "trtllm_mha": _ctx_lane(_FAST_LATENCY)}
    db = _StubDatabase(lane_systems_root, context_lanes=raw, sm_version=999)  # no sm row in the fixture map

    assert resolved_lane_order_for_op(db, "_context_attention_data") == ["default"]


def test_explicit_override_is_translated_to_the_backends_stored_labels(lane_systems_root):
    """User-facing override values are the CLI vocabulary (``triton``, ...);
    vllm stores backend-prefixed ``kernel_source`` labels
    (``vllm_triton_attn``, ``vllm_flashinfer*``). The override must pin the
    STORED labels — a verbatim ``triton`` pin can never match a vllm table and
    every query would silently fall through to the density-ranked donor
    (PR #1519 review, jasonqinzhou P1)."""
    from aisim_core.sdk.attention_lanes import resolve_attention_lane_order

    order = resolve_attention_lane_order("vllm", "0.22.0", 100, "triton", lane_systems_root)
    assert order[0] == "vllm_triton_attn"
    assert order.pinned_count == 1

    # The flashinfer pin covers every shipped label spelling, newest first:
    # 0.30.0 persists the FlashInfer trtllm-gen decode kernel, 0.25.0 the
    # flashinfertrtllmapidecode kernel, 0.24.0 splits the lane into trtllm
    # prefill/decode kernels, 0.22.0-era tables carry the single
    # vllm_flashinfer label. The table walk serves the first pinned lane that
    # exists (requested-version lanes first, see
    # test_pinned_override_prefers_the_requested_versions_own_label), so one
    # order fits all.
    order = resolve_attention_lane_order("vllm", "0.24.0", 100, "flashinfer", lane_systems_root)
    assert order[:5] == (
        "vllm_flashinfer_flashinfertrtllmapidecode_trtllm_gen",
        "vllm_flashinfer_flashinfertrtllmapidecode",
        "vllm_flashinfer_trtllmprefill",
        "vllm_flashinfer_trtllmdecode",
        "vllm_flashinfer",
    )
    assert order.pinned_count == 5

    # sglang collects under the user-facing names themselves.
    order = resolve_attention_lane_order("sglang", "0.5.14", 103, "fa3", lane_systems_root)
    assert order[0] == "fa3"


def test_unsupported_backend_override_pairs_are_rejected_not_donor_served(lane_systems_root):
    """An override the backend's tables cannot serve must raise the typed
    error (the CLI reports it as an expected ``Error:`` line) instead of being
    silently accepted and served by an arbitrary donor lane."""
    from aisim_core.sdk.attention_lanes import (
        UnsupportedAttentionBackendError,
        resolve_attention_lane_order,
    )
    from aisim_core.sdk.errors import is_expected_cli_error
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    # fa3 is a Hopper sglang kernel; no vllm table collects it.
    with pytest.raises(UnsupportedAttentionBackendError, match=r"fa3.*vllm"):
        resolve_attention_lane_order("vllm", "0.24.0", 100, "fa3", lane_systems_root)

    # trtllm collects torch_flow* lanes only: no user-facing override maps.
    with pytest.raises(UnsupportedAttentionBackendError):
        resolve_attention_lane_order("trtllm", "1.3.0rc20", 100, "triton", lane_systems_root)

    # "default" (the framework default) stays accepted on every backend.
    assert resolve_attention_lane_order("vllm", "0.24.0", 100, "default", lane_systems_root)

    # The rejection must ESCAPE resolved_lane_order_for_op's degrade-to-
    # ["default"] blanket except — an explicit override is user intent.
    db = _StubDatabase(lane_systems_root, context_lanes={"vllm_triton_attn": _ctx_lane(_FAST_LATENCY)})
    db.backend = "vllm"
    db.version = "0.24.0"
    with pytest.raises(UnsupportedAttentionBackendError) as excinfo:
        resolved_lane_order_for_op(db, "_context_attention_data", "fa3")
    assert is_expected_cli_error(excinfo.value), "must surface as a concise CLI error, not a traceback"


def test_explicit_override_without_database_is_rejected():
    """A missing database cannot silently discard an explicit lane choice."""
    from aisim_core.sdk.errors import UnsupportedAttentionBackendError, is_expected_cli_error
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    with pytest.raises(
        UnsupportedAttentionBackendError,
        match=r"attention_backend='fa3'.*database",
    ) as excinfo:
        resolved_lane_order_for_op(None, "_context_attention_data", "fa3")

    assert is_expected_cli_error(excinfo.value)


@pytest.mark.parametrize("override", [None, "default"], ids=["unset", "default"])
def test_non_specific_override_without_database_uses_default_lane(override):
    """Only non-specific intent may use the database-free safe fallback."""
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    assert resolved_lane_order_for_op(None, "_context_attention_data", override) == ["default"]


def test_explicit_override_propagates_unexpected_density_resolution_failure(lane_systems_root, monkeypatch):
    """Unexpected resolver failures must not silently discard user intent."""
    import aisim_core.sdk.engine_table_view as engine_table_view
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    db = _StubDatabase(lane_systems_root, context_lanes={"fa3": _ctx_lane(_FAST_LATENCY)})

    def _fail_density(*_args, **_kwargs):
        raise RuntimeError("density accessor unavailable")

    monkeypatch.setattr(engine_table_view, "fetch_attention_lane_density", _fail_density)

    with pytest.raises(RuntimeError, match="density accessor unavailable"):
        resolved_lane_order_for_op(db, "_context_attention_data", "fa3")


@pytest.mark.parametrize("override", [None, "default"], ids=["unset", "default"])
def test_framework_default_path_warns_and_falls_back_on_unexpected_density_failure(
    lane_systems_root, monkeypatch, caplog, override
):
    """Only non-specific intent retains the observable safe fallback."""
    import logging

    import aisim_core.sdk.engine_table_view as engine_table_view
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    db = _StubDatabase(lane_systems_root, context_lanes={"triton": _ctx_lane(_FAST_LATENCY)})

    def _fail_density(*_args, **_kwargs):
        raise RuntimeError("density accessor unavailable")

    monkeypatch.setattr(engine_table_view, "fetch_attention_lane_density", _fail_density)

    with caplog.at_level(logging.WARNING, logger="aisim_core.sdk.operations.attention"):
        order = resolved_lane_order_for_op(db, "_context_attention_data", override)

    assert order == ["default"]
    assert "attention lane order unresolvable" in caplog.text
    assert "density accessor unavailable" in caplog.text


@pytest.mark.parametrize("table_attr", ["_context_attention_data", "_generation_attention_data"])
def test_real_shipped_vllm_0220_b200_table_unset_override_fails_closed_and_triton_pins_the_stored_lane(table_attr):
    """Regression on the REAL shipped b200_sxm/vllm/0.22.0 tables (PR #1519
    review, jasonqinzhou P1, both findings):

    - 0.22.0 has no ``attention_lane_defaults.yaml`` entry, so an UNSET
      override must resolve ``["default"]`` — never a density-ranked donor
      pin (the densest lane, e.g. ``vllm_flashinfer``, is not evidence of the
      framework default).
    - An explicit ``triton`` override must pin the STORED label
      ``vllm_triton_attn`` (the user-facing spelling matches no stored lane).
      If that sparse lane misses a slice, every requested-version lane must be
      tried before inherited donor-version lanes.
    - An unsupported pair (``fa3`` on vllm) must raise, not donor-serve.
    """
    from aisim_core.sdk.attention_lanes import UnsupportedAttentionBackendError
    from aisim_core.sdk.engine import _evaluate_single_op
    from aisim_core.sdk.engine_table_view import fetch_attention_lane_density
    from aisim_core.sdk.operations.attention import (
        ContextAttention,
        GenerationAttention,
        resolved_lane_order_for_op,
    )
    from aisim_core.sdk.perf_database import get_database

    db = get_database("b200_sxm", "vllm", "0.22.0", allow_unlisted_version=True)

    # Guard: the real table really does carry prefixed donor lanes a density
    # ranking WOULD have crowned (vllm_flashinfer is the 0.19/0.22 label).
    density = fetch_attention_lane_density(db, table_attr)
    primary_density = fetch_attention_lane_density(db, table_attr, shared_layer=False)
    donor_lanes = set(density) - set(primary_density)
    assert "vllm_triton_attn" in density and "vllm_flashinfer" in density
    assert set(primary_density) == {"vllm_triton_attn", "vllm_flashinfer"}
    assert donor_lanes

    assert resolved_lane_order_for_op(db, table_attr) == ["default"], (
        "unset override on an unmapped shipped version must not silently pick a donor lane"
    )
    assert resolved_lane_order_for_op(db, table_attr, "default") == ["default"]

    order = resolved_lane_order_for_op(db, table_attr, "triton")
    assert order[0] == "vllm_triton_attn", f"explicit triton must select the stored triton rows; got {order}"
    assert order.index("vllm_flashinfer") < min(order.index(lane) for lane in donor_lanes), order

    # MHA/bfloat16/head-size 64/window 0 is absent from Triton but overlaps
    # the requested 0.22 FlashInfer lane and inherited 0.24 lanes. Only the
    # 0.22 rows carry power, so positive energy proves the primary lane served
    # the query instead of a donor that happened to be denser.
    if table_attr == "_context_attention_data":
        op = ContextAttention("ctx", 1.0, 1, 1, KVCacheQuantMode.bfloat16, FMHAQuantMode.bfloat16, 0, 64)
        query = {"is_context": True, "batch_size": 1, "s": 1}
    else:
        op = GenerationAttention("gen", 1.0, 1, 1, KVCacheQuantMode.bfloat16, 0, 64)
        query = {"is_context": False, "batch_size": 1, "s": 2}

    op._lane_order = order
    selected = _evaluate_single_op(db, op, **query)
    op._lane_order = ["vllm_triton_attn", "vllm_flashinfer"]
    primary = _evaluate_single_op(db, op, **query)
    op._lane_order = ["vllm_triton_attn", *sorted(donor_lanes), "vllm_flashinfer"]
    donor = _evaluate_single_op(db, op, **query)

    assert float(selected) == pytest.approx(float(primary))
    assert selected.energy == pytest.approx(primary.energy)
    assert selected.energy > 0.0
    assert donor.energy == 0.0
    assert float(selected) != pytest.approx(float(donor))

    with pytest.raises(UnsupportedAttentionBackendError):
        resolved_lane_order_for_op(db, table_attr, "fa3")


def test_real_shipped_vllm_0220_b200_override_pin_heads_the_walk_with_its_own_label_first():
    """A pin is explicit intent even when only an inherited version carries it,
    but inside the pinned head the requested version's own label comes first.

    vLLM's ``flashinfer`` override expands to every label the backend has
    collected under. On the requested 0.22 context table only the monolithic
    ``vllm_flashinfer`` label is the version's own measurement; the 0.24 split
    labels exist only in the shared layer. The pinned head stays ahead of
    every non-pinned lane (density tiering must not demote an explicit
    override), and within it the own label leads so the override never
    serves another version's rows while the requested version has its own
    (PR #517 review, simone-chen: on 0.30.0 the 0.24 ``trtllmdecode`` donor
    rows were shadowing the new ``..._trtllm_gen`` primary rows).
    """
    from aisim_core.sdk.engine_table_view import fetch_attention_lane_density
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import get_database

    table_attr = "_context_attention_data"
    db = get_database("b200_sxm", "vllm", "0.22.0", allow_unlisted_version=True)
    primary_lanes = set(fetch_attention_lane_density(db, table_attr, shared_layer=False))
    shared_lanes = set(fetch_attention_lane_density(db, table_attr))
    donor_only_lanes = shared_lanes - primary_lanes

    order = resolved_lane_order_for_op(db, table_attr, "flashinfer")

    pinned = {
        "vllm_flashinfer_flashinfertrtllmapidecode_trtllm_gen",
        "vllm_flashinfer_flashinfertrtllmapidecode",
        "vllm_flashinfer_trtllmprefill",
        "vllm_flashinfer_trtllmdecode",
        "vllm_flashinfer",
    }
    assert order[0] == "vllm_flashinfer"
    assert order[0] in primary_lanes
    assert set(order[: len(pinned)]) == pinned, order
    # The donor-only split labels are still pinned (an explicit override may
    # be served by an inherited version when the requested one lacks the
    # slice), just behind the own label.
    assert "vllm_flashinfer_trtllmprefill" in donor_only_lanes
    assert order.index("vllm_flashinfer_trtllmprefill") < order.index("vllm_triton_attn")


@pytest.mark.parametrize("table_attr", ["_context_attention_data", "_generation_attention_data"])
@pytest.mark.parametrize("override", ["fa3", "fla"])
def test_real_shipped_sglang_0514_b200_rejects_supported_but_absent_override(table_attr, override):
    """Backend-wide vocabulary support is insufficient for explicit intent.

    The shipped B200 SGLang 0.5.14 phase tables carry neither ``fa3`` nor
    ``fla``.  Both names are valid SGLang override spellings, but serializing
    either absent pin ahead of available donors would let Rust silently serve
    a different kernel.  Every loaded phase table must therefore contain at
    least one translated label for a named override.
    """
    from aisim_core.sdk.attention_lanes import UnsupportedAttentionBackendError
    from aisim_core.sdk.engine_table_view import fetch_attention_lane_density
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import get_database

    db = get_database("b200_sxm", "sglang", "0.5.14", allow_unlisted_version=True)
    density = fetch_attention_lane_density(db, table_attr)

    assert set(density) == {"flashinfer", "triton", "trtllm_mha"}
    with pytest.raises(UnsupportedAttentionBackendError, match=rf"{override}.*no .* attention measurements"):
        resolved_lane_order_for_op(db, table_attr, override)


@pytest.mark.parametrize("table_attr", ["_context_attention_data", "_generation_attention_data"])
@pytest.mark.parametrize("override", [None, "default"], ids=["unset", "default"])
def test_vllm_0240_primary_lanes_precede_shared_donors(table_attr, override):
    """A mapped literal ``default`` means framework dispatch, not donor-first.

    Synthetic requested-version lanes model vLLM 0.24.0's split FA3/FA4
    labels, while the shared layer adds a denser donor lane. With no named
    override, requested-version lanes must stay ahead of every donor-version
    lane so donors only fill missing slices; density may rank lanes within
    either provenance tier, never across the tier boundary. Explicit
    ``attention_backend=default`` has the same framework-default semantics as
    an unset override.
    """
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    lane_factory = _ctx_lane if table_attr == "_context_attention_data" else _gen_lane
    primary = {
        "vllm_flash_attn_fa3": lane_factory(_SLOW_LATENCY),
        "vllm_flash_attn_fa4": lane_factory(_FAST_LATENCY),
    }
    donor = lane_factory(_FAST_LATENCY)
    for extra_head in (256, 512):
        if table_attr == "_context_attention_data":
            donor[QM][KCD][KV_N][extra_head] = _ctx_lane(_FAST_LATENCY, head_size=extra_head)[QM][KCD][KV_N][extra_head]
        else:
            donor[KCD][KV_N][extra_head] = _gen_lane(_FAST_LATENCY, head_size=extra_head)[KCD][KV_N][extra_head]

    lanes = {**primary, "vllm_flash_attn": donor}
    database_kwargs = (
        {"context_lanes": lanes, "primary_context_lanes": primary}
        if table_attr == "_context_attention_data"
        else {"generation_lanes": lanes, "primary_generation_lanes": primary}
    )
    db = _StubDatabase(None, **database_kwargs)
    db.backend = "vllm"
    db.version = "0.24.0"

    primary_lanes = set(db.primary_lane_density[table_attr])
    donor_lanes = set(db.lane_density[table_attr]) - primary_lanes

    assert primary_lanes == {"vllm_flash_attn_fa3", "vllm_flash_attn_fa4"}
    assert donor_lanes == {"vllm_flash_attn"}
    assert db.lane_density[table_attr]["vllm_flash_attn"] > max(db.primary_lane_density[table_attr].values()), (
        "the regression needs a donor denser than either primary lane"
    )

    order = resolved_lane_order_for_op(db, table_attr, override)

    assert max(order.index(lane) for lane in primary_lanes) < min(order.index(lane) for lane in donor_lanes), order


# ---------------------------------------------------------------------------
# Qwen3.8-Max per-architecture defaults through the production lane-resolution
# choke point.
# ---------------------------------------------------------------------------

_ARCH_LANE_DEFAULTS_YAML = """\
sglang:
  "0.5.14":
    90: fa3
    100: triton
    103: triton
    120: flashinfer
architectures:
  Qwen3_5MoeForCausalLM:
    sglang:
      "0.5.17":
        90: fa3
        100: trtllm_mha
        103: trtllm_mha
        120: flashinfer
"""

_MAX_ARCHITECTURE = "Qwen3_5MoeForCausalLM"
_CONDGEN_ARCHITECTURE = "Qwen3_5MoeForConditionalGeneration"


@pytest.fixture
def arch_lane_systems_root(tmp_path):
    root = tmp_path / "systems"
    root.mkdir()
    (root / "attention_lane_defaults.yaml").write_text(_ARCH_LANE_DEFAULTS_YAML, encoding="utf-8")
    return str(root)


def _max_db(systems_root, **kwargs):
    db = _StubDatabase(systems_root, sm_version=103, **kwargs)
    db.version = "0.5.17"
    return db


def test_resolved_lane_order_for_op_selects_architecture_default_without_override(arch_lane_systems_root):
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    db = _max_db(
        arch_lane_systems_root,
        context_lanes={"triton": _ctx_lane(_SLOW_LATENCY), "trtllm_mha": _ctx_lane(_FAST_LATENCY)},
    )

    no_architecture = resolved_lane_order_for_op(db, "_context_attention_data", None, None)
    max_architecture = resolved_lane_order_for_op(db, "_context_attention_data", None, _MAX_ARCHITECTURE)

    assert no_architecture[0] == "triton"
    assert max_architecture[0] == "trtllm_mha"


@pytest.mark.parametrize(
    ("override", "expected_lane"),
    [(None, "trtllm_mha"), ("default", "trtllm_mha"), ("triton", "triton")],
    ids=["unset", "default", "named-override"],
)
def test_resolver_honors_architecture_default_and_named_override_on_sm100(
    arch_lane_systems_root, override, expected_lane
):
    from aisim_core.sdk.attention_lanes import resolve_attention_lane_order

    order = resolve_attention_lane_order(
        backend="sglang",
        version="0.5.17",
        sm_version=100,
        override=override,
        systems_root=arch_lane_systems_root,
        architecture=_MAX_ARCHITECTURE,
    )

    assert order[0] == expected_lane


def test_resolved_lane_order_for_op_architecture_default_generation_twin(arch_lane_systems_root):
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    db = _max_db(
        arch_lane_systems_root,
        generation_lanes={"triton": _gen_lane(_SLOW_LATENCY), "trtllm_mha": _gen_lane(_FAST_LATENCY)},
    )

    assert resolved_lane_order_for_op(db, "_generation_attention_data", None, None)[0] == "triton"
    assert resolved_lane_order_for_op(db, "_generation_attention_data", None, _MAX_ARCHITECTURE)[0] == "trtllm_mha"


def test_resolved_lane_order_for_op_override_wins_over_architecture_default(arch_lane_systems_root):
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    db = _max_db(
        arch_lane_systems_root,
        context_lanes={"triton": _ctx_lane(_SLOW_LATENCY), "trtllm_mha": _ctx_lane(_FAST_LATENCY)},
    )
    order = resolved_lane_order_for_op(db, "_context_attention_data", "triton", _MAX_ARCHITECTURE)

    assert order[0] == "triton"
    assert order.count("triton") == 1


def test_resolved_lane_order_for_op_unlisted_architecture_is_unaffected(arch_lane_systems_root):
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op

    db = _max_db(
        arch_lane_systems_root,
        context_lanes={"triton": _ctx_lane(_SLOW_LATENCY), "trtllm_mha": _ctx_lane(_FAST_LATENCY)},
    )
    no_architecture = resolved_lane_order_for_op(db, "_context_attention_data", None, None)
    condgen = resolved_lane_order_for_op(db, "_context_attention_data", None, _CONDGEN_ARCHITECTURE)

    assert no_architecture == condgen
    assert no_architecture[0] == "triton"


def test_lane_order_cache_distinguishes_architectures(arch_lane_systems_root):
    from aisim_core.sdk.operations.attention import resolve_lane_order

    db = _max_db(arch_lane_systems_root)
    assert resolve_lane_order(db, None, _MAX_ARCHITECTURE)[0] == "trtllm_mha"
    assert resolve_lane_order(db, None, _CONDGEN_ARCHITECTURE)[0] == "triton"


# ---------------------------------------------------------------------------
# _lane_order pickle/deepcopy round-trip (rebase-4 review, minor 4): the two
# ops encode it asymmetrically in __getnewargs_ex__ (py_ops.rs) --
# ContextAttention rides it as the 11th POSITIONAL __new__ arg (after
# cp_size), followed by apply_rope, while GenerationAttention carries the
# resolved lane list in the KWARGS dict. Both encodings must
# still round-trip the resolved order through pickle and deepcopy, which
# construct a fresh instance via __new__(*args, **kwargs) rather than
# copying attributes directly.
# ---------------------------------------------------------------------------


def _context_op_with_lane_order(order):
    from aisim_core.sdk import common
    from aisim_core.sdk.operations.attention import ContextAttention

    op = ContextAttention(
        "ctx_attn",
        1.0,
        32,
        8,
        common.KVCacheQuantMode.fp8,
        common.FMHAQuantMode.fp8,
        0,
        128,
        False,
        1,
        apply_rope=False,
    )
    op._lane_order = list(order)
    return op


def _generation_op_with_lane_order(order):
    from aisim_core.sdk import common
    from aisim_core.sdk.operations.attention import GenerationAttention

    op = GenerationAttention("gen_attn", 1.0, 32, 8, common.KVCacheQuantMode.fp8, 0, 128, True)
    op._lane_order = list(order)
    return op


@pytest.mark.parametrize(
    ("build_op", "order"),
    [
        (_context_op_with_lane_order, ["trtllm_mha", "triton", "flashinfer", "fa3", "fla", "default"]),
        (_generation_op_with_lane_order, ["triton", "trtllm_mha", "flashinfer", "fa3", "fla", "default"]),
    ],
    ids=["context_positional_slot_11", "generation_kwargs"],
)
def test_lane_order_survives_pickle_and_deepcopy_round_trip(build_op, order):
    op = build_op(order)
    assert op._lane_order == order  # sanity: the setter under test actually took

    pickled = pickle.loads(pickle.dumps(op))
    assert pickled._lane_order == order, (
        f"__getnewargs_ex__ dropped _lane_order across pickle; got {pickled._lane_order}"
    )

    copied = copy.deepcopy(op)
    assert copied._lane_order == order, (
        f"__getnewargs_ex__ dropped _lane_order across deepcopy; got {copied._lane_order}"
    )
    if build_op is _generation_op_with_lane_order:
        assert op._use_qk_norm is True
        assert pickled._use_qk_norm is True
        assert copied._use_qk_norm is True
    else:
        assert op._apply_rope is False
        assert pickled._apply_rope is False
        assert copied._apply_rope is False


def test_context_rope_policy_is_present_in_rust_wire_spec():
    import json

    op = _context_op_with_lane_order(["triton", "default"])
    spec = json.loads(op._spec_json())["ContextAttention"]

    assert spec["apply_rope"] is False


def test_generation_qk_norm_is_present_in_rust_wire_spec():
    import json

    op = _generation_op_with_lane_order(["triton", "default"])
    spec = json.loads(op._spec_json())["GenerationAttention"]

    assert spec["use_qk_norm"] is True


@pytest.mark.usefixtures("raw_data_coordinates")
def test_generation_qk_norm_contributes_latency_through_python_query():
    from aisim_core.sdk import common
    from aisim_core.sdk.operations.attention import GenerationAttention
    from aisim_core.sdk.perf_database import get_database

    database = get_database("b200_sxm", "vllm", "0.24.0")
    plain = GenerationAttention("gen", 1.0, 64, 4, common.KVCacheQuantMode.fp8, 0, 128, False)
    normalized = GenerationAttention("gen", 1.0, 64, 4, common.KVCacheQuantMode.fp8, 0, 128, True)

    plain_result = plain._engine_query(database, batch_size=32, s=2048, beam_width=1)
    normalized_result = normalized._engine_query(database, batch_size=32, s=2048, beam_width=1)

    assert float(normalized_result) > float(plain_result)
    assert normalized_result.energy == pytest.approx(plain_result.energy)


def test_pinned_override_prefers_the_requested_versions_own_label():
    """An override maps to every label the backend has collected under across
    versions. With shared-layer loading an older version's label is still
    present through backward fill, so the pinned head must rank the labels
    the requested version collected itself first — otherwise an explicit
    ``attention_backend="flashinfer"`` on vLLM 0.30.0 would be served by the
    0.24.0 ``vllm_flashinfer_trtllmdecode`` donor rows instead of the new
    ``..._trtllm_gen`` primary rows (PR #517 review, simone-chen)."""
    from aisim_core.sdk.attention_lanes import LaneOrder
    from aisim_core.sdk.operations.attention import _source_tiered_lane_walk_order

    pinned = (
        "vllm_flashinfer_flashinfertrtllmapidecode_trtllm_gen",
        "vllm_flashinfer_flashinfertrtllmapidecode",
        "vllm_flashinfer_trtllmprefill",
        "vllm_flashinfer_trtllmdecode",
        "vllm_flashinfer",
    )
    order = LaneOrder(pinned + ("vllm_triton_attn",), pinned_count=len(pinned))
    # Shared view: the donor's old label is denser than the new primary one.
    density = {
        "vllm_flashinfer_trtllmdecode": (40, 4000),
        "vllm_flashinfer_flashinfertrtllmapidecode_trtllm_gen": (10, 1000),
        "vllm_triton_attn": (10, 1000),
    }
    # Requested version (0.30.0) collected only the new label.
    primary = {"vllm_flashinfer_flashinfertrtllmapidecode_trtllm_gen": (10, 1000), "vllm_triton_attn": (10, 1000)}
    walk = _source_tiered_lane_walk_order(density, primary, order, pinned)
    assert walk[0] == "vllm_flashinfer_flashinfertrtllmapidecode_trtllm_gen"
    assert walk.index("vllm_flashinfer_flashinfertrtllmapidecode_trtllm_gen") < walk.index(
        "vllm_flashinfer_trtllmdecode"
    )
    assert set(walk[: len(pinned)]) == set(pinned), "the pinned head stays a head; only its internal order changes"

    # 0.24.0 as the requested version: its own split labels lead, the newer
    # labels (reachable only through a newer donor, if at all) follow.
    primary_024 = {"vllm_flashinfer_trtllmdecode": (40, 4000), "vllm_triton_attn": (10, 1000)}
    walk_024 = _source_tiered_lane_walk_order(density, primary_024, order, pinned)
    assert walk_024[0] == "vllm_flashinfer_trtllmdecode"

    # Without a primary view nothing is re-tiered.
    assert _source_tiered_lane_walk_order(density, {}, order, pinned)[: len(pinned)] == pinned


def test_explicit_override_stays_ahead_of_the_framework_default_lane(lane_systems_root):
    """The pinned head holds the explicit override AND the framework-default
    lane, which is a different backend. Only the override's own synonymous
    labels are re-ranked by primary presence: requesting ``trtllm_mha`` where
    the requested version collected only the framework-default Triton lane
    (``trtllm_mha`` inherited from a donor version) must still walk
    ``trtllm_mha`` first, not silently switch to Triton (PR #517 review,
    simone-chen: B200 SGLang 0.5.21 Triton rows + inherited 0.5.14
    ``trtllm_mha`` rows returned Triton's 0.008434 ms instead of the
    requested lane's 0.010391 ms)."""
    from aisim_core.sdk.operations.attention import resolve_lane_order, resolved_lane_order_for_op

    db = _StubDatabase(
        lane_systems_root,
        context_lanes={"triton": _ctx_lane(_FAST_LATENCY), "trtllm_mha": _ctx_lane(_SLOW_LATENCY)},
        primary_context_lanes={"triton": _ctx_lane(_FAST_LATENCY)},
    )
    order = resolve_lane_order(db, "trtllm_mha")
    assert order[: order.pinned_count] == ("trtllm_mha", "triton"), "override first, framework default second"

    walk = resolved_lane_order_for_op(db, "_context_attention_data", "trtllm_mha")
    assert walk[:2] == ["trtllm_mha", "triton"], walk


@pytest.mark.parametrize(
    ("version", "expected_head"),
    [
        ("0.30.0", "vllm_flashinfer_flashinfertrtllmapidecode_trtllm_gen"),
        ("0.25.0", "vllm_flashinfer_flashinfertrtllmapidecode"),
        ("0.24.0", "vllm_flashinfer_trtllmdecode"),
    ],
)
def test_explicit_flashinfer_override_resolves_the_shipped_b200_generation_label(version, expected_head):
    """Real-data companion: on b200 the explicit FlashInfer override must head
    the generation walk with the label the requested vLLM version collected
    (0.25.0 and 0.24.0 are outside the slots on this tree, hence the
    allow_unlisted_version load)."""
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import get_database

    db = get_database("b200_sxm", "vllm", version, allow_unlisted_version=True)
    walk = resolved_lane_order_for_op(db, "_generation_attention_data", "flashinfer")
    assert walk[0] == expected_head, walk


# ---------------------------------------------------------------------------
# Geometry- and phase-aware prefill donor selection (ai-dynamo/aisim#714)
# ---------------------------------------------------------------------------


def _write_vllm_geometry_systems_root(
    tmp_path,
    *,
    donor_rows: dict[str, list],
    primary_rows: dict[str, list],
    include_primary: bool = True,
):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    root = tmp_path / "systems"
    root.mkdir(parents=True, exist_ok=True)
    (root / "b200_sxm.yaml").write_text(
        yaml.safe_dump(
            {
                "data_dir": "data/b200_sxm",
                "gpu": {
                    "sm_version": 100,
                    "mem_bw": 8_000_000_000_000.0,
                    "mem_bw_empirical_scaling_factor": 0.8,
                    "mem_empirical_constant_latency": 0.000003,
                    "bfloat16_tc_flops": 2_250_000_000_000_000.0,
                    "fp8_tc_flops": 4_500_000_000_000_000.0,
                },
                "node": {
                    "num_gpus_per_node": 8,
                    "inter_node_bw": 50_000_000_000.0,
                    "intra_node_bw": 900_000_000_000.0,
                    "p2p_latency": 0.00001,
                },
                "misc": {"nccl_version": "2.26.2"},
            }
        ),
        encoding="utf-8",
    )
    (root / "attention_lane_defaults.yaml").write_text(
        yaml.safe_dump({"vllm": {"0.30.0": {100: "default"}}}),
        encoding="utf-8",
    )
    donor_dir = root / "data/b200_sxm/attention/vllm/0.30.0"
    donor_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(donor_rows), donor_dir / "context_attention_perf.parquet")
    if include_primary:
        primary_dir = root / "data/b200_sxm/attention/vllm/0.31.0"
        primary_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(primary_rows), primary_dir / "context_attention_perf.parquet")
    return root


def _llama_d128_geometry() -> dict[str, object]:
    return {
        "fmha_quant": "bfloat16",
        "kv_quant": "bfloat16",
        "n_kv_lookup": 8,
        "head_size": 128,
        "window_size": 0,
    }


def _ctx_rows(entries: list[tuple[str, int, int, float]]) -> dict[str, list]:
    return {
        "kernel_source": [e[0] for e in entries],
        "attn_dtype": ["bfloat16"] * len(entries),
        "kv_cache_dtype": ["bfloat16"] * len(entries),
        "num_heads": [64] * len(entries),
        "num_key_value_heads": [8] * len(entries),
        "head_dim": [e[1] for e in entries],
        "batch_size": [1] * len(entries),
        "isl": [e[2] for e in entries],
        "window_size": [0] * len(entries),
        "latency": [e[3] for e in entries],
    }


@pytest.mark.parametrize("override", [None, "flashinfer"], ids=["unset", "flashinfer"])
def test_real_loader_prefill_prefers_shared_true_prefill_over_primary_one_token_lane(tmp_path, override):
    """#714: shared true-prefill donor must beat a primary decode-labelled
    one-token lane for exact Llama D128 prefill, under both unset override and
    explicit ``override='flashinfer'``."""
    from aisim_core.sdk.engine import _evaluate_single_op
    from aisim_core.sdk.operations.attention import ContextAttention, resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import PerfDatabase

    systems_root = _write_vllm_geometry_systems_root(
        tmp_path,
        donor_rows=_ctx_rows([("vllm_flashinfer_trtllmprefill", 128, 4096, 234.760717)]),
        primary_rows=_ctx_rows([("vllm_flashinfer_trtllmdecode", 128, 1, 0.054101)]),
    )
    db = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.31.0",
        systems_root=str(systems_root),
        strict_provenance=False,
        database_mode="HYBRID",
    )
    order = resolved_lane_order_for_op(
        db,
        "_context_attention_data",
        override,
        geometry=_llama_d128_geometry(),
    )
    assert order.index("vllm_flashinfer_trtllmprefill") < order.index("vllm_flashinfer_trtllmdecode"), order

    op = ContextAttention("ctx", 1.0, 64, 8, KVCacheQuantMode.bfloat16, FMHAQuantMode.bfloat16, 0, 128)
    op._lane_order = order
    selected = float(_evaluate_single_op(db, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = ["vllm_flashinfer_trtllmprefill"]
    prefill_only = float(_evaluate_single_op(db, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = ["vllm_flashinfer_trtllmdecode"]
    one_token_only = float(_evaluate_single_op(db, op, is_context=True, batch_size=1, s=4096))
    assert selected == pytest.approx(prefill_only)
    assert selected > 234.0
    assert selected != pytest.approx(one_token_only)


@pytest.mark.parametrize(
    "qwen_lane",
    ["vllm_flashinfer_qwen", "vllm_flashinfer_trtllmdecode"],
    ids=["distinct_lane", "same_label_as_donor"],
)
def test_real_loader_unrelated_qwen_d256_rows_do_not_change_llama_d128_prefill(tmp_path, qwen_lane):
    """#714: adding Qwen D256 full-prefill rows to vllm/0.31.0 must leave Llama
    D128's resolved lane order and latency unchanged — even when Qwen shares the
    same lane label as an older one-token D128 donor."""
    from aisim_core.sdk.engine import _evaluate_single_op
    from aisim_core.sdk.operations.attention import ContextAttention, resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import PerfDatabase

    donor_rows = _ctx_rows(
        [
            ("vllm_flashinfer_trtllmprefill", 128, 4096, 234.760717),
            ("vllm_flashinfer_trtllmdecode", 128, 1, 0.054101),
        ]
    )
    base_root = _write_vllm_geometry_systems_root(
        tmp_path / "base",
        donor_rows=donor_rows,
        primary_rows={},
        include_primary=False,
    )
    with_qwen_root = _write_vllm_geometry_systems_root(
        tmp_path / "with_qwen",
        donor_rows=donor_rows,
        primary_rows=_ctx_rows([(qwen_lane, 256, 4096, 12.0)]),
    )

    db_base = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.30.0",
        systems_root=str(base_root),
        strict_provenance=False,
        database_mode="HYBRID",
    )
    db_with_qwen = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.31.0",
        systems_root=str(with_qwen_root),
        strict_provenance=False,
        database_mode="HYBRID",
    )

    base_order = resolved_lane_order_for_op(db_base, "_context_attention_data", geometry=_llama_d128_geometry())
    qwen_order = resolved_lane_order_for_op(db_with_qwen, "_context_attention_data", geometry=_llama_d128_geometry())
    assert qwen_order[:2] == base_order[:2] == ["vllm_flashinfer_trtllmprefill", "vllm_flashinfer_trtllmdecode"]

    op = ContextAttention("ctx", 1.0, 64, 8, KVCacheQuantMode.bfloat16, FMHAQuantMode.bfloat16, 0, 128)
    op._lane_order = base_order
    base_latency = float(_evaluate_single_op(db_base, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = ["vllm_flashinfer_trtllmprefill"]
    prefill_only = float(_evaluate_single_op(db_base, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = qwen_order
    qwen_latency = float(_evaluate_single_op(db_with_qwen, op, is_context=True, batch_size=1, s=4096))
    assert base_latency == pytest.approx(prefill_only)
    assert base_latency > 234.0
    assert qwen_latency == pytest.approx(base_latency)


def test_real_loader_one_token_fallback_prefers_primary_and_current_never_reads_next(tmp_path):
    """#714: when no true-prefill slice exists for D128, fall back cleanly to
    one-token rows (primary before shared); and version 0.30.0 never reads
    rows that live only in 0.31.0."""
    from aisim_core.sdk.operations.attention import resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import PerfDatabase

    systems_root = _write_vllm_geometry_systems_root(
        tmp_path,
        donor_rows=_ctx_rows([("vllm_flashinfer_trtllmprefill", 128, 1, 0.08)]),
        primary_rows=_ctx_rows([("vllm_flashinfer_trtllmdecode", 128, 1, 0.05)]),
    )
    db_next = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.31.0",
        systems_root=str(systems_root),
        strict_provenance=False,
        database_mode="HYBRID",
    )
    order_next = resolved_lane_order_for_op(db_next, "_context_attention_data", geometry=_llama_d128_geometry())
    assert order_next.index("vllm_flashinfer_trtllmdecode") < order_next.index("vllm_flashinfer_trtllmprefill")

    db_current = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.30.0",
        systems_root=str(systems_root),
        strict_provenance=False,
        database_mode="HYBRID",
    )
    order_current = resolved_lane_order_for_op(db_current, "_context_attention_data", geometry=_llama_d128_geometry())
    assert "vllm_flashinfer_trtllmprefill" in order_current
    assert "vllm_flashinfer_trtllmdecode" not in order_current


def _write_vllm_gen_geometry_systems_root(tmp_path, *, donor_rows: dict[str, list], primary_rows: dict[str, list]):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    root = tmp_path / "systems"
    root.mkdir(parents=True, exist_ok=True)
    (root / "b200_sxm.yaml").write_text(
        yaml.safe_dump(
            {
                "data_dir": "data/b200_sxm",
                "gpu": {
                    "sm_version": 100,
                    "mem_bw": 8_000_000_000_000.0,
                    "mem_bw_empirical_scaling_factor": 0.8,
                    "mem_empirical_constant_latency": 0.000003,
                    "bfloat16_tc_flops": 2_250_000_000_000_000.0,
                    "fp8_tc_flops": 4_500_000_000_000_000.0,
                },
                "node": {
                    "num_gpus_per_node": 8,
                    "inter_node_bw": 50_000_000_000.0,
                    "intra_node_bw": 900_000_000_000.0,
                    "p2p_latency": 0.00001,
                },
                "misc": {"nccl_version": "2.26.2"},
            }
        ),
        encoding="utf-8",
    )
    (root / "attention_lane_defaults.yaml").write_text(
        yaml.safe_dump({"vllm": {"0.30.0": {100: "default"}}}),
        encoding="utf-8",
    )
    donor_dir = root / "data/b200_sxm/attention/vllm/0.30.0"
    donor_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(donor_rows), donor_dir / "generation_attention_perf.parquet")
    primary_dir = root / "data/b200_sxm/attention/vllm/0.31.0"
    primary_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(primary_rows), primary_dir / "generation_attention_perf.parquet")
    return root


def _ctx_rows_with_window(entries: list[tuple[str, int, int, int, float]]) -> dict[str, list]:
    return {
        "kernel_source": [e[0] for e in entries],
        "attn_dtype": ["bfloat16"] * len(entries),
        "kv_cache_dtype": ["bfloat16"] * len(entries),
        "num_heads": [64] * len(entries),
        "num_key_value_heads": [8] * len(entries),
        "head_dim": [e[1] for e in entries],
        "batch_size": [1] * len(entries),
        "isl": [e[2] for e in entries],
        "window_size": [e[3] for e in entries],
        "latency": [e[4] for e in entries],
    }


def test_real_loader_xshape_ignores_unrelated_head_size_rows(tmp_path):
    """CodeRabbit #1404: for H96/W0 XSHAPE, lane ranking must score strictly on
    the borrowed ref_head_size slice (H128/W0); unrelated H256/W0 rows in lane A
    must not promote lane A above denser lane B."""
    from aisim_core.sdk.common import DatabaseMode
    from aisim_core.sdk.engine import _evaluate_single_op
    from aisim_core.sdk.operations.attention import ContextAttention, resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import PerfDatabase

    donor_rows = _ctx_rows_with_window(
        [
            ("lane_a", 128, 4096, 0, 120.0),
            ("lane_b", 128, 2048, 0, 80.0),
            ("lane_b", 128, 4096, 0, 240.0),
        ]
    )
    with_h256_rows = _ctx_rows_with_window(
        [
            ("lane_a", 128, 4096, 0, 120.0),
            ("lane_a", 256, 1024, 0, 10.0),
            ("lane_a", 256, 2048, 0, 20.0),
            ("lane_a", 256, 4096, 0, 40.0),
            ("lane_b", 128, 2048, 0, 80.0),
            ("lane_b", 128, 4096, 0, 240.0),
        ]
    )
    geom = {
        "fmha_quant": "bfloat16",
        "kv_quant": "bfloat16",
        "n_kv_lookup": 8,
        "head_size": 96,
        "window_size": 0,
    }
    base_root = _write_vllm_geometry_systems_root(
        tmp_path / "base", donor_rows=donor_rows, primary_rows={}, include_primary=False
    )
    h256_root = _write_vllm_geometry_systems_root(
        tmp_path / "h256", donor_rows=with_h256_rows, primary_rows={}, include_primary=False
    )
    db_base = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.30.0",
        systems_root=str(base_root),
        strict_provenance=False,
        database_mode="EMPIRICAL",
    )
    db_base.set_default_database_mode(DatabaseMode.EMPIRICAL)
    db_h256 = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.30.0",
        systems_root=str(h256_root),
        strict_provenance=False,
        database_mode="EMPIRICAL",
    )
    db_h256.set_default_database_mode(DatabaseMode.EMPIRICAL)
    base_order = resolved_lane_order_for_op(db_base, "_context_attention_data", geometry=geom)
    h256_order = resolved_lane_order_for_op(db_h256, "_context_attention_data", geometry=geom)
    assert base_order[:2] == ["lane_b", "lane_a"]
    assert h256_order[:2] == ["lane_b", "lane_a"]

    op = ContextAttention("ctx", 1.0, 64, 8, KVCacheQuantMode.bfloat16, FMHAQuantMode.bfloat16, 0, 96)
    op._lane_order = base_order
    base_lat = float(_evaluate_single_op(db_base, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = h256_order
    h256_lat = float(_evaluate_single_op(db_h256, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = ["lane_a"]
    lane_a_lat = float(_evaluate_single_op(db_h256, op, is_context=True, batch_size=1, s=4096))
    assert h256_lat == pytest.approx(base_lat)
    assert h256_lat != pytest.approx(lane_a_lat)


def test_real_loader_window_xshape_precedes_window_zero_exact(tmp_path):
    """CodeRabbit #1404: for H96/W4096, Rust borrows requested-window XSHAPE
    (H128/W4096) before falling back to window zero. Adding an unused H96/W0
    row to lane A must not promote lane A above denser lane B."""
    from aisim_core.sdk.common import DatabaseMode
    from aisim_core.sdk.engine import _evaluate_single_op
    from aisim_core.sdk.operations.attention import ContextAttention, resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import PerfDatabase

    base_rows = _ctx_rows_with_window(
        [
            ("lane_a", 128, 4096, 4096, 120.0),
            ("lane_b", 128, 2048, 4096, 80.0),
            ("lane_b", 128, 4096, 4096, 240.0),
        ]
    )
    with_w0_rows = _ctx_rows_with_window(
        [
            ("lane_a", 96, 4096, 0, 15.0),
            ("lane_a", 128, 4096, 4096, 120.0),
            ("lane_b", 128, 2048, 4096, 80.0),
            ("lane_b", 128, 4096, 4096, 240.0),
        ]
    )
    geom = {
        "fmha_quant": "bfloat16",
        "kv_quant": "bfloat16",
        "n_kv_lookup": 8,
        "head_size": 96,
        "window_size": 4096,
    }
    base_root = _write_vllm_geometry_systems_root(
        tmp_path / "base", donor_rows=base_rows, primary_rows={}, include_primary=False
    )
    w0_root = _write_vllm_geometry_systems_root(
        tmp_path / "w0", donor_rows=with_w0_rows, primary_rows={}, include_primary=False
    )
    db_base = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.30.0",
        systems_root=str(base_root),
        strict_provenance=False,
        database_mode="EMPIRICAL",
    )
    db_base.set_default_database_mode(DatabaseMode.EMPIRICAL)
    db_w0 = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.30.0",
        systems_root=str(w0_root),
        strict_provenance=False,
        database_mode="EMPIRICAL",
    )
    db_w0.set_default_database_mode(DatabaseMode.EMPIRICAL)
    base_order = resolved_lane_order_for_op(db_base, "_context_attention_data", geometry=geom)
    w0_order = resolved_lane_order_for_op(db_w0, "_context_attention_data", geometry=geom)
    assert base_order[:2] == ["lane_b", "lane_a"]
    assert w0_order[:2] == ["lane_b", "lane_a"]

    op = ContextAttention("ctx", 1.0, 64, 8, KVCacheQuantMode.bfloat16, FMHAQuantMode.bfloat16, 4096, 96)
    op._lane_order = base_order
    base_lat = float(_evaluate_single_op(db_base, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = w0_order
    w0_lat = float(_evaluate_single_op(db_w0, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = ["lane_a"]
    lane_a_lat = float(_evaluate_single_op(db_w0, op, is_context=True, batch_size=1, s=4096))
    assert w0_lat == pytest.approx(base_lat)
    assert w0_lat != pytest.approx(lane_a_lat)


def test_real_loader_generation_dcp_geometry_resolves_kernel_slice(tmp_path):
    """CodeRabbit #1404: GenerationAttention lane resolution must apply the
    kernel's DCP geometry (n_kernel = n * dcp_size, window_local = ceil(w/dcp))
    so dcp_size=2 selects the (n_kv_lookup=8, window=64) primary lane while
    dcp_size=1 preserves (n_kv_lookup=0, window=128)."""
    from aisim_core.sdk.engine import _evaluate_single_op, _resolve_attention_lane_orders
    from aisim_core.sdk.operations.attention import GenerationAttention
    from aisim_core.sdk.perf_database import PerfDatabase

    def _gen_rows(entries):
        return {
            "kernel_source": [e[0] for e in entries],
            "kv_cache_dtype": ["bfloat16"] * len(entries),
            "num_heads": [e[1] for e in entries],
            "num_key_value_heads": [e[2] for e in entries],
            "head_dim": [128] * len(entries),
            "batch_size": [1] * len(entries),
            "isl": [e[3] for e in entries],
            "step": [0] * len(entries),
            "window_size": [e[4] for e in entries],
            "latency": [e[5] for e in entries],
        }

    # Both lanes exist for both geometries with reversed provenance:
    # - original (n=8, n_kv=8 -> n_kv_lookup=0, window=128): lane_orig is primary
    # - DCP=2    (n=16, n_kv=8 -> n_kv_lookup=8, window=64): lane_dcp is primary
    donor_rows = _gen_rows(
        [
            ("lane_dcp", 8, 8, 1024, 128, 9.0),
            ("lane_orig", 16, 8, 512, 64, 19.0),
        ]
    )
    primary_rows = _gen_rows(
        [
            ("lane_orig", 8, 8, 1024, 128, 1.0),
            ("lane_dcp", 16, 8, 512, 64, 2.0),
        ]
    )
    systems_root = _write_vllm_gen_geometry_systems_root(tmp_path, donor_rows=donor_rows, primary_rows=primary_rows)
    db = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.31.0",
        systems_root=str(systems_root),
        strict_provenance=False,
        database_mode="HYBRID",
    )

    op_dcp1 = GenerationAttention("gen1", 1.0, 8, 8, KVCacheQuantMode.bfloat16, 128, 128, dcp_size=1)
    op_dcp2 = GenerationAttention("gen2", 1.0, 8, 8, KVCacheQuantMode.bfloat16, 128, 128, dcp_size=2)
    _resolve_attention_lane_orders([op_dcp1, op_dcp2], db, None)

    assert op_dcp1._lane_order[0] == "lane_orig", op_dcp1._lane_order
    assert op_dcp2._lane_order[0] == "lane_dcp", op_dcp2._lane_order

    lat_dcp1 = float(_evaluate_single_op(db, op_dcp1, is_context=False, batch_size=1, s=1024))
    lat_dcp2 = float(_evaluate_single_op(db, op_dcp2, is_context=False, batch_size=1, s=1024))
    assert lat_dcp1 == pytest.approx(1.0)
    assert lat_dcp2 == pytest.approx(2.0)


def test_real_loader_primary_xshape_uses_shared_ref_head_size(tmp_path):
    """CodeRabbit #1404 R2: when lane_a has primary H64 + donor H128 and lane_b
    has primary H128, querying H96 must score primary on the merged ref_head_size
    (H128), so lane_b beats lane_a on both context and generation paths."""
    from aisim_core.sdk.common import DatabaseMode
    from aisim_core.sdk.engine import _evaluate_single_op
    from aisim_core.sdk.operations.attention import ContextAttention, GenerationAttention, resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import PerfDatabase

    # Context path
    ctx_donor = _ctx_rows_with_window(
        [
            ("lane_a", 128, 4096, 0, 120.0),
        ]
    )
    ctx_primary = _ctx_rows_with_window(
        [
            ("lane_a", 64, 4096, 0, 10.0),
            ("lane_b", 128, 4096, 0, 240.0),
        ]
    )
    ctx_root = _write_vllm_geometry_systems_root(tmp_path / "ctx", donor_rows=ctx_donor, primary_rows=ctx_primary)
    db_ctx = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.31.0",
        systems_root=str(ctx_root),
        strict_provenance=False,
        database_mode="HYBRID",
    )
    db_ctx.set_default_database_mode(DatabaseMode.EMPIRICAL)
    ctx_geom = {
        "fmha_quant": "bfloat16",
        "kv_quant": "bfloat16",
        "n_kv_lookup": 8,
        "head_size": 96,
        "window_size": 0,
    }
    ctx_order = resolved_lane_order_for_op(db_ctx, "_context_attention_data", geometry=ctx_geom)
    assert ctx_order[:2] == ["lane_b", "lane_a"], ctx_order
    ctx_op = ContextAttention("ctx", 1.0, 64, 8, KVCacheQuantMode.bfloat16, FMHAQuantMode.bfloat16, 0, 96)
    ctx_op._lane_order = ctx_order
    sel_ctx = float(_evaluate_single_op(db_ctx, ctx_op, is_context=True, batch_size=1, s=4096))
    ctx_op._lane_order = ["lane_b"]
    b_ctx = float(_evaluate_single_op(db_ctx, ctx_op, is_context=True, batch_size=1, s=4096))
    assert sel_ctx == pytest.approx(b_ctx)

    # Generation path
    def _gen_rows(entries):
        return {
            "kernel_source": [e[0] for e in entries],
            "kv_cache_dtype": ["bfloat16"] * len(entries),
            "num_heads": [64] * len(entries),
            "num_key_value_heads": [8] * len(entries),
            "head_dim": [e[1] for e in entries],
            "batch_size": [1] * len(entries),
            "isl": [1024] * len(entries),
            "step": [0] * len(entries),
            "window_size": [0] * len(entries),
            "latency": [e[2] for e in entries],
        }

    gen_root = _write_vllm_gen_geometry_systems_root(
        tmp_path / "gen",
        donor_rows=_gen_rows([("lane_a", 128, 3.0)]),
        primary_rows=_gen_rows([("lane_a", 64, 0.5), ("lane_b", 128, 6.0)]),
    )
    db_gen = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.31.0",
        systems_root=str(gen_root),
        strict_provenance=False,
        database_mode="HYBRID",
    )
    db_gen.set_default_database_mode(DatabaseMode.EMPIRICAL)
    gen_geom = {
        "kv_quant": "bfloat16",
        "n_kv_lookup": 8,
        "head_size": 96,
        "window_size": 0,
    }
    gen_order = resolved_lane_order_for_op(db_gen, "_generation_attention_data", geometry=gen_geom)
    assert gen_order[:2] == ["lane_b", "lane_a"], gen_order
    gen_op = GenerationAttention("gen", 1.0, 64, 8, KVCacheQuantMode.bfloat16, 0, 96)
    gen_op._lane_order = gen_order
    sel_gen = float(_evaluate_single_op(db_gen, gen_op, is_context=False, batch_size=1, s=1024))
    gen_op._lane_order = ["lane_b"]
    b_gen = float(_evaluate_single_op(db_gen, gen_op, is_context=False, batch_size=1, s=1024))
    assert sel_gen == pytest.approx(b_gen)


def test_real_loader_xshape_disabled_uses_window_zero_exact(tmp_path):
    """CodeRabbit #1404 R2: when transfer_policy disables XSHAPE, H96/W4096 must
    skip requested-window XSHAPE (H128/W4096) and rank by window-zero own-shape
    coverage (H96/W0) so unused H128/W4096 rows cannot promote lane_a over lane_b."""
    from aisim_core.sdk.common import DatabaseMode
    from aisim_core.sdk.engine import _evaluate_single_op
    from aisim_core.sdk.operations.attention import ContextAttention, resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import PerfDatabase

    rows = _ctx_rows_with_window(
        [
            ("lane_a", 96, 4096, 0, 100.0),
            ("lane_a", 128, 4096, 4096, 12.0),
            ("lane_b", 96, 2048, 0, 60.0),
            ("lane_b", 96, 4096, 0, 200.0),
        ]
    )
    root = _write_vllm_geometry_systems_root(tmp_path, donor_rows=rows, primary_rows={}, include_primary=False)
    db = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.30.0",
        systems_root=str(root),
        strict_provenance=False,
        database_mode="EMPIRICAL",
    )
    db.set_default_database_mode(DatabaseMode.EMPIRICAL)
    db.set_transfer_policy(frozenset())

    geom = {
        "fmha_quant": "bfloat16",
        "kv_quant": "bfloat16",
        "n_kv_lookup": 8,
        "head_size": 96,
        "window_size": 4096,
    }
    order = resolved_lane_order_for_op(db, "_context_attention_data", geometry=geom)
    assert order[:2] == ["lane_b", "lane_a"], order

    op = ContextAttention("ctx", 1.0, 64, 8, KVCacheQuantMode.bfloat16, FMHAQuantMode.bfloat16, 4096, 96)
    op._lane_order = order
    selected = float(_evaluate_single_op(db, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = ["lane_b"]
    b_only = float(_evaluate_single_op(db, op, is_context=True, batch_size=1, s=4096))
    assert selected == pytest.approx(b_only)


def test_real_loader_pinned_override_one_token_not_skipped_for_other_backend(tmp_path):
    """CodeRabbit #1404 R2: an explicit override with an eligible H128 one-token
    slice must stay pinned during H96 XSHAPE selection instead of being skipped
    in favor of another backend's true-prefill H128 slice."""
    from aisim_core.sdk.common import DatabaseMode
    from aisim_core.sdk.engine import _evaluate_single_op
    from aisim_core.sdk.operations.attention import ContextAttention, resolved_lane_order_for_op
    from aisim_core.sdk.perf_database import PerfDatabase

    rows = _ctx_rows_with_window(
        [
            ("vllm_flashinfer_trtllmdecode", 128, 1, 0, 0.05),
            ("vllm_triton_attn", 128, 4096, 0, 234.0),
        ]
    )
    root = _write_vllm_geometry_systems_root(tmp_path, donor_rows=rows, primary_rows={}, include_primary=False)
    db = PerfDatabase(
        system="b200_sxm",
        backend="vllm",
        version="0.30.0",
        systems_root=str(root),
        strict_provenance=False,
        database_mode="EMPIRICAL",
    )
    db.set_default_database_mode(DatabaseMode.EMPIRICAL)

    geom = {
        "fmha_quant": "bfloat16",
        "kv_quant": "bfloat16",
        "n_kv_lookup": 8,
        "head_size": 96,
        "window_size": 0,
    }
    order = resolved_lane_order_for_op(db, "_context_attention_data", "flashinfer", geometry=geom)
    assert order.index("vllm_flashinfer_trtllmdecode") < order.index("vllm_triton_attn"), order

    op = ContextAttention("ctx", 1.0, 64, 8, KVCacheQuantMode.bfloat16, FMHAQuantMode.bfloat16, 0, 96)
    op._lane_order = order
    selected = float(_evaluate_single_op(db, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = ["vllm_flashinfer_trtllmdecode"]
    override_only = float(_evaluate_single_op(db, op, is_context=True, batch_size=1, s=4096))
    op._lane_order = ["vllm_triton_attn"]
    other_only = float(_evaluate_single_op(db, op, is_context=True, batch_size=1, s=4096))
    assert selected == pytest.approx(override_only)
    assert selected != pytest.approx(other_only)
