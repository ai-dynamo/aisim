// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Qwen3.8-Flash-Next QSA attention, PLE and GDN gated norm module measurements.
//!
//! One file, `qwen38_module_perf.parquet`, holds the model-specific module
//! boundaries timed by `collector/sglang/collect_qwen38_module.py`:
//!
//! | column | meaning |
//! |---|---|
//! | `architecture` | always `Qwen4ExpForConditionalGeneration` |
//! | `component` | `qsa`, `qsa_indexer` (optional), `ple`, `ple_gather` (gather evidence; not priced), or `gdn_gated_norm` (optional) |
//! | `phase` | `context` or `generation` (`qsa_indexer`: `generation`) |
//! | `role` | QSA: `target` or `mtp_draft`; QSA indexer, PLE and GDN gated norm: `target` |
//! | `tp_size`, `hidden_size`, `num_heads`, `num_kv_heads` (global), `head_dim` | attention geometry (0 for PLE; the three head columns 0 for the QSA indexer); GDN gated norm: the global GDN value heads in `num_heads`, the value head dimension in `head_dim`, `num_kv_heads` 0 |
//! | `indexer_n_heads`, `indexer_head_dim`, `indexer_budget`, `indexer_compress_ratio` | QSA indexer geometry (0 for PLE) |
//! | `kv_cache_dtype`, `indexer_dtype` | QSA precisions (`none` for PLE and the GDN gated norm) |
//! | `ple_table_dtype` | PLE table dtype (`none` for QSA and the GDN gated norm) |
//! | `batch_size`, `prefix`, `x` | QSA: requests, cached prefix per request (context; 0 for decode), new tokens per request (context) or absolute KV length (decode). QSA indexer: query rows `R`, the absolute KV length `L_short` of all rows but one request's 4, and the absolute KV length `L_long` of those 4 rows (`L_short <= L_long`). PLE and GDN gated norm: `batch_size * x` tokens (token-major: decode `[tokens, 0, 1]`, context `[1, 0, tokens]`) |
//! | `kernel_source` | the timed kernel source; QSA indexer rows name the score kernel's CTAs per query row (`ctas16`, `ctas256`) |
//! | `used_cuda_graph` | whether the timed call ran under the serving CUDA graph |
//! | `measurement_scope` | always `local_compute` (the TP all-reduce is excluded) |
//! | `latency` | milliseconds per layer (QSA indexer: per call of the decode score kernel alone; GDN gated norm: per call of `RMSNormGated`, one per GDN layer) |
//!
//! Only the requested system/backend/version primary file is read: these
//! module measurements are never inherited from other versions, declared
//! donors or other backends. A missing file or key is a coverage gap; a
//! malformed present file is fatal. Within one key the reader interpolates
//! utilization (`SOL / latency`) over the measured axes, holding the
//! boundary utilization outside the measured range, and returns
//! `SOL(query) / utilization`. The decode score kernel of the QSA indexer
//! runs 256 CTAs per query row below a switch row count and 16 from it on
//! (`Qwen38QsaOp`); target decode rows are read only from grid batches on
//! the query's side of that switch.
//!
//! `qsa_indexer` rows time that score kernel alone on synthetic keys, keyed
//! like the target `qsa` decode rows but without the attention heads
//! (`num_heads`, `num_kv_heads`, `head_dim`), which the kernel does not read
//! and the rows record as 0. A file or key without them prices as before.
//! They price how much one request with a longer context than the rest of
//! the batch adds to the indexer (`Qwen38QsaOp`), read piecewise linearly
//! in `R` and over the triangular `(L_short, L_long)` grid
//! (`indexer_triangle`), with the boundary value held outside the measured
//! range.
//!
//! `gdn_gated_norm` rows time SGLang's `RMSNormGated`
//! (`layernorm_gated._layer_norm_fwd_1pass` with a sigmoid gate) on a GDN
//! layer's output and its gate, with chained calls under CUDA-graph replay:
//! contiguous gate for decode, MTP verify and draft (`generation`), serving's
//! strided prefill gate view for `context`. Keyed by phase, TP size, hidden
//! size and the value-head geometry; read as the PLE rows, interpolated in
//! tokens (`Qwen38GatedNormOp`). The loader is strict: a component it does not
//! know fails the whole file.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rustc_hash::FxHashMap;

use super::SourceResolver;
use crate::common::error::AicError;
use crate::operators::qwen38::{ARCHITECTURE, Qwen38GatedNormOp, Qwen38PleOp, Qwen38QsaOp};

pub const BASENAME: &str = "qwen38_module_perf.parquet";

type Curve = BTreeMap<u32, f64>;
type PrefixCurves = BTreeMap<u32, Curve>;
type BatchCurves = BTreeMap<u32, PrefixCurves>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct QsaKey {
    is_context: bool,
    role: String,
    tp_size: u32,
    hidden_size: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    indexer_n_heads: u32,
    indexer_head_dim: u32,
    indexer_budget: u32,
    indexer_compress_ratio: u32,
    kv_cache_dtype: String,
    indexer_dtype: String,
}

impl QsaKey {
    fn of(op: &Qwen38QsaOp) -> Self {
        Self {
            is_context: op.is_context,
            role: op.role.clone(),
            tp_size: op.tp_size,
            hidden_size: op.hidden_size,
            num_heads: op.num_heads,
            num_kv_heads: op.num_kv_heads,
            head_dim: op.head_dim,
            indexer_n_heads: op.indexer_n_heads,
            indexer_head_dim: op.indexer_head_dim,
            indexer_budget: op.indexer_budget,
            indexer_compress_ratio: op.indexer_compress_ratio,
            kv_cache_dtype: op.kv_cache_dtype.mapping().name.to_string(),
            indexer_dtype: op.indexer_dtype.clone(),
        }
    }

    /// The key of the indexer's decode score kernel: this key without the
    /// attention heads (`num_heads`, `num_kv_heads`, `head_dim`), which the
    /// kernel does not read and `qsa_indexer` rows record as 0.
    fn indexer(self) -> Self {
        Self {
            num_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            ..self
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PleKey {
    is_context: bool,
    tp_size: u32,
    hidden_size: u32,
    table_dtype: String,
}

impl PleKey {
    fn of(op: &Qwen38PleOp) -> Self {
        Self {
            is_context: op.is_context,
            tp_size: op.tp_size,
            hidden_size: op.hidden_size,
            table_dtype: op.table_dtype.clone(),
        }
    }
}

#[derive(Default)]
struct Grids {
    qsa: FxHashMap<QsaKey, BatchCurves>,
    /// Indexer score-kernel latency by `R`, then `L_short`, then `L_long`.
    qsa_indexer: FxHashMap<QsaKey, BatchCurves>,
    ple: FxHashMap<PleKey, Curve>,
    gated_norm: FxHashMap<GatedNormKey, Curve>,
}

/// One GDN gated RMSNorm row key: phase, TP size and the value-head geometry
/// (global value heads, value head dimension).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct GatedNormKey {
    is_context: bool,
    tp_size: u32,
    hidden_size: u32,
    num_heads: u32,
    head_dim: u32,
}

impl GatedNormKey {
    fn of(op: &Qwen38GatedNormOp) -> Self {
        Self {
            is_context: op.is_context,
            tp_size: op.tp_size,
            hidden_size: op.hidden_size,
            num_heads: op.num_heads,
            head_dim: op.head_dim,
        }
    }
}

pub struct Qwen38ModuleTable {
    path: Option<PathBuf>,
    grids: OnceLock<Result<Grids, String>>,
}

fn invalid(message: impl Into<String>) -> AicError {
    AicError::InvalidPerfData(format!("Qwen3.8 module table: {}", message.into()))
}

impl Qwen38ModuleTable {
    pub fn new(data_root: PathBuf) -> Self {
        Self {
            path: Some(data_root.join(BASENAME)),
            grids: OnceLock::new(),
        }
    }

    /// Exact system/backend/version primary only (family-first or legacy
    /// layout). Declared donors, earlier siblings and cross-backend fill are
    /// never consulted.
    pub fn with_sources(data_root: &Path, resolver: &SourceResolver) -> Result<Self, AicError> {
        let primary = resolver
            .prioritized_sources_for(BASENAME, data_root)?
            .into_iter()
            .find(|source| source.channel == "primary");
        if primary
            .as_ref()
            .is_some_and(|source| source.source.kernel_sources().is_some())
        {
            return Err(invalid("primary kernel_sources filters are not supported"));
        }
        let path = primary.map(|source| source.source.0);
        if let Some(path) = &path {
            let version = data_root.file_name();
            let backend = data_root.parent().and_then(Path::file_name);
            let parent = path.parent();
            if parent.and_then(Path::file_name) != version
                || parent.and_then(Path::parent).and_then(Path::file_name) != backend
            {
                return Err(invalid(
                    "primary source must belong to the requested backend and version",
                ));
            }
        }
        Ok(Self {
            path,
            grids: OnceLock::new(),
        })
    }

    pub fn primary_path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    fn grids(&self) -> Result<&Grids, AicError> {
        self.grids
            .get_or_init(|| match &self.path {
                Some(path) => load(path).map_err(|e| format!("{}: {e}", path.display())),
                None => Ok(Grids::default()),
            })
            .as_ref()
            .map_err(|e| AicError::InvalidPerfData(e.clone()))
    }

    /// Rows that answer this QSA op: its exact key, or for the MTP draft
    /// decode (`mtp_draft`, which SGLang runs only inside the draft worker
    /// and the collector cannot invoke natively) the target decode rows of
    /// the same geometry, read at a context of at most `indexer_budget`
    /// (`query_qsa`). Those rows still run the indexer's projections and its
    /// trivial top-k on the side stream. Where a measured draft cell exists
    /// the operator prices the draft attention from it instead
    /// (`Qwen38QsaOp::draft_attention_ms`).
    fn qsa_rows(&self, op: &Qwen38QsaOp) -> Result<Option<&BatchCurves>, AicError> {
        let grids = self.grids()?;
        let key = QsaKey::of(op);
        if let Some(rows) = grids.qsa.get(&key) {
            return Ok(Some(rows));
        }
        if op.role == "mtp_draft" {
            let target = QsaKey {
                role: "target".into(),
                ..key
            };
            return Ok(grids.qsa.get(&target));
        }
        Ok(None)
    }

    /// Whether this op is answered by another role's rows (the MTP draft
    /// decode reading target decode rows).
    pub fn borrows_target_rows(&self, op: &Qwen38QsaOp) -> Result<bool, AicError> {
        Ok(op.role == "mtp_draft"
            && !self.grids()?.qsa.contains_key(&QsaKey::of(op))
            && self.qsa_rows(op)?.is_some())
    }

    /// Whether the table holds rows that answer this QSA op (see `qsa_rows`).
    pub fn covers_qsa(&self, op: &Qwen38QsaOp) -> Result<bool, AicError> {
        Ok(self.qsa_rows(op)?.is_some())
    }

    /// Whether the table holds rows for this PLE op's exact key.
    pub fn covers_ple(&self, op: &Qwen38PleOp) -> Result<bool, AicError> {
        Ok(self.grids()?.ple.contains_key(&PleKey::of(op)))
    }

    /// Whether the table holds `qsa_indexer` rows for this QSA op's indexer
    /// key (its key without the attention heads).
    pub fn covers_qsa_indexer(&self, op: &Qwen38QsaOp) -> Result<bool, AicError> {
        Ok(self
            .grids()?
            .qsa_indexer
            .contains_key(&QsaKey::of(op).indexer()))
    }

    /// Per-layer QSA latency; `Ok(None)` is a coverage gap. `sol(batch,
    /// prefix, x)` anchors utilization interpolation and boundary holds.
    /// With `cta_switch_rows`, batch grid rows on the other side of the
    /// indexer's CTA switch from `batch` are not read: `batch` and the rows
    /// read are all below it or all at or above it. Beyond the last grid row
    /// on its side the boundary utilization holds; a side without grid rows
    /// reads the whole grid.
    pub fn query_qsa(
        &self,
        op: &Qwen38QsaOp,
        batch: u32,
        prefix: u32,
        x: u32,
        cta_switch_rows: Option<u32>,
        sol: &dyn Fn(f64, f64, f64) -> Result<f64, AicError>,
    ) -> Result<Option<f64>, AicError> {
        let Some(batches) = self.qsa_rows(op)? else {
            return Ok(None);
        };
        let side = switch_side(batches, batch, cta_switch_rows);
        // The MTP draft decode reads the selection its draft extend captured
        // (indexer_budget + ratio - 1 columns, qwen_sparse_attn_backend.py
        // `lookup_mtp_sparse_indices` and `QSAMTPSharedSparseIndices.lookup`)
        // and runs no indexer, so its cost does not grow with the context. A
        // target decode row at x <= indexer_budget scores nothing either: its
        // compressed keys fit the block top-k (mqa.py `min_scored_len`), and the
        // sparse attention reads the whole, budget-sized context. Borrowed rows
        // are read there.
        let x = if self.borrows_target_rows(op)? {
            x.min(op.indexer_budget)
        } else {
            x
        };
        let failure = RefCell::new(None);
        let sol_at = |b: f64, p: f64, w: f64| anchor(sol(b, p, w), &failure);
        let at_batch = |b: f64, prefixes: &PrefixCurves| {
            interpolate(prefixes, f64::from(prefix), |p, curve| {
                interpolate(curve, f64::from(x), |w, latency| sol_at(b, p, w) / latency)
            })
        };
        let util = match side {
            Some(side) => interpolate_within(batches, side, f64::from(batch), at_batch),
            None => interpolate(batches, f64::from(batch), at_batch),
        };
        let latency = sol_at(f64::from(batch), f64::from(prefix), f64::from(x)) / util;
        finish(latency, failure)
    }

    /// Per-call, per-layer latency in ms of the QSA indexer's decode score
    /// kernel at `rows` query rows, one request's 4 rows at absolute KV
    /// length `long` and the others at `short` (at most `long`): piecewise
    /// linear in the measured rows and over the triangular `(short, long)`
    /// grid (`indexer_triangle`), holding the boundary value outside
    /// them. `cta_switch_rows` keeps the rows read on `rows`' side of the CTA
    /// switch, as in [`Self::query_qsa`]. `Ok(None)` when the op's key has
    /// no `qsa_indexer` rows.
    pub fn query_qsa_indexer(
        &self,
        op: &Qwen38QsaOp,
        rows: u32,
        short: f64,
        long: f64,
        cta_switch_rows: Option<u32>,
    ) -> Result<Option<f64>, AicError> {
        let Some(batches) = self.grids()?.qsa_indexer.get(&QsaKey::of(op).indexer()) else {
            return Ok(None);
        };
        let at_rows = |_: f64, shorts: &PrefixCurves| indexer_triangle(shorts, short, long);
        let latency = match switch_side(batches, rows, cta_switch_rows) {
            Some(side) => interpolate_within(batches, side, f64::from(rows), at_rows),
            None => interpolate(batches, f64::from(rows), at_rows),
        };
        if !latency.is_finite() || latency <= 0.0 {
            return Err(invalid(
                "QSA indexer interpolation produced an invalid latency",
            ));
        }
        Ok(Some(latency))
    }

    /// Whether the table holds GDN gated norm rows for this op's exact key.
    pub fn covers_gated_norm(&self, op: &Qwen38GatedNormOp) -> Result<bool, AicError> {
        Ok(self.grids()?.gated_norm.contains_key(&GatedNormKey::of(op)))
    }

    /// Per-layer GDN gated norm latency at `tokens`; `Ok(None)` is a coverage
    /// gap. Read as the PLE rows: the utilisation against the analytical
    /// estimate, interpolated in tokens.
    pub fn query_gated_norm(
        &self,
        op: &Qwen38GatedNormOp,
        tokens: u32,
        sol: &dyn Fn(f64) -> Result<f64, AicError>,
    ) -> Result<Option<f64>, AicError> {
        let grids = self.grids()?;
        let Some(curve) = grids.gated_norm.get(&GatedNormKey::of(op)) else {
            return Ok(None);
        };
        let failure = RefCell::new(None);
        let sol_at = |t: f64| anchor(sol(t), &failure);
        let util = interpolate(curve, f64::from(tokens), |t, latency| sol_at(t) / latency);
        let latency = sol_at(f64::from(tokens)) / util;
        finish(latency, failure)
    }

    /// Per-layer PLE latency at `tokens`; `Ok(None)` is a coverage gap.
    pub fn query_ple(
        &self,
        op: &Qwen38PleOp,
        tokens: u32,
        sol: &dyn Fn(f64) -> Result<f64, AicError>,
    ) -> Result<Option<f64>, AicError> {
        let grids = self.grids()?;
        let Some(curve) = grids.ple.get(&PleKey::of(op)) else {
            return Ok(None);
        };
        let failure = RefCell::new(None);
        let sol_at = |t: f64| anchor(sol(t), &failure);
        let util = interpolate(curve, f64::from(tokens), |t, latency| sol_at(t) / latency);
        let latency = sol_at(f64::from(tokens)) / util;
        finish(latency, failure)
    }
}

fn anchor(value: Result<f64, AicError>, failure: &RefCell<Option<AicError>>) -> f64 {
    match value {
        Ok(value) if value.is_finite() && value > 0.0 => value,
        Ok(_) => {
            failure
                .borrow_mut()
                .get_or_insert(invalid("SOL anchor is not positive"));
            f64::NAN
        }
        Err(err) => {
            failure.borrow_mut().get_or_insert(err);
            f64::NAN
        }
    }
}

fn finish(latency: f64, failure: RefCell<Option<AicError>>) -> Result<Option<f64>, AicError> {
    if let Some(err) = failure.into_inner() {
        return Err(err);
    }
    if !latency.is_finite() || latency <= 0.0 {
        return Err(invalid("interpolation produced an invalid latency"));
    }
    Ok(Some(latency))
}

/// Linear interpolation of `value(coordinate, entry)` between the two
/// bracketing coordinates; outside the measured range the nearest boundary
/// value is held (utilization hold).
fn interpolate<T>(map: &BTreeMap<u32, T>, at: f64, value: impl Fn(f64, &T) -> f64) -> f64 {
    let below = map.range(..=at.floor().max(0.0) as u32).next_back();
    let above = map.range(at.ceil().max(0.0) as u32..).next();
    blend(below, above, at, value)
}

/// One row count's indexer latency at `(short, long)` over its triangular
/// grid of `L_short` curves, each measured only at `L_long >= L_short`.
///
/// `short` is clamped to at most `long`. Between the bracketing grid values
/// `s0 <= short <= s1` it is linear in `L_short`, each curve read at `long`
/// (piecewise linear, holding its end values). When `long < s1` the `s1`
/// curve has no point at `long`: the upper end is then the uniform point
/// `(long, long)`, read on the diagonal between `(s0, s0)` and `(s1, s1)`
/// (each curve read at its own `L_short`, so a curve starting above it
/// holds its first point). Both forms agree at `long = s1`. A uniform query between two grid values
/// thus reads the diagonal. Holding the `s1` curve's first point instead (a
/// triangle-edge hold) would price a uniform length between 32768 and 131072
/// partly at `(131072, 131072)` and overstate it. Outside the grid's
/// `L_short` range the nearest curve holds.
fn indexer_triangle(shorts: &PrefixCurves, short: f64, long: f64) -> f64 {
    let short = short.min(long);
    let read = |curve: &Curve, at: f64| interpolate(curve, at, |_, &latency| latency);
    let below = shorts.range(..=short.floor().max(0.0) as u32).next_back();
    let above = shorts.range(short.ceil().max(0.0) as u32..).next();
    match (below, above) {
        (Some((&s0, low)), Some((&s1, high))) if s1 > s0 => {
            let (s0, s1) = (f64::from(s0), f64::from(s1));
            if long >= s1 {
                let t = (short - s0) / (s1 - s0);
                return (1.0 - t) * read(low, long) + t * read(high, long);
            }
            // s0 <= short <= long < s1.
            let u = (long - s0) / (s1 - s0);
            let uniform = (1.0 - u) * read(low, s0) + u * read(high, s1);
            let t = if long > s0 {
                (short - s0) / (long - s0)
            } else {
                0.0
            };
            (1.0 - t) * read(low, long) + t * uniform
        }
        (Some((_, curve)), _) | (None, Some((_, curve))) => read(curve, long),
        (None, None) => f64::NAN,
    }
}

/// The grid range on `batch`'s side of a CTA switch at `switch_rows` query
/// rows: below it, or at and above it. `None` without a switch or when that
/// side of `map` holds no grid row.
fn switch_side<T>(
    map: &BTreeMap<u32, T>,
    batch: u32,
    switch_rows: Option<u32>,
) -> Option<RangeInclusive<u32>> {
    let switch = switch_rows?;
    // `batch < switch` makes `switch` positive.
    let side = if batch < switch {
        0..=switch - 1
    } else {
        switch..=u32::MAX
    };
    map.range(side.clone()).next().is_some().then_some(side)
}

/// [`interpolate`] over the grid coordinates in `side` only.
fn interpolate_within<T>(
    map: &BTreeMap<u32, T>,
    side: RangeInclusive<u32>,
    at: f64,
    value: impl Fn(f64, &T) -> f64,
) -> f64 {
    let (lo, hi) = (*side.start(), *side.end());
    let floor = at.floor().max(0.0) as u32;
    let ceil = at.ceil().max(0.0) as u32;
    let below = (floor >= lo)
        .then(|| map.range(lo..=floor.min(hi)).next_back())
        .flatten();
    let above = (ceil <= hi)
        .then(|| map.range(ceil.max(lo)..=hi).next())
        .flatten();
    blend(below, above, at, value)
}

fn blend<T>(
    below: Option<(&u32, &T)>,
    above: Option<(&u32, &T)>,
    at: f64,
    value: impl Fn(f64, &T) -> f64,
) -> f64 {
    match (below, above) {
        (Some((&lo, a)), Some((&hi, b))) if hi > lo => {
            let t = (at - f64::from(lo)) / f64::from(hi - lo);
            (1.0 - t) * value(f64::from(lo), a) + t * value(f64::from(hi), b)
        }
        (Some((&lo, a)), _) => value(f64::from(lo), a),
        (None, Some((&hi, b))) => value(f64::from(hi), b),
        (None, None) => f64::NAN,
    }
}

fn load(path: &Path) -> Result<Grids, AicError> {
    if !path.try_exists().map_err(|e| invalid(e.to_string()))? {
        return Ok(Grids::default());
    }
    use super::parquet_loader::PerfReader;
    let reader = PerfReader::open(path)?;
    let architecture = reader.col("architecture")?;
    let component = reader.col("component")?;
    let phase = reader.col("phase")?;
    let role = reader.col("role")?;
    let tp_size = reader.col("tp_size")?;
    let hidden_size = reader.col("hidden_size")?;
    let num_heads = reader.col("num_heads")?;
    let num_kv_heads = reader.col("num_kv_heads")?;
    let head_dim = reader.col("head_dim")?;
    let indexer_n_heads = reader.col("indexer_n_heads")?;
    let indexer_head_dim = reader.col("indexer_head_dim")?;
    let indexer_budget = reader.col("indexer_budget")?;
    let indexer_compress_ratio = reader.col("indexer_compress_ratio")?;
    let kv_cache_dtype = reader.col("kv_cache_dtype")?;
    let indexer_dtype = reader.col("indexer_dtype")?;
    let ple_table_dtype = reader.col("ple_table_dtype")?;
    let batch_size = reader.col("batch_size")?;
    let prefix_col = reader.col("prefix")?;
    let x_col = reader.col("x")?;
    let used_cuda_graph = reader.col("used_cuda_graph")?;
    let measurement_scope = reader.col("measurement_scope")?;
    let kernel_source = reader.col("kernel_source")?;
    let latency_col = reader.col("latency")?;

    let mut grids = Grids::default();
    let mut graphs: FxHashMap<String, bool> = FxHashMap::default();
    for row in reader.rows()? {
        let row = row?;
        if row.str(architecture)? != ARCHITECTURE {
            return Err(invalid(format!("rows must describe {ARCHITECTURE}")));
        }
        let is_context = match row.str(phase)? {
            "context" => true,
            "generation" => false,
            other => return Err(invalid(format!("unknown phase {other:?}"))),
        };
        let (batch, prefix, x) = (row.u32(batch_size)?, row.u32(prefix_col)?, row.u32(x_col)?);
        let latency = row.f64(latency_col)?;
        if batch == 0 || x == 0 || !latency.is_finite() || latency <= 0.0 {
            return Err(invalid("rows require positive work and latency"));
        }
        if row.str(measurement_scope)? != "local_compute"
            || row.str(kernel_source)?.trim().is_empty()
        {
            return Err(invalid(
                "rows require a recorded kernel and local_compute scope",
            ));
        }
        let graph = row.bool_strict(used_cuda_graph)?;
        let component_name = row.str(component)?;
        // One CUDA-graph mode per (component, phase): serving runs each phase
        // under one execution mode.
        if *graphs
            .entry(format!("{component_name}/{is_context}"))
            .or_insert(graph)
            != graph
        {
            return Err(invalid(
                "a component's phase mixes CUDA-graph and eager rows",
            ));
        }
        let qsa_key = |role: String| -> Result<QsaKey, AicError> {
            let key = QsaKey {
                is_context,
                role,
                tp_size: row.u32(tp_size)?,
                hidden_size: row.u32(hidden_size)?,
                num_heads: row.u32(num_heads)?,
                num_kv_heads: row.u32(num_kv_heads)?,
                head_dim: row.u32(head_dim)?,
                indexer_n_heads: row.u32(indexer_n_heads)?,
                indexer_head_dim: row.u32(indexer_head_dim)?,
                indexer_budget: row.u32(indexer_budget)?,
                indexer_compress_ratio: row.u32(indexer_compress_ratio)?,
                kv_cache_dtype: row.str_owned(kv_cache_dtype)?,
                indexer_dtype: row.str_owned(indexer_dtype)?,
            };
            if !matches!(key.kv_cache_dtype.as_str(), "bfloat16" | "fp8")
                || !matches!(key.indexer_dtype.as_str(), "bfloat16" | "fp8_e4m3")
            {
                return Err(invalid("unknown QSA KV or indexer dtype"));
            }
            Ok(key)
        };
        match component_name {
            "qsa_indexer" => {
                let role = row.str_owned(role)?;
                if is_context || role != "target" {
                    return Err(invalid(
                        "QSA indexer rows time the target decode score kernel",
                    ));
                }
                if prefix == 0 || prefix > x {
                    return Err(invalid(
                        "QSA indexer rows need 0 < L_short (prefix) <= L_long (x)",
                    ));
                }
                if grids
                    .qsa_indexer
                    .entry(qsa_key(role)?.indexer())
                    .or_default()
                    .entry(batch)
                    .or_default()
                    .entry(prefix)
                    .or_default()
                    .insert(x, latency)
                    .is_some()
                {
                    return Err(invalid("duplicate QSA indexer key and work coordinate"));
                }
            }
            "qsa" => {
                let role = row.str_owned(role)?;
                if !matches!(role.as_str(), "target" | "mtp_draft")
                    || (is_context && role == "mtp_draft")
                {
                    return Err(invalid(format!("invalid QSA role {role:?}")));
                }
                if !is_context && prefix != 0 {
                    return Err(invalid("decode QSA uses absolute KV length with prefix 0"));
                }
                let key = qsa_key(role)?;
                if grids
                    .qsa
                    .entry(key)
                    .or_default()
                    .entry(batch)
                    .or_default()
                    .entry(prefix)
                    .or_default()
                    .insert(x, latency)
                    .is_some()
                {
                    return Err(invalid("duplicate QSA key and work coordinate"));
                }
            }
            "ple" | "ple_gather" => {
                if prefix != 0 || (is_context && batch != 1) || (!is_context && x != 1) {
                    return Err(invalid(
                        "PLE rows are token-major: context batch 1, decode x 1, prefix 0",
                    ));
                }
                let table_dtype = row.str_owned(ple_table_dtype)?;
                if !matches!(table_dtype.as_str(), "bfloat16" | "float8_e4m3fn") {
                    return Err(invalid("unknown PLE table dtype"));
                }
                if component_name == "ple_gather" {
                    // Evidence for the prefetch-overlap assumption only.
                    continue;
                }
                let key = PleKey {
                    is_context,
                    tp_size: row.u32(tp_size)?,
                    hidden_size: row.u32(hidden_size)?,
                    table_dtype,
                };
                let tokens = batch
                    .checked_mul(x)
                    .ok_or_else(|| invalid("PLE token count overflows"))?;
                if grids
                    .ple
                    .entry(key)
                    .or_default()
                    .insert(tokens, latency)
                    .is_some()
                {
                    return Err(invalid("duplicate PLE key and token count"));
                }
            }
            "gdn_gated_norm" => {
                if row.str(role)? != "target"
                    || prefix != 0
                    || (is_context && batch != 1)
                    || (!is_context && x != 1)
                {
                    return Err(invalid(
                        "GDN gated norm rows are token-major target rows: context batch 1, \
                         decode x 1, prefix 0",
                    ));
                }
                if [kv_cache_dtype, indexer_dtype, ple_table_dtype]
                    .into_iter()
                    .map(|col| row.str(col))
                    .collect::<Result<Vec<_>, _>>()?
                    .iter()
                    .any(|dtype| *dtype != "none")
                {
                    return Err(invalid(
                        "GDN gated norm rows carry no KV, indexer or PLE dtype",
                    ));
                }
                let key = GatedNormKey {
                    is_context,
                    tp_size: row.u32(tp_size)?,
                    hidden_size: row.u32(hidden_size)?,
                    num_heads: row.u32(num_heads)?,
                    head_dim: row.u32(head_dim)?,
                };
                let tokens = batch
                    .checked_mul(x)
                    .ok_or_else(|| invalid("GDN gated norm token count overflows"))?;
                if grids
                    .gated_norm
                    .entry(key)
                    .or_default()
                    .insert(tokens, latency)
                    .is_some()
                {
                    return Err(invalid("duplicate GDN gated norm key and token count"));
                }
            }
            other => return Err(invalid(format!("unknown component {other:?}"))),
        }
    }
    if grids.qsa.is_empty() && grids.ple.is_empty() {
        return Err(invalid("present table holds no priced rows"));
    }
    Ok(grids)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::common::enums::KvCacheQuantMode;
    use crate::operators::qwen38::Qwen38GatedNormOp;
    use crate::operators::qwen38::tests::{gated_norm, ple, qsa};
    use crate::perf_database::energy_test_fixtures::{Col, write_parquet};

    /// Rows `(component, phase, role, batch, prefix, x, latency)` for the
    /// TP2 BF16 test geometry. `qsa_indexer` rows record the attention heads
    /// as 0, as the published rows do.
    pub(crate) fn write_rows(
        path: &Path,
        rows: &[(&'static str, &'static str, &'static str, i64, i64, i64, f64)],
    ) {
        let n = rows.len();
        let qsa_row = |c: &str| matches!(c, "qsa" | "qsa_indexer");
        let int = |name: &'static str, qsa_value: i64| {
            Col::I64(
                name,
                rows.iter()
                    .map(|r| if qsa_row(r.0) { qsa_value } else { 0 })
                    .collect(),
            )
        };
        // The GDN gated norm rows carry the value-head geometry (48 heads of 128).
        let head = |name: &'static str, qsa_value: i64, gated_value: i64| {
            Col::I64(
                name,
                rows.iter()
                    .map(|r| match r.0 {
                        "qsa" => qsa_value,
                        "gdn_gated_norm" => gated_value,
                        _ => 0,
                    })
                    .collect(),
            )
        };
        write_parquet(
            path,
            &[
                Col::Str("framework", vec!["SGLang"; n]),
                Col::Str("version", vec!["0.5.23"; n]),
                Col::Str("device", vec!["test"; n]),
                Col::Str("op_name", rows.iter().map(|r| r.0).collect()),
                Col::Str("kernel_source", vec!["native"; n]),
                Col::Str("architecture", vec![ARCHITECTURE; n]),
                Col::Str("component", rows.iter().map(|r| r.0).collect()),
                Col::Str("phase", rows.iter().map(|r| r.1).collect()),
                Col::Str("role", rows.iter().map(|r| r.2).collect()),
                Col::I64("tp_size", vec![2; n]),
                Col::I64("hidden_size", vec![2560; n]),
                head("num_heads", 24, 48),
                head("num_kv_heads", 2, 0),
                head("head_dim", 256, 128),
                int("indexer_n_heads", 4),
                int("indexer_head_dim", 128),
                int("indexer_budget", 2048),
                int("indexer_compress_ratio", 4),
                Col::Str(
                    "kv_cache_dtype",
                    rows.iter()
                        .map(|r| if qsa_row(r.0) { "bfloat16" } else { "none" })
                        .collect(),
                ),
                Col::Str(
                    "indexer_dtype",
                    rows.iter()
                        .map(|r| if qsa_row(r.0) { "bfloat16" } else { "none" })
                        .collect(),
                ),
                Col::Str(
                    "ple_table_dtype",
                    rows.iter()
                        .map(|r| {
                            if qsa_row(r.0) || r.0 == "gdn_gated_norm" {
                                "none"
                            } else {
                                "float8_e4m3fn"
                            }
                        })
                        .collect(),
                ),
                Col::I64("batch_size", rows.iter().map(|r| r.3).collect()),
                Col::I64("prefix", rows.iter().map(|r| r.4).collect()),
                Col::I64("x", rows.iter().map(|r| r.5).collect()),
                Col::Bool(
                    "used_cuda_graph",
                    rows.iter().map(|r| r.1 == "generation").collect(),
                ),
                Col::Str("measurement_scope", vec!["local_compute"; n]),
                Col::F64("latency", rows.iter().map(|r| r.6).collect()),
            ],
        );
    }

    /// Whether the module table under `dir` holds `qsa_indexer` rows.
    pub(crate) fn holds_indexer_rows(dir: &Path) -> bool {
        let table = Qwen38ModuleTable::new(dir.to_path_buf());
        table
            .grids()
            .is_ok_and(|grids| !grids.qsa_indexer.is_empty())
    }

    fn table(
        rows: &[(&'static str, &'static str, &'static str, i64, i64, i64, f64)],
    ) -> (tempfile::TempDir, Qwen38ModuleTable) {
        let dir = tempfile::tempdir().unwrap();
        write_rows(&dir.path().join(BASENAME), rows);
        let table = Qwen38ModuleTable::new(dir.path().to_path_buf());
        (dir, table)
    }

    #[test]
    fn qsa_exact_points_and_utilization_interpolation() {
        let (_dir, table) = table(&[
            ("qsa", "generation", "target", 1, 0, 1024, 0.10),
            ("qsa", "generation", "target", 1, 0, 4096, 0.20),
            ("qsa", "generation", "target", 4, 0, 1024, 0.16),
            ("qsa", "generation", "target", 4, 0, 4096, 0.30),
        ]);
        let op = qsa(false);
        // A linear SOL makes utilization interpolation exact at the samples.
        let sol = |b: f64, _p: f64, x: f64| Ok(1e-3 * b * x);
        let at = |b, x| table.query_qsa(&op, b, 0, x, None, &sol).unwrap().unwrap();
        assert!((at(1, 1024) - 0.10).abs() < 1e-12);
        assert!((at(4, 4096) - 0.30).abs() < 1e-12);
        let mid = at(1, 2560);
        assert!(mid > 0.10 && mid < 0.20);
        // Beyond the measured range the boundary utilization holds.
        assert!((at(1, 8192) - 0.20 * 2.0).abs() < 1e-12);
        // A different KV dtype or role is a coverage gap, not a fallback.
        let mut fp8 = qsa(false);
        fp8.kv_cache_dtype = KvCacheQuantMode::Fp8;
        assert!(
            table
                .query_qsa(&fp8, 1, 0, 1024, None, &sol)
                .unwrap()
                .is_none()
        );
        assert!(table.covers_qsa(&op).unwrap());
        // The MTP draft decode reads the target decode rows (an upper bound
        // that includes the skipped indexer) when it has none of its own.
        let mut draft = qsa(false);
        draft.role = "mtp_draft".into();
        assert!(table.covers_qsa(&draft).unwrap());
        assert!(table.borrows_target_rows(&draft).unwrap());
        assert!(!table.borrows_target_rows(&op).unwrap());
        assert!(
            (table
                .query_qsa(&draft, 1, 0, 1024, None, &sol)
                .unwrap()
                .unwrap()
                - 0.10)
                .abs()
                < 1e-12
        );
        // Its cost stops growing at the indexer budget (2048): the draft reuses
        // the extend's selection, while the target grows with the context.
        let draft_at = |x| {
            table
                .query_qsa(&draft, 1, 0, x, None, &sol)
                .unwrap()
                .unwrap()
        };
        assert!((draft_at(65536) - draft_at(2048)).abs() < 1e-12);
        assert!(draft_at(2048) < at(1, 4096) && at(1, 65536) > at(1, 4096));
    }

    /// A target decode row at `batch` query rows and KV length 4096.
    fn decode_row(
        batch: i64,
        latency: f64,
    ) -> (&'static str, &'static str, &'static str, i64, i64, i64, f64) {
        ("qsa", "generation", "target", batch, 0, 4096, latency)
    }

    #[test]
    fn qsa_decode_rows_stay_on_the_query_side_of_the_cta_switch() {
        // SOL linear in the batch: utilization is batch / latency, 100 at 24
        // and 32 rows and 200 at 40 and 48 rows.
        let (_dir, grid) = table(&[
            decode_row(24, 0.24),
            decode_row(32, 0.32),
            decode_row(40, 0.20),
            decode_row(48, 0.24),
        ]);
        let op = qsa(false);
        let sol = |b: f64, _p: f64, _x: f64| Ok(b);
        let at = |batch, switch| {
            grid.query_qsa(&op, batch, 0, 4096, switch, &sol)
                .unwrap()
                .unwrap()
        };
        // B300 switches at 37 rows. 36 rows hold the utilization of 32 rows
        // (36 / 100), where crossing the switch would blend in 40 rows
        // (36 / 150).
        assert!((at(36, Some(37)) - 0.36).abs() < 1e-12);
        assert!((at(36, None) - 0.24).abs() < 1e-12);
        // 37 and 38 rows hold the utilization of 40 rows (r / 200).
        assert!((at(37, Some(37)) - 0.185).abs() < 1e-12);
        assert!((at(38, Some(37)) - 0.19).abs() < 1e-12);
        // Within one side the grid interpolates as before.
        assert_eq!(at(28, Some(37)), at(28, None));
        assert_eq!(at(44, Some(37)), at(44, None));
        assert!((at(44, Some(37)) - 0.22).abs() < 1e-12);
        // A side without grid rows reads the whole grid.
        let (_dir, below_only) = table(&[decode_row(24, 0.24), decode_row(32, 0.32)]);
        let only = |switch| {
            below_only
                .query_qsa(&op, 38, 0, 4096, switch, &sol)
                .unwrap()
                .unwrap()
        };
        assert_eq!(only(Some(37)), only(None));
        assert!((only(Some(37)) - 0.38).abs() < 1e-12);
    }

    /// QSA indexer rows `(R, L_short, L_long, latency)`.
    fn indexer_rows(
        cells: &[(i64, i64, i64, f64)],
    ) -> Vec<(&'static str, &'static str, &'static str, i64, i64, i64, f64)> {
        let mut rows = vec![decode_row(40, 0.2)];
        rows.extend(cells.iter().map(|&(r, short, long, ms)| {
            ("qsa_indexer", "generation", "target", r, short, long, ms)
        }));
        rows
    }

    #[test]
    fn qsa_indexer_rows_are_optional_and_read_piecewise_linearly() {
        let op = qsa(false);
        // A table without them answers no indexer query.
        let (_dir, plain) = table(&[decode_row(40, 0.2)]);
        assert!(!plain.covers_qsa_indexer(&op).unwrap());
        assert_eq!(
            plain
                .query_qsa_indexer(&op, 40, 2048.0, 8192.0, None)
                .unwrap(),
            None
        );

        let (_dir, table) = table(&indexer_rows(&[
            (32, 2048, 8192, 0.02),
            (40, 2048, 8192, 0.10),
            (40, 2048, 32768, 0.20),
            (40, 32768, 32768, 0.30),
            (40, 32768, 131072, 0.50),
            (48, 2048, 8192, 0.14),
            (48, 2048, 32768, 0.28),
            (48, 32768, 32768, 0.42),
            (48, 32768, 131072, 0.70),
        ]));
        assert!(table.covers_qsa_indexer(&op).unwrap());
        let at = |rows, short: u32, long: u32| {
            table
                .query_qsa_indexer(&op, rows, f64::from(short), f64::from(long), None)
                .unwrap()
                .unwrap()
        };
        let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
        // Measured points.
        assert!(close(at(40, 2048, 8192), 0.10));
        assert!(close(at(48, 32768, 131072), 0.70));
        // Linear in L_long: halfway from 8192 to 32768.
        assert!(close(at(40, 2048, 20480), 0.15));
        // Linear in L_short: halfway from 2048 to 32768, both at L_long 32768.
        assert!(close(at(40, 17408, 32768), 0.25));
        // Linear in R: halfway from 40 to 48.
        assert!(close(at(44, 2048, 8192), 0.12));
        // Below the next grid L_short (32768) its curve has no point at
        // L_long: the triangle's upper end is the uniform point, on the
        // diagonal from (2048, 2048) (held at L_long 8192: 0.10) to
        // (32768, 32768) (0.30). A uniform 17408 lies halfway: 0.20, where
        // holding (32768, 32768) would read 0.5 * 0.1375 + 0.5 * 0.30.
        assert!(close(at(40, 17408, 17408), 0.20));
        // Inside the triangle, halfway in L_short from the 2048 curve at
        // 17408 (0.10 + 9216 / 24576 * 0.10 = 0.1375) to that diagonal point.
        assert!(close(at(40, 9728, 17408), 0.16875));
        // L_short above L_long reads the uniform point.
        assert!(close(at(40, 32768, 17408), 0.20));
        // Outside the measured range each axis holds its boundary value.
        assert!(close(at(40, 2048, 2048), 0.10));
        assert!(close(at(40, 2048, 262144), 0.20));
        assert!(close(at(40, 131072, 262144), 0.50));
        assert!(close(at(512, 2048, 8192), 0.14));
        assert!(close(at(8, 2048, 8192), 0.02));
        // The CTA switch keeps the rows read on the query's side: 38 rows
        // hold the 40-row value (crossing it would read 0.08), 36 rows the
        // 32-row control.
        let switched = |rows| {
            table
                .query_qsa_indexer(&op, rows, 2048.0, 8192.0, Some(37))
                .unwrap()
                .unwrap()
        };
        assert!(close(at(38, 2048, 8192), 0.08));
        assert!(close(switched(38), 0.10));
        assert!(close(switched(36), 0.02));
        // Another key, here an FP8 KV cache, has no rows.
        let mut fp8 = qsa(false);
        fp8.kv_cache_dtype = KvCacheQuantMode::Fp8;
        assert!(!table.covers_qsa_indexer(&fp8).unwrap());
        assert_eq!(
            table
                .query_qsa_indexer(&fp8, 40, 2048.0, 8192.0, None)
                .unwrap(),
            None
        );
        // The indexer rows do not change the QSA decode rows.
        let sol = |b: f64, _p: f64, x: f64| Ok(1e-6 * b * x);
        assert_eq!(
            table.query_qsa(&op, 40, 0, 4096, None, &sol).unwrap(),
            plain.query_qsa(&op, 40, 0, 4096, None, &sol).unwrap()
        );
    }

    #[test]
    fn malformed_qsa_indexer_rows_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(BASENAME);
        for bad in [
            // Only the target decode runs the score kernel.
            ("qsa_indexer", "context", "target", 40, 2048, 8192, 0.1),
            (
                "qsa_indexer",
                "generation",
                "mtp_draft",
                40,
                2048,
                8192,
                0.1,
            ),
            // L_short must be positive and at most L_long.
            ("qsa_indexer", "generation", "target", 40, 0, 8192, 0.1),
            ("qsa_indexer", "generation", "target", 40, 32768, 8192, 0.1),
            // Positive work and latency.
            ("qsa_indexer", "generation", "target", 0, 2048, 8192, 0.1),
            ("qsa_indexer", "generation", "target", 40, 2048, 8192, 0.0),
        ] {
            write_rows(&path, &[decode_row(40, 0.2), bad]);
            let table = Qwen38ModuleTable::new(dir.path().to_path_buf());
            assert!(table.covers_qsa_indexer(&qsa(false)).is_err(), "{bad:?}");
        }
        let row = ("qsa_indexer", "generation", "target", 40, 2048, 8192, 0.1);
        write_rows(&path, &[decode_row(40, 0.2), row, row]);
        let table = Qwen38ModuleTable::new(dir.path().to_path_buf());
        assert!(table.covers_qsa_indexer(&qsa(false)).is_err());
    }

    #[test]
    fn ple_rows_are_token_major_and_gather_is_evidence_only() {
        let (_dir, table) = table(&[
            ("ple", "context", "target", 1, 0, 128, 0.02),
            ("ple", "context", "target", 1, 0, 1024, 0.05),
            ("ple_gather", "context", "target", 1, 0, 1024, 0.50),
        ]);
        let op = ple("pinned");
        let sol = |t: f64| Ok(1e-4 * t);
        let at = |t| table.query_ple(&op, t, &sol).unwrap().unwrap();
        assert!((at(128) - 0.02).abs() < 1e-12);
        assert!((at(1024) - 0.05).abs() < 1e-12);
        let mut decode = ple("pinned");
        decode.is_context = false;
        assert!(table.query_ple(&decode, 8, &sol).unwrap().is_none());
    }

    /// GDN gated norm rows are token-major (decode `[tokens, 0, 1]`, prefill
    /// `[1, 0, tokens]`), read per phase and key; an op of another key misses.
    #[test]
    fn gated_norm_rows_are_token_major_per_phase() {
        let (_dir, table) = table(&[
            ("ple", "context", "target", 1, 0, 128, 0.02),
            ("gdn_gated_norm", "generation", "target", 4, 0, 1, 0.002),
            ("gdn_gated_norm", "generation", "target", 8, 0, 1, 0.003),
            ("gdn_gated_norm", "context", "target", 1, 0, 1024, 0.010),
        ]);
        let op = gated_norm(false);
        let sol = |t: f64| Ok(1e-5 * t);
        let at = |op: &Qwen38GatedNormOp, t| table.query_gated_norm(op, t, &sol).unwrap().unwrap();
        assert!(table.covers_gated_norm(&op).unwrap());
        assert!((at(&op, 4) - 0.002).abs() < 1e-12);
        assert!((at(&op, 8) - 0.003).abs() < 1e-12);
        // Between grid points the utilisation against the estimate is interpolated.
        let mid = at(&op, 6);
        assert!(mid > 0.002 && mid < 0.003, "{mid}");
        assert!((at(&gated_norm(true), 1024) - 0.010).abs() < 1e-12);
        let mut other_tp = gated_norm(false);
        other_tp.tp_size = 4;
        assert!(!table.covers_gated_norm(&other_tp).unwrap());
        assert!(
            table
                .query_gated_norm(&other_tp, 4, &sol)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn malformed_gated_norm_rows_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(BASENAME);
        let ple = ("ple", "context", "target", 1, 0, 128, 0.02);
        for bad in [
            // Decode rows are [tokens, 0, 1].
            ("gdn_gated_norm", "generation", "target", 4, 0, 2, 0.002),
            // Prefill rows are [1, 0, tokens].
            ("gdn_gated_norm", "context", "target", 2, 0, 512, 0.002),
            ("gdn_gated_norm", "generation", "target", 4, 8, 1, 0.002),
            ("gdn_gated_norm", "generation", "mtp_draft", 4, 0, 1, 0.002),
        ] {
            write_rows(&path, &[ple, bad]);
            let table = Qwen38ModuleTable::new(dir.path().to_path_buf());
            assert!(
                table.covers_gated_norm(&gated_norm(false)).is_err(),
                "{bad:?}"
            );
        }
        let row = ("gdn_gated_norm", "generation", "target", 4, 0, 1, 0.002);
        write_rows(&path, &[ple, row, row]);
        let table = Qwen38ModuleTable::new(dir.path().to_path_buf());
        assert!(table.covers_gated_norm(&gated_norm(false)).is_err());
    }

    #[test]
    fn malformed_rows_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(BASENAME);
        // Decode QSA with a nonzero prefix.
        write_rows(&path, &[("qsa", "generation", "target", 1, 8, 1024, 0.1)]);
        let table = Qwen38ModuleTable::new(dir.path().to_path_buf());
        assert!(table.covers_qsa(&qsa(false)).is_err());
        // Context PLE with batch > 1.
        write_rows(&path, &[("ple", "context", "target", 2, 0, 128, 0.1)]);
        let table = Qwen38ModuleTable::new(dir.path().to_path_buf());
        assert!(table.covers_ple(&ple("pinned")).is_err());
        // Unknown component.
        write_rows(&path, &[("mlp", "context", "target", 1, 0, 128, 0.1)]);
        let table = Qwen38ModuleTable::new(dir.path().to_path_buf());
        assert!(table.covers_ple(&ple("pinned")).is_err());
        // A missing file is an empty table.
        let empty = Qwen38ModuleTable::new(dir.path().join("absent"));
        assert!(!empty.covers_qsa(&qsa(true)).unwrap());
    }
}
