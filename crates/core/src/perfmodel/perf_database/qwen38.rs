// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Qwen3.8-Flash-Next QSA attention and PLE module measurements.
//!
//! One file, `qwen38_module_perf.parquet`, holds the two model-specific
//! module boundaries timed by `collector/sglang/collect_qwen38_module.py`:
//!
//! | column | meaning |
//! |---|---|
//! | `architecture` | always `Qwen4ExpForConditionalGeneration` |
//! | `component` | `qsa`, `ple`, or `ple_gather` (gather evidence; not priced) |
//! | `phase` | `context`, `generation`, or (QSA only) `verify`: the MTP target verify |
//! | `role` | QSA: `target` or `mtp_draft` (verify: `target`); PLE: `target` |
//! | `tp_size`, `hidden_size`, `num_heads`, `num_kv_heads` (global), `head_dim` | attention geometry (0 for PLE) |
//! | `indexer_n_heads`, `indexer_head_dim`, `indexer_budget`, `indexer_compress_ratio` | QSA indexer geometry (0 for PLE) |
//! | `kv_cache_dtype`, `indexer_dtype` | QSA precisions (`none` for PLE) |
//! | `ple_table_dtype` | PLE table dtype (`none` for QSA) |
//! | `batch_size`, `prefix`, `x` | QSA: requests, cached prefix per request (context; 0 for decode; `x - seq_len` for verify), new tokens per request (context) or the KV length the last query token attends (decode, verify). PLE: `batch_size * x` tokens |
//! | `seq_len` | query tokens per request: `x` (context), 1 (generation), the verify width `nextn + 1` (verify). Optional: a table without the column holds context and generation rows only and reads them by that rule |
//! | `used_cuda_graph` | whether the timed call ran under the serving CUDA graph |
//! | `measurement_scope` | always `local_compute` (the TP all-reduce is excluded) |
//! | `latency` | milliseconds per layer |
//!
//! Only the requested system/backend/version primary file is read: these
//! module measurements are never inherited from other versions, declared
//! donors or other backends. A missing file or key is a coverage gap; a
//! malformed present file is fatal. Within one key the reader interpolates
//! utilization (`SOL / latency`) over the measured axes, holding the
//! boundary utilization outside the measured range, and returns
//! `SOL(query) / utilization`. Verify rows form their own grid per key and
//! `seq_len`, over `batch_size` and `x` (`prefix` follows as `x - seq_len`),
//! anchored on [`Qwen38QsaOp::verify_sol`].

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rustc_hash::FxHashMap;

use super::SourceResolver;
use crate::common::error::AicError;
use crate::operators::qwen38::{ARCHITECTURE, Qwen38PleOp, Qwen38QsaOp};

pub const BASENAME: &str = "qwen38_module_perf.parquet";

type Curve = BTreeMap<u32, f64>;
type PrefixCurves = BTreeMap<u32, Curve>;
type BatchCurves = BTreeMap<u32, PrefixCurves>;
/// Verify rows: batch -> x -> latency.
type VerifyCurves = BTreeMap<u32, Curve>;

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
    /// MTP target-verify rows by generation key and query tokens per request.
    qsa_verify: FxHashMap<(QsaKey, u32), VerifyCurves>,
    ple: FxHashMap<PleKey, Curve>,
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
    /// trivial top-k on the side stream; the operator adds the exposed part of
    /// the draft's selection lookup (`Qwen38QsaOp::draft_lookup_exposed_ms`).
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
    /// A verify-shaped op (`query_tokens` above 1) is answered by its own
    /// verify rows or, estimated, by the decode rows of its key.
    pub fn covers_qsa(&self, op: &Qwen38QsaOp) -> Result<bool, AicError> {
        Ok(self.qsa_rows(op)?.is_some() || self.verify_rows(op)?.is_some())
    }

    /// Whether the table holds verify rows for this verify-shaped op.
    pub fn covers_qsa_verify(&self, op: &Qwen38QsaOp) -> Result<bool, AicError> {
        Ok(self.verify_rows(op)?.is_some())
    }

    /// The verify rows of a verify-shaped op (`query_tokens` above 1): its
    /// generation key at its query width.
    fn verify_rows(&self, op: &Qwen38QsaOp) -> Result<Option<&VerifyCurves>, AicError> {
        if op.query_tokens <= 1 {
            return Ok(None);
        }
        Ok(self
            .grids()?
            .qsa_verify
            .get(&(QsaKey::of(op), op.query_tokens)))
    }

    /// Per-layer latency of a verify-shaped QSA call from its verify rows at
    /// `requests` (fractional when the packed rows do not divide) and `x`, the
    /// KV length each request's last query token attends; `Ok(None)` without
    /// such rows. `sol(requests, x)` anchors utilization interpolation.
    pub fn query_qsa_verify(
        &self,
        op: &Qwen38QsaOp,
        requests: f64,
        x: u32,
        sol: &dyn Fn(f64, f64) -> Result<f64, AicError>,
    ) -> Result<Option<f64>, AicError> {
        let Some(batches) = self.verify_rows(op)? else {
            return Ok(None);
        };
        let failure = RefCell::new(None);
        let sol_at = |b: f64, w: f64| anchor(sol(b, w), &failure);
        let util = interpolate(batches, requests, |b, curve| {
            interpolate(curve, f64::from(x), |w, latency| sol_at(b, w) / latency)
        });
        let latency = sol_at(requests, f64::from(x)) / util;
        finish(latency, failure)
    }

    /// Whether the table holds rows for this PLE op's exact key.
    pub fn covers_ple(&self, op: &Qwen38PleOp) -> Result<bool, AicError> {
        Ok(self.grids()?.ple.contains_key(&PleKey::of(op)))
    }

    /// Per-layer QSA latency; `Ok(None)` is a coverage gap. `sol(batch,
    /// prefix, x)` anchors utilization interpolation and boundary holds.
    pub fn query_qsa(
        &self,
        op: &Qwen38QsaOp,
        batch: u32,
        prefix: u32,
        x: u32,
        sol: &dyn Fn(f64, f64, f64) -> Result<f64, AicError>,
    ) -> Result<Option<f64>, AicError> {
        let Some(batches) = self.qsa_rows(op)? else {
            return Ok(None);
        };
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
        let util = interpolate(batches, f64::from(batch), |b, prefixes| {
            interpolate(prefixes, f64::from(prefix), |p, curve| {
                interpolate(curve, f64::from(x), |w, latency| sol_at(b, p, w) / latency)
            })
        });
        let latency = sol_at(f64::from(batch), f64::from(prefix), f64::from(x)) / util;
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
    // Written since the verify phase; older tables read by the absence rule.
    let seq_len_col = reader.col_optional("seq_len");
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
        let phase_name = row.str(phase)?;
        let (is_context, is_verify) = match phase_name {
            "context" => (true, false),
            "generation" => (false, false),
            "verify" => (false, true),
            other => return Err(invalid(format!("unknown phase {other:?}"))),
        };
        let (batch, prefix, x) = (row.u32(batch_size)?, row.u32(prefix_col)?, row.u32(x_col)?);
        // Query tokens per request: context rows extend x, generation rows
        // decode one, verify rows run seq_len over x - seq_len cached tokens.
        let query_tokens = match (row.u32_optional(seq_len_col)?, phase_name) {
            (Some(width), _) => width,
            (None, "context") => x,
            (None, "generation") => 1,
            (None, _) => return Err(invalid("verify rows require seq_len")),
        };
        let consistent = match phase_name {
            "context" => query_tokens == x,
            "generation" => query_tokens == 1,
            _ => query_tokens >= 1 && prefix >= 1 && prefix.checked_add(query_tokens) == Some(x),
        };
        if !consistent {
            return Err(invalid(format!(
                "{phase_name} row seq_len {query_tokens} does not match prefix {prefix} and x {x} \
                 (context: x; generation: 1; verify: x - prefix, at least one cached token)"
            )));
        }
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
            .entry(format!("{component_name}/{phase_name}"))
            .or_insert(graph)
            != graph
        {
            return Err(invalid(
                "a component's phase mixes CUDA-graph and eager rows",
            ));
        }
        match component_name {
            "qsa" => {
                let role = row.str_owned(role)?;
                if !matches!(role.as_str(), "target" | "mtp_draft")
                    || ((is_context || is_verify) && role == "mtp_draft")
                {
                    return Err(invalid(format!("invalid QSA role {role:?}")));
                }
                if !is_context && !is_verify && prefix != 0 {
                    return Err(invalid("decode QSA uses absolute KV length with prefix 0"));
                }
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
                if is_verify {
                    if grids
                        .qsa_verify
                        .entry((key, query_tokens))
                        .or_default()
                        .entry(batch)
                        .or_default()
                        .insert(x, latency)
                        .is_some()
                    {
                        return Err(invalid("duplicate QSA verify key and work coordinate"));
                    }
                    continue;
                }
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
                if is_verify {
                    return Err(invalid("only the QSA module has verify rows"));
                }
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
            other => return Err(invalid(format!("unknown component {other:?}"))),
        }
    }
    if grids.qsa.is_empty() && grids.qsa_verify.is_empty() && grids.ple.is_empty() {
        return Err(invalid("present table holds no priced rows"));
    }
    Ok(grids)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::common::enums::KvCacheQuantMode;
    use crate::operators::qwen38::tests::{ple, qsa};
    use crate::perf_database::energy_test_fixtures::{Col, write_parquet};

    /// A row `(component, phase, role, batch, prefix, x, latency)`.
    pub(crate) type Row = (&'static str, &'static str, &'static str, i64, i64, i64, f64);

    /// Rows `(component, phase, role, batch, prefix, x, latency)` for the
    /// TP2 BF16 test geometry, in a table written before the `seq_len`
    /// column.
    pub(crate) fn write_rows(path: &Path, rows: &[Row]) {
        write_table(path, rows, None);
    }

    /// [`write_rows`] with the `seq_len` column (query tokens per request),
    /// one value per row.
    pub(crate) fn write_rows_with_seq_len(path: &Path, rows: &[Row], seq_len: &[i64]) {
        assert_eq!(rows.len(), seq_len.len());
        write_table(path, rows, Some(seq_len));
    }

    fn write_table(path: &Path, rows: &[Row], seq_len: Option<&[i64]>) {
        let n = rows.len();
        let qsa_row = |c: &str| c == "qsa";
        let int = |name: &'static str, qsa_value: i64| {
            Col::I64(
                name,
                rows.iter()
                    .map(|r| if qsa_row(r.0) { qsa_value } else { 0 })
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
                int("num_heads", 24),
                int("num_kv_heads", 2),
                int("head_dim", 256),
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
                            if qsa_row(r.0) {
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
                    rows.iter().map(|r| r.1 != "context").collect(),
                ),
                Col::Str("measurement_scope", vec!["local_compute"; n]),
                Col::F64("latency", rows.iter().map(|r| r.6).collect()),
            ]
            .into_iter()
            .chain(seq_len.map(|values| Col::I64("seq_len", values.to_vec())))
            .collect::<Vec<_>>(),
        );
    }

    fn table(rows: &[Row]) -> (tempfile::TempDir, Qwen38ModuleTable) {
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
        let at = |b, x| table.query_qsa(&op, b, 0, x, &sol).unwrap().unwrap();
        assert!((at(1, 1024) - 0.10).abs() < 1e-12);
        assert!((at(4, 4096) - 0.30).abs() < 1e-12);
        let mid = at(1, 2560);
        assert!(mid > 0.10 && mid < 0.20);
        // Beyond the measured range the boundary utilization holds.
        assert!((at(1, 8192) - 0.20 * 2.0).abs() < 1e-12);
        // A different KV dtype or role is a coverage gap, not a fallback.
        let mut fp8 = qsa(false);
        fp8.kv_cache_dtype = KvCacheQuantMode::Fp8;
        assert!(table.query_qsa(&fp8, 1, 0, 1024, &sol).unwrap().is_none());
        assert!(table.covers_qsa(&op).unwrap());
        // The MTP draft decode reads the target decode rows (an upper bound
        // that includes the skipped indexer) when it has none of its own.
        let mut draft = qsa(false);
        draft.role = "mtp_draft".into();
        assert!(table.covers_qsa(&draft).unwrap());
        assert!(table.borrows_target_rows(&draft).unwrap());
        assert!(!table.borrows_target_rows(&op).unwrap());
        assert!((table.query_qsa(&draft, 1, 0, 1024, &sol).unwrap().unwrap() - 0.10).abs() < 1e-12);
        // Its cost stops growing at the indexer budget (2048): the draft reuses
        // the extend's selection, while the target grows with the context.
        let draft_at = |x| table.query_qsa(&draft, 1, 0, x, &sol).unwrap().unwrap();
        assert!((draft_at(65536) - draft_at(2048)).abs() < 1e-12);
        assert!(draft_at(2048) < at(1, 4096) && at(1, 65536) > at(1, 4096));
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

    /// The MTP target verify of the test geometry at nextn 3 (4 query tokens
    /// per request).
    pub(crate) fn verify_op() -> Qwen38QsaOp {
        let mut op = qsa(false);
        op.query_tokens = 4;
        op
    }

    #[test]
    fn tables_without_seq_len_read_context_x_and_generation_one() {
        let rows = [
            ("qsa", "context", "target", 1, 0, 1024, 0.5),
            ("qsa", "generation", "target", 1, 0, 1024, 0.1),
        ];
        let sol = |b: f64, p: f64, x: f64| Ok(1e-3 * b * (p + x));
        // A table written before the column loads its context and decode rows
        // by the absence rule, and the same rows with the column read alike.
        let (_old_dir, old) = table(&rows);
        let new_dir = tempfile::tempdir().unwrap();
        write_rows_with_seq_len(&new_dir.path().join(BASENAME), &rows, &[1024, 1]);
        let new = Qwen38ModuleTable::new(new_dir.path().to_path_buf());
        for table in [&old, &new] {
            let at = |op: &Qwen38QsaOp| table.query_qsa(op, 1, 0, 1024, &sol).unwrap().unwrap();
            assert!((at(&qsa(true)) - 0.5).abs() < 1e-12);
            assert!((at(&qsa(false)) - 0.1).abs() < 1e-12);
            // A verify-shaped op is covered by the decode rows of its key
            // (priced as estimated), but has no verify rows of its own.
            assert!(table.covers_qsa(&verify_op()).unwrap());
            assert!(!table.covers_qsa_verify(&verify_op()).unwrap());
        }
    }

    #[test]
    fn verify_rows_form_their_own_grid_by_query_width() {
        let dir = tempfile::tempdir().unwrap();
        write_rows_with_seq_len(
            &dir.path().join(BASENAME),
            &[
                ("qsa", "generation", "target", 8, 0, 16384, 0.10),
                // prefix = x - seq_len: the last of 4 query tokens attends x keys.
                ("qsa", "verify", "target", 8, 16380, 16384, 0.20),
                ("qsa", "verify", "target", 8, 65532, 65536, 0.40),
                ("qsa", "verify", "target", 10, 16380, 16384, 0.30),
                ("qsa", "verify", "target", 10, 65532, 65536, 0.60),
            ],
            &[1, 4, 4, 4, 4],
        );
        let table = Qwen38ModuleTable::new(dir.path().to_path_buf());
        let op = verify_op();
        assert!(table.covers_qsa_verify(&op).unwrap());
        // A SOL linear in the batch: utilization interpolation is exact at the
        // samples and, between batches 8 and 10 at x = 16384, averages the
        // utilizations 8/0.2 and 10/0.3 (x 1e-6 * 16384): 9 / ((40 + 100/3) / 2).
        let sol = |b: f64, x: f64| Ok(1e-6 * b * x);
        let at = |requests, x| {
            table
                .query_qsa_verify(&op, requests, x, &sol)
                .unwrap()
                .unwrap()
        };
        assert!((at(8.0, 16384) - 0.20).abs() < 1e-12);
        assert!((at(10.0, 65536) - 0.60).abs() < 1e-12);
        assert!((at(9.0, 16384) - 9.0 / ((40.0 + 100.0 / 3.0) / 2.0)).abs() < 1e-12);
        // Another width and a decode have no verify rows.
        let mut five = verify_op();
        five.query_tokens = 5;
        assert!(
            table
                .query_qsa_verify(&five, 8.0, 16384, &sol)
                .unwrap()
                .is_none()
        );
        assert!(
            table
                .query_qsa_verify(&qsa(false), 8.0, 16384, &sol)
                .unwrap()
                .is_none()
        );
        // The decode grid holds only its own row: batch 10 holds batch 8's
        // utilization (SOL 1e-3 * b * x), whatever the verify rows say.
        let decode_sol = |b: f64, _p: f64, x: f64| Ok(1e-3 * b * x);
        let decode = |batch| {
            table
                .query_qsa(&qsa(false), batch, 0, 16384, &decode_sol)
                .unwrap()
                .unwrap()
        };
        assert!((decode(8) - 0.10).abs() < 1e-12);
        assert!((decode(10) - 0.10 * 10.0 / 8.0).abs() < 1e-12);
    }

    #[test]
    fn malformed_verify_rows_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(BASENAME);
        let fails = |rows: &[Row], seq_len: Option<&[i64]>| {
            match seq_len {
                Some(seq_len) => write_rows_with_seq_len(&path, rows, seq_len),
                None => write_rows(&path, rows),
            }
            Qwen38ModuleTable::new(dir.path().to_path_buf())
                .covers_qsa(&qsa(false))
                .is_err()
        };
        // A verify row needs its query width.
        assert!(fails(
            &[("qsa", "verify", "target", 8, 16380, 16384, 0.2)],
            None
        ));
        // prefix = x - seq_len, with at least one cached token.
        assert!(fails(
            &[("qsa", "verify", "target", 8, 16000, 16384, 0.2)],
            Some(&[4])
        ));
        assert!(fails(
            &[("qsa", "verify", "target", 8, 0, 4, 0.2)],
            Some(&[4])
        ));
        // Only the target QSA verifies.
        assert!(fails(
            &[("qsa", "verify", "mtp_draft", 8, 16380, 16384, 0.2)],
            Some(&[4])
        ));
        assert!(fails(
            &[("ple", "verify", "target", 1, 0, 4, 0.2)],
            Some(&[4])
        ));
        // Context rows extend x, generation rows decode one.
        assert!(fails(
            &[("qsa", "context", "target", 1, 0, 1024, 0.5)],
            Some(&[1])
        ));
        assert!(fails(
            &[("qsa", "generation", "target", 1, 0, 1024, 0.1)],
            Some(&[4])
        ));
        // Duplicate verify coordinates.
        assert!(fails(
            &[
                ("qsa", "verify", "target", 8, 16380, 16384, 0.2),
                ("qsa", "verify", "target", 8, 16380, 16384, 0.3),
            ],
            Some(&[4, 4])
        ));
        // Well-formed verify rows load.
        assert!(!fails(
            &[("qsa", "verify", "target", 8, 16380, 16384, 0.2)],
            Some(&[4])
        ));
    }
}
