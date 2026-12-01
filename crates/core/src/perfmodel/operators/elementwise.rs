// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Element-wise (memory-bandwidth-bound) operators.
//!
//! Mirrors `aisim.sdk.operations.elementwise`. Activation functions,
//! norms, residual adds, and other ops whose latency is bounded by memory
//! bandwidth, not compute. There is no perf-DB table for these — Python
//! uses the same `query_mem_op` empirical formula for all of them, scaled
//! by per-op token counts and dtype factors.
//!
//! The formula matches Python's mode-aware `PerfDatabase.query_mem_op`:
//! `(mem_bytes / (mem_bw * empirical_scaling) + constant_latency) * 1000`
//! tagged "empirical", or the pure `mem_bytes / mem_bw * 1000` bound tagged
//! "sol" under SOL mode.
//!
//! A `graph_kernel` op prices `scale_factor` small framework kernels inside a
//! replayed CUDA graph instead: each costs the system's
//! `gpu.graph_kernel_latency` (falling back to
//! `gpu.mem_empirical_constant_latency`), tagged "empirical", and nothing
//! under SOL. Such an op carries no payload.

use crate::common::enums::DatabaseMode;
use crate::common::error::AicError;
use crate::operators::attention::query_mem_op;
use crate::operators::base::{PerformanceResult, Source};
use crate::perf_database::PerfDatabase;
use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize, Serializer};

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ElementwiseOp {
    pub name: String,
    pub scale_factor: f64,
    /// Bytes touched per input token (`dim_in * 2 + dim_out * 2`, bf16
    /// activations). The query multiplies this by the runtime token count.
    pub bytes_per_token: f64,
    /// Token-count divisor (Python `_scale_num_tokens`), applied as an
    /// INTEGER floor-division BEFORE the CP ceil-split — matching Python's
    /// `x //= scale; x = ceil(x / seq_split)` order exactly. (Old specs
    /// folded the divisor into `bytes_per_token` instead, which is only
    /// exact when the divisor divides the token count; they deserialize
    /// with the default 1 and keep their folded semantics.)
    #[serde(default = "crate::operators::gemm::default_seq_split")]
    pub scale_num_tokens: u32,
    /// CP sequence-shard factor (Python's `_seq_split`, = `cp_size`): the
    /// per-rank token count is `ceil(num_tokens / seq_split)`. Defaults to 1.
    #[serde(default = "crate::operators::gemm::default_seq_split")]
    pub seq_split: u32,
    /// `scale_factor` counts small framework kernels replayed inside a CUDA
    /// graph, each priced at the system's `gpu.graph_kernel_latency` (falling
    /// back to `gpu.mem_empirical_constant_latency`) rather than as a memory
    /// op. Requires `bytes_per_token == 0`. Tail-appended (schema v31); JSON
    /// omits it when false (see the `Serialize` impl).
    #[serde(default)]
    pub graph_kernel: bool,
}

/// JSON omits a false `graph_kernel`, so ops without graph kernels keep
/// their wire form. bincode decodes positionally and has no field names, so
/// it always carries the field (an omitted field would shift every op decoded
/// after it).
impl Serialize for ElementwiseOp {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Destructure so a new field cannot be left off the wire silently.
        let Self {
            name,
            scale_factor,
            bytes_per_token,
            scale_num_tokens,
            seq_split,
            graph_kernel,
        } = self;
        let omit_graph_kernel = serializer.is_human_readable() && !graph_kernel;
        let mut state =
            serializer.serialize_struct("ElementwiseOp", 6 - usize::from(omit_graph_kernel))?;
        state.serialize_field("name", name)?;
        state.serialize_field("scale_factor", scale_factor)?;
        state.serialize_field("bytes_per_token", bytes_per_token)?;
        state.serialize_field("scale_num_tokens", scale_num_tokens)?;
        state.serialize_field("seq_split", seq_split)?;
        if omit_graph_kernel {
            state.skip_field("graph_kernel")?;
        } else {
            state.serialize_field("graph_kernel", graph_kernel)?;
        }
        state.end()
    }
}

impl ElementwiseOp {
    pub fn new(name: impl Into<String>, bytes_per_token: f64) -> Self {
        Self {
            name: name.into(),
            scale_factor: 1.0,
            bytes_per_token,
            scale_num_tokens: 1,
            seq_split: 1,
            graph_kernel: false,
        }
    }

    /// A graph kernel is launch-bound: it has no payload to price.
    pub fn validate(&self) -> Result<(), AicError> {
        if self.graph_kernel && self.bytes_per_token != 0.0 {
            return Err(AicError::InvalidEngineConfig(format!(
                "elementwise op '{}' is a graph kernel and must have bytes_per_token 0, got {}",
                self.name, self.bytes_per_token
            )));
        }
        Ok(())
    }

    pub fn query(&self, db: &PerfDatabase, num_tokens: u32) -> Result<PerformanceResult, AicError> {
        self.validate()?;
        if self.graph_kernel {
            let one = match db.database_mode {
                // Like the zero-byte memory op: no payload, no SOL time.
                DatabaseMode::Sol | DatabaseMode::SolFull => query_mem_op(db, 0.0),
                _ => PerformanceResult::new(graph_kernel_latency_ms(db)?, Source::Empirical),
            };
            return Ok(one.scaled(self.scale_factor));
        }
        // Python order: `x //= scale_num_tokens` (integer floor) THEN the CP
        // ceil-split. Folding the divisor into bytes diverges whenever it
        // does not divide the token count (live on DSv3.2 CP add_norm ops).
        let num_tokens = num_tokens / self.scale_num_tokens.max(1);
        let num_tokens = num_tokens.div_ceil(self.seq_split.max(1)); // CP: busiest rank
        let bytes = self.bytes_per_token * (num_tokens as f64);
        Ok(query_mem_op(db, bytes).scaled(self.scale_factor))
    }
}

/// One graph-replayed framework kernel in ms: the system's
/// `gpu.graph_kernel_latency`, or `gpu.mem_empirical_constant_latency` when
/// the system does not record it. Not SOL-aware: callers handle SOL.
pub(crate) fn graph_kernel_latency_ms(db: &PerfDatabase) -> Result<f64, AicError> {
    let gpu = &db.system_spec.gpu;
    let seconds = gpu
        .graph_kernel_latency
        .unwrap_or(gpu.mem_empirical_constant_latency);
    if !(seconds.is_finite() && seconds >= 0.0) {
        return Err(AicError::InvalidEngineConfig(format!(
            "gpu.graph_kernel_latency must be finite and non-negative, got {seconds}"
        )));
    }
    Ok(seconds * 1000.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The synthetic `testsys` root (`mem_empirical_constant_latency` 2 us),
    /// optionally with a measured graph-kernel latency in its YAML.
    fn testsys_db(graph_kernel_latency: Option<&str>) -> (tempfile::TempDir, PerfDatabase) {
        let root = tempfile::tempdir().unwrap();
        crate::perf_database::energy_test_fixtures::write_energy_systems_root(root.path());
        if let Some(value) = graph_kernel_latency {
            let path = root.path().join("testsys.yaml");
            let constant = "  mem_empirical_constant_latency: 2.0e-6\n";
            let yaml = std::fs::read_to_string(&path).unwrap();
            assert!(yaml.contains(constant));
            let yaml = yaml.replace(
                constant,
                &format!("{constant}  graph_kernel_latency: {value}\n"),
            );
            std::fs::write(&path, yaml).unwrap();
        }
        let db = PerfDatabase::load(root.path(), "testsys", "vllm", "1.0").unwrap();
        (root, db)
    }

    fn glue(kernels: f64) -> ElementwiseOp {
        ElementwiseOp {
            scale_factor: kernels,
            graph_kernel: true,
            ..ElementwiseOp::new("draft_mtp_extend_glue", 0.0)
        }
    }

    #[test]
    fn graph_kernels_cost_the_measured_latency_at_any_batch() {
        let (_root, db) = testsys_db(Some("2.2e-6"));
        assert_eq!(db.system_spec.gpu.graph_kernel_latency, Some(2.2e-6));
        // Hand-derived: 26 kernels x 2.2 us = 57.2 us.
        for tokens in [1, 8, 4096] {
            let result = glue(26.0).query(&db, tokens).unwrap();
            assert!((result.latency_ms - 0.0572).abs() < 1e-15);
            assert_eq!(result.source, Source::Empirical);
            assert_eq!(result.energy_wms, 0.0);
        }
    }

    #[test]
    fn graph_kernels_fall_back_to_the_memory_op_constant() {
        let (_root, db) = testsys_db(None);
        assert_eq!(db.system_spec.gpu.graph_kernel_latency, None);
        // Hand-derived: 26 kernels x the 2 us memory-op constant = 52 us, the
        // price the same zero-payload op had before it was marked.
        let result = glue(26.0).query(&db, 8).unwrap();
        assert!((result.latency_ms - 0.052).abs() < 1e-15);
        assert_eq!(result.source, Source::Empirical);
        let memory_op = ElementwiseOp {
            scale_factor: 26.0,
            ..ElementwiseOp::new("draft_mtp_extend_glue", 0.0)
        };
        assert_eq!(memory_op.query(&db, 8).unwrap(), result);
    }

    #[test]
    fn graph_kernels_cost_nothing_under_sol() {
        let (_root, mut db) = testsys_db(Some("2.2e-6"));
        for mode in [DatabaseMode::Sol, DatabaseMode::SolFull] {
            db.database_mode = mode;
            let result = glue(26.0).query(&db, 8).unwrap();
            assert_eq!(result.latency_ms, 0.0);
            assert_eq!(result.source, Source::Sol);
        }
        // The whole-forward SOL composition prices the op the same way.
        let op = crate::operators::Op::Elementwise(glue(26.0));
        let sol = crate::operators::fpm_sol::op_sol_latency_ms(&op, &db, 8.0, 8.0, 1.0, 0.0);
        assert_eq!(sol.unwrap(), 0.0);
    }

    #[test]
    fn graph_kernels_reject_a_payload() {
        let (_root, db) = testsys_db(Some("2.2e-6"));
        let mut op = glue(26.0);
        op.bytes_per_token = 4.0;
        assert!(op.validate().is_err());
        assert!(matches!(
            op.query(&db, 8),
            Err(AicError::InvalidEngineConfig(_))
        ));
        let wrapped = crate::operators::Op::Elementwise(op.clone());
        assert!(
            crate::operators::fpm_sol::op_sol_latency_ms(&wrapped, &db, 8.0, 8.0, 1.0, 0.0)
                .is_err()
        );
        op.graph_kernel = false;
        assert!(op.query(&db, 8).is_ok());
    }

    #[test]
    fn json_omits_a_false_graph_kernel_and_bincode_always_carries_it() {
        let plain = ElementwiseOp::new("norm", 8.0);
        // The wire form ops had before the field existed.
        let legacy = r#"{"name":"norm","scale_factor":1.0,"bytes_per_token":8.0,"scale_num_tokens":1,"seq_split":1}"#;
        assert_eq!(serde_json::to_string(&plain).unwrap(), legacy);
        assert_eq!(
            serde_json::from_str::<ElementwiseOp>(legacy).unwrap(),
            plain
        );
        let marked = glue(26.0);
        let json = serde_json::to_string(&marked).unwrap();
        assert!(json.ends_with(r#""graph_kernel":true}"#));
        assert_eq!(
            serde_json::from_str::<ElementwiseOp>(&json).unwrap(),
            marked
        );
        // bincode is positional: a false flag omitted here would shift the
        // op decoded after it.
        let ops = vec![plain.clone(), marked.clone(), plain];
        let bytes = bincode::serialize(&ops).unwrap();
        assert_eq!(
            bincode::deserialize::<Vec<ElementwiseOp>>(&bytes).unwrap(),
            ops
        );
    }
}
