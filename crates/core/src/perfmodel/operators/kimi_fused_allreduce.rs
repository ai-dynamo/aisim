// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Incremental cost of Kimi K3.1's 279 fused/pure decode collectives after
//! overlap with other GPU work. Rows describe one complete forward per rank.

use crate::AicError;
use crate::common::enums::DatabaseMode;
use crate::operators::{Op, PerformanceResult, RuntimeContext, Source};
use crate::perf_database::PerfDatabase;
use crate::perfmodel::DataType;
use crate::perfmodel::engine::spec::EngineSpec;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposedCell {
    pub batch: u32,
    pub past: u32,
    pub exposed_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KimiK31FusedAllReduceOp {
    pub name: String,
    pub scale_factor: f64,
    #[serde(deserialize_with = "curve_cells")]
    pub cells: Vec<ExposedCell>,
}

fn curve_cells<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<ExposedCell>, D::Error> {
    let cells = Vec::<ExposedCell>::deserialize(d)?;
    validate_cells(&cells).map_err(serde::de::Error::custom)?;
    Ok(cells)
}

fn validate_cells(cells: &[ExposedCell]) -> Result<(), AicError> {
    if cells.is_empty()
        || cells
            .iter()
            .any(|c| c.batch == 0 || c.past == 0 || !c.exposed_ms.is_finite() || c.exposed_ms < 0.0)
        || cells
            .windows(2)
            .any(|c| (c[0].batch, c[0].past) >= (c[1].batch, c[1].past))
    {
        return Err(AicError::InvalidPerfData(
            "expected finite, nonnegative Kimi all-reduce cells sorted by unique (batch, past)"
                .into(),
        ));
    }
    Ok(())
}

fn qualified_model(name: &str) -> bool {
    if name == "moonshotai/Kimi-K3.1-Pro" {
        return true;
    }
    let config = Path::new(name).join("config.json");
    config.is_file()
        && std::fs::read(config).is_ok_and(|bytes| {
            format!("{:x}", Sha256::digest(bytes))
                == "d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202"
        })
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum ShapeCoverage {
    Total,
    Table,
    KimiCurve,
}

/// Outside its measured shapes a curve requires a working fallback. Either
/// branch of a nested Fallback can cover all shapes, whereas every child of
/// an overlap or a sequential group must cover a shape to price the group.
fn shape_coverage(op: &Op) -> ShapeCoverage {
    use ShapeCoverage::*;
    let combined = |ops: &[Op]| ops.iter().map(shape_coverage).max().unwrap_or(Total);
    match op {
        Op::KimiK31FusedAllReduce(_) => KimiCurve,
        Op::Embedding(_) | Op::Elementwise(_) | Op::P2P(_) => Total,
        Op::CustomAllReduce(comm) if comm.tp_size <= 1 => Total,
        Op::Nccl(comm) if comm.num_gpus <= 1 => Total,
        Op::Overlap(group) => combined(&group.group_a).max(combined(&group.group_b)),
        Op::TokenScale(scale) => shape_coverage(&scale.op),
        Op::Fallback(group) => match (shape_coverage(&group.primary), combined(&group.fallback)) {
            (Total, _) | (_, Total) => Total,
            (primary, fallback) => primary.max(fallback),
        },
        _ => Table,
    }
}

pub(crate) fn needs_component_fallback(op: &Op) -> bool {
    shape_coverage(op) == ShapeCoverage::KimiCurve
}

// On a miss, an empty group contributes zero. A sparse child propagates its
// coverage error even when another child in the sum or overlap has a price.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum MissPath {
    Empty,
    Components,
    Uncovered,
}

fn miss_path<'a>(ops: impl Iterator<Item = &'a Op>) -> MissPath {
    use MissPath::*;
    ops.map(|op| match op {
        Op::KimiK31FusedAllReduce(_) => Uncovered,
        Op::Overlap(group) => miss_path(group.group_a.iter().chain(&group.group_b)),
        Op::TokenScale(scale) => miss_path(std::iter::once(scale.op.as_ref())),
        Op::Fallback(group) => match miss_path(std::iter::once(group.primary.as_ref())) {
            Empty => Empty,
            Components if shape_coverage(&group.primary) == ShapeCoverage::Total => Components,
            _ => miss_path(group.fallback.iter()),
        },
        _ => Components,
    })
    .max()
    .unwrap_or(Empty)
}

pub(crate) fn validate_spec(spec: &EngineSpec, db: &PerfDatabase) -> Result<(), AicError> {
    fn visit(
        ops: &[Op],
        decode: bool,
        spec: &EngineSpec,
        db: &PerfDatabase,
    ) -> Result<(), AicError> {
        for op in ops {
            if let Op::KimiK31FusedAllReduce(curve) = op {
                if !decode || !qualified_deployment(spec, db) {
                    return Err(AicError::InvalidEngineConfig(
                        "Kimi fused all-reduce requires its native Kimi-K3.1-Pro GB300 TP8 decode deployment".into(),
                    ));
                }
                curve.validate_database(db)?;
            } else {
                if let Op::Fallback(group) = op
                    && needs_component_fallback(&group.primary)
                    && miss_path(group.fallback.iter()) != MissPath::Components
                {
                    return Err(AicError::InvalidEngineConfig(format!(
                        "Kimi graph fallback {} requires component operations for unmeasured shapes",
                        group.name
                    )));
                }
                let preserves_shape = match op {
                    Op::Fallback(_) | Op::Overlap(_) => true,
                    Op::TokenScale(scale) => {
                        scale.numerator != 0 && scale.numerator == scale.denominator
                    }
                    _ => false,
                };
                for group in op.child_groups().into_iter().filter(|g| !g.is_empty()) {
                    visit(group, decode && preserves_shape, spec, db)?;
                }
            }
        }
        Ok(())
    }
    visit(&spec.generation_ops, true, spec, db)?;
    visit(&spec.context_ops, false, spec, db)?;
    if let Some(vision) = &spec.vision {
        for ops in [
            &vision.patch_ops,
            &vision.transformer_ops,
            &vision.output_ops,
        ] {
            visit(ops, false, spec, db)?;
        }
    }
    Ok(())
}

fn qualified_deployment(spec: &EngineSpec, db: &PerfDatabase) -> bool {
    let engine = &spec.engine;
    let map = &engine.parallel;
    let quant = &engine.quantization;
    let extra = |key| engine.extra.get(key).map(String::as_str);
    engine.system_name == db.system
        && engine.backend.as_str() == db.backend
        && engine.backend_version.as_deref() == Some(db.version.as_str())
        && engine.database_mode == DatabaseMode::Silicon
        && matches!(engine.forward_model.as_deref(), None | Some("op_level"))
        && !engine.decoder_replay
        && engine.kv_block_size.is_none()
        && engine.moe_kernel_source.as_deref().unwrap_or("").is_empty()
        && map.tp_size == 8
        && map.pp_size == 1
        && map.moe_tp_size == Some(8)
        && [
            map.moe_ep_size,
            map.attention_dp_size,
            map.cp_size,
            map.dcp_size,
        ]
        .into_iter()
        .all(|size| size.unwrap_or(1) == 1)
        && quant.weight_dtype == Some(DataType::Bfloat16)
        && quant.activation_dtype == Some(DataType::Bfloat16)
        && quant.kv_cache_dtype == Some(DataType::Fp8)
        && quant.moe_dtype == Some(DataType::W4a8Mxfp4Mxfp8)
        && engine
            .speculative
            .as_ref()
            .and_then(|s| s.nextn)
            .unwrap_or(0)
            == 0
        && extra("attention_backend") == Some("flashmla")
        && extra("comm_quant_mode") == Some("half")
        && extra("enable_eplb").unwrap_or("false") == "false"
        && extra("moe_backend").unwrap_or("").is_empty()
        && extra("wideep_num_slots").unwrap_or("").is_empty()
        && spec.afd_plan.is_none()
        && qualified_model(&engine.model_name)
}

impl KimiK31FusedAllReduceOp {
    pub(crate) fn validate_database(&self, db: &PerfDatabase) -> Result<(), AicError> {
        if !self.scale_factor.is_finite() || self.scale_factor <= 0.0 {
            return Err(AicError::InvalidPerfData(
                "invalid Kimi all-reduce scale".into(),
            ));
        }
        if db.database_mode != DatabaseMode::Silicon
            || db.backend != "sglang"
            || db.system != "gb300"
            || db.system_spec.gpu.sm_version != Some(103)
            || db.system_spec.node.num_gpus_per_node != 4
            || db.system_spec.node.num_gpus_per_rack != Some(72)
            || !matches!(
                db.version.as_str(),
                "0.5.21" | "0.0.0.dev1+ge79de62d2.d20261104"
            )
        {
            return Err(AicError::InvalidEngineConfig(
                "Kimi all-reduce curve requires its GB300 NVL72 SGLang graph data view".into(),
            ));
        }
        validate_cells(&self.cells)
    }

    fn lookup(&self, batch: u32, past: u32) -> Option<(f64, Source)> {
        match self
            .cells
            .binary_search_by_key(&(batch, past), |c| (c.batch, c.past))
        {
            Ok(i) => Some((self.cells[i].exposed_ms, Source::Silicon)),
            Err(i) => {
                let lo = self.cells.get(i.checked_sub(1)?)?;
                let hi = self.cells.get(i)?;
                if lo.batch != batch || hi.batch != batch {
                    return None;
                }
                let w = f64::from(past - lo.past) / f64::from(hi.past - lo.past);
                Some((
                    lo.exposed_ms * (1.0 - w) + hi.exposed_ms * w,
                    Source::Estimated,
                ))
            }
        }
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        ctx: &RuntimeContext,
    ) -> Result<PerformanceResult, AicError> {
        self.validate_database(db)?;
        if ctx.num_tokens == ctx.batch_size
            && ctx.beam_width == 1
            && ctx.prefix == 0
            && ctx.num_image_tokens == 0
            && ctx.gen_seq_imbalance_correction_scale == 1.0
            && let Some((cost, source)) = self.lookup(ctx.batch_size, ctx.s)
        {
            let latency = cost * self.scale_factor;
            if !latency.is_finite() {
                return Err(AicError::InvalidPerfData(
                    "nonfinite scaled Kimi all-reduce latency".into(),
                ));
            }
            return Ok(PerformanceResult::new(latency, source));
        }
        Err(AicError::InterpolationCoverage(format!(
            "{} has no supported decode curve at batch {}, length {}",
            self.name, ctx.batch_size, ctx.s
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_only_between_same_batch_observations() {
        let op: KimiK31FusedAllReduceOp = serde_json::from_str(r#"{"name":"ar","scale_factor":1,"cells":[{"batch":1,"past":2,"exposed_ms":0},{"batch":1,"past":6,"exposed_ms":8},{"batch":4,"past":6,"exposed_ms":1}]}"#).unwrap();
        assert_eq!(op.lookup(1, 2), Some((0.0, Source::Silicon)));
        assert_eq!(op.lookup(1, 3), Some((2.0, Source::Estimated)));
        for shape in [(1, 1), (1, 7), (2, 3), (4, 2), (4, 7)] {
            assert_eq!(op.lookup(shape.0, shape.1), None);
        }
        for invalid in [
            r#"[{"batch":0,"past":2,"exposed_ms":1}]"#,
            r#"[{"batch":1,"past":2,"exposed_ms":-2}]"#,
            r#"[{"batch":1,"past":4,"exposed_ms":2},{"batch":1,"past":4,"exposed_ms":2}]"#,
        ] {
            let json = format!(r#"{{"name":"ar","scale_factor":1,"cells":{invalid}}}"#);
            assert!(serde_json::from_str::<KimiK31FusedAllReduceOp>(&json).is_err());
        }
    }
}
