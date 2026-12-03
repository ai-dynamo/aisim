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
    if cells.is_empty()
        || cells
            .iter()
            .any(|c| c.batch == 0 || c.past == 0 || !c.exposed_ms.is_finite() || c.exposed_ms < 0.0)
        || cells
            .windows(2)
            .any(|c| (c[0].batch, c[0].past) >= (c[1].batch, c[1].past))
    {
        return Err(serde::de::Error::custom(
            "expected finite, nonnegative Kimi all-reduce cells sorted by unique (batch, past)",
        ));
    }
    Ok(cells)
}

/// A saved spec can be supplied directly without passing through the Python
/// model compiler. Keep its declared deployment consistent with this curve.
pub(crate) fn validate_spec(spec: &EngineSpec) -> Result<(), AicError> {
    fn uses_curve(op: &Op) -> bool {
        matches!(op, Op::KimiK31FusedAllReduce(_) | Op::KimiK31FusedMoe(_))
            || matches!(op, Op::Fallback(group) if matches!(group.primary.as_ref(), Op::KimiK31FusedAllReduce(_) | Op::KimiK31FusedMoe(_)))
    }

    fn primary(op: &Op) -> &Op {
        match op {
            Op::Fallback(group) => group.primary.as_ref(),
            _ => op,
        }
    }
    let mut comm = None;
    let mut moe = None;
    for op in spec.generation_ops.iter().map(primary) {
        match op {
            Op::KimiK31FusedAllReduce(ar) => comm = Some(ar),
            Op::KimiK31FusedMoe(m) => moe = Some(m),
            _ => {}
        }
    }
    if let Some(m) = moe
        && !comm.is_some_and(|ar| {
            ar.cells
                .iter()
                .map(|r| (r.batch, r.past))
                .eq(m.cells.iter().map(|r| (r.batch, r.past)))
        })
    {
        return Err(AicError::InvalidEngineConfig(
            "Kimi deferred-finalize MoE requires matching fused all-reduce coordinates".into(),
        ));
    }

    let engine = &spec.engine;
    let map = &engine.parallel;
    let quant = &engine.quantization;
    if spec.context_ops.iter().any(uses_curve)
        || (spec.generation_ops.iter().any(uses_curve)
            && !(map.tp_size == 8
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
                && engine.database_mode == DatabaseMode::Silicon
                && engine
                    .speculative
                    .as_ref()
                    .and_then(|s| s.nextn)
                    .unwrap_or(0)
                    == 0
                && engine.extra.get("attention_backend").map(String::as_str) == Some("flashmla")
                && engine.extra.get("comm_quant_mode").map(String::as_str) == Some("half")
                && spec.afd_plan.is_none()))
    {
        return Err(AicError::InvalidEngineConfig(
            "Kimi fused all-reduce requires its native TP8 single-token decode deployment".into(),
        ));
    }
    Ok(())
}

pub(super) fn validate_graph_database(
    scale_factor: f64,
    db: &PerfDatabase,
) -> Result<(), AicError> {
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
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
        return Err(AicError::PerfDatabase(
            "Kimi all-reduce curve requires its GB300 NVL72 SGLang graph data view".into(),
        ));
    }
    Ok(())
}

pub(super) fn graph_decode(ctx: &RuntimeContext) -> bool {
    ctx.num_tokens == ctx.batch_size
        && ctx.beam_width == 1
        && ctx.prefix == 0
        && ctx.num_image_tokens == 0
        && ctx.gen_seq_imbalance_correction_scale == 1.0
}

pub(super) fn bracket<T>(
    cells: &[T],
    key: impl Fn(&T) -> (u32, u32),
    batch: u32,
    past: u32,
) -> Option<(&T, &T, f64)> {
    match cells.binary_search_by_key(&(batch, past), &key) {
        Ok(i) => Some((&cells[i], &cells[i], 0.0)),
        Err(i) => {
            let lo = cells.get(i.checked_sub(1)?)?;
            let hi = cells.get(i)?;
            if key(lo).0 != batch || key(hi).0 != batch {
                return None;
            }
            let w = f64::from(past - key(lo).1) / f64::from(key(hi).1 - key(lo).1);
            Some((lo, hi, w))
        }
    }
}

impl KimiK31FusedAllReduceOp {
    pub(crate) fn validate_database(&self, db: &PerfDatabase) -> Result<(), AicError> {
        validate_graph_database(self.scale_factor, db)
    }
    fn lookup(&self, batch: u32, past: u32) -> Option<(f64, Source)> {
        let (lo, hi, w) = bracket(&self.cells, |c| (c.batch, c.past), batch, past)?;
        Some((
            lo.exposed_ms * (1.0 - w) + hi.exposed_ms * w,
            if w == 0.0 {
                Source::Silicon
            } else {
                Source::Estimated
            },
        ))
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        ctx: &RuntimeContext,
    ) -> Result<PerformanceResult, AicError> {
        self.validate_database(db)?;
        if graph_decode(ctx)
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
