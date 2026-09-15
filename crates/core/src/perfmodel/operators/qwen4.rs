// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Qwen3.8-Flash-Next measured module operators.

use serde::{Deserialize, Serialize};

use crate::common::enums::{DatabaseMode, GemmQuantMode, KvCacheQuantMode};
use crate::common::error::AicError;
use crate::common::system_spec::quant_tc_flops;
use crate::operators::base::{PerformanceResult, Source};
use crate::perf_database::PerfDatabase;
use crate::perf_database::qwen4::{HcKey, PleKey, QsaKey};

fn measured_result(
    leaf: crate::perf_database::perf_interp::LeafValue,
    scale: f64,
) -> PerformanceResult {
    PerformanceResult::with_energy(leaf.latency * scale, leaf.energy * scale, Source::Silicon)
}

fn unsupported_empirical(name: &str) -> AicError {
    AicError::EmpiricalNotImplemented(format!(
        "{name}: no empirical transfer is qualified; collect the matching Qwen module table"
    ))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QwenQsaOp {
    pub name: String,
    pub scale_factor: f64,
    pub phase: String,
    pub hidden_size: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub tp_size: u32,
    pub indexer_n_heads: u32,
    pub indexer_kv_heads: u32,
    pub indexer_head_dim: u32,
    pub indexer_budget: u32,
    pub indexer_compress_ratio: u32,
    pub projection_dtype: GemmQuantMode,
    pub kv_dtype: KvCacheQuantMode,
    pub graph_mode: String,
    pub overlap_mode: String,
}

impl QwenQsaOp {
    fn key(&self) -> QsaKey {
        QsaKey {
            phase: self.phase.clone(),
            hidden_size: self.hidden_size,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            tp_size: self.tp_size,
            indexer_n_heads: self.indexer_n_heads,
            indexer_kv_heads: self.indexer_kv_heads,
            indexer_head_dim: self.indexer_head_dim,
            indexer_budget: self.indexer_budget,
            indexer_compress_ratio: self.indexer_compress_ratio,
            projection_dtype: self.projection_dtype.mapping().name.to_string(),
            kv_dtype: self.kv_dtype.mapping().name.to_string(),
            graph_mode: self.graph_mode.clone(),
            overlap_mode: self.overlap_mode.clone(),
        }
    }

    pub fn weight_bytes(&self) -> f64 {
        let tp = f64::from(self.tp_size.max(1));
        let q = f64::from(self.num_heads) / tp;
        let kv = (f64::from(self.num_kv_heads) / tp).ceil();
        let hd = f64::from(self.head_dim);
        let iq = f64::from(self.indexer_n_heads);
        let ikv = f64::from(self.indexer_kv_heads);
        let id = f64::from(self.indexer_head_dim);
        let h = f64::from(self.hidden_size);
        // Sharded attention Q/gate/K/V and output; replicated indexer Q/K (no V).
        let projection_values = h * ((2.0 * q + 2.0 * kv) * hd + q * hd + (iq + ikv) * id);
        projection_values * self.projection_dtype.mapping().memory * self.scale_factor
    }

    fn sol_ms(
        &self,
        db: &PerfDatabase,
        batch: f64,
        query_len: f64,
        kv_len: f64,
    ) -> Result<f64, AicError> {
        let tp = f64::from(self.tp_size.max(1));
        let tokens = batch * query_len;
        let q_heads = f64::from(self.num_heads) / tp;
        let kv_heads = (f64::from(self.num_kv_heads) / tp).ceil();
        let index_heads = f64::from(self.indexer_n_heads);
        let index_kv_heads = f64::from(self.indexer_kv_heads);
        let selected = kv_len.min(f64::from(self.indexer_budget));
        let compressed = (kv_len / f64::from(self.indexer_compress_ratio.max(1))).ceil();
        let h = f64::from(self.hidden_size);
        let hd = f64::from(self.head_dim);
        let id = f64::from(self.indexer_head_dim);
        let projection_width = (2.0 * q_heads + 2.0 * kv_heads) * hd
            + q_heads * hd
            + (index_heads + index_kv_heads) * id;
        let projection_flops = 2.0 * tokens * h * projection_width;
        let sparse_attention_flops = 4.0 * batch * query_len * selected * q_heads * hd;
        let indexer_flops = 4.0 * batch * query_len * compressed * index_heads * id;
        let flops = projection_flops + sparse_attention_flops + indexer_flops;
        let tc_flops = quant_tc_flops(&db.system_spec, self.projection_dtype.mapping())?;
        let math_ms = flops / tc_flops * 1e3;
        let weight_bytes = self.weight_bytes() / self.scale_factor.max(f64::EPSILON);
        let kv_bytes = batch
            * (query_len + selected)
            * (q_heads * hd + kv_heads * hd + index_heads * id)
            * self.kv_dtype.mapping().memory;
        let mem_ms = (weight_bytes + kv_bytes) / db.system_spec.gpu.mem_bw * 1e3;
        Ok(math_ms.max(mem_ms))
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        batch: u32,
        query_len: u32,
        kv_len: u32,
    ) -> Result<PerformanceResult, AicError> {
        let sol = self.sol_ms(
            db,
            f64::from(batch),
            f64::from(query_len),
            f64::from(kv_len),
        )?;
        let mut key = self.key();
        if self.overlap_mode == "auto" {
            key.overlap_mode = if self.graph_mode == "cuda_graph"
                && u64::from(batch) * u64::from(query_len) < 1024
            {
                "indexer_qkv".into()
            } else {
                "serial".into()
            };
        }
        match db.database_mode {
            DatabaseMode::Sol | DatabaseMode::SolFull => {
                Ok(PerformanceResult::new(sol * self.scale_factor, Source::Sol))
            }
            DatabaseMode::Empirical => Err(unsupported_empirical("Qwen QSA")),
            DatabaseMode::Silicon | DatabaseMode::Hybrid => {
                let sol_fn = |coords: &[f64]| {
                    self.sol_ms(db, coords[0], coords[1], coords[2])
                        .unwrap_or(f64::NAN)
                };
                db.qwen4
                    .query_qsa(&key, batch, query_len, kv_len, &sol_fn)
                    .map(|leaf| measured_result(leaf, self.scale_factor))
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QwenHcOp {
    pub name: String,
    pub scale_factor: f64,
    pub stage: String,
    pub hidden_size: u32,
    pub stream_count: u32,
    pub lowrank_width: u32,
    pub dtype: GemmQuantMode,
    pub graph_mode: String,
}

impl QwenHcOp {
    fn key(&self) -> HcKey {
        HcKey {
            stage: self.stage.clone(),
            hidden_size: self.hidden_size,
            stream_count: self.stream_count,
            lowrank_width: self.lowrank_width,
            dtype: self.dtype.mapping().name.to_string(),
            graph_mode: self.graph_mode.clone(),
        }
    }

    pub fn weight_bytes(&self) -> f64 {
        let h = f64::from(self.hidden_size);
        let streams = f64::from(self.stream_count);
        let width = streams * h;
        let values = if self.stage == "mix" {
            2.0 * width * f64::from(self.lowrank_width) + width
        } else {
            width * streams
        };
        values * self.dtype.mapping().memory * self.scale_factor
    }

    fn sol_ms(&self, db: &PerfDatabase, tokens: f64) -> Result<f64, AicError> {
        let h = f64::from(self.hidden_size);
        let streams = f64::from(self.stream_count);
        let width = streams * h;
        let flops = if self.stage == "mix" {
            4.0 * tokens * width * f64::from(self.lowrank_width) + 4.0 * tokens * width
        } else {
            2.0 * tokens * width * streams + 4.0 * tokens * width
        };
        let tc_flops = quant_tc_flops(&db.system_spec, self.dtype.mapping())?;
        let math_ms = flops / tc_flops * 1e3;
        let bytes = self.weight_bytes() / self.scale_factor.max(f64::EPSILON)
            + 4.0 * tokens * width * self.dtype.mapping().memory;
        Ok(math_ms.max(bytes / db.system_spec.gpu.mem_bw * 1e3))
    }

    pub fn query(&self, db: &PerfDatabase, tokens: u32) -> Result<PerformanceResult, AicError> {
        let sol = self.sol_ms(db, f64::from(tokens))?;
        match db.database_mode {
            DatabaseMode::Sol | DatabaseMode::SolFull => {
                Ok(PerformanceResult::new(sol * self.scale_factor, Source::Sol))
            }
            DatabaseMode::Empirical => Err(unsupported_empirical("Qwen HC")),
            DatabaseMode::Silicon | DatabaseMode::Hybrid => {
                let sol_fn = |x: f64| self.sol_ms(db, x).unwrap_or(f64::NAN);
                db.qwen4
                    .query_hc(&self.key(), tokens, &sol_fn)
                    .map(|leaf| measured_result(leaf, self.scale_factor))
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QwenPleOp {
    pub name: String,
    pub scale_factor: f64,
    pub phase: String,
    pub tp_size: u32,
    pub hidden_size: u32,
    pub embedding_width: u32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub padded_vocab_size: u64,
    pub conv_width: u32,
    pub table_dtype: String,
    pub placement: String,
    pub graph_mode: String,
    pub prefetch_mode: String,
}

impl QwenPleOp {
    fn key(&self) -> PleKey {
        PleKey {
            phase: self.phase.clone(),
            tp_size: self.tp_size,
            hidden_size: self.hidden_size,
            embedding_width: self.embedding_width,
            ngram_size: self.ngram_size,
            heads_per_ngram: self.heads_per_ngram,
            padded_vocab_size: self.padded_vocab_size,
            conv_width: self.conv_width,
            table_dtype: self.table_dtype.clone(),
            placement: self.placement.clone(),
            graph_mode: self.graph_mode.clone(),
            prefetch_mode: self.prefetch_mode.clone(),
        }
    }

    fn table_element_bytes(&self) -> f64 {
        match self.table_dtype.as_str() {
            "float8_e4m3fn" | "fp8" => 1.0,
            _ => 2.0,
        }
    }

    pub fn table_weight_bytes(&self) -> f64 {
        let heads = u64::from((self.ngram_size - 1) * self.heads_per_ngram);
        let head_dim = u64::from(self.embedding_width) / heads.max(1);
        self.padded_vocab_size as f64 * head_dim as f64 * self.table_element_bytes()
            / f64::from(self.tp_size.max(1))
            * self.scale_factor
    }

    pub fn weight_bytes(&self) -> f64 {
        let h = f64::from(self.hidden_size);
        let streams = 4.0;
        let e = f64::from(self.embedding_width);
        let resident_table = if self.placement == "resident" {
            self.table_weight_bytes() / self.scale_factor.max(f64::EPSILON)
        } else {
            0.0
        };
        let module_values =
            e * (streams * h + h) + streams * h * f64::from(self.conv_width) + 3.0 * streams * h;
        (resident_table + 2.0 * module_values) * self.scale_factor
    }

    pub fn host_weight_bytes(&self) -> f64 {
        if self.placement == "resident" {
            0.0
        } else {
            self.table_weight_bytes()
        }
    }

    fn sol_ms(&self, db: &PerfDatabase, batch: f64, query_len: f64) -> f64 {
        let tokens = batch * query_len;
        let h = f64::from(self.hidden_size);
        let streams = 4.0;
        let e = f64::from(self.embedding_width);
        let flops = 2.0 * tokens * e * (streams * h + h) + 8.0 * tokens * streams * h;
        let math_ms = flops / db.system_spec.gpu.bfloat16_tc_flops.unwrap_or(f64::NAN) * 1e3;
        let table_read = tokens * e * self.table_element_bytes();
        let module_bytes = 6.0 * tokens * streams * h * 2.0;
        let mem_ms = (table_read + module_bytes) / db.system_spec.gpu.mem_bw * 1e3;
        math_ms.max(mem_ms)
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        batch: u32,
        query_len: u32,
    ) -> Result<PerformanceResult, AicError> {
        if self.placement != "resident"
            && matches!(db.database_mode, DatabaseMode::Sol | DatabaseMode::SolFull)
        {
            return Err(AicError::SolNotImplemented(format!(
                "Qwen PLE placement {:?} requires measured transfer/prefetch overlap",
                self.placement
            )));
        }
        let sol = self.sol_ms(db, f64::from(batch), f64::from(query_len));
        match db.database_mode {
            DatabaseMode::Sol | DatabaseMode::SolFull => {
                Ok(PerformanceResult::new(sol * self.scale_factor, Source::Sol))
            }
            DatabaseMode::Empirical => Err(unsupported_empirical("Qwen PLE")),
            DatabaseMode::Silicon | DatabaseMode::Hybrid => {
                let sol_fn = |coords: &[f64]| self.sol_ms(db, coords[0], coords[1]);
                db.qwen4
                    .query_ple(&self.key(), batch, query_len, &sol_fn)
                    .map(|leaf| measured_result(leaf, self.scale_factor))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qsa(tp_size: u32) -> QwenQsaOp {
        QwenQsaOp {
            name: "qsa".into(),
            scale_factor: 1.0,
            phase: "context".into(),
            hidden_size: 2560,
            num_heads: 24,
            num_kv_heads: 2,
            head_dim: 256,
            tp_size,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            projection_dtype: GemmQuantMode::Bfloat16,
            kv_dtype: KvCacheQuantMode::Bfloat16,
            graph_mode: "eager".into(),
            overlap_mode: "serial".into(),
        }
    }

    fn ple(placement: &str) -> QwenPleOp {
        QwenPleOp {
            name: "ple".into(),
            scale_factor: 1.0,
            phase: "context".into(),
            tp_size: 8,
            hidden_size: 2560,
            embedding_width: 2560,
            ngram_size: 3,
            heads_per_ngram: 8,
            padded_vocab_size: 320_001_536,
            conv_width: 4,
            table_dtype: "float8_e4m3fn".into(),
            placement: placement.into(),
            graph_mode: "eager".into(),
            prefetch_mode: "none".into(),
        }
    }

    #[test]
    fn qsa_indexer_projection_is_replicated_qk_at_every_tp() {
        // Attention widths independently calculated from Q/gate/K/V/output.
        for (tp, attention_width) in [(1, 19_456), (2, 9_728), (4, 5_120), (8, 2_816)] {
            let expected = 2560.0 * f64::from(attention_width + 640) * 2.0;
            assert_eq!(qsa(tp).weight_bytes(), expected);
        }
    }

    #[test]
    fn ple_placement_moves_only_the_table_between_device_and_host() {
        let resident = ple("resident");
        let pinned = ple("pinned");
        assert_eq!(resident.host_weight_bytes(), 0.0);
        assert_eq!(pinned.host_weight_bytes(), pinned.table_weight_bytes());
        assert_eq!(
            resident.weight_bytes() - pinned.weight_bytes(),
            resident.table_weight_bytes()
        );
    }
}
