// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Qwen3.8-Flash-Next module tables.
//!
//! Categorical kernel identity is exact. Only workload coordinates are
//! interpolated: QSA `(batch, query_len, kv_len)`, HC `num_tokens`, and PLE
//! `(batch, query_len)`. This keeps different precision, placement, graph,
//! overlap, and structural buckets from silently borrowing one another.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use super::axis_curve::LeafAxisCurve;
use super::perf_interp::{LeafValue, Node, OpInterpConfig, PreparedGrid};
use super::{SourceResolver, kernel_source_ok};
use crate::common::error::AicError;
use crate::config::PerfSource;
use crate::perf_database::parquet_loader::PerfReader;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct QsaKey {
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
    pub projection_dtype: String,
    pub kv_dtype: String,
    pub graph_mode: String,
    pub overlap_mode: String,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct HcKey {
    pub stage: String,
    pub hidden_size: u32,
    pub stream_count: u32,
    pub lowrank_width: u32,
    pub dtype: String,
    pub graph_mode: String,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PleKey {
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

struct Qwen4Grids {
    qsa: BTreeMap<QsaKey, PreparedGrid>,
    hc: BTreeMap<HcKey, LeafAxisCurve>,
    ple: BTreeMap<PleKey, PreparedGrid>,
}

pub struct Qwen4Table {
    data_root: PathBuf,
    qsa_sources: Vec<PerfSource>,
    hc_sources: Vec<PerfSource>,
    ple_sources: Vec<PerfSource>,
    grids: OnceLock<Result<Qwen4Grids, AicError>>,
}

impl Qwen4Table {
    pub fn with_sources(data_root: PathBuf, resolver: &SourceResolver) -> Result<Self, AicError> {
        Ok(Self {
            qsa_sources: resolver.sources_for("qwen_qsa_perf.parquet", &data_root)?,
            hc_sources: resolver.sources_for("qwen_hc_perf.parquet", &data_root)?,
            ple_sources: resolver.sources_for("qwen_ple_perf.parquet", &data_root)?,
            data_root,
            grids: OnceLock::new(),
        })
    }

    pub fn query_qsa(
        &self,
        key: &QsaKey,
        batch: u32,
        query_len: u32,
        kv_len: u32,
        sol: &dyn Fn(&[f64]) -> f64,
    ) -> Result<LeafValue, AicError> {
        let grid = self
            .load()?
            .qsa
            .get(key)
            .ok_or_else(|| self.missing("QSA", key))?;
        let cfg = OpInterpConfig::grid(&["batch", "query_len", "kv_len"], sol);
        grid.query_value(
            &cfg,
            &[f64::from(batch), f64::from(query_len), f64::from(kv_len)],
        )
    }

    pub fn query_hc(
        &self,
        key: &HcKey,
        num_tokens: u32,
        sol: &dyn Fn(f64) -> f64,
    ) -> Result<LeafValue, AicError> {
        self.load()?
            .hc
            .get(key)
            .ok_or_else(|| self.missing("HC", key))?
            .query(f64::from(num_tokens), sol)
    }

    pub fn query_ple(
        &self,
        key: &PleKey,
        batch: u32,
        query_len: u32,
        sol: &dyn Fn(&[f64]) -> f64,
    ) -> Result<LeafValue, AicError> {
        let grid = self
            .load()?
            .ple
            .get(key)
            .ok_or_else(|| self.missing("PLE", key))?;
        let cfg = OpInterpConfig::grid(&["batch", "query_len"], sol);
        grid.query_value(&cfg, &[f64::from(batch), f64::from(query_len)])
    }

    fn load(&self) -> Result<&Qwen4Grids, AicError> {
        self.grids
            .get_or_init(|| load_all(&self.qsa_sources, &self.hc_sources, &self.ple_sources))
            .as_ref()
            .map_err(|err| AicError::PerfDatabase(err.to_string()))
    }

    fn missing(&self, family: &str, key: &impl std::fmt::Debug) -> AicError {
        AicError::PerfDatabase(format!(
            "Qwen {family} data missing for {key:?} at {}",
            self.data_root.display()
        ))
    }
}

fn load_all(
    qsa_sources: &[PerfSource],
    hc_sources: &[PerfSource],
    ple_sources: &[PerfSource],
) -> Result<Qwen4Grids, AicError> {
    Ok(Qwen4Grids {
        qsa: load_qsa(qsa_sources)?,
        hc: load_hc(hc_sources)?,
        ple: load_ple(ple_sources)?,
    })
}

fn load_qsa(sources: &[PerfSource]) -> Result<BTreeMap<QsaKey, PreparedGrid>, AicError> {
    let mut grids: BTreeMap<QsaKey, Node> = BTreeMap::new();
    for source in sources {
        if !source.path().is_file() {
            continue;
        }
        let reader = PerfReader::open(source.path())?;
        let phase = reader.col("phase")?;
        let batch = reader.col("batch_size")?;
        let query = reader.col("query_length")?;
        let kv = reader.col("kv_length")?;
        let hidden = reader.col("hidden_size")?;
        let heads = reader.col("num_heads")?;
        let kv_heads = reader.col("num_kv_heads")?;
        let head_dim = reader.col("head_dim")?;
        let tp = reader.col("tp_size")?;
        let index_heads = reader.col("indexer_n_heads")?;
        let index_kv_heads = reader.col("indexer_kv_heads")?;
        let index_dim = reader.col("indexer_head_dim")?;
        let budget = reader.col("indexer_budget")?;
        let ratio = reader.col("indexer_compress_ratio")?;
        let projection_dtype = reader.col("projection_dtype")?;
        let kv_dtype = reader.col("kv_dtype")?;
        let graph = reader.col("graph_mode")?;
        let overlap = reader.col("overlap_mode")?;
        let latency = reader.col("latency")?;
        let power = reader.col_optional("power");
        let kernel = reader.col_optional("kernel_source");
        for row in reader.rows()? {
            let row = row?;
            if !kernel_source_ok(source.kernel_sources(), kernel, &row)? {
                continue;
            }
            let key = QsaKey {
                phase: row.str_owned(phase)?,
                hidden_size: row.u32(hidden)?,
                num_heads: row.u32(heads)?,
                num_kv_heads: row.u32(kv_heads)?,
                head_dim: row.u32(head_dim)?,
                tp_size: row.u32(tp)?,
                indexer_n_heads: row.u32(index_heads)?,
                indexer_kv_heads: row.u32(index_kv_heads)?,
                indexer_head_dim: row.u32(index_dim)?,
                indexer_budget: row.u32(budget)?,
                indexer_compress_ratio: row.u32(ratio)?,
                projection_dtype: row.str_owned(projection_dtype)?,
                kv_dtype: row.str_owned(kv_dtype)?,
                graph_mode: row.str_owned(graph)?,
                overlap_mode: row.str_owned(overlap)?,
            };
            grids
                .entry(key)
                .or_insert_with(Node::branch)
                .insert_value_first_wins(
                    &[row.u32(batch)?, row.u32(query)?, row.u32(kv)?],
                    LeafValue::with_power(
                        row.f64(latency)?,
                        row.f64_optional(power)?.unwrap_or(0.0),
                    ),
                );
        }
    }
    Ok(grids
        .into_iter()
        .map(|(key, node)| (key, PreparedGrid::new(node)))
        .collect())
}

fn load_hc(sources: &[PerfSource]) -> Result<BTreeMap<HcKey, LeafAxisCurve>, AicError> {
    let mut curves: BTreeMap<HcKey, BTreeMap<u32, LeafValue>> = BTreeMap::new();
    for source in sources {
        if !source.path().is_file() {
            continue;
        }
        let reader = PerfReader::open(source.path())?;
        let stage = reader.col("stage")?;
        let tokens = reader.col("num_tokens")?;
        let hidden = reader.col("hidden_size")?;
        let streams = reader.col("stream_count")?;
        let lowrank = reader.col("lowrank_width")?;
        let dtype = reader.col("dtype")?;
        let graph = reader.col("graph_mode")?;
        let latency = reader.col("latency")?;
        let power = reader.col_optional("power");
        let kernel = reader.col_optional("kernel_source");
        for row in reader.rows()? {
            let row = row?;
            if !kernel_source_ok(source.kernel_sources(), kernel, &row)? {
                continue;
            }
            let key = HcKey {
                stage: row.str_owned(stage)?,
                hidden_size: row.u32(hidden)?,
                stream_count: row.u32(streams)?,
                lowrank_width: row.u32(lowrank)?,
                dtype: row.str_owned(dtype)?,
                graph_mode: row.str_owned(graph)?,
            };
            curves
                .entry(key)
                .or_default()
                .entry(row.u32(tokens)?)
                .or_insert(LeafValue::with_power(
                    row.f64(latency)?,
                    row.f64_optional(power)?.unwrap_or(0.0),
                ));
        }
    }
    Ok(curves
        .into_iter()
        .map(|(key, curve)| (key, LeafAxisCurve::from_map("num_tokens", curve)))
        .collect())
}

fn load_ple(sources: &[PerfSource]) -> Result<BTreeMap<PleKey, PreparedGrid>, AicError> {
    let mut grids: BTreeMap<PleKey, Node> = BTreeMap::new();
    for source in sources {
        if !source.path().is_file() {
            continue;
        }
        let reader = PerfReader::open(source.path())?;
        let phase = reader.col("phase")?;
        let batch = reader.col("batch_size")?;
        let query = reader.col("query_length")?;
        let tp = reader.col("tp_size")?;
        let hidden = reader.col("hidden_size")?;
        let embedding = reader.col("embedding_width")?;
        let ngram = reader.col("ngram_size")?;
        let heads = reader.col("heads_per_ngram")?;
        let vocab = reader.col("padded_vocab_size")?;
        let conv = reader.col("conv_width")?;
        let dtype = reader.col("table_dtype")?;
        let placement = reader.col("placement")?;
        let graph = reader.col("graph_mode")?;
        let prefetch = reader.col("prefetch_mode")?;
        let latency = reader.col("latency")?;
        let power = reader.col_optional("power");
        let kernel = reader.col_optional("kernel_source");
        for row in reader.rows()? {
            let row = row?;
            if !kernel_source_ok(source.kernel_sources(), kernel, &row)? {
                continue;
            }
            let key = PleKey {
                phase: row.str_owned(phase)?,
                tp_size: row.u32(tp)?,
                hidden_size: row.u32(hidden)?,
                embedding_width: row.u32(embedding)?,
                ngram_size: row.u32(ngram)?,
                heads_per_ngram: row.u32(heads)?,
                padded_vocab_size: row.u64(vocab)?,
                conv_width: row.u32(conv)?,
                table_dtype: row.str_owned(dtype)?,
                placement: row.str_owned(placement)?,
                graph_mode: row.str_owned(graph)?,
                prefetch_mode: row.str_owned(prefetch)?,
            };
            grids
                .entry(key)
                .or_insert_with(Node::branch)
                .insert_value_first_wins(
                    &[row.u32(batch)?, row.u32(query)?],
                    LeafValue::with_power(
                        row.f64(latency)?,
                        row.f64_optional(power)?.unwrap_or(0.0),
                    ),
                );
        }
    }
    Ok(grids
        .into_iter()
        .map(|(key, node)| (key, PreparedGrid::new(node)))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PerfSource;
    use crate::perf_database::energy_test_fixtures::{Col, write_parquet};

    fn source(path: &std::path::Path) -> Vec<PerfSource> {
        vec![PerfSource(path.to_path_buf(), None)]
    }

    #[test]
    fn loaders_preserve_all_physical_identity_keys_and_power() {
        let tmp = tempfile::tempdir().unwrap();
        let qsa_path = tmp.path().join("qwen_qsa_perf.parquet");
        write_parquet(
            &qsa_path,
            &[
                Col::Str("phase", vec!["context"]),
                Col::I64("batch_size", vec![2]),
                Col::I64("query_length", vec![128]),
                Col::I64("kv_length", vec![192]),
                Col::I64("hidden_size", vec![2560]),
                Col::I64("num_heads", vec![24]),
                Col::I64("num_kv_heads", vec![2]),
                Col::I64("head_dim", vec![256]),
                Col::I64("tp_size", vec![8]),
                Col::I64("indexer_n_heads", vec![4]),
                Col::I64("indexer_kv_heads", vec![1]),
                Col::I64("indexer_head_dim", vec![128]),
                Col::I64("indexer_budget", vec![2048]),
                Col::I64("indexer_compress_ratio", vec![4]),
                Col::Str("projection_dtype", vec!["bfloat16"]),
                Col::Str("kv_dtype", vec!["bfloat16"]),
                Col::Str("graph_mode", vec!["eager"]),
                Col::Str("overlap_mode", vec!["serial"]),
                Col::Str("kernel_source", vec!["qwen_qsa"]),
                Col::F64("latency", vec![1.25]),
                Col::F64("power", vec![200.0]),
            ],
        );
        let qsa_key = QsaKey {
            phase: "context".into(),
            hidden_size: 2560,
            num_heads: 24,
            num_kv_heads: 2,
            head_dim: 256,
            tp_size: 8,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            projection_dtype: "bfloat16".into(),
            kv_dtype: "bfloat16".into(),
            graph_mode: "eager".into(),
            overlap_mode: "serial".into(),
        };
        let qsa = load_qsa(&source(&qsa_path)).unwrap();
        let qsa_leaf = qsa[&qsa_key]
            .query_value(
                &OpInterpConfig::grid(&["batch", "query_len", "kv_len"], &|_| 1.0),
                &[2.0, 128.0, 192.0],
            )
            .unwrap();
        assert_eq!((qsa_leaf.latency, qsa_leaf.energy), (1.25, 250.0));

        let hc_path = tmp.path().join("qwen_hc_perf.parquet");
        write_parquet(
            &hc_path,
            &[
                Col::Str("stage", vec!["mix"]),
                Col::I64("num_tokens", vec![256]),
                Col::I64("hidden_size", vec![2560]),
                Col::I64("stream_count", vec![4]),
                Col::I64("lowrank_width", vec![320]),
                Col::Str("dtype", vec!["bfloat16"]),
                Col::Str("graph_mode", vec!["eager"]),
                Col::Str("kernel_source", vec!["qwen_hc"]),
                Col::F64("latency", vec![0.5]),
                Col::F64("power", vec![100.0]),
            ],
        );
        let hc_key = HcKey {
            stage: "mix".into(),
            hidden_size: 2560,
            stream_count: 4,
            lowrank_width: 320,
            dtype: "bfloat16".into(),
            graph_mode: "eager".into(),
        };
        let hc = load_hc(&source(&hc_path)).unwrap();
        assert_eq!(hc[&hc_key].get(256).unwrap().energy, 50.0);

        let ple_path = tmp.path().join("qwen_ple_perf.parquet");
        write_parquet(
            &ple_path,
            &[
                Col::Str("phase", vec!["generation"]),
                Col::I64("batch_size", vec![8]),
                Col::I64("query_length", vec![1]),
                Col::I64("tp_size", vec![8]),
                Col::I64("hidden_size", vec![2560]),
                Col::I64("embedding_width", vec![2560]),
                Col::I64("ngram_size", vec![3]),
                Col::I64("heads_per_ngram", vec![8]),
                Col::I64("padded_vocab_size", vec![320_001_536]),
                Col::I64("conv_width", vec![4]),
                Col::Str("table_dtype", vec!["float8_e4m3fn"]),
                Col::Str("placement", vec!["resident"]),
                Col::Str("graph_mode", vec!["cuda_graph"]),
                Col::Str("prefetch_mode", vec!["none"]),
                Col::Str("kernel_source", vec!["qwen_ple"]),
                Col::F64("latency", vec![0.75]),
                Col::F64("power", vec![120.0]),
            ],
        );
        let ple_key = PleKey {
            phase: "generation".into(),
            tp_size: 8,
            hidden_size: 2560,
            embedding_width: 2560,
            ngram_size: 3,
            heads_per_ngram: 8,
            padded_vocab_size: 320_001_536,
            conv_width: 4,
            table_dtype: "float8_e4m3fn".into(),
            placement: "resident".into(),
            graph_mode: "cuda_graph".into(),
            prefetch_mode: "none".into(),
        };
        let ple = load_ple(&source(&ple_path)).unwrap();
        let ple_leaf = ple[&ple_key]
            .query_value(
                &OpInterpConfig::grid(&["batch", "query_len"], &|_| 1.0),
                &[8.0, 1.0],
            )
            .unwrap();
        assert_eq!((ple_leaf.latency, ple_leaf.energy), (0.75, 90.0));
    }
}
