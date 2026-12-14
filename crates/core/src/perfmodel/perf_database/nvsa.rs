// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

use crate::common::error::AicError;
use crate::config::PerfSource;
use crate::operators::NvsaModuleOp;
use crate::perf_database::parquet_loader::PerfReader;
use crate::perf_database::perf_interp::{LeafValue, Node, OpInterpConfig, PreparedGrid};
use crate::perf_database::{SourceResolver, kernel_source_ok};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    architecture: String,
    kv_dtype: String,
    fmha_dtype: String,
    num_heads: u32,
    verify_width: u32,
    index_topk: u32,
}

struct Point {
    prefix: u32,
    seq: u32,
    batch: u32,
    leaf: LeafValue,
}

struct Grids {
    points: BTreeMap<Key, Vec<Point>>,
    prepared: RwLock<BTreeMap<(Key, bool), PreparedGrid>>,
}

pub struct NvsaTable {
    context_sources: Vec<PerfSource>,
    generation_sources: Vec<PerfSource>,
    context: OnceLock<Result<Grids, AicError>>,
    generation: OnceLock<Result<Grids, AicError>>,
}

impl NvsaTable {
    pub fn with_sources(root: PathBuf, resolver: &Arc<SourceResolver>) -> Result<Self, AicError> {
        Ok(Self {
            context_sources: resolver.sources_for("nvsa_context_module_perf.parquet", &root)?,
            generation_sources: resolver
                .sources_for("nvsa_generation_module_perf.parquet", &root)?,
            context: OnceLock::new(),
            generation: OnceLock::new(),
        })
    }

    pub fn query(
        &self,
        op: &NvsaModuleOp,
        context: bool,
        batch: u32,
        seq: u32,
        prefix: u32,
        sol: &dyn Fn(&[f64]) -> f64,
    ) -> Result<LeafValue, AicError> {
        let (cell, sources) = if context {
            (&self.context, &self.context_sources)
        } else {
            (&self.generation, &self.generation_sources)
        };
        let grids = cell
            .get_or_init(|| load(sources, context))
            .as_ref()
            .map_err(|err| AicError::PerfDatabase(err.to_string()))?;
        let key = Key {
            architecture: op.architecture.clone(),
            kv_dtype: op.kv_cache_dtype.name().into(),
            fmha_dtype: op.fmha_quant_mode.name().into(),
            num_heads: op.num_heads,
            verify_width: op.verify_width.max(1),
            index_topk: op.index_topk,
        };
        let cache_key = (key.clone(), seq.saturating_add(prefix) > op.index_topk);
        if !grids
            .prepared
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .contains_key(&cache_key)
        {
            let rows = grids
                .points
                .get(&key)
                .ok_or_else(|| AicError::PerfDatabase(format!("NVSA data missing for {key:?}")))?;
            let mut root = Node::branch();
            let mut found = false;
            for row in rows {
                if (row.prefix.saturating_add(row.seq) > op.index_topk) != cache_key.1 {
                    continue;
                }
                found = true;
                if context {
                    insert(&mut root, &[row.prefix, row.seq, row.batch], row.leaf);
                } else {
                    insert(&mut root, &[row.batch, row.seq], row.leaf);
                }
            }
            if !found {
                return Err(AicError::PerfDatabase(format!(
                    "NVSA regime data missing for {cache_key:?}"
                )));
            }
            grids
                .prepared
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(cache_key.clone())
                .or_insert_with(|| PreparedGrid::new(root));
        }
        let prepared = grids
            .prepared
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        let grid = &prepared[&cache_key];
        if context {
            let cfg = OpInterpConfig::grid(&["prefix", "seq_len", "batch"], sol);
            grid.query_value(&cfg, &[prefix as f64, seq as f64, batch as f64])
        } else {
            let cfg = OpInterpConfig::grid(&["batch", "seq_len"], sol);
            grid.query_value(&cfg, &[batch as f64, seq as f64])
        }
    }
}

fn insert(node: &mut Node, path: &[u32], leaf: LeafValue) {
    let Node::Branch(children) = node else { return };
    if path.len() == 1 {
        children.entry(path[0]).or_insert(Node::Leaf(leaf));
    } else {
        insert(
            children.entry(path[0]).or_insert_with(Node::branch),
            &path[1..],
            leaf,
        );
    }
}

fn load(sources: &[PerfSource], context: bool) -> Result<Grids, AicError> {
    let mut points: BTreeMap<Key, Vec<Point>> = BTreeMap::new();
    for source in sources {
        if !source.path().exists() {
            continue;
        }
        let reader = PerfReader::open(source.path())?;
        let architecture = reader.col("architecture")?;
        let kv = reader.col("kv_cache_dtype")?;
        let fmha = reader.col("fmha_quant_mode")?;
        let heads = reader.col("num_heads")?;
        let width = reader.col("verify_width")?;
        let topk = reader.col("index_topk")?;
        let batch = reader.col("batch_size")?;
        let seq = reader.col("seq_len")?;
        let prefix = if context {
            Some(reader.col("prefix")?)
        } else {
            None
        };
        let latency = reader.col("latency")?;
        let power = reader.col_optional("power");
        let kernel = reader.col_optional("kernel_source");
        for row in reader.rows()? {
            let row = row?;
            if !kernel_source_ok(source.kernel_sources(), kernel, &row)? {
                continue;
            }
            let b = row.u32(batch)?;
            let s = row.u32(seq)?;
            let p = match prefix {
                Some(c) => row.u32(c)?,
                None => 0,
            };
            let key = Key {
                architecture: row.str_owned(architecture)?,
                kv_dtype: row.str_owned(kv)?,
                fmha_dtype: row.str_owned(fmha)?,
                num_heads: row.u32(heads)?,
                verify_width: row.u32(width)?.max(1),
                index_topk: row.u32(topk)?,
            };
            let leaf =
                LeafValue::with_power(row.f64(latency)?, row.f64_optional(power)?.unwrap_or(0.0));
            points.entry(key).or_default().push(Point {
                prefix: p,
                seq: s,
                batch: b,
                leaf,
            });
        }
    }
    if points.is_empty() {
        return Err(AicError::PerfDatabase("no NVSA rows loaded".into()));
    }
    Ok(Grids {
        points,
        prepared: RwLock::new(BTreeMap::new()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::enums::{FmhaQuantMode, KvCacheQuantMode};
    use crate::config::PerfDbSources;
    use crate::perf_database::energy_test_fixtures::{Col, write_parquet};

    #[test]
    fn parquet_lookup_does_not_interpolate_across_topk() {
        let tmp = tempfile::tempdir().unwrap();
        write_parquet(
            &tmp.path().join("nvsa_generation_module_perf.parquet"),
            &[
                Col::Str("architecture", vec!["test", "test"]),
                Col::Str("kv_cache_dtype", vec!["nvfp4", "nvfp4"]),
                Col::Str("fmha_quant_mode", vec!["bfloat16", "bfloat16"]),
                Col::I64("num_heads", vec![32, 32]),
                Col::I64("verify_width", vec![1, 1]),
                Col::I64("index_topk", vec![2048, 2048]),
                Col::I64("batch_size", vec![1, 1]),
                Col::I64("seq_len", vec![2048, 2049]),
                Col::F64("latency", vec![1.0, 10.0]),
            ],
        );
        let resolver = Arc::new(SourceResolver::fixed(PerfDbSources::default()));
        let table = NvsaTable::with_sources(tmp.path().to_path_buf(), &resolver).unwrap();
        let mut op = NvsaModuleOp {
            name: "nvsa".into(),
            scale_factor: 1.0,
            architecture: "test".into(),
            num_heads: 32,
            num_kv_heads: 1,
            head_dim: 256,
            index_n_heads: 4,
            index_kv_heads: 1,
            index_head_dim: 128,
            index_topk: 2048,
            kv_cache_dtype: KvCacheQuantMode::Nvfp4,
            fmha_quant_mode: FmhaQuantMode::Bfloat16,
            verify_width: 1,
            sparse_kv_offload: false,
            sparse_kv_miss_rate: 0.0,
            sparse_kv_fetch_overlap: 0.0,
        };
        assert_eq!(
            table
                .query(&op, false, 1, 2048, 0, &|_| 1.0)
                .unwrap()
                .latency,
            1.0
        );
        assert_eq!(
            table
                .query(&op, false, 1, 2049, 0, &|_| 1.0)
                .unwrap()
                .latency,
            10.0
        );
        assert_eq!(
            table
                .query(&op, false, 1, 2047, 0, &|_| 1.0)
                .unwrap()
                .latency,
            1.0
        );
        assert_eq!(
            table
                .query(&op, false, 1, 2050, 0, &|_| 1.0)
                .unwrap()
                .latency,
            10.0
        );
        op.index_topk = 1024;
        assert!(matches!(
            table.query(&op, false, 1, 2049, 0, &|_| 1.0),
            Err(AicError::PerfDatabase(_))
        ));
    }

    #[test]
    fn parquet_requires_topk_identity() {
        let tmp = tempfile::tempdir().unwrap();
        write_parquet(
            &tmp.path().join("nvsa_generation_module_perf.parquet"),
            &[
                Col::Str("architecture", vec!["test"]),
                Col::Str("kv_cache_dtype", vec!["nvfp4"]),
                Col::Str("fmha_quant_mode", vec!["bfloat16"]),
                Col::I64("num_heads", vec![32]),
                Col::I64("verify_width", vec![1]),
                Col::I64("batch_size", vec![1]),
                Col::I64("seq_len", vec![2048]),
                Col::F64("latency", vec![1.0]),
            ],
        );
        let resolver = Arc::new(SourceResolver::fixed(PerfDbSources::default()));
        let table = NvsaTable::with_sources(tmp.path().to_path_buf(), &resolver).unwrap();
        assert!(matches!(
            table
                .generation
                .get_or_init(|| load(&table.generation_sources, false)),
            Err(AicError::PerfDatabase(_))
        ));
    }
}
