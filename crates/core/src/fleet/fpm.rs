// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AISim `ForwardPassPerfModel` (FPM) and `estimate_kv_cache` integration for
//! [`crate::fleet`].
//!
//! When a pool configures `perf_model: Some("hybrid" | "silicon" | "empirical" | "sol")`
//! (requiring the `embed-python` / `python` feature on `aisim-core`), each
//! unique `(model, hardware, backend, worker_type, parallelism, precision)` is
//! compiled once via [`ForwardPassPerfModel::best_available`] and cached in
//! [`FleetFpmCache`]. During replay, all forward-pass latency predictions run
//! natively in pure Rust with zero Python/GIL re-entry, accelerated by a
//! deterministic 16-shard quantized [`FpmMemo`].

use anyhow::{Result, bail};

use crate::DatabaseMode;
#[cfg(feature = "python")]
use crate::engine::{IterationMs, MixedPassMs, PrefillTotals, RankWork, TimingModel};
use crate::fleet::engine::PoolEngineConfig;
#[cfg(feature = "python")]
use crate::fleet::engine::{EngineBackend, EngineMode};
use crate::replay::ReplayEngineFactory;
#[cfg(feature = "python")]
use crate::{
    BackendKind, DataType, ENGINE_CONFIG_SCHEMA_VERSION, EngineConfig as AicEngineConfig,
    ForwardPassMetrics, ForwardPassPerfModel, ForwardPassPerfModelConfig, ForwardPassPerfReadiness,
    ForwardPassWorkerType, KvCacheEstimateOptions, KvCacheEstimateRequest, KvCacheMemoryFraction,
    ParallelMapping, QuantizationConfig, ScheduledRequestMetrics, estimate_kv_cache,
};
#[cfg(feature = "python")]
use anyhow::{Context, ensure};
#[cfg(feature = "python")]
use std::collections::HashMap;
#[cfg(feature = "python")]
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
#[cfg(feature = "python")]
use std::sync::{Arc, Mutex};

/// Resolved performance configuration for spawning a pool generation.
pub(crate) struct ResolvedPoolPerf {
    pub(crate) engine: PoolEngineConfig,
    pub(crate) factory: ReplayEngineFactory,
}

/// Maps shorthand GPU SKU names (e.g. `GB300`, `B200`, `H200`) to AISimulate's
/// canonical bundled system identifiers.
pub fn map_hardware_to_aisim_system(hardware: &str) -> String {
    let normalized = hardware.trim().to_ascii_lowercase().replace('-', "_");
    match normalized.as_str() {
        "gb300" | "gb300_sxm" | "gb300_nvl" => "gb300".to_owned(),
        "gb200" | "gb200_sxm" | "gb200_nvl" => "gb200".to_owned(),
        "b300" | "b300_sxm" => "b300_sxm".to_owned(),
        "b200" | "b200_sxm" => "b200_sxm".to_owned(),
        "h200" | "h200_sxm" | "h200_141gb" => "h200_sxm".to_owned(),
        "h100" | "h100_sxm" | "h100_80gb" => "h100_sxm".to_owned(),
        "h100_pcie" => "h100_pcie".to_owned(),
        "a100" | "a100_sxm" | "a100_80gb" => "a100_sxm".to_owned(),
        "a100_pcie" => "a100_pcie".to_owned(),
        "l40s" => "l40s".to_owned(),
        "l4" => "l4".to_owned(),
        "a30" => "a30".to_owned(),
        "b60" => "b60".to_owned(),
        _ => normalized,
    }
}

#[cfg(feature = "python")]
fn infer_precision<'a>(explicit: Option<&'a str>, model: &str) -> Option<&'a str> {
    if let Some(p) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(p);
    }
    let upper = model.to_ascii_uppercase();
    if upper.contains("NVFP4") || upper.ends_with("-FP4") || upper.contains("-FP4-") {
        Some("nvfp4")
    } else if upper.contains("FP8") {
        Some("fp8")
    } else if upper.contains("BF16") || upper.contains("BFLOAT16") {
        Some("bf16")
    } else if upper.contains("FP16") || upper.contains("FLOAT16") {
        Some("fp16")
    } else {
        None
    }
}

fn parse_database_mode(mode: &str) -> Result<Option<DatabaseMode>> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "" | "polynomial" => Ok(None),
        "hybrid" => Ok(Some(DatabaseMode::Hybrid)),
        "silicon" => Ok(Some(DatabaseMode::Silicon)),
        "empirical" => Ok(Some(DatabaseMode::Empirical)),
        "sol" => Ok(Some(DatabaseMode::Sol)),
        "sol_full" => Ok(Some(DatabaseMode::SolFull)),
        other => bail!(
            "unsupported engine.perf_model {other:?} (expected \"polynomial\", \"hybrid\", \"silicon\", \"empirical\", \"sol\", or \"sol_full\")"
        ),
    }
}

#[cfg(feature = "python")]
fn map_backend_kind(backend: EngineBackend) -> BackendKind {
    match backend {
        EngineBackend::Vllm => BackendKind::Vllm,
        EngineBackend::Sglang => BackendKind::Sglang,
        EngineBackend::Trtllm => BackendKind::Trtllm,
    }
}

#[cfg(feature = "python")]
fn map_quant_modes(precision: Option<&str>) -> (Option<String>, Option<String>, Option<String>) {
    let Some(raw) = precision.map(str::trim).filter(|s| !s.is_empty()) else {
        return (None, None, None);
    };
    match raw.to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => (
            Some("bfloat16".to_owned()),
            Some("bfloat16".to_owned()),
            Some("bfloat16".to_owned()),
        ),
        "fp16" | "float16" => (
            Some("float16".to_owned()),
            Some("float16".to_owned()),
            Some("float16".to_owned()),
        ),
        "fp8" | "fp8_e4m3" => (
            Some("fp8".to_owned()),
            Some("fp8".to_owned()),
            Some("fp8".to_owned()),
        ),
        "fp8_block" => (
            Some("fp8_block".to_owned()),
            Some("fp8_block".to_owned()),
            Some("fp8".to_owned()),
        ),
        "fp4" | "nvfp4" => (
            Some("nvfp4".to_owned()),
            Some("nvfp4".to_owned()),
            Some("fp8".to_owned()),
        ),
        "int8" => (
            Some("int8".to_owned()),
            Some("int8".to_owned()),
            Some("bfloat16".to_owned()),
        ),
        "int4" => (
            Some("int4".to_owned()),
            Some("int4".to_owned()),
            Some("bfloat16".to_owned()),
        ),
        other => (Some(other.to_owned()), Some(other.to_owned()), None),
    }
}

#[cfg(feature = "python")]
fn map_quant_dtypes(precision: Option<&str>) -> QuantizationConfig {
    let Some(raw) = precision.map(str::trim).filter(|s| !s.is_empty()) else {
        return QuantizationConfig {
            weight_dtype: None,
            moe_dtype: None,
            activation_dtype: None,
            fpm_fmha_dtype: None,
            kv_cache_dtype: None,
        };
    };
    let (weight_dtype, moe_dtype, kv_cache_dtype) = match raw.to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => (
            Some(DataType::Bfloat16),
            Some(DataType::Bfloat16),
            Some(DataType::Bfloat16),
        ),
        "fp16" | "float16" => (
            Some(DataType::Float16),
            Some(DataType::Float16),
            Some(DataType::Float16),
        ),
        "fp8" | "fp8_e4m3" => (
            Some(DataType::Fp8),
            Some(DataType::Fp8),
            Some(DataType::Fp8),
        ),
        "fp8_block" => (
            Some(DataType::Fp8Block),
            Some(DataType::Fp8Block),
            Some(DataType::Fp8),
        ),
        "fp4" | "nvfp4" => (
            Some(DataType::Nvfp4),
            Some(DataType::Nvfp4),
            Some(DataType::Fp8),
        ),
        "int8" => (
            Some(DataType::Int8),
            Some(DataType::Int8),
            Some(DataType::Bfloat16),
        ),
        "int4" => (
            Some(DataType::Int4),
            Some(DataType::Int4),
            Some(DataType::Bfloat16),
        ),
        _ => (None, None, None),
    };
    QuantizationConfig {
        weight_dtype,
        moe_dtype,
        activation_dtype: None,
        fpm_fmha_dtype: None,
        kv_cache_dtype,
    }
}

#[cfg(feature = "python")]
const MEMO_MANTISSA_BITS: u32 = 8;
#[cfg(feature = "python")]
const MEMO_SHARDS: usize = 16;

#[cfg(feature = "python")]
fn quantize_tokens(value: u32) -> u32 {
    let bits = u32::BITS - value.leading_zeros();
    if bits <= MEMO_MANTISSA_BITS {
        return value;
    }
    let shift = bits - MEMO_MANTISSA_BITS;
    let rounded = ((u64::from(value) + (1u64 << (shift - 1))) >> shift) << shift;
    u32::try_from(rounded).unwrap_or(u32::MAX)
}

#[cfg(feature = "python")]
fn quantize_metrics(metrics: &ForwardPassMetrics) -> ForwardPassMetrics {
    let s = &metrics.scheduled_requests;
    ForwardPassMetrics {
        scheduled_requests: ScheduledRequestMetrics {
            num_prefill_requests: s.num_prefill_requests,
            sum_prefill_tokens: quantize_tokens(s.sum_prefill_tokens),
            sum_prefill_kv_tokens: quantize_tokens(s.sum_prefill_kv_tokens),
            num_decode_requests: s.num_decode_requests,
            sum_decode_kv_tokens: quantize_tokens(s.sum_decode_kv_tokens),
            ..Default::default()
        },
        ..Default::default()
    }
}

#[cfg(feature = "python")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum MemoKey {
    One([u32; 5]),
    Many(Box<[[u32; 5]]>),
}

#[cfg(feature = "python")]
impl MemoKey {
    fn new(metrics_by_rank: &[ForwardPassMetrics]) -> Self {
        let rank = |m: &ForwardPassMetrics| {
            let s = &m.scheduled_requests;
            [
                s.num_prefill_requests,
                s.sum_prefill_tokens,
                s.sum_prefill_kv_tokens,
                s.num_decode_requests,
                s.sum_decode_kv_tokens,
            ]
        };
        match metrics_by_rank {
            [only] => Self::One(rank(only)),
            many => Self::Many(many.iter().map(rank).collect()),
        }
    }

    fn shard(&self) -> usize {
        BuildHasherDefault::<DefaultHasher>::default().hash_one(self) as usize % MEMO_SHARDS
    }
}

#[cfg(feature = "python")]
#[derive(Default)]
struct FpmMemo {
    shards: [Mutex<HashMap<MemoKey, f64>>; MEMO_SHARDS],
}

#[cfg(feature = "python")]
impl FpmMemo {
    fn get(&self, key: &MemoKey) -> Option<f64> {
        self.shards[key.shard()]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .copied()
    }

    fn insert(&self, key: MemoKey, ms: f64) {
        self.shards[key.shard()]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, ms);
    }
}

#[cfg(feature = "python")]
fn checked_u32(value: usize, field: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| anyhow::anyhow!("AISim {field} ({value}) exceeds u32"))
}

#[cfg(feature = "python")]
fn total_past_kv_tokens(
    batch_size: usize,
    active_kv_tokens: usize,
    total_kv_tokens: usize,
) -> usize {
    active_kv_tokens
        .saturating_sub(batch_size)
        .min(total_kv_tokens)
}

/// Pure-Rust [`TimingModel`] wrapper around a compiled
/// [`Arc<ForwardPassPerfModel>`] with a quantized memoization cache.
#[cfg(feature = "python")]
struct FleetFpmTimingModel {
    model: Arc<ForwardPassPerfModel>,
    memo: Arc<FpmMemo>,
}

#[cfg(feature = "python")]
impl FleetFpmTimingModel {
    fn estimate(&self, metrics_by_rank: &[ForwardPassMetrics]) -> Result<f64> {
        let quantized: Vec<ForwardPassMetrics> =
            metrics_by_rank.iter().map(quantize_metrics).collect();
        let key = MemoKey::new(&quantized);
        if let Some(ms) = self.memo.get(&key) {
            return Ok(ms);
        }
        let value = self
            .model
            .estimate_forward_pass_time_ms(&quantized)
            .context("AISim ForwardPassPerfModel estimation failed")?
            .ok_or_else(|| anyhow::anyhow!("AISim ForwardPassPerfModel is not ready"))?;
        ensure!(
            value.is_finite() && value >= 0.0,
            "AISim ForwardPassPerfModel returned invalid latency {value}ms"
        );
        self.memo.insert(key, value);
        Ok(value)
    }
}

#[cfg(feature = "python")]
impl TimingModel for FleetFpmTimingModel {
    fn predict_iteration_ms(&self, ranks: &[RankWork]) -> Result<Option<IterationMs>> {
        if ranks.is_empty() {
            return Ok(None);
        }
        if ranks.len() > 1 {
            let expected_dp = self
                .model
                .deployment_topology()
                .map(|t| t.attention_dp as usize);
            if expected_dp.is_some_and(|dp| dp != ranks.len()) {
                return Ok(None);
            }
        }
        let mut metrics_by_rank = Vec::with_capacity(ranks.len());
        let mut any_work = false;
        for rank in ranks {
            let mut scheduled = ScheduledRequestMetrics::default();
            if let Some(prefill) = &rank.prefill
                && prefill.totals.batch_size > 0
                && prefill.totals.new_tokens > 0
            {
                scheduled.num_prefill_requests =
                    checked_u32(prefill.totals.batch_size, "prefill batch_size")?;
                scheduled.sum_prefill_tokens =
                    checked_u32(prefill.totals.new_tokens, "sum_prefill_tokens")?;
                scheduled.sum_prefill_kv_tokens =
                    checked_u32(prefill.totals.prefix_tokens, "sum_prefill_kv_tokens")?;
                any_work = true;
            }
            if let Some(decode) = &rank.decode
                && decode.batch_size > 0
            {
                let verify_batch = decode.batch_size.saturating_mul(decode.verify_width.max(1));
                let past_kv = total_past_kv_tokens(
                    decode.batch_size,
                    decode.active_kv_tokens,
                    decode.kv_bound_tokens,
                );
                scheduled.num_decode_requests =
                    checked_u32(verify_batch, "decode verification batch")?;
                scheduled.sum_decode_kv_tokens = checked_u32(past_kv, "sum_decode_kv_tokens")?;
                any_work = true;
            }
            metrics_by_rank.push(ForwardPassMetrics {
                scheduled_requests: scheduled,
                ..Default::default()
            });
        }
        if !any_work {
            return Ok(Some(IterationMs::new(0.0)));
        }
        Ok(Some(IterationMs::new(self.estimate(&metrics_by_rank)?)))
    }

    fn predict_prefill_ms(
        &self,
        batch_size: usize,
        mean_isl: usize,
        mean_prefix: usize,
    ) -> Result<f64> {
        if batch_size == 0 {
            return Ok(0.0);
        }
        let new_tokens = batch_size.saturating_mul(mean_isl.saturating_sub(mean_prefix));
        let prefix_tokens = batch_size.saturating_mul(mean_prefix);
        self.predict_prefill_totals_ms(batch_size, new_tokens, prefix_tokens)
    }

    fn predict_prefill_totals_ms(
        &self,
        batch_size: usize,
        new_tokens: usize,
        prefix_tokens: usize,
    ) -> Result<f64> {
        if batch_size == 0 || new_tokens == 0 {
            return Ok(0.0);
        }
        let metrics = ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_prefill_requests: checked_u32(batch_size, "prefill batch_size")?,
                sum_prefill_tokens: checked_u32(new_tokens, "sum_prefill_tokens")?,
                sum_prefill_kv_tokens: checked_u32(prefix_tokens, "sum_prefill_kv_tokens")?,
                ..Default::default()
            },
            ..Default::default()
        };
        self.estimate(&[metrics])
    }

    fn predict_decode_ms(
        &self,
        batch_size: usize,
        active_kv_tokens: usize,
        _mean_context_length: usize,
        total_kv_tokens: usize,
    ) -> Result<f64> {
        if batch_size == 0 {
            return Ok(0.0);
        }
        let past_kv = total_past_kv_tokens(batch_size, active_kv_tokens, total_kv_tokens);
        let metrics = ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_decode_requests: checked_u32(batch_size, "decode batch_size")?,
                sum_decode_kv_tokens: checked_u32(past_kv, "sum_decode_kv_tokens")?,
                ..Default::default()
            },
            ..Default::default()
        };
        self.estimate(&[metrics])
    }

    fn predict_mixed_pass_ms(
        &self,
        prefill: PrefillTotals,
        batch_size: usize,
        active_kv_tokens: usize,
        _mean_context_length: usize,
        total_kv_tokens: usize,
    ) -> Result<Option<MixedPassMs>> {
        if prefill.batch_size == 0 || prefill.new_tokens == 0 || batch_size == 0 {
            return Ok(None);
        }
        let past_kv = total_past_kv_tokens(batch_size, active_kv_tokens, total_kv_tokens);
        let mixed = ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_prefill_requests: checked_u32(prefill.batch_size, "prefill batch_size")?,
                sum_prefill_tokens: checked_u32(prefill.new_tokens, "sum_prefill_tokens")?,
                sum_prefill_kv_tokens: checked_u32(prefill.prefix_tokens, "sum_prefill_kv_tokens")?,
                num_decode_requests: checked_u32(batch_size, "decode batch_size")?,
                sum_decode_kv_tokens: checked_u32(past_kv, "sum_decode_kv_tokens")?,
                ..Default::default()
            },
            ..Default::default()
        };
        let total_ms = self.estimate(&[mixed])?;
        let prefill_ms = self
            .predict_prefill_totals_ms(
                prefill.batch_size,
                prefill.new_tokens,
                prefill.prefix_tokens,
            )?
            .min(total_ms);
        let decode_ms = (total_ms - prefill_ms).max(0.0);
        Ok(Some(MixedPassMs {
            prefill_ms,
            decode_ms,
        }))
    }
}

#[cfg(feature = "python")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FpmCacheKey {
    model: String,
    system: String,
    backend: &'static str,
    worker_type: &'static str,
    tp: u32,
    dp: u32,
    precision: Option<String>,
    block_size: usize,
    database_mode: &'static str,
}

#[cfg(feature = "python")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct KvCacheKey {
    model: String,
    system: String,
    backend: &'static str,
    worker_type: &'static str,
    tp: u32,
    dp: u32,
    precision: Option<String>,
    block_size: usize,
    max_sequences: usize,
    max_batched_tokens: usize,
    mem_util_bits: u64,
}

/// Process-local cache of compiled FPM timing models and KV cache budgets for
/// one [`crate::fleet::FleetReplayer`] run.
#[derive(Default)]
pub(crate) struct FleetFpmCache {
    #[cfg(feature = "python")]
    models: Mutex<HashMap<FpmCacheKey, (Arc<ForwardPassPerfModel>, Arc<FpmMemo>)>>,
    #[cfg(feature = "python")]
    kv_blocks: Mutex<HashMap<KvCacheKey, usize>>,
}

impl FleetFpmCache {
    pub(crate) fn resolve_pool(
        &self,
        model: &str,
        engine: &PoolEngineConfig,
    ) -> Result<ResolvedPoolPerf> {
        let Some(mode_str) = engine.perf_model.as_deref() else {
            return Ok(ResolvedPoolPerf {
                engine: engine.clone(),
                factory: ReplayEngineFactory::default(),
            });
        };
        let Some(db_mode) = parse_database_mode(mode_str)? else {
            return Ok(ResolvedPoolPerf {
                engine: engine.clone(),
                factory: ReplayEngineFactory::default(),
            });
        };

        #[cfg(not(feature = "python"))]
        {
            let _ = (model, db_mode);
            bail!(
                "engine.perf_model={mode_str:?} requires building aisim-core with the `embed-python` feature"
            );
        }

        #[cfg(feature = "python")]
        {
            let mut resolved = engine.clone();
            resolved.use_hardware_speedup_scaling = false;

            let factory = match resolved.mode {
                EngineMode::Aggregated => {
                    let role = ForwardPassWorkerType::Aggregated;
                    if resolved.kv_cache.num_gpu_blocks.is_none() {
                        let blocks = self.get_or_estimate_kv(model, &resolved, role)?;
                        resolved.kv_cache.num_gpu_blocks = Some(blocks);
                    }
                    let timing = self.get_or_build_timing(model, &resolved, role, db_mode)?;
                    ReplayEngineFactory::with_timing_model(timing)
                }
                EngineMode::Disaggregated => {
                    if resolved.kv_cache.num_gpu_blocks.is_none() {
                        let blocks = self.get_or_estimate_kv(
                            model,
                            &resolved,
                            ForwardPassWorkerType::Decode,
                        )?;
                        resolved.kv_cache.num_gpu_blocks = Some(blocks);
                    }
                    let prefill = self.get_or_build_timing(
                        model,
                        &resolved,
                        ForwardPassWorkerType::Prefill,
                        db_mode,
                    )?;
                    let decode = self.get_or_build_timing(
                        model,
                        &resolved,
                        ForwardPassWorkerType::Decode,
                        db_mode,
                    )?;
                    ReplayEngineFactory::with_optional_role_timing_models(
                        Some(prefill),
                        Some(decode),
                    )
                }
            };

            Ok(ResolvedPoolPerf {
                engine: resolved,
                factory,
            })
        }
    }

    #[cfg(feature = "python")]
    fn get_or_build_timing(
        &self,
        model: &str,
        engine: &PoolEngineConfig,
        worker_type: ForwardPassWorkerType,
        db_mode: DatabaseMode,
    ) -> Result<Arc<dyn TimingModel>> {
        let p = engine.parallelism.clone().unwrap_or_default();
        let tp = p.tensor.max(1);
        let dp = p.attention_data.max(1);
        let system = map_hardware_to_aisim_system(&engine.hardware);
        let precision = infer_precision(engine.precision.as_deref(), model).map(str::to_owned);
        let key = FpmCacheKey {
            model: model.to_owned(),
            system: system.clone(),
            backend: backend_tag(engine.backend),
            worker_type: worker_type_tag(worker_type),
            tp,
            dp,
            precision: precision.clone(),
            block_size: engine.kv_cache.block_size.max(1),
            database_mode: db_mode_tag(db_mode),
        };

        if let Some((fpm, memo)) = self.models.lock().unwrap().get(&key) {
            return Ok(Arc::new(FleetFpmTimingModel {
                model: Arc::clone(fpm),
                memo: Arc::clone(memo),
            }));
        }

        let mut cfg = ForwardPassPerfModelConfig::new(
            model,
            &system,
            map_backend_kind(engine.backend),
            worker_type,
        );
        cfg.tp = tp;
        cfg.pp = 1;
        cfg.attention_dp = dp;
        cfg.moe_tp_size = Some(tp.saturating_mul(dp));
        cfg.moe_ep_size = Some(1);
        cfg.kv_block_size = u32::try_from(engine.kv_cache.block_size.max(1)).ok();
        let (gemm, moe, kv) = map_quant_modes(precision.as_deref());
        cfg.gemm_quant_mode = gemm;
        cfg.moe_quant_mode = moe;
        cfg.kvcache_quant_mode = kv;
        cfg.database_mode = db_mode;

        let fpm = build_ready_fpm(cfg, db_mode)?;
        let fpm = Arc::new(fpm);
        let memo = Arc::new(FpmMemo::default());
        self.models
            .lock()
            .unwrap()
            .insert(key, (Arc::clone(&fpm), Arc::clone(&memo)));
        Ok(Arc::new(FleetFpmTimingModel { model: fpm, memo }))
    }

    #[cfg(feature = "python")]
    fn get_or_estimate_kv(
        &self,
        model: &str,
        engine: &PoolEngineConfig,
        worker_type: ForwardPassWorkerType,
    ) -> Result<usize> {
        let p = engine.parallelism.clone().unwrap_or_default();
        let tp = p.tensor.max(1);
        let dp = p.attention_data.max(1);
        let system = map_hardware_to_aisim_system(&engine.hardware);
        let precision = infer_precision(engine.precision.as_deref(), model).map(str::to_owned);
        let block_size = engine.kv_cache.block_size.max(1);
        let mem_util = engine
            .gpu_memory_utilization
            .unwrap_or(0.90)
            .clamp(0.10, 0.99);
        let key = KvCacheKey {
            model: model.to_owned(),
            system: system.clone(),
            backend: backend_tag(engine.backend),
            worker_type: worker_type_tag(worker_type),
            tp,
            dp,
            precision: precision.clone(),
            block_size,
            max_sequences: engine.max_sequences.max(1),
            max_batched_tokens: engine.max_batched_tokens.max(1),
            mem_util_bits: mem_util.to_bits(),
        };

        if let Some(&blocks) = self.kv_blocks.lock().unwrap().get(&key) {
            return Ok(blocks);
        }

        let backend_kind = map_backend_kind(engine.backend);
        let kv_cache_memory_fraction = match backend_kind {
            BackendKind::Trtllm => KvCacheMemoryFraction::OfFree(mem_util),
            BackendKind::Vllm | BackendKind::Sglang => KvCacheMemoryFraction::OfTotal(mem_util),
        };
        let mut extra = std::collections::BTreeMap::new();
        extra.insert(
            "worker_type".to_owned(),
            worker_type_tag(worker_type).to_owned(),
        );
        let req = KvCacheEstimateRequest {
            engine: AicEngineConfig {
                schema_version: ENGINE_CONFIG_SCHEMA_VERSION,
                model_name: model.to_owned(),
                system_name: system.clone(),
                systems_path: None,
                backend: backend_kind,
                backend_version: None,
                forward_model: None,
                fpm_parquet_path: None,
                decoder_replay: false,
                moe_kernel_source: None,
                kv_block_size: u32::try_from(block_size).ok(),
                parallel: ParallelMapping {
                    tp_size: tp,
                    pp_size: 1,
                    attention_dp_size: Some(dp),
                    moe_tp_size: Some(tp.saturating_mul(dp)),
                    moe_ep_size: Some(1),
                    cp_size: Some(1),
                    dcp_size: Some(1),
                },
                quantization: map_quant_dtypes(precision.as_deref()),
                speculative: None,
                enable_shared_layer: None,
                strict_provenance: false,
                tolerate_dirless_version: false,
                database_mode: DatabaseMode::default(),
                transfer_policy: None,
                extra,
            },
            max_num_tokens: checked_u32(engine.max_batched_tokens.max(1), "max_batched_tokens")?,
            max_batch_size: checked_u32(engine.max_sequences.max(1), "max_sequences")?,
            kv_cache_memory_fraction,
            gpu_memory_capacity_bytes_override: None,
            cuda_graph_reserved_bytes: 0,
            tolerance_fraction: None,
            options: KvCacheEstimateOptions {
                allow_naive_fallback: true,
                allow_hf_config_download: true,
                naive_kv_reservation: 0.80,
            },
        };

        let est = estimate_kv_cache(req).with_context(|| {
            format!("aisim_core::estimate_kv_cache failed for model {model:?} on {system:?}")
        })?;
        let effective_tokens = est
            .tolerance_adjusted
            .map_or(est.total_kv_size_tokens, |adj| adj.total_kv_size_tokens);
        let blocks = ((effective_tokens / block_size as u64).clamp(16, 1_048_576)) as usize;
        eprintln!(
            "[fleet-sim] FPM KV estimate: model={model} system={system} role={} -> {} blocks ({} tokens @ block_size={block_size})",
            worker_type_tag(worker_type),
            blocks,
            effective_tokens,
        );
        self.kv_blocks.lock().unwrap().insert(key, blocks);
        Ok(blocks)
    }
}

#[cfg(feature = "python")]
fn build_ready_fpm(
    cfg: ForwardPassPerfModelConfig,
    requested: DatabaseMode,
) -> Result<ForwardPassPerfModel> {
    let try_build = |c: ForwardPassPerfModelConfig| -> Result<ForwardPassPerfModel> {
        let model_name = c.model.clone();
        let system_name = c.system.clone();
        let db_mode = c.database_mode;
        let model = ForwardPassPerfModel::best_available(c)
            .map_err(|e| anyhow::anyhow!("ForwardPassPerfModel::best_available failed: {e}"))?;
        let diag = model.diagnostics();
        if diag.readiness != ForwardPassPerfReadiness::Ready {
            bail!(
                "AISim ForwardPassPerfModel not ready (readiness={:?}, warning={:?})",
                diag.readiness,
                diag.last_warning
            );
        }
        eprintln!(
            "[fleet-sim] FPM ready: model={model_name} system={system_name} mode={db_mode:?} source={:?}",
            diag.source,
        );
        Ok(model)
    };

    match try_build(cfg.clone()) {
        Ok(m) => Ok(m),
        Err(hybrid_err) if requested == DatabaseMode::Hybrid => {
            tracing::warn!(
                model = %cfg.model,
                system = %cfg.system,
                error = %hybrid_err,
                "AISim Hybrid FPM unavailable; falling back to DatabaseMode::Sol"
            );
            let mut sol_cfg = cfg;
            sol_cfg.database_mode = DatabaseMode::Sol;
            try_build(sol_cfg)
        }
        Err(err) => Err(err),
    }
}

#[cfg(feature = "python")]
fn backend_tag(backend: EngineBackend) -> &'static str {
    match backend {
        EngineBackend::Vllm => "vllm",
        EngineBackend::Sglang => "sglang",
        EngineBackend::Trtllm => "trtllm",
    }
}

#[cfg(feature = "python")]
fn worker_type_tag(worker_type: ForwardPassWorkerType) -> &'static str {
    match worker_type {
        ForwardPassWorkerType::Prefill => "prefill",
        ForwardPassWorkerType::Decode => "decode",
        ForwardPassWorkerType::Aggregated => "aggregated",
    }
}

#[cfg(feature = "python")]
fn db_mode_tag(mode: DatabaseMode) -> &'static str {
    match mode {
        DatabaseMode::Silicon => "silicon",
        DatabaseMode::Hybrid => "hybrid",
        DatabaseMode::Empirical => "empirical",
        DatabaseMode::Sol => "sol",
        DatabaseMode::SolFull => "sol_full",
    }
}
