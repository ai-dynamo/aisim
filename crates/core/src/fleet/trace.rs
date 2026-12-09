// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real trace loaders for open-loop fleet playback.
//!
//! Supports:
//! - **Parquet** traces (canonical trace columns: `timestamp_ms`,
//!   `request_id`, `model`, `org_id`, `app_id`, `region`, `sla_tier`,
//!   `input_tokens`, `output_tokens`, `max_tokens`, `stream`, `has_session`,
//!   `session_id`, `prefix_reuse`, `prefix_hash`, `request_params_json`).
//! - **JSONL** traces (canonical traffic records, flat JSON request rows, or
//!   Mooncake-style `timestamp` + `input_length` + `output_length` + `hash_ids`).

use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use arrow_array::{
    Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, LargeListArray,
    LargeStringArray, ListArray, RecordBatch, StringArray, UInt32Array, UInt64Array,
};
use parquet::arrow::arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder};
use serde::Serialize;
use serde_json::Value;

use crate::fleet::config::{TraceFormat, TraceRequestConfig, TraceSourceConfig};

const STREAM_BATCH_SIZE: usize = 8_192;

/// Metadata summarizing the trace playback inputs used for a simulation run.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TracePlaybackSummary {
    pub source_path: Option<String>,
    pub format: Option<String>,
    pub loaded_requests: usize,
    pub original_start_ms: Option<f64>,
    pub original_end_ms: Option<f64>,
    pub effective_start_ms: Option<f64>,
    pub effective_end_ms: Option<f64>,
    pub time_scale: f64,
    pub models: BTreeMap<String, usize>,
    pub sla_tiers: BTreeMap<String, usize>,
    pub regions: BTreeMap<String, usize>,
}

/// Load open-loop requests from an external Parquet or JSONL trace file.
pub fn load_trace_requests(
    cfg: &TraceSourceConfig,
    fallback_region: &str,
    fallback_model: &str,
    default_prefix_block_tokens: usize,
) -> Result<(Vec<TraceRequestConfig>, TracePlaybackSummary)> {
    let path = Path::new(&cfg.path);
    let format = resolve_format(cfg.format, path);
    let prefix_block_tokens = cfg
        .prefix_block_tokens
        .unwrap_or(default_prefix_block_tokens)
        .max(1);
    let default_region = cfg.default_region.as_deref().unwrap_or(fallback_region);
    let default_model = cfg.default_model.as_deref().unwrap_or(fallback_model);

    let mut requests = match format {
        TraceFormat::Parquet => load_parquet(
            path,
            cfg,
            default_region,
            default_model,
            prefix_block_tokens,
        )?,
        TraceFormat::Jsonl | TraceFormat::Auto => load_jsonl(
            path,
            cfg,
            default_region,
            default_model,
            prefix_block_tokens,
        )?,
    };

    // Sort deterministically by original arrival timestamp, then request_id.
    requests.sort_by(|a, b| {
        a.arrival_ms
            .total_cmp(&b.arrival_ms)
            .then_with(|| a.request_id.cmp(&b.request_id))
    });

    if let Some(limit) = cfg.max_requests {
        requests.truncate(limit);
    }

    let original_start_ms = requests.first().map(|r| r.arrival_ms);
    let original_end_ms = requests.last().map(|r| r.arrival_ms);

    let scale = if cfg.time_scale.is_finite() && cfg.time_scale > 0.0 {
        cfg.time_scale
    } else {
        bail!("trace.time_scale must be positive, got {}", cfg.time_scale);
    };

    let base_ms = if cfg.normalize_timestamps {
        original_start_ms.unwrap_or(0.0)
    } else {
        0.0
    };

    for req in &mut requests {
        req.arrival_ms = ((req.arrival_ms - base_ms) / scale) + cfg.start_offset_ms;
    }

    let mut summary = TracePlaybackSummary {
        source_path: Some(cfg.path.clone()),
        format: Some(match format {
            TraceFormat::Parquet => "parquet".into(),
            TraceFormat::Jsonl | TraceFormat::Auto => "jsonl".into(),
        }),
        loaded_requests: requests.len(),
        original_start_ms,
        original_end_ms,
        effective_start_ms: requests.first().map(|r| r.arrival_ms),
        effective_end_ms: requests.last().map(|r| r.arrival_ms),
        time_scale: scale,
        ..TracePlaybackSummary::default()
    };

    for req in &requests {
        *summary.models.entry(req.model.clone()).or_insert(0) += 1;
        *summary
            .regions
            .entry(req.client_region.clone())
            .or_insert(0) += 1;
        if let Some(tier) = &req.sla_tier {
            *summary.sla_tiers.entry(tier.clone()).or_insert(0) += 1;
        }
    }

    Ok((requests, summary))
}

/// Streaming reader for presorted Parquet trace files (single file or directory
/// of sorted Parquet files). Keeps memory O(batch_size) even on 24h+ traces.
pub struct ParquetTraceStream {
    files: Vec<PathBuf>,
    file_idx: usize,
    reader: Option<ParquetRecordBatchReader>,
    buffer: VecDeque<TraceRequestConfig>,
    cfg: TraceSourceConfig,
    default_region: String,
    default_model: String,
    prefix_block_tokens: usize,
    scale: f64,
    base_ms: Option<f64>,
    last_raw_ms: Option<f64>,
    emitted: usize,
    seq: usize,
    exhausted: bool,
    summary: TracePlaybackSummary,
}

impl ParquetTraceStream {
    pub fn open(
        cfg: &TraceSourceConfig,
        fallback_region: &str,
        fallback_model: &str,
        default_prefix_block_tokens: usize,
    ) -> Result<Self> {
        let scale = if cfg.time_scale.is_finite() && cfg.time_scale > 0.0 {
            cfg.time_scale
        } else {
            bail!("trace.time_scale must be positive, got {}", cfg.time_scale);
        };
        let path = Path::new(&cfg.path);
        let files = collect_parquet_files(path)?;
        let prefix_block_tokens = cfg
            .prefix_block_tokens
            .unwrap_or(default_prefix_block_tokens)
            .max(1);
        let summary = TracePlaybackSummary {
            source_path: Some(cfg.path.clone()),
            format: Some("parquet".into()),
            time_scale: scale,
            ..TracePlaybackSummary::default()
        };
        Ok(Self {
            files,
            file_idx: 0,
            reader: None,
            buffer: VecDeque::new(),
            cfg: cfg.clone(),
            default_region: cfg
                .default_region
                .clone()
                .unwrap_or_else(|| fallback_region.to_owned()),
            default_model: cfg
                .default_model
                .clone()
                .unwrap_or_else(|| fallback_model.to_owned()),
            prefix_block_tokens,
            scale,
            base_ms: None,
            last_raw_ms: None,
            emitted: 0,
            seq: 0,
            exhausted: false,
            summary,
        })
    }

    pub fn peek(&mut self) -> Result<Option<&TraceRequestConfig>> {
        self.refill_if_needed()?;
        Ok(self.buffer.front())
    }

    pub fn pop(&mut self) -> Result<Option<TraceRequestConfig>> {
        self.refill_if_needed()?;
        Ok(self.buffer.pop_front())
    }

    pub fn summary(&self) -> &TracePlaybackSummary {
        &self.summary
    }

    fn refill_if_needed(&mut self) -> Result<()> {
        while self.buffer.is_empty() && !self.exhausted {
            if self.cfg.max_requests.is_some_and(|cap| self.emitted >= cap) {
                self.exhausted = true;
                return Ok(());
            }
            if self.reader.is_none() {
                if self.file_idx >= self.files.len() {
                    self.exhausted = true;
                    return Ok(());
                }
                let path = &self.files[self.file_idx];
                self.file_idx += 1;
                let file = File::open(path)
                    .with_context(|| format!("open parquet trace {}", path.display()))?;
                let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                    .with_context(|| format!("read parquet schema {}", path.display()))?
                    .with_batch_size(STREAM_BATCH_SIZE);
                self.reader = Some(builder.build().context("build parquet batch reader")?);
            }
            let next_batch = self.reader.as_mut().unwrap().next();
            match next_batch {
                Some(Ok(batch)) => {
                    self.decode_batch(&batch)?;
                }
                Some(Err(err)) => {
                    return Err(err).context("read parquet record batch");
                }
                None => {
                    self.reader = None;
                }
            }
        }
        Ok(())
    }

    fn decode_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        let n = batch.num_rows();
        for row in 0..n {
            if self.cfg.max_requests.is_some_and(|cap| self.emitted >= cap) {
                self.exhausted = true;
                break;
            }
            self.seq += 1;
            let mut req = decode_parquet_row(
                batch,
                row,
                self.seq,
                &self.cfg,
                &self.default_region,
                &self.default_model,
                self.prefix_block_tokens,
            );
            let raw_ms = req.arrival_ms;
            if let Some(prev) = self.last_raw_ms
                && raw_ms + 1e-6 < prev
            {
                bail!(
                    "presorted parquet trace is out of order at row {}: {} < {} \
                     (sort by timestamp_ms or set trace.presorted=false)",
                    self.seq,
                    raw_ms,
                    prev
                );
            }
            let monotonic_raw = self.last_raw_ms.map_or(raw_ms, |prev| raw_ms.max(prev));
            self.last_raw_ms = Some(monotonic_raw);
            let base = *self.base_ms.get_or_insert_with(|| {
                if self.cfg.normalize_timestamps {
                    monotonic_raw
                } else {
                    0.0
                }
            });
            req.arrival_ms = ((monotonic_raw - base) / self.scale) + self.cfg.start_offset_ms;

            self.summary.loaded_requests += 1;
            if self.summary.original_start_ms.is_none() {
                self.summary.original_start_ms = Some(monotonic_raw);
                self.summary.effective_start_ms = Some(req.arrival_ms);
            }
            self.summary.original_end_ms = Some(monotonic_raw);
            self.summary.effective_end_ms = Some(req.arrival_ms);
            *self.summary.models.entry(req.model.clone()).or_insert(0) += 1;
            *self
                .summary
                .regions
                .entry(req.client_region.clone())
                .or_insert(0) += 1;
            if let Some(tier) = &req.sla_tier {
                *self.summary.sla_tiers.entry(tier.clone()).or_insert(0) += 1;
            }

            self.emitted += 1;
            self.buffer.push_back(req);
        }
        Ok(())
    }
}

pub(crate) fn is_parquet_source(cfg: &TraceSourceConfig) -> bool {
    resolve_format(cfg.format, Path::new(&cfg.path)) == TraceFormat::Parquet
}

fn resolve_format(requested: TraceFormat, path: &Path) -> TraceFormat {
    if requested != TraceFormat::Auto {
        return requested;
    }
    if path.is_dir() {
        return TraceFormat::Parquet;
    }
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("parquet") | Some("pq") => TraceFormat::Parquet,
        _ => TraceFormat::Jsonl,
    }
}

fn collect_parquet_files(path: &Path) -> Result<Vec<PathBuf>> {
    if !path.is_dir() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut files = Vec::new();
    collect_parquet_files_recursive(path, &mut files)?;
    files.sort();
    if files.is_empty() {
        bail!("no .parquet files found under directory {}", path.display());
    }
    Ok(files)
}

fn collect_parquet_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("read trace directory {}", dir.display()))?
        .filter_map(|res| res.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for entry in entries {
        if entry.is_dir() {
            collect_parquet_files_recursive(&entry, out)?;
        } else if entry
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("parquet") || ext.eq_ignore_ascii_case("pq")
            })
        {
            out.push(entry);
        }
    }
    Ok(())
}

fn decode_parquet_row(
    batch: &RecordBatch,
    row: usize,
    seq: usize,
    cfg: &TraceSourceConfig,
    default_region: &str,
    default_model: &str,
    default_prefix_block_tokens: usize,
) -> TraceRequestConfig {
    let arrival_ms = get_f64(
        batch,
        &[
            "timestamp_ms",
            "request_received_ms",
            "arrival_ms",
            "timestamp",
        ],
        row,
    )
    .unwrap_or(0.0);
    let input_tokens = get_usize(batch, &["input_tokens", "input_length", "isl"], row).unwrap_or(1);
    let output_tokens =
        get_usize(batch, &["output_tokens", "output_length", "osl"], row).unwrap_or(1);

    let raw_model = get_str(batch, &["model"], row);
    let model = cfg
        .override_model
        .clone()
        .or(raw_model)
        .unwrap_or_else(|| default_model.to_owned());

    let raw_region = get_str(
        batch,
        &["client_region", "region", "nvcf_invocation_region"],
        row,
    );
    let client_region = cfg
        .override_region
        .clone()
        .or(raw_region)
        .unwrap_or_else(|| default_region.to_owned());

    let request_id =
        get_str(batch, &["request_id", "id"], row).unwrap_or_else(|| format!("req-{seq}"));
    let tenant_id = get_str(batch, &["org_id", "tenant_id", "nca_id"], row)
        .unwrap_or_else(|| "default".to_owned());
    let app_id = get_str(batch, &["app_id"], row);
    let sla_tier = get_str(batch, &["sla_tier"], row);
    let max_tokens = get_u64(batch, &["max_tokens"], row);
    let stream = get_bool(batch, &["stream"], row).unwrap_or(true);
    let session_id = get_str(batch, &["session_id"], row).filter(|s| !s.is_empty());
    let has_session =
        get_bool(batch, &["has_session"], row).unwrap_or_else(|| session_id.is_some());
    let prefix_reuse = get_f64(batch, &["prefix_reuse"], row);

    let prefix_hashes = get_u64_list(
        batch,
        &["input_sequence_hashes", "prefix_hashes", "hash_ids"],
        row,
    );
    let trace_block_size = get_usize(batch, &["trace_block_size", "prefix_block_tokens"], row)
        .filter(|&v| v > 0)
        .or_else(|| {
            (!prefix_hashes.is_empty()).then_some(
                cfg.prefix_block_tokens
                    .unwrap_or(default_prefix_block_tokens),
            )
        });

    let request_params = get_str(batch, &["request_params_json"], row)
        .and_then(|raw| parse_request_params(&raw))
        .unwrap_or_default();

    TraceRequestConfig {
        request_id,
        arrival_ms,
        model,
        input_tokens: input_tokens.max(1),
        output_tokens: output_tokens.max(1),
        client_region,
        stream_id: app_id
            .clone()
            .unwrap_or_else(|| cfg.default_stream_id.clone()),
        tenant_id,
        credential_id: None,
        app_id,
        sla_tier,
        max_tokens,
        stream,
        has_session,
        session_id,
        prefix_reuse,
        prefix_hashes,
        trace_block_size,
        request_params,
    }
}

fn load_parquet(
    path: &Path,
    cfg: &TraceSourceConfig,
    default_region: &str,
    default_model: &str,
    prefix_block_tokens: usize,
) -> Result<Vec<TraceRequestConfig>> {
    let files = collect_parquet_files(path)?;
    let mut requests = Vec::new();
    let mut seq = 0usize;
    for file_path in files {
        let file = File::open(&file_path)
            .with_context(|| format!("open parquet trace {}", file_path.display()))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .with_context(|| format!("read parquet schema {}", file_path.display()))?;
        let reader = builder.build().context("build parquet batch reader")?;

        for batch_res in reader {
            let batch = batch_res.context("read parquet record batch")?;
            let n = batch.num_rows();
            for row in 0..n {
                seq += 1;
                requests.push(decode_parquet_row(
                    &batch,
                    row,
                    seq,
                    cfg,
                    default_region,
                    default_model,
                    prefix_block_tokens,
                ));
            }
        }
    }

    Ok(requests)
}

fn load_jsonl(
    path: &Path,
    cfg: &TraceSourceConfig,
    default_region: &str,
    default_model: &str,
    prefix_block_tokens: usize,
) -> Result<Vec<TraceRequestConfig>> {
    let file = File::open(path).with_context(|| format!("open jsonl trace {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut requests = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line =
            line_res.with_context(|| format!("read line {} of {}", idx + 1, path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parse jsonl line {} of {}", idx + 1, path.display()))?;
        let req = parse_json_row(
            &val,
            idx + 1,
            cfg,
            default_region,
            default_model,
            prefix_block_tokens,
        )?;
        requests.push(req);
    }

    Ok(requests)
}

fn parse_json_row(
    val: &Value,
    seq: usize,
    cfg: &TraceSourceConfig,
    default_region: &str,
    default_model: &str,
    prefix_block_tokens: usize,
) -> Result<TraceRequestConfig> {
    let arrival = val.get("arrival");
    let ground_truth = val.get("ground_truth");
    let req_obj = val.get("request");
    let replay_obj = req_obj.and_then(|r| r.get("replay"));

    let arrival_ms = val
        .get("timestamp_ms")
        .or_else(|| val.get("request_received_ms"))
        .or_else(|| req_obj.and_then(|r| r.get("request_received_ms")))
        .or_else(|| val.get("arrival_ms"))
        .or_else(|| val.get("timestamp"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);

    let input_tokens = arrival
        .and_then(|a| a.get("input_tokens"))
        .or_else(|| replay_obj.and_then(|r| r.get("input_length")))
        .or_else(|| val.get("input_tokens"))
        .or_else(|| val.get("input_length"))
        .or_else(|| val.get("isl"))
        .and_then(Value::as_u64)
        .unwrap_or(1) as usize;

    let output_tokens = ground_truth
        .and_then(|g| g.get("output_tokens"))
        .or_else(|| req_obj.and_then(|r| r.get("output_tokens")))
        .or_else(|| val.get("output_tokens"))
        .or_else(|| val.get("output_length"))
        .or_else(|| val.get("osl"))
        .and_then(Value::as_u64)
        .unwrap_or(1) as usize;

    let raw_model = arrival
        .and_then(|a| a.get("model"))
        .or_else(|| req_obj.and_then(|r| r.get("model")))
        .or_else(|| val.get("model"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let model = cfg
        .override_model
        .clone()
        .or(raw_model)
        .unwrap_or_else(|| default_model.to_owned());

    let raw_region = arrival
        .and_then(|a| a.get("region"))
        .or_else(|| val.get("client_region"))
        .or_else(|| val.get("region"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let client_region = cfg
        .override_region
        .clone()
        .or(raw_region)
        .unwrap_or_else(|| default_region.to_owned());

    let request_id = val
        .get("request_id")
        .or_else(|| val.get("id"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("req-{seq}"));

    let tenant_id = arrival
        .and_then(|a| a.get("org_id"))
        .or_else(|| val.get("org_id"))
        .or_else(|| val.get("tenant_id"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| "default".to_owned());

    let app_id = arrival
        .and_then(|a| a.get("app_id"))
        .or_else(|| val.get("app_id"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    let sla_tier = arrival
        .and_then(|a| a.get("sla_tier"))
        .or_else(|| val.get("sla_tier"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    let max_tokens = arrival
        .and_then(|a| a.get("max_tokens"))
        .or_else(|| val.get("max_tokens"))
        .and_then(Value::as_u64);

    let stream = arrival
        .and_then(|a| a.get("stream"))
        .or_else(|| val.get("stream"))
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let session_id = val
        .get("session_id")
        .or_else(|| arrival.and_then(|a| a.get("session_id")))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let has_session = arrival
        .and_then(|a| a.get("has_session"))
        .or_else(|| val.get("has_session"))
        .and_then(Value::as_bool)
        .unwrap_or_else(|| session_id.is_some());

    let prefix_reuse = arrival
        .and_then(|a| a.get("prefix_reuse"))
        .or_else(|| val.get("prefix_reuse"))
        .and_then(Value::as_f64);

    let prefix_hashes = replay_obj
        .and_then(|r| r.get("input_sequence_hashes"))
        .or_else(|| val.get("input_sequence_hashes"))
        .or_else(|| val.get("prefix_hashes"))
        .or_else(|| val.get("hash_ids"))
        .map(parse_json_u64_list)
        .unwrap_or_default();

    let trace_block_size = replay_obj
        .and_then(|r| r.get("trace_block_size"))
        .or_else(|| val.get("trace_block_size"))
        .or_else(|| val.get("prefix_block_tokens"))
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .filter(|&v| v > 0)
        .or_else(|| {
            (!prefix_hashes.is_empty())
                .then_some(cfg.prefix_block_tokens.unwrap_or(prefix_block_tokens))
        });

    let request_params = arrival
        .and_then(|a| a.get("request_params"))
        .or_else(|| val.get("request_params"))
        .and_then(Value::as_object)
        .map(|obj| {
            obj.iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect::<BTreeMap<_, _>>()
        })
        .or_else(|| {
            val.get("request_params_json")
                .and_then(Value::as_str)
                .and_then(parse_request_params)
        })
        .unwrap_or_default();

    Ok(TraceRequestConfig {
        request_id,
        arrival_ms,
        model,
        input_tokens: input_tokens.max(1),
        output_tokens: output_tokens.max(1),
        client_region,
        stream_id: app_id
            .clone()
            .unwrap_or_else(|| cfg.default_stream_id.clone()),
        tenant_id,
        credential_id: val
            .get("credential_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        app_id,
        sla_tier,
        max_tokens,
        stream,
        has_session,
        session_id,
        prefix_reuse,
        prefix_hashes,
        trace_block_size,
        request_params,
    })
}

fn parse_request_params(raw: &str) -> Option<BTreeMap<String, Value>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "{}" {
        return None;
    }
    serde_json::from_str::<BTreeMap<String, Value>>(trimmed).ok()
}

fn parse_u64_list_str(raw: &str) -> Vec<u64> {
    let bytes = raw.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let mut val: u64 = 0;
            let mut overflow = false;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                let d = u64::from(bytes[i] - b'0');
                match val.checked_mul(10).and_then(|v| v.checked_add(d)) {
                    Some(v) => val = v,
                    None => overflow = true,
                }
                i += 1;
            }
            if !overflow {
                out.push(val);
            }
        } else {
            i += 1;
        }
    }
    out
}

fn parse_json_u64_list(val: &Value) -> Vec<u64> {
    if let Some(arr) = val.as_array() {
        arr.iter()
            .filter_map(|v| {
                v.as_u64()
                    .or_else(|| v.as_i64().map(|n| n as u64))
                    .or_else(|| v.as_str().and_then(|s| s.parse::<u64>().ok()))
            })
            .collect()
    } else if let Some(s) = val.as_str() {
        parse_u64_list_str(s)
    } else {
        Vec::new()
    }
}

fn extract_u64_slice(values: &dyn Array) -> Vec<u64> {
    if let Some(a) = values.as_any().downcast_ref::<UInt64Array>() {
        return (0..a.len())
            .filter(|&i| !a.is_null(i))
            .map(|i| a.value(i))
            .collect();
    }
    if let Some(a) = values.as_any().downcast_ref::<Int64Array>() {
        return (0..a.len())
            .filter(|&i| !a.is_null(i))
            .map(|i| a.value(i) as u64)
            .collect();
    }
    if let Some(a) = values.as_any().downcast_ref::<UInt32Array>() {
        return (0..a.len())
            .filter(|&i| !a.is_null(i))
            .map(|i| u64::from(a.value(i)))
            .collect();
    }
    if let Some(a) = values.as_any().downcast_ref::<Int32Array>() {
        return (0..a.len())
            .filter(|&i| !a.is_null(i))
            .map(|i| a.value(i) as u64)
            .collect();
    }
    Vec::new()
}

fn get_u64_list(batch: &RecordBatch, names: &[&str], row: usize) -> Vec<u64> {
    let Some(col) = find_col(batch, names) else {
        return Vec::new();
    };
    if col.is_null(row) {
        return Vec::new();
    }
    if let Some(a) = col.as_any().downcast_ref::<ListArray>() {
        let values = a.value(row);
        return extract_u64_slice(values.as_ref());
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeListArray>() {
        let values = a.value(row);
        return extract_u64_slice(values.as_ref());
    }
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        return parse_u64_list_str(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        return parse_u64_list_str(a.value(row));
    }
    Vec::new()
}

fn find_col<'a>(batch: &'a RecordBatch, names: &[&str]) -> Option<&'a dyn Array> {
    let schema = batch.schema();
    for name in names {
        if let Ok(idx) = schema.index_of(name) {
            return Some(batch.column(idx).as_ref());
        }
    }
    None
}

fn get_f64(batch: &RecordBatch, names: &[&str], row: usize) -> Option<f64> {
    let col = find_col(batch, names)?;
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
        return Some(f64::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        return Some(a.value(row) as f64);
    }
    if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        return Some(f64::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
        return Some(a.value(row) as f64);
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
        return Some(f64::from(a.value(row)));
    }
    None
}

fn get_u64(batch: &RecordBatch, names: &[&str], row: usize) -> Option<u64> {
    let col = find_col(batch, names)?;
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        return u64::try_from(a.value(row)).ok();
    }
    if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        return u64::try_from(a.value(row)).ok();
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt64Array>() {
        return Some(a.value(row));
    }
    if let Some(a) = col.as_any().downcast_ref::<UInt32Array>() {
        return Some(u64::from(a.value(row)));
    }
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        let v = a.value(row);
        return (v.is_finite() && v >= 0.0).then_some(v.round() as u64);
    }
    None
}

fn get_usize(batch: &RecordBatch, names: &[&str], row: usize) -> Option<usize> {
    get_u64(batch, names, row).map(|v| v as usize)
}

fn get_bool(batch: &RecordBatch, names: &[&str], row: usize) -> Option<bool> {
    let col = find_col(batch, names)?;
    if col.is_null(row) {
        return None;
    }
    col.as_any()
        .downcast_ref::<BooleanArray>()
        .map(|a| a.value(row))
}

fn get_str(batch: &RecordBatch, names: &[&str], row: usize) -> Option<String> {
    let col = find_col(batch, names)?;
    if col.is_null(row) {
        return None;
    }
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        return Some(a.value(row).to_owned());
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        return Some(a.value(row).to_owned());
    }
    None
}
