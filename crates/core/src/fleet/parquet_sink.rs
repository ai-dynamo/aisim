// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming ZSTD Parquet output sink for large-scale (e.g. 24-hour / multi-million
//! request) fleet simulation runs.
//!
//! Writes bounded-memory columnar batches directly to disk as the simulation runs:
//! - `records.parquet`: per-request outcomes (with real-time KV reuse & worker ID).
//! - `telemetry_samples.parquet`: per-pool AISim telemetry snapshots with both
//!   typed numeric columns (for instant dashboard/SQL aggregation) and lossless
//!   `aisimulate.replay.telemetry.v1` `raw_json`.
//! - `lifecycle.parquet` (optional): fine-grained per-request lifecycle events.
//! - `summary.json`: run-level statistics, generations, timeline/agent events,
//!   and telemetry metadata.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use arrow_array::RecordBatch;
use arrow_array::builder::{
    BooleanBuilder, Float64Builder, StringBuilder, UInt16Builder, UInt64Builder,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use serde::Serialize;

use crate::fleet::output::{
    EventExecutionRecord, PoolGenerationRecord, RegionStats, RequestRecord,
};
use crate::fleet::telemetry::{
    CapturedPoolSample, FLEET_TELEMETRY_SCHEMA_VERSION, FleetLifecycleEvent, FleetTimelineEvent,
    PoolPressureRecord, PoolWorkerLifecycleRecord, REPLAY_TELEMETRY_CLOCK, TelemetryPhaseBoundary,
    TelemetryUnits,
};
use crate::fleet::trace::TracePlaybackSummary;
use crate::replay::{ReplaySchedulerMetricsSnapshot, ReplayTelemetrySampleKind};

pub const FLEET_PARQUET_SCHEMA_VERSION: &str = "aisimulate.fleet.parquet.v1";

const RECORD_BATCH_SIZE: usize = 32_768;
const SAMPLE_BATCH_SIZE: usize = 4_096;
const LIFECYCLE_BATCH_SIZE: usize = 32_768;

#[derive(Debug, Default, Clone, Serialize)]
pub struct ParquetStreamCounts {
    pub records: u64,
    pub telemetry_samples: u64,
    pub lifecycle_events: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParquetOutputFiles {
    pub records: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub telemetry_samples: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lifecycle: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PoolTelemetryMetadata {
    pub pool_id: String,
    pub virtual_pool_id: String,
    pub region: String,
    pub hardware: String,
    pub mode: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct FleetParquetTelemetrySummary {
    pub schema: &'static str,
    pub clock: &'static str,
    pub clock_origin_ms: f64,
    pub units: TelemetryUnits,
    pub completion_status: &'static str,
    pub sample_interval_ms: f64,
    pub phase_boundaries: Vec<TelemetryPhaseBoundary>,
    pub pool_metadata: BTreeMap<String, PoolTelemetryMetadata>,
    pub timeline_events: Vec<FleetTimelineEvent>,
    pub worker_transitions: Vec<PoolWorkerLifecycleRecord>,
    pub pressure_events: Vec<PoolPressureRecord>,
}

impl FleetParquetTelemetrySummary {
    pub fn new(sample_interval_ms: f64) -> Self {
        Self {
            schema: FLEET_TELEMETRY_SCHEMA_VERSION,
            clock: REPLAY_TELEMETRY_CLOCK,
            clock_origin_ms: 0.0,
            units: TelemetryUnits::default(),
            completion_status: "completed",
            sample_interval_ms,
            phase_boundaries: Vec::new(),
            pool_metadata: BTreeMap::new(),
            timeline_events: Vec::new(),
            worker_transitions: Vec::new(),
            pressure_events: Vec::new(),
        }
    }
}

/// Compact run summary written as `summary.json` alongside the streamed Parquet
/// files in a streaming fleet-sim output directory.
#[derive(Debug, Clone, Serialize)]
pub struct FleetParquetSummary {
    pub schema: &'static str,
    pub output_dir: String,
    pub files: ParquetOutputFiles,
    pub counts: ParquetStreamCounts,
    pub router_stats_by_region: BTreeMap<String, RegionStats>,
    pub events: Vec<EventExecutionRecord>,
    pub pool_peaks: BTreeMap<String, u64>,
    pub pool_generations: Vec<PoolGenerationRecord>,
    pub total_egress_gb: f64,
    pub estimated_egress_cost_usd: f64,
    pub simulated_wall_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trace_summary: Option<TracePlaybackSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<FleetParquetTelemetrySummary>,
}

fn zstd_props(row_group_size: usize) -> Result<WriterProperties> {
    let level = ZstdLevel::try_new(3).context("create zstd compression level")?;
    Ok(WriterProperties::builder()
        .set_compression(Compression::ZSTD(level))
        .set_max_row_group_row_count(Some(row_group_size))
        .build())
}

fn records_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("request_id", DataType::Utf8, true),
        Field::new("stream_id", DataType::Utf8, false),
        Field::new("tenant_id", DataType::Utf8, false),
        Field::new("app_id", DataType::Utf8, true),
        Field::new("client_region", DataType::Utf8, false),
        Field::new("model", DataType::Utf8, false),
        Field::new("session_id", DataType::Utf8, true),
        Field::new("sla_tier", DataType::Utf8, true),
        Field::new("ok", DataType::Boolean, false),
        Field::new("status_code", DataType::UInt16, true),
        Field::new("pool_id", DataType::Utf8, true),
        Field::new("virtual_pool_id", DataType::Utf8, true),
        Field::new("pool_region", DataType::Utf8, true),
        Field::new("matched_rule_id", DataType::Utf8, true),
        Field::new("spilled_over", DataType::Boolean, true),
        Field::new("sent_at_ms", DataType::Float64, false),
        Field::new("first_token_at_ms", DataType::Float64, true),
        Field::new("completed_at_ms", DataType::Float64, true),
        Field::new("ttft_ms", DataType::Float64, true),
        Field::new("itl_ms", DataType::Float64, true),
        Field::new("tpot_ms", DataType::Float64, true),
        Field::new("e2e_ms", DataType::Float64, true),
        Field::new("meets_sla", DataType::Boolean, true),
        Field::new("input_tokens", DataType::UInt64, false),
        Field::new("output_tokens", DataType::UInt64, false),
        Field::new("reused_input_tokens", DataType::UInt64, true),
        Field::new("worker_id", DataType::UInt64, true),
        Field::new("egress_bytes", DataType::UInt64, false),
        Field::new("error", DataType::Utf8, true),
    ]))
}

fn telemetry_samples_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("pool_id", DataType::Utf8, false),
        Field::new("virtual_pool_id", DataType::Utf8, false),
        Field::new("generation", DataType::UInt64, false),
        Field::new("phase", DataType::Utf8, false),
        Field::new("interval_start_ms", DataType::Float64, false),
        Field::new("sampled_at_ms", DataType::Float64, false),
        Field::new("sample_kind", DataType::Utf8, false),
        Field::new("interval_duration_ms", DataType::Float64, false),
        Field::new("running_requests", DataType::UInt64, true),
        Field::new("waiting_requests", DataType::UInt64, true),
        Field::new("pending_requests", DataType::UInt64, true),
        Field::new("kv_cache_percent", DataType::Float64, true),
        Field::new("active_blocks", DataType::UInt64, true),
        Field::new("total_blocks", DataType::UInt64, true),
        Field::new("cache_hit_tokens", DataType::UInt64, true),
        Field::new("cache_total_tokens", DataType::UInt64, true),
        Field::new("active_workers", DataType::UInt64, true),
        Field::new("starting_workers", DataType::UInt64, true),
        Field::new("draining_workers", DataType::UInt64, true),
        Field::new("completed_requests", DataType::UInt64, false),
        Field::new("avg_ttft_ms", DataType::Float64, true),
        Field::new("avg_itl_ms", DataType::Float64, true),
        Field::new("avg_isl", DataType::Float64, true),
        Field::new("avg_osl", DataType::Float64, true),
        Field::new("preemptions", DataType::UInt64, false),
        Field::new("raw_json", DataType::Utf8, false),
    ]))
}

fn lifecycle_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("ordinal", DataType::UInt64, false),
        Field::new("phase", DataType::Utf8, false),
        Field::new("at_ms", DataType::Float64, false),
        Field::new("event", DataType::Utf8, false),
        Field::new("request_uuid", DataType::Utf8, false),
        Field::new("request_id", DataType::Utf8, true),
        Field::new("session_id", DataType::Utf8, true),
        Field::new("pool_id", DataType::Utf8, true),
        Field::new("virtual_pool_id", DataType::Utf8, true),
        Field::new("generation", DataType::UInt64, true),
        Field::new("status", DataType::Utf8, true),
    ]))
}

struct RecordBatchBuffer {
    schema: Arc<Schema>,
    writer: ArrowWriter<File>,
    buffered: usize,
    total_written: u64,
    request_id: StringBuilder,
    stream_id: StringBuilder,
    tenant_id: StringBuilder,
    app_id: StringBuilder,
    client_region: StringBuilder,
    model: StringBuilder,
    session_id: StringBuilder,
    sla_tier: StringBuilder,
    ok: BooleanBuilder,
    status_code: UInt16Builder,
    pool_id: StringBuilder,
    virtual_pool_id: StringBuilder,
    pool_region: StringBuilder,
    matched_rule_id: StringBuilder,
    spilled_over: BooleanBuilder,
    sent_at_ms: Float64Builder,
    first_token_at_ms: Float64Builder,
    completed_at_ms: Float64Builder,
    ttft_ms: Float64Builder,
    itl_ms: Float64Builder,
    tpot_ms: Float64Builder,
    e2e_ms: Float64Builder,
    meets_sla: BooleanBuilder,
    input_tokens: UInt64Builder,
    output_tokens: UInt64Builder,
    reused_input_tokens: UInt64Builder,
    worker_id: UInt64Builder,
    egress_bytes: UInt64Builder,
    error: StringBuilder,
}

impl RecordBatchBuffer {
    fn new(path: &Path) -> Result<Self> {
        let schema = records_schema();
        let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(zstd_props(65_536)?))
            .with_context(|| format!("create parquet writer for {}", path.display()))?;
        Ok(Self {
            schema,
            writer,
            buffered: 0,
            total_written: 0,
            request_id: StringBuilder::new(),
            stream_id: StringBuilder::new(),
            tenant_id: StringBuilder::new(),
            app_id: StringBuilder::new(),
            client_region: StringBuilder::new(),
            model: StringBuilder::new(),
            session_id: StringBuilder::new(),
            sla_tier: StringBuilder::new(),
            ok: BooleanBuilder::new(),
            status_code: UInt16Builder::new(),
            pool_id: StringBuilder::new(),
            virtual_pool_id: StringBuilder::new(),
            pool_region: StringBuilder::new(),
            matched_rule_id: StringBuilder::new(),
            spilled_over: BooleanBuilder::new(),
            sent_at_ms: Float64Builder::new(),
            first_token_at_ms: Float64Builder::new(),
            completed_at_ms: Float64Builder::new(),
            ttft_ms: Float64Builder::new(),
            itl_ms: Float64Builder::new(),
            tpot_ms: Float64Builder::new(),
            e2e_ms: Float64Builder::new(),
            meets_sla: BooleanBuilder::new(),
            input_tokens: UInt64Builder::new(),
            output_tokens: UInt64Builder::new(),
            reused_input_tokens: UInt64Builder::new(),
            worker_id: UInt64Builder::new(),
            egress_bytes: UInt64Builder::new(),
            error: StringBuilder::new(),
        })
    }

    fn push(&mut self, rec: &RequestRecord) -> Result<()> {
        self.request_id.append_option(rec.request_id.as_deref());
        self.stream_id.append_value(&rec.stream_id);
        self.tenant_id.append_value(&rec.tenant_id);
        self.app_id.append_option(rec.app_id.as_deref());
        self.client_region.append_value(&rec.client_region);
        self.model.append_value(&rec.model);
        self.session_id.append_option(rec.session_id.as_deref());
        self.sla_tier.append_option(rec.sla_tier.as_deref());
        self.ok.append_value(rec.ok);
        self.status_code.append_option(rec.status_code);
        self.pool_id.append_option(rec.pool_id.as_deref());
        self.virtual_pool_id
            .append_option(rec.virtual_pool_id.as_deref());
        self.pool_region.append_option(rec.pool_region.as_deref());
        self.matched_rule_id
            .append_option(rec.matched_rule_id.as_deref());
        self.spilled_over.append_option(rec.spilled_over);
        self.sent_at_ms.append_value(rec.sent_at_ms);
        self.first_token_at_ms.append_option(rec.first_token_at_ms);
        self.completed_at_ms.append_option(rec.completed_at_ms);
        self.ttft_ms.append_option(rec.ttft_ms);
        self.itl_ms.append_option(rec.itl_ms);
        self.tpot_ms.append_option(rec.tpot_ms);
        self.e2e_ms.append_option(rec.e2e_ms);
        self.meets_sla.append_option(rec.meets_sla);
        self.input_tokens.append_value(rec.input_tokens as u64);
        self.output_tokens.append_value(rec.output_tokens as u64);
        self.reused_input_tokens
            .append_option(rec.reused_input_tokens.map(|v| v as u64));
        self.worker_id
            .append_option(rec.worker_id.map(|v| v as u64));
        self.egress_bytes.append_value(rec.egress_bytes);
        self.error.append_option(rec.error.as_deref());
        self.buffered += 1;
        if self.buffered >= RECORD_BATCH_SIZE {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&self.schema),
            vec![
                Arc::new(self.request_id.finish()),
                Arc::new(self.stream_id.finish()),
                Arc::new(self.tenant_id.finish()),
                Arc::new(self.app_id.finish()),
                Arc::new(self.client_region.finish()),
                Arc::new(self.model.finish()),
                Arc::new(self.session_id.finish()),
                Arc::new(self.sla_tier.finish()),
                Arc::new(self.ok.finish()),
                Arc::new(self.status_code.finish()),
                Arc::new(self.pool_id.finish()),
                Arc::new(self.virtual_pool_id.finish()),
                Arc::new(self.pool_region.finish()),
                Arc::new(self.matched_rule_id.finish()),
                Arc::new(self.spilled_over.finish()),
                Arc::new(self.sent_at_ms.finish()),
                Arc::new(self.first_token_at_ms.finish()),
                Arc::new(self.completed_at_ms.finish()),
                Arc::new(self.ttft_ms.finish()),
                Arc::new(self.itl_ms.finish()),
                Arc::new(self.tpot_ms.finish()),
                Arc::new(self.e2e_ms.finish()),
                Arc::new(self.meets_sla.finish()),
                Arc::new(self.input_tokens.finish()),
                Arc::new(self.output_tokens.finish()),
                Arc::new(self.reused_input_tokens.finish()),
                Arc::new(self.worker_id.finish()),
                Arc::new(self.egress_bytes.finish()),
                Arc::new(self.error.finish()),
            ],
        )
        .context("build records RecordBatch")?;
        self.writer
            .write(&batch)
            .context("write records RecordBatch to parquet")?;
        self.total_written += self.buffered as u64;
        self.buffered = 0;
        Ok(())
    }

    fn close(mut self) -> Result<u64> {
        self.flush()?;
        self.writer
            .close()
            .context("close records parquet writer")?;
        Ok(self.total_written)
    }
}

struct TelemetrySampleBuffer {
    schema: Arc<Schema>,
    writer: ArrowWriter<File>,
    buffered: usize,
    total_written: u64,
    pool_id: StringBuilder,
    virtual_pool_id: StringBuilder,
    generation: UInt64Builder,
    phase: StringBuilder,
    interval_start_ms: Float64Builder,
    sampled_at_ms: Float64Builder,
    sample_kind: StringBuilder,
    interval_duration_ms: Float64Builder,
    running_requests: UInt64Builder,
    waiting_requests: UInt64Builder,
    pending_requests: UInt64Builder,
    kv_cache_percent: Float64Builder,
    active_blocks: UInt64Builder,
    total_blocks: UInt64Builder,
    cache_hit_tokens: UInt64Builder,
    cache_total_tokens: UInt64Builder,
    active_workers: UInt64Builder,
    starting_workers: UInt64Builder,
    draining_workers: UInt64Builder,
    completed_requests: UInt64Builder,
    avg_ttft_ms: Float64Builder,
    avg_itl_ms: Float64Builder,
    avg_isl: Float64Builder,
    avg_osl: Float64Builder,
    preemptions: UInt64Builder,
    raw_json: StringBuilder,
}

impl TelemetrySampleBuffer {
    fn new(path: &Path) -> Result<Self> {
        let schema = telemetry_samples_schema();
        let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(zstd_props(8_192)?))
            .with_context(|| format!("create parquet writer for {}", path.display()))?;
        Ok(Self {
            schema,
            writer,
            buffered: 0,
            total_written: 0,
            pool_id: StringBuilder::new(),
            virtual_pool_id: StringBuilder::new(),
            generation: UInt64Builder::new(),
            phase: StringBuilder::new(),
            interval_start_ms: Float64Builder::new(),
            sampled_at_ms: Float64Builder::new(),
            sample_kind: StringBuilder::new(),
            interval_duration_ms: Float64Builder::new(),
            running_requests: UInt64Builder::new(),
            waiting_requests: UInt64Builder::new(),
            pending_requests: UInt64Builder::new(),
            kv_cache_percent: Float64Builder::new(),
            active_blocks: UInt64Builder::new(),
            total_blocks: UInt64Builder::new(),
            cache_hit_tokens: UInt64Builder::new(),
            cache_total_tokens: UInt64Builder::new(),
            active_workers: UInt64Builder::new(),
            starting_workers: UInt64Builder::new(),
            draining_workers: UInt64Builder::new(),
            completed_requests: UInt64Builder::new(),
            avg_ttft_ms: Float64Builder::new(),
            avg_itl_ms: Float64Builder::new(),
            avg_isl: Float64Builder::new(),
            avg_osl: Float64Builder::new(),
            preemptions: UInt64Builder::new(),
            raw_json: StringBuilder::new(),
        })
    }

    fn push(&mut self, virtual_pool_id: &str, captured: &CapturedPoolSample) -> Result<()> {
        let s = &captured.sample;
        let workers: Vec<&ReplaySchedulerMetricsSnapshot> = s
            .prefill_scheduler_metrics
            .iter()
            .chain(s.decode_scheduler_metrics.iter())
            .collect();

        let running =
            (!workers.is_empty()).then(|| workers.iter().map(|w| w.running_requests).sum::<u64>());
        let waiting =
            (!workers.is_empty()).then(|| workers.iter().map(|w| w.waiting_requests).sum::<u64>());
        let pending =
            Some((s.router_pending_prefill_requests + s.router_pending_decode_requests) as u64);
        let kv_pct = cache_percent(&workers);
        let active_blocks =
            (!workers.is_empty()).then(|| workers.iter().map(|w| w.active_blocks).sum::<u64>());
        let total_blocks = (!workers.is_empty()
            && workers.iter().all(|w| w.kv_cache_capacity_bytes.is_none()))
        .then(|| workers.iter().map(|w| w.total_blocks).sum::<u64>());

        let (hit_num, hit_den) = extract_cache_hit_counts(s);

        let active_workers = (s.active_prefill_ids.len() + s.active_decode_ids.len()) as u64;
        let starting_workers = (s.starting_prefill_ids.len() + s.starting_decode_ids.len()) as u64;
        let draining_workers = (s.draining_prefill_ids.len() + s.draining_decode_ids.len()) as u64;

        let kind_str = match s.kind {
            ReplayTelemetrySampleKind::Baseline => "baseline",
            ReplayTelemetrySampleKind::Periodic => "periodic",
            ReplayTelemetrySampleKind::Final => "final",
        };
        let duration_ms = (s.sampled_at_ms - s.interval_start_ms).max(0.0);
        let t = &s.traffic;
        let preemptions =
            s.prefill_interval_metrics.preemptions + s.decode_interval_metrics.preemptions;
        let raw_json =
            serde_json::to_string(captured).context("serialize telemetry sample raw_json")?;

        self.pool_id.append_value(&captured.pool_id);
        self.virtual_pool_id.append_value(virtual_pool_id);
        self.generation.append_value(captured.generation);
        self.phase.append_value(captured.phase);
        self.interval_start_ms.append_value(s.interval_start_ms);
        self.sampled_at_ms.append_value(s.sampled_at_ms);
        self.sample_kind.append_value(kind_str);
        self.interval_duration_ms.append_value(duration_ms);
        self.running_requests.append_option(running);
        self.waiting_requests.append_option(waiting);
        self.pending_requests.append_option(pending);
        self.kv_cache_percent.append_option(kv_pct);
        self.active_blocks.append_option(active_blocks);
        self.total_blocks.append_option(total_blocks);
        self.cache_hit_tokens.append_option(hit_num);
        self.cache_total_tokens.append_option(hit_den);
        self.active_workers.append_value(active_workers);
        self.starting_workers.append_value(starting_workers);
        self.draining_workers.append_value(draining_workers);
        self.completed_requests
            .append_value(t.completed_requests as u64);
        self.avg_ttft_ms
            .append_option((t.ttft_count > 0).then_some(t.avg_ttft_ms));
        self.avg_itl_ms
            .append_option((t.itl_count > 0).then_some(t.avg_itl_ms));
        self.avg_isl
            .append_option((t.completed_requests > 0).then_some(t.avg_isl));
        self.avg_osl
            .append_option((t.completed_requests > 0).then_some(t.avg_osl));
        self.preemptions.append_value(preemptions);
        self.raw_json.append_value(&raw_json);

        self.buffered += 1;
        if self.buffered >= SAMPLE_BATCH_SIZE {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&self.schema),
            vec![
                Arc::new(self.pool_id.finish()),
                Arc::new(self.virtual_pool_id.finish()),
                Arc::new(self.generation.finish()),
                Arc::new(self.phase.finish()),
                Arc::new(self.interval_start_ms.finish()),
                Arc::new(self.sampled_at_ms.finish()),
                Arc::new(self.sample_kind.finish()),
                Arc::new(self.interval_duration_ms.finish()),
                Arc::new(self.running_requests.finish()),
                Arc::new(self.waiting_requests.finish()),
                Arc::new(self.pending_requests.finish()),
                Arc::new(self.kv_cache_percent.finish()),
                Arc::new(self.active_blocks.finish()),
                Arc::new(self.total_blocks.finish()),
                Arc::new(self.cache_hit_tokens.finish()),
                Arc::new(self.cache_total_tokens.finish()),
                Arc::new(self.active_workers.finish()),
                Arc::new(self.starting_workers.finish()),
                Arc::new(self.draining_workers.finish()),
                Arc::new(self.completed_requests.finish()),
                Arc::new(self.avg_ttft_ms.finish()),
                Arc::new(self.avg_itl_ms.finish()),
                Arc::new(self.avg_isl.finish()),
                Arc::new(self.avg_osl.finish()),
                Arc::new(self.preemptions.finish()),
                Arc::new(self.raw_json.finish()),
            ],
        )
        .context("build telemetry_samples RecordBatch")?;
        self.writer
            .write(&batch)
            .context("write telemetry_samples RecordBatch to parquet")?;
        self.total_written += self.buffered as u64;
        self.buffered = 0;
        Ok(())
    }

    fn close(mut self) -> Result<u64> {
        self.flush()?;
        self.writer
            .close()
            .context("close telemetry_samples parquet writer")?;
        Ok(self.total_written)
    }
}

struct LifecycleBatchBuffer {
    schema: Arc<Schema>,
    writer: ArrowWriter<File>,
    buffered: usize,
    total_written: u64,
    ordinal: UInt64Builder,
    phase: StringBuilder,
    at_ms: Float64Builder,
    event: StringBuilder,
    request_uuid: StringBuilder,
    request_id: StringBuilder,
    session_id: StringBuilder,
    pool_id: StringBuilder,
    virtual_pool_id: StringBuilder,
    generation: UInt64Builder,
    status: StringBuilder,
}

impl LifecycleBatchBuffer {
    fn new(path: &Path) -> Result<Self> {
        let schema = lifecycle_schema();
        let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(zstd_props(65_536)?))
            .with_context(|| format!("create parquet writer for {}", path.display()))?;
        Ok(Self {
            schema,
            writer,
            buffered: 0,
            total_written: 0,
            ordinal: UInt64Builder::new(),
            phase: StringBuilder::new(),
            at_ms: Float64Builder::new(),
            event: StringBuilder::new(),
            request_uuid: StringBuilder::new(),
            request_id: StringBuilder::new(),
            session_id: StringBuilder::new(),
            pool_id: StringBuilder::new(),
            virtual_pool_id: StringBuilder::new(),
            generation: UInt64Builder::new(),
            status: StringBuilder::new(),
        })
    }

    fn push(&mut self, ev: &FleetLifecycleEvent) -> Result<()> {
        self.ordinal.append_value(ev.ordinal);
        self.phase.append_value(ev.phase);
        self.at_ms.append_value(ev.at_ms);
        self.event.append_value(ev.event);
        self.request_uuid.append_value(&ev.request_uuid);
        self.request_id.append_option(ev.request_id.as_deref());
        self.session_id.append_option(ev.session_id.as_deref());
        self.pool_id.append_option(ev.pool_id.as_deref());
        self.virtual_pool_id
            .append_option(ev.virtual_pool_id.as_deref());
        self.generation.append_option(ev.generation);
        let status_str = ev.status.map(|s| format!("{s:?}").to_ascii_lowercase());
        self.status.append_option(status_str.as_deref());

        self.buffered += 1;
        if self.buffered >= LIFECYCLE_BATCH_SIZE {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.buffered == 0 {
            return Ok(());
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&self.schema),
            vec![
                Arc::new(self.ordinal.finish()),
                Arc::new(self.phase.finish()),
                Arc::new(self.at_ms.finish()),
                Arc::new(self.event.finish()),
                Arc::new(self.request_uuid.finish()),
                Arc::new(self.request_id.finish()),
                Arc::new(self.session_id.finish()),
                Arc::new(self.pool_id.finish()),
                Arc::new(self.virtual_pool_id.finish()),
                Arc::new(self.generation.finish()),
                Arc::new(self.status.finish()),
            ],
        )
        .context("build lifecycle RecordBatch")?;
        self.writer
            .write(&batch)
            .context("write lifecycle RecordBatch to parquet")?;
        self.total_written += self.buffered as u64;
        self.buffered = 0;
        Ok(())
    }

    fn close(mut self) -> Result<u64> {
        self.flush()?;
        self.writer
            .close()
            .context("close lifecycle parquet writer")?;
        Ok(self.total_written)
    }
}

fn cache_percent(workers: &[&ReplaySchedulerMetricsSnapshot]) -> Option<f64> {
    if workers.is_empty() {
        return None;
    }
    if workers
        .iter()
        .all(|w| w.kv_cache_capacity_bytes.is_some_and(|cap| cap > 0))
    {
        let mut used = 0u64;
        let mut cached = 0u64;
        let mut cap = 0u64;
        for w in workers {
            used += w.kv_cache_used_bytes?;
            cached += w.kv_cache_cached_bytes.unwrap_or(0);
            cap += w.kv_cache_capacity_bytes?;
        }
        return Some(100.0 * ((used + cached) as f64) / (cap as f64));
    }
    if workers.iter().all(|w| w.total_blocks > 0) {
        let total: f64 = workers.iter().map(|w| w.total_blocks as f64).sum();
        let weighted: f64 = workers
            .iter()
            .map(|w| (w.total_blocks as f64) * w.physical_cache_usage)
            .sum();
        return Some(100.0 * weighted / total);
    }
    None
}

fn extract_cache_hit_counts(
    sample: &crate::replay::ReplayTelemetrySnapshot,
) -> (Option<u64>, Option<u64>) {
    let fa = &sample.traffic.first_admission;
    if fa.input_tokens > 0 {
        return (
            Some(fa.hbm_reused_tokens + fa.host_reused_tokens),
            Some(fa.input_tokens),
        );
    }
    let mut hit = 0u64;
    let mut total = 0u64;
    for metrics in [
        &sample.prefill_interval_metrics,
        &sample.decode_interval_metrics,
    ] {
        if metrics.cache_total_tokens > 0 {
            hit += metrics.cache_hit_tokens;
            total += metrics.cache_total_tokens;
        }
    }
    if total > 0 {
        (Some(hit), Some(total))
    } else {
        (None, None)
    }
}

/// Manages streaming ZSTD Parquet files inside an output directory.
pub struct FleetParquetWriter {
    output_dir: PathBuf,
    records: RecordBatchBuffer,
    telemetry_samples: Option<TelemetrySampleBuffer>,
    lifecycle: Option<LifecycleBatchBuffer>,
}

impl FleetParquetWriter {
    pub fn create(
        output_dir: impl AsRef<Path>,
        write_telemetry_samples: bool,
        write_lifecycle: bool,
    ) -> Result<Self> {
        let dir = output_dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)
            .with_context(|| format!("create parquet output directory {}", dir.display()))?;
        let records = RecordBatchBuffer::new(&dir.join("records.parquet"))?;
        let telemetry_samples = if write_telemetry_samples {
            Some(TelemetrySampleBuffer::new(
                &dir.join("telemetry_samples.parquet"),
            )?)
        } else {
            None
        };
        let lifecycle = if write_lifecycle {
            Some(LifecycleBatchBuffer::new(&dir.join("lifecycle.parquet"))?)
        } else {
            None
        };
        Ok(Self {
            output_dir: dir,
            records,
            telemetry_samples,
            lifecycle,
        })
    }

    pub fn push_record(&mut self, rec: &RequestRecord) -> Result<()> {
        self.records.push(rec)
    }

    pub fn push_telemetry_sample(
        &mut self,
        virtual_pool_id: &str,
        sample: &CapturedPoolSample,
    ) -> Result<()> {
        if let Some(buf) = &mut self.telemetry_samples {
            buf.push(virtual_pool_id, sample)?;
        }
        Ok(())
    }

    pub fn push_lifecycle(&mut self, ev: &FleetLifecycleEvent) -> Result<()> {
        if let Some(buf) = &mut self.lifecycle {
            buf.push(ev)?;
        }
        Ok(())
    }

    pub fn records_written(&self) -> u64 {
        self.records.total_written + self.records.buffered as u64
    }

    /// Flush all buffered Arrow record batches to their underlying Parquet
    /// writers so stepped runs can checkpoint progress to disk.
    pub fn flush(&mut self) -> Result<()> {
        self.records.flush()?;
        if let Some(buf) = &mut self.telemetry_samples {
            buf.flush()?;
        }
        if let Some(buf) = &mut self.lifecycle {
            buf.flush()?;
        }
        Ok(())
    }

    /// Cumulative row counts written or buffered across all active Parquet streams.
    pub fn counts(&self) -> ParquetStreamCounts {
        ParquetStreamCounts {
            records: self.records.total_written + self.records.buffered as u64,
            telemetry_samples: self
                .telemetry_samples
                .as_ref()
                .map_or(0, |b| b.total_written + b.buffered as u64),
            lifecycle_events: self
                .lifecycle
                .as_ref()
                .map_or(0, |b| b.total_written + b.buffered as u64),
        }
    }

    pub fn finish(self, mut summary: FleetParquetSummary) -> Result<FleetParquetSummary> {
        let records_count = self.records.close()?;
        let samples_count = match self.telemetry_samples {
            Some(buf) => buf.close()?,
            None => 0,
        };
        let lifecycle_count = match self.lifecycle {
            Some(buf) => buf.close()?,
            None => 0,
        };
        summary.counts = ParquetStreamCounts {
            records: records_count,
            telemetry_samples: samples_count,
            lifecycle_events: lifecycle_count,
        };
        let summary_path = self.output_dir.join("summary.json");
        let file = File::create(&summary_path)
            .with_context(|| format!("create {}", summary_path.display()))?;
        serde_json::to_writer_pretty(BufWriter::new(file), &summary)
            .with_context(|| format!("write {}", summary_path.display()))?;
        Ok(summary)
    }
}
