// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for `aisim_core::fleet`: real trace playback (Parquet +
//! JSONL/Mooncake), AISim telemetry capture (`aisimulate.replay.telemetry.v1`),
//! dynamic plan changes with graceful draining, and custom router/policy
//! adapters.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::sync::Arc;

use aisim_core::fleet::{
    BuiltinFleetRouter, FLEET_PARQUET_SCHEMA_VERSION, FleetArrivalContext, FleetPolicyMatch,
    FleetRoutingPolicy, FleetSimConfig, collect_regions, run_simulation,
    run_simulation_to_parquet_dir, run_simulation_with_adapters,
};
use arrow_array::{
    Array, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Value, json};
use tempfile::{NamedTempFile, TempDir};

/// Minimal custom [`FleetRoutingPolicy`] proving pluggable arrival-time policy
/// adapters work without coupling `aisim-core` to any external policy AST.
#[derive(Default)]
struct TierRoutingPolicy {
    tier_map: BTreeMap<String, (String, Vec<String>)>,
    raw: Option<Value>,
}

impl FleetRoutingPolicy for TierRoutingPolicy {
    fn update_policy(&mut self, policy: &Value) -> anyhow::Result<()> {
        self.tier_map.clear();
        if let Some(obj) = policy.as_object() {
            for (tier, spec) in obj {
                let primary = spec["target"].as_str().unwrap_or("default").to_owned();
                let spill = spec["spillover"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                self.tier_map.insert(tier.clone(), (primary, spill));
            }
        }
        self.raw = Some(policy.clone());
        Ok(())
    }

    fn has_policy(&self) -> bool {
        !self.tier_map.is_empty()
    }

    fn active_policy_json(&self) -> Option<Value> {
        self.raw.clone()
    }

    fn evaluate(&self, ctx: &FleetArrivalContext<'_>) -> Option<FleetPolicyMatch> {
        let tier = ctx.sla_tier?;
        let (target, spill) = self.tier_map.get(tier)?;
        Some(FleetPolicyMatch {
            matched_rule_id: Some(format!("tier:{tier}")),
            target_virtual_pool: target.clone(),
            spillover_virtual_pools: spill.clone(),
        })
    }
}

#[test]
fn jsonl_trace_playback_with_aisim_telemetry_capture() {
    let mut trace_file = NamedTempFile::with_suffix(".jsonl").unwrap();
    // Mix canonical JSON and Mooncake-style rows with shared prefix hashes.
    writeln!(
        trace_file,
        "{}",
        json!({
            "timestamp_ms": 1000.0,
            "request_id": "req-a",
            "model": "llama",
            "region": "us-east",
            "sla_tier": "realtime",
            "input_tokens": 256,
            "output_tokens": 24,
            "hash_ids": [101, 102, 103]
        })
    )
    .unwrap();
    writeln!(
        trace_file,
        "{}",
        json!({
            "timestamp_ms": 1500.0,
            "request_id": "req-b",
            "model": "llama",
            "region": "us-east",
            "sla_tier": "realtime",
            "input_tokens": 256,
            "output_tokens": 24,
            "hash_ids": [101, 102, 103]
        })
    )
    .unwrap();

    let cfg: FleetSimConfig = serde_json::from_value(json!({
        "duration_ms": 5000.0,
        "regions": ["us-east"],
        "pools": [
            {
                "id": "pool-fast",
                "virtual_pool_id": "vp-realtime",
                "region": "us-east",
                "model": "llama",
                "engine": {
                    "hardware": "gb300_sxm",
                    "replicas": 1,
                    "kv_cache": { "block_size": 64, "prefix_caching": true }
                }
            }
        ],
        "trace": {
            "path": trace_file.path().to_str().unwrap(),
            "format": "jsonl",
            "normalize_timestamps": true
        },
        "sla_tiers": [
            { "tier": "realtime", "max_ttft_ms": 2000.0, "max_tpot_ms": 100.0 }
        ],
        "capture": {
            "enabled": true,
            "sample_interval_ms": 500.0,
            "include_per_request_details": true,
            "include_request_lifecycle": true,
            "include_aisim_pool_captures": true
        }
    }))
    .unwrap();

    let out = run_simulation(cfg).unwrap();
    assert_eq!(out.records.len(), 2);
    assert!(
        out.records
            .iter()
            .all(|r| r.ok && r.status_code == Some(200))
    );
    assert!(out.records.iter().all(|r| r.meets_sla == Some(true)));

    // Second request sharing [101, 102, 103] sees prefix KV reuse via AISim.
    let second = out
        .records
        .iter()
        .find(|r| r.request_id.as_deref() == Some("req-b"))
        .unwrap();
    assert!(
        second.reused_input_tokens.unwrap_or(0) > 0,
        "expected KV prefix reuse on req-b, got {:?}",
        second.reused_input_tokens
    );

    // Verify AISim telemetry envelope & null-for-unobserved serialization.
    let tel = out.telemetry.as_ref().expect("telemetry enabled");
    assert_eq!(tel.schema, "aisimulate.fleet.telemetry.v1");
    assert_eq!(tel.clock, "absolute_virtual_ms");
    assert!(!tel.lifecycle.is_empty(), "lifecycle stream captured");
    let pool_cap = tel
        .pool_telemetry
        .get("pool-fast")
        .expect("pool-fast telemetry present");
    assert_eq!(pool_cap.schema, "aisimulate.replay.telemetry.v1");
    assert!(!pool_cap.samples.is_empty());
    assert_eq!(pool_cap.requests.len(), 2);

    // Serialize and verify AISim null-when-unobserved invariant on quiet samples.
    let serialized = serde_json::to_value(pool_cap).unwrap();
    let samples = serialized["samples"].as_array().unwrap();
    for s in samples {
        assert!(s.get("completion_feedback").is_none());
        if s["traffic"]["completed_requests"].as_u64() == Some(0) {
            assert!(s["traffic"]["avg_isl"].is_null());
            assert!(s["traffic"]["avg_osl"].is_null());
        }
    }
}

#[test]
fn pluggable_policy_and_graceful_plan_change() {
    let cfg: FleetSimConfig = serde_json::from_value(json!({
        "duration_ms": 5000.0,
        "regions": ["us-east"],
        "pools": [
            {
                "id": "pool-legacy",
                "virtual_pool_id": "vp-shared",
                "region": "us-east",
                "model": "llama",
                "engine": { "hardware": "h200_sxm", "replicas": 1 }
            }
        ],
        "routing_policy": {
            "realtime": { "target": "vp-shared", "spillover": [] },
            "batch": { "target": "vp-shared", "spillover": [] }
        },
        "requests": [
            {
                "request_id": "r1",
                "arrival_ms": 0.0,
                "model": "llama",
                "client_region": "us-east",
                "sla_tier": "realtime",
                "input_tokens": 128,
                "output_tokens": 16
            },
            {
                "request_id": "r2",
                "arrival_ms": 200.0,
                "model": "llama",
                "client_region": "us-east",
                "sla_tier": "batch",
                "input_tokens": 128,
                "output_tokens": 16
            },
            {
                "request_id": "r3",
                "arrival_ms": 2500.0,
                "model": "llama",
                "client_region": "us-east",
                "sla_tier": "realtime",
                "input_tokens": 128,
                "output_tokens": 16
            },
            {
                "request_id": "r4",
                "arrival_ms": 2800.0,
                "model": "llama",
                "client_region": "us-east",
                "sla_tier": "batch",
                "input_tokens": 128,
                "output_tokens": 16
            }
        ],
        "events": [
            {
                "at_ms": 1500.0,
                "type": "plan_change",
                "actor": "test-agent",
                "plan_id": "plan-split-v1",
                "summary": "Split realtime onto GB300 and batch onto H200",
                "reason": "Isolate realtime TTFT from batch traffic",
                "reasoning": "Observed realtime contention; split virtual pools.",
                "graceful": true,
                "pools": [
                    {
                        "id": "pool-rt",
                        "virtual_pool_id": "vp-realtime",
                        "region": "us-east",
                        "model": "llama",
                        "engine": { "hardware": "gb300_sxm", "replicas": 1 }
                    },
                    {
                        "id": "pool-batch",
                        "virtual_pool_id": "vp-batch",
                        "region": "us-east",
                        "model": "llama",
                        "engine": { "hardware": "h200_sxm", "replicas": 1 }
                    }
                ],
                "routing_policy": {
                    "realtime": { "target": "vp-realtime", "spillover": ["vp-batch"] },
                    "batch": { "target": "vp-batch", "spillover": [] }
                }
            }
        ],
        "capture": {
            "enabled": true,
            "sample_interval_ms": 500.0
        }
    }))
    .unwrap();

    let regions = collect_regions(&cfg);
    let router = BuiltinFleetRouter::new("least_in_flight", &regions);
    let policy = TierRoutingPolicy::default();
    let out = run_simulation_with_adapters(cfg, router, policy).unwrap();

    assert_eq!(out.records.len(), 4);
    assert!(
        out.records
            .iter()
            .all(|r| r.ok && r.status_code == Some(200))
    );

    let by_id: BTreeMap<_, _> = out
        .records
        .iter()
        .map(|r| (r.request_id.as_deref().unwrap(), r))
        .collect();
    assert_eq!(by_id["r1"].pool_id.as_deref(), Some("pool-legacy"));
    assert_eq!(by_id["r2"].pool_id.as_deref(), Some("pool-legacy"));
    assert_eq!(by_id["r3"].pool_id.as_deref(), Some("pool-rt"));
    assert_eq!(by_id["r4"].pool_id.as_deref(), Some("pool-batch"));

    let tel = out.telemetry.as_ref().unwrap();
    let plan_ev = tel
        .timeline_events
        .iter()
        .find(|e| e.event_type == "plan_change")
        .expect("plan_change event captured");
    assert_eq!(plan_ev.category, "agent");
    assert_eq!(plan_ev.actor.as_deref(), Some("test-agent"));
    assert_eq!(plan_ev.plan_id.as_deref(), Some("plan-split-v1"));
    assert_eq!(
        plan_ev.reasoning.as_deref(),
        Some("Observed realtime contention; split virtual pools.")
    );
    assert_eq!(plan_ev.details["retired_pools"], json!(["pool-legacy"]));
}

#[test]
fn parquet_trace_playback_with_pluggable_policy_and_graceful_plan_change() {
    // Write a tiny ZSTD/uncompressed Parquet trace matching canonical trace columns.
    let tmp = NamedTempFile::with_suffix(".parquet").unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("timestamp_ms", DataType::Float64, false),
        Field::new("request_id", DataType::Utf8, false),
        Field::new("model", DataType::Utf8, false),
        Field::new("org_id", DataType::Utf8, false),
        Field::new("app_id", DataType::Utf8, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("sla_tier", DataType::Utf8, false),
        Field::new("input_tokens", DataType::Int64, false),
        Field::new("output_tokens", DataType::Int64, false),
        Field::new("stream", DataType::Boolean, false),
        Field::new("prefix_hash", DataType::Utf8, true),
        Field::new("prefix_reuse", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Float64Array::from(vec![0.0, 200.0, 2500.0, 2800.0])),
            Arc::new(StringArray::from(vec!["p1", "p2", "p3", "p4"])),
            Arc::new(StringArray::from(vec!["llama", "llama", "llama", "llama"])),
            Arc::new(StringArray::from(vec!["org1", "org1", "org1", "org1"])),
            Arc::new(StringArray::from(vec!["app1", "app1", "app1", "app1"])),
            Arc::new(StringArray::from(vec![
                "us-east", "us-east", "us-east", "us-east",
            ])),
            Arc::new(StringArray::from(vec![
                "realtime", "batch", "realtime", "batch",
            ])),
            Arc::new(Int64Array::from(vec![128, 128, 128, 128])),
            Arc::new(Int64Array::from(vec![16, 16, 16, 16])),
            Arc::new(BooleanArray::from(vec![true, true, true, true])),
            Arc::new(StringArray::from(vec![
                Some("sys-a"),
                None,
                Some("sys-a"),
                None,
            ])),
            Arc::new(Float64Array::from(vec![Some(0.5), None, Some(0.5), None])),
        ],
    )
    .unwrap();
    {
        let file = File::create(tmp.path()).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    let cfg: FleetSimConfig = serde_json::from_value(json!({
        "duration_ms": 5000.0,
        "regions": ["us-east"],
        "pools": [
            {
                "id": "pool-legacy",
                "virtual_pool_id": "vp-shared",
                "region": "us-east",
                "model": "llama",
                "engine": { "hardware": "h200_sxm", "replicas": 1 }
            }
        ],
        "routing_policy": {
            "realtime": { "target": "vp-shared", "spillover": [] },
            "batch": { "target": "vp-shared", "spillover": [] }
        },
        "trace": {
            "path": tmp.path().to_str().unwrap(),
            "format": "parquet"
        },
        "events": [
            {
                "at_ms": 1500.0,
                "type": "plan_change",
                "actor": "test-agent",
                "plan_id": "plan-split-v1",
                "summary": "Split realtime onto GB300 and batch onto H200",
                "reason": "Isolate realtime TTFT from batch traffic",
                "reasoning": "Observed realtime contention; split virtual pools.",
                "graceful": true,
                "pools": [
                    {
                        "id": "pool-rt",
                        "virtual_pool_id": "vp-realtime",
                        "region": "us-east",
                        "model": "llama",
                        "engine": { "hardware": "gb300_sxm", "replicas": 1 }
                    },
                    {
                        "id": "pool-batch",
                        "virtual_pool_id": "vp-batch",
                        "region": "us-east",
                        "model": "llama",
                        "engine": { "hardware": "h200_sxm", "replicas": 1 }
                    }
                ],
                "routing_policy": {
                    "realtime": { "target": "vp-realtime", "spillover": ["vp-batch"] },
                    "batch": { "target": "vp-batch", "spillover": [] }
                }
            }
        ],
        "capture": {
            "enabled": true,
            "sample_interval_ms": 500.0
        }
    }))
    .unwrap();

    let regions = collect_regions(&cfg);
    let router = BuiltinFleetRouter::new("least_in_flight", &regions);
    let policy = TierRoutingPolicy::default();
    let out = run_simulation_with_adapters(cfg, router, policy).unwrap();

    assert_eq!(out.records.len(), 4);
    assert!(
        out.records
            .iter()
            .all(|r| r.ok && r.status_code == Some(200))
    );

    let by_id: BTreeMap<_, _> = out
        .records
        .iter()
        .map(|r| (r.request_id.as_deref().unwrap(), r))
        .collect();
    assert_eq!(by_id["p1"].pool_id.as_deref(), Some("pool-legacy"));
    assert_eq!(by_id["p2"].pool_id.as_deref(), Some("pool-legacy"));
    assert_eq!(by_id["p3"].pool_id.as_deref(), Some("pool-rt"));
    assert_eq!(by_id["p4"].pool_id.as_deref(), Some("pool-batch"));

    // Verify timeline contains the annotated agent plan change + structured diff.
    let tel = out.telemetry.as_ref().unwrap();
    let plan_ev = tel
        .timeline_events
        .iter()
        .find(|e| e.event_type == "plan_change")
        .expect("plan_change event captured");
    assert_eq!(plan_ev.category, "agent");
    assert_eq!(plan_ev.actor.as_deref(), Some("test-agent"));
    assert_eq!(plan_ev.plan_id.as_deref(), Some("plan-split-v1"));
    assert_eq!(
        plan_ev.reasoning.as_deref(),
        Some("Observed realtime contention; split virtual pools.")
    );
    assert_eq!(plan_ev.details["retired_pools"], json!(["pool-legacy"]));
}

#[test]
fn streaming_presorted_parquet_input_and_parquet_dir_output() {
    let tmp_in = NamedTempFile::with_suffix(".parquet").unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("timestamp_ms", DataType::Float64, false),
        Field::new("request_id", DataType::Utf8, false),
        Field::new("model", DataType::Utf8, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("sla_tier", DataType::Utf8, false),
        Field::new("input_tokens", DataType::Int64, false),
        Field::new("output_tokens", DataType::Int64, false),
        Field::new("input_sequence_hashes", DataType::Utf8, true),
        Field::new("trace_block_size", DataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Float64Array::from(vec![1000.0, 1400.0, 1800.0])),
            Arc::new(StringArray::from(vec!["s1", "s2", "s3"])),
            Arc::new(StringArray::from(vec!["llama", "llama", "llama"])),
            Arc::new(StringArray::from(vec!["us-east", "us-east", "us-east"])),
            Arc::new(StringArray::from(vec!["realtime", "realtime", "realtime"])),
            Arc::new(Int64Array::from(vec![256, 256, 256])),
            Arc::new(Int64Array::from(vec![16, 16, 16])),
            Arc::new(StringArray::from(vec![
                Some("[11,22,33,44]"),
                Some("[11,22,33,55]"),
                Some("[11,22,33,66]"),
            ])),
            Arc::new(Int64Array::from(vec![Some(64), Some(64), Some(64)])),
        ],
    )
    .unwrap();
    {
        let file = File::create(tmp_in.path()).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    let out_dir = TempDir::new().unwrap();
    let cfg: FleetSimConfig = serde_json::from_value(json!({
        "regions": ["us-east"],
        "pools": [
            {
                "id": "pool-stream",
                "virtual_pool_id": "vp-stream",
                "region": "us-east",
                "model": "llama",
                "engine": {
                    "hardware": "gb300_sxm",
                    "replicas": 1,
                    "kv_cache": { "block_size": 64, "prefix_caching": true }
                }
            }
        ],
        "trace": {
            "path": tmp_in.path().to_str().unwrap(),
            "format": "parquet",
            "normalize_timestamps": true,
            "presorted": true
        },
        "sla_tiers": [
            { "tier": "realtime", "max_ttft_ms": 2000.0, "max_tpot_ms": 100.0 }
        ],
        "capture": {
            "enabled": true,
            "sample_interval_ms": 250.0,
            "include_per_request_details": true,
            "include_request_lifecycle": true,
            "include_aisim_pool_captures": true
        }
    }))
    .unwrap();

    let summary = run_simulation_to_parquet_dir(cfg, out_dir.path(), false).unwrap();
    assert_eq!(summary.schema, FLEET_PARQUET_SCHEMA_VERSION);
    assert_eq!(summary.counts.records, 3);
    assert!(summary.counts.telemetry_samples > 0);
    assert!(summary.counts.lifecycle_events > 0);
    assert!(out_dir.path().join("summary.json").exists());
    assert!(out_dir.path().join("records.parquet").exists());
    assert!(out_dir.path().join("telemetry_samples.parquet").exists());
    assert!(out_dir.path().join("lifecycle.parquet").exists());

    // Read records.parquet and confirm real-time KV reuse + worker_id were captured.
    let rec_file = File::open(out_dir.path().join("records.parquet")).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(rec_file)
        .unwrap()
        .build()
        .unwrap();
    let mut rows = 0usize;
    let mut max_reused = 0u64;
    let mut saw_worker_id = false;
    for batch in reader {
        let batch = batch.unwrap();
        rows += batch.num_rows();
        let reused = batch
            .column_by_name("reused_input_tokens")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        let worker = batch
            .column_by_name("worker_id")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        for i in 0..batch.num_rows() {
            if !reused.is_null(i) {
                max_reused = max_reused.max(reused.value(i));
            }
            if !worker.is_null(i) {
                saw_worker_id = true;
            }
        }
    }
    assert_eq!(rows, 3);
    assert!(
        max_reused > 0,
        "expected real-time KV reuse in records.parquet without in-memory PerRequestRecord"
    );
    assert!(
        saw_worker_id,
        "expected real-time worker_id in records.parquet"
    );

    // Read telemetry_samples.parquet and verify raw_json parses as valid AISim sample JSON.
    let tel_file = File::open(out_dir.path().join("telemetry_samples.parquet")).unwrap();
    let tel_reader = ParquetRecordBatchReaderBuilder::try_new(tel_file)
        .unwrap()
        .build()
        .unwrap();
    let mut sample_rows = 0usize;
    for batch in tel_reader {
        let batch = batch.unwrap();
        sample_rows += batch.num_rows();
        let raw_col = batch
            .column_by_name("raw_json")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            let v: Value = serde_json::from_str(raw_col.value(i)).unwrap();
            assert_eq!(v["pool_id"], "pool-stream");
            assert!(v.get("completion_feedback").is_none());
        }
    }
    assert_eq!(sample_rows as u64, summary.counts.telemetry_samples);
}
