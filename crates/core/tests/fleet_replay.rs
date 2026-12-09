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
    FleetPoolStatus, FleetReplayer, FleetRoutingPolicy, FleetSimConfig, NoOpRoutingPolicy,
    ScheduledEvent, collect_regions, run_simulation, run_simulation_to_parquet_dir,
    run_simulation_with_adapters,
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

fn multi_pool_parity_config() -> FleetSimConfig {
    let mut requests = Vec::new();
    let arrivals = [
        (0.0, "us-east", "realtime", vec![101u64, 102]),
        (35.0, "us-east", "realtime", vec![101, 102]),
        (120.0, "us-west", "batch", vec![201]),
        (240.0, "us-east", "batch", vec![201]),
        (500.0, "us-east", "realtime", vec![101, 102]),
        (515.0, "us-west", "realtime", vec![101, 102]),
        (1100.0, "us-east", "batch", vec![301, 302]),
        (1650.0, "us-west", "realtime", vec![101, 102]),
        (2300.0, "us-east", "realtime", vec![101, 102]),
        (3100.0, "us-west", "batch", vec![301, 302]),
    ];
    for (idx, (arrival_ms, region, tier, hashes)) in arrivals.into_iter().enumerate() {
        requests.push(json!({
            "request_id": format!("req-{}", idx + 1),
            "arrival_ms": arrival_ms,
            "model": "llama",
            "input_tokens": 256,
            "output_tokens": 24,
            "client_region": region,
            "sla_tier": tier,
            "prefix_hashes": hashes,
        }));
    }

    serde_json::from_value(json!({
        "duration_ms": 4000.0,
        "seed": 123,
        "regions": ["us-east", "us-west"],
        "links": [
            {
                "from_region": "us-east",
                "to_region": "us-west",
                "rtt_ms": 40.0,
                "bandwidth_gbps": 10.0,
                "egress_cost_per_gb": 0.02
            }
        ],
        "pools": [
            {
                "id": "pool-east-a",
                "virtual_pool_id": "vp-realtime",
                "region": "us-east",
                "model": "llama",
                "engine": {
                    "hardware": "gb300_sxm",
                    "replicas": 1,
                    "kv_cache": { "block_size": 64, "prefix_caching": true }
                }
            },
            {
                "id": "pool-east-b",
                "virtual_pool_id": "vp-batch",
                "region": "us-east",
                "model": "llama",
                "engine": {
                    "hardware": "h200_sxm",
                    "replicas": 1,
                    "kv_cache": { "block_size": 64, "prefix_caching": true }
                }
            },
            {
                "id": "pool-west",
                "virtual_pool_id": "vp-realtime",
                "region": "us-west",
                "model": "llama",
                "engine": {
                    "hardware": "h200_sxm",
                    "replicas": 1,
                    "kv_cache": { "block_size": 64, "prefix_caching": true }
                }
            }
        ],
        "routing_policy": {
            "realtime": { "target": "vp-realtime", "spillover": ["vp-batch"] },
            "batch": { "target": "vp-batch", "spillover": ["vp-realtime"] }
        },
        "sessions": [
            {
                "session_id": "sess-1",
                "stream_id": "interactive",
                "tenant_id": "tenant-a",
                "client_region": "us-east",
                "start_ms": 150.0,
                "turns": [
                    { "model": "llama", "input_tokens": 128, "output_tokens": 16, "prefix_hashes": [77], "tool_wait_ms": 100.0 },
                    { "model": "llama", "input_tokens": 192, "output_tokens": 16, "prefix_hashes": [77, 78], "tool_wait_ms": 0.0 }
                ]
            }
        ],
        "requests": requests,
        "events": [
            {
                "at_ms": 1500.0,
                "type": "pool_scale",
                "pool_id": "pool-east-a",
                "replicas": 2
            }
        ],
        "sla_tiers": [
            { "tier": "realtime", "max_ttft_ms": 2000.0, "max_tpot_ms": 100.0 },
            { "tier": "batch", "max_ttft_ms": 5000.0, "max_tpot_ms": 250.0 }
        ],
        "capture": {
            "enabled": true,
            "sample_interval_ms": 250.0,
            "include_per_request_details": true,
            "include_request_lifecycle": true,
            "include_aisim_pool_captures": true
        }
    }))
    .unwrap()
}

#[test]
fn stepping_matches_batch_run_across_step_sizes() {
    let base_cfg = multi_pool_parity_config();
    let regions = collect_regions(&base_cfg);
    let batch = FleetReplayer::new(
        base_cfg.clone(),
        BuiltinFleetRouter::new("least_in_flight", &regions),
        TierRoutingPolicy::default(),
    )
    .unwrap()
    .run()
    .unwrap();

    assert_eq!(batch.records.len(), 12);
    assert!(batch.records.iter().all(|r| r.ok));

    for step_ms in [50.0_f64, 500.0, 2000.0] {
        let mut sim = FleetReplayer::new(
            base_cfg.clone(),
            BuiltinFleetRouter::new("least_in_flight", &regions),
            TierRoutingPolicy::default(),
        )
        .unwrap();

        let mut rec_cursor = 0usize;
        let mut sample_cursor = 0usize;
        let mut seen_records = 0usize;
        let mut seen_samples = 0usize;

        while !sim.is_finished() {
            let target = sim.now_ms() + step_ms;
            let outcome = sim.advance_to(target).unwrap();
            let new_recs = sim.records_since(rec_cursor);
            assert_eq!(new_recs.len() as u64, outcome.newly_completed);
            seen_records += new_recs.len();
            rec_cursor = sim.record_count();

            let new_samples = sim.samples_since(sample_cursor);
            assert_eq!(new_samples.len() as u64, outcome.newly_sampled);
            seen_samples += new_samples.len();
            sample_cursor = sim.sample_count();
        }
        assert_eq!(seen_records, batch.records.len());
        assert!(seen_samples > 0);

        let stepped = sim.finish().unwrap();

        assert_eq!(
            stepped.records.len(),
            batch.records.len(),
            "record count mismatch for step_ms={step_ms}"
        );
        for (b, s) in batch.records.iter().zip(stepped.records.iter()) {
            assert_eq!(b.request_id, s.request_id, "step_ms={step_ms}");
            assert_eq!(b.pool_id, s.pool_id, "step_ms={step_ms}");
            assert_eq!(b.virtual_pool_id, s.virtual_pool_id, "step_ms={step_ms}");
            assert_eq!(b.pool_region, s.pool_region, "step_ms={step_ms}");
            assert_eq!(b.ok, s.ok, "step_ms={step_ms}");
            assert_eq!(b.status_code, s.status_code, "step_ms={step_ms}");
            assert_eq!(b.sent_at_ms, s.sent_at_ms, "step_ms={step_ms}");
            assert_eq!(
                b.first_token_at_ms, s.first_token_at_ms,
                "step_ms={step_ms}"
            );
            assert_eq!(b.completed_at_ms, s.completed_at_ms, "step_ms={step_ms}");
            assert_eq!(b.ttft_ms, s.ttft_ms, "step_ms={step_ms}");
            assert_eq!(b.itl_ms, s.itl_ms, "step_ms={step_ms}");
            assert_eq!(b.e2e_ms, s.e2e_ms, "step_ms={step_ms}");
            assert_eq!(
                b.reused_input_tokens, s.reused_input_tokens,
                "step_ms={step_ms}"
            );
            assert_eq!(b.worker_id, s.worker_id, "step_ms={step_ms}");
            assert_eq!(b.egress_bytes, s.egress_bytes, "step_ms={step_ms}");
            assert_eq!(b.meets_sla, s.meets_sla, "step_ms={step_ms}");
        }

        assert_eq!(
            stepped.events.len(),
            batch.events.len(),
            "step_ms={step_ms}"
        );
        for (b, s) in batch.events.iter().zip(stepped.events.iter()) {
            assert_eq!(b.at_ms, s.at_ms, "step_ms={step_ms}");
            assert_eq!(b.event_type, s.event_type, "step_ms={step_ms}");
            assert_eq!(b.status, s.status, "step_ms={step_ms}");
        }
        assert_eq!(stepped.pool_peaks, batch.pool_peaks, "step_ms={step_ms}");

        let batch_tel = batch.telemetry.as_ref().unwrap();
        let stepped_tel = stepped.telemetry.as_ref().unwrap();
        assert_eq!(
            stepped_tel.pool_telemetry.keys().collect::<Vec<_>>(),
            batch_tel.pool_telemetry.keys().collect::<Vec<_>>(),
            "step_ms={step_ms}"
        );
        for (pool_id, b_cap) in &batch_tel.pool_telemetry {
            let s_cap = &stepped_tel.pool_telemetry[pool_id];
            assert_eq!(
                s_cap.samples.len(),
                b_cap.samples.len(),
                "sample count mismatch for pool {pool_id} at step_ms={step_ms}"
            );
            for (bs, ss) in b_cap.samples.iter().zip(s_cap.samples.iter()) {
                assert_eq!(
                    bs.sample.sampled_at_ms, ss.sample.sampled_at_ms,
                    "pool={pool_id} step_ms={step_ms}"
                );
                assert_eq!(
                    bs.sample.kind, ss.sample.kind,
                    "pool={pool_id} step_ms={step_ms}"
                );
                assert_eq!(
                    bs.sample.traffic.completed_requests, ss.sample.traffic.completed_requests,
                    "pool={pool_id} step_ms={step_ms}"
                );
                assert_eq!(
                    bs.sample.traffic.avg_ttft_ms, ss.sample.traffic.avg_ttft_ms,
                    "pool={pool_id} step_ms={step_ms}"
                );
            }
        }
    }
}

#[test]
fn stepping_enforces_strict_causality_and_pool_snapshots() {
    let mut requests = Vec::new();
    for i in 0..20 {
        requests.push(json!({
            "request_id": format!("c-req-{i}"),
            "arrival_ms": (i as f64) * 180.0,
            "model": "llama",
            "input_tokens": 512,
            "output_tokens": 64,
            "client_region": "us-east",
            "sla_tier": "realtime",
        }));
    }

    let cfg: FleetSimConfig = serde_json::from_value(json!({
        "duration_ms": 4000.0,
        "regions": ["us-east"],
        "pools": [
            {
                "id": "pool-primary",
                "virtual_pool_id": "vp-main",
                "region": "us-east",
                "model": "llama",
                "engine": {
                    "hardware": "h200_sxm",
                    "replicas": 1
                }
            },
            {
                "id": "pool-warming",
                "virtual_pool_id": "vp-main",
                "region": "us-east",
                "model": "llama",
                "engine": {
                    "hardware": "gb300_sxm",
                    "replicas": 1,
                    "startup_delay_ms": 600.0
                }
            }
        ],
        "requests": requests,
        "sla_tiers": [
            { "tier": "realtime", "max_ttft_ms": 5000.0, "max_tpot_ms": 200.0 }
        ],
        "capture": {
            "enabled": true,
            "sample_interval_ms": 200.0,
            "include_aisim_pool_captures": true
        }
    }))
    .unwrap();

    let regions = collect_regions(&cfg);
    let mut sim = FleetReplayer::new(
        cfg,
        BuiltinFleetRouter::new("least_in_flight", &regions),
        NoOpRoutingPolicy,
    )
    .unwrap();

    // Initial pre-step inspection at t = 0.0.
    assert_eq!(sim.now_ms(), 0.0);
    assert!(!sim.is_finished());
    let init_snaps = sim.pool_snapshots();
    assert_eq!(init_snaps.len(), 2);
    let warming = init_snaps
        .iter()
        .find(|p| p.pool_id == "pool-warming")
        .unwrap();
    assert_eq!(warming.status, FleetPoolStatus::Healthy);
    assert_eq!(warming.ready_at_ms, Some(600.0));
    assert!(!warming.routable);

    let mut rec_cursor = 0usize;
    let mut sample_cursor = 0usize;
    let mut pool_cursors: BTreeMap<String, usize> = BTreeMap::new();

    for &checkpoint_ms in &[100.0, 250.0, 500.0, 750.0, 1200.0, 2000.0, 3500.0, 4500.0] {
        let outcome = sim.advance_to(checkpoint_ms).unwrap();
        assert!(
            outcome.now_ms <= checkpoint_ms,
            "clock {} exceeded target {}",
            outcome.now_ms,
            checkpoint_ms
        );
        assert_eq!(sim.now_ms(), outcome.now_ms);

        // Strict causality on completed records.
        let new_recs = sim.records_since(rec_cursor);
        assert_eq!(new_recs.len() as u64, outcome.newly_completed);
        for rec in sim.records() {
            assert!(
                rec.sent_at_ms <= checkpoint_ms,
                "future sent_at_ms {} > {checkpoint_ms}",
                rec.sent_at_ms
            );
            if let Some(ft) = rec.first_token_at_ms {
                assert!(
                    ft <= checkpoint_ms,
                    "future first_token_at_ms {ft} > {checkpoint_ms}"
                );
            }
            if let Some(done) = rec.completed_at_ms {
                assert!(
                    done <= checkpoint_ms,
                    "future completed_at_ms {done} > {checkpoint_ms}"
                );
            }
        }
        rec_cursor = sim.record_count();

        // Strict causality on fleet-wide and per-pool telemetry samples.
        let new_samples = sim.samples_since(sample_cursor);
        assert_eq!(new_samples.len() as u64, outcome.newly_sampled);
        for s in new_samples {
            assert!(
                s.sample.sampled_at_ms <= checkpoint_ms,
                "future sample {} > {checkpoint_ms}",
                s.sample.sampled_at_ms
            );
        }
        sample_cursor = sim.sample_count();

        for (pool_id, latest) in sim.latest_pool_samples() {
            assert!(
                latest.sample.sampled_at_ms <= checkpoint_ms,
                "future latest sample for {pool_id}: {} > {checkpoint_ms}",
                latest.sample.sampled_at_ms
            );
            let cur = *pool_cursors.get(pool_id).unwrap_or(&0);
            for ps in sim.pool_samples_since(pool_id, cur) {
                assert!(ps.sample.sampled_at_ms <= checkpoint_ms);
            }
            pool_cursors.insert(pool_id.clone(), sim.pool_sample_count(pool_id));
        }

        // Pool snapshots must reflect causal readiness at checkpoint_ms.
        let snaps = sim.pool_snapshots();
        let warm = snaps.iter().find(|p| p.pool_id == "pool-warming").unwrap();
        if checkpoint_ms <= 600.0 {
            assert!(
                !warm.routable && warm.ready_at_ms == Some(600.0),
                "pool-warming should not be routable at {checkpoint_ms}"
            );
            assert_eq!(warm.in_flight, 0);
        } else {
            assert!(
                warm.routable && warm.ready_at_ms.is_none(),
                "pool-warming should be routable after 600ms (at {checkpoint_ms})"
            );
        }

        // Causal stats must agree with emitted records.
        let stats = sim.causal_stats();
        assert_eq!(stats.completed, sim.record_count() as u64);
        assert_eq!(stats.dispatched, outcome.dispatched_total);
    }

    // Stepping backwards and scheduling in the past must be rejected cleanly.
    assert!(sim.advance_to(sim.now_ms() - 10.0).is_err());
    let past_ev = ScheduledEvent {
        at_ms: sim.now_ms() - 1.0,
        event_type: "pool_scale".into(),
        pool_id: Some("pool-primary".into()),
        replicas: Some(2),
        ..ScheduledEvent::default()
    };
    assert!(sim.schedule_event(past_ev).is_err());

    let out = sim.finish().unwrap();
    assert_eq!(out.records.len(), 20);
    assert!(out.records.iter().all(|r| r.ok));
}

#[test]
fn dynamic_online_events_apply_now_and_schedule_with_graceful_drain() {
    // Spread requests across 0..4000ms including requests active right at T1 = 1000ms
    // so the dynamic plan_change exercises graceful draining of pool-legacy.
    let requests = vec![
        json!({ "request_id": "r1", "arrival_ms": 0.0, "model": "llama", "input_tokens": 256, "output_tokens": 16, "client_region": "us-east", "sla_tier": "realtime" }),
        json!({ "request_id": "r2", "arrival_ms": 990.0, "model": "llama", "input_tokens": 1024, "output_tokens": 128, "client_region": "us-east", "sla_tier": "batch" }),
        json!({ "request_id": "r3", "arrival_ms": 1200.0, "model": "llama", "input_tokens": 256, "output_tokens": 16, "client_region": "us-east", "sla_tier": "realtime" }),
        json!({ "request_id": "r4", "arrival_ms": 1300.0, "model": "llama", "input_tokens": 256, "output_tokens": 16, "client_region": "us-east", "sla_tier": "batch" }),
        json!({ "request_id": "r5", "arrival_ms": 2100.0, "model": "llama", "input_tokens": 256, "output_tokens": 16, "client_region": "us-east", "sla_tier": "batch" }),
        json!({ "request_id": "r6", "arrival_ms": 2800.0, "model": "llama", "input_tokens": 256, "output_tokens": 16, "client_region": "us-east", "sla_tier": "realtime" }),
        json!({ "request_id": "r7", "arrival_ms": 3400.0, "model": "llama", "input_tokens": 256, "output_tokens": 16, "client_region": "us-east", "sla_tier": "batch" }),
    ];

    let cfg: FleetSimConfig = serde_json::from_value(json!({
        "duration_ms": 4000.0,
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
        "requests": requests,
        "capture": {
            "enabled": true,
            "sample_interval_ms": 250.0
        }
    }))
    .unwrap();

    let regions = collect_regions(&cfg);
    let mut sim = FleetReplayer::new(
        cfg,
        BuiltinFleetRouter::new("least_in_flight", &regions),
        TierRoutingPolicy::default(),
    )
    .unwrap();

    // Step to T1 = 1000ms: r2 arrived at 990ms and is still in flight on pool-legacy.
    let step1 = sim.advance_to(1000.0).unwrap();
    assert_eq!(step1.now_ms, 1000.0);
    assert!(
        step1.in_flight >= 1,
        "expected r2 still in flight at T1=1000ms to test graceful draining"
    );
    let snaps_t1 = sim.pool_snapshots();
    assert_eq!(snaps_t1.len(), 1);
    assert_eq!(snaps_t1[0].pool_id, "pool-legacy");

    // Inject first plan_change dynamically at T1 = 1000ms via apply_event_now.
    let plan1: ScheduledEvent = serde_json::from_value(json!({
        "at_ms": 0.0,
        "type": "plan_change",
        "actor": "online-agent",
        "plan_id": "online-plan-1",
        "summary": "Split realtime onto GB300 and batch onto H200",
        "reason": "Isolate realtime traffic",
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
    }))
    .unwrap();
    let rec1 = sim.apply_event_now(plan1).unwrap();
    assert_eq!(rec1.at_ms, 1000.0);
    assert_eq!(rec1.event_type, "plan_change");
    assert_eq!(rec1.status, "executed");
    assert_eq!(
        sim.draining_pool_count(),
        1,
        "pool-legacy should be gracefully draining r2"
    );
    let active_ids: Vec<String> = sim
        .pool_snapshots()
        .into_iter()
        .map(|p| p.pool_id)
        .collect();
    assert_eq!(active_ids, vec!["pool-batch", "pool-rt"]);

    // Also schedule a future routing_update at T = 1800ms via schedule_event
    // that temporarily routes batch to vp-realtime (exercising schedule_event).
    let sched_routing: ScheduledEvent = serde_json::from_value(json!({
        "at_ms": 1800.0,
        "type": "routing_update",
        "actor": "online-agent",
        "summary": "Temporarily shift batch onto vp-realtime",
        "routing_policy": {
            "realtime": { "target": "vp-realtime", "spillover": ["vp-batch"] },
            "batch": { "target": "vp-realtime", "spillover": ["vp-batch"] }
        }
    }))
    .unwrap();
    sim.schedule_event(sched_routing).unwrap();

    // Step to T2 = 2500ms: pool-legacy finishes draining, r3/r4 use plan1, r5 uses 1800ms routing_update.
    let step2 = sim.advance_to(2500.0).unwrap();
    assert_eq!(step2.now_ms, 2500.0);
    assert_eq!(step2.newly_executed_events, 1);
    assert_eq!(
        sim.draining_pool_count(),
        0,
        "pool-legacy should have finished draining before T2"
    );

    // At T2 = 2500ms, scale pool-rt to 2 replicas via apply_event_now.
    let scale_ev = ScheduledEvent {
        event_type: "pool_scale".into(),
        pool_id: Some("pool-rt".into()),
        replicas: Some(2),
        actor: Some("online-agent".into()),
        ..ScheduledEvent::default()
    };
    let rec_scale = sim.apply_event_now(scale_ev).unwrap();
    assert_eq!(rec_scale.at_ms, 2500.0);
    assert_eq!(rec_scale.event_type, "pool_scale");
    assert_eq!(rec_scale.status, "executed");
    let rt_snap = sim
        .pool_snapshots()
        .into_iter()
        .find(|p| p.pool_id == "pool-rt")
        .unwrap();
    assert_eq!(rt_snap.replicas, 2);

    // Step to T3 = 3100ms, then inject a second plan_change replacing pool-batch with pool-batch-v2.
    sim.advance_to(3100.0).unwrap();
    let plan2: ScheduledEvent = serde_json::from_value(json!({
        "at_ms": 0.0,
        "type": "plan_change",
        "actor": "online-agent",
        "plan_id": "online-plan-2",
        "graceful": true,
        "pools": [
            {
                "id": "pool-rt",
                "virtual_pool_id": "vp-realtime",
                "region": "us-east",
                "model": "llama",
                "engine": { "hardware": "gb300_sxm", "replicas": 2 }
            },
            {
                "id": "pool-batch-v2",
                "virtual_pool_id": "vp-batch",
                "region": "us-east",
                "model": "llama",
                "engine": { "hardware": "gb200_sxm", "replicas": 1 }
            }
        ],
        "routing_policy": {
            "realtime": { "target": "vp-realtime", "spillover": ["vp-batch"] },
            "batch": { "target": "vp-batch", "spillover": [] }
        }
    }))
    .unwrap();
    let rec2 = sim.apply_event_now(plan2).unwrap();
    assert_eq!(rec2.at_ms, 3100.0);
    assert_eq!(rec2.event_type, "plan_change");
    assert_eq!(rec2.status, "executed");

    let out = sim.finish().unwrap();
    assert_eq!(out.records.len(), 7);
    assert!(
        out.records
            .iter()
            .all(|r| r.ok && r.status_code == Some(200)),
        "graceful draining should drop zero requests: {:?}",
        out.records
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
    assert_eq!(by_id["r5"].pool_id.as_deref(), Some("pool-rt"));
    assert_eq!(by_id["r6"].pool_id.as_deref(), Some("pool-rt"));
    assert_eq!(by_id["r7"].pool_id.as_deref(), Some("pool-batch-v2"));

    // Verify graceful drain lifecycle timestamps on pool-legacy.
    let legacy_gen = out
        .pool_generations
        .iter()
        .find(|g| g.pool_id == "pool-legacy")
        .unwrap();
    assert_eq!(legacy_gen.draining_ms, Some(1000.0));
    assert!(
        legacy_gen.retired_ms.is_some_and(|t| t > 1000.0),
        "expected pool-legacy to retire after draining r2, got {:?}",
        legacy_gen.retired_ms
    );

    // Verify all 4 dynamic events are recorded in events & telemetry timeline.
    let ev_types: Vec<&str> = out.events.iter().map(|e| e.event_type.as_str()).collect();
    assert_eq!(
        ev_types,
        vec!["plan_change", "routing_update", "pool_scale", "plan_change"]
    );
    let tel = out.telemetry.as_ref().unwrap();
    let plan_events: Vec<_> = tel
        .timeline_events
        .iter()
        .filter(|e| e.event_type == "plan_change")
        .collect();
    assert_eq!(plan_events.len(), 2);
    assert_eq!(plan_events[0].plan_id.as_deref(), Some("online-plan-1"));
    assert_eq!(plan_events[1].plan_id.as_deref(), Some("online-plan-2"));
}

#[test]
fn stepping_with_parquet_streaming_sink_flush_and_causal_counters() {
    let tmp_in = NamedTempFile::with_suffix(".parquet").unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("timestamp_ms", DataType::Float64, false),
        Field::new("request_id", DataType::Utf8, false),
        Field::new("model", DataType::Utf8, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("sla_tier", DataType::Utf8, false),
        Field::new("input_tokens", DataType::Int64, false),
        Field::new("output_tokens", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Float64Array::from(vec![0.0, 400.0, 900.0, 1400.0])),
            Arc::new(StringArray::from(vec!["pq1", "pq2", "pq3", "pq4"])),
            Arc::new(StringArray::from(vec!["llama", "llama", "llama", "llama"])),
            Arc::new(StringArray::from(vec![
                "us-east", "us-east", "us-east", "us-east",
            ])),
            Arc::new(StringArray::from(vec![
                "realtime", "realtime", "realtime", "realtime",
            ])),
            Arc::new(Int64Array::from(vec![256, 256, 256, 256])),
            Arc::new(Int64Array::from(vec![16, 16, 16, 16])),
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
        "duration_ms": 2000.0,
        "regions": ["us-east"],
        "pools": [
            {
                "id": "pool-pq",
                "virtual_pool_id": "vp-pq",
                "region": "us-east",
                "model": "llama",
                "engine": { "hardware": "gb300_sxm", "replicas": 1 }
            }
        ],
        "trace": {
            "path": tmp_in.path().to_str().unwrap(),
            "format": "parquet",
            "normalize_timestamps": true,
            "presorted": true
        },
        "capture": {
            "enabled": true,
            "sample_interval_ms": 250.0,
            "include_aisim_pool_captures": true,
            "include_request_lifecycle": true
        }
    }))
    .unwrap();

    let regions = collect_regions(&cfg);
    let mut sim = FleetReplayer::new_with_parquet_sink(
        cfg,
        BuiltinFleetRouter::new("least_in_flight", &regions),
        NoOpRoutingPolicy,
        out_dir.path(),
        false,
    )
    .unwrap();

    for &target_ms in &[500.0, 1000.0, 1500.0, 2000.0] {
        let outcome = sim.advance_to(target_ms).unwrap();
        sim.flush_sink().unwrap();
        let counts = sim.parquet_counts().expect("parquet sink counts");
        let stats = sim.causal_stats();
        assert_eq!(counts.records, outcome.completed_total);
        assert_eq!(stats.completed, outcome.completed_total);
        assert_eq!(stats.telemetry_samples, counts.telemetry_samples);
        assert!(sim.records().is_empty(), "parquet sink keeps RAM bounded");
        if let Some(latest) = sim.latest_pool_sample("pool-pq") {
            assert!(latest.sample.sampled_at_ms <= target_ms);
        }
    }

    let final_stats = sim.causal_stats();
    let summary = sim.finish_to_parquet().unwrap();
    assert_eq!(summary.counts.records, 4);
    assert_eq!(final_stats.ok, 4);
    assert!(summary.counts.telemetry_samples > 0);
    assert!(out_dir.path().join("summary.json").exists());
    assert!(out_dir.path().join("records.parquet").exists());
    assert!(out_dir.path().join("telemetry_samples.parquet").exists());
}
