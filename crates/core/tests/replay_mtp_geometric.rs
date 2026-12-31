// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Closed-loop concurrency regression test for issue #1014:
//! uniform geometric conditional acceptance rates preserve the expected draft
//! acceptance count while breaking the wave lockstep caused by leading-ones
//! `[1, ..., 1, fraction, 0]` expansions.

use std::collections::{BTreeSet, VecDeque};

use aisim_core::engine::{Backend, EngineConfig, SglangConfig, TimingModelConfig};
use aisim_core::replay::{
    CURRENT_REPLAY_SPEC_VERSION, DirectRequest, ReplayEngineConfig, ReplayEngineFactory,
    ReplayReport, ReplayRuntimeInput, ReplaySpec, ReplayTopology, Replayer, WorkerPoolSpec,
};
use uuid::Uuid;

const CONCURRENCY: usize = 16;
const REQUEST_COUNT: usize = CONCURRENCY * 5;
const ISL: usize = 2048;
const OSL: usize = 256;
const FORCED_RATES: &str = "1,1,1,1,0.25";
// Exact output of Python `_geometric_accept_rates(5, 4.25)` (sum_{i=1}^5 p^i = 4.25).
const GEOMETRIC_RATES: &str = "0.94630767168271457,0.94630767168271457,0.94630767168271457,0.94630767168271457,0.94630767168271457";

fn run_closed_loop(accept_rates: &str) -> ReplayReport {
    let rank = EngineConfig {
        block_size: 1,
        num_gpu_blocks: 100_000,
        max_num_seqs: 64,
        max_num_batched_tokens: ISL,
        enable_prefix_caching: false,
        aic_nextn: Some(5),
        aic_nextn_accept_rates: Some(accept_rates.to_owned()),
        aic_mtp_seed: 42,
        sglang: SglangConfig {
            max_prefill_tokens: ISL,
            chunked_prefill_size: ISL,
            num_reserved_decode_tokens: 0,
            ..SglangConfig::default()
        },
        timing_model: TimingModelConfig::Fixed {
            prefill_ms: 100.0,
            decode_ms: 20.0,
        },
        ..EngineConfig::for_backend(Backend::Sglang)
    };
    let spec = ReplaySpec {
        version: CURRENT_REPLAY_SPEC_VERSION,
        encoder: None,
        topology: ReplayTopology::Aggregated {
            workers: WorkerPoolSpec {
                initial_workers: 1,
                ..WorkerPoolSpec::default()
            },
        },
        engine: serde_json::to_value(ReplayEngineConfig {
            rank,
            ..Default::default()
        })
        .unwrap(),
        adapters: Default::default(),
        max_sim_time_ms: None,
        max_in_flight: Some(CONCURRENCY),
        record_per_request: true,
        sla: Default::default(),
        requests: Vec::new(),
    };
    let requests: VecDeque<DirectRequest> = (0..REQUEST_COUNT)
        .map(|id| DirectRequest {
            tokens: (0..ISL).map(|tok| (id * ISL + tok) as u32).collect(),
            max_output_tokens: OSL,
            uuid: Some(Uuid::from_u128(id as u128 + 1)),
            arrival_timestamp_ms: None,
            ..Default::default()
        })
        .collect();
    Replayer::new(spec, ReplayEngineFactory::new())
        .unwrap()
        .with_runtime_input(ReplayRuntimeInput::Requests(requests))
        .run()
        .unwrap()
}

fn summarize_waves(report: &ReplayReport) -> (f64, f64, usize, f64) {
    let mut records = report.per_request.clone();
    records.sort_by(|a, b| {
        a.arrival_time_ms
            .total_cmp(&b.arrival_time_ms)
            .then_with(|| a.uuid.cmp(&b.uuid))
    });
    assert_eq!(records.len(), REQUEST_COUNT);
    let wave1 = &records[..CONCURRENCY];
    let later = &records[CONCURRENCY..];
    let wave1_ttft = wave1.iter().map(|r| r.ttft_ms.unwrap()).sum::<f64>() / wave1.len() as f64;
    let later_ttft = later.iter().map(|r| r.ttft_ms.unwrap()).sum::<f64>() / later.len() as f64;
    let distinct_wave1_terminals: BTreeSet<i64> = wave1
        .iter()
        .map(|r| (r.terminal_time_ms * 1000.0).round() as i64)
        .collect();
    let mean_e2e_ms = records
        .iter()
        .map(|r| r.e2e_latency_ms.unwrap())
        .sum::<f64>()
        / records.len() as f64;
    (
        wave1_ttft,
        later_ttft,
        distinct_wave1_terminals.len(),
        mean_e2e_ms,
    )
}

#[test]
fn geometric_accept_rates_break_closed_loop_wave_lockstep() {
    let forced = run_closed_loop(FORCED_RATES);
    let geometric = run_closed_loop(GEOMETRIC_RATES);

    let (f_w1_ttft, f_later_ttft, f_terminals, f_e2e) = summarize_waves(&forced);
    let (g_w1_ttft, g_later_ttft, g_terminals, g_e2e) = summarize_waves(&geometric);

    eprintln!(
        "forced    : wave1_ttft={f_w1_ttft:.2}ms wave2_5_ttft={f_later_ttft:.2}ms \
         distinct_wave1_done={f_terminals} mean_e2e={f_e2e:.2}ms \
         out_tok_per_s={:.2}",
        forced.throughput.output_throughput_tok_s
    );
    eprintln!(
        "geometric : wave1_ttft={g_w1_ttft:.2}ms wave2_5_ttft={g_later_ttft:.2}ms \
         distinct_wave1_done={g_terminals} mean_e2e={g_e2e:.2}ms \
         out_tok_per_s={:.2}",
        geometric.throughput.output_throughput_tok_s
    );

    assert_eq!(forced.request_counts.completed_requests, REQUEST_COUNT);
    assert_eq!(geometric.request_counts.completed_requests, REQUEST_COUNT);
    assert!(
        (g_w1_ttft - f_w1_ttft).abs() < 1e-6,
        "Wave 1 prefill TTFT should match: forced={f_w1_ttft}, geometric={g_w1_ttft}"
    );
    assert!(
        g_terminals > f_terminals,
        "geometric rates should break Wave 1 lockstep: forced={f_terminals}, geometric={g_terminals}"
    );
    assert!(
        g_later_ttft < f_later_ttft,
        "geometric rates should reduce Wave 2-5 queueing TTFT: forced={f_later_ttft}, geometric={g_later_ttft}"
    );
    // Throughput stays within 15% because expected draft acceptance (4.25) is preserved.
    let rel_tput = (geometric.throughput.output_throughput_tok_s
        - forced.throughput.output_throughput_tok_s)
        .abs()
        / forced.throughput.output_throughput_tok_s;
    assert!(
        rel_tput < 0.15,
        "output throughput should stay close under equal expected acceptance: \
         forced={:.2}, geometric={:.2}",
        forced.throughput.output_throughput_tok_s,
        geometric.throughput.output_throughput_tok_s
    );
}
