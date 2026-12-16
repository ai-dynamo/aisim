// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0
// Tests of the vLLM main 5a6706eb row of the grouped rule table
// (5a6706eb7264f6906bc32e39863abf7625d59605). See THIRD_PARTY_NOTICES.md.

//! A synthetic grouped cache with 512-token attention blocks, four state
//! groups with one running block each, and a 16-token prefix hash unit.

use uuid::Uuid;

use crate::engine::common::protocols::{DirectRequest, MockEngineArgs};
use crate::engine::kv_manager::VLLM_MAIN_5A6706EB;
use crate::perfmodel::{FpmCacheGroup, FpmCacheKind};

use super::core::VllmCore;

const PAGE: u64 = 2_097_152;

fn groups() -> Vec<FpmCacheGroup> {
    let group = |name: &str, kind| FpmCacheGroup {
        name: name.into(),
        kind,
        num_layers: 1,
        block_size_tokens: 512,
        page_size_bytes: PAGE,
        sliding_window: None,
        blocks_per_request: (kind == FpmCacheKind::State).then_some(1),
        prefix_cacheable: Some(true),
        transfer_bytes_per_block: None,
        prefill_checkpoint_blocks: (kind == FpmCacheKind::State).then_some(0),
        prefill_checkpoint_alignment: None,
    };
    let mut groups = vec![group("attention", FpmCacheKind::Attention)];
    groups.extend((0..4).map(|i| group(&format!("state_{i}"), FpmCacheKind::State)));
    groups
}

fn core(version: &str, budget: usize) -> VllmCore {
    VllmCore::new(
        MockEngineArgs::builder()
            .block_size(512)
            .num_gpu_blocks(1)
            .max_num_batched_tokens(Some(budget))
            .max_num_seqs(Some(4))
            .max_model_len(Some(16_384))
            .enable_prefix_caching(true)
            .prefix_match_unit(Some(16))
            .vllm_version(Some(version.to_string()))
            .kv_cache_groups(groups())
            .kv_cache_capacity_bytes(Some(128 * PAGE))
            .speedup_ratio(0.0)
            .build()
            .unwrap(),
    )
}

fn submit(core: &mut VllmCore, id: u128, tokens: Vec<u32>, outputs: Vec<u32>) {
    core.receive(DirectRequest {
        uuid: Some(Uuid::from_u128(id)),
        tokens,
        max_output_tokens: outputs.len(),
        output_token_ids: Some(outputs),
        ..Default::default()
    });
}

/// Run until the core drains. Returns the cached tokens of `id` at its
/// admission and its computed tokens after each pass of its prefill.
fn run(core: &mut VllmCore, id: u128, now_ms: &mut f64) -> (usize, Vec<usize>) {
    let uuid = Uuid::from_u128(id);
    let prompt = core.state.requests[&uuid].sequence.num_input_tokens();
    let (mut cached, mut progress) = (None, Vec::new());
    for _ in 0..10_000 {
        let pass = core.try_execute_hidden_pass(*now_ms).unwrap();
        *now_ms = now_ms.max(pass.end_ms) + 1.0;
        core.complete_engine_boundary(*now_ms);
        if let Some(admission) = pass.admissions.iter().find(|a| a.uuid == uuid) {
            cached = Some(admission.reused_input_tokens);
        }
        if let Some(request) = core.state.requests.get(&uuid)
            && cached.is_some()
            && progress.last().is_none_or(|&last| last < prompt)
        {
            progress.push(request.num_computed_tokens);
        }
        if core.is_drained() {
            return (cached.unwrap(), progress);
        }
    }
    panic!("the core did not drain");
}

fn tokens(seed: u32, len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| seed * 100_000 + i).collect()
}

#[test]
fn main_profile_splits_a_fresh_prompt_at_the_last_block_boundary_and_its_tail() {
    // A 4,096-token prompt with an 8,192-token budget runs 3,584 tokens
    // first on this row. `_mamba_block_aligned_split`
    // stops at the last 512-token boundary before the end, then at the
    // prompt's partial tail, the last 16-token boundary before the end, so
    // that the recurrent state is cached at both.
    for (budget, progress) in [
        (8192, vec![3584, 4080, 4096]),
        (2048, vec![2048, 3584, 4080, 4096]),
    ] {
        let mut core = core(VLLM_MAIN_5A6706EB, budget);
        submit(&mut core, 1, tokens(1, 4096), vec![7, 8]);
        let (cached, steps) = run(&mut core, 1, &mut 0.0);
        assert_eq!((cached, steps), (0, progress), "{budget}");
    }
    // A longer prompt hits the state kept at the first prompt's end, on the
    // block boundary 4,096. Its prefill stops at the last block boundary and
    // at the tail of the longer prompt.
    let mut core = core(VLLM_MAIN_5A6706EB, 8192);
    submit(&mut core, 1, tokens(1, 4096), vec![7]);
    let mut now_ms = 0.0;
    run(&mut core, 1, &mut now_ms);
    let mut longer = tokens(1, 4096);
    longer.extend(tokens(2, 1000));
    submit(&mut core, 2, longer, vec![7, 8]);
    assert_eq!(
        run(&mut core, 2, &mut now_ms),
        (4096, vec![4608, 5088, 5096])
    );
}

/// A first turn of `prompt` tokens that decodes `outputs` tokens, then a
/// second turn that repeats both and adds 64 tokens. Returns the second
/// turn's cached tokens.
fn second_turn_hit(version: &str, prompt: usize, outputs: usize) -> usize {
    let mut core = core(version, 8192);
    let first = tokens(1, prompt);
    let generated = tokens(3, outputs);
    submit(&mut core, 1, first.clone(), generated.clone());
    let mut now_ms = 0.0;
    run(&mut core, 1, &mut now_ms);
    let mut next = first;
    next.extend(&generated);
    next.extend(tokens(4, 64));
    submit(&mut core, 2, next, vec![7]);
    run(&mut core, 2, &mut now_ms).0
}

#[test]
fn main_profile_keeps_the_latest_decode_state_past_the_prompt() {
    // The first turn decodes past 1,024 and 1,536. vLLM main holds the GDP
    // state at the latest boundary of the scheduler block that decode
    // crossed and caches it when it frees the request
    // (`MambaManager.cache_blocks_on_free`), so the next turn resumes at
    // 1,536. vLLM 0.33.0 keeps no decode state: the next turn resumes at 592,
    // the first prompt's partial tail.
    assert_eq!(second_turn_hit(VLLM_MAIN_5A6706EB, 600, 1000), 1536);
    assert_eq!(second_turn_hit("0.33.0", 600, 1000), 592);
    // A decode that crosses no boundary past the prompt's block keeps
    // nothing more.
    assert_eq!(second_turn_hit(VLLM_MAIN_5A6706EB, 600, 300), 592);
    // The last forward of 600 + 425 tokens computes through 1,024 and samples
    // the last token, so no later step crosses the boundary. vLLM caches the
    // running state block on free from the processed count.
    assert_eq!(second_turn_hit(VLLM_MAIN_5A6706EB, 600, 425), 1024);
}

#[test]
fn main_profile_keeps_the_state_at_a_prompt_end_on_a_block_boundary() {
    // A 1,024-token prompt ends on a block boundary. vLLM main keeps the
    // state there, a reachable boundary of the next turn
    // (`replay_boundaries`). vLLM 0.33.0 keeps the partial tail at 1,008.
    assert_eq!(second_turn_hit(VLLM_MAIN_5A6706EB, 1024, 1), 1024);
    assert_eq!(second_turn_hit("0.33.0", 1024, 1), 1008);
}

#[test]
fn main_profile_split_chunks_wait_for_the_prefill_cadence() {
    // With `prefill_schedule_interval: 4` and a decode running, each chunk of
    // the split prompt runs on a cadence step of the wave only: the split
    // adds whole steps of prefill latency.
    let mut core = core(VLLM_MAIN_5A6706EB, 8192);
    core.args.prefill_schedule_interval = 4;
    submit(&mut core, 1, tokens(1, 64), tokens(3, 200));
    let uuid = Uuid::from_u128(2);
    let mut chunks = Vec::new();
    let mut now_ms = 0.0;
    for wave_step in 0..64 {
        if wave_step == 2 {
            submit(&mut core, 2, tokens(2, 4096), vec![7, 8]);
        }
        core.prepare_group_pass(wave_step, 2);
        let before = core
            .state
            .requests
            .get(&uuid)
            .map_or(0, |request| request.num_computed_tokens);
        let pass = core.try_execute_hidden_pass(now_ms).unwrap();
        now_ms = now_ms.max(pass.end_ms) + 1.0;
        core.complete_engine_boundary(now_ms);
        let after = core
            .state
            .requests
            .get(&uuid)
            .map_or(0, |request| request.num_computed_tokens);
        if after != before && before < 4096 {
            chunks.push((wave_step, after));
        }
    }
    assert_eq!(chunks, [(4, 3584), (8, 4080), (12, 4096)]);
}

/// A prefill rank at 1 GB/s. Each state group uses `state_bytes` for its
/// connector payload, or the page size when `None`.
fn prefill_core(state_bytes: Option<u64>) -> VllmCore {
    let mut groups = groups();
    for group in &mut groups[1..] {
        group.transfer_bytes_per_block = state_bytes;
    }
    VllmCore::new(
        MockEngineArgs::builder()
            .block_size(512)
            .num_gpu_blocks(1)
            .max_num_batched_tokens(Some(8192))
            .max_num_seqs(Some(4))
            .max_model_len(Some(16_384))
            .enable_prefix_caching(true)
            .prefix_match_unit(Some(16))
            .vllm_version(Some(VLLM_MAIN_5A6706EB.to_string()))
            .worker_type(crate::engine::common::protocols::WorkerType::Prefill)
            .kv_transfer_bandwidth(Some(1.0))
            .kv_transfer_timing_mode(
                crate::engine::common::protocols::KvTransferTimingMode::FullPrompt,
            )
            .kv_cache_groups(groups)
            .kv_cache_capacity_bytes(Some(128 * PAGE))
            .speedup_ratio(0.0)
            .build()
            .unwrap(),
    )
}

fn held_payload(core: &mut VllmCore, prompt: usize) -> usize {
    let handoff_id = crate::engine::HandoffId::new(Uuid::from_u128(77));
    core.apply_command(
        crate::engine::scheduler::SchedulerCommand::SubmitHandoffPrefill {
            handoff_id,
            request: DirectRequest {
                uuid: Some(Uuid::from_u128(76)),
                tokens: tokens(5, prompt),
                max_output_tokens: 1,
                ..Default::default()
            },
        },
    )
    .unwrap();
    for _ in 0..16 {
        let pass = core.try_execute_hidden_pass(0.0).unwrap();
        if let Some(timing) = pass.lifecycle_events.iter().find_map(|event| match event {
            crate::engine::scheduler::SchedulerLifecycleEvent::SourceHeld {
                transfer_timing,
                ..
            } => Some(*transfer_timing),
            _ => None,
        }) {
            return timing.full_prompt_tokens;
        }
    }
    panic!("the source must be held");
}

#[test]
fn main_profile_pd_source_moves_its_attention_blocks_and_one_block_per_state_group() {
    // A 4,097-token prompt: the prefill computes 4,096 tokens (one token of
    // backoff for the Mamba state), eight 512-token attention blocks and
    // one running block for each of the four state groups.
    // Each group moves a full page when no override is set.
    assert_eq!(
        held_payload(&mut prefill_core(None), 4097),
        (8 + 4) * PAGE as usize
    );
    // A smaller payload override excludes padding from each state block.
    assert_eq!(
        held_payload(&mut prefill_core(Some(1_572_864)), 4097),
        8 * PAGE as usize + 4 * 1_572_864
    );
}

fn core_with_pages(pages: u64) -> VllmCore {
    VllmCore::new(
        MockEngineArgs::builder()
            .block_size(512)
            .num_gpu_blocks(1)
            .max_num_batched_tokens(Some(8192))
            .max_num_seqs(Some(4))
            .max_model_len(Some(16_384))
            .enable_prefix_caching(true)
            .prefix_match_unit(Some(16))
            .vllm_version(Some(VLLM_MAIN_5A6706EB.to_string()))
            .kv_cache_groups(groups())
            .kv_cache_capacity_bytes(Some(pages * PAGE))
            .speedup_ratio(0.0)
            .build()
            .unwrap(),
    )
}

#[test]
fn main_profile_pressure_preemption_keeps_the_resume_state_of_its_victim() {
    // On a 22-page pool, a 1,024-token request that decodes 600 tokens runs
    // beside a synchronous request with a 600-token prompt. When the first
    // needs a block, the scheduler preempts the second, not yet scheduled in
    // that step, after it computed 1,112 tokens. Its decode crossed the
    // 1,024 boundary, so vLLM caches the recurrent state there when it frees the
    // request. The first request finishes soon after, and the re-admission
    // hits 1,024 tokens.
    let mut core = core_with_pages(22);
    submit(&mut core, 2, tokens(2, 1024), tokens(4, 600));
    submit(&mut core, 1, tokens(1, 600), tokens(3, 1000));
    let uuid = Uuid::from_u128(1);
    let mut now_ms = 0.0;
    let (mut preempted_at, mut hit) = (None, None);
    for _ in 0..10_000 {
        let before = core.state.requests[&uuid].num_computed_tokens;
        let pass = core.try_execute_hidden_pass(now_ms).unwrap();
        now_ms = now_ms.max(pass.end_ms) + 1.0;
        core.complete_engine_boundary(now_ms);
        let request = &core.state.requests[&uuid];
        if preempted_at.is_none() && request.num_preemptions == 1 {
            preempted_at = Some(before);
        }
        if preempted_at.is_some() && pass.admissions.iter().any(|a| a.uuid == uuid) {
            hit = request.sequence.lease.grouped_hit().map(|hit| hit.tokens);
            break;
        }
    }
    assert_eq!(preempted_at, Some(1112));
    assert_eq!(hit, Some(1024));
}

#[test]
fn main_profile_prompt_end_on_a_boundary_pins_no_decode_resume_state() {
    // A 512-token prompt decodes from the boundary 512, the block of its
    // prompt's end. vLLM caches no decode state there on free
    // (`_decode_resume_block_idx` needs a later block), so the step from
    // 512 holds no extra state block: each of the four GDP groups holds its
    // running block only, beside two attention blocks.
    let mut core = core(VLLM_MAIN_5A6706EB, 8192);
    submit(&mut core, 1, tokens(1, 512), tokens(3, 8));
    let uuid = Uuid::from_u128(1);
    let mut now_ms = 0.0;
    let mut held = Vec::new();
    for _ in 0..6 {
        let pass = core.try_execute_hidden_pass(now_ms).unwrap();
        now_ms = now_ms.max(pass.end_ms) + 1.0;
        core.complete_engine_boundary(now_ms);
        if core.state.requests[&uuid].num_computed_tokens > 513 {
            held.push(core.kv_manager.num_active_blocks());
        }
    }
    assert!(!held.is_empty());
    assert!(held.iter().all(|&blocks| blocks == 6), "{held:?}");
}

/// The G2 blocks resident after a request of a 600-token prompt that decodes
/// `outputs` tokens frees, and another request's pass stores its blocks.
fn g2_blocks_after_one_request(outputs: usize) -> u64 {
    let host = crate::engine::NativeHostOffloadConfig::new(0)
        .with_capacity_gb_per_gpu(1.0)
        .with_bandwidths(1.0, 1.0);
    let mut core = VllmCore::new(
        MockEngineArgs::builder()
            .block_size(512)
            .num_gpu_blocks(1)
            .max_num_batched_tokens(Some(8192))
            .max_num_seqs(Some(4))
            .max_model_len(Some(16_384))
            .enable_prefix_caching(true)
            .prefix_match_unit(Some(16))
            .vllm_version(Some(VLLM_MAIN_5A6706EB.to_string()))
            .kv_cache_groups(groups())
            .kv_cache_capacity_bytes(Some(128 * PAGE))
            .native_host_offload(Some(host))
            .speedup_ratio(0.0)
            .build()
            .unwrap(),
    );
    submit(&mut core, 1, tokens(1, 600), tokens(3, outputs));
    let mut now_ms = 0.0;
    run(&mut core, 1, &mut now_ms);
    // The next request's pass submits the next G2 store.
    submit(&mut core, 2, tokens(5, 600), vec![7]);
    run(&mut core, 2, &mut now_ms);
    while let Some(deadline) = core.next_internal_deadline_ms() {
        now_ms = now_ms.max(deadline);
        core.process_internal_work(now_ms);
    }
    core.grouped_g2
        .as_ref()
        .unwrap()
        .per_rank_cache_metrics()
        .resident_blocks
}

#[test]
fn main_profile_decode_resume_state_stays_out_of_g2() {
    // A request that decodes past 1,536 caches its recurrent state there in G1 on
    // free. vLLM's offloading connector stores prompt blocks only, so G2
    // holds the same blocks as after a decode that keeps no state.
    assert_eq!(
        g2_blocks_after_one_request(1000),
        g2_blocks_after_one_request(10)
    );
}

#[test]
fn main_profile_resume_state_keeps_the_decode_fast_path() {
    // After decode crosses 1,024, each GDP group holds its resume state
    // there beside its running block. The decode steps up to the next
    // boundary still change no block, so the lease skips their allocation
    // and finalization until its attention group reaches 1,536.
    let mut core = core(VLLM_MAIN_5A6706EB, 8192);
    submit(&mut core, 1, tokens(1, 600), tokens(3, 1000));
    let uuid = Uuid::from_u128(1);
    let mut now_ms = 0.0;
    while core.state.requests[&uuid].num_computed_tokens < 1100 {
        let pass = core.try_execute_hidden_pass(now_ms).unwrap();
        now_ms = now_ms.max(pass.end_ms) + 1.0;
        core.complete_engine_boundary(now_ms);
    }
    let quiet_until = core.state.requests[&uuid]
        .sequence
        .lease
        .grouped_quiet_until();
    assert_eq!(quiet_until, Some(1536));
}
