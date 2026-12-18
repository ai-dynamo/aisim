// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! G2 of a grouped prefix cache: stores of published blocks, restores that
//! need every cacheable group, and a pool shared by two ranks.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use uuid::Uuid;

use crate::engine::NativeHostOffloadConfig;
use crate::engine::common::protocols::{DirectRequest, MockEngineArgs};
use crate::engine::host_offload::{
    G2Binding, HostBlockKey, HostOffloadObservation, HostOffloadObservationData,
    HostOffloadObserver,
};
use crate::perfmodel::{FpmCacheGroup, FpmCacheKind};

use super::core::VllmCore;

const PAGE: u64 = 1_000_000;

fn attention(name: &str) -> FpmCacheGroup {
    FpmCacheGroup {
        name: name.into(),
        kind: FpmCacheKind::Attention,
        num_layers: 1,
        block_size_tokens: 32,
        page_size_bytes: PAGE,
        sliding_window: None,
        blocks_per_request: None,
        prefix_cacheable: Some(true),
        transfer_bytes_per_block: Some(PAGE),
        prefill_checkpoint_blocks: None,
        prefill_checkpoint_alignment: None,
    }
}

/// A KV group, an indexer group and a recurrent state checkpointed at block
/// boundaries, as a hybrid model of vLLM 0.35.0 in align mode.
fn groups() -> Vec<FpmCacheGroup> {
    let mut state = attention("state");
    state.kind = FpmCacheKind::State;
    state.blocks_per_request = Some(1);
    state.prefill_checkpoint_blocks = Some(0);
    vec![attention("kv"), attention("indexer"), state]
}

fn args(pages: u64, host: Option<NativeHostOffloadConfig>) -> MockEngineArgs {
    args_with_groups(pages, host, groups())
}

fn args_with_groups(
    pages: u64,
    host: Option<NativeHostOffloadConfig>,
    groups: Vec<FpmCacheGroup>,
) -> MockEngineArgs {
    MockEngineArgs::builder()
        .block_size(32)
        .num_gpu_blocks(1)
        .max_num_batched_tokens(Some(512))
        .max_num_seqs(Some(4))
        .max_model_len(Some(160))
        .enable_prefix_caching(true)
        .prefix_match_unit(Some(16))
        .vllm_version(Some("0.35.0".to_string()))
        .kv_cache_groups(groups)
        .kv_cache_capacity_bytes(Some(pages * PAGE))
        .native_host_offload(host)
        .speedup_ratio(0.0)
        .build()
        .unwrap()
}

fn submit(core: &mut VllmCore, id: u128, tokens: Vec<u32>) {
    submit_with_output(core, id, tokens, 1);
}

fn submit_with_output(core: &mut VllmCore, id: u128, tokens: Vec<u32>, output: usize) {
    core.receive(DirectRequest {
        uuid: Some(Uuid::from_u128(id)),
        tokens,
        max_output_tokens: output,
        ..Default::default()
    });
}

/// Run passes of a two-rank attention-DP group's waves and G2 transfers
/// until the core drains. Returns the cached tokens and the wave step of
/// every admission, and the time the core drained at.
fn drain_waves(core: &mut VllmCore, mut now_ms: f64) -> (Vec<(Uuid, usize, u64)>, f64) {
    let mut admissions = Vec::new();
    let mut wave_step = 0;
    for _ in 0..1_000 {
        if core.is_ready() {
            core.prepare_group_pass(wave_step, 2);
            let pass = core.try_execute_hidden_pass(now_ms).unwrap();
            assert!(pass.output_signals.iter().all(|output| !output.rejected));
            admissions.extend(
                pass.admissions
                    .iter()
                    .map(|a| (a.uuid, a.reused_input_tokens, wave_step)),
            );
            wave_step += 1;
            now_ms = now_ms.max(pass.end_ms);
            core.complete_engine_boundary(now_ms);
            // Replay moves to its next event after a pass that ran nothing.
            if pass.output_signals.is_empty()
                && pass.admissions.is_empty()
                && let Some(deadline) = core.next_internal_deadline_ms()
            {
                now_ms = now_ms.max(deadline);
                core.process_internal_work(now_ms);
            }
        } else if let Some(deadline) = core.next_internal_deadline_ms() {
            now_ms = now_ms.max(deadline);
            core.process_internal_work(now_ms);
        } else if core.is_drained() {
            return (admissions, now_ms);
        } else {
            panic!("the core is stuck");
        }
    }
    panic!("the core did not drain");
}

fn drain(core: &mut VllmCore, now_ms: f64) -> (Vec<(Uuid, usize)>, f64) {
    let (admissions, now_ms) = drain_waves(core, now_ms);
    let admissions = admissions
        .into_iter()
        .map(|(uuid, cached, _)| (uuid, cached));
    (admissions.collect(), now_ms)
}

fn prompt(seed: u32, len: u32) -> Vec<u32> {
    (0..len).map(|i| seed * 10_000 + i).collect()
}

/// Prefill `shared` on a 16-page G1, push it out of G1 with three other
/// prompts, then send `shared` extended by 20 tokens. Returns the cached
/// tokens of the last request.
fn resend_after_eviction(host: Option<NativeHostOffloadConfig>, shared: &[u32]) -> usize {
    let mut core = VllmCore::new(args(16, host));
    submit(&mut core, 1, shared.to_vec());
    let (_, mut now_ms) = drain(&mut core, 0.0);
    for id in 2..5 {
        submit(&mut core, id, prompt(id as u32, 120));
        now_ms = drain(&mut core, now_ms).1;
    }
    let mut extended = shared.to_vec();
    extended.extend(prompt(9, 20));
    submit(&mut core, 5, extended);
    let (admissions, _) = drain(&mut core, now_ms);
    admissions
        .into_iter()
        .find(|(uuid, _)| *uuid == Uuid::from_u128(5))
        .unwrap()
        .1
}

#[test]
fn grouped_g2_restores_an_evicted_prefix_with_every_group() {
    let shared = prompt(1, 100);
    // Without G2 the fillers evict the prefix from the 16-page G1.
    assert_eq!(resend_after_eviction(None, &shared), 0);
    // G2 restores the KV and indexer blocks to 96 and the state at 96, the
    // last block boundary before the end of the first prompt, which vLLM
    // keeps in align mode.
    let host = NativeHostOffloadConfig::new(64).with_bandwidths(1.0, 1.0);
    assert_eq!(resend_after_eviction(Some(host), &shared), 96);
}

#[test]
fn grouped_g2_restores_a_partial_tail_at_the_hash_block() {
    // A 120-token prompt ends inside its fourth block. G1 publishes the KV
    // and indexer tail and the state at 112, the last hash boundary before
    // the end, and G2 restores the hit there.
    let shared = prompt(1, 120);
    let host = NativeHostOffloadConfig::new(64).with_bandwidths(1.0, 1.0);
    assert_eq!(resend_after_eviction(Some(host), &shared), 112);
}

#[test]
fn grouped_g2_drops_a_store_cohort_that_does_not_fit() {
    // A one-block pool cannot take a pass's blocks and states together, and
    // drops the cohort whole: nothing is restored.
    let shared = prompt(1, 100);
    let tiny = NativeHostOffloadConfig::new(1).with_bandwidths(1.0, 1.0);
    assert_eq!(resend_after_eviction(Some(tiny), &shared), 0);
}

#[test]
fn grouped_g2_load_time_follows_the_restored_pages_and_bandwidth() {
    // The restore loads the pages that G1 lacks, at most three KV, three
    // indexer blocks and one state, 1 MB each at 1 GB/s: 1 ms per page.
    let shared = prompt(1, 100);
    let host = NativeHostOffloadConfig::new(64).with_bandwidths(0.0, 1.0);
    let mut core = VllmCore::new(args(16, Some(host)));
    submit(&mut core, 1, shared.clone());
    let (_, mut now_ms) = drain(&mut core, 0.0);
    for id in 2..5 {
        submit(&mut core, id, prompt(id as u32, 120));
        now_ms = drain(&mut core, now_ms).1;
    }
    let mut extended = shared;
    extended.extend(prompt(9, 20));
    submit(&mut core, 5, extended);
    let pass = core.try_execute_hidden_pass(now_ms).unwrap();
    assert!(pass.admissions.is_empty(), "the request waits for its load");
    let load_ms = core.next_internal_deadline_ms().unwrap() - now_ms;
    assert!(
        (1.0..=7.0).contains(&load_ms) && load_ms.fract() == 0.0,
        "{load_ms}"
    );
}

#[test]
fn grouped_g2_cluster_shared_pool_serves_a_peer_rank() {
    let binding = G2Binding {
        registry: Arc::default(),
        tensor_parallel_size: 1,
    };
    let host = NativeHostOffloadConfig::new(0)
        .with_capacity_gb_per_gpu(0.032)
        .cluster_shared("hybrid")
        .with_bandwidths(1.0, 1.0);
    let rank = |dp_rank| {
        VllmCore::new_with_worker_rank(
            args(16, Some(host.clone())),
            0,
            dp_rank,
            0,
            false,
            Some(&binding),
        )
        .unwrap()
    };
    let (mut first, mut second) = (rank(0), rank(1));
    // Each rank adds 32 pages of 1 MB.
    assert_eq!(binding.registry.occupancy().unwrap().0, 64);
    let shared = prompt(1, 120);
    submit(&mut first, 1, shared.clone());
    let (_, now_ms) = drain(&mut first, 0.0);
    let mut extended = shared;
    extended.extend(prompt(9, 20));
    submit(&mut second, 2, extended);
    let (admissions, _) = drain(&mut second, now_ms);
    // The peer finds the partial tail that the first rank published.
    assert_eq!(admissions, [(Uuid::from_u128(2), 112)]);
}

#[test]
fn grouped_g2_rejects_a_peer_with_different_group_order() {
    let binding = G2Binding {
        registry: Arc::default(),
        tensor_parallel_size: 1,
    };
    let host = NativeHostOffloadConfig::new(32).cluster_shared("hybrid");
    let first = args(16, Some(host));
    let mut second = first.clone();
    second.kv_cache_groups.swap(0, 1);
    let _first = VllmCore::new_with_worker_rank(first, 0, 0, 0, false, Some(&binding)).unwrap();
    let result = VllmCore::new_with_worker_rank(second, 0, 1, 0, false, Some(&binding));
    assert!(
        result
            .err()
            .unwrap()
            .to_string()
            .contains("participants are incompatible")
    );
}

#[test]
fn grouped_g2_two_restores_on_one_rank_both_finish() {
    // A restores a short prefix of a long prompt and B a long prefix of a
    // short prompt on a 16-page G1. Started together, B's restore would
    // leave too little room for the rest of A's prompt, and A, first in
    // line, would wait without end for room that only B's admission frees.
    // B's restore waits until the rest of A's prompt fits beside it.
    let host = NativeHostOffloadConfig::new(64).with_bandwidths(1.0, 1.0);
    let mut core = VllmCore::new(args(16, Some(host)));
    let (a, b) = (prompt(1, 40), prompt(2, 100));
    submit(&mut core, 1, a.clone());
    let (_, mut now_ms) = drain(&mut core, 0.0);
    submit(&mut core, 2, b.clone());
    now_ms = drain(&mut core, now_ms).1;
    for id in 3..6 {
        submit(&mut core, id, prompt(id as u32, 120));
        now_ms = drain(&mut core, now_ms).1;
    }
    let mut a = a;
    a.extend(prompt(8, 110));
    let mut b = b;
    b.extend(prompt(9, 20));
    submit(&mut core, 10, a);
    submit(&mut core, 11, b);
    let (admissions, _) = drain(&mut core, now_ms);
    assert_eq!(
        admissions,
        [(Uuid::from_u128(11), 0), (Uuid::from_u128(10), 32)]
    );
}

#[test]
fn grouped_g2_starts_no_restore_after_the_running_batch_takes_the_budget() {
    // vLLM asks its connector only while the pass has token budget left. A
    // 64-token prefill takes the whole budget of 16 tokens in each pass, so
    // the waiting request starts its restore only once that prefill ends.
    let host = NativeHostOffloadConfig::new(64).with_bandwidths(1.0, 1.0);
    let mut args = args(16, Some(host));
    args.max_num_batched_tokens = Some(16);
    let mut core = VllmCore::new(args);
    let shared = prompt(1, 100);
    submit(&mut core, 1, shared.clone());
    let (_, mut now_ms) = drain(&mut core, 0.0);
    for id in 2..5 {
        submit(&mut core, id, prompt(id as u32, 120));
        now_ms = drain(&mut core, now_ms).1;
    }
    let (running, waiting) = (Uuid::from_u128(20), Uuid::from_u128(21));
    submit(&mut core, 20, prompt(20, 64));
    let mut extended = shared;
    extended.extend(prompt(9, 20));
    let output = core.try_execute_hidden_pass(now_ms).unwrap();
    now_ms = now_ms.max(output.end_ms);
    core.complete_engine_boundary(now_ms);
    submit(&mut core, 21, extended);
    let output = core.try_execute_hidden_pass(now_ms).unwrap();
    assert_eq!(core.state.requests[&running].num_computed_tokens, 32);
    assert_eq!(core.grouped_g2.as_ref().unwrap().loads_in_flight(), 0);
    now_ms = now_ms.max(output.end_ms);
    core.complete_engine_boundary(now_ms);
    let (admissions, _) = drain(&mut core, now_ms);
    assert_eq!(admissions, [(waiting, 96)]);
}

#[test]
fn grouped_g2_key_index_holds_only_the_keys_that_the_pool_holds() {
    // Twenty prompts of 120 tokens publish partial tails at 112. A 12-page
    // pool takes one prompt's cohort at a time and evicts the one before, and
    // a 1-page pool refuses every cohort: the index forgets evicted keys and
    // never learns refused ones.
    for (pages, bound) in [(12, 12), (1, 0)] {
        let host = NativeHostOffloadConfig::new(pages).with_bandwidths(1.0, 1.0);
        let mut core = VllmCore::new(args(16, Some(host)));
        let mut now_ms = 0.0;
        for id in 1..=20 {
            submit(&mut core, id, prompt(id as u32, 120));
            now_ms = drain(&mut core, now_ms).1;
        }
        let indexed = core.grouped_g2.as_ref().unwrap().indexed_keys();
        assert!(
            indexed <= bound && (indexed > 0) == (bound > 0),
            "{pages} pages: {indexed} keys"
        );
    }
}

#[test]
fn grouped_g2_restore_holds_the_copy_that_g1_gained_during_its_load() {
    // A and B share a prefix that only G2 holds. A restores it, and B, whose
    // restore does not fit beside A's, computes the prefix cold during A's
    // load and publishes it in G1. A's landed blocks then hold G1's copies,
    // so A's lookup finds the blocks it holds. Before, A held hidden copies
    // and counted the visible ones again, and waited without end once B was
    // preempted.
    let host = NativeHostOffloadConfig::new(64).with_bandwidths(1.0, 1.0);
    let mut core = VllmCore::new(args(16, Some(host)));
    let shared = prompt(1, 100);
    submit(&mut core, 1, shared.clone());
    let (_, mut now_ms) = drain(&mut core, 0.0);
    submit(&mut core, 2, prompt(2, 100));
    now_ms = drain(&mut core, now_ms).1;
    for id in 3..6 {
        submit(&mut core, id, prompt(id as u32, 120));
        now_ms = drain(&mut core, now_ms).1;
    }
    for (id, seed) in [(10, 20), (11, 21)] {
        let mut tokens = shared.clone();
        tokens.extend(prompt(seed, 20));
        submit(&mut core, id, tokens);
    }
    let (admissions, _) = drain(&mut core, now_ms);
    assert!(
        admissions.contains(&(Uuid::from_u128(10), 96)),
        "{admissions:?}"
    );
}

#[test]
fn grouped_g2_owner_first_admits_a_landed_owner_once() {
    // A 400-token chunked prefill takes six pages a pass. X waits behind Y's
    // load of their shared prefix, so it queues among the restores, ahead
    // of L. When Y and L land, Y is admitted and X waits for room, so L, a
    // landed owner behind it, goes first. With budget left, the next owner
    // search must skip L: it left the queue on its admission.
    let host = NativeHostOffloadConfig::new(200).with_bandwidths(1.0, 1.0);
    let mut args = args(37, Some(host));
    args.max_model_len = Some(512);
    args.max_num_batched_tokens = Some(120);
    let mut core = VllmCore::new(args);
    let (p1, p2) = (prompt(1, 100), prompt(2, 40));
    let mut now_ms = 0.0;
    for (id, tokens) in [(1, p1.clone()), (2, p2.clone())] {
        submit(&mut core, id, tokens);
        now_ms = drain(&mut core, now_ms).1;
    }
    for id in 3..9 {
        submit(&mut core, id, prompt(id as u32, 120));
        now_ms = drain(&mut core, now_ms).1;
    }
    submit(&mut core, 20, prompt(20, 400));
    let pass = core.try_execute_hidden_pass(now_ms).unwrap();
    now_ms = now_ms.max(pass.end_ms);
    core.complete_engine_boundary(now_ms);
    let with = |tokens: &[u32], seed, extra| {
        let mut tokens = tokens.to_vec();
        tokens.extend(prompt(seed, extra));
        tokens
    };
    submit(&mut core, 10, with(&p1, 21, 4));
    submit(&mut core, 11, with(&p1, 22, 50));
    submit(&mut core, 12, with(&p2, 23, 20));
    let (admissions, _) = drain(&mut core, now_ms);
    let owner = Uuid::from_u128(12);
    assert_eq!(
        admissions.iter().filter(|(uuid, _)| *uuid == owner).count(),
        1,
        "{admissions:?}"
    );
    assert!(admissions.contains(&(owner, 32)), "{admissions:?}");
}

#[test]
fn grouped_g2_restore_keeps_the_tail_place_that_a_peer_evicts_before_delivery() {
    // Rank 1 restores a partial tail at 112 from a shared pool. Before rank 1
    // takes the completed copy, rank 0 passes the copy's end and stores
    // other prompts that evict the restored keys. The restore read where the
    // tail lies in its block when it started, so G1 still finds it there.
    let binding = G2Binding {
        registry: Arc::default(),
        tensor_parallel_size: 1,
    };
    let host = NativeHostOffloadConfig::new(0)
        .with_capacity_gb_per_gpu(0.016)
        .cluster_shared("hybrid")
        .with_bandwidths(1.0, 1.0);
    let rank = |dp_rank| {
        VllmCore::new_with_worker_rank(
            args(16, Some(host.clone())),
            0,
            dp_rank,
            0,
            false,
            Some(&binding),
        )
        .unwrap()
    };
    let (mut first, mut second) = (rank(0), rank(1));
    let shared = prompt(1, 120);
    submit(&mut first, 1, shared.clone());
    let (_, mut now_ms) = drain(&mut first, 0.0);
    let mut extended = shared;
    extended.extend(prompt(9, 20));
    submit(&mut second, 2, extended);
    let pass = second.try_execute_hidden_pass(now_ms).unwrap();
    assert!(pass.admissions.is_empty(), "the request waits for its load");
    second.complete_engine_boundary(now_ms);
    let landed_at = second.next_internal_deadline_ms().unwrap();
    for id in 3..9 {
        submit(&mut first, id, prompt(id as u32, 120));
        now_ms = drain(&mut first, now_ms.max(landed_at)).1;
    }
    let (admissions, _) = drain(&mut second, now_ms);
    assert_eq!(admissions, [(Uuid::from_u128(2), 112)]);
}

#[test]
fn grouped_g2_landed_restore_wakes_its_request_after_an_early_peer_progress() {
    // Rank 1 restores a prefix from a shared pool. Rank 0 advances the pool
    // past the copy's end first, and rank 1 observes that progress before
    // its own delivery: its request retries, finds the load in flight and
    // sleeps again. The delivery alone must then wake it.
    let binding = G2Binding {
        registry: Arc::default(),
        tensor_parallel_size: 1,
    };
    let host = NativeHostOffloadConfig::new(0)
        .with_capacity_gb_per_gpu(0.032)
        .cluster_shared("hybrid")
        .with_bandwidths(1.0, 1.0);
    let rank = |dp_rank| {
        VllmCore::new_with_worker_rank(
            args(16, Some(host.clone())),
            0,
            dp_rank,
            0,
            false,
            Some(&binding),
        )
        .unwrap()
    };
    let (mut first, mut second) = (rank(0), rank(1));
    let shared = prompt(1, 120);
    submit(&mut first, 1, shared.clone());
    let (_, now_ms) = drain(&mut first, 0.0);
    let mut extended = shared;
    extended.extend(prompt(9, 20));
    submit(&mut second, 2, extended);
    let pass = second.try_execute_hidden_pass(now_ms).unwrap();
    assert!(pass.admissions.is_empty(), "the request waits for its load");
    second.complete_engine_boundary(now_ms);
    let landed_at = second.next_internal_deadline_ms().unwrap();
    assert!(landed_at > now_ms);
    first.process_internal_work(landed_at + 1.0);
    let early = now_ms + (landed_at - now_ms) / 2.0;
    second.process_internal_work(early);
    if second.is_ready() {
        let pass = second.try_execute_hidden_pass(early).unwrap();
        assert!(pass.admissions.is_empty(), "the load is still in flight");
        second.complete_engine_boundary(early);
    }
    let (admissions, _) = drain(&mut second, early);
    assert_eq!(admissions, [(Uuid::from_u128(2), 112)]);
}

#[test]
fn grouped_g2_store_holds_only_the_blocks_it_copies() {
    // A restore lands the evicted prefix in G1, which publishes its keys
    // again. G2 already holds them, so the next store copies the new blocks
    // only, and G1 holds only those for it.
    let host = NativeHostOffloadConfig::new(64).with_bandwidths(1.0, 1.0);
    let mut core = VllmCore::new(args(16, Some(host)));
    let shared = prompt(1, 120);
    submit(&mut core, 1, shared.clone());
    let (_, mut now_ms) = drain(&mut core, 0.0);
    for id in 2..5 {
        submit(&mut core, id, prompt(id as u32, 120));
        now_ms = drain(&mut core, now_ms).1;
    }
    let mut extended = shared;
    extended.extend(prompt(9, 20));
    submit(&mut core, 5, extended);
    let mut restored = None;
    for _ in 0..1_000 {
        if core.is_drained() {
            break;
        }
        if core.is_ready() {
            let pass = core.try_execute_hidden_pass(now_ms).unwrap();
            restored = restored.or(pass.admissions.first().map(|a| a.reused_input_tokens));
            now_ms = now_ms.max(pass.end_ms);
            core.complete_engine_boundary(now_ms);
            assert!(
                core.grouped_g2
                    .as_ref()
                    .unwrap()
                    .stores_hold_only_their_copies()
            );
        } else if let Some(deadline) = core.next_internal_deadline_ms() {
            now_ms = now_ms.max(deadline);
            core.process_internal_work(now_ms);
        }
    }
    assert_eq!(restored, Some(112));
}

/// The G1 blocks cached and inactive on a full 32-page G1 after the first
/// pass over the resends `extensions` of an evicted 120-token prefix.
fn inactive_after_first_restore_pass(extensions: &[u32]) -> usize {
    let host = NativeHostOffloadConfig::new(128).with_bandwidths(1.0, 1.0);
    let mut core = VllmCore::new(args(32, Some(host)));
    let shared = prompt(1, 120);
    submit(&mut core, 1, shared.clone());
    let (_, mut now_ms) = drain(&mut core, 0.0);
    for id in 2..5 {
        submit(&mut core, id, prompt(id as u32, 120));
        now_ms = drain(&mut core, now_ms).1;
    }
    for (id, &seed) in (10..).zip(extensions) {
        let mut resend = shared.clone();
        resend.extend(prompt(seed, 20));
        submit(&mut core, id, resend);
    }
    let pass = core.try_execute_hidden_pass(now_ms).unwrap();
    assert!(pass.admissions.is_empty(), "the resends wait for the load");
    assert_eq!(core.grouped_g2.as_ref().unwrap().loads_in_flight(), 1);
    core.kv_manager
        .grouped()
        .unwrap()
        .block_pool()
        .unwrap()
        .inactive_cached_blocks()
}

#[test]
fn grouped_g2_deferred_restore_evicts_no_g1_page() {
    // Two resends of an evicted prefix: the first starts its restore, and
    // the second waits for the same keys before it reserves G1, so G1 keeps
    // the same cached pages as with the first resend alone.
    assert_eq!(
        inactive_after_first_restore_pass(&[9, 8]),
        inactive_after_first_restore_pass(&[9])
    );
}

#[test]
fn grouped_g2_cancelled_load_frees_shared_bandwidth_from_its_cancel_time() {
    // Two ranks restore equal prefixes over one shared 1 GB/s H2D link, so
    // each copy runs at half rate and lands at `t + 2k` for `k` ms of copy.
    // Rank 0 cancels its load at `t + d`, between ticks. The survivor runs at
    // half rate until then and at full rate after, landing at
    // `t + d + (k - d / 2)`, not at `t + k` as if the cancel had happened at
    // the last tick.
    let binding = G2Binding {
        registry: Arc::default(),
        tensor_parallel_size: 1,
    };
    let mut host = NativeHostOffloadConfig::new(0)
        .with_capacity_gb_per_gpu(0.064)
        .cluster_shared("hybrid")
        .with_bandwidths(1.0, 1.0);
    host.shared_h2d_bandwidth_gbps = 1.0;
    let rank = |dp_rank| {
        VllmCore::new_with_worker_rank(
            args(16, Some(host.clone())),
            0,
            dp_rank,
            0,
            false,
            Some(&binding),
        )
        .unwrap()
    };
    let (mut first, mut second) = (rank(0), rank(1));
    let (a, b) = (prompt(1, 120), prompt(2, 120));
    submit(&mut first, 1, a.clone());
    submit(&mut second, 2, b.clone());
    let t = drain(&mut first, 0.0).1.max(drain(&mut second, 0.0).1);
    // Each rank resends the other's prompt, which only G2 holds for it.
    let resend = |tokens: &[u32]| {
        let mut tokens = tokens.to_vec();
        tokens.extend(prompt(9, 20));
        tokens
    };
    submit(&mut first, 3, resend(&b));
    submit(&mut second, 4, resend(&a));
    for core in [&mut first, &mut second] {
        let pass = core.try_execute_hidden_pass(t).unwrap();
        assert!(pass.admissions.is_empty(), "the resend waits for its load");
        core.complete_engine_boundary(t);
    }
    let shared = second.next_internal_deadline_ms().unwrap();
    let k = (shared - t) / 2.0;
    assert!(k > 0.0);
    let d = k / 2.0;
    first
        .apply_command_effects_at(
            crate::engine::scheduler::SchedulerCommand::CancelRequest {
                request_id: Uuid::from_u128(3),
            },
            true,
            Some(t + d),
        )
        .unwrap();
    let landed = second.next_internal_deadline_ms().unwrap();
    assert!(
        (landed - (t + d + (k - d / 2.0))).abs() < 1e-9,
        "{landed} vs t={t} k={k}"
    );
}

/// The G2 pages stored for requests 1 and 2 after `requests` run on a
/// 32-page G1 beside a 12-page host, which holds one 120-token prompt's 10
/// pages but not two.
fn stored_pages(speedup: f64, requests: &[(u128, usize, bool)]) -> (usize, usize) {
    let host = NativeHostOffloadConfig::new(12).with_bandwidths(1.0, 1.0);
    let mut args = args(32, Some(host));
    args.speedup_ratio = speedup;
    let mut core = VllmCore::new(args);
    let mut now_ms = 0.0;
    for &(id, outputs, run_first) in requests {
        submit_with_output(&mut core, id, prompt(id as u32, 120), outputs);
        if run_first {
            let pass = core.try_execute_hidden_pass(now_ms).unwrap();
            now_ms = now_ms.max(pass.end_ms);
            core.complete_engine_boundary(now_ms);
        }
    }
    drain(&mut core, now_ms);
    let g2 = core.grouped_g2.as_ref().unwrap();
    let pages = |id| g2.stored_pages(Some(Uuid::from_u128(id)));
    (pages(1), pages(2))
}

#[test]
fn grouped_g2_offers_a_store_per_request_in_scheduler_order() {
    // Two prompts prefill in one pass. Each fits the empty G2 alone, but not
    // together. vLLM offers each request's blocks in turn and stores the 7
    // pages that the first request published in that pass; one store of
    // both requests' pages would fit neither.
    let host = NativeHostOffloadConfig::new(12).with_bandwidths(1.0, 1.0);
    let mut core = VllmCore::new(args(32, Some(host)));
    submit(&mut core, 1, prompt(1, 120));
    submit(&mut core, 2, prompt(2, 120));
    let pass = core.try_execute_hidden_pass(0.0).unwrap();
    assert_eq!(pass.admissions.len(), 2);
    core.complete_engine_boundary(pass.end_ms);
    let g2 = core.grouped_g2.as_ref().unwrap();
    assert_eq!(g2.all_stored_pages(), 7);
    assert_eq!(g2.stored_pages(Some(Uuid::from_u128(1))), 7);
}

#[test]
fn grouped_g2_retries_a_store_without_room_on_the_request_next_pass() {
    // The first request's store is in flight when the second prefills, so
    // G2 has no room for the second's blocks yet. The second request keeps
    // decoding, and once the first copy lands, its next pass stores them,
    // evicting the first prompt.
    assert_eq!(
        stored_pages(1.0, &[(1, 1, true), (2, 400, false)]),
        (10, 10)
    );
}

#[test]
fn grouped_g2_restore_waits_for_a_peer_store_in_flight() {
    // Rank 0 prefills a 120-token prompt, and its G2 store copies at 0.01
    // GB/s, 100 ms per page. Rank 1 sends the prompt extended by 20 tokens
    // while that store is in flight, which holds the blocks to 96 that the
    // prefill pass published. Its lookup keeps the pending keys, so it waits
    // for the store and restores 96 tokens, rather than prefilling from 0.
    let binding = G2Binding {
        registry: Arc::default(),
        tensor_parallel_size: 1,
    };
    let host = NativeHostOffloadConfig::new(0)
        .with_capacity_gb_per_gpu(0.032)
        .cluster_shared("hybrid")
        .with_bandwidths(0.01, 1.0);
    let rank = |dp_rank| {
        VllmCore::new_with_worker_rank(
            args(16, Some(host.clone())),
            0,
            dp_rank,
            0,
            false,
            Some(&binding),
        )
        .unwrap()
    };
    let (mut first, mut second) = (rank(0), rank(1));
    let shared = prompt(1, 120);
    submit(&mut first, 1, shared.clone());
    let pass = first.try_execute_hidden_pass(0.0).unwrap();
    assert_eq!(pass.admissions.len(), 1);
    first.complete_engine_boundary(pass.end_ms);
    let mut extended = shared;
    extended.extend(prompt(9, 20));
    submit(&mut second, 2, extended);
    let (admissions, _) = drain(&mut second, pass.end_ms);
    assert_eq!(admissions, [(Uuid::from_u128(2), 96)]);
}

#[test]
fn grouped_g2_offers_a_retry_before_a_later_request_fresh_store() {
    // On a 12-page G2, X's store is in flight when A prefills, so A's
    // blocks wait for room. After X's copy lands, B prefills in a pass that
    // also runs A, scheduled first. vLLM offers A's blocks first: A takes
    // the room, evicting X, and B's blocks wait.
    let host = NativeHostOffloadConfig::new(12).with_bandwidths(1.0, 1.0);
    let mut args = args(32, Some(host));
    args.speedup_ratio = 1.0;
    let mut core = VllmCore::new(args);
    let (a, b) = (Uuid::from_u128(2), Uuid::from_u128(3));
    let mut now_ms = 0.0;
    let step = |core: &mut VllmCore, now_ms: &mut f64| {
        if core.is_ready() {
            let pass = core.try_execute_hidden_pass(*now_ms).unwrap();
            *now_ms = now_ms.max(pass.end_ms);
            core.complete_engine_boundary(*now_ms);
        } else if let Some(deadline) = core.next_internal_deadline_ms() {
            *now_ms = now_ms.max(deadline);
            core.process_internal_work(*now_ms);
        }
    };
    submit_with_output(&mut core, 1, prompt(1, 120), 1);
    step(&mut core, &mut now_ms);
    submit_with_output(&mut core, 2, prompt(2, 120), 400);
    let waiting = (0..400).any(|_| {
        step(&mut core, &mut now_ms);
        let g2 = core.grouped_g2.as_ref().unwrap();
        g2.has_retry(a) && g2.stores_in_flight() == 0
    });
    assert!(waiting, "A's blocks wait for room after X's copy lands");
    submit_with_output(&mut core, 3, prompt(3, 120), 1);
    step(&mut core, &mut now_ms);
    let g2 = core.grouped_g2.as_ref().unwrap();
    assert_eq!(
        (g2.stored_pages(Some(a)), g2.stored_pages(Some(b))),
        (10, 0)
    );
    assert!(g2.has_retry(b));
}

#[test]
fn grouped_g2_offers_an_oversized_store_again_after_the_pool_grows() {
    // Rank 0 joins a shared pool that grows by 6 pages per rank, and its
    // prompt publishes 10 pages: more than the pool holds even empty. When
    // rank 1 joins, the pool holds 12 pages, and the request's next pass
    // stores them.
    let binding = G2Binding {
        registry: Arc::default(),
        tensor_parallel_size: 1,
    };
    let host = NativeHostOffloadConfig::new(0)
        .with_capacity_gb_per_gpu(0.006)
        .cluster_shared("hybrid")
        .with_bandwidths(1.0, 1.0);
    let rank = |dp_rank| {
        VllmCore::new_with_worker_rank(
            args(16, Some(host.clone())),
            0,
            dp_rank,
            0,
            false,
            Some(&binding),
        )
        .unwrap()
    };
    let mut first = rank(0);
    let owner = Uuid::from_u128(1);
    submit_with_output(&mut first, 1, prompt(1, 120), 40);
    let mut now_ms = 0.0;
    let mut step = |core: &mut VllmCore| {
        let pass = core.try_execute_hidden_pass(now_ms).unwrap();
        now_ms = now_ms.max(pass.end_ms) + 1.0;
        core.complete_engine_boundary(now_ms);
    };
    for _ in 0..3 {
        step(&mut first);
    }
    let stored = |core: &VllmCore| core.grouped_g2.as_ref().unwrap().stored_pages(Some(owner));
    assert_eq!(binding.registry.occupancy().unwrap().0, 6);
    assert!(first.grouped_g2.as_ref().unwrap().has_retry(owner));
    assert_eq!(stored(&first), 0);
    let _second = rank(1);
    assert_eq!(binding.registry.occupancy().unwrap().0, 12);
    step(&mut first);
    assert_eq!(stored(&first), 10);
}

#[test]
fn grouped_g2_does_not_retry_an_oversized_store_when_unrelated_g1_keys_change() {
    #[derive(Default)]
    struct OversizedStores(AtomicUsize);

    impl HostOffloadObserver for OversizedStores {
        fn record(&self, observation: HostOffloadObservation<'_>) {
            if matches!(
                observation.event,
                HostOffloadObservationData::CapacityRetry {
                    structurally_unfittable: true,
                    ..
                }
            ) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    let binding = G2Binding {
        registry: Arc::default(),
        tensor_parallel_size: 1,
    };
    let host = NativeHostOffloadConfig::new(6).cluster_shared("hybrid");
    let observer = Arc::new(OversizedStores::default());
    let mut core =
        VllmCore::new_with_worker_rank(args(32, Some(host)), 0, 0, 0, false, Some(&binding))
            .unwrap();
    core.grouped_g2
        .as_ref()
        .unwrap()
        .set_observer(observer.clone());
    let owner = Uuid::from_u128(1);
    submit_with_output(&mut core, 1, prompt(1, 120), 40);
    let mut now_ms = 0.0;
    let mut step = |core: &mut VllmCore| {
        let pass = core.try_execute_hidden_pass(now_ms).unwrap();
        now_ms = now_ms.max(pass.end_ms) + 1.0;
        core.complete_engine_boundary(now_ms);
    };
    for _ in 0..5 {
        step(&mut core);
    }

    let attempts = observer.0.load(Ordering::Relaxed);
    assert!(attempts > 0);
    assert!(core.grouped_g2.as_ref().unwrap().has_retry(owner));
    let keys = core.kv_manager.grouped_keys();
    submit(&mut core, 2, prompt(2, 48));
    step(&mut core);

    assert_ne!(core.kv_manager.grouped_keys(), keys);
    assert!(core.grouped_g2.as_ref().unwrap().has_retry(owner));
    assert_eq!(observer.0.load(Ordering::Relaxed), attempts);
}

#[test]
fn grouped_g2_stores_only_prompt_blocks_after_preemption() {
    #[derive(Default)]
    struct CompletedStores(Mutex<Vec<HostBlockKey>>);

    impl HostOffloadObserver for CompletedStores {
        fn record(&self, observation: HostOffloadObservation<'_>) {
            if let HostOffloadObservationData::StoreCompleted { blocks, .. } = observation.event {
                self.0.lock().unwrap().extend_from_slice(blocks);
            }
        }
    }

    const PROMPT: usize = 48;
    const PROMPT_BOUNDARY: usize = 32;
    const OUTPUT_BOUNDARY: usize = 64;
    const KNOWN: usize = 81;

    let binding = G2Binding {
        registry: Arc::default(),
        tensor_parallel_size: 1,
    };
    let host = NativeHostOffloadConfig::new(8)
        .cluster_shared("grouped-preemption")
        .with_bandwidths(1.0, 1.0);
    let args = args_with_groups(16, Some(host), vec![attention("kv"), attention("indexer")]);
    let rank = |dp_rank| {
        VllmCore::new_with_worker_rank(args.clone(), 0, dp_rank, 0, false, Some(&binding)).unwrap()
    };
    let (mut core, mut peer) = (rank(0), rank(1));
    let observer = Arc::new(CompletedStores::default());
    core.grouped_g2
        .as_ref()
        .unwrap()
        .set_observer(observer.clone());

    let id = Uuid::from_u128(1);
    submit_with_output(&mut core, 1, prompt(1, PROMPT as u32), 80);
    let mut now = 0.0;
    for _ in 0..KNOWN {
        let pass = core.try_execute_hidden_pass(now).unwrap();
        assert!(pass.output_signals.iter().all(|output| !output.rejected));
        now = now.max(pass.end_ms) + 1.0;
        core.complete_engine_boundary(now);
        if core.state.requests[&id].sequence.len() == KNOWN {
            break;
        }
    }
    let request = &core.state.requests[&id];
    assert_eq!(request.sequence.len(), KNOWN);
    assert_eq!(request.sequence.num_input_tokens(), PROMPT);
    let keys_at = |end| {
        let hash = request.sequence.lease.prefix_hash_at(end).unwrap();
        [HostBlockKey::state(hash, 0), HostBlockKey::state(hash, 1)]
    };
    let prompt_keys = keys_at(PROMPT_BOUNDARY);
    let output_keys = keys_at(OUTPUT_BOUNDARY);
    let output_hash = request
        .sequence
        .lease
        .prefix_hash_at(OUTPUT_BOUNDARY)
        .unwrap();
    let stored = |keys: &[HostBlockKey]| {
        let stores = observer.0.lock().unwrap();
        keys.iter().filter(|key| stores.contains(key)).count()
    };
    assert_eq!(stored(&prompt_keys), 2);
    assert_eq!(stored(&output_keys), 0);

    assert!(core.policy_preempt(now).is_some());
    assert_eq!(core.state.requests[&id].num_preemptions, 1);
    assert_eq!(core.state.requests[&id].num_computed_tokens, 0);
    let pool = core.kv_manager.grouped_mut().block_pool_mut().unwrap();
    assert!(
        pool.key_hit(0, output_hash).is_some(),
        "G1 cached the output block"
    );
    let reservation = pool.reserve(&[], pool.capacity_blocks()).unwrap();
    pool.cancel(reservation);
    assert!(
        pool.key_hit(0, output_hash).is_none(),
        "G1 eviction removed the output block"
    );

    // Each peer prompt contributes six pages to the eight-page shared pool.
    // Two different prompts evict the original prompt from shared G2.
    for peer_id in [2u128, 3] {
        submit_with_output(&mut peer, peer_id, prompt(peer_id as u32, 97), 2);
        now = drain(&mut peer, now).1;
    }
    observer.0.lock().unwrap().clear();

    let mut recompute_start = None;
    for _ in 0..8 {
        let pass = core.try_execute_hidden_pass(now).unwrap();
        assert!(pass.output_signals.iter().all(|output| !output.rejected));
        now = now.max(pass.end_ms) + 1.0;
        core.complete_engine_boundary(now);
        if let Some(admission) = pass
            .admissions
            .iter()
            .find(|admission| admission.uuid == id)
        {
            recompute_start = Some(admission.reused_input_tokens);
            break;
        }
        if let Some(deadline) = core.next_internal_deadline_ms() {
            now = now.max(deadline);
            core.process_internal_work(now);
        }
    }
    let start = recompute_start.expect("preempted request was readmitted");
    let end = core.state.requests[&id].num_computed_tokens;
    assert_eq!((start, end), (0, KNOWN));
    while let Some(deadline) = core.next_internal_deadline_ms() {
        now = now.max(deadline);
        core.process_internal_work(now);
    }

    assert_eq!(
        stored(&prompt_keys),
        2,
        "G2 stores the recomputed prompt pages"
    );
    assert_eq!(
        stored(&output_keys),
        0,
        "G2 stored output pages ending at token {OUTPUT_BOUNDARY} after recompute [{start}, {end}); prompt ends at {PROMPT}"
    );
}
