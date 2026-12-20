// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hybrid (attention + recurrent state) prefix-cache rules in align mode: vLLM
//! v0.29.0's shared-prefix junction and same-pass wait, vLLM 43b4aaea's
//! prefill checkpoint and drop switch, and the hold of a previous state copy
//! for one step. `B` is both the block size and the hash unit. See
//! THIRD_PARTY_NOTICES.md for the vLLM sources.

use uuid::Uuid;

use crate::engine::StateCacheConfig;
use crate::engine::common::protocols::{DirectRequest, MockEngineArgs, WorkerType};
use crate::engine::scheduler::EnginePassResult;
use crate::engine::trace::TraceCollector;

use super::core::VllmCore;

const B: usize = 4;

/// One 64-byte block per state at 16 bytes per token.
fn args(prefill_checkpoint: bool, junction_checkpoints: bool) -> MockEngineArgs {
    MockEngineArgs::builder()
        .num_gpu_blocks(256)
        .block_size(B)
        .max_num_batched_tokens(Some(1024))
        .max_num_seqs(Some(16))
        .enable_prefix_caching(true)
        .speedup_ratio(0.0)
        .kv_cache_bytes_per_token(Some(16))
        .state_cache(Some(StateCacheConfig {
            bytes_per_request: 64,
            max_state_slots: None,
            sliding_window: None,
            num_speculative_states: None,
            prefill_checkpoint,
            junction_checkpoints,
        }))
        .prefix_match_unit(Some(B))
        .build()
        .unwrap()
}

fn submit(core: &mut VllmCore, id: u128, tokens: Vec<u32>, output: usize) -> Uuid {
    core.receive(DirectRequest {
        uuid: Some(Uuid::from_u128(id)),
        tokens,
        max_output_tokens: output,
        ..Default::default()
    })
}

fn step(core: &mut VllmCore) -> EnginePassResult {
    core.try_execute_hidden_pass(0.0).unwrap()
}

fn run_to_completion(core: &mut VllmCore) {
    for _ in 0..256 {
        if core.state.requests.is_empty() {
            return;
        }
        step(core);
    }
    panic!("requests did not finish");
}

fn reused(pass: &EnginePassResult, id: Uuid) -> usize {
    pass.admissions
        .iter()
        .find(|admission| admission.uuid == id)
        .unwrap_or_else(|| panic!("{id} was not admitted"))
        .reused_input_tokens
}

fn tokens(prefix: std::ops::Range<u32>, suffix: std::ops::Range<u32>) -> Vec<u32> {
    prefix.chain(suffix).collect()
}

#[test]
fn prefill_checkpoint_finishes_the_prompt_in_one_pass() {
    // The final chunk runs to the prompt end and exports the state at
    // (P - 1) // B * B = 12 from inside its forward, in one extra state
    // reserved for that pass. Without it the chunk stops at 12.
    for (prefill_checkpoint, first_pass) in [(true, 14), (false, 12)] {
        let mut core = VllmCore::new(args(prefill_checkpoint, false));
        let id = submit(&mut core, 1, (0..14).collect(), 4);
        step(&mut core);
        assert_eq!(core.state.requests[&id].num_computed_tokens, first_pass);
        if prefill_checkpoint {
            // Four token blocks, the working state and the checkpoint.
            assert_eq!(core.kv_manager.num_active_blocks(), 6);
        }
        // Either way the state at 12 is hittable from the next pass.
        let reader = submit(&mut core, 2, (0..20).collect(), 1);
        assert_eq!(reused(&step(&mut core), reader), 12);
        run_to_completion(&mut core);
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
    }
}

#[test]
fn junction_checkpoint_keeps_the_shared_prefix_state_for_siblings() {
    // The parent caches the shared 12 tokens as attention only; its state sits
    // at its own last full block, 28. A child's attention hit runs deeper than
    // its state hit, so with junctions its prefill stops at 12 and keeps the
    // state there for the next child.
    for (junction_checkpoints, first_pass, sibling_reuse) in [(true, 12, 12), (false, 28, 0)] {
        let mut core = VllmCore::new(args(true, junction_checkpoints));
        submit(&mut core, 1, tokens(0..12, 1000..1020), 2);
        run_to_completion(&mut core);
        let child = submit(&mut core, 2, tokens(0..12, 2000..2016), 2);
        assert_eq!(reused(&step(&mut core), child), 0);
        assert_eq!(core.state.requests[&child].num_computed_tokens, first_pass);
        let sibling = submit(&mut core, 3, tokens(0..12, 3000..3016), 2);
        assert_eq!(reused(&step(&mut core), sibling), sibling_reuse);
        run_to_completion(&mut core);
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
    }
}

#[test]
fn lookup_waits_one_pass_for_a_state_published_in_the_same_pass() {
    // vLLM's lookup sees a state cached by this pass, but cannot allocate a
    // request that hits it. Two identical prompts arrive together; the first
    // exports its checkpoint at 12, and with junction_checkpoints the second
    // waits one pass and resumes there instead of recomputing the prompt.
    let mut core = VllmCore::new(args(true, true));
    let first = submit(&mut core, 1, (0..14).collect(), 2);
    let second = submit(&mut core, 2, (0..14).collect(), 2);
    let pass = step(&mut core);
    assert_eq!(reused(&pass, first), 0);
    assert!(
        pass.admissions
            .iter()
            .all(|admission| admission.uuid != second)
    );
    assert_eq!(reused(&step(&mut core), second), 12);
    run_to_completion(&mut core);
    assert_eq!(core.kv_manager.num_active_blocks(), 0);
}

#[test]
fn disable_eagle_block_drop_keeps_the_last_matched_block_under_mtp() {
    // The previous prompt ends mid-block (14 = 3B + 2). Without the drop its
    // follow-up resumes at that prompt's last full block, 12; with the drop,
    // one block earlier.
    for (disable_eagle_block_drop, expected) in [(true, 12), (false, 8)] {
        let mut config = args(false, false);
        config.aic_nextn = Some(5);
        config.aic_nextn_accept_rates = Some("1,1,1,1,1".to_string());
        config.disable_eagle_block_drop = disable_eagle_block_drop;
        config.state_cache.as_mut().unwrap().num_speculative_states = Some(5);
        let mut core = VllmCore::new(config);
        submit(&mut core, 1, (0..14).collect(), 3);
        run_to_completion(&mut core);
        let follow_up = submit(&mut core, 2, (0..22).collect(), 1);
        assert_eq!(reused(&step(&mut core), follow_up), expected);
    }
}

#[test]
fn linear_state_cache_holds_a_previous_copy_until_the_processed_count_passes_it() {
    // A budget of one block per pass prefills the 13-token prompt in chunks
    // that end at 4, 8, 12 and 13 tokens. A chunk that ends at `t` writes the
    // state into slot (t - 1) / B: slots 0, 1, 2 and 3, so every chunk moves
    // the state to a new block. The request then takes a new working copy and
    // holds the copy before it, and its next allocation releases the held
    // copy when its processed count lies past the copy's block. With one
    // batch, after each pass the request has 1, 2, 3 and 4 token blocks, the
    // working copy, and from the second chunk on one held copy: 2, 4, 5 and 6
    // blocks.
    //
    // With async scheduling vLLM frees a state block only when the processed
    // token count of the request, the computed count minus the tokens of the
    // step in flight, lies past it (v0.31 kv_cache_manager.py:549-556,
    // single_type_kv_cache_manager.py:1647-1675; v0.32
    // kv_cache_manager.py:552-559, single_type_kv_cache_manager.py:1613-1641;
    // v0.33 kv_cache_manager.py:561-568,
    // single_type_kv_cache_manager.py:1629-1657). So vLLM holds one state
    // copy more for one step: the third chunk still holds the block of the
    // first, and the fourth the block of the second, 6 and 7 blocks. Replay
    // does the same on an aggregated rank.
    for (max_concurrent_batches, in_flight, blocks) in [
        (1, [false, false, false, false], [2, 4, 5, 6]),
        (2, [false, true, true, true], [2, 4, 6, 7]),
    ] {
        let mut config = args(false, false);
        config.max_num_batched_tokens = Some(B);
        config.max_concurrent_batches = max_concurrent_batches;
        config.worker_type = WorkerType::Aggregated;
        let mut core = VllmCore::new(config);
        let id = submit(&mut core, 1, (0..13).collect(), 3);
        let mut now = 0.0;
        let seen = [(); 4].map(|()| {
            let mut trace = TraceCollector::default();
            let pass = core.execute_pass(&mut trace, now);
            core.complete_engine_boundary(pass.end_ms);
            now = pass.end_ms;
            (
                core.kv_manager.previous_pass_in_flight(),
                core.state.requests[&id].num_computed_tokens,
                core.kv_manager.num_active_blocks(),
            )
        });
        assert_eq!(
            seen.map(|pass| pass.0),
            in_flight,
            "{max_concurrent_batches}"
        );
        assert_eq!(
            seen.map(|pass| pass.1),
            [4, 8, 12, 13],
            "{max_concurrent_batches}"
        );
        assert_eq!(seen.map(|pass| pass.2), blocks, "{max_concurrent_batches}");
    }
}

#[test]
fn linear_state_cache_capacity_check_leaves_out_copies_the_processed_count_passes() {
    // The prompt above in a 6-block pool. Before a running request's pass the
    // scheduler checks its whole known sequence: 4 token blocks, the working
    // copy, the state the chunk writes and the held copies that the pass's
    // allocation keeps. With one batch the processed count of the third
    // chunk, 8, lies past the copy of slot 0, which ends at token 4, so that
    // allocation frees it and the check counts 6 blocks. The prompt then
    // finishes with the 2, 4, 5 and 6 blocks above. With two batches the
    // processed count is 4 and the copy stays, so the third pass needs 7
    // blocks and rejects the request.
    for (max_concurrent_batches, rejected_on) in [(1, None), (2, Some(2))] {
        let mut config = args(false, false);
        config.num_gpu_blocks = 6;
        config.max_num_batched_tokens = Some(B);
        config.max_concurrent_batches = max_concurrent_batches;
        config.worker_type = WorkerType::Aggregated;
        let mut core = VllmCore::new(config);
        let id = submit(&mut core, 1, (0..13).collect(), 3);
        let mut now = 0.0;
        let mut rejected = None;
        let mut blocks = Vec::new();
        for pass_index in 0..16 {
            if core.state.requests.is_empty() {
                break;
            }
            let mut trace = TraceCollector::default();
            let pass = core.execute_pass(&mut trace, now);
            core.complete_engine_boundary(pass.end_ms);
            now = pass.end_ms;
            if pass
                .output_signals
                .iter()
                .any(|output| output.uuid == id && output.rejected)
            {
                rejected.get_or_insert(pass_index);
            }
            blocks.push(core.kv_manager.num_active_blocks());
        }
        assert!(core.state.requests.is_empty(), "{max_concurrent_batches}");
        assert_eq!(rejected, rejected_on, "{max_concurrent_batches}");
        if rejected_on.is_none() {
            assert_eq!(blocks[..4], [2, 4, 5, 6], "{max_concurrent_batches}");
        }
    }
}

#[test]
fn linear_state_cache_capacity_check_prices_the_current_chunk_state_write() {
    // With one-token chunks the writes end in slots 0,0,0,0,1,1,1,1,2,2,2,2,3.
    // At the sixth async pass processed=4 still holds slot 0, but writing
    // token 6 stays in slot 1. Four reserved token blocks + working state +
    // held slot 0 = six blocks; there is no write into slot 3 on this pass.
    // Actual allocation peaks at six: four token blocks, working slot 3,
    // and held slot 2 on the last prefill pass. Both modes must finish.
    // Disabling EAGLE's trailing-block drop does not disable MTP. Those
    // requests retain the old next-allocation release, not plain-align holds.
    for (max_concurrent_batches, mtp) in [(1, false), (2, false), (1, true), (2, true)] {
        let mut config = args(false, false);
        config.num_gpu_blocks = 6;
        config.max_num_batched_tokens = Some(1);
        config.max_concurrent_batches = max_concurrent_batches;
        config.worker_type = WorkerType::Aggregated;
        config.aic_nextn = mtp.then_some(1);
        config.disable_eagle_block_drop = mtp;
        config.aic_nextn_accept_rates = mtp.then(|| "1".to_owned());
        let mut core = VllmCore::new(config);
        let id = submit(&mut core, 1, (0..13).collect(), 1);
        let mut now = 0.0;
        let mut peak = 0;
        let mut passes = 0;
        for _ in 0..32 {
            if core.state.requests.is_empty() {
                break;
            }
            // The read-only probe projects begin_step for processed-count
            // and step-based release, including disabled-drop MTP.
            assert!(core.adp_balance_status(now).has_ctx_work);
            let mut trace = TraceCollector::default();
            let pass = core.execute_pass(&mut trace, now);
            core.complete_engine_boundary(pass.end_ms);
            now = pass.end_ms;
            assert!(
                pass.output_signals
                    .iter()
                    .all(|output| { output.uuid != id || !output.rejected }),
                "{max_concurrent_batches}"
            );
            peak = peak.max(core.kv_manager.num_active_blocks());
            passes += 1;
        }
        assert!(core.state.requests.is_empty(), "{max_concurrent_batches}");
        assert_eq!(passes, 13, "{max_concurrent_batches}");
        assert!(peak <= 6, "{max_concurrent_batches}: {peak}");
    }
}

#[test]
fn linear_state_cache_with_a_host_tier_releases_a_previous_copy_at_the_next_allocation() {
    // An aggregated rank with a host tier keeps the release
    // at the next allocation: the scheduler leaves its in-flight flag off, so
    // with two batches the prompt above holds the blocks of one batch.
    let run = |max_concurrent_batches| {
        let mut config = args(false, false);
        config.max_num_batched_tokens = Some(B);
        config.max_concurrent_batches = max_concurrent_batches;
        config.worker_type = WorkerType::Aggregated;
        config.native_host_offload =
            Some(crate::engine::NativeHostOffloadConfig::new(64).with_bandwidths(0.0, 0.0));
        let mut core = VllmCore::new(config);
        let id = submit(&mut core, 1, (0..13).collect(), 3);
        back_to_back_passes(&mut core, id, 4)
    };
    let two = run(2);
    assert!(two.iter().all(|pass| !pass.0), "{two:?}");
    assert_eq!(two, run(1));
}

/// The in-flight flag, the computed tokens of `id` and the active blocks
/// after each of `count` passes that follow one another back to back.
fn back_to_back_passes(core: &mut VllmCore, id: Uuid, count: usize) -> Vec<(bool, usize, usize)> {
    let mut now = 0.0;
    (0..count)
        .map(|_| {
            let mut trace = TraceCollector::default();
            let pass = core.execute_pass(&mut trace, now);
            core.complete_engine_boundary(pass.end_ms);
            now = pass.end_ms;
            (
                core.kv_manager.previous_pass_in_flight(),
                core.state.requests[&id].num_computed_tokens,
                core.kv_manager.num_active_blocks(),
            )
        })
        .collect()
}

#[test]
fn linear_state_cache_holds_the_copy_of_a_hit_until_the_processed_count_passes_it() {
    // A request that hits a cached state on a block boundary holds that
    // state as the source of its first pass, and its next allocation
    // releases it when its processed count lies past the hit.
    //
    // A 13-token prompt completes and leaves its state at 12 tokens. A
    // 21-token prompt with the same first 13 tokens hits that state and runs
    // with a budget of one block per pass: 12 to 16, 16 to 20, 20 to 21 and
    // the decode step 21 to 22. A pass that ends at `t` writes the state
    // into slot (t - 1) / B: slots 3, 4, 5 and 5. Pass 1: 3 reused and 1 new
    // token block, the working copy and the cached state of the hit, 6.
    // Pass 2 releases the hit copy: 5 token blocks, the working copy of slot
    // 4 and the copy of slot 3, 7. Pass 3: 6 token blocks, the working copy
    // of slot 5 and the copy of slot 4, 8. Pass 4 stays in slot 5: 6 token
    // blocks and the working copy, 7.
    //
    // vLLM frees such a block at the first allocation whose processed token
    // count lies past it (v0.31 kv_cache_manager.py:549-556, v0.32 :552-559,
    // v0.33 :561-568), which is one step later with async scheduling. With two
    // batches the processed counts of passes 2, 3 and 4 are 12, 16 and 20, so
    // each held copy stays one pass longer: the hit through pass 2, the copy
    // of slot 3 through pass 3 and that of slot 4 through pass 4, 8, 9 and 8
    // blocks.
    for (max_concurrent_batches, blocks) in [(1, [6, 7, 8, 7]), (2, [6, 8, 9, 8])] {
        let in_flight = max_concurrent_batches == 2;
        let mut config = args(false, false);
        config.max_num_batched_tokens = Some(B);
        config.max_concurrent_batches = max_concurrent_batches;
        config.worker_type = WorkerType::Aggregated;
        let mut core = VllmCore::new(config);
        submit(&mut core, 1, (0..13).collect(), 1);
        run_to_completion(&mut core);
        let id = submit(&mut core, 2, (0..21).collect(), 3);
        assert_eq!(
            back_to_back_passes(&mut core, id, 4),
            [
                (false, 16, blocks[0]),
                (in_flight, 20, blocks[1]),
                (in_flight, 21, blocks[2]),
                (in_flight, 22, blocks[3]),
            ],
            "{max_concurrent_batches}"
        );
    }
}

#[test]
fn linear_state_cache_holds_a_checkpoint_copy_for_one_step_in_both_scheduling_modes() {
    // With `prefill_checkpoint` the final prefill chunk keeps a checkpoint
    // copy of the state at the last block boundary before the prompt end.
    // The request holds that copy for the step of the chunk, and its next
    // allocation releases it, with one batch and with two.
    //
    // A 14-token prompt with a budget of two blocks per pass runs 0 to 8 and
    // the final chunk 8 to 14, which keeps the checkpoint copy at 12, then
    // decodes 14 to 15, 15 to 16 and 16 to 17: slots 1, 3, 3, 3 and 4. Pass
    // 1: 2 token blocks and the working copy, 3. Pass 2: 4 token blocks, the
    // working copy of slot 3, the copy of slot 1 and the checkpoint copy, 7.
    // Pass 3 releases both held copies: 4 token blocks and the working copy,
    // 5. Pass 4: the same 5. Pass 5: 5 token blocks, the working copy of
    // slot 4 and the copy of slot 3, 7.
    //
    // vLLM frees such a block at the first allocation whose processed token
    // count lies past it (v0.31 kv_cache_manager.py:549-556, v0.32 :552-559,
    // v0.33 :561-568), which is one step later with async scheduling. The
    // State cache section of docs/replay/engine/kv-cache.md lists this
    // difference.
    for max_concurrent_batches in [1, 2] {
        let in_flight = max_concurrent_batches == 2;
        let mut config = args(true, false);
        config.max_num_batched_tokens = Some(2 * B);
        config.max_concurrent_batches = max_concurrent_batches;
        config.worker_type = WorkerType::Aggregated;
        let mut core = VllmCore::new(config);
        let id = submit(&mut core, 1, (0..14).collect(), 6);
        assert_eq!(
            back_to_back_passes(&mut core, id, 5),
            [
                (false, 8, 3),
                (in_flight, 14, 7),
                (in_flight, 15, 5),
                (in_flight, 16, 5),
                (in_flight, 17, 7),
            ],
            "{max_concurrent_batches}"
        );
    }
}

#[test]
fn resumed_request_keeps_no_state_at_a_junction_inside_its_output_tokens() {
    // The prefix hashes of a linear state cache cover the prompt only, so a
    // state past the prompt has no key. A request of 6 prompt tokens keeps
    // its state at 4, the last full block before its final prompt token. It
    // is preempted with 13 computed tokens, and its three full attention
    // blocks stay cached. Its readmission hits the state at 4 and finds the
    // junction 12, the end of its cached attention blocks. Its recompute
    // passes 12 with no key for the state there. So after a second
    // preemption its readmission hits 4 tokens again.
    let mut core = VllmCore::new(args(false, true));
    let id = submit(&mut core, 1, (0..6).collect(), 40);
    for round in 0..2 {
        for _ in 0..64 {
            if core.state.requests[&id].num_computed_tokens >= 13 {
                break;
            }
            step(&mut core);
        }
        assert!(core.state.requests[&id].num_computed_tokens >= 13);
        assert!(core.policy_preempt(0.0).is_some());
        let pass = step(&mut core);
        assert_eq!(reused(&pass, id), 4, "readmission {round}");
        assert_eq!(
            core.state.requests[&id].sequence.lease.junction(),
            Some(12),
            "readmission {round}"
        );
    }
}

#[test]
fn linear_state_cache_output_only_recompute_keeps_its_previous_copy_in_flight() {
    // The 9-token prompt restores at token 8. The 8..12 chunk still has a
    // prompt token; 12..16 is output-only recompute and emits no token.
    // At the following allocation, async processed=12 must keep slot 2's
    // previous state alongside slot 3: five token blocks + working state +
    // two held copies = eight blocks. Synchronous processed=16 needs seven.
    for (batches, expected_blocks) in [(1, 7), (2, 8)] {
        let mut config = args(false, false);
        config.max_num_batched_tokens = Some(B);
        config.worker_type = WorkerType::Aggregated;
        let mut core = VllmCore::new(config);
        let id = submit(&mut core, 1, (0..9).collect(), 40);
        for _ in 0..64 {
            if core.state.requests[&id].num_computed_tokens >= 21 {
                break;
            }
            step(&mut core);
        }
        assert_eq!(core.state.requests[&id].num_computed_tokens, 21);
        assert!(core.policy_preempt(0.0).is_some());
        core.args.max_concurrent_batches = batches;
        let mut trace = TraceCollector::default();
        let resumed = core.execute_pass(&mut trace, 0.0);
        core.complete_engine_boundary(resumed.end_ms);
        assert_eq!(reused(&resumed, id), 8);
        assert_eq!(core.state.requests[&id].num_computed_tokens, 12);
        assert!(resumed.output_signals.is_empty());
        let recompute = core.execute_pass(&mut trace, resumed.end_ms);
        core.complete_engine_boundary(recompute.end_ms);
        assert_eq!(core.state.requests[&id].num_computed_tokens, 16);
        assert!(recompute.output_signals.is_empty());
        assert!(recompute.committed_requests.is_empty());
        let next = core.execute_pass(&mut trace, recompute.end_ms);
        core.complete_engine_boundary(next.end_ms);
        assert_eq!(core.kv_manager.previous_pass_in_flight(), batches == 2);
        assert_eq!(core.state.requests[&id].num_computed_tokens, 20);
        assert!(next.output_signals.is_empty());
        assert_eq!(core.kv_manager.num_active_blocks(), expected_blocks);
        run_to_completion(&mut core);
    }
}

#[test]
fn linear_state_cache_with_a_connector_releases_at_the_next_allocation() {
    use crate::engine::external_kv_connector::tests::worker;

    let run = |batches| {
        let mut config = args(false, false);
        config.max_num_batched_tokens = Some(B);
        config.max_concurrent_batches = batches;
        config.worker_type = WorkerType::Aggregated;
        assert!(config.native_host_offload.is_none());
        let mut core = VllmCore::new(config);
        let (connector, peer) = worker(|_| 0);
        core.set_kv_connector(connector.clone());
        let id = submit(&mut core, 1, (0..13).collect(), 3);
        let mut now = 0.0;
        let mut seen = Vec::new();
        for _ in 0..4 {
            let mut trace = TraceCollector::default();
            let pass = core.execute_pass(&mut trace, now);
            if connector.has_step().unwrap() {
                assert!(connector.start_load().unwrap());
                connector.wait_for_save().unwrap();
            }
            core.complete_engine_boundary(pass.end_ms);
            now = pass.end_ms;
            seen.push((
                core.kv_manager.previous_pass_in_flight(),
                core.state.requests[&id].num_computed_tokens,
                core.kv_manager.num_active_blocks(),
            ));
        }
        drop(core);
        connector.close().unwrap();
        drop(connector);
        peer.join().unwrap();
        seen
    };
    // The connector keeps the computed-count release: two batches have the
    // same four prefill allocations as one batch, without a host tier.
    let expected = vec![(false, 4, 2), (false, 8, 4), (false, 12, 5), (false, 13, 6)];
    assert_eq!(run(1), expected);
    assert_eq!(run(2), expected);
}

#[test]
fn linear_state_cache_sliding_window_keeps_the_old_release_and_prefill_stop() {
    let config = |budget, batches| {
        let mut config = args(false, false);
        config.max_num_batched_tokens = Some(budget);
        config.max_concurrent_batches = batches;
        config.worker_type = WorkerType::Aggregated;
        config.state_cache.as_mut().unwrap().sliding_window =
            Some(crate::engine::SlidingWindowStateConfig {
                retention_interval: None,
                lookahead_tokens: B,
            });
        config
    };
    for batches in [1, 2] {
        let mut core = VllmCore::new(config(B, batches));
        let id = submit(&mut core, 1, (0..13).collect(), 3);
        let seen = back_to_back_passes(&mut core, id, 4);
        // Sliding-window state copies keep next-allocation release even
        // when the scheduler records a pass in flight.
        assert_eq!(
            seen.iter().map(|pass| (pass.1, pass.2)).collect::<Vec<_>>(),
            [(4, 2), (8, 4), (12, 5), (13, 6)]
        );
        let mut core = VllmCore::new(config(16, batches));
        let id = submit(&mut core, 2, (0..16).collect(), 3);
        let seen = back_to_back_passes(&mut core, id, 2);
        // Known-block stopping would run through 16 at once. Sliding-window
        // mode instead retains the old (P - 1) / B * B = 12 resend boundary.
        assert_eq!(seen.iter().map(|pass| pass.1).collect::<Vec<_>>(), [12, 16]);
    }
}

#[test]
fn linear_state_cache_balance_projects_the_next_step_release() {
    for (capacity, passes, runnable) in [(6, 2, false), (7, 3, true)] {
        let mut config = args(false, false);
        config.num_gpu_blocks = capacity;
        config.max_num_batched_tokens = Some(B);
        config.max_concurrent_batches = 2;
        config.worker_type = WorkerType::Aggregated;
        let mut core = VllmCore::new(config);
        let id = submit(&mut core, 1, (0..13).collect(), 3);
        let mut now = 0.0;
        let mut trace = TraceCollector::default();
        for _ in 0..passes {
            let pass = core.execute_pass(&mut trace, now);
            core.complete_engine_boundary(pass.end_ms);
            now = pass.end_ms;
        }
        assert_eq!(core.state.requests[&id].num_computed_tokens, passes * B);
        let before = core.kv_manager.num_active_blocks();
        assert_eq!(core.adp_balance_status(now).has_ctx_work, runnable);
        assert_eq!(
            core.kv_manager.num_active_blocks(),
            before,
            "probe must not allocate"
        );
        let mut trace = TraceCollector::default();
        let pass = core.execute_pass(&mut trace, now);
        assert_eq!(
            pass.output_signals
                .iter()
                .any(|output| output.uuid == id && output.rejected),
            !runnable
        );
        if runnable {
            assert_eq!(core.state.requests[&id].num_computed_tokens, 13);
            assert_eq!(core.kv_manager.num_active_blocks(), 7);
        }
    }
}

#[test]
fn linear_state_cache_retracted_decode_does_not_keep_an_empty_pass_in_flight() {
    let mut config = args(false, false);
    config.num_gpu_blocks = 7;
    config.max_num_batched_tokens = Some(8);
    config.max_concurrent_batches = 2;
    config.worker_type = WorkerType::Aggregated;
    config.preemption_mode = crate::engine::common::protocols::PreemptionMode::Fifo;
    config.aic_nextn = Some(2);
    config.aic_nextn_accept_rates = Some("1,1".into());
    config.disable_eagle_block_drop = true;
    let mut core = VllmCore::new(config);
    let a = submit(&mut core, 1, (0..4).collect(), 48);
    let b = submit(&mut core, 2, (100..104).collect(), 48);
    let mut trace = TraceCollector::default();
    let first = core.execute_pass(&mut trace, 0.0);
    core.complete_engine_boundary(first.end_ms);
    assert_eq!(first.output_signals.len(), 2);
    core.args.max_num_batched_tokens = Some(3);
    let second = core.execute_pass(&mut trace, first.end_ms);
    core.complete_engine_boundary(second.end_ms);
    assert_eq!(core.state.requests[&a].sequence.len(), 8);
    assert_eq!(
        core.state.requests[&a].status,
        super::core::RequestStatus::Running
    );
    let b_before = core.state.requests[&b].num_computed_tokens;
    // B stays resident but gets no budget. A's verification fits; its next
    // emission reservation does not, so FIFO retracts the scheduled decode.
    let retracted = core.execute_pass(&mut trace, second.end_ms);
    core.complete_engine_boundary(retracted.end_ms);
    assert!(retracted.output_signals.is_empty());
    assert!(retracted.committed_requests.is_empty());
    assert!(retracted.fpm.as_ref().unwrap().num_decode_requests > 0);
    assert_eq!(
        core.state.requests[&a].status,
        super::core::RequestStatus::Preempted
    );
    assert_eq!(core.state.requests[&a].num_preemptions, 1);
    assert_eq!(core.state.requests[&b].num_preemptions, 0);
    assert_eq!(core.state.requests[&b].num_computed_tokens, b_before);
    core.adp_balance_status(retracted.end_ms);
    assert!(!core.kv_manager.previous_pass_in_flight());
}
