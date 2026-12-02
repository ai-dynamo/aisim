// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
// SPDX-License-Identifier: Apache-2.0
// Modified behavioral adaptation of SGLang v0.5.22; see THIRD_PARTY_NOTICES.md.
// Source: https://github.com/sgl-project/sglang/tree/baa9befa381511cd4d56f83980951e5a45fffc6d
// Shortest-prefill-first is a modified behavioral adaptation of SGLang v0.5.23
// `python/sglang/srt/managers/schedule_policy.py`; see THIRD_PARTY_NOTICES.md.
// Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90

use crate::engine::common::hashing::compute_next_seq_hash;

use crate::engine::kv_manager::SglangKvManager;
use rustc_hash::FxHashSet;

use super::config::{
    IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD, IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD,
    LPM_FALLBACK_THRESHOLD, SchedulePolicy, SglangConfig,
};
use super::request::{SglangRequest, WaitingQueue};

/// Order the waiting queue for this pass's admission. Under shortest-prefill-first, also return
/// the cap SGLang puts on the continuing chunk to leave budget for shorter waiting requests
/// (`shortest_prefill_chunk_limit`); `None` otherwise.
pub(super) fn apply_schedule_policy(
    waiting: &mut WaitingQueue,
    kv_manager: &SglangKvManager,
    config: &SglangConfig,
) -> Option<usize> {
    match config.schedule_policy {
        SchedulePolicy::Fifo => None,
        SchedulePolicy::Lpm => {
            if !config.enable_prefix_caching || waiting.len() > LPM_FALLBACK_THRESHOLD {
                return None;
            }
            let (continuations, mut scored) = score_waiting(waiting, kv_manager, config);
            scored.sort_by(|a, b| {
                a.deprioritized
                    .cmp(&b.deprioritized)
                    .then_with(|| b.matched_tokens.cmp(&a.matched_tokens))
            });
            requeue(waiting, continuations, scored);
            None
        }
        SchedulePolicy::ShortestPrefillFirst => {
            // Validation requires prefix caching, as SGLang does.
            let (continuations, mut scored) = score_waiting(waiting, kv_manager, config);
            // `_sort_by_shortest_prefill` (`schedule_policy.py:405-416`): duplicate prefixes last,
            // then the fewest uncached tokens, then the earliest queue entry.
            scored.sort_by_key(|s| {
                (
                    s.deprioritized,
                    s.prefill_work,
                    s.req.wait_queue_entry.unwrap_or(u64::MAX),
                )
            });
            let cap = continuations
                .first()
                .and_then(|chunk| shortest_prefill_chunk_limit(chunk, &scored, config));
            requeue(waiting, continuations, scored);
            cap
        }
    }
}

struct Scored {
    /// Device and host tokens the radix tree matches for the whole current sequence.
    matched_tokens: usize,
    /// `_shortest_prefill_work`: `max(1, len(input + output) - matched)` (`schedule_policy.py:398-403`).
    prefill_work: usize,
    deprioritized: bool,
    req: SglangRequest,
}

/// Match every fresh waiting request and mark duplicate short prefixes, as SGLang's
/// `_compute_prefix_matches` does for its cache-aware policies. Continuations (SGLang's
/// `chunked_req`, which is not in its waiting queue) are returned apart, in queue order.
fn score_waiting(
    waiting: &mut WaitingQueue,
    kv_manager: &SglangKvManager,
    config: &SglangConfig,
) -> (Vec<SglangRequest>, Vec<Scored>) {
    let page_size = config.block_size.max(1);
    let duplicate_prefix_len =
        IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD.div_ceil(page_size) * page_size;
    let mut waiting_prefixes = FxHashSet::default();
    let mut scored = Vec::with_capacity(waiting.len());
    let mut continuations = Vec::new();

    for mut req in waiting.drain(..) {
        if req.materialized_tokens > 0 {
            continuations.push(req);
            continue;
        }
        let sequence_tokens = &req.sequence_tokens;
        req.kv_lease.ensure_page_hashes(sequence_tokens, page_size);
        let pages = req.kv_lease.page_hashes().len();
        let matched = kv_manager.admission_host_match(&mut req.kv_lease, pages);
        let deprioritized = matched.device_tokens <= IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD
            && req.sequence_tokens().len() >= duplicate_prefix_len
            && {
                let duplicate_prefix =
                    &req.kv_lease.page_hashes()[..duplicate_prefix_len / page_size];
                let mut local_hashes = duplicate_prefix.iter().copied();
                let first = local_hashes
                    .next()
                    .expect("duplicate-prefix threshold must cover at least one page");
                let sequence_hash = local_hashes.fold(first.0, compute_next_seq_hash);
                !waiting_prefixes.insert(sequence_hash)
            };
        let matched_tokens = matched.device_tokens + matched.host_tokens;
        scored.push(Scored {
            matched_tokens,
            prefill_work: req
                .current_sequence_len()
                .saturating_sub(matched_tokens)
                .max(1),
            deprioritized,
            req,
        });
    }
    (continuations, scored)
}

fn requeue(waiting: &mut WaitingQueue, continuations: Vec<SglangRequest>, scored: Vec<Scored>) {
    for req in continuations {
        waiting.push_back(req);
    }
    for scored in scored {
        waiting.push_back(scored.req);
    }
}

/// `shortest_prefill_chunk_limit` (`schedule_policy.py:418-438`): reserve page-rounded budget for
/// the shortest waiting requests that are shorter than the chunk's remainder, and cap the chunk
/// to the rest. Free request slots are not consulted, as in SGLang.
fn shortest_prefill_chunk_limit(
    chunk: &SglangRequest,
    sorted: &[Scored],
    config: &SglangConfig,
) -> Option<usize> {
    let page_size = config.block_size.max(1);
    let budget = config.chunked_prefill_size;
    if budget < 2 * page_size {
        return None;
    }
    let remaining = chunk
        .current_sequence_len()
        .saturating_sub(chunk.materialized_tokens);
    let mut reserved = 0;
    for scored in sorted {
        let work = scored.prefill_work;
        let charge = work.div_ceil(page_size) * page_size;
        if work >= remaining || reserved + charge > budget - page_size {
            break;
        }
        reserved += charge;
    }
    (reserved > 0).then(|| (budget - reserved) / page_size * page_size)
}
