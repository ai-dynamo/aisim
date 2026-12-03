// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
// SPDX-License-Identifier: Apache-2.0
// Translated and modified from sgl-project/sglang v0.5.23, commit
// 297e54fd105e974cdf401e5b4d20253a22c16f90, licensed under Apache-2.0:
//   python/sglang/srt/managers/min_free_slots_delayer.py (`resolve_min_free_slots`, `MinFreeSlotsDelayer`)
//   python/sglang/srt/managers/prefill_delayer.py (`RecentPrefillBatchSizeTracker`, `PrefillDelayer`,
//     `PrefillDelayerSinglePassExecutor`)
//   python/sglang/srt/environ.py (`SGLANG_PREFILL_DELAYER_MAX_PREFILL_BS_WINDOW_SIZE` default)
// Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90
// Modified for AISim's discrete-event passes and a single attention-DP rank; see THIRD_PARTY_NOTICES.md.

//! SGLang's prefill admission delays: `--min-free-slots-delay` and the prefill
//! delayer (`--enable-prefill-delayer`).
//!
//! Both hold a pass's new admissions back so that later passes admit several
//! requests together. `--prefill-max-requests`, the third admission control,
//! is a plain cap that `prefill.rs` applies inside the admission loop.
//!
//! Modifications for replay:
//! - The delayer's wall-clock cap (`--prefill-delayer-max-delay-ms`) is
//!   measured in simulated time, from the pass that began the hold.
//! - Only one attention-DP rank is modeled. SGLang all-gathers the delay
//!   inputs of every rank and decides once for the group
//!   (`prefill_delayer.py:183-352`); with one rank the gathered values are the
//!   rank's own, so "all ranks prefillable" is "this rank prefillable".
//! - The token-usage low watermark (`--prefill-delayer-token-usage-low-watermark`,
//!   SGLang default unset) and the delayer's metrics are not modeled.

use std::collections::VecDeque;

use crate::engine::SglangPrefillDelayerConfig;
use crate::engine::config::DEFAULT_PREFILL_DELAYER_MAX_DELAY_MS;

/// `SGLANG_PREFILL_DELAYER_MAX_PREFILL_BS_WINDOW_SIZE` default (`environ.py:666`).
const MAX_PREFILL_BS_WINDOW: usize = 16;

/// `resolve_min_free_slots` (`min_free_slots_delayer.py:4-22`) for an explicit
/// value: capped by the running-request limit, and disabled at one or below.
/// SGLang's DFlash auto-enable is not modeled: replay has no DFlash drafter.
pub(super) fn resolve_min_free_slots(
    user_value: Option<usize>,
    max_running_requests: usize,
) -> Option<usize> {
    let threshold = user_value?.min(max_running_requests);
    (threshold > 1).then_some(threshold)
}

/// `MinFreeSlotsDelayer.should_delay` (`min_free_slots_delayer.py:37-38`):
/// with requests running, hold new admissions until `min_free_slots` request
/// slots are free.
pub(super) fn min_free_slots_delays(
    min_free_slots: usize,
    running_bs: usize,
    num_allocatable_reqs: usize,
) -> bool {
    running_bs > 0 && num_allocatable_reqs < min_free_slots
}

/// A delay in progress (`prefill_delayer.py:53-59`, `_State`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Hold {
    delayed_passes: usize,
    start_ms: f64,
}

/// The decision of one pass, applied when the pass finishes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Outcome {
    allow: bool,
    next_hold: Option<Hold>,
    skip_first: bool,
}

/// SGLang's `PrefillDelayer` state with its `RecentPrefillBatchSizeTracker`,
/// for one rank.
#[derive(Debug)]
pub(super) struct PrefillDelayer {
    max_delay_passes: usize,
    queue_min_ratio: Option<f64>,
    max_delay_ms: f64,
    prefill_max_requests: Option<usize>,
    max_running_requests: usize,
    hold: Option<Hold>,
    /// `skip_first_delayer`: the first pass whose condition holds is let through.
    skip_first: bool,
    /// Batch sizes of the latest non-empty prefill attempts.
    recent_prefill_bs: VecDeque<usize>,
}

impl PrefillDelayer {
    pub(super) fn new(
        config: SglangPrefillDelayerConfig,
        prefill_max_requests: Option<usize>,
        max_running_requests: usize,
    ) -> Self {
        Self {
            max_delay_passes: config.max_delay_passes,
            queue_min_ratio: config.queue_min_ratio,
            max_delay_ms: config
                .max_delay_ms
                .unwrap_or(DEFAULT_PREFILL_DELAYER_MAX_DELAY_MS),
            prefill_max_requests,
            max_running_requests,
            hold: None,
            skip_first: true,
            recent_prefill_bs: VecDeque::with_capacity(MAX_PREFILL_BS_WINDOW),
        }
    }

    /// `RecentPrefillBatchSizeTracker.max_prefill_bs` (`prefill_delayer.py:39-41`).
    fn max_prefill_bs(&self) -> usize {
        self.recent_prefill_bs.iter().copied().max().unwrap_or(0)
    }

    /// `PrefillDelayerSinglePassExecutor` (`prefill_delayer.py:384-455`) for the
    /// pass that `Scheduler.get_new_batch_prefill` forms at `now_ms`
    /// (`scheduler.py:4052-4076`). The scheduler's `max_prefill_bs` is read
    /// once, before the pass observes its own batch.
    pub(super) fn begin_pass(&self, now_ms: f64) -> PrefillDelayerPass {
        PrefillDelayerPass {
            now_ms,
            max_prefill_bs: self.max_prefill_bs(),
            hold: self.hold,
            skip_first: self.skip_first,
            outcome: None,
            attempted_prefill_bs: 0,
        }
    }

    /// `PrefillDelayerSinglePassExecutor.finalize` and the tracker update
    /// (`prefill_delayer.py:395-405`, `scheduler.py:4068-4074`). A pass that
    /// never negotiated reports itself not prefillable, which with one rank
    /// allows and ends any hold (`prefill_delayer.py:314-322`).
    pub(super) fn finish_pass(&mut self, pass: PrefillDelayerPass, actual_prefill_bs: usize) {
        let outcome = pass.outcome.unwrap_or(Outcome {
            allow: true,
            next_hold: None,
            skip_first: pass.skip_first,
        });
        self.hold = outcome.next_hold;
        self.skip_first = outcome.skip_first;
        let observed = if actual_prefill_bs > 0 {
            actual_prefill_bs
        } else {
            pass.attempted_prefill_bs
        };
        if observed > 0 {
            if self.recent_prefill_bs.len() == MAX_PREFILL_BS_WINDOW {
                self.recent_prefill_bs.pop_front();
            }
            self.recent_prefill_bs.push_back(observed);
        }
    }

    /// `_negotiate_should_allow_prefill_pure` (`prefill_delayer.py:166-313`)
    /// for one prefillable rank without a token-usage watermark.
    fn decide(&self, pass: &PrefillDelayerPass, running_bs: usize, waiting_len: usize) -> Outcome {
        let allow = |skip_first| Outcome {
            allow: true,
            next_hold: None,
            skip_first,
        };
        let queue_condition = self.queue_min_ratio.is_some_and(|ratio| {
            if running_bs == 0 {
                return false;
            }
            // `prefill_delayer.py:251-272`. Python's `int()` truncates toward
            // zero, as the float-to-integer cast does for a non-negative value.
            let queue_capacity = self.prefill_max_requests.unwrap_or(pass.max_prefill_bs);
            let queue_min = ((running_bs as f64 * ratio) as usize).min(queue_capacity);
            let timed_out = pass
                .hold
                .is_some_and(|hold| pass.now_ms - hold.start_ms >= self.max_delay_ms);
            queue_min > 0 && waiting_len < queue_min && !timed_out
        });
        // `max_running_requests - running_bs < max_prefill_bs`, in Python's
        // unbounded integers (`prefill_delayer.py:274-277`).
        let slot_condition =
            (self.max_running_requests as i128 - running_bs as i128) < pass.max_prefill_bs as i128;
        if !(slot_condition || queue_condition) {
            return allow(pass.skip_first);
        }
        if pass.skip_first {
            return allow(false);
        }
        let delayed_passes = pass.hold.map_or(0, |hold| hold.delayed_passes);
        if delayed_passes + 1 < self.max_delay_passes {
            Outcome {
                allow: false,
                next_hold: Some(Hold {
                    delayed_passes: delayed_passes + 1,
                    start_ms: pass.hold.map_or(pass.now_ms, |hold| hold.start_ms),
                }),
                skip_first: false,
            }
        } else {
            // `wait_timeout`: the hold has lasted `max_delay_passes - 1` passes.
            allow(false)
        }
    }
}

/// One pass of the prefill delayer (`PrefillDelayerSinglePassExecutor`).
#[derive(Debug)]
pub(super) struct PrefillDelayerPass {
    now_ms: f64,
    max_prefill_bs: usize,
    hold: Option<Hold>,
    skip_first: bool,
    /// The pass's single decision; later candidates reuse it.
    outcome: Option<Outcome>,
    /// `_estimate_attempted_prefill_bs`: the batch a held pass would have formed.
    attempted_prefill_bs: usize,
}

impl PrefillDelayerPass {
    /// `negotiate_should_allow_prefill(local_prefillable=True, ...)`
    /// (`prefill_delayer.py:429-455`), called once a candidate fits the pass:
    /// a continuing chunk (whose verdict SGLang ignores,
    /// `schedule_policy.py:1158-1166`) or a new request
    /// (`schedule_policy.py:1445-1454`). `running_bs` is the running batch and
    /// `waiting_len` the waiting queue without the continuing chunk, both as
    /// the pass began.
    pub(super) fn allows_prefill(
        &mut self,
        delayer: &PrefillDelayer,
        running_bs: usize,
        waiting_len: usize,
    ) -> bool {
        // `prefill_delayer.py:407-427`; without attention DP the rank's slots
        // are the scheduler's.
        let free_slots = delayer
            .max_running_requests
            .saturating_sub(running_bs)
            .max(1);
        self.attempted_prefill_bs = self
            .attempted_prefill_bs
            .max(waiting_len.max(1).min(free_slots));
        let outcome = match self.outcome {
            Some(outcome) => outcome,
            None => {
                let outcome = delayer.decide(self, running_bs, waiting_len);
                self.outcome = Some(outcome);
                outcome
            }
        };
        outcome.allow
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delayer(
        max_delay_passes: usize,
        queue_min_ratio: Option<f64>,
        max_delay_ms: Option<f64>,
        prefill_max_requests: Option<usize>,
        max_running_requests: usize,
    ) -> PrefillDelayer {
        PrefillDelayer::new(
            SglangPrefillDelayerConfig {
                max_delay_passes,
                queue_min_ratio,
                max_delay_ms,
            },
            prefill_max_requests,
            max_running_requests,
        )
    }

    /// One pass that negotiates once and forms `actual` requests if allowed.
    fn pass(
        delayer: &mut PrefillDelayer,
        now_ms: f64,
        running_bs: usize,
        waiting_len: usize,
        actual: usize,
    ) -> bool {
        let mut pass = delayer.begin_pass(now_ms);
        let allow = pass.allows_prefill(delayer, running_bs, waiting_len);
        delayer.finish_pass(pass, if allow { actual } else { 0 });
        allow
    }

    #[test]
    fn min_free_slots_resolves_like_sglang() {
        assert_eq!(resolve_min_free_slots(None, 6), None);
        assert_eq!(resolve_min_free_slots(Some(0), 6), None);
        assert_eq!(resolve_min_free_slots(Some(1), 6), None);
        assert_eq!(resolve_min_free_slots(Some(2), 6), Some(2));
        // Capped by the running-request limit, and disabled when that is 1.
        assert_eq!(resolve_min_free_slots(Some(9), 6), Some(6));
        assert_eq!(resolve_min_free_slots(Some(2), 1), None);
        // Only with running requests, and only below the threshold.
        assert!(!min_free_slots_delays(2, 0, 0));
        assert!(min_free_slots_delays(2, 5, 1));
        assert!(min_free_slots_delays(2, 6, 0));
        assert!(!min_free_slots_delays(2, 4, 2));
    }

    #[test]
    fn slot_condition_skips_the_first_hold_then_bounds_it_by_passes() {
        let mut delayer = delayer(3, None, None, None, 8);
        // No batch observed yet: max_prefill_bs is 0, so no slot condition.
        assert!(pass(&mut delayer, 0.0, 6, 3, 2));
        assert_eq!(delayer.max_prefill_bs(), 2);
        // 8 - 7 = 1 free slot < 2: the first hold is skipped.
        assert!(pass(&mut delayer, 1.0, 7, 3, 1));
        assert!(!delayer.skip_first);
        // Then held for max_delay_passes - 1 = 2 passes, and let through.
        assert!(!pass(&mut delayer, 2.0, 7, 3, 1));
        assert_eq!(
            delayer.hold,
            Some(Hold {
                delayed_passes: 1,
                start_ms: 2.0
            })
        );
        assert!(!pass(&mut delayer, 3.0, 7, 3, 1));
        assert!(pass(&mut delayer, 4.0, 7, 3, 1));
        assert_eq!(delayer.hold, None);
        // A held pass records its estimated batch, min(waiting, free slots).
        assert_eq!(delayer.recent_prefill_bs, [2, 1, 1, 1, 1]);
    }

    #[test]
    fn queue_condition_waits_for_the_queue_or_the_time_cap() {
        // A measured deployment's settings: ratio 0.2, 300 ms cap, prefill-max-requests 4, 35 slots.
        let mut delayer = delayer(30, Some(0.2), Some(300.0), Some(4), 35);
        delayer.skip_first = false;
        // 20 running: queue_min = min(floor(4.0), 4) = 4; 2 waiting < 4.
        assert!(!pass(&mut delayer, 100.0, 20, 2, 2));
        assert!(!pass(&mut delayer, 250.0, 20, 3, 3));
        // The queue reached 4: released.
        assert!(pass(&mut delayer, 300.0, 20, 4, 4));
        assert_eq!(delayer.hold, None);
        // A new hold starts at 500 ms and lapses 300 ms later.
        assert!(!pass(&mut delayer, 500.0, 20, 1, 1));
        assert!(!pass(&mut delayer, 799.0, 20, 1, 1));
        assert!(pass(&mut delayer, 800.0, 20, 1, 1));
        // 4 running: floor(0.8) = 0, so the queue condition is off.
        assert!(pass(&mut delayer, 900.0, 4, 1, 1));
    }

    #[test]
    fn a_pass_without_a_candidate_ends_the_hold() {
        let mut delayer = delayer(30, Some(0.5), None, None, 10);
        delayer.skip_first = false;
        delayer.recent_prefill_bs.push_back(4);
        assert!(!pass(&mut delayer, 0.0, 8, 1, 1));
        assert!(delayer.hold.is_some());
        // Nothing negotiated (empty queue, or no candidate fit).
        let quiet = delayer.begin_pass(5.0);
        delayer.finish_pass(quiet, 0);
        assert_eq!(delayer.hold, None);
        // The tracker saw only the held pass's estimate.
        assert_eq!(delayer.recent_prefill_bs, [4, 1]);
    }

    #[test]
    fn the_batch_size_window_keeps_the_latest_sixteen_attempts() {
        let mut delayer = delayer(30, None, None, None, 1000);
        assert!(pass(&mut delayer, 0.0, 1, 9, 9));
        for step in 1..=MAX_PREFILL_BS_WINDOW {
            assert!(pass(&mut delayer, step as f64, 1, 1, 1));
        }
        assert_eq!(delayer.recent_prefill_bs.len(), MAX_PREFILL_BS_WINDOW);
        assert_eq!(delayer.max_prefill_bs(), 1);
    }

    #[test]
    fn one_decision_per_pass() {
        let mut delayer = delayer(30, None, None, None, 4);
        delayer.skip_first = false;
        delayer.recent_prefill_bs.push_back(3);
        let mut held = delayer.begin_pass(0.0);
        assert!(!held.allows_prefill(&delayer, 2, 5));
        // A later candidate of the same pass reuses the verdict.
        assert!(!held.allows_prefill(&delayer, 2, 5));
        delayer.finish_pass(held, 1);
        assert_eq!(
            delayer.hold,
            Some(Hold {
                delayed_passes: 1,
                start_ms: 0.0
            })
        );
    }
}
