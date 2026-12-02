// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
// SPDX-License-Identifier: Apache-2.0
// Translated and modified from sgl-project/sglang v0.5.23, commit
// 297e54fd105e974cdf401e5b4d20253a22c16f90, licensed under Apache-2.0:
//   python/sglang/srt/managers/scheduler_components/recv_skipper.py (`SchedulerRecvSkipper`)
//   python/sglang/srt/environ.py (`SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_*` defaults)
// Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90
// Modified for AISim's discrete-event passes; see THIRD_PARTY_NOTICES.md.

//! SGLang's request-receive skipper (`--scheduler-recv-interval`).
//!
//! A Rust translation of `SchedulerRecvSkipper` in SGLang v0.5.23, which
//! `SchedulerRequestReceiver.recv_requests` consults at the top of every
//! scheduler loop iteration (`request_receiver.py:92-94`).
//!
//! Each iteration adds the weight of the previous iteration's batch to a
//! counter. When the counter reaches the interval it resets to zero and that
//! iteration reads the tokenizer socket; otherwise the iteration returns no
//! requests and every arrival stays in the socket, invisible to scheduling.
//! With attention DP the weight comes from the group's synchronized forward
//! mode (`derive_forward_mode`, `recv_skipper.py:21-35`, set in
//! `dp_attn.py:688-693`), so every rank of the group counts the same
//! iterations.
//!
//! Modifications for replay:
//! - The receive of iteration `k + 1` is decided when iteration `k` ends, which
//!   is equivalent because nothing but arrivals happens in between.
//! - An iteration without a batch adds [`WEIGHT_NONE`] like any other. When
//!   SGLang's loop has nothing to run it repeats such iterations without
//!   blocking (`sleep_on_idle` is off by default, and its poller returns at
//!   once for a readable socket); replay prices them at zero time. Where the
//!   engine sat idle in virtual time, or the whole group drained, those
//!   iterations already reached a receive, and [`RecvSkipper::spin_idle`]
//!   records that. At the same instant the core runs them one by one, so
//!   requests already queued, or a prefill/decode-interval round ending, can
//!   still form the next batch first.

/// `SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_DEFAULT` (`environ.py:675`): every
/// other forward mode, among them EXTEND and MIXED, so the loop after a
/// prefill receives.
const WEIGHT_DEFAULT: usize = 1000;
/// `SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_DECODE` (`environ.py:676`).
const WEIGHT_DECODE: usize = 1;
/// `SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_TARGET_VERIFY` (`environ.py:677`):
/// a speculative decode's target-verify forward.
const WEIGHT_TARGET_VERIFY: usize = 1;
/// `SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_NONE` (`environ.py:678`): an
/// iteration without a batch, or an all-idle attention-DP group.
const WEIGHT_NONE: usize = 1;

// Every iteration advances the count, so a counter of zero means "receive",
// and iterations without a batch reach a receive in finitely many steps.
const _: () =
    assert!(WEIGHT_DEFAULT > 0 && WEIGHT_DECODE > 0 && WEIGHT_TARGET_VERIFY > 0 && WEIGHT_NONE > 0);

/// The batch a scheduler loop iteration ran, as the skipper weighs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LoopBatch {
    /// No batch on any rank of the group (`ForwardMode` `None` or `IDLE`).
    None,
    Decode,
    TargetVerify,
    /// A prefill on at least one rank of the group.
    Extend,
}

#[derive(Debug)]
pub(super) struct RecvSkipper {
    /// `scheduler_recv_interval`, the counter's threshold.
    interval: usize,
    /// Weight accumulated since the last receive; zero right after one.
    counter: usize,
}

impl RecvSkipper {
    /// `SchedulerRecvSkipper.maybe_create` (`recv_skipper.py:15-19`): no
    /// skipper for an interval of one, which receives on every iteration.
    pub(super) fn maybe_create(interval: usize) -> Option<Self> {
        (interval > 1).then_some(Self {
            interval,
            counter: 0,
        })
    }

    /// Whether the iteration about to start reads the socket.
    pub(super) fn receives(&self) -> bool {
        self.counter == 0
    }

    /// `handle(last_batch)` (`recv_skipper.py:58-70`) of the iteration after
    /// one that ran `batch`.
    pub(super) fn finish_iteration(&mut self, batch: LoopBatch) {
        let weight = match batch {
            LoopBatch::None => WEIGHT_NONE,
            LoopBatch::Decode => WEIGHT_DECODE,
            LoopBatch::TargetVerify => WEIGHT_TARGET_VERIFY,
            LoopBatch::Extend => WEIGHT_DEFAULT,
        };
        self.counter = self.counter.saturating_add(weight);
        if self.counter >= self.interval {
            self.counter = 0;
        }
    }

    /// The loop iterated without a batch, at no modeled cost, until one of
    /// those iterations read the socket and reset the count.
    pub(super) fn spin_idle(&mut self) {
        self.counter = 0;
    }

    /// After the current iteration, which ran no batch, how many more
    /// iterations without a batch pass before one reads the socket.
    pub(super) fn idle_iterations_before_receive(&self) -> usize {
        (self.interval - self.counter).div_ceil(WEIGHT_NONE) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receives(skipper: &mut RecvSkipper, batches: &[LoopBatch]) -> Vec<bool> {
        batches
            .iter()
            .map(|&batch| {
                skipper.finish_iteration(batch);
                skipper.receives()
            })
            .collect()
    }

    #[test]
    fn an_interval_of_one_has_no_skipper() {
        assert!(RecvSkipper::maybe_create(1).is_none());
        assert!(RecvSkipper::maybe_create(2).is_some());
    }

    #[test]
    fn decode_iterations_receive_once_per_interval() {
        let mut skipper = RecvSkipper::maybe_create(3).unwrap();
        assert!(skipper.receives());
        assert_eq!(
            receives(&mut skipper, &[LoopBatch::Decode; 7]),
            [false, false, true, false, false, true, false]
        );
        // Verify forwards weigh the same as decodes.
        assert_eq!(
            receives(&mut skipper, &[LoopBatch::TargetVerify; 2]),
            [false, true]
        );
    }

    #[test]
    fn a_prefill_makes_the_next_iteration_receive_and_an_idle_one_counts_one() {
        let mut skipper = RecvSkipper::maybe_create(10).unwrap();
        assert_eq!(
            receives(
                &mut skipper,
                &[LoopBatch::Decode, LoopBatch::Extend, LoopBatch::None]
            ),
            [false, true, false]
        );
        // The idle iteration counted once: eight more reach the interval.
        assert_eq!(skipper.idle_iterations_before_receive(), 8);
        assert_eq!(
            receives(&mut skipper, &[LoopBatch::None; 9]),
            [false, false, false, false, false, false, false, false, true]
        );
        // Spinning without a batch through idle time ends in a receive.
        receives(&mut skipper, &[LoopBatch::Decode; 3]);
        skipper.spin_idle();
        assert!(skipper.receives());
    }

    #[test]
    fn an_interval_above_the_prefill_weight_also_counts_prefills() {
        let mut skipper = RecvSkipper::maybe_create(1500).unwrap();
        assert_eq!(
            receives(&mut skipper, &[LoopBatch::Extend, LoopBatch::Extend]),
            [false, true]
        );
    }
}
