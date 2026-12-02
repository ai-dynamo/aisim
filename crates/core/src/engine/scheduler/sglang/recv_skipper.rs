// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright 2023-2026 SGLang Team
// SPDX-License-Identifier: Apache-2.0
// Modified behavioral adaptation of SGLang v0.5.23; see THIRD_PARTY_NOTICES.md.
// Source: https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90

//! SGLang's request-receive skipper (`--scheduler-recv-interval`).
//!
//! Behavioral model of `SchedulerRecvSkipper` in SGLang v0.5.23
//! (`python/sglang/srt/managers/scheduler_components/recv_skipper.py`), which
//! `SchedulerRequestReceiver.recv_requests` consults at the top of every
//! scheduler loop iteration (`request_receiver.py:92-94`). Re-implemented in
//! Rust from the observed semantics; no SGLang source is copied.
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
//! AISim decides the receive of iteration `k + 1` when iteration `k` ends,
//! which is equivalent because nothing but arrivals happens in between.
//!
//! An iteration without a batch never blocks while requests wait in the
//! socket: `sleep_on_idle` is off by default, and when it is on its poller
//! returns at once for a readable socket. Such iterations add
//! [`WEIGHT_NONE`] each and run only CPU housekeeping, which replay prices at
//! zero, as it prices every round without model work. They therefore reach
//! the interval before the next priced pass: the pass after an iteration
//! without a batch, or after the group drained, always receives.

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

// Idle iterations must make progress for the zero-time idle model to hold.
const _: () = assert!(WEIGHT_NONE > 0);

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
    /// Weight accumulated since the last receive.
    counter: usize,
    /// Whether the next iteration reads the socket.
    receive_next: bool,
}

impl RecvSkipper {
    /// `SchedulerRecvSkipper.maybe_create` (`recv_skipper.py:15-19`): no
    /// skipper for an interval of one, which receives on every iteration.
    pub(super) fn maybe_create(interval: usize) -> Option<Self> {
        (interval > 1).then_some(Self {
            interval,
            counter: 0,
            receive_next: true,
        })
    }

    /// Whether the iteration about to start reads the socket.
    pub(super) fn receives(&self) -> bool {
        self.receive_next
    }

    /// `handle(last_batch)` (`recv_skipper.py:58-70`) of the iteration after
    /// one that ran `batch`.
    pub(super) fn finish_iteration(&mut self, batch: LoopBatch) {
        let weight = match batch {
            LoopBatch::None => {
                self.spin_idle();
                return;
            }
            LoopBatch::Decode => WEIGHT_DECODE,
            LoopBatch::TargetVerify => WEIGHT_TARGET_VERIFY,
            LoopBatch::Extend => WEIGHT_DEFAULT,
        };
        self.counter = self.counter.saturating_add(weight);
        self.receive_next = self.counter >= self.interval;
        if self.receive_next {
            self.counter = 0;
        }
    }

    /// The loop iterates without a batch until a receive: the counter climbs
    /// by [`WEIGHT_NONE`] per zero-time iteration to the interval, resets,
    /// and that iteration reads the socket.
    pub(super) fn spin_idle(&mut self) {
        self.counter = 0;
        self.receive_next = true;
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
    fn a_prefill_or_an_idle_iteration_makes_the_next_iteration_receive() {
        let mut skipper = RecvSkipper::maybe_create(10).unwrap();
        assert_eq!(
            receives(
                &mut skipper,
                &[
                    LoopBatch::Decode,
                    LoopBatch::Extend,
                    LoopBatch::Decode,
                    LoopBatch::None,
                    LoopBatch::Decode,
                ]
            ),
            [false, true, false, true, false]
        );
        // Both restart the count: nine decodes later the tenth receives.
        assert_eq!(
            receives(&mut skipper, &[LoopBatch::Decode; 9]),
            [false, false, false, false, false, false, false, false, true]
        );
    }
}
