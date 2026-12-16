// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0

//! Modified vLLM align-mode scheduling and retention. See THIRD_PARTY_NOTICES.md
//! for the pinned scheduler.py, kv_cache_interface.py and MambaManager revisions.
//!
//! - <https://github.com/vllm-project/vllm/blob/98dff2a81d747d1dba01a47f939f48c3526d4206/vllm/v1/core/sched/scheduler.py>
//! - <https://github.com/vllm-project/vllm/blob/43b4aaea3e40e20ef53ce2bfecfa1b72060bf2b5/vllm/v1/kv_cache_interface.py>
//! - <https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/sched/scheduler.py>
//! - <https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/kv_cache_interface.py>
//! - <https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/kv_cache_interface.py>

use super::super::grouped_prefix::VllmRuleVersion;

#[derive(Clone, Copy)]
enum Layout {
    StateCache { drop_eagle_block: bool },
    Grouped(VllmRuleVersion),
}

/// The scheduler splits at the smallest cacheable block. Checkpoints use the
/// reconciled hit alignment, which can be coarser than the prefix hash.
#[derive(Clone, Copy)]
pub(crate) struct StateAlignRules {
    layout: Layout,
    block: usize,
    pub(super) hash: usize,
    pub(super) alignment: usize,
    checkpoint_alignment: Option<usize>,
}

impl StateAlignRules {
    pub(crate) fn state_cache(
        block: usize,
        hash: usize,
        checkpoint: bool,
        drop_eagle_block: bool,
    ) -> Self {
        Self {
            layout: Layout::StateCache { drop_eagle_block },
            block,
            hash,
            alignment: hash,
            checkpoint_alignment: checkpoint.then_some(1),
        }
    }

    pub(crate) fn grouped(
        version: VllmRuleVersion,
        block: usize,
        hash: usize,
        alignment: usize,
        checkpoint_alignment: Option<usize>,
    ) -> Self {
        Self {
            layout: Layout::Grouped(version),
            block,
            hash,
            alignment,
            checkpoint_alignment,
        }
    }

    fn drop_eagle_block(self) -> bool {
        matches!(
            self.layout,
            Layout::StateCache {
                drop_eagle_block: true
            }
        )
    }

    pub(crate) fn last_cacheable_stop(self, tokens: usize) -> usize {
        let block = self.block;
        match self.layout {
            Layout::Grouped(VllmRuleVersion::V0_31_0) => tokens / block * block,
            Layout::StateCache {
                drop_eagle_block: true,
            } => (tokens / block * block).saturating_sub(block),
            _ => tokens.saturating_sub(1) / block * block,
        }
    }

    pub(crate) fn partial_tail(self, prompt: usize) -> usize {
        let tokens = match self.layout {
            Layout::Grouped(
                VllmRuleVersion::V0_32_0 | VllmRuleVersion::V0_33_0 | VllmRuleVersion::Main5a6706eb,
            ) => prompt.saturating_sub(1),
            _ => prompt,
        };
        let tail = tokens / self.hash * self.hash;
        if self.drop_eagle_block() {
            tail.saturating_sub(self.hash)
        } else {
            tail
        }
    }

    pub(crate) fn block_floor(self, tokens: usize, block: usize) -> usize {
        tokens / self.alignment * self.alignment / block * block
    }

    pub(crate) fn replay_boundary(self, prompt: usize, block: usize) -> usize {
        let replay = self.block_floor(prompt.saturating_sub(1), block);
        if self.drop_eagle_block() {
            replay.saturating_sub(block)
        } else {
            replay
        }
    }

    /// Default retention, using the state group's own block size. A grouped
    /// junction is retained at its block floor. The state_cache caller supplies
    /// a junction only when its junction checkpoint option is enabled.
    pub(crate) fn retains(
        self,
        prompt: usize,
        tokens: usize,
        block: usize,
        junction: Option<usize>,
    ) -> bool {
        tokens == self.replay_boundary(prompt, block)
            || (matches!(self.layout, Layout::StateCache { .. })
                && tokens == self.last_cacheable_stop(prompt))
            // vLLM main also keeps the state at the prompt's end, a reachable
            // boundary of a later turn (`kv_cache_coordinator.py`
            // `replay_boundaries`, `MambaManager.reachable_block_mask`). It
            // differs from the replay boundary only on a block boundary.
            || (matches!(self.layout, Layout::Grouped(VllmRuleVersion::Main5a6706eb))
                && tokens == self.block_floor(prompt, block))
            || self.retains_partial(prompt, tokens, block)
            || junction.is_some_and(|pos| {
                tokens
                    == match self.layout {
                        Layout::StateCache { .. } => pos,
                        Layout::Grouped(_) => self.block_floor(pos, block),
                    }
            })
    }

    pub(crate) fn retains_partial(self, prompt: usize, tokens: usize, block: usize) -> bool {
        self.alignment == self.hash
            && self.hash < block
            && !tokens.is_multiple_of(block)
            && tokens == self.partial_tail(prompt)
    }

    pub(crate) fn checkpoint_position(self, end: usize) -> usize {
        let pos = end.saturating_sub(1) / self.alignment * self.alignment;
        if self.drop_eagle_block() {
            pos.saturating_sub(self.hash)
        } else {
            pos
        }
    }

    pub(crate) fn checkpoint_valid(self, start: usize, end: usize, pos: usize) -> bool {
        // vLLM main exports a checkpoint inside a query that allocates a
        // single new block (`is_mamba_prefill_checkpoint_valid`, used by both
        // `_mamba_block_aligned_split` and `_select_prefill_checkpoint`).
        let spans_new_blocks =
            matches!(self.layout, Layout::Grouped(VllmRuleVersion::Main5a6706eb))
                || end
                    .div_ceil(self.block)
                    .saturating_sub(start.div_ceil(self.block))
                    > 1;
        self.checkpoint_alignment.is_some_and(|alignment| {
            start.is_multiple_of(self.hash)
                && spans_new_blocks
                && pos.saturating_sub(start) >= self.hash
                && pos < end
                && (pos - start).is_multiple_of(alignment)
        })
    }

    /// The scheduler tests the prompt end to choose a split. Allocation
    /// reserves the checkpoint at the end of the resulting chunk instead.
    pub(crate) fn checkpoint(
        self,
        start: usize,
        end: usize,
        prefill_end: usize,
        position_tokens: usize,
    ) -> Option<usize> {
        if end < prefill_end {
            return None;
        }
        let pos = self.checkpoint_position(position_tokens);
        self.checkpoint_valid(start, end, pos).then_some(pos)
    }

    /// The prefill checkpoint that an allocation of the chunk to `end`
    /// reserves. vLLM main selects the checkpoint of the request's
    /// `prompt` (`_select_prefill_checkpoint`), also when a resumed request
    /// recomputes past it; earlier rows select the chunk end's.
    pub(crate) fn allocation_checkpoint(
        self,
        start: usize,
        end: usize,
        prefill_end: usize,
        prompt: usize,
    ) -> Option<usize> {
        if !matches!(self.layout, Layout::Grouped(VllmRuleVersion::Main5a6706eb)) {
            return self.checkpoint(start, end, prefill_end, end);
        }
        // `_is_prefill_chunk`: any multi-token chunk before the prefill end,
        // not only the last one, exports the checkpoint that it contains.
        let prefill_chunk = end > start + 1
            && start < prefill_end
            && !(start + 1 == prompt && prompt == prefill_end);
        let pos = self.checkpoint_position(prompt);
        (prefill_chunk && self.checkpoint_valid(start, end, pos)).then_some(pos)
    }

    /// The checkpoint that vLLM main's split tests at the last chunk
    /// (`_mamba_block_aligned_split`): the prompt's, when it lies past the
    /// chunk start, or else the last whole block of the known tokens.
    fn main_split_checkpoint(
        self,
        start: usize,
        end: usize,
        prefill_end: usize,
        prompt: usize,
        known: usize,
    ) -> Option<usize> {
        if end < prefill_end {
            return None;
        }
        let prompt_checkpoint = self.checkpoint_position(prompt);
        let pos = if prompt_checkpoint > start {
            prompt_checkpoint
        } else {
            known.saturating_sub(1) / self.block * self.block
        };
        self.checkpoint_valid(start, end, pos).then_some(pos)
    }

    pub(crate) fn state_cache_admission_checkpoint(
        block: usize,
        cached: usize,
        known: usize,
        drop_eagle_block: bool,
    ) -> Option<usize> {
        Self::state_cache(block, block, true, drop_eagle_block)
            .checkpoint(cached, known, known, known)
    }

    pub(crate) fn split(
        self,
        start: usize,
        prompt: usize,
        known: usize,
        desired: usize,
        junction: Option<usize>,
        budget: usize,
    ) -> (usize, Option<usize>) {
        let prefill_end = prompt.max(known.saturating_sub(1));
        if start >= prefill_end {
            return (desired, None);
        }
        let (desired, stop_tokens) = match self.layout {
            Layout::StateCache { .. } => (desired, prompt),
            Layout::Grouped(_) => (desired.min(known.saturating_sub(start)), known),
        };
        let mut end = start + desired;
        let main = matches!(self.layout, Layout::Grouped(VllmRuleVersion::Main5a6706eb));
        let exports = if main {
            self.main_split_checkpoint(start, end, prefill_end, prompt, known)
                .is_some()
        } else {
            self.checkpoint(start, end, prefill_end, prefill_end)
                .is_some()
        };
        if end < prefill_end {
            let aligned = end / self.block * self.block;
            if aligned > start || self.block <= budget {
                end = aligned;
            }
        }
        let last = self.last_cacheable_stop(stop_tokens);
        let tail = self.partial_tail(prompt);
        let resend = matches!(self.layout, Layout::StateCache { .. })
            .then(|| self.replay_boundary(prompt, self.block));
        let stops = [
            start
                .checked_add(self.block - start % self.block)
                .filter(|_| !start.is_multiple_of(self.block)),
            Some(last),
            resend,
            (self.alignment == self.hash && self.hash < self.block && last < tail && tail < prompt)
                .then_some(tail),
        ];
        // vLLM main floors the junction to the block grid
        // (`_mamba_block_aligned_split`), so that a chunk that starts at a
        // partial hit still stops on the junction's block boundary.
        let junction =
            junction
                .filter(|&pos| start < pos && pos < end)
                .map(|pos| match self.layout {
                    Layout::Grouped(VllmRuleVersion::Main5a6706eb) => pos / self.block * self.block,
                    _ => start + (pos - start) / self.block * self.block,
                });
        for stop in stops
            .into_iter()
            .filter(|_| !exports)
            .chain([junction])
            .flatten()
        {
            if start < stop && stop < end {
                end = stop;
            }
        }
        let checkpoint = if main {
            self.allocation_checkpoint(start, end, prefill_end, prompt)
        } else {
            self.checkpoint(start, end, prefill_end, end)
        };
        (end.saturating_sub(start), checkpoint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn main_row_exports_a_single_block_prefill_checkpoint_in_one_pass() {
        let main = |alignment, checkpoint| {
            StateAlignRules::grouped(
                VllmRuleVersion::Main5a6706eb,
                512,
                16,
                alignment,
                checkpoint,
            )
        };
        // With a checkpoint slot, a fresh 500-token prompt runs in one pass
        // and exports its 16-token-aligned prompt checkpoint at 496.
        assert_eq!(
            main(16, Some(16)).split(0, 500, 500, 500, None, 8192),
            (500, Some(496))
        );
        // Without a checkpoint slot, a 4096-token prompt stops at the last
        // cacheable block boundary, 3584, then at its partial tail.
        let no_checkpoint = main(16, None);
        assert_eq!(
            no_checkpoint.split(0, 4096, 4096, 4096, None, 8192),
            (3584, None)
        );
        assert_eq!(
            no_checkpoint.split(3584, 4096, 4096, 512, None, 8192),
            (496, None)
        );
        // Earlier rows keep exporting only from a query that spans two new
        // blocks, and split at the partial tail instead.
        let older = StateAlignRules::grouped(VllmRuleVersion::V0_33_0, 512, 16, 16, Some(16));
        assert_eq!(older.split(0, 500, 500, 500, None, 8192), (496, None));
    }

    #[test]
    fn main_row_stops_a_chunk_from_a_partial_hit_at_the_junction_block_floor() {
        // A one-slot profile resumes at 496 with an attention junction at
        // 1,024. vLLM main floors the junction itself to the block grid, so
        // the chunk stops at 1,024, where a sibling reuses the shared prefix.
        // Flooring relative to the hit would stop at 1,008.
        let main = StateAlignRules::grouped(VllmRuleVersion::Main5a6706eb, 512, 16, 16, Some(16));
        assert_eq!(
            main.split(496, 2000, 2000, 1504, Some(1024), 8192),
            (528, None)
        );
    }

    #[test]
    fn main_row_split_falls_back_to_the_last_whole_block_behind_the_prompt_checkpoint() {
        // A resumed request of a 500-token prompt hits 496 with 513 known
        // tokens. Its prompt checkpoint does not lie ahead of the hit, so
        // vLLM main's split tests the last whole block, 512, exports it inside
        // the query and runs the 17 tokens in one pass, not 16 and 1.
        let main = StateAlignRules::grouped(VllmRuleVersion::Main5a6706eb, 512, 16, 16, Some(16));
        assert_eq!(main.split(496, 500, 513, 17, None, 8192), (17, None));
    }
}
