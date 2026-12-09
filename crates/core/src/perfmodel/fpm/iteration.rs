// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Iteration-level controls of whole-model FPM: CUDA-graph padding at lookup.
//!
//! CUDA-graph padding mirrors a runtime that replays captured decode graphs:
//! a pass without prefill on any rank is looked up at the captured batch size
//! the runtime would replay. Attention-DP ranks agree on one size, the
//! padded maximum over ranks.

use serde::{Deserialize, Serialize};

use crate::ForwardPassMetrics;
use crate::common::error::AicError;

/// `estimator_config.fpm_interpolation.cuda_graph`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FpmCudaGraph {
    /// Captured decode batch sizes (requests per rank).
    pub batch_sizes: Vec<u32>,
    /// Pad a decode batch up to the next captured size. Without padding only
    /// an exactly captured batch replays a graph.
    #[serde(default)]
    pub enable_padding: bool,
}

fn invalid(message: impl Into<String>) -> AicError {
    AicError::InvalidEngineConfig(format!(
        "estimator_config.fpm_interpolation: {}",
        message.into()
    ))
}

impl FpmCudaGraph {
    pub fn validate(&self) -> Result<(), AicError> {
        if self.batch_sizes.is_empty()
            || self.batch_sizes.contains(&0)
            || self.batch_sizes.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(invalid(
                "cuda_graph.batch_sizes must be a nonempty, strictly increasing list of positive sizes",
            ));
        }
        Ok(())
    }

    /// The captured size that replays a decode batch of `batch` requests.
    pub fn graph_batch(&self, batch: u32) -> Option<u32> {
        if self.enable_padding {
            self.batch_sizes.iter().copied().find(|&size| size >= batch)
        } else {
            self.batch_sizes.contains(&batch).then_some(batch)
        }
    }
}

/// Resolved iteration controls an engine holds.
#[derive(Clone, Debug, PartialEq)]
pub struct FpmIterationControls {
    pub cuda_graph: Option<FpmCudaGraph>,
}

/// The pass after graph padding.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedPass {
    pub ranks: Vec<ForwardPassMetrics>,
    /// Captured decode batch every busy rank is looked up at, if padded.
    pub graph_batch: Option<u32>,
}

impl FpmIterationControls {
    /// Apply CUDA-graph padding.
    pub fn plan(&self, metrics_by_rank: &[ForwardPassMetrics]) -> PlannedPass {
        let mut ranks = metrics_by_rank.to_vec();
        let any_prefill = ranks
            .iter()
            .any(|m| m.scheduled_requests.sum_prefill_tokens > 0);
        let max_decode = ranks
            .iter()
            .map(|m| m.scheduled_requests.num_decode_requests)
            .max()
            .unwrap_or(0);
        let graph_batch = match &self.cuda_graph {
            Some(graph) if !any_prefill && max_decode > 0 => graph.graph_batch(max_decode),
            _ => None,
        };
        if let Some(batch) = graph_batch {
            for rank in &mut ranks {
                let sched = &mut rank.scheduled_requests;
                if sched.num_decode_requests > 0 {
                    sched.num_decode_requests = batch;
                }
            }
        }
        PlannedPass { ranks, graph_batch }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScheduledRequestMetrics;

    fn rank(
        prefill_requests: u32,
        prefill_tokens: u32,
        decode: u32,
        kv: u32,
    ) -> ForwardPassMetrics {
        ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_prefill_requests: prefill_requests,
                sum_prefill_tokens: prefill_tokens,
                num_decode_requests: decode,
                sum_decode_kv_tokens: kv,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn controls(padding: bool) -> FpmIterationControls {
        FpmIterationControls {
            cuda_graph: Some(FpmCudaGraph {
                batch_sizes: vec![1, 2, 4, 8, 16, 32, 64, 128, 256],
                enable_padding: padding,
            }),
        }
    }

    #[test]
    fn decode_only_pass_pads_to_the_next_captured_size() {
        let pass = controls(true).plan(&[rank(0, 0, 5, 5000)]);
        assert_eq!(pass.graph_batch, Some(8));
        assert_eq!(pass.ranks[0].scheduled_requests.num_decode_requests, 8);
        // KV stays the real requests' total.
        assert_eq!(pass.ranks[0].scheduled_requests.sum_decode_kv_tokens, 5000);
        // Without padding only a captured batch replays a graph.
        let pass = controls(false).plan(&[rank(0, 0, 5, 5000)]);
        assert_eq!(pass.graph_batch, None);
        assert_eq!(pass.ranks[0].scheduled_requests.num_decode_requests, 5);
        // Above the largest captured size the pass runs eagerly.
        let pass = controls(true).plan(&[rank(0, 0, 300, 5000)]);
        assert_eq!(pass.graph_batch, None);
    }

    #[test]
    fn attention_dp_ranks_share_the_padded_maximum_and_prefill_disables_graphs() {
        let pass = controls(true).plan(&[
            rank(0, 0, 3, 300),
            rank(0, 0, 9, 900),
            rank(0, 0, 0, 0),
            rank(0, 0, 1, 100),
        ]);
        assert_eq!(pass.graph_batch, Some(16));
        let batches: Vec<_> = pass
            .ranks
            .iter()
            .map(|r| r.scheduled_requests.num_decode_requests)
            .collect();
        assert_eq!(batches, [16, 16, 0, 16]);
        // Any prefill row makes every rank eager and unpadded.
        let pass = controls(true).plan(&[rank(1, 4000, 2, 100), rank(0, 0, 0, 0)]);
        assert_eq!(pass.graph_batch, None);
        assert_eq!(pass.ranks[0].scheduled_requests.num_decode_requests, 2);
    }

    #[test]
    fn graph_batch_sizes_validate() {
        let parsed: FpmCudaGraph =
            serde_json::from_value(serde_json::json!({"batch_sizes": [1, 2, 4]})).unwrap();
        parsed.validate().unwrap();
        assert!(!parsed.enable_padding);
        for batch_sizes in [vec![], vec![4, 2], vec![0, 1], vec![2, 2]] {
            let graph = FpmCudaGraph {
                batch_sizes,
                enable_padding: true,
            };
            assert!(graph.validate().is_err(), "{graph:?}");
        }
        assert!(
            serde_json::from_value::<FpmCudaGraph>(
                serde_json::json!({"batch_sizes": [1], "unknown": 1})
            )
            .is_err()
        );
    }
}
