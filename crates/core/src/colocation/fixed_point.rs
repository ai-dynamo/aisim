// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The fixed-point iteration on the decode batch size.
//!
//! Forward-pass time depends on the batch, and the batch depends on the
//! forward-pass time, so the batch of a worker is defined implicitly. It
//! is solved by iteration from a batch of one request, for an aggregated
//! engine and for a decode worker alike. The caller supplies the map from
//! one batch to the next; this module owns the stopping rule.

/// Where the batch iteration stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BatchFixedPoint {
    /// The batch to evaluate the worker at: the fixed point, or the largest
    /// batch reached when the iteration turned back.
    pub batch: u32,
    /// How many times the map was applied.
    pub iterations: u32,
    /// Whether the map sent `batch` to a smaller batch instead of to itself.
    /// `batch` is then not a fixed point: evaluating there overstates the
    /// batch rather than understating it.
    pub oscillated: bool,
}

/// Starts at batch 1 and applies `next` while the batch grows.
///
/// With `b_0 = 1` and `b_{i+1} = next(b_i)`:
///
/// - `b_{i+1} = b_i` is a fixed point; it is returned with
///   `oscillated: false`.
/// - `b_{i+1} < b_i` would start a cycle. `b_i`, the largest batch reached,
///   is returned with `oscillated: true`, for the caller to evaluate at and
///   to flag. A map that is non-decreasing in the batch, as every map of a
///   validated curve is, never gets here: from `b_1 ≥ b_0` it follows that
///   `b_{i+1} ≥ b_i` for every `i`.
/// - An error from `next`, such as a batch beyond the measured range of a
///   curve, ends the iteration and is returned.
///
/// The batch strictly grows until the iteration stops, so it stops. On a
/// curve that steps up between measured batches it stops within one
/// application per measured batch: the map is constant between two
/// measured batches, so no two growing iterates share that range.
///
/// `next` is only ever given a batch of at least 1: batch sizes start at one
/// request, so a result of 0 is taken as 1.
pub(super) fn solve_batch_fixed_point<E>(
    mut next: impl FnMut(u32) -> Result<u32, E>,
) -> Result<BatchFixedPoint, E> {
    let mut batch = 1_u32;
    let mut iterations = 1_u32;
    loop {
        let following = next(batch)?.max(1);
        if following <= batch {
            return Ok(BatchFixedPoint {
                batch,
                iterations,
                oscillated: following < batch,
            });
        }
        batch = following;
        iterations += 1;
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use super::*;

    /// Run the iteration on a map given as a table: `table[b - 1]` is the
    /// batch that follows `b`. Returns the result and every batch the map
    /// was asked about, in order.
    fn solve_table(table: &[u32]) -> (BatchFixedPoint, Vec<u32>) {
        let mut asked = Vec::new();
        let result = solve_batch_fixed_point(|batch| {
            asked.push(batch);
            Ok::<_, Infallible>(table[batch as usize - 1])
        })
        .unwrap();
        (result, asked)
    }

    /// Hand-traced: 1 → 1 stops at once; 1 → 3 → 4 → 4 stops when 4 maps to
    /// itself, on the third application.
    #[test]
    fn stops_at_the_first_batch_that_maps_to_itself() {
        let (result, asked) = solve_table(&[1]);
        assert_eq!(
            result,
            BatchFixedPoint {
                batch: 1,
                iterations: 1,
                oscillated: false
            }
        );
        assert_eq!(asked, [1]);

        let (result, asked) = solve_table(&[3, 9, 4, 4]);
        assert_eq!(
            result,
            BatchFixedPoint {
                batch: 4,
                iterations: 3,
                oscillated: false
            }
        );
        assert_eq!(asked, [1, 3, 4]);
    }

    /// Hand-traced turns. 1 → 2 → 1 turns back on the starting batch and
    /// stops at 2. 1 → 5 → 3 stops at 5 without asking about 3. 1 → 9 → 2
    /// stops at 9, the largest batch reached.
    #[test]
    fn a_batch_that_maps_to_a_smaller_one_is_reported_as_oscillating() {
        let (result, asked) = solve_table(&[2, 1]);
        assert_eq!(
            result,
            BatchFixedPoint {
                batch: 2,
                iterations: 2,
                oscillated: true
            }
        );
        assert_eq!(asked, [1, 2]);

        let (result, asked) = solve_table(&[5, 0, 5, 0, 3]);
        assert_eq!(
            result,
            BatchFixedPoint {
                batch: 5,
                iterations: 2,
                oscillated: true
            }
        );
        assert_eq!(asked, [1, 5]);

        let (result, asked) = solve_table(&[9, 6, 0, 2, 0, 4, 0, 0, 2]);
        assert_eq!(
            result,
            BatchFixedPoint {
                batch: 9,
                iterations: 2,
                oscillated: true
            }
        );
        assert_eq!(asked, [1, 9]);
    }

    /// An error from the map ends the iteration with that error, after the
    /// batches that led to it: 1 → 2 → 4, and 4 is refused.
    #[test]
    fn an_error_from_the_map_is_returned() {
        let mut asked = Vec::new();
        let error = solve_batch_fixed_point(|batch| {
            asked.push(batch);
            if batch > 3 {
                Err(format!("batch {batch} was not measured"))
            } else {
                Ok(batch * 2)
            }
        })
        .unwrap_err();
        assert_eq!(error, "batch 4 was not measured");
        assert_eq!(asked, [1, 2, 4]);
    }

    /// Batch sizes start at one request: a map that answers 0 is read as
    /// answering 1, so the map is never asked about batch 0. 1 → 0 is the
    /// fixed point 1, and 1 → 2 → 0 turns back at 2.
    #[test]
    fn a_zero_result_is_taken_as_one_request() {
        let ask = |answers: [u32; 2]| {
            let mut asked = Vec::new();
            let result = solve_batch_fixed_point(|batch| {
                asked.push(batch);
                Ok::<_, Infallible>(answers[batch as usize - 1])
            })
            .unwrap();
            (result, asked)
        };

        let (result, asked) = ask([0, 0]);
        assert_eq!((result.batch, result.oscillated), (1, false));
        assert_eq!(asked, [1]);

        let (result, asked) = ask([2, 0]);
        assert_eq!((result.batch, result.oscillated), (2, true));
        assert_eq!(asked, [1, 2]);
    }
}
