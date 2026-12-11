// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Admission of an aggregated engine at each measured share.
//!
//! An aggregated engine performs prefill and decode on one slice of a GPU,
//! under deterministic or Poisson arrivals.
//! [`AggregatedEngine::evaluate`] fills one [`ShareReport`] per
//! measured share, in ascending order of ϕ. The per-GPU compute and memory
//! tests belong to the packing step.
//!
//! # The procedure at one share
//!
//! 1. **Solve the cycle**: from a decode batch of one, split
//!    `1/R = T_p,max + T_decode`, compute `ν = T_decode / F_d^real + n_F` and
//!    `n_c = OSL / ν`, and set the batch to `⌈n_c⌉` until it stops growing.
//!    A share whose prefill does not fit the arrival interval has no cycle.
//! 2. **Latency ceilings**: arrival interval `T_p,max ≤ 1/R` and TTFT
//!    `T_p,max ≤ TTFT_max` (the arrival interval strictly for Poisson
//!    arrivals), and ITL `F_d^real ≤ ITL_max`, which
//!    [`ItlPolicy::EveryGap`] extends to the mixed pass.
//! 3. **Occupancy**: the duty cycle `u_p + u_d ≤ 1`, or stability
//!    `ρ_agg < 1` for Poisson arrivals.
//! 4. **Reliability**, Poisson only: the queue ceiling
//!    `l_max = ⌊(TTFT_max − T_p,max) / T_eff⌋` and the survival chain with
//!    tick `T_eff`.
//! 5. **Memory** `K_agg = K_oh + b_agg γ (ISL + OSL)`, sized as [`Sizing`]
//!    says.
//! 6. **The residency bracket** `OSL · F_d^real ≤ T_d,max ≤ OSL · F_mixed`,
//!    a diagnostic only.
//!
//! Every check that can be evaluated is, also after an earlier failure, so
//! each share carries its full data.
//!
//! # Choices this module makes
//!
//! - **Products with `R` are divisions by `1/R`**, computed once. Then
//!   `T_p,max ≤ 1/R`, `T_decode ≥ 0` and `u_p ≤ 1` agree in floating point,
//!   so `b_p = ⌈u_p⌉` is 1 whenever a cycle exists.
//! - **A batch iteration that cycles is evaluated at its largest batch and
//!   flagged.** A validated curve cannot cycle ([`solve_batch_fixed_point`]);
//!   the flag keeps a change to the lookup from understating a batch.
//! - **Conservative sizing applies to both arrival processes.** The upper
//!   limit of the bracket, with `F_mixed` at the solved batch,
//!   bounds the decode batch under either; it never sizes below nominal.
//! - **A queue ceiling above [`MAX_QUEUE_CEILING`] is evaluated at that
//!   maximum**, which can only lower survival: a pass is valid and a failure
//!   is a conservative refusal.

use super::curves::{BatchLookup, BatchSeries, ShareCurve, ShareCurves};
use super::error::{AdmissionError, AdmissionResult, CurveLookupError};
use super::fixed_point::{BatchFixedPoint, solve_batch_fixed_point};
use super::queueing::{MAX_QUEUE_CEILING, evaluate_reliability};
use super::share::Share;
use super::types::{
    AggregatedCycle, Arrivals, Check, Comparison, ItlPolicy, MeasuredTimes, QueueReport,
    ReliabilityTarget, ResidencyBracket, ShareReport, Sizing, Verdict, WorkerMemory,
};

/// Slack, in seconds, allowed on each side of the residency bracket before
/// the residency is reported as outside it. At either limit of the bracket
/// the residency equals the limit, and rounding can put it an ulp beyond.
const BRACKET_TOLERANCE_S: f64 = 1e-12;

/// An aggregated engine as its request gives it, checked at the request
/// boundary: the curves, and what the evaluation reads of the request.
pub(super) struct AggregatedEngine<'a> {
    /// The engine's curves; the workload and `γ` are theirs.
    pub curves: &'a ShareCurves,
    /// `TTFT_max`, in seconds.
    pub ttft_max_s: f64,
    /// `ITL_max`, in seconds.
    pub itl_max_s: f64,
    /// `1/R`, in seconds: finite.
    pub arrival_interval_s: f64,
    pub arrivals: Arrivals<'a>,
    /// Changes memory only.
    pub sizing: Sizing,
    /// Whether the ITL ceiling also bounds the mixed pass.
    pub itl_policy: ItlPolicy,
}

/// The measured times at one decode batch and the split of the arrival
/// interval they imply, `1/R = T_p,max + T_decode`.
#[derive(Clone, Copy, Debug)]
struct Pass {
    batch: u32,
    /// `F_mixed(ϕ, b_d)`.
    mixed: BatchLookup,
    /// `F_d^GPU(ϕ, b_d)`: engine occupancy.
    decode_gpu: BatchLookup,
    /// `F_d^real(ϕ, b_d)`: request residency.
    decode_real: BatchLookup,
    /// `T_p,max = n_F F_mixed`.
    prefill_time_s: f64,
    /// `T_decode = 1/R − T_p,max`.
    decode_window_s: f64,
}

/// Why a share has no solved cycle.
#[derive(Debug)]
enum Unsolved {
    /// The curve cannot answer a lookup the cycle needs.
    Lookup(CurveLookupError),
    /// Prefill at this batch does not fit the arrival interval.
    NoDecodeWindow(Pass),
}

impl AggregatedEngine<'_> {
    /// Evaluate the engine at every measured share, in ascending order of
    /// ϕ, whether or not the share is admissible.
    ///
    /// A share that cannot serve the model is not an error: its verdict is
    /// not admissible and names the first blocking reason. An error is a
    /// quantity that could not be computed.
    ///
    /// `cycle`, `memory` and the engine's other quantities are present
    /// together, exactly when the cycle was solved: a share lacks one when
    /// it lacks a measurement the procedure needs, or when prefill does not
    /// fit the arrival interval, and its verdict says which. An admissible
    /// share always has them.
    pub fn evaluate(&self) -> AdmissionResult<Vec<ShareReport>> {
        self.curves
            .shares()
            .iter()
            .map(|curve| self.evaluate_share(curve))
            .collect()
    }

    fn evaluate_share(&self, curve: &ShareCurve) -> AdmissionResult<ShareReport> {
        let mut report = ShareReport::unevaluated(curve.share());
        // Iterate b_d → ⌈n_c⌉ from a batch of one.
        let fixed_point = solve_batch_fixed_point(|batch| {
            self.pass(curve, batch)
                .map(|pass| batch_ceiling(self.cycles_per_request(&pass).1))
        });
        match fixed_point {
            Ok(fixed_point) => self.evaluate_at(curve, fixed_point, &mut report)?,
            Err(unsolved) => self.report_unsolved(unsolved, &mut report),
        }
        Ok(report)
    }

    /// The measured times at `batch` with the split of the arrival interval,
    /// or the reason the cycle cannot be solved there: a missing or
    /// out-of-range measurement, or a prefill that leaves no decode window
    /// (`T_decode < 0`, or `≤ 0` under Poisson arrivals).
    fn pass(&self, curve: &ShareCurve, batch: u32) -> Result<Pass, Unsolved> {
        let lookup = |series| curve.series_at(series, batch).map_err(Unsolved::Lookup);
        let mixed = lookup(BatchSeries::Mixed)?;
        let decode_real = lookup(BatchSeries::DecodeReal)?;
        let decode_gpu = lookup(BatchSeries::DecodeGpu)?;
        let prefill_time_s = f64::from(self.curves.workload().prefill_passes()) * mixed.value_s;
        let pass = Pass {
            batch,
            mixed,
            decode_gpu,
            decode_real,
            prefill_time_s,
            decode_window_s: self.arrival_interval_s - prefill_time_s,
        };
        if self.arrival_interval_check(&pass).passed {
            Ok(pass)
        } else {
            Err(Unsolved::NoDecodeWindow(pass))
        }
    }

    /// `ν = T_decode / F_d^real + n_F` and `n_c = OSL / ν` at a pass.
    fn cycles_per_request(&self, pass: &Pass) -> (f64, f64) {
        let tokens_per_cycle = pass.decode_window_s / pass.decode_real.value_s
            + f64::from(self.curves.workload().prefill_passes());
        (
            tokens_per_cycle,
            f64::from(self.curves.workload().osl) / tokens_per_cycle,
        )
    }

    /// Prefill must complete within the arrival interval: `T_p,max ≤ 1/R`
    /// for deterministic arrivals, and strictly for Poisson arrivals, where
    /// equality already makes the queue unstable.
    fn arrival_interval_check(&self, pass: &Pass) -> Check {
        let comparison = match self.arrivals {
            Arrivals::Deterministic => Comparison::AtMost,
            Arrivals::Poisson(_) => Comparison::LessThan,
        };
        Check::new(
            "arrival_interval",
            pass.prefill_time_s,
            comparison,
            self.arrival_interval_s,
        )
    }

    /// The latency ceilings at one batch.
    fn record_latency_checks(&self, pass: &Pass, verdict: &mut Verdict) {
        verdict.record(self.arrival_interval_check(pass));
        // A request that does not wait has TTFT = T_p,max: for Poisson
        // arrivals this is `l T_eff + T_p,max ≤ TTFT_max` with an empty queue.
        verdict.record(Check::new(
            "ttft_ceiling",
            pass.prefill_time_s,
            Comparison::AtMost,
            self.ttft_max_s,
        ));
        verdict.record(Check::new(
            "itl_ceiling",
            pass.decode_real.value_s,
            Comparison::AtMost,
            self.itl_max_s,
        ));
        if self.itl_policy == ItlPolicy::EveryGap {
            // Tokens emitted during mixed passes are spaced by F_mixed.
            verdict.record(Check::new(
                "itl_ceiling_mixed_pass",
                pass.mixed.value_s,
                Comparison::AtMost,
                self.itl_max_s,
            ));
        }
    }

    fn report_unsolved(&self, unsolved: Unsolved, report: &mut ShareReport) {
        match unsolved {
            Unsolved::Lookup(error) => report.verdict.block(error.name(), error.to_string()),
            Unsolved::NoDecodeWindow(pass) => {
                self.record_latency_checks(&pass, &mut report.verdict);
                report.notes.push(format!(
                    "the cycle was not solved: at decode batch {}, prefill takes {} s of the {} s \
                     arrival interval and leaves no time for decode-only passes",
                    pass.batch, pass.prefill_time_s, self.arrival_interval_s
                ));
            }
        }
    }

    /// The latency, occupancy, reliability and memory checks at the batch
    /// the iteration stopped at.
    fn evaluate_at(
        &self,
        curve: &ShareCurve,
        fixed_point: BatchFixedPoint,
        report: &mut ShareReport,
    ) -> AdmissionResult<()> {
        let share = curve.share();
        let pass = match self.pass(curve, fixed_point.batch) {
            Ok(pass) => pass,
            Err(unsolved) => {
                self.report_unsolved(unsolved, report);
                return Ok(());
            }
        };
        let osl = f64::from(self.curves.workload().osl);
        let (tokens_per_cycle, cycles_per_request) = self.cycles_per_request(&pass);
        // T_d,max = n_c / R.
        let decode_residency_s = cycles_per_request * self.arrival_interval_s;
        let prefill_duty = pass.prefill_time_s / self.arrival_interval_s;
        // Each decode step is shared by the max(1, n_c) requests generating
        // at once, so this is the engine time one request's decode takes.
        let decode_occupancy_s = osl * pass.decode_gpu.value_s / cycles_per_request.max(1.0);
        // T_eff and ρ_agg = R T_eff = u_p + u_d.
        let occupancy_s = pass.prefill_time_s + decode_occupancy_s;
        let utilization = occupancy_s / self.arrival_interval_s;

        let lower_s = osl * pass.decode_real.value_s;
        let upper_s = osl * pass.mixed.value_s;
        let cycle = AggregatedCycle {
            decode_batch: pass.batch,
            fixed_point_iterations: fixed_point.iterations,
            prefill_time_s: pass.prefill_time_s,
            decode_window_s: pass.decode_window_s,
            tokens_per_cycle,
            cycles_per_request,
            residency_bracket: ResidencyBracket {
                lower_s,
                upper_s,
                contains_residency: decode_residency_s >= lower_s - BRACKET_TOLERANCE_S
                    && decode_residency_s <= upper_s + BRACKET_TOLERANCE_S,
                above_lower_limit: decode_residency_s > lower_s,
            },
            prefill_duty,
            decode_duty: decode_occupancy_s / self.arrival_interval_s,
        };
        require_finite(
            share,
            &[
                ("tokens_per_cycle", tokens_per_cycle),
                ("decode_residency_s", decode_residency_s),
                ("residency_bracket.upper_s", upper_s),
                ("occupancy_s", occupancy_s),
                ("utilization", utilization),
            ],
        )?;
        // b_p = ⌈R T_p,max⌉: 1 whenever a cycle exists.
        let prefill_batch = batch_ceiling(prefill_duty);
        report.cycle = Some(cycle);
        report.prefill_batch = Some(prefill_batch);
        report.oscillated = fixed_point.oscillated;
        report.occupancy_time_s = Some(occupancy_s);
        report.utilization = Some(utilization);
        report.decode_residency_s = Some(decode_residency_s);
        report.measured = MeasuredTimes {
            mixed: Some(pass.mixed),
            decode_gpu: Some(pass.decode_gpu),
            decode_real: Some(pass.decode_real),
            ..MeasuredTimes::default()
        };
        if fixed_point.oscillated {
            report.notes.push(format!(
                "the decode batch did not settle: the iteration cycles, and the engine was \
                 evaluated at the largest batch of the cycle, {}, where n_c = {}",
                cycle.decode_batch, cycle.cycles_per_request
            ));
        }
        note_bracket(&pass, &cycle, decode_residency_s, &mut report.notes);

        self.record_latency_checks(&pass, &mut report.verdict);
        match self.arrivals {
            Arrivals::Deterministic => {
                report.verdict.record(Check::new(
                    "duty_cycle",
                    utilization,
                    Comparison::AtMost,
                    1.0,
                ));
            }
            Arrivals::Poisson(target) => {
                report.queue =
                    Some(self.queue(&cycle, occupancy_s, utilization, target, report)?);
            }
        }

        let (decode_batch, memory) = self.memory(curve, &pass, prefill_batch, &mut report.notes);
        require_finite(share, &[("memory.total_bytes", memory.total_bytes)])?;
        report.decode_batch = Some(decode_batch);
        report.memory = Some(memory);
        Ok(())
    }

    /// Stability, the queue ceiling `⌊(TTFT_max − T_p,max) / T_eff⌋`, and
    /// the reliability target on the survival chain with tick `T_eff` and
    /// utilization `ρ_agg`.
    fn queue(
        &self,
        cycle: &AggregatedCycle,
        occupancy_s: f64,
        utilization: f64,
        target: &ReliabilityTarget,
        report: &mut ShareReport,
    ) -> AdmissionResult<QueueReport> {
        let stable = report.verdict.record(Check::new(
            "stability",
            utilization,
            Comparison::LessThan,
            1.0,
        ));
        // A request behind l others waits l T_eff and then needs its own
        // prefill, so l T_eff + T_p,max ≤ TTFT_max.
        let ceiling = ((self.ttft_max_s - cycle.prefill_time_s) / occupancy_s).floor();
        let has_ceiling = report.verdict.record(Check::new(
            "queue_ceiling",
            ceiling,
            Comparison::AtLeast,
            0.0,
        ));

        let mut queue = QueueReport {
            // The cast saturates; the ceiling is finite.
            ceiling: ceiling as i64,
            capped: false,
            reliability: None,
        };
        if stable && has_ceiling {
            queue.capped = ceiling > f64::from(MAX_QUEUE_CEILING);
            let evaluated_ceiling = if queue.capped {
                report.notes.push(format!(
                    "the queue ceiling l_max = {ceiling} exceeds the largest supported ceiling \
                     {MAX_QUEUE_CEILING}; reliability was evaluated at {MAX_QUEUE_CEILING}. A \
                     lower ceiling can only lower survival, so a pass is valid and a failure is \
                     a conservative refusal"
                ));
                MAX_QUEUE_CEILING
            } else {
                ceiling as u32
            };
            let reliability =
                evaluate_reliability(utilization, evaluated_ceiling, occupancy_s, target).map_err(
                    |error| {
                        AdmissionError::from(error).scoped(format_args!("share {}", report.share))
                    },
                )?;
            report.verdict.record(reliability.check());
            queue.reliability = Some(reliability);
        }
        Ok(queue)
    }

    /// `K_agg = K_oh + b_agg γ (ISL + OSL)` with `b_agg = b_p + b_d`, and
    /// the decode batch `b_d` sized as [`Sizing`] says:
    /// nominal, the cycle's batch; conservative, `⌈OSL · F_mixed · R⌉`, the
    /// upper limit of the residency bracket, and never less than nominal.
    fn memory(
        &self,
        curve: &ShareCurve,
        pass: &Pass,
        prefill_batch: u32,
        notes: &mut Vec<String>,
    ) -> (u32, WorkerMemory) {
        let decode_batch = match self.sizing {
            Sizing::Nominal => pass.batch,
            Sizing::Conservative => {
                // b_d^upper = ⌈OSL · F_mixed · R⌉: the batch at the upper
                // limit of the residency bracket.
                let upper_batch = batch_ceiling(
                    f64::from(self.curves.workload().osl) * pass.mixed.value_s
                        / self.arrival_interval_s,
                );
                if upper_batch < pass.batch {
                    notes.push(format!(
                        "conservative sizing gives a decode batch of {upper_batch}, below the \
                         nominal batch {}; memory is sized for the nominal batch",
                        pass.batch
                    ));
                }
                upper_batch.max(pass.batch)
            }
        };
        let engine_batch = u64::from(prefill_batch) + u64::from(decode_batch);
        // Every admitted request is reserved its peak footprint of
        // ISL + OSL tokens.
        let tokens_per_request =
            u64::from(self.curves.workload().isl) + u64::from(self.curves.workload().osl);
        let kv_cache_bytes =
            engine_batch as f64 * self.curves.kv_bytes_per_token() * tokens_per_request as f64;
        (
            decode_batch,
            WorkerMemory::new(curve.fixed_overhead_bytes(), kv_cache_bytes),
        )
    }
}

/// Report a residency outside its bracket. Never an admission failure.
fn note_bracket(
    pass: &Pass,
    cycle: &AggregatedCycle,
    decode_residency_s: f64,
    notes: &mut Vec<String>,
) {
    let bracket = &cycle.residency_bracket;
    let advice = format!(
        "an aggregated engine cannot generate faster than a dedicated decode worker on the \
         same share, so check decode_real_s ({} s) against mixed_s ({} s) at batch {}",
        pass.decode_real.value_s, pass.mixed.value_s, cycle.decode_batch
    );
    if !bracket.contains_residency {
        notes.push(format!(
            "decode residency T_d,max = {} s is outside its bracket [{}, {}] s: \
             {advice}",
            decode_residency_s, bracket.lower_s, bracket.upper_s
        ));
    } else if !bracket.above_lower_limit {
        notes.push(format!(
            "decode residency T_d,max = {} s is not above its lower limit {} s: \
             {advice}",
            decode_residency_s, bracket.lower_s
        ));
    }
}

/// `⌈requests⌉` as a batch size. A batch holds at least one request.
fn batch_ceiling(requests: f64) -> u32 {
    // The cast saturates at the ends of the range.
    (requests.ceil() as u32).max(1)
}

/// Refuse a derived quantity that left the float range instead of reporting
/// it. Only inputs far outside any real deployment can cause this.
fn require_finite(share: Share, quantities: &[(&str, f64)]) -> AdmissionResult<()> {
    match quantities.iter().find(|(_, value)| !value.is_finite()) {
        None => Ok(()),
        Some((name, value)) => Err(AdmissionError::Numerical(format!(
            "share {share}: {name} is not finite ({value})"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    use super::super::curves::ShareCurveEntry;
    use super::super::error::ReliabilityError;
    use super::super::queueing::ReliabilityMeasure;
    use super::super::test_support::{
        assert_close, assert_within, check, check_names, curves, only, share, sla, workload,
    };
    use super::super::types::Sla;
    use super::*;

    /// The KV-cache footprint `γ` per token, in bytes, of every test curve.
    const GAMMA: f64 = 147_456.0;

    /// One measured share with the three series an aggregated engine reads
    /// and a fixed overhead of 8e9 bytes.
    fn entry(
        phi: f64,
        batch: &[u32],
        mixed_s: &[f64],
        decode_gpu_s: &[f64],
        decode_real_s: &[f64],
    ) -> ShareCurveEntry {
        ShareCurveEntry {
            phi,
            fixed_overhead_bytes: 8.0e9,
            prefill_chunk_s: None,
            batch: batch.to_vec(),
            mixed_s: Some(mixed_s.to_vec()),
            decode_gpu_s: Some(decode_gpu_s.to_vec()),
            decode_real_s: Some(decode_real_s.to_vec()),
        }
    }

    /// The engine of `curves` under `sla`, which gives both ceilings, with
    /// nominal sizing and the mean ITL policy.
    fn engine<'a>(
        curves: &'a ShareCurves,
        sla: &Sla,
        arrivals: Arrivals<'a>,
    ) -> AggregatedEngine<'a> {
        AggregatedEngine {
            curves,
            ttft_max_s: sla.ttft_max_s.unwrap(),
            itl_max_s: sla.itl_max_s.unwrap(),
            arrival_interval_s: 1.0 / sla.rate_rps,
            arrivals,
            sizing: Sizing::Nominal,
            itl_policy: ItlPolicy::Mean,
        }
    }

    /// Deterministic arrivals with nominal sizing and the mean ITL policy.
    fn deterministic(curves: &ShareCurves, sla: &Sla) -> Vec<ShareReport> {
        engine(curves, sla, Arrivals::Deterministic)
            .evaluate()
            .unwrap()
    }

    /// Poisson arrivals with nominal sizing and the mean ITL policy.
    fn poisson(curves: &ShareCurves, sla: &Sla, target: ReliabilityTarget) -> Vec<ShareReport> {
        engine(curves, sla, Arrivals::Poisson(&target))
            .evaluate()
            .unwrap()
    }

    /// The decode batch as sized for memory and the engine batch
    /// `b_agg = b_p + b_d` it gives.
    fn memory_batches(report: &ShareReport) -> (u32, u32) {
        let decode_batch = report.decode_batch.expect("memory is sized");
        (decode_batch, report.prefill_batch.unwrap() + decode_batch)
    }

    fn blocking_reason(evaluation: &ShareReport) -> &str {
        assert!(!evaluation.verdict.admissible);
        evaluation
            .verdict
            .blocking_reason
            .as_deref()
            .expect("a blocked share names its reason")
    }

    /// A worked example: Qwen3-4B at ISL/OSL = 2048/64 with one prefill
    /// chunk, `F_mixed` = 0.705 s, `F_d^real` = 24.30 ms and
    /// `OSL · F_d^GPU` = 0.428 s. The share of this point is not known; 0.25
    /// is only a label.
    fn worked_example() -> ShareCurves {
        curves(
            workload(2048, 64, 2048),
            GAMMA,
            vec![entry(0.25, &[1], &[0.705], &[0.428 / 64.0], &[0.02430])],
        )
    }

    /// A curve whose times grow with the batch, measured at batches 1, 2
    /// and 4.
    fn batch_dependent() -> ShareCurves {
        curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![entry(
                0.5,
                &[1, 2, 4],
                &[0.4, 0.5, 0.6],
                &[0.010, 0.012, 0.014],
                &[0.020, 0.035, 0.035],
            )],
        )
    }

    /// Hand arithmetic on the worked example at R = 0.25:
    /// T_decode = 4 − 0.705 = 3.295 s; ν = 3.295 / 0.0243 + 1 = 136.597;
    /// n_c = 64 / ν = 0.469; T_d,max = 4 n_c = 1.874 s; the bracket is
    /// (64 × 0.0243, 64 × 0.705) = (1.555, 45.1) s; b_p = b_d = 1;
    /// u_p = 0.25 × 0.705 = 0.17625; u_d = 0.25 × 0.428 = 0.107 since
    /// n_c < 1; their sum is 0.28325. Tolerances match the rounding of the
    /// values to three or four digits.
    #[test]
    fn cycle_matches_a_hand_calculation() {
        let evaluation = only(deterministic(&worked_example(), &sla(0.25, 10.0, 0.05)));
        assert_eq!(evaluation.share, share(0.25));

        let cycle = evaluation.cycle.expect("the cycle is solved");
        assert_eq!(cycle.prefill_time_s, 0.705);
        assert_within(cycle.decode_window_s, 3.295, 1e-12);
        assert_within(cycle.tokens_per_cycle, 136.597, 5e-4);
        assert_within(cycle.cycles_per_request, 0.469, 5e-4);
        assert_within(evaluation.decode_residency_s.unwrap(), 1.874, 5e-4);
        assert_within(cycle.residency_bracket.lower_s, 1.555, 5e-4);
        assert_within(cycle.residency_bracket.upper_s, 45.1, 0.05);
        assert!(cycle.residency_bracket.contains_residency);
        assert!(cycle.residency_bracket.above_lower_limit);
        assert_eq!(
            (evaluation.prefill_batch.unwrap(), cycle.decode_batch),
            (1, 1)
        );
        assert_eq!(
            (cycle.fixed_point_iterations, evaluation.oscillated),
            (1, false)
        );

        assert_within(cycle.prefill_duty, 0.17625, 1e-12);
        assert_within(cycle.decode_duty, 0.107, 1e-12);
        assert_within(evaluation.utilization.unwrap(), 0.28325, 1e-12);

        // b_agg = b_p + b_d = 2.
        assert!(evaluation.memory.is_some(), "memory is sized");
        assert_eq!(memory_batches(&evaluation), (1, 2));

        assert!(evaluation.verdict.admissible);
        assert_eq!(
            check_names(&evaluation.verdict),
            [
                "arrival_interval",
                "ttft_ceiling",
                "itl_ceiling",
                "duty_cycle"
            ]
        );
        assert!(evaluation.queue.is_none(), "no queue without queueing");
        assert!(evaluation.notes.is_empty(), "{:?}", evaluation.notes);
    }

    /// T_p,max = 0.705 s, T_eff = 1.133 s and TTFT_max = 10 s give
    /// l_max = ⌊(10 − 0.705) / 1.133⌋ = 8, whereas a dedicated prefill worker
    /// would tolerate ⌊10 / 0.705⌋ − 1 = 13, which is what
    /// `⌊(TTFT_max − T_p,max) / T_eff⌋` reduces to if the engine performed
    /// no decode.
    ///
    /// T_eff = 1.133 s follows from the worked example's inputs:
    /// 0.705 + 0.428 with n_c < 1. By hand, ρ_agg = 0.25 × 1.133 = 0.28325.
    #[test]
    fn queue_ceiling_counts_decode_occupancy() {
        let target = ReliabilityTarget::WindowTicks {
            p_tol: 0.5,
            window_ticks: 10,
        };
        let service = sla(0.25, 10.0, 0.05);
        let evaluation = only(poisson(&worked_example(), &service, target));
        assert!(evaluation.cycle.is_some());
        assert_within(evaluation.occupancy_time_s.unwrap(), 1.133, 1e-12);
        assert_within(evaluation.utilization.unwrap(), 0.28325, 1e-12);

        let queue = evaluation.queue.expect("poisson arrivals queue");
        assert_eq!(queue.ceiling, 8);
        assert!(!queue.capped);
        let reliability = queue.reliability.expect("the chain is evaluated");
        assert_eq!(reliability.l_max(), 8);
        assert_eq!(reliability.tick_s(), evaluation.occupancy_time_s.unwrap());
        assert_eq!(reliability.utilization(), evaluation.utilization.unwrap());
        assert_eq!(
            check_names(&evaluation.verdict),
            [
                "arrival_interval",
                "ttft_ceiling",
                "itl_ceiling",
                "stability",
                "queue_ceiling",
                "sla_violation_probability"
            ]
        );
        assert!(evaluation.verdict.admissible);

        // An engine whose decode occupies it for a nanosecond per request
        // has T_eff = T_p,max to nine digits, the dedicated-prefill limit.
        let no_decode = curves(
            workload(2048, 1, 2048),
            GAMMA,
            vec![entry(0.25, &[1], &[0.705], &[1e-9], &[0.02430])],
        );
        let evaluation = only(poisson(&no_decode, &service, target));
        assert_eq!(evaluation.queue.unwrap().ceiling, 13);
    }

    /// At ISL/OSL = 2048/64, R = 0.25 and F_mixed = 0.705 s, nominal sizing
    /// gives b_d = 1 (b_agg = 2) and conservative sizing gives
    /// b_d = ⌈64 × 0.705 × 0.25⌉ = 12 (b_agg = 13). Conservative sizing
    /// affects only memory.
    ///
    /// Memory by hand from `K_agg = K_oh + b_agg γ (ISL + OSL)` with
    /// γ = 147456 and K_oh = 8e9: one
    /// request holds 147456 × (2048 + 64) = 311,427,072 bytes, so the KV
    /// cache is 622,854,144 bytes for 2 requests and 4,048,551,936 for 13.
    #[test]
    fn conservative_sizing_changes_only_memory() {
        let curves = worked_example();
        let service = sla(0.25, 10.0, 0.05);
        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 60.0 };
        let sized = |arrivals, sizing| {
            let engine = AggregatedEngine {
                sizing,
                ..engine(&curves, &service, arrivals)
            };
            only(engine.evaluate().unwrap())
        };

        let nominal = sized(Arrivals::Poisson(&target), Sizing::Nominal);
        let memory = nominal.memory.unwrap();
        assert_eq!(memory_batches(&nominal), (1, 2));
        assert_eq!(memory.fixed_overhead_bytes, 8.0e9);
        assert_eq!(memory.kv_cache_bytes, 622_854_144.0);
        assert_eq!(memory.total_bytes, 8_622_854_144.0);

        let conservative = sized(Arrivals::Poisson(&target), Sizing::Conservative);
        let memory = conservative.memory.unwrap();
        assert_eq!(memory_batches(&conservative), (12, 13));
        assert_eq!(memory.kv_cache_bytes, 4_048_551_936.0);
        assert_eq!(memory.total_bytes, 12_048_551_936.0);

        // Only memory differs: the cycle, the queue and the verdict are
        // those of nominal sizing.
        assert_eq!(conservative.cycle, nominal.cycle);
        assert_eq!(conservative.cycle.unwrap().decode_batch, 1);
        assert_eq!(conservative.queue, nominal.queue);
        assert_eq!(conservative.verdict, nominal.verdict);
        assert!(conservative.notes.is_empty(), "{:?}", conservative.notes);

        // The bracket is derived for the deterministic cycle, so its upper
        // limit sizes the batch there as well.
        let deterministic = sized(Arrivals::Deterministic, Sizing::Conservative);
        assert_eq!(memory_batches(&deterministic).1, 13);
    }

    /// The 15.4-minute worked example of the queueing tests, through Poisson
    /// admission: at R = 0.7 requests/s with T_eff = 1 s, T_p,max = 0.5 s
    /// and TTFT_max = 7 s, ρ_agg = 0.7, l_max = ⌊(7 − 0.5) / 1⌋ = 6, each
    /// tick is 1 s, and the mean time to first violation is 921.4 ticks,
    /// 15.4 minutes. With the same chain and a window of 40 ticks,
    /// P_SLA = 0.96652, as in the queueing tests.
    ///
    /// The curve realizes those service times: one chunk with
    /// F_mixed = 0.5 s, and OSL · F_d^GPU = 10 × 0.05 = 0.5 s with n_c < 1
    /// (by hand, n_c = 10 / (0.928571 / 0.05 + 1) = 0.511), so
    /// T_eff = 0.5 + 0.5 = 1 s.
    #[test]
    fn poisson_admission_reproduces_the_15_4_minute_example() {
        let curves = curves(
            workload(2048, 10, 2048),
            GAMMA,
            vec![entry(0.5, &[1], &[0.5], &[0.05], &[0.05])],
        );
        let service = sla(0.7, 7.0, 0.1);

        let fifteen_minutes = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 900.0 };
        let evaluation = only(poisson(&curves, &service, fifteen_minutes));
        let cycle = evaluation.cycle.unwrap();
        assert_eq!(cycle.prefill_time_s, 0.5);
        assert_within(evaluation.occupancy_time_s.unwrap(), 1.0, 1e-12);
        assert_within(evaluation.utilization.unwrap(), 0.7, 1e-12);
        assert_within(cycle.cycles_per_request, 0.511, 5e-4);
        let queue = evaluation.queue.unwrap();
        assert_eq!(queue.ceiling, 6);
        let ReliabilityMeasure::MeanTimeToViolation {
            mean_time_to_violation_s,
            ..
        } = queue.reliability.unwrap().measure()
        else {
            panic!("a horizon-free target reports the mean time to violation");
        };
        assert_within(mean_time_to_violation_s / 60.0, 15.4, 0.05);
        assert_within(mean_time_to_violation_s, 921.4, 0.1);
        assert!(evaluation.verdict.admissible);
        assert!(check(&evaluation.verdict, "mean_time_to_violation_s").passed);

        // The same engine does not last an hour on average.
        let one_hour = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 3600.0 };
        let evaluation = only(poisson(&curves, &service, one_hour));
        assert!(
            blocking_reason(&evaluation).starts_with("mean_time_to_violation_s failed"),
            "{:?}",
            evaluation.verdict
        );
        assert!(evaluation.memory.is_some(), "memory is still reported");

        // A 40 s window is 40 ticks of T_eff = 1 s.
        for (p_tol, admissible) in [(0.96, true), (0.97, false)] {
            let window = ReliabilityTarget::WindowSeconds {
                p_tol,
                window_s: 40.0,
            };
            let evaluation = only(poisson(&curves, &service, window));
            let ReliabilityMeasure::Window {
                p_sla,
                window_ticks,
                ..
            } = evaluation.queue.unwrap().reliability.unwrap().measure()
            else {
                panic!("a windowed target reports the survival probability");
            };
            assert_eq!(window_ticks, 40);
            assert_within(p_sla, 0.96652, 5e-6);
            assert_eq!(evaluation.verdict.admissible, admissible, "P_tol {p_tol}");
        }
    }

    /// Batch inflation: the approximation
    /// `OSL F_d / T_decode = R · OSL · F_d / (1 − u_p)` exceeds the exact
    /// `n_c = OSL / ν` by the ratio `1 + n_F F_d / T_decode`.
    ///
    /// By hand, with four chunks (ISL 2048, c_p 512), F_mixed = 0.2 s,
    /// F_d^real = 25 ms, OSL = 256 and R = 0.25: T_p,max = 0.8 s,
    /// T_decode = 3.2 s and u_p = 0.2. The approximation is
    /// 256 × 0.025 / 3.2 = 2 (and 0.25 × 256 × 0.025 / 0.8 = 2), the ratio
    /// is 1 + 4 × 0.025 / 3.2 = 1.03125, and the exact value is
    /// ν = 3.2 / 0.025 + 4 = 132, n_c = 256 / 132 = 64/33.
    ///
    /// With F_d^GPU = 12.5 ms,
    /// `T_eff = T_p,max + OSL · F_d^GPU / max(1, n_c)` gives
    /// T_eff = 0.8 + 256 × 0.0125 × 33/64 = 0.8 + 1.65 = 2.45 s, so
    /// u_d = 1.65 / 4 = 0.4125 and ρ_agg = 0.6125.
    #[test]
    fn exact_cycles_per_request_differ_from_the_approximation_by_the_stated_ratio() {
        let curves = curves(
            workload(2048, 256, 512),
            GAMMA,
            vec![entry(
                0.5,
                &[1, 2],
                &[0.2, 0.2],
                &[0.0125, 0.0125],
                &[0.025, 0.025],
            )],
        );
        let evaluation = only(deterministic(&curves, &sla(0.25, 10.0, 0.1)));
        let cycle = evaluation.cycle.unwrap();
        assert_within(cycle.prefill_time_s, 0.8, 1e-12);
        assert_within(cycle.decode_window_s, 3.2, 1e-12);
        assert_within(cycle.tokens_per_cycle, 132.0, 1e-9);
        assert_within(cycle.cycles_per_request, 64.0 / 33.0, 1e-12);
        assert_within(cycle.cycles_per_request * 1.03125, 2.0, 1e-12);
        assert_eq!(cycle.decode_batch, 2);

        assert_within(cycle.prefill_duty, 0.2, 1e-12);
        assert_within(evaluation.occupancy_time_s.unwrap(), 2.45, 1e-12);
        assert_within(cycle.decode_duty, 0.4125, 1e-12);
        assert_within(evaluation.utilization.unwrap(), 0.6125, 1e-12);
        assert_eq!(
            check(&evaluation.verdict, "duty_cycle").value,
            evaluation.utilization.unwrap()
        );
        // T_d,max = n_c / R = 256/33 s, inside [256 × 0.025, 256 × 0.2].
        assert_within(evaluation.decode_residency_s.unwrap(), 256.0 / 33.0, 1e-12);
        assert_within(cycle.residency_bracket.lower_s, 6.4, 1e-12);
        assert_within(cycle.residency_bracket.upper_s, 51.2, 1e-12);
        assert!(cycle.residency_bracket.contains_residency);
        assert!(evaluation.verdict.admissible);
    }

    /// A worked example of Poisson admission: Qwen3-4B at 2048/256, R = 0.1,
    /// TTFT_max = 20 s, ITL_max = 100 ms, τ_min = 1 h. At share 0.20 prefill
    /// takes 269 ms and a decode step 15.0 ms; at 0.15 they take 415 ms and
    /// 19.8 ms, and K_oh is 8 GiB at both. Both shares pass the inter-token
    /// latency and stability checks, share 0.15 is rejected on the
    /// reliability target, and the smallest admitted share is therefore
    /// 0.20.
    ///
    /// The inputs are rounded and give one decode figure, used here for both
    /// F_d^GPU and F_d^real, so the utilizations are checked only roughly,
    /// against ρ_agg ≈ 0.40 and 0.53. The exact expectations are from an
    /// independent implementation of the cycle and the survival chain on the
    /// same inputs, with T_eff and l_max by hand:
    /// T_eff = 0.269 + 256 × 0.015 = 4.109 s, l_max = ⌊19.731 / 4.109⌋ = 4
    /// and τ̄ = 38874.3 s (10.8 h) at 0.20; T_eff = 0.415 + 256 × 0.0198 =
    /// 5.4838 s, l_max = ⌊19.585 / 5.4838⌋ = 3 and τ̄ = 2060.60 s (34.3 min)
    /// at 0.15.
    ///
    /// Memory by hand: 8 GiB + 2 × 147456 × 2304
    /// = 8,589,934,592 + 679,477,248 bytes.
    #[test]
    fn poisson_admits_share_0_20_and_rejects_share_0_15_on_reliability() {
        let eight_gib = 8.0 * 1024.0 * 1024.0 * 1024.0;
        let measured = |phi, prefill_s, decode_step_s| ShareCurveEntry {
            fixed_overhead_bytes: eight_gib,
            ..entry(phi, &[1], &[prefill_s], &[decode_step_s], &[decode_step_s])
        };
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![measured(0.20, 0.269, 0.0150), measured(0.15, 0.415, 0.0198)],
        );
        let one_hour = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 3600.0 };
        let evaluations = poisson(&curves, &sla(0.1, 20.0, 0.1), one_hour);
        let mean_time_to_violation_s =
            |evaluation: &ShareReport| check(&evaluation.verdict, "mean_time_to_violation_s").value;

        let [overpack, optimal] = evaluations.as_slice() else {
            panic!("both measured shares are evaluated");
        };
        assert_eq!((overpack.share, optimal.share), (share(0.15), share(0.20)));

        // Share 0.20: admitted.
        assert!(optimal.verdict.admissible, "{:?}", optimal.verdict);
        assert!(optimal.cycle.is_some());
        assert_within(optimal.utilization.unwrap(), 0.40, 0.025);
        assert_within(optimal.occupancy_time_s.unwrap(), 4.109, 1e-9);
        assert_eq!(optimal.queue.unwrap().ceiling, 4);
        let tau_s = mean_time_to_violation_s(optimal);
        assert!((tau_s - 38874.3).abs() < 1e-3 * 38874.3, "{tau_s} s");
        assert_eq!(optimal.memory.unwrap().total_bytes, 9_269_411_840.0);

        // Share 0.15: every check but the reliability target passes.
        assert!(
            blocking_reason(overpack).starts_with("mean_time_to_violation_s failed"),
            "{:?}",
            overpack.verdict
        );
        let failed: Vec<&str> = overpack
            .verdict
            .checks
            .iter()
            .filter(|check| !check.passed)
            .map(|check| check.name.as_str())
            .collect();
        assert_eq!(failed, ["mean_time_to_violation_s"]);
        assert!(overpack.cycle.is_some());
        assert_within(overpack.utilization.unwrap(), 0.53, 0.025);
        assert_within(overpack.occupancy_time_s.unwrap(), 5.4838, 1e-9);
        assert_eq!(overpack.queue.unwrap().ceiling, 3);
        let tau_s = mean_time_to_violation_s(overpack);
        assert!((tau_s - 2060.60).abs() < 1e-3 * 2060.60, "{tau_s} s");
    }

    /// Every measured share is evaluated, in ascending order, whether or not
    /// it is admissible.
    ///
    /// By hand at R = 0.25, OSL = 64, one chunk, TTFT_max = 1 s and
    /// ITL_max = 30 ms: share 0.10 misses the TTFT ceiling (2.0 s) and the
    /// ITL ceiling (50 ms); 0.25 meets TTFT (0.9 s) and misses ITL (40 ms);
    /// 0.50 (0.6 s, 25 ms) and 1.00 (0.4 s, 20 ms) meet both, and their
    /// duty cycles are far below one (0.15 + 0.16 at 0.50).
    #[test]
    fn every_measured_share_is_evaluated_in_ascending_order() {
        let batch = [1, 8];
        let flat = |phi, mixed_s, decode_gpu_s, decode_real_s| {
            entry(
                phi,
                &batch,
                &[mixed_s; 2],
                &[decode_gpu_s; 2],
                &[decode_real_s; 2],
            )
        };
        // Listed out of order, as a file may be.
        let measured = curves(
            workload(2048, 64, 2048),
            GAMMA,
            vec![
                flat(1.00, 0.4, 0.008, 0.020),
                flat(0.10, 2.0, 0.020, 0.050),
                flat(0.50, 0.6, 0.010, 0.025),
                flat(0.25, 0.9, 0.015, 0.040),
            ],
        );
        let service = sla(0.25, 1.0, 0.03);
        let evaluations = deterministic(&measured, &service);

        let shares: Vec<Share> = evaluations.iter().map(|e| e.share).collect();
        assert_eq!(shares, [share(0.10), share(0.25), share(0.50), share(1.00)]);
        let admissible: Vec<bool> = evaluations.iter().map(|e| e.verdict.admissible).collect();
        assert_eq!(admissible, [false, false, true, true]);
        assert!(blocking_reason(&evaluations[0]).starts_with("ttft_ceiling failed"));
        assert!(!check(&evaluations[0].verdict, "itl_ceiling").passed);
        assert!(blocking_reason(&evaluations[1]).starts_with("itl_ceiling failed"));
        // An inadmissible share still reports its cycle and its memory.
        assert!(
            evaluations
                .iter()
                .all(|e| e.cycle.is_some() && e.memory.is_some())
        );

        // A curve that is not monotone in the share: 0.25 now
        // decodes in 25 ms and 0.50 in 40 ms. The smallest admissible share
        // lies below an inadmissible one, which is still reported.
        let not_monotone = curves(
            workload(2048, 64, 2048),
            GAMMA,
            vec![
                flat(0.10, 2.0, 0.020, 0.050),
                flat(0.25, 0.9, 0.015, 0.025),
                flat(0.50, 0.6, 0.010, 0.040),
                flat(1.00, 0.4, 0.008, 0.020),
            ],
        );
        let evaluations = deterministic(&not_monotone, &service);
        let admissible: Vec<bool> = evaluations.iter().map(|e| e.verdict.admissible).collect();
        assert_eq!(admissible, [false, true, false, true]);

        // No measured share meets a 1 ms ITL ceiling; every one is reported.
        let evaluations = deterministic(&measured, &sla(0.25, 1.0, 0.001));
        assert_eq!(evaluations.len(), 4);
        assert!(evaluations.iter().all(|e| !e.verdict.admissible));
    }

    /// `T_p,max = 1/R` exactly: R = 2 and one chunk of 0.5 s.
    ///
    /// Deterministic arrivals accept it (`T_p,max ≤ 1/R`) and solve the
    /// cycle at its upper limit: with T_decode = 0, ν → n_F, so
    /// n_c → OSL / n_F and T_d,max → OSL · F_mixed. Here n_F = 1 and
    /// OSL = 4, so ν = 1, n_c = 4, b_d = 4 and T_d,max = 4 × 0.5 = 2 s, the
    /// upper end of the bracket. Prefill fills the whole cycle (u_p = 1),
    /// so the duty cycle fails: by hand
    /// u_d = 2 × 4 × 0.005 / 4 = 0.01 and u_p + u_d = 1.01 > 1.
    ///
    /// Poisson arrivals refuse it at the first check, which is strict
    /// (`T_p,max < 1/R`), and
    /// no cycle is solved.
    #[test]
    fn prefill_equal_to_the_arrival_interval_is_solved_only_for_deterministic_arrivals() {
        let at = |mixed_s: f64| {
            curves(
                workload(2048, 4, 2048),
                GAMMA,
                vec![entry(0.5, &[1, 4], &[mixed_s; 2], &[0.005; 2], &[0.01; 2])],
            )
        };
        let service = sla(2.0, 10.0, 0.1);
        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 60.0 };

        let evaluation = only(deterministic(&at(0.5), &service));
        let arrival = check(&evaluation.verdict, "arrival_interval");
        assert!(arrival.passed);
        assert_eq!((arrival.value, arrival.limit), (0.5, 0.5));
        assert_eq!(arrival.comparison, Comparison::AtMost);
        let cycle = evaluation.cycle.expect("deterministic arrivals solve it");
        assert_eq!(cycle.decode_window_s, 0.0);
        assert_eq!(cycle.tokens_per_cycle, 1.0);
        assert_eq!(cycle.cycles_per_request, 4.0);
        assert_eq!(cycle.decode_batch, 4);
        assert_eq!(evaluation.decode_residency_s.unwrap(), 2.0);
        assert_eq!(cycle.residency_bracket.upper_s, 2.0);
        assert!(cycle.residency_bracket.contains_residency);
        assert_eq!(
            (cycle.prefill_duty, evaluation.prefill_batch.unwrap()),
            (1.0, 1)
        );
        assert_within(cycle.decode_duty, 0.01, 1e-12);
        let duty = check(&evaluation.verdict, "duty_cycle");
        assert_within(duty.value, 1.01, 1e-12);
        assert!(!duty.passed);
        assert!(blocking_reason(&evaluation).starts_with("duty_cycle failed"));

        let evaluation = only(poisson(&at(0.5), &service, target));
        let arrival = check(&evaluation.verdict, "arrival_interval");
        assert!(!arrival.passed);
        assert_eq!(arrival.comparison, Comparison::LessThan);
        assert!(blocking_reason(&evaluation).starts_with("arrival_interval failed"));
        assert!(evaluation.cycle.is_none());
        assert!(evaluation.queue.is_none());
        assert!(evaluation.memory.is_none());
        // The latency ceilings are still reported at the batch reached.
        assert_eq!(
            check_names(&evaluation.verdict),
            ["arrival_interval", "ttft_ceiling", "itl_ceiling"]
        );
        assert!(evaluation.notes[0].contains("the cycle was not solved"));

        // One step either side of the boundary.
        let above = only(deterministic(&at(0.51), &service));
        assert!(!check(&above.verdict, "arrival_interval").passed);
        assert!(above.cycle.is_none());
        let below = only(poisson(&at(0.49), &service, target));
        assert!(check(&below.verdict, "arrival_interval").passed);
        assert!(below.cycle.is_some());
    }

    /// A share that lacks a series the engine reads is inadmissible with the
    /// lookup's own message, and the other shares are still evaluated: one
    /// file may serve only one deployment.
    #[test]
    fn a_share_without_a_needed_series_is_inadmissible_with_the_lookup_message() {
        let complete = |phi| entry(phi, &[1], &[0.705], &[0.0067], &[0.0243]);
        let curves = curves(
            workload(2048, 64, 2048),
            GAMMA,
            vec![
                ShareCurveEntry {
                    mixed_s: None,
                    ..complete(0.1)
                },
                ShareCurveEntry {
                    decode_gpu_s: None,
                    ..complete(0.2)
                },
                ShareCurveEntry {
                    decode_real_s: None,
                    ..complete(0.3)
                },
                // A share measured for a disaggregated prefill worker only.
                ShareCurveEntry {
                    phi: 0.4,
                    fixed_overhead_bytes: 8.0e9,
                    prefill_chunk_s: Some(0.7),
                    batch: Vec::new(),
                    mixed_s: None,
                    decode_gpu_s: None,
                    decode_real_s: None,
                },
                complete(0.5),
            ],
        );
        let evaluations = deterministic(&curves, &sla(0.25, 10.0, 0.05));
        assert_eq!(evaluations.len(), 5);
        for (evaluation, reason) in evaluations.iter().zip([
            "missing mixed_s",
            "missing decode_gpu_s",
            "missing decode_real_s",
            "missing mixed_s",
        ]) {
            assert_eq!(blocking_reason(evaluation), reason);
            assert!(evaluation.verdict.checks.is_empty());
            assert!(evaluation.cycle.is_none() && evaluation.memory.is_none());
        }
        assert!(evaluations[4].verdict.admissible);
    }

    /// A decode batch beyond the measured range is refused, not
    /// extrapolated. By hand at R = 0.25 and OSL = 256 with F_mixed = 0.4 s
    /// and F_d^real = 20 ms: ν = 3.6 / 0.02 + 1 = 181 and
    /// n_c = 256 / 181 = 1.41, so the engine holds 2 generating requests,
    /// but only batch 1 was measured. Measuring batch 2 (at the same times)
    /// resolves it: the batch settles at 2.
    #[test]
    fn a_decode_batch_beyond_the_measured_range_is_inadmissible() {
        let service = sla(0.25, 10.0, 0.1);
        let narrow = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![entry(0.5, &[1], &[0.4], &[0.01], &[0.02])],
        );
        let evaluation = only(deterministic(&narrow, &service));
        let expected = CurveLookupError::BatchBeyondMeasured {
            field: "mixed_s",
            batch: 2,
            max_measured_batch: 1,
        };
        assert_eq!(blocking_reason(&evaluation), expected.to_string());
        assert!(blocking_reason(&evaluation).contains("not extrapolated"));
        assert!(evaluation.cycle.is_none() && evaluation.memory.is_none());

        let wide = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![entry(0.5, &[1, 2], &[0.4; 2], &[0.01; 2], &[0.02; 2])],
        );
        let evaluation = only(deterministic(&wide, &service));
        assert!(evaluation.verdict.admissible);
        assert_eq!(evaluation.cycle.unwrap().decode_batch, 2);
    }

    /// Forward-pass times that grow with the batch move the fixed point.
    /// Hand trace at R = 0.25 (1/R = 4 s), OSL = 256, one chunk, with the
    /// curve of `batch_dependent`:
    ///
    /// - b = 1: F_mixed 0.4, F_d^real 0.020. T_decode = 3.6,
    ///   ν = 3.6 / 0.02 + 1 = 181, n_c = 256 / 181 = 1.41, so b = 2.
    /// - b = 2: F_mixed 0.5, F_d^real 0.035. T_decode = 3.5,
    ///   ν = 3.5 / 0.035 + 1 = 101, n_c = 256 / 101 = 2.53, so b = 3.
    /// - b = 3 steps up to the measurement at batch 4: F_mixed 0.6,
    ///   F_d^real 0.035 (first measured at batch 2). T_decode = 3.4,
    ///   ν = 3.4 / 0.035 + 1 = 687/7, n_c = 1792/687 = 2.61, so b = 3 again.
    ///
    /// The batch settles at 3 after three applications of the map. At that
    /// batch, T_d,max = 4 × 1792/687 s; F_d^GPU = 14 ms gives
    /// OSL · F_d^GPU / n_c = 3.584 × 687/1792 = 1.374 s, so
    /// T_eff = 0.6 + 1.374 = 1.974 s and ρ_agg = 0.4935. Had the batch-1
    /// times held at every batch, the batch would have settled at 2.
    #[test]
    fn batch_dependent_times_move_the_fixed_point() {
        let service = sla(0.25, 10.0, 0.1);
        let evaluation = only(deterministic(&batch_dependent(), &service));
        let cycle = evaluation.cycle.unwrap();
        assert_eq!(cycle.decode_batch, 3);
        assert_eq!(
            (cycle.fixed_point_iterations, evaluation.oscillated),
            (3, false)
        );
        assert_eq!(
            evaluation.measured,
            MeasuredTimes {
                prefill_chunk_s: None,
                mixed: Some(BatchLookup {
                    value_s: 0.6,
                    measured_batch: 4,
                    envelope_batch: 4
                }),
                decode_gpu: Some(BatchLookup {
                    value_s: 0.014,
                    measured_batch: 4,
                    envelope_batch: 4
                }),
                decode_real: Some(BatchLookup {
                    value_s: 0.035,
                    measured_batch: 4,
                    envelope_batch: 2
                }),
            }
        );
        assert_within(cycle.prefill_time_s, 0.6, 1e-12);
        assert_within(cycle.decode_window_s, 3.4, 1e-12);
        assert_within(cycle.tokens_per_cycle, 687.0 / 7.0, 1e-9);
        assert_within(cycle.cycles_per_request, 1792.0 / 687.0, 1e-12);
        assert_within(
            evaluation.decode_residency_s.unwrap(),
            4.0 * 1792.0 / 687.0,
            1e-12,
        );
        assert_within(evaluation.occupancy_time_s.unwrap(), 1.974, 1e-12);
        assert_within(evaluation.utilization.unwrap(), 0.4935, 1e-12);
        assert!(evaluation.memory.is_some());
        assert_eq!(memory_batches(&evaluation), (3, 4));
        assert!(evaluation.verdict.admissible);
        assert!(evaluation.notes.is_empty(), "{:?}", evaluation.notes);

        let flat = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![entry(0.5, &[1, 2, 4], &[0.4; 3], &[0.010; 3], &[0.020; 3])],
        );
        let evaluation = only(deterministic(&flat, &service));
        assert_eq!(evaluation.cycle.unwrap().decode_batch, 2);
    }

    /// A batch iteration that cycles is evaluated at the largest batch of
    /// the cycle and flagged; it is not an admission failure.
    ///
    /// The cycle is handed in, because a validated curve cannot produce one
    /// (see `validated_curves_never_oscillate`). On the curve of
    /// `batch_dependent`, batch 4 reads the same measurements as batch 3,
    /// so n_c = 1792/687 = 2.61 there (the trace of
    /// `batch_dependent_times_move_the_fixed_point`): the map sends 4 back
    /// to 3, and the engine is sized for 4 generating requests, not 3.
    #[test]
    fn an_oscillating_batch_is_evaluated_at_its_largest_batch_and_flagged() {
        let curves = batch_dependent();
        let engine = engine(&curves, &sla(0.25, 10.0, 0.1), Arrivals::Deterministic);
        let curve = &curves.shares()[0];
        let mut evaluation = ShareReport::unevaluated(curve.share());
        let cycle_of_batches = BatchFixedPoint {
            batch: 4,
            iterations: 6,
            oscillated: true,
        };
        engine
            .evaluate_at(curve, cycle_of_batches, &mut evaluation)
            .unwrap();

        let cycle = evaluation.cycle.unwrap();
        assert_eq!(cycle.decode_batch, 4);
        assert!(evaluation.oscillated);
        assert_eq!(cycle.fixed_point_iterations, 6);
        assert_within(cycle.cycles_per_request, 1792.0 / 687.0, 1e-12);
        assert!(evaluation.memory.is_some());
        assert_eq!(memory_batches(&evaluation), (4, 5));
        assert!(evaluation.verdict.admissible);
        assert_eq!(evaluation.notes.len(), 1, "{:?}", evaluation.notes);
        assert!(evaluation.notes[0].contains("did not settle"));
        assert!(evaluation.notes[0].contains("largest batch of the cycle, 4"));
    }

    /// The batch lookup is non-decreasing in the batch, so `n_c` is, so the
    /// iterates from a batch of one only grow: on a validated curve the
    /// iteration settles at a fixed point `b_d = ⌈n_c(b_d)⌉` within one
    /// application per measured batch, or leaves the measured range. Seeded
    /// random curves, with series that are not monotone as measured, never
    /// oscillate.
    #[test]
    fn validated_curves_never_oscillate() {
        const MEASURED_BATCHES: u32 = 16;
        let batch: Vec<u32> = (1..=MEASURED_BATCHES).collect();
        let mut rng = StdRng::seed_from_u64(0x0A66_C7C1);
        let mut series = |low: f64, high: f64| -> Vec<f64> {
            batch.iter().map(|_| rng.random_range(low..high)).collect()
        };
        let (mut solved, mut moved, mut refused) = (0, 0, 0);
        for trial in 0..400_u32 {
            let measured = entry(
                0.5,
                &batch,
                &series(0.02, 0.30),
                &series(0.002, 0.03),
                &series(0.004, 0.05),
            );
            let osl = 16 + (trial * 37) % 500;
            let rate_rps = 0.2 + f64::from(trial % 9) * 0.2;
            let curves = curves(workload(2048, osl, 2048), GAMMA, vec![measured]);
            let evaluation = only(deterministic(&curves, &sla(rate_rps, 100.0, 1.0)));
            let Some(cycle) = evaluation.cycle else {
                refused += 1;
                continue;
            };
            solved += 1;
            assert!(!evaluation.oscillated, "trial {trial}: {cycle:?}");
            assert_eq!(
                f64::from(cycle.decode_batch),
                cycle.cycles_per_request.ceil().max(1.0),
                "trial {trial}: {cycle:?}"
            );
            assert!(cycle.fixed_point_iterations <= MEASURED_BATCHES + 1);
            moved += u32::from(cycle.fixed_point_iterations > 2);
        }
        // The sweep must exercise iterations that move, and shares that are
        // refused, for the assertions above to mean anything.
        assert!(
            solved >= 100 && moved >= 30 && refused >= 30,
            "solved {solved}, moved {moved}, refused {refused}"
        );
    }

    /// If ITL_max bounds every inter-token gap rather than the mean, the
    /// condition becomes F_mixed ≤ ITL_max. In the worked example
    /// F_d^real = 24.3 ms meets a 50 ms ceiling and F_mixed = 705 ms does
    /// not.
    #[test]
    fn every_gap_policy_also_bounds_the_mixed_pass() {
        let curves = worked_example();
        let with_policy = |itl_max_s, itl_policy| {
            only(
                AggregatedEngine {
                    itl_policy,
                    ..engine(
                        &curves,
                        &sla(0.25, 10.0, itl_max_s),
                        Arrivals::Deterministic,
                    )
                }
                .evaluate()
                .unwrap(),
            )
        };

        let mean = with_policy(0.05, ItlPolicy::Mean);
        assert!(mean.verdict.admissible);
        assert!(!check_names(&mean.verdict).contains(&"itl_ceiling_mixed_pass"));

        let every_gap = with_policy(0.05, ItlPolicy::EveryGap);
        assert!(check(&every_gap.verdict, "itl_ceiling").passed);
        let mixed = check(&every_gap.verdict, "itl_ceiling_mixed_pass");
        assert_eq!((mixed.value, mixed.limit), (0.705, 0.05));
        assert_eq!(mixed.comparison, Comparison::AtMost);
        assert!(!mixed.passed);
        assert!(blocking_reason(&every_gap).starts_with("itl_ceiling_mixed_pass failed"));
        // Only the verdict differs.
        assert_eq!(every_gap.cycle, mean.cycle);
        assert_eq!(every_gap.memory, mean.memory);

        let loose = with_policy(1.0, ItlPolicy::EveryGap);
        assert!(loose.verdict.admissible);
        assert!(check(&loose.verdict, "itl_ceiling_mixed_pass").passed);
    }

    /// A queue ceiling above the supported maximum is evaluated at the
    /// maximum and says so. By hand at R = 1 with F_mixed = 5 ms, OSL = 8
    /// and F_d^GPU = 0.1 ms (n_c = 8 / 996 < 1): T_eff = 0.005 + 0.0008
    /// = 5.8 ms. TTFT_max = 60 s gives l_max = ⌊59.995 / 0.0058⌋ = 10343,
    /// above 1023; TTFT_max = 5 s gives ⌊4.995 / 0.0058⌋ = 861, within it.
    #[test]
    fn a_queue_ceiling_above_the_supported_maximum_is_evaluated_at_the_maximum() {
        let curves = curves(
            workload(2048, 8, 2048),
            GAMMA,
            vec![entry(1.0, &[1], &[0.005], &[0.0001], &[0.001])],
        );
        // One tick keeps the 1024-state chain cheap in a debug build.
        let target = ReliabilityTarget::WindowTicks {
            p_tol: 0.999,
            window_ticks: 1,
        };

        let evaluation = only(poisson(&curves, &sla(1.0, 60.0, 0.1), target));
        let queue = evaluation.queue.unwrap();
        assert_eq!(queue.ceiling, 10343);
        assert!(queue.capped);
        assert_eq!(queue.reliability.unwrap().l_max(), MAX_QUEUE_CEILING);
        // The check reports the computed ceiling, not the evaluated one.
        assert_eq!(check(&evaluation.verdict, "queue_ceiling").value, 10343.0);
        assert!(evaluation.verdict.admissible);
        assert_eq!(evaluation.notes.len(), 1, "{:?}", evaluation.notes);
        assert!(evaluation.notes[0].contains("l_max = 10343"));
        assert!(evaluation.notes[0].contains("evaluated at 1023"));

        let evaluation = only(poisson(&curves, &sla(1.0, 5.0, 0.1), target));
        let queue = evaluation.queue.unwrap();
        assert_eq!(queue.ceiling, 861);
        assert!(!queue.capped);
        assert_eq!(queue.reliability.unwrap().l_max(), 861);
        assert!(evaluation.notes.is_empty(), "{:?}", evaluation.notes);
    }

    /// Stability and a non-negative queue ceiling are checks, and the chain
    /// is not built when either fails.
    ///
    /// Unstable, by hand at R = 1 with F_mixed = 0.5 s, OSL = 100 and both
    /// decode times 10 ms: ν = 0.5 / 0.01 + 1 = 51, n_c = 100/51 = 1.96
    /// (b_d = 2), T_eff = 0.5 + 100 × 0.01 × 51/100 = 1.01 s, so
    /// ρ_agg = 1.01 although prefill fits the interval. With TTFT_max = 5 s
    /// the ceiling is still ⌊4.5 / 1.01⌋ = 4.
    ///
    /// Negative ceiling, with OSL = 10 instead: n_c = 10/51 < 1,
    /// T_eff = 0.5 + 0.1 = 0.6 s, and TTFT_max = 0.3 s is shorter than
    /// prefill alone, so l_max = ⌊−0.2 / 0.6⌋ = −1.
    #[test]
    fn an_unstable_queue_or_a_negative_ceiling_is_a_failed_check_without_a_chain() {
        let at_osl = |osl| {
            curves(
                workload(2048, osl, 2048),
                GAMMA,
                vec![entry(0.5, &[1, 2], &[0.5; 2], &[0.01; 2], &[0.01; 2])],
            )
        };
        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 60.0 };

        let unstable = only(poisson(&at_osl(100), &sla(1.0, 5.0, 0.1), target));
        assert!(check(&unstable.verdict, "arrival_interval").passed);
        let stability = check(&unstable.verdict, "stability");
        assert_within(stability.value, 1.01, 1e-12);
        assert_eq!(stability.comparison, Comparison::LessThan);
        assert!(blocking_reason(&unstable).starts_with("stability failed"));
        let queue = unstable.queue.unwrap();
        assert_eq!(queue.ceiling, 4);
        assert_eq!((queue.capped, queue.reliability), (false, None));
        assert_eq!(
            check_names(&unstable.verdict),
            [
                "arrival_interval",
                "ttft_ceiling",
                "itl_ceiling",
                "stability",
                "queue_ceiling"
            ]
        );
        assert!(unstable.memory.is_some());

        let too_slow = only(poisson(&at_osl(10), &sla(1.0, 0.3, 0.1), target));
        assert!(check(&too_slow.verdict, "stability").passed);
        assert_within(too_slow.utilization.unwrap(), 0.6, 1e-12);
        let ceiling = check(&too_slow.verdict, "queue_ceiling");
        assert_eq!((ceiling.value, ceiling.limit), (-1.0, 0.0));
        assert!(!ceiling.passed);
        let queue = too_slow.queue.unwrap();
        assert_eq!((queue.ceiling, queue.reliability), (-1, None));
        // The TTFT ceiling fails first: prefill alone is too slow.
        assert!(blocking_reason(&too_slow).starts_with("ttft_ceiling failed"));
    }

    /// An engine that is busy for the whole cycle is feasible under
    /// deterministic arrivals (`u_p + u_d ≤ 1`) and unstable under Poisson
    /// arrivals (the queue is stable only if `ρ_agg < 1`).
    ///
    /// By hand at R = 1 with F_mixed = 0.5 s, OSL = 10 and both decode
    /// times 50 ms: ν = 0.5 / 0.05 + 1 = 11 and n_c = 10/11 < 1, so
    /// u_p = 0.5, u_d = 10 × 0.05 = 0.5 and T_eff = 1 s = 1/R.
    #[test]
    fn a_full_duty_cycle_is_feasible_only_for_deterministic_arrivals() {
        let curves = curves(
            workload(2048, 10, 2048),
            GAMMA,
            vec![entry(0.5, &[1], &[0.5], &[0.05], &[0.05])],
        );
        let service = sla(1.0, 10.0, 0.1);

        let evaluation = only(deterministic(&curves, &service));
        let cycle = evaluation.cycle.unwrap();
        assert_eq!((cycle.prefill_duty, cycle.decode_duty), (0.5, 0.5));
        let duty = check(&evaluation.verdict, "duty_cycle");
        assert_eq!((duty.value, duty.limit), (1.0, 1.0));
        assert_eq!(duty.comparison, Comparison::AtMost);
        assert!(evaluation.verdict.admissible);

        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 60.0 };
        let evaluation = only(poisson(&curves, &service, target));
        let stability = check(&evaluation.verdict, "stability");
        assert_eq!((stability.value, stability.limit), (1.0, 1.0));
        assert_eq!(stability.comparison, Comparison::LessThan);
        assert!(blocking_reason(&evaluation).starts_with("stability failed"));
        assert_eq!(evaluation.queue.unwrap().reliability, None);
    }

    /// The residency bracket is a diagnostic. A curve whose decode-only
    /// pass (50 ms) is slower than its mixed pass (20 ms) puts the residency
    /// outside the bracket; the share is still judged by its checks.
    ///
    /// By hand at R = 0.25, OSL = 640, one chunk: T_decode = 3.98 s,
    /// ν = 3.98 / 0.05 + 1 = 80.6, n_c = 640 / 80.6 = 7.94 (b_d = 8) and
    /// T_d,max = 31.76 s, below the "lower" limit 640 × 0.05 = 32 s and
    /// above the "upper" limit 640 × 0.02 = 12.8 s. Conservative sizing
    /// would give ⌈640 × 0.02 × 0.25⌉ = 4, below the nominal 8, so memory
    /// keeps 8.
    #[test]
    fn a_residency_outside_its_bracket_is_reported_and_does_not_decide_admission() {
        let inconsistent = curves(
            workload(2048, 640, 2048),
            GAMMA,
            vec![entry(0.5, &[1, 8], &[0.02; 2], &[0.01; 2], &[0.05; 2])],
        );
        let sized = |sizing| {
            only(
                AggregatedEngine {
                    sizing,
                    ..engine(
                        &inconsistent,
                        &sla(0.25, 10.0, 0.1),
                        Arrivals::Deterministic,
                    )
                }
                .evaluate()
                .unwrap(),
            )
        };

        let nominal = sized(Sizing::Nominal);
        let cycle = nominal.cycle.unwrap();
        assert_eq!(cycle.decode_batch, 8);
        assert_within(nominal.decode_residency_s.unwrap(), 31.76, 5e-3);
        let bracket = cycle.residency_bracket;
        assert_within(bracket.lower_s, 32.0, 1e-12);
        assert_within(bracket.upper_s, 12.8, 1e-12);
        assert!(!bracket.contains_residency);
        assert!(!bracket.above_lower_limit);
        assert!(nominal.verdict.admissible);
        assert_eq!(nominal.notes.len(), 1, "{:?}", nominal.notes);
        assert!(nominal.notes[0].contains("outside its bracket"));

        let conservative = sized(Sizing::Conservative);
        assert!(conservative.memory.is_some());
        assert_eq!(memory_batches(&conservative), (8, 9));
        assert!(
            conservative
                .notes
                .iter()
                .any(|note| note.contains("below the nominal batch 8")),
            "{:?}",
            conservative.notes
        );
    }

    /// Failures of the computation are errors that name the share, not
    /// verdicts.
    #[test]
    fn a_quantity_that_cannot_be_computed_is_an_error_naming_the_share() {
        // A window of 1e30 s is not a representable number of ticks.
        let endless = ReliabilityTarget::WindowSeconds {
            p_tol: 0.9,
            window_s: 1e30,
        };
        let platform = worked_example();
        let error = engine(
            &platform,
            &sla(0.25, 10.0, 0.05),
            Arrivals::Poisson(&endless),
        )
        .evaluate()
        .unwrap_err();
        assert!(
            matches!(
                error,
                AdmissionError::Reliability(ReliabilityError::InvalidQueue(_))
            ),
            "{error}"
        );
        assert!(error.to_string().contains("share 0.250"), "{error}");

        // T_decode / F_d^real = 1e300 / 1e-10 overflows a float.
        let extreme = curves(
            workload(2048, 64, 2048),
            GAMMA,
            vec![entry(0.25, &[1], &[0.705], &[1e-10], &[1e-10])],
        );
        let error = engine(&extreme, &sla(1e-300, 10.0, 0.05), Arrivals::Deterministic)
            .evaluate()
            .unwrap_err();
        assert!(matches!(error, AdmissionError::Numerical(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("share 0.250: tokens_per_cycle is not finite"),
            "{error}"
        );
    }

    /// The wire form omits what was not computed.
    #[test]
    fn the_wire_form_omits_what_was_not_computed() {
        let curves = curves(
            workload(2048, 256, 2048),
            GAMMA,
            vec![
                entry(0.20, &[1], &[0.269], &[0.0150], &[0.0150]),
                // Prefill of 12 s does not fit the 10 s arrival interval.
                entry(0.05, &[1], &[12.0], &[0.0500], &[0.0500]),
            ],
        );
        let one_hour = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 3600.0 };
        let service = sla(0.1, 20.0, 0.1);
        let queued = poisson(&curves, &service, one_hour);
        let json = serde_json::to_value(&queued).unwrap();
        let (unsolved, solved) = (&json[0], &json[1]);
        assert_eq!(solved["share"], 0.2);
        assert_eq!(solved["cycle"]["decode_batch"], 1);
        assert_eq!(solved["measured"]["mixed"]["value_s"], 0.269);
        assert_eq!(solved["measured"]["mixed"]["measured_batch"], 1);
        assert_eq!(
            solved["cycle"]["residency_bracket"]["contains_residency"],
            true
        );
        assert_eq!(solved["queue"]["ceiling"], 4);
        assert_eq!(solved["queue"]["capped"], false);
        assert_eq!(
            solved["queue"]["reliability"]["measure"]["criterion"],
            "mean_time_to_violation"
        );
        assert_eq!(
            (&solved["prefill_batch"], &solved["decode_batch"]),
            (&1.into(), &1.into())
        );
        assert!(
            solved.get("oscillated").is_none(),
            "a settled batch is omitted"
        );
        assert_eq!(solved["verdict"]["admissible"], true);
        assert!(solved.get("notes").is_none(), "empty notes are omitted");

        assert_eq!(unsolved["share"], 0.05);
        assert_eq!(unsolved["verdict"]["admissible"], false);
        for absent in ["cycle", "queue", "memory", "measured"] {
            assert!(unsolved.get(absent).is_none(), "{absent} is omitted");
        }
        assert_eq!(unsolved["notes"].as_array().unwrap().len(), 1);

        // Deterministic arrivals have no queue to report.
        let json = serde_json::to_value(deterministic(&curves, &service)).unwrap();
        assert!(json[1].get("queue").is_none());
    }

    /// End to end on synthetic Poisson traffic: one model on a whole GPU
    /// (the measured share 1.00) and on a quarter of one (0.25).
    ///
    /// Inputs: ISL/OSL = 2048/128 in one prefill chunk, measured at batches
    /// 1–8 with times flat in the batch. On the whole GPU F_mixed = 0.15 s,
    /// F_d^GPU = 6 ms and F_d^real = 8 ms; on the quarter 0.45 s, 14 ms and
    /// 18 ms. The SLA is TTFT_max = 10 s and ITL_max = 50 ms, and the
    /// reliability target is P_SLA ≥ 0.99 over a one-hour window.
    ///
    /// By hand, n_c < 1 at both rates and both shares, so
    /// `T_eff = T_p,max + OSL · F_d^GPU` gives
    /// T_eff = 0.15 + 128 × 0.006 = 0.918 s on the whole GPU and
    /// 0.45 + 128 × 0.014 = 2.242 s on the quarter, and
    /// `⌊(TTFT_max − T_p,max) / T_eff⌋` gives l_max = ⌊9.85 / 0.918⌋ = 10
    /// and ⌊9.55 / 2.242⌋ = 4. The window is ⌈3600 / 0.918⌉ = 3922 and
    /// ⌈3600 / 2.242⌉ = 1606 ticks. The probabilities and mean times are
    /// those of the survival chain.
    ///
    /// At R = 0.1 both shares are admitted. At R = 0.2 the whole GPU still
    /// is, while the quarter passes every latency and stability check and is
    /// refused on reliability: it would miss the TTFT ceiling within the
    /// hour with probability 0.28, and on average after 3.1 h. A violation
    /// probability far below 1e-10 is kept, not rounded to zero.
    #[test]
    fn poisson_admission_on_a_whole_gpu_and_a_fractional_share() {
        let flat = |phi, mixed_s, decode_gpu_s, decode_real_s| {
            entry(
                phi,
                &[1, 2, 4, 8],
                &[mixed_s; 4],
                &[decode_gpu_s; 4],
                &[decode_real_s; 4],
            )
        };
        let measured = curves(
            workload(2048, 128, 2048),
            GAMMA,
            vec![
                flat(1.00, 0.15, 0.006, 0.008),
                flat(0.25, 0.45, 0.014, 0.018),
            ],
        );
        let one_hour = ReliabilityTarget::WindowSeconds {
            p_tol: 0.99,
            window_s: 3600.0,
        };
        let window = |evaluation: &ShareReport| match evaluation
            .queue
            .and_then(|queue| queue.reliability)
            .expect("the chain is evaluated")
            .measure()
        {
            ReliabilityMeasure::Window {
                p_violation,
                window_ticks,
                ..
            } => (p_violation, window_ticks),
            other => panic!("a windowed target reports a window, found {other:?}"),
        };

        // (rate, share, admitted, blocking check, ρ_agg, p_violation)
        let expected = [
            (0.1, 0.25, true, None, 0.2242, 1.960669728061421e-3),
            (0.1, 1.00, true, None, 0.0918, 1.7256552453892727e-15),
            (
                0.2,
                0.25,
                false,
                Some("sla_violation_probability"),
                0.4484,
                2.755848132936352e-1,
            ),
            (0.2, 1.00, true, None, 0.1836, 6.37826531893242e-11),
        ];
        for (rate, phi, admitted, blocking, utilization, p_violation) in expected {
            let evaluations = poisson(&measured, &sla(rate, 10.0, 0.05), one_hour);
            let evaluation = evaluations
                .iter()
                .find(|evaluation| evaluation.share == share(phi))
                .unwrap();
            let whole = phi == 1.00;
            let context = format!("R = {rate}, share {phi}: {:?}", evaluation.verdict);
            assert_eq!(evaluation.verdict.admissible, admitted, "{context}");
            assert_eq!(
                evaluation.verdict.blocking_check.as_deref(),
                blocking,
                "{context}"
            );
            assert_within(
                evaluation.occupancy_time_s.unwrap(),
                if whole { 0.918 } else { 2.242 },
                1e-12,
            );
            assert_within(evaluation.utilization.unwrap(), utilization, 1e-12);
            assert_eq!(
                evaluation.queue.unwrap().ceiling,
                if whole { 10 } else { 4 }
            );
            let (actual, window_ticks) = window(evaluation);
            assert_eq!(window_ticks, if whole { 3922 } else { 1606 });
            assert_close(actual, p_violation, 1e-6);
            let reliability = check(&evaluation.verdict, "sla_violation_probability");
            assert_eq!((reliability.value, reliability.limit), (actual, 1.0 - 0.99));
            // Only reliability separates the two shares.
            let failed: Vec<&str> = evaluation
                .verdict
                .checks
                .iter()
                .filter(|check| !check.passed)
                .map(|check| check.name.as_str())
                .collect();
            assert_eq!(failed, blocking.as_slice(), "{context}");
        }

        // The same engines at R = 0.2 against a horizon-free target of one
        // day: τ̄ ≈ 1.8 million years on the whole GPU, 3.1 h on the quarter.
        let one_day = ReliabilityTarget::MeanTimeToViolation {
            tau_min_s: 86_400.0,
        };
        let evaluations = poisson(&measured, &sla(0.2, 10.0, 0.05), one_day);
        let [quarter, whole] = evaluations.as_slice() else {
            panic!("both measured shares are evaluated");
        };
        let tau_s =
            |evaluation: &ShareReport| check(&evaluation.verdict, "mean_time_to_violation_s").value;
        assert!(whole.verdict.admissible, "{:?}", whole.verdict);
        assert_close(tau_s(whole), 56_380_704_760_933.945, 1e-6);
        assert!(
            blocking_reason(quarter).starts_with("mean_time_to_violation_s failed"),
            "{:?}",
            quarter.verdict
        );
        assert_close(tau_s(quarter), 11_146.610_664_313_439, 1e-6);
    }
}
