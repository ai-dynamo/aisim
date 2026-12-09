// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SLA and policy inputs, and the result shape every per-share evaluation
//! shares.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};

use super::error::{ColocationError, ColocationResult};

/// The service-level agreement of one model (paper Table 3).
///
/// The workload shape (ISL, OSL, chunk size) is not part of the SLA here: it
/// comes from the curve file, because the curves were measured for it.
///
/// A ceiling is required by the workers that read it and optional for the
/// others: an aggregated engine reads both, a prefill worker reads only
/// `ttft_max_s` and a decode worker reads only `itl_max_s`. A ceiling a
/// worker does not read may be left out; when it is given it must still be
/// finite and positive, and it is otherwise ignored. A ceiling a worker
/// reads and does not find is an error that names the field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sla {
    /// Offered load `R`, in requests per second. Always required.
    pub rate_rps: f64,
    /// Ceiling `TTFT_max` on time to first token, in seconds. Required for
    /// an aggregated engine and a prefill worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_max_s: Option<f64>,
    /// Ceiling `ITL_max` on inter-token latency, in seconds. Required for
    /// an aggregated engine and a decode worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub itl_max_s: Option<f64>,
}

impl Sla {
    /// Require the rate, and every ceiling that is given, to be finite and
    /// positive. Whether a ceiling must be given depends on the worker:
    /// see [`Sla::required_ttft_max_s`] and [`Sla::required_itl_max_s`].
    pub fn validate(&self) -> ColocationResult<()> {
        require_positive("sla", "rate_rps", self.rate_rps)?;
        for (field, value) in [
            ("ttft_max_s", self.ttft_max_s),
            ("itl_max_s", self.itl_max_s),
        ] {
            if let Some(value) = value {
                require_positive("sla", field, value)?;
            }
        }
        Ok(())
    }

    /// `TTFT_max`, for a worker that reads it. `reader` names that worker
    /// in the error, such as `a prefill worker`.
    pub fn required_ttft_max_s(&self, reader: &str) -> ColocationResult<f64> {
        required_ceiling("ttft_max_s", self.ttft_max_s, reader)
    }

    /// `ITL_max`, for a worker that reads it. `reader` names that worker in
    /// the error, such as `a decode worker`.
    pub fn required_itl_max_s(&self, reader: &str) -> ColocationResult<f64> {
        required_ceiling("itl_max_s", self.itl_max_s, reader)
    }
}

/// A ceiling its reader needs: present, finite and positive.
fn required_ceiling(field: &str, value: Option<f64>, reader: &str) -> ColocationResult<f64> {
    let value = value.ok_or_else(|| {
        ColocationError::InvalidInput(format!("sla.{field} is required for {reader}"))
    })?;
    require_positive("sla", field, value)?;
    Ok(value)
}

/// How requests arrive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrivalProcess {
    /// One request exactly every `1/R` (paper Assumption A2, zero queueing).
    Deterministic,
    /// A Poisson process of rate `R` (paper §7 and §12). Requests may queue,
    /// so a [`ReliabilityTarget`] is required.
    Poisson,
}

impl ArrivalProcess {
    /// Enforce that a reliability target is given exactly when arrivals are
    /// Poisson, and pair the process with it.
    ///
    /// A target given with deterministic arrivals is rejected rather than
    /// ignored: under zero queueing there is no survival chain to test it
    /// against, so accepting it would report a guarantee that was not
    /// evaluated.
    pub fn with_target(self, target: Option<&ReliabilityTarget>) -> ColocationResult<Arrivals<'_>> {
        match (self, target) {
            (Self::Poisson, Some(target)) => {
                target.validate()?;
                Ok(Arrivals::Poisson(target))
            }
            (Self::Poisson, None) => Err(ColocationError::InvalidInput(
                "poisson arrivals require a reliability target".to_owned(),
            )),
            (Self::Deterministic, None) => Ok(Arrivals::Deterministic),
            (Self::Deterministic, Some(_)) => Err(ColocationError::InvalidInput(
                "a reliability target applies only to poisson arrivals".to_owned(),
            )),
        }
    }
}

/// An arrival process with the reliability target it requires, from
/// [`ArrivalProcess::with_target`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arrivals<'a> {
    /// [`ArrivalProcess::Deterministic`], which takes no target.
    Deterministic,
    /// [`ArrivalProcess::Poisson`] with its validated target.
    Poisson(&'a ReliabilityTarget),
}

/// The reliability a queueing worker must provide (paper Table 3, `P_tol`
/// and `τ_min`; Procedure 2 Step 7 and Procedure 5 Step 5).
///
/// # Serialized form
///
/// A mapping with exactly one of these field sets:
///
/// ```yaml
/// {p_tol: 0.99, window_s: 3600}     # survive a wall-clock window
/// {p_tol: 0.99, window_ticks: 40}   # survive a number of ticks
/// {tau_min_s: 3600}                 # horizon-free mean time to violation
/// ```
///
/// Any other combination is an error that names the offending fields.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ReliabilityTargetFields", into = "ReliabilityTargetFields")]
pub enum ReliabilityTarget {
    /// Meet the SLA throughout a wall-clock window with probability at least
    /// `p_tol`. The window is converted to `⌈window_s / Δt⌉` ticks, where the
    /// tick `Δt` is the worker's service time.
    WindowSeconds { p_tol: f64, window_s: f64 },
    /// Meet the SLA throughout `window_ticks` ticks with probability at least
    /// `p_tol` (the paper's `N`).
    WindowTicks { p_tol: f64, window_ticks: u64 },
    /// Require the mean time to the first SLA violation to be at least
    /// `tau_min_s` (paper §7.6 and §12.5).
    MeanTimeToViolation { tau_min_s: f64 },
}

impl ReliabilityTarget {
    /// Require `p_tol` in `[0, 1)` and a positive, finite window or `τ_min`.
    ///
    /// `p_tol = 1` is refused because no Poisson load meets it: at any
    /// positive utilization, with a finite queue ceiling and a window of at
    /// least one tick, more than `l_max + 1` arrivals in the first tick has
    /// positive probability, so a violation always does.
    pub fn validate(&self) -> ColocationResult<()> {
        match *self {
            Self::WindowSeconds { p_tol, window_s } => {
                require_p_tol(p_tol)?;
                require_positive("reliability", "window_s", window_s)
            }
            Self::WindowTicks {
                p_tol,
                window_ticks,
            } => {
                require_p_tol(p_tol)?;
                if window_ticks == 0 {
                    return Err(ColocationError::InvalidInput(
                        "reliability.window_ticks must be at least 1".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::MeanTimeToViolation { tau_min_s } => {
                require_positive("reliability", "tau_min_s", tau_min_s)
            }
        }
    }
}

/// `reliability.p_tol` in `[0, 1)`; see [`ReliabilityTarget::validate`].
fn require_p_tol(p_tol: f64) -> ColocationResult<()> {
    require_probability("reliability", "p_tol", p_tol)?;
    if p_tol < 1.0 {
        return Ok(());
    }
    Err(ColocationError::InvalidInput(
        "reliability.p_tol must be below 1: no Poisson load meets a target of 1, because \
         every window of at least one tick has a positive probability of violation"
            .to_owned(),
    ))
}

/// The flat serialized form of [`ReliabilityTarget`]. A field is either
/// left out or given a value; an explicit `null` is refused, so it cannot
/// select a different field set.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReliabilityTargetFields {
    #[serde(
        default,
        deserialize_with = "not_null",
        skip_serializing_if = "Option::is_none"
    )]
    p_tol: Option<f64>,
    #[serde(
        default,
        deserialize_with = "not_null",
        skip_serializing_if = "Option::is_none"
    )]
    window_s: Option<f64>,
    #[serde(
        default,
        deserialize_with = "not_null",
        skip_serializing_if = "Option::is_none"
    )]
    window_ticks: Option<u64>,
    #[serde(
        default,
        deserialize_with = "not_null",
        skip_serializing_if = "Option::is_none"
    )]
    tau_min_s: Option<f64>,
}

/// Read a field that is present as a value, never as `null`. Combined with
/// `#[serde(default)]`, a field left out is still `None`.
fn not_null<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

impl TryFrom<ReliabilityTargetFields> for ReliabilityTarget {
    type Error = ColocationError;

    fn try_from(fields: ReliabilityTargetFields) -> ColocationResult<Self> {
        let target = match fields {
            ReliabilityTargetFields {
                p_tol: Some(p_tol),
                window_s: Some(window_s),
                window_ticks: None,
                tau_min_s: None,
            } => Self::WindowSeconds { p_tol, window_s },
            ReliabilityTargetFields {
                p_tol: Some(p_tol),
                window_s: None,
                window_ticks: Some(window_ticks),
                tau_min_s: None,
            } => Self::WindowTicks {
                p_tol,
                window_ticks,
            },
            ReliabilityTargetFields {
                p_tol: None,
                window_s: None,
                window_ticks: None,
                tau_min_s: Some(tau_min_s),
            } => Self::MeanTimeToViolation { tau_min_s },
            other => {
                let given: Vec<&str> = [
                    ("p_tol", other.p_tol.is_some()),
                    ("window_s", other.window_s.is_some()),
                    ("window_ticks", other.window_ticks.is_some()),
                    ("tau_min_s", other.tau_min_s.is_some()),
                ]
                .into_iter()
                .filter_map(|(field, present)| present.then_some(field))
                .collect();
                return Err(ColocationError::InvalidInput(format!(
                    "reliability must be {{p_tol, window_s}}, {{p_tol, window_ticks}} or \
                     {{tau_min_s}}; found {{{}}}",
                    given.join(", ")
                )));
            }
        };
        target.validate()?;
        Ok(target)
    }
}

impl From<ReliabilityTarget> for ReliabilityTargetFields {
    fn from(target: ReliabilityTarget) -> Self {
        match target {
            ReliabilityTarget::WindowSeconds { p_tol, window_s } => Self {
                p_tol: Some(p_tol),
                window_s: Some(window_s),
                ..Self::default()
            },
            ReliabilityTarget::WindowTicks {
                p_tol,
                window_ticks,
            } => Self {
                p_tol: Some(p_tol),
                window_ticks: Some(window_ticks),
                ..Self::default()
            },
            ReliabilityTarget::MeanTimeToViolation { tau_min_s } => Self {
                tau_min_s: Some(tau_min_s),
                ..Self::default()
            },
        }
    }
}

/// How an aggregated engine's decode batch is sized for memory under Poisson
/// arrivals (paper §7.8). It affects memory only: `T_eff` and `ρ_agg` always
/// use `n_c`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sizing {
    /// `b_d = ⌈n_c⌉` at the mean arrival interval. Appropriate when the
    /// arrival rate is known and stable.
    #[default]
    Nominal,
    /// `b_d = ⌈OSL · F_mixed · R⌉`, the upper limit of the residency bracket
    /// (Eq. 11). Keeps the model resident across the whole bracket.
    Conservative,
}

/// Which decode passes the inter-token latency ceiling applies to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItlPolicy {
    /// `F_d^real ≤ ITL_max` (Eq. 3 and Eq. 36): the mean gap between tokens.
    #[default]
    Mean,
    /// Additionally `F_mixed ≤ ITL_max` for an aggregated engine, so the gap
    /// across a mixed pass also meets the ceiling (paper §4, "Inter-token
    /// latency").
    EveryGap,
}

/// The inequality a [`Check`] tests, read as `value <comparison> limit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Comparison {
    /// `value ≤ limit`.
    AtMost,
    /// `value < limit`.
    LessThan,
    /// `value ≥ limit`.
    AtLeast,
}

impl Comparison {
    /// Whether `value <comparison> limit` holds. A NaN on either side never
    /// holds.
    pub fn holds(self, value: f64, limit: f64) -> bool {
        match self {
            Self::AtMost => value <= limit,
            Self::LessThan => value < limit,
            Self::AtLeast => value >= limit,
        }
    }
}

impl fmt::Display for Comparison {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::AtMost => "<=",
            Self::LessThan => "<",
            Self::AtLeast => ">=",
        })
    }
}

/// One evaluated inequality of an admission procedure.
///
/// Deserializing refuses a `passed` flag that contradicts the inequality.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "CheckFields")]
pub struct Check {
    /// Stable snake_case identifier, such as `ttft_ceiling`.
    pub name: String,
    /// Where the inequality comes from in the paper, such as `Eq. 23`.
    pub equation: String,
    /// The computed quantity. `+∞` is a valid value (a mean time to violation
    /// too long to represent) and is written as JSON `null`; it is never NaN.
    #[serde(with = "unbounded_f64")]
    pub value: f64,
    /// How `value` is compared with `limit`.
    pub comparison: Comparison,
    /// The bound the quantity is tested against.
    pub limit: f64,
    /// Whether `value <comparison> limit` holds.
    pub passed: bool,
}

impl Check {
    /// Evaluate `value <comparison> limit` and record the outcome.
    pub fn new(
        name: impl Into<String>,
        equation: impl Into<String>,
        value: f64,
        comparison: Comparison,
        limit: f64,
    ) -> Self {
        Self {
            name: name.into(),
            equation: equation.into(),
            value,
            comparison,
            limit,
            passed: comparison.holds(value, limit),
        }
    }

    /// The sentence that reports this check as the blocking one.
    pub fn failure_reason(&self) -> String {
        format!(
            "{} failed: {} {} {} does not hold ({})",
            self.name, self.value, self.comparison, self.limit, self.equation
        )
    }
}

/// The serialized fields of a [`Check`], read before the check is
/// accepted.
#[derive(Deserialize)]
struct CheckFields {
    name: String,
    equation: String,
    #[serde(with = "unbounded_f64")]
    value: f64,
    comparison: Comparison,
    limit: f64,
    passed: bool,
}

impl TryFrom<CheckFields> for Check {
    type Error = ColocationError;

    fn try_from(fields: CheckFields) -> ColocationResult<Self> {
        let check = Self {
            name: fields.name,
            equation: fields.equation,
            value: fields.value,
            comparison: fields.comparison,
            limit: fields.limit,
            passed: fields.passed,
        };
        require_consistent(check.passed, &check)?;
        Ok(check)
    }
}

/// Refuse a stored `passed` flag that disagrees with `check`'s inequality.
/// Read back from a document, a flag that contradicts its own operands is
/// corrupt, and trusting either side would hide that.
pub(super) fn require_consistent(passed: bool, check: &Check) -> ColocationResult<()> {
    let holds = check.comparison.holds(check.value, check.limit);
    if passed == holds {
        return Ok(());
    }
    Err(ColocationError::InvalidInput(format!(
        "{}: passed is {passed}, but {} {} {} {}",
        check.name,
        check.value,
        check.comparison,
        check.limit,
        if holds { "holds" } else { "does not hold" }
    )))
}

/// The admission outcome of one worker at one share: every check that was
/// evaluated, and the first reason the share is blocked, if any.
///
/// Evaluators embed this next to their computed quantities. They evaluate
/// every measured share, so a caller sees the whole curve; "the chosen share"
/// is the smallest admissible one.
///
/// Deserializing refuses a verdict whose `admissible` flag contradicts its
/// contents: a verdict is admissible exactly when it names no block, and a
/// failed check always blocks. A block with no failed check, such as a
/// missing measurement, is valid.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "VerdictFields")]
pub struct Verdict {
    /// Every inequality evaluated, in procedure order.
    pub checks: Vec<Check>,
    /// Whether nothing blocks this share.
    pub admissible: bool,
    /// The stable name of what first blocks the share, present exactly when
    /// the share is not admissible: the [`Check::name`] of the first failed
    /// inequality, or the name given to [`Verdict::block`] for a block that
    /// is not an inequality.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocking_check: Option<String>,
    /// The first blocking reason, when the share is not admissible: the
    /// sentence that goes with `blocking_check`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocking_reason: Option<String>,
}

/// The serialized fields of a [`Verdict`], read before the verdict is
/// accepted.
#[derive(Deserialize)]
struct VerdictFields {
    checks: Vec<Check>,
    admissible: bool,
    #[serde(default)]
    blocking_check: Option<String>,
    #[serde(default)]
    blocking_reason: Option<String>,
}

impl TryFrom<VerdictFields> for Verdict {
    type Error = ColocationError;

    fn try_from(fields: VerdictFields) -> ColocationResult<Self> {
        let blocked = fields.blocking_check.is_some();
        if fields.blocking_reason.is_some() != blocked {
            return Err(ColocationError::InvalidInput(
                "verdict: blocking_check and blocking_reason must be given together".to_owned(),
            ));
        }
        if fields.admissible == blocked {
            return Err(ColocationError::InvalidInput(format!(
                "verdict: admissible is {}, but blocking_check is {}",
                fields.admissible,
                if blocked { "given" } else { "absent" }
            )));
        }
        if let Some(failed) = fields.checks.iter().find(|check| !check.passed)
            && fields.admissible
        {
            return Err(ColocationError::InvalidInput(format!(
                "verdict: admissible is true, but check {} failed",
                failed.name
            )));
        }
        Ok(Self {
            checks: fields.checks,
            admissible: fields.admissible,
            blocking_check: fields.blocking_check,
            blocking_reason: fields.blocking_reason,
        })
    }
}

impl Default for Verdict {
    fn default() -> Self {
        Self::new()
    }
}

impl Verdict {
    /// An admissible verdict with no checks yet.
    pub fn new() -> Self {
        Self {
            checks: Vec::new(),
            admissible: true,
            blocking_check: None,
            blocking_reason: None,
        }
    }

    /// Record a check. A failed check blocks the share under its own name;
    /// the first block is kept. Returns whether the check passed.
    pub fn record(&mut self, check: Check) -> bool {
        let passed = check.passed;
        if !passed {
            self.block(check.name.clone(), check.failure_reason());
        }
        self.checks.push(check);
        passed
    }

    /// Block the share under the stable name `name` for `reason`. This is
    /// how a block that is not a numeric inequality is recorded, such as a
    /// [`super::CurveLookupError`] with its
    /// [`name`](super::CurveLookupError::name) (`missing_measurement`,
    /// `missing mixed_s`). The first block is kept, name and reason
    /// together.
    pub fn block(&mut self, name: impl Into<String>, reason: impl Into<String>) {
        self.admissible = false;
        if self.blocking_reason.is_none() {
            self.blocking_check = Some(name.into());
            self.blocking_reason = Some(reason.into());
        }
    }
}

/// Serialize a quantity that may legitimately be `+∞`.
///
/// JSON has no infinity, so `+∞` is written as `null` and `null` is read
/// back as `+∞`. NaN and `-∞` are never valid and fail serialization instead
/// of being written as an ambiguous `null`.
pub(super) mod unbounded_f64 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if value.is_nan() || *value == f64::NEG_INFINITY {
            return Err(serde::ser::Error::custom(format!(
                "{value} is not a valid co-location quantity"
            )));
        }
        if value.is_infinite() {
            serializer.serialize_none()
        } else {
            serializer.serialize_some(value)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or(f64::INFINITY))
    }
}

fn require_positive(scope: &str, field: &str, value: f64) -> ColocationResult<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(ColocationError::InvalidInput(format!(
            "{scope}.{field} must be finite and greater than 0, found {value}"
        )))
    }
}

pub(super) fn require_probability(scope: &str, field: &str, value: f64) -> ColocationResult<()> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(ColocationError::InvalidInput(format!(
            "{scope}.{field} must be in [0, 1], found {value}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sla_requires_positive_finite_quantities() {
        let sla = Sla {
            rate_rps: 0.25,
            ttft_max_s: Some(10.0),
            itl_max_s: Some(0.05),
        };
        sla.validate().unwrap();

        for (field, broken) in [
            (
                "rate_rps",
                Sla {
                    rate_rps: 0.0,
                    ..sla.clone()
                },
            ),
            (
                "ttft_max_s",
                Sla {
                    ttft_max_s: Some(f64::INFINITY),
                    ..sla.clone()
                },
            ),
            (
                "itl_max_s",
                Sla {
                    itl_max_s: Some(f64::NAN),
                    ..sla.clone()
                },
            ),
        ] {
            let error = broken.validate().unwrap_err().to_string();
            assert!(error.contains(&format!("sla.{field}")), "{error}");
        }

        let unknown = r#"{"rate_rps": 1, "ttft_max_s": 1, "itl_max_s": 1, "isl": 2048}"#;
        assert!(serde_json::from_str::<Sla>(unknown).is_err());
    }

    /// A ceiling may be left out of the document. The worker that reads it
    /// then refuses, naming the field; a ceiling that is given is checked
    /// whether or not anything reads it; and the rate is always required.
    #[test]
    fn sla_ceilings_are_optional_until_a_worker_reads_them() {
        let rate_only: Sla = serde_json::from_str(r#"{"rate_rps": 2}"#).unwrap();
        assert_eq!(
            rate_only,
            Sla {
                rate_rps: 2.0,
                ttft_max_s: None,
                itl_max_s: None,
            }
        );
        rate_only.validate().unwrap();
        assert_eq!(
            serde_json::to_string(&rate_only).unwrap(),
            r#"{"rate_rps":2.0}"#
        );
        assert_eq!(
            rate_only
                .required_ttft_max_s("a prefill worker")
                .unwrap_err()
                .to_string(),
            "invalid co-location input: sla.ttft_max_s is required for a prefill worker"
        );
        assert_eq!(
            rate_only
                .required_itl_max_s("a decode worker")
                .unwrap_err()
                .to_string(),
            "invalid co-location input: sla.itl_max_s is required for a decode worker"
        );

        let prefill: Sla = serde_json::from_str(r#"{"rate_rps": 2, "ttft_max_s": 1.5}"#).unwrap();
        assert_eq!(
            prefill.required_ttft_max_s("a prefill worker").unwrap(),
            1.5
        );
        assert!(prefill.required_itl_max_s("a decode worker").is_err());

        // An unread ceiling must still be a valid number.
        let unread: Sla =
            serde_json::from_str(r#"{"rate_rps": 2, "ttft_max_s": 1.5, "itl_max_s": -1}"#).unwrap();
        let error = unread.validate().unwrap_err().to_string();
        assert!(error.contains("sla.itl_max_s"), "{error}");

        assert!(serde_json::from_str::<Sla>(r#"{"ttft_max_s": 1, "itl_max_s": 1}"#).is_err());
    }

    #[test]
    fn reliability_target_reads_each_documented_form() {
        let window: ReliabilityTarget =
            serde_json::from_str(r#"{"p_tol": 0.99, "window_s": 3600}"#).unwrap();
        assert_eq!(
            window,
            ReliabilityTarget::WindowSeconds {
                p_tol: 0.99,
                window_s: 3600.0
            }
        );
        let ticks: ReliabilityTarget =
            serde_yaml::from_str("{p_tol: 0.95, window_ticks: 40}").unwrap();
        assert_eq!(
            ticks,
            ReliabilityTarget::WindowTicks {
                p_tol: 0.95,
                window_ticks: 40
            }
        );
        let horizon_free: ReliabilityTarget =
            serde_json::from_str(r#"{"tau_min_s": 3600}"#).unwrap();
        assert_eq!(
            horizon_free,
            ReliabilityTarget::MeanTimeToViolation { tau_min_s: 3600.0 }
        );

        for target in [window, ticks, horizon_free] {
            let json = serde_json::to_string(&target).unwrap();
            assert_eq!(
                serde_json::from_str::<ReliabilityTarget>(&json).unwrap(),
                target
            );
        }
        assert_eq!(
            serde_json::to_string(&horizon_free).unwrap(),
            r#"{"tau_min_s":3600.0}"#
        );
    }

    #[test]
    fn reliability_target_rejects_mixed_missing_and_invalid_fields() {
        for (json, expected) in [
            ("{}", "found {}"),
            (r#"{"p_tol": 0.99}"#, "found {p_tol}"),
            (r#"{"window_s": 60}"#, "found {window_s}"),
            (
                r#"{"p_tol": 0.99, "window_s": 60, "window_ticks": 5}"#,
                "found {p_tol, window_s, window_ticks}",
            ),
            (
                r#"{"p_tol": 0.99, "tau_min_s": 60}"#,
                "found {p_tol, tau_min_s}",
            ),
            (
                r#"{"p_tol": 1.5, "window_s": 60}"#,
                "reliability.p_tol must be in [0, 1]",
            ),
            (
                r#"{"p_tol": 1, "window_s": 60}"#,
                "reliability.p_tol must be below 1: no Poisson load meets a target of 1",
            ),
            (
                r#"{"p_tol": 1.0, "window_ticks": 1}"#,
                "reliability.p_tol must be below 1",
            ),
            (
                r#"{"p_tol": 0.9, "window_s": 0}"#,
                "reliability.window_s must be finite and greater than 0",
            ),
            (
                r#"{"p_tol": 0.9, "window_ticks": 0}"#,
                "reliability.window_ticks must be at least 1",
            ),
            (
                r#"{"tau_min_s": -1}"#,
                "reliability.tau_min_s must be finite and greater than 0",
            ),
            (r#"{"tau_min_s": 60, "horizon": 1}"#, "unknown field"),
        ] {
            let error = serde_json::from_str::<ReliabilityTarget>(json)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{json}: {error}");
        }

        // A target built in Rust is checked by `validate`, not only by serde.
        let nan = ReliabilityTarget::WindowTicks {
            p_tol: f64::NAN,
            window_ticks: 10,
        };
        assert!(nan.validate().is_err());
    }

    /// A field is either left out or given a value. An explicit `null`
    /// would otherwise read as a left-out field and select another field
    /// set: `{tau_min_s, window_ticks: null}` would be a horizon-free
    /// target.
    #[test]
    fn reliability_target_refuses_an_explicit_null_field() {
        for json in [
            r#"{"tau_min_s": 60, "window_ticks": null}"#,
            r#"{"tau_min_s": 60, "p_tol": null, "window_s": null}"#,
            r#"{"p_tol": 0.9, "window_s": 60, "window_ticks": null}"#,
            r#"{"p_tol": 0.9, "window_ticks": 5, "tau_min_s": null}"#,
        ] {
            let error = serde_json::from_str::<ReliabilityTarget>(json)
                .unwrap_err()
                .to_string();
            assert!(error.contains("invalid type: null"), "{json}: {error}");
        }
        assert!(serde_yaml::from_str::<ReliabilityTarget>("{tau_min_s: 60, window_s: ~}").is_err());
        assert_eq!(
            serde_json::from_str::<ReliabilityTarget>(r#"{"tau_min_s": 60}"#).unwrap(),
            ReliabilityTarget::MeanTimeToViolation { tau_min_s: 60.0 }
        );
    }

    #[test]
    fn reliability_target_is_required_exactly_for_poisson_arrivals() {
        let target = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 3600.0 };
        let poisson = ArrivalProcess::Poisson.with_target(Some(&target)).unwrap();
        assert_eq!(poisson, Arrivals::Poisson(&target));
        let deterministic = ArrivalProcess::Deterministic.with_target(None).unwrap();
        assert_eq!(deterministic, Arrivals::Deterministic);
        let missing = ArrivalProcess::Poisson.with_target(None).unwrap_err();
        assert!(missing.to_string().contains("require a reliability target"));
        let unused = ArrivalProcess::Deterministic
            .with_target(Some(&target))
            .unwrap_err();
        assert!(unused.to_string().contains("only to poisson arrivals"));
        let invalid = ReliabilityTarget::MeanTimeToViolation { tau_min_s: 0.0 };
        assert!(ArrivalProcess::Poisson.with_target(Some(&invalid)).is_err());
    }

    #[test]
    fn policy_enums_use_snake_case_names_and_documented_defaults() {
        assert_eq!(
            serde_json::to_string(&ArrivalProcess::Deterministic).unwrap(),
            r#""deterministic""#
        );
        assert_eq!(
            serde_json::from_str::<ArrivalProcess>(r#""poisson""#).unwrap(),
            ArrivalProcess::Poisson
        );
        assert_eq!(
            serde_json::from_str::<Sizing>(r#""conservative""#).unwrap(),
            Sizing::Conservative
        );
        assert_eq!(
            serde_json::from_str::<ItlPolicy>(r#""every_gap""#).unwrap(),
            ItlPolicy::EveryGap
        );
        assert_eq!(Sizing::default(), Sizing::Nominal);
        assert_eq!(ItlPolicy::default(), ItlPolicy::Mean);
        assert!(serde_json::from_str::<ItlPolicy>(r#""p99""#).is_err());
    }

    #[test]
    fn check_evaluates_its_own_inequality() {
        let at_most = Check::new("ttft_ceiling", "Eq. 2", 0.705, Comparison::AtMost, 0.705);
        assert!(at_most.passed);
        let strict = Check::new("stability", "Eq. 21", 1.0, Comparison::LessThan, 1.0);
        assert!(!strict.passed);
        assert_eq!(
            strict.failure_reason(),
            "stability failed: 1 < 1 does not hold (Eq. 21)"
        );
        let at_least = Check::new("survival", "Eq. 27", 0.97, Comparison::AtLeast, 0.99);
        assert!(!at_least.passed);
        let unbounded = Check::new(
            "mean_time_to_violation",
            "Eq. 29",
            f64::INFINITY,
            Comparison::AtLeast,
            3600.0,
        );
        assert!(unbounded.passed);
        let nan = Check::new("broken", "none", f64::NAN, Comparison::AtMost, 1.0);
        assert!(!nan.passed, "a NaN quantity never passes");
    }

    #[test]
    fn check_writes_an_unbounded_value_as_null_and_refuses_nan() {
        let unbounded = Check::new(
            "mean_time_to_violation",
            "Eq. 29",
            f64::INFINITY,
            Comparison::AtLeast,
            3600.0,
        );
        let json = serde_json::to_string(&unbounded).unwrap();
        assert!(json.contains(r#""value":null"#), "{json}");
        assert_eq!(serde_json::from_str::<Check>(&json).unwrap(), unbounded);

        let finite = Check::new("itl_ceiling", "Eq. 3", 0.0243, Comparison::AtMost, 0.05);
        let json = serde_json::to_string(&finite).unwrap();
        assert!(
            json.contains(r#""value":0.0243"#) && json.contains(r#""comparison":"at_most""#),
            "{json}"
        );
        assert_eq!(serde_json::from_str::<Check>(&json).unwrap(), finite);

        let nan = Check::new("broken", "none", f64::NAN, Comparison::AtMost, 1.0);
        assert!(serde_json::to_string(&nan).is_err());
    }

    /// A stored `passed` flag must agree with its own inequality. `2 <= 1`
    /// does not hold, so a check that claims it passed is refused when read,
    /// alone or inside a verdict, and cannot leave a verdict admissible.
    #[test]
    fn a_stored_passed_flag_that_contradicts_its_inequality_is_refused() {
        let built = Check::new("itl_ceiling", "Eq. 3", 2.0, Comparison::AtMost, 1.0);
        assert!(!built.passed);
        let json = serde_json::to_string(&built).unwrap();
        assert_eq!(serde_json::from_str::<Check>(&json).unwrap(), built);

        let forged = json.replace(r#""passed":false"#, r#""passed":true"#);
        assert_ne!(forged, json);
        let error = serde_json::from_str::<Check>(&forged)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("itl_ceiling: passed is true, but 2 <= 1 does not hold"),
            "{error}"
        );
        let verdict = format!(r#"{{"checks": [{forged}], "admissible": true}}"#);
        assert!(serde_json::from_str::<Verdict>(&verdict).is_err());

        // The trait is the only decoder: `Check::deserialize` checks too.
        let mut deserializer = serde_json::Deserializer::from_str(&forged);
        assert!(Check::deserialize(&mut deserializer).is_err());
    }

    /// A verdict is admissible exactly when it names no block, and a failed
    /// check always blocks. A failed check that agrees with its own
    /// inequality still cannot sit in an admissible verdict.
    #[test]
    fn a_stored_admissible_flag_that_contradicts_the_verdict_is_refused() {
        let failed = Check::new("itl_ceiling", "Eq. 3", 2.0, Comparison::AtMost, 1.0);
        let mut blocked = Verdict::new();
        blocked.record(failed.clone());
        let json = serde_json::to_string(&blocked).unwrap();
        assert_eq!(serde_json::from_str::<Verdict>(&json).unwrap(), blocked);

        let failed = serde_json::to_string(&failed).unwrap();
        let passed = serde_json::to_string(&Check::new(
            "ttft_ceiling",
            "Eq. 2",
            0.5,
            Comparison::AtMost,
            1.0,
        ))
        .unwrap();
        for (verdict, expected) in [
            (
                format!(r#"{{"checks": [{passed}, {failed}], "admissible": true}}"#),
                "admissible is true, but check itl_ceiling failed",
            ),
            (
                format!(r#"{{"checks": [{passed}], "admissible": false}}"#),
                "admissible is false, but blocking_check is absent",
            ),
            (
                format!(
                    r#"{{"checks": [{passed}], "admissible": true,
                        "blocking_check": "x", "blocking_reason": "y"}}"#
                ),
                "admissible is true, but blocking_check is given",
            ),
            (
                format!(
                    r#"{{"checks": [{failed}], "admissible": false,
                        "blocking_check": "itl_ceiling"}}"#
                ),
                "blocking_check and blocking_reason must be given together",
            ),
        ] {
            let error = serde_json::from_str::<Verdict>(&verdict)
                .unwrap_err()
                .to_string();
            assert!(error.contains(expected), "{verdict}: {error}");
        }

        // An explicit block with no failed inequality stays valid.
        let mut missing = Verdict::new();
        missing.record(Check::new(
            "ttft_ceiling",
            "Eq. 2",
            0.5,
            Comparison::AtMost,
            1.0,
        ));
        missing.block("missing_measurement", "missing mixed_s");
        let json = serde_json::to_string(&missing).unwrap();
        assert_eq!(serde_json::from_str::<Verdict>(&json).unwrap(), missing);
    }

    #[test]
    fn verdict_keeps_every_check_and_the_first_blocking_reason() {
        let mut verdict = Verdict::new();
        assert!(verdict.admissible);
        assert!(verdict.record(Check::new(
            "ttft_ceiling",
            "Eq. 2",
            0.5,
            Comparison::AtMost,
            1.0
        )));
        assert!(verdict.admissible && verdict.blocking_reason.is_none());

        assert!(!verdict.record(Check::new(
            "itl_ceiling",
            "Eq. 3",
            0.08,
            Comparison::AtMost,
            0.05
        )));
        verdict.block("missing_measurement", "missing decode_gpu_s");
        assert!(!verdict.record(Check::new(
            "stability",
            "Eq. 21",
            1.2,
            Comparison::LessThan,
            1.0
        )));

        assert!(!verdict.admissible);
        assert_eq!(verdict.checks.len(), 3);
        assert_eq!(verdict.blocking_check.as_deref(), Some("itl_ceiling"));
        assert_eq!(
            verdict.blocking_reason.as_deref(),
            Some("itl_ceiling failed: 0.08 <= 0.05 does not hold (Eq. 3)")
        );

        let json = serde_json::to_string(&verdict).unwrap();
        assert_eq!(serde_json::from_str::<Verdict>(&json).unwrap(), verdict);

        let mut blocked = Verdict::new();
        blocked.block("missing_measurement", "missing mixed_s");
        assert!(!blocked.admissible && blocked.checks.is_empty());
        assert_eq!(
            blocked.blocking_check.as_deref(),
            Some("missing_measurement")
        );
        assert_eq!(blocked.blocking_reason.as_deref(), Some("missing mixed_s"));
    }
}
