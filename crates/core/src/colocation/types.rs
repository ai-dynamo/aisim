// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Arrival and reliability-target inputs, and the check every evaluation
//! reports.

use std::fmt;

use serde::de::value::MapAccessDeserializer;
use serde::de::{MapAccess, Visitor};
use serde::ser::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::error::{ReliabilityError, ReliabilityResult};

/// How requests arrive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrivalProcess {
    /// One request exactly every `1/R` (zero queueing).
    Deterministic,
    /// A Poisson process of rate `R`. Requests may queue, so a
    /// [`ReliabilityTarget`] is required.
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
    pub fn with_target(
        self,
        target: Option<&ReliabilityTarget>,
    ) -> ReliabilityResult<Arrivals<'_>> {
        match (self, target) {
            (Self::Poisson, Some(target)) => {
                target.validate()?;
                Ok(Arrivals::Poisson(target))
            }
            (Self::Poisson, None) => Err(ReliabilityError::InvalidInput(
                "poisson arrivals require a reliability target".to_owned(),
            )),
            (Self::Deterministic, None) => Ok(Arrivals::Deterministic),
            (Self::Deterministic, Some(_)) => Err(ReliabilityError::InvalidInput(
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

/// The reliability a queueing worker must provide: a survival probability
/// `P_tol` over a window, or a minimum mean time to violation `τ_min`.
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
/// Any other combination, or any other field, is an error that names the
/// offending fields. A target that [`ReliabilityTarget::validate`] refuses
/// is refused when read and fails serialization, so a written target can
/// always be read back.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(try_from = "ReliabilityTargetMap")]
pub enum ReliabilityTarget {
    /// Meet the SLA throughout a wall-clock window with probability at least
    /// `p_tol`. The window is converted to `⌈window_s / Δt⌉` ticks, where the
    /// tick `Δt` is the worker's service time.
    WindowSeconds { p_tol: f64, window_s: f64 },
    /// Meet the SLA throughout `window_ticks` ticks with probability at least
    /// `p_tol`. `window_ticks` is the window `N`.
    WindowTicks { p_tol: f64, window_ticks: u64 },
    /// Require the mean time to the first SLA violation to be at least
    /// `tau_min_s`.
    ///
    /// The mean is from the quasi-stationary distribution of the queue, not
    /// from an empty queue as the windowed targets are; see
    /// [`SurvivalChain::mean_time_to_violation_s`](super::SurvivalChain::mean_time_to_violation_s).
    MeanTimeToViolation { tau_min_s: f64 },
}

impl ReliabilityTarget {
    /// Require `p_tol` in `[0, 1)` and a positive, finite window or `τ_min`.
    ///
    /// `p_tol = 1` is refused because no Poisson load meets it: at any
    /// positive utilization, with a finite queue ceiling and a window of at
    /// least one tick, more than `l_max + 1` arrivals in the first tick has
    /// positive probability, so a violation always does.
    pub fn validate(&self) -> ReliabilityResult<()> {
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
                    return Err(ReliabilityError::InvalidInput(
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
fn require_p_tol(p_tol: f64) -> ReliabilityResult<()> {
    require_probability("reliability", "p_tol", p_tol)?;
    if p_tol < 1.0 {
        return Ok(());
    }
    Err(ReliabilityError::InvalidInput(
        "reliability.p_tol must be below 1: no Poisson load meets a target of 1, because \
         every window of at least one tick has a positive probability of violation"
            .to_owned(),
    ))
}

impl Serialize for ReliabilityTarget {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.validate().map_err(S::Error::custom)?;
        ReliabilityTargetFields::from(*self).serialize(serializer)
    }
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

/// [`ReliabilityTargetFields`] read from a mapping only. The derived
/// decoder of a struct also accepts a sequence of its fields in order, so
/// `[0.9, 60]` would read as `{p_tol: 0.9, window_s: 60}`; a target names
/// its fields.
struct ReliabilityTargetMap(ReliabilityTargetFields);

impl<'de> Deserialize<'de> for ReliabilityTargetMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MappingOnly;

        impl<'de> Visitor<'de> for MappingOnly {
            type Value = ReliabilityTargetMap;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a reliability target mapping")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                ReliabilityTargetFields::deserialize(MapAccessDeserializer::new(map))
                    .map(ReliabilityTargetMap)
            }
        }

        deserializer.deserialize_map(MappingOnly)
    }
}

impl TryFrom<ReliabilityTargetMap> for ReliabilityTarget {
    type Error = ReliabilityError;

    fn try_from(map: ReliabilityTargetMap) -> ReliabilityResult<Self> {
        Self::try_from(map.0)
    }
}

/// Read a field that is present as a value, never as `null`. Combined with
/// `#[serde(default)]`, a field left out is still `None`.
fn not_null<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

impl TryFrom<ReliabilityTargetFields> for ReliabilityTarget {
    type Error = ReliabilityError;

    fn try_from(fields: ReliabilityTargetFields) -> ReliabilityResult<Self> {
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
                return Err(ReliabilityError::InvalidInput(format!(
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
/// Deserializing refuses a non-finite `limit`, a `passed` flag that
/// contradicts the inequality, and an unknown field. Serializing refuses
/// the same check, so a written check can always be read back.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(try_from = "CheckFields")]
pub struct Check {
    /// Stable snake_case identifier, such as `ttft_ceiling`.
    pub name: String,
    /// The computed quantity. `+∞` is a valid value (a mean time to violation
    /// too long to represent) and is written as JSON `null`; it is never NaN.
    #[serde(with = "unbounded_f64")]
    pub value: f64,
    /// How `value` is compared with `limit`.
    pub comparison: Comparison,
    /// The bound the quantity is tested against. It is always finite:
    /// every bound an evaluation tests against is a finite input or derived
    /// from one, and JSON could not write an infinite or NaN bound back. A
    /// non-finite limit fails serialization and is refused when read.
    pub limit: f64,
    /// Whether `value <comparison> limit` holds.
    pub passed: bool,
}

impl Check {
    /// Evaluate `value <comparison> limit` and record the outcome.
    pub fn new(name: impl Into<String>, value: f64, comparison: Comparison, limit: f64) -> Self {
        Self {
            name: name.into(),
            value,
            comparison,
            limit,
            passed: comparison.holds(value, limit),
        }
    }

    /// The sentence that reports this check as the blocking one.
    pub fn failure_reason(&self) -> String {
        format!(
            "{} failed: {} {} {} does not hold",
            self.name, self.value, self.comparison, self.limit
        )
    }
}

impl Serialize for Check {
    /// Refuse, as reading does, a non-finite limit and a `passed` flag
    /// that contradicts the inequality.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        require_consistent(self.passed, self).map_err(S::Error::custom)?;
        CheckRecord {
            name: &self.name,
            value: self.value,
            comparison: self.comparison,
            limit: self.limit,
            passed: self.passed,
        }
        .serialize(serializer)
    }
}

/// The serialized form of a [`Check`], written once the check is known to
/// be consistent.
#[derive(Serialize)]
struct CheckRecord<'a> {
    name: &'a str,
    #[serde(with = "unbounded_f64")]
    value: f64,
    comparison: Comparison,
    limit: f64,
    passed: bool,
}

/// The serialized fields of a [`Check`], read before the check is
/// accepted.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CheckFields {
    name: String,
    #[serde(with = "unbounded_f64")]
    value: f64,
    comparison: Comparison,
    limit: f64,
    passed: bool,
}

impl TryFrom<CheckFields> for Check {
    type Error = ReliabilityError;

    fn try_from(fields: CheckFields) -> ReliabilityResult<Self> {
        let check = Self {
            name: fields.name,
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
///
/// A non-finite limit is refused first: a NaN bound never holds, so a
/// stored `passed: false` would otherwise agree with it.
pub(super) fn require_consistent(passed: bool, check: &Check) -> ReliabilityResult<()> {
    if let Some(reason) = finite_limit::invalid(check.limit) {
        return Err(ReliabilityError::InvalidInput(format!(
            "{}: {reason}",
            check.name
        )));
    }
    let holds = check.comparison.holds(check.value, check.limit);
    if passed == holds {
        return Ok(());
    }
    Err(ReliabilityError::InvalidInput(format!(
        "{}: passed is {passed}, but {} {} {} {}",
        check.name,
        check.value,
        check.comparison,
        check.limit,
        if holds { "holds" } else { "does not hold" }
    )))
}

/// Serialize a quantity that may legitimately be `+∞`.
///
/// JSON has no infinity, so `+∞` is written as `null` and `null` is read
/// back as `+∞`. NaN and `-∞` are never valid: they fail serialization
/// instead of being written as an ambiguous `null`, and are refused when
/// read from a format that can spell them, such as YAML `.nan` and `-.inf`.
pub(super) mod unbounded_f64 {
    use serde::{Deserialize, Deserializer, Serializer};

    /// Why `value` is not a valid quantity, if it is NaN or `-∞`.
    fn invalid(value: f64) -> Option<String> {
        (value.is_nan() || value == f64::NEG_INFINITY)
            .then(|| format!("{value} is not a valid co-location quantity"))
    }

    pub fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if let Some(reason) = invalid(*value) {
            return Err(serde::ser::Error::custom(reason));
        }
        if value.is_infinite() {
            serializer.serialize_none()
        } else {
            serializer.serialize_some(value)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        let value = Option::<f64>::deserialize(deserializer)?.unwrap_or(f64::INFINITY);
        match invalid(value) {
            Some(reason) => Err(serde::de::Error::custom(reason)),
            None => Ok(value),
        }
    }
}

/// The limit of a [`Check`], which must be finite; see [`Check::limit`].
mod finite_limit {
    /// Why `limit` is not a valid bound, if it is not finite.
    pub(super) fn invalid(limit: f64) -> Option<String> {
        (!limit.is_finite())
            .then(|| format!("limit {limit} is not a valid bound; it must be finite"))
    }
}

fn require_positive(scope: &str, field: &str, value: f64) -> ReliabilityResult<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(ReliabilityError::InvalidInput(format!(
            "{scope}.{field} must be finite and greater than 0, found {value}"
        )))
    }
}

pub(super) fn require_probability(scope: &str, field: &str, value: f64) -> ReliabilityResult<()> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(ReliabilityError::InvalidInput(format!(
            "{scope}.{field} must be in [0, 1], found {value}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// A target is a mapping that names its fields. A sequence is refused,
    /// although a derived struct decoder would read `[0.9, 60]` as
    /// `{p_tol: 0.9, window_s: 60}`.
    #[test]
    fn reliability_target_refuses_a_sequence() {
        for json in ["[0.9, 60]", "[0.9, null, 40]", "[]"] {
            let error = serde_json::from_str::<ReliabilityTarget>(json)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("invalid type: sequence, expected a reliability target mapping"),
                "{json}: {error}"
            );
        }
        assert!(serde_yaml::from_str::<ReliabilityTarget>("[0.9, 60]").is_err());
        assert_eq!(
            serde_json::from_str::<ReliabilityTarget>(r#"{"p_tol": 0.9, "window_s": 60}"#).unwrap(),
            ReliabilityTarget::WindowSeconds {
                p_tol: 0.9,
                window_s: 60.0
            }
        );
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
    fn arrival_process_uses_snake_case_names() {
        assert_eq!(
            serde_json::to_string(&ArrivalProcess::Deterministic).unwrap(),
            r#""deterministic""#
        );
        assert_eq!(
            serde_json::from_str::<ArrivalProcess>(r#""poisson""#).unwrap(),
            ArrivalProcess::Poisson
        );
    }

    #[test]
    fn check_evaluates_its_own_inequality() {
        let at_most = Check::new("ttft_ceiling", 0.705, Comparison::AtMost, 0.705);
        assert!(at_most.passed);
        let strict = Check::new("stability", 1.0, Comparison::LessThan, 1.0);
        assert!(!strict.passed);
        assert_eq!(
            strict.failure_reason(),
            "stability failed: 1 < 1 does not hold"
        );
        let at_least = Check::new("survival", 0.97, Comparison::AtLeast, 0.99);
        assert!(!at_least.passed);
        let unbounded = Check::new(
            "mean_time_to_violation",
            f64::INFINITY,
            Comparison::AtLeast,
            3600.0,
        );
        assert!(unbounded.passed);
        let nan = Check::new("broken", f64::NAN, Comparison::AtMost, 1.0);
        assert!(!nan.passed, "a NaN quantity never passes");
    }

    #[test]
    fn check_writes_an_unbounded_value_as_null_and_refuses_nan() {
        let unbounded = Check::new(
            "mean_time_to_violation",
            f64::INFINITY,
            Comparison::AtLeast,
            3600.0,
        );
        let json = serde_json::to_string(&unbounded).unwrap();
        assert!(json.contains(r#""value":null"#), "{json}");
        assert_eq!(serde_json::from_str::<Check>(&json).unwrap(), unbounded);

        let finite = Check::new("itl_ceiling", 0.0243, Comparison::AtMost, 0.05);
        let json = serde_json::to_string(&finite).unwrap();
        assert!(
            json.contains(r#""value":0.0243"#) && json.contains(r#""comparison":"at_most""#),
            "{json}"
        );
        assert_eq!(serde_json::from_str::<Check>(&json).unwrap(), finite);

        let nan = Check::new("broken", f64::NAN, Comparison::AtMost, 1.0);
        assert!(serde_json::to_string(&nan).is_err());

        // YAML can spell infinities and NaN. `.inf` is the unbounded value;
        // `.nan` and `-.inf` are refused when read, as they are when written.
        let yaml = |value: &str| {
            format!(
                "{{name: mean_time_to_violation, value: {value}, \
                 comparison: at_least, limit: 3600, passed: {}}}",
                matches!(value, ".inf" | "~")
            )
        };
        assert_eq!(
            serde_yaml::from_str::<Check>(&yaml(".inf")).unwrap(),
            unbounded
        );
        assert_eq!(
            serde_yaml::from_str::<Check>(&yaml("~")).unwrap(),
            unbounded
        );
        for value in [".nan", "-.inf"] {
            let error = serde_yaml::from_str::<Check>(&yaml(value))
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("is not a valid co-location quantity"),
                "{value}: {error}"
            );
        }
    }

    /// A limit is always finite. A finite one round-trips. An infinite or
    /// NaN one fails serialization, where JSON would write `null` that
    /// cannot be read back, and is refused when read from YAML, which can
    /// spell it. The limit is refused before the stored `passed` is
    /// compared: every case below has a `passed` flag that agrees with its
    /// inequality, and a NaN bound never holds, so `passed: false` would
    /// otherwise be accepted.
    #[test]
    fn a_check_limit_must_be_finite() {
        let finite = Check::new("ttft_ceiling", 0.5, Comparison::AtMost, 0.705);
        let json = serde_json::to_string(&finite).unwrap();
        assert!(json.contains(r#""limit":0.705"#), "{json}");
        assert_eq!(serde_json::from_str::<Check>(&json).unwrap(), finite);
        let yaml = serde_yaml::to_string(&finite).unwrap();
        assert_eq!(serde_yaml::from_str::<Check>(&yaml).unwrap(), finite);

        for limit in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let check = Check::new("ttft_ceiling", 0.5, Comparison::AtMost, limit);
            let error = serde_json::to_string(&check).unwrap_err().to_string();
            assert!(error.contains("is not a valid bound"), "{limit}: {error}");
            assert!(serde_yaml::to_string(&check).is_err(), "{limit}");
        }

        for (limit, passed) in [(".inf", true), ("-.inf", false), (".nan", false)] {
            let yaml = format!(
                "{{name: ttft_ceiling, value: 0.5, comparison: at_most, \
                 limit: {limit}, passed: {passed}}}"
            );
            let error = serde_yaml::from_str::<Check>(&yaml)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("ttft_ceiling: limit") && error.contains("is not a valid bound"),
                "{limit}: {error}"
            );
        }
        // JSON has no spelling for a non-finite limit; `null` is not a number.
        let null = json.replace(r#""limit":0.705"#, r#""limit":null"#);
        assert!(serde_json::from_str::<Check>(&null).is_err());

        // A valid failed inequality still reads back.
        let failed = Check::new("ttft_ceiling", 0.9, Comparison::AtMost, 0.705);
        assert!(!failed.passed);
        let json = serde_json::to_string(&failed).unwrap();
        assert_eq!(serde_json::from_str::<Check>(&json).unwrap(), failed);
    }

    /// A stored `passed` flag must agree with its own inequality. `2 <= 1`
    /// does not hold, so a check that claims it passed is refused when read.
    #[test]
    fn a_stored_passed_flag_that_contradicts_its_inequality_is_refused() {
        let built = Check::new("itl_ceiling", 2.0, Comparison::AtMost, 1.0);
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

        // The trait is the only decoder: `Check::deserialize` checks too.
        let mut deserializer = serde_json::Deserializer::from_str(&forged);
        assert!(Check::deserialize(&mut deserializer).is_err());
    }

    /// A check whose `passed` flag contradicts its inequality fails
    /// serialization, as it fails when read, instead of writing a record
    /// that cannot be read back. A valid failed check still round-trips, and
    /// an unknown field is refused when read.
    #[test]
    fn a_contradictory_check_fails_to_serialize() {
        let mut forged = Check::new("itl_ceiling", 2.0, Comparison::AtMost, 1.0);
        let json = serde_json::to_string(&forged).unwrap();
        assert_eq!(serde_json::from_str::<Check>(&json).unwrap(), forged);

        forged.passed = true;
        let error = serde_json::to_string(&forged).unwrap_err().to_string();
        assert!(
            error.contains("itl_ceiling: passed is true, but 2 <= 1 does not hold"),
            "{error}"
        );
        assert!(serde_yaml::to_string(&forged).is_err());

        let extra = json.replace(r#""passed":false"#, r#""passed":false,"note":"x""#);
        assert_ne!(extra, json);
        let error = serde_json::from_str::<Check>(&extra)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown field `note`"), "{error}");
    }

    /// A target that `validate` refuses fails serialization, as it fails
    /// when read. A valid target keeps its flat mapping.
    #[test]
    fn an_invalid_target_fails_to_serialize() {
        for target in [
            ReliabilityTarget::WindowSeconds {
                p_tol: 1.2,
                window_s: 60.0,
            },
            ReliabilityTarget::WindowSeconds {
                p_tol: 0.9,
                window_s: f64::NAN,
            },
            ReliabilityTarget::WindowTicks {
                p_tol: 0.9,
                window_ticks: 0,
            },
            ReliabilityTarget::MeanTimeToViolation { tau_min_s: -1.0 },
        ] {
            let error = serde_json::to_string(&target).unwrap_err().to_string();
            assert!(error.contains("reliability."), "{target:?}: {error}");
            assert!(serde_yaml::to_string(&target).is_err(), "{target:?}");
        }
        let valid = ReliabilityTarget::WindowTicks {
            p_tol: 0.9,
            window_ticks: 4,
        };
        let json = serde_json::to_string(&valid).unwrap();
        assert_eq!(json, r#"{"p_tol":0.9,"window_ticks":4}"#);
        assert_eq!(
            serde_json::from_str::<ReliabilityTarget>(&json).unwrap(),
            valid
        );
    }
}
