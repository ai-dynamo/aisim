// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SM shares of fractional GPUs, the measured curves at each share, and the
//! SLA survival chain of a queueing worker.
//!
//! The curves are user measurements, never derived from an AISim performance
//! model.
//!
//! - `share` holds the share ϕ as an exact number of parts per thousand.
//! - `curves` holds the measured times and memory at each share and looks
//!   them up.
//! - `queueing` holds the SLA survival chain of a queueing worker under
//!   Poisson arrivals and tests a reliability target against it.
//! - `types` holds the arrival and reliability-target inputs and the check
//!   an evaluation reports; `error` holds the errors every module shares.

mod curves;
mod error;
mod queueing;
mod share;
#[cfg(test)]
mod test_support;
mod types;

pub use curves::{
    BatchLookup, BatchSeries, CurveIdentity, SHARE_CURVES_SCHEMA, ShareCurve, ShareCurveEntry,
    ShareCurves, ShareCurvesFile, Workload,
};
pub use error::{
    ColocationError, ColocationResult, CurveLookupError, ReliabilityError, ReliabilityResult,
};
pub use queueing::{
    MAX_QUEUE_CEILING, ReliabilityEvaluation, ReliabilityMeasure, SurvivalChain,
    evaluate_reliability,
};
pub use share::Share;
pub use types::{ArrivalProcess, Arrivals, Check, Comparison, ReliabilityTarget};
