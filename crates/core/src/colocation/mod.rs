// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sizing LLM engines on fractional GPUs and packing them onto GPUs.
//!
//! This implements "Many-Model Inequalities: Packing LLM Inference Engines
//! onto One GPU" (K. McGill, NVIDIA, 2026), which doc comments cite by
//! section and equation; `docs/perf-model/methods/gpu-colocation.md`
//! describes the method and the decisions it encodes. The curves are user
//! measurements, never derived from an AISim performance model.
//!
//! Each layer reads only the ones before it:
//!
//! - **Measurement**: `share` holds the share ϕ as an exact number of parts
//!   per thousand, `curves` the measured times and memory at each share, and
//!   `queueing` the SLA survival chain; `types` and `error` hold the inputs,
//!   results and errors every layer shares.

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
pub use error::{ColocationError, ColocationResult, CurveLookupError};
pub use queueing::{
    MAX_QUEUE_CEILING, ReliabilityEvaluation, ReliabilityMeasure, SurvivalChain,
    evaluate_reliability,
};
pub use share::Share;
pub use types::{
    ArrivalProcess, Arrivals, Check, Comparison, ItlPolicy, ReliabilityTarget, Sizing, Sla, Verdict,
};
