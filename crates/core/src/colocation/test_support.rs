// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Helpers the test modules of the colocation module share.

// Not every test module uses every helper.
#![allow(dead_code)]

use std::fmt::Debug;

use super::curves::{
    CurveIdentity, SHARE_CURVES_SCHEMA, ShareCurveEntry, ShareCurves, ShareCurvesFile, Workload,
};
use super::error::{ColocationError, ColocationResult};
use super::share::Share;
use super::types::{Check, Sla, Verdict};

/// A share given as ϕ, which must be on the 0.001 grid.
pub(super) fn share(phi: f64) -> Share {
    Share::from_fraction(phi).expect("a valid share")
}

/// An SLA that gives both ceilings.
pub(super) fn sla(rate_rps: f64, ttft_max_s: f64, itl_max_s: f64) -> Sla {
    Sla {
        rate_rps,
        ttft_max_s: Some(ttft_max_s),
        itl_max_s: Some(itl_max_s),
    }
}

pub(super) fn workload(isl: u32, osl: u32, chunk_tokens: u32) -> Workload {
    Workload {
        isl,
        osl,
        chunk_tokens: chunk_tokens.try_into().expect("a positive chunk size"),
    }
}

/// Validated curves of a test model on a test GPU.
pub(super) fn curves(
    workload: Workload,
    kv_bytes_per_token: f64,
    shares: Vec<ShareCurveEntry>,
) -> ShareCurves {
    ShareCurves::try_from(ShareCurvesFile {
        schema: SHARE_CURVES_SCHEMA.to_owned(),
        identity: CurveIdentity {
            model: "test-model".to_owned(),
            hardware: "test-gpu".to_owned(),
            backend: None,
            partitioning: None,
            power_cap_w: None,
        },
        workload,
        kv_bytes_per_token,
        shares,
    })
    .expect("valid curves")
}

/// The one element of a result that must have exactly one.
pub(super) fn only<T>(mut items: Vec<T>) -> T {
    assert_eq!(items.len(), 1, "exactly one element");
    items.remove(0)
}

/// The check of `verdict` named `name`.
pub(super) fn check<'a>(verdict: &'a Verdict, name: &str) -> &'a Check {
    verdict
        .checks
        .iter()
        .find(|check| check.name == name)
        .unwrap_or_else(|| panic!("no check named {name} in {:?}", verdict.checks))
}

/// The names of the checks of `verdict`, in the order they were recorded.
pub(super) fn check_names(verdict: &Verdict) -> Vec<&str> {
    verdict
        .checks
        .iter()
        .map(|check| check.name.as_str())
        .collect()
}

/// The message of a [`ColocationError::InvalidInput`], which `result`
/// must be.
pub(super) fn message<T: Debug>(result: ColocationResult<T>) -> String {
    match result {
        Err(ColocationError::InvalidInput(message)) => message,
        other => panic!("expected an invalid-input error, found {other:?}"),
    }
}

/// `actual` is within `tolerance` of `expected`.
pub(super) fn assert_within(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected} within {tolerance}, found {actual}"
    );
}

/// `actual` is within `relative × |expected|` of `expected`.
pub(super) fn assert_close(actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "expected {expected}, found {actual} (relative tolerance {relative})"
    );
}
