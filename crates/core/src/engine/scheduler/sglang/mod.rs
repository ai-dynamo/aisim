// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang scheduler simulation with adaptive admission control.
//!
//! Reference: sglang/python/sglang/srt/managers/scheduler.py

mod admission;
mod config;
mod core;
mod decode;
mod frontend;
mod host_loop;
mod policy;
mod prefill;
mod recv_skipper;
mod request;
mod vision;

pub(crate) use config::max_running_requests;
pub(crate) use core::SglangCore;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod semantic_evidence;
