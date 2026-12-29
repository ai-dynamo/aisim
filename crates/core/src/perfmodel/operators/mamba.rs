// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mamba2, Gated Delta Network (GDN) and Kimi Delta Attention (KDA)
//! operators for hybrid state-space models (Nemotron-H, Qwen3.5, Kimi-K3).
//!
//! Each wraps `db.state_space.query_*` with `scale_factor` + `clamp`.

use crate::common::enums::DatabaseMode;
use crate::common::error::AicError;
use crate::operators::base::{PerformanceResult, Source};
use crate::perf_database::PerfDatabase;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GdpOp {
    pub name: String,
    pub scale_factor: f64,
    pub kernel_source: String,
    pub phase: String,
    pub d_model: u32,
    pub d_conv: u32,
    pub num_heads: u32,
    pub num_groups: u32,
    pub head_v_dim: u32,
    pub head_k_dim: u32,
    pub num_householder: u32,
    #[serde(default)]
    pub verify_width: u32,
    #[serde(default)]
    pub write_intermediate_state: bool,
}

impl GdpOp {
    pub fn weights_bytes(&self) -> f64 {
        0.0
    }

    fn validate(&self) -> Result<(), AicError> {
        if self.d_conv == 0
            || !matches!(
                (self.phase.as_str(), self.kernel_source.as_str()),
                ("context", "causal_conv1d_fwd" | "gdp_recurrent")
                    | (
                        "generation" | "verify",
                        "causal_conv1d_update" | "gdp_decode"
                    )
            )
        {
            return Err(AicError::InvalidEngineConfig(format!(
                "invalid GDP phase/kernel/convolution: {}/{}/{}",
                self.phase, self.kernel_source, self.d_conv
            )));
        }
        Ok(())
    }

    fn sol_total_bytes(&self, batch: f64, seq: f64) -> f64 {
        self.sol_total_bytes_with_width(batch, seq, self.verify_width.max(1) as f64)
    }

    fn sol_total_bytes_with_width(&self, batch: f64, seq: f64, width: f64) -> f64 {
        let heads = self.num_heads as f64;
        let groups = self.num_groups as f64;
        let v = self.head_v_dim as f64;
        let k = self.head_k_dim as f64;
        let m = self.num_householder as f64;
        let conv = (1.0 + m) * groups * k + m * heads * v;
        let state = heads * v * k;
        let kernel = self.d_conv as f64;
        let requests = if self.phase == "verify" && width > 1.0 {
            batch / width
        } else {
            batch
        };
        let x = batch * seq;
        let (read, write) = match self.kernel_source.as_str() {
            "causal_conv1d_fwd" => (
                x * conv * 2.0 + conv * kernel * 2.0,
                x * conv * 2.0 + batch * conv * (kernel - 1.0) * 2.0,
            ),
            "causal_conv1d_update" => {
                let base = requests * width * conv * kernel * 2.0;
                let intermediate = if self.write_intermediate_state && width > 1.0 {
                    requests * width * conv * (kernel - 1.0) * 2.0
                } else {
                    0.0
                };
                (base, base + intermediate)
            }
            "gdp_recurrent" => (
                x * conv * 2.0 + batch * state * 4.0,
                x * heads * v * 2.0 + batch * state * 4.0,
            ),
            "gdp_decode" => {
                let intermediate = if self.write_intermediate_state && width > 1.0 {
                    requests * width * state * 4.0
                } else {
                    0.0
                };
                (
                    requests * width * conv * 2.0 + requests * state * 4.0,
                    requests * width * heads * v * 2.0 + requests * state * 4.0 + intermediate,
                )
            }
            _ => unreachable!("validated GDP kernel"),
        };
        read + write
    }

    pub fn sol_latency_ms(&self, db: &PerfDatabase, batch: f64, seq: f64) -> Result<f64, AicError> {
        self.validate()?;
        Ok(self.sol_total_bytes(batch, seq) / db.system_spec.gpu.mem_bw.max(1.0) * 1000.0)
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        batch: u32,
        seq: u32,
    ) -> Result<PerformanceResult, AicError> {
        self.validate()?;
        match db.database_mode {
            DatabaseMode::Sol | DatabaseMode::SolFull => Ok(PerformanceResult::new(
                self.sol_latency_ms(db, batch as f64, seq as f64)?,
                Source::Sol,
            )
            .clamp_non_negative()
            .scaled(self.scale_factor)),
            DatabaseMode::Empirical => Err(AicError::EmpiricalNotImplemented("GDP".into())),
            DatabaseMode::Silicon | DatabaseMode::Hybrid => {
                let width = self.verify_width.max(1);
                let requests = if self.phase == "verify" && width > 1 {
                    (batch as f64 / width as f64).round_ties_even().max(1.0) as u32
                } else {
                    batch
                };
                let axis = if self.phase == "verify" { width } else { seq };
                let sol = |b: f64, s: f64| {
                    let tokens = if self.phase == "verify" { b * s } else { b };
                    let width = if self.phase == "verify" {
                        s
                    } else {
                        width as f64
                    };
                    self.sol_total_bytes_with_width(tokens, s, width)
                        / db.system_spec.gpu.mem_bw.max(1.0)
                        * 1000.0
                };
                let value = db.state_space.query_gdp(self, requests, axis, &sol)?;
                Ok(
                    PerformanceResult::with_energy(value.latency, value.energy, Source::Silicon)
                        .clamp_non_negative()
                        .scaled(self.scale_factor),
                )
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mamba2Op {
    pub name: String,
    pub scale_factor: f64,
    /// Kernel routine name. Distinguishes per-phase Mamba2 variants
    /// (`causal_conv1d_fn` for context, `causal_conv1d_update` for
    /// generation, etc.).
    pub kernel_source: String,
    pub phase: String, // "context" | "generation" (matches Python; SOL branch keys on phase == "context")
    pub d_model: u32,
    pub d_state: u32,
    pub d_conv: u32,
    pub nheads: u32,
    pub head_dim: u32,
    pub n_groups: u32,
    pub chunk_size: u32,
}

impl Mamba2Op {
    pub fn query(
        &self,
        db: &PerfDatabase,
        batch_size: u32,
        seq_len: u32,
    ) -> Result<PerformanceResult, AicError> {
        // SOL (and the retired SOL_FULL alias) never reads the table, as in
        // the GEMM, attention, MoE and mHC operators. Mamba2 has no util-space
        // empirical layer, so EMPIRICAL answers with the same analytic SOL
        // instead of reading measured rows.
        if matches!(
            db.database_mode,
            DatabaseMode::Sol | DatabaseMode::SolFull | DatabaseMode::Empirical
        ) {
            let latency = self.sol_latency_ms(db, batch_size as f64, seq_len as f64);
            return Ok(PerformanceResult::new(latency, Source::Sol)
                .clamp_non_negative()
                .scaled(self.scale_factor));
        }
        // Mirrors Python `Mamba2Kernel.query`: silicon-first, SOL fallback
        // on perf-DB miss. The op's arg-style SOL is threaded into the table
        // query so the perf_interp engine can util-hold beyond-range queries
        // (mirroring how Python passes `get_sol` into the engine record).
        match db.state_space.query_mamba2(
            &self.kernel_source,
            &self.phase,
            batch_size,
            seq_len,
            self.d_model,
            self.d_state,
            self.d_conv,
            self.nheads,
            self.head_dim,
            self.n_groups,
            self.chunk_size,
            &|b, s| self.sol_latency_ms(db, b, s),
        ) {
            Ok(Some(value)) => {
                Ok(
                    PerformanceResult::with_energy(value.latency, value.energy, Source::Silicon)
                        .clamp_non_negative()
                        .scaled(self.scale_factor),
                )
            }
            Ok(None) | Err(AicError::PerfDatabase(_)) => {
                let latency = self.sol_latency_ms(db, batch_size as f64, seq_len as f64);
                Ok(PerformanceResult::new(latency, Source::Sol)
                    .clamp_non_negative()
                    .scaled(self.scale_factor))
            }
            Err(other) => Err(other),
        }
    }

    /// Mirrors Python `Mamba2Kernel.get_sol()`. `f64` coordinates because the
    /// perf_interp engine evaluates SOL at blended/snapped anchor points.
    fn sol_latency_ms(&self, db: &PerfDatabase, batch_size: f64, seq_len: f64) -> f64 {
        let nheads = self.nheads as f64;
        let head_dim = self.head_dim as f64;
        let n_groups = self.n_groups as f64;
        let d_state = self.d_state as f64;
        let d_conv = self.d_conv as f64;
        let d_inner = nheads * head_dim;
        let conv_dim = d_inner + 2.0 * n_groups * d_state;
        let x = if self.phase == "context" && seq_len > 0.0 {
            batch_size * seq_len
        } else {
            batch_size
        };
        let total_bytes = match self.kernel_source.as_str() {
            "causal_conv1d_fn" | "causal_conv1d_update" => {
                x * conv_dim * (d_conv + 1.0) * 2.0 + x * conv_dim * 2.0
            }
            _ => {
                // SSM kernels (`mamba_chunk_scan_combined` etc.).
                x * (d_inner + n_groups * d_state * 2.0 + nheads) * 2.0 + x * d_inner * 2.0
            }
        };
        let mem_bw = db.system_spec.gpu.mem_bw.max(1.0);
        total_bytes / mem_bw * 1000.0
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GdnOp {
    pub name: String,
    pub scale_factor: f64,
    /// GDN kernel name. Context uses `causal_conv1d_fn` and
    /// `chunk_gated_delta_rule`; generation and verify use
    /// `causal_conv1d_update` and `fused_sigmoid_gating_delta_rule_update`.
    pub kernel_source: String,
    /// "context" | "generation" | "verify". A verify op is an SGLang MTP
    /// target-verify layer: the engine hands it the generation batch scaled
    /// by `draft_tokens`, and it reads the verify rows of its lane (see
    /// [`GdnOp::query`]).
    pub phase: String,
    pub d_model: u32,
    pub d_conv: u32,
    pub num_k_heads: u32,
    pub head_k_dim: u32,
    pub num_v_heads: u32,
    pub head_v_dim: u32,
    /// Mamba SSM state dtype from the model config (`mamba_ssm_dtype`).
    /// sglang v0.5.14 auto-selects the FlashInfer GDN decode backend only
    /// when this is "bfloat16" (`_handle_linear_attn_backend`,
    /// server_args.py:4884-4915 @ pinned v0.5.14 clone); every bundled
    /// Qwen3.5/3.6 config pins "float32", which serving's
    /// `mamba2_state_dtype` default also is — hence the serde default.
    #[serde(default = "default_mamba_ssm_dtype")]
    pub mamba_ssm_dtype: String,
    /// Explicit SGLang kernel lane of this op's phase (`"triton"` or
    /// `"flashinfer"`): the engine-wide `linear_attention_prefill_backend`
    /// on context ops, `linear_attention_decode_backend` on generation and
    /// verify ops (an unset verify lane follows the decode lane). `None`
    /// resolves SGLang's own default (`StateSpaceTable::gdn_lane`).
    #[serde(default)]
    pub linear_attention_backend: Option<String>,
    /// Verify width of a verify op (`nextn + 1` tokens per request); 0 on
    /// context and generation ops.
    #[serde(default)]
    pub draft_tokens: u32,
    /// The engine-wide `linear_attention_verify_backend` on a verify op;
    /// `None` follows the decode lane (`StateSpaceTable::gdn_verify_lane`).
    #[serde(default)]
    pub linear_attention_verify_backend: Option<String>,
    /// The engine-wide `linear_attention_replayssm_spec` on a verify op.
    #[serde(default)]
    pub linear_attention_replayssm_spec: bool,
    /// The engine-wide `linear_attention_prefill_backend` on a verify op:
    /// SGLang verifies on FlashInfer only when the decode or the prefill lane
    /// built the FlashInfer kernel (`StateSpaceTable::gdn_verify_lane`).
    #[serde(default)]
    pub linear_attention_prefill_backend: Option<String>,
}

fn default_mamba_ssm_dtype() -> String {
    "float32".to_string()
}

impl GdnOp {
    fn state_element_bytes(&self) -> f64 {
        match self.mamba_ssm_dtype.as_str() {
            "bfloat16" | "float16" => 2.0,
            // Qwen35Model resolves invalid configuration values to float32;
            // keep direct/deserialized invalid values conservative as well.
            _ => 4.0,
        }
    }

    /// The phase whose SGLang lane selector `linear_attention_backend` holds:
    /// a verify op carries the decode lane and falls back to decode rows.
    pub fn lane_phase(&self) -> &str {
        if self.phase == "verify" {
            "generation"
        } else {
            &self.phase
        }
    }

    /// The verify rows this verify op sums on its resolved SGLang lane
    /// (`StateSpaceTable::gdn_verify_kernels`); `None` on other backends.
    pub fn verify_kernels(
        &self,
        db: &PerfDatabase,
    ) -> Result<Option<crate::perf_database::state_space::GdnVerifyKernels>, AicError> {
        db.state_space.gdn_verify_kernels(
            &self.kernel_source,
            self.linear_attention_verify_backend.as_deref(),
            self.linear_attention_replayssm_spec,
            self.linear_attention_backend.as_deref(),
            self.linear_attention_prefill_backend.as_deref(),
            &self.mamba_ssm_dtype,
            self.num_k_heads,
            self.head_k_dim,
            self.num_v_heads,
            self.head_v_dim,
        )
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        batch_size: u32,
        seq_len: u32,
    ) -> Result<PerformanceResult, AicError> {
        if self.phase == "verify" {
            return self.query_verify(db, batch_size, seq_len);
        }
        self.query_phase(db, &self.phase, batch_size, seq_len)
    }

    /// The context or generation pricing of this op's kernel at `phase`.
    fn query_phase(
        &self,
        db: &PerfDatabase,
        phase: &str,
        batch_size: u32,
        seq_len: u32,
    ) -> Result<PerformanceResult, AicError> {
        // SOL (and the retired SOL_FULL alias) never reads the table, as in
        // the GEMM, attention, MoE and mHC operators. GDN has no util-space
        // empirical layer, so EMPIRICAL answers with the same analytic SOL
        // instead of reading measured rows.
        if matches!(
            db.database_mode,
            DatabaseMode::Sol | DatabaseMode::SolFull | DatabaseMode::Empirical
        ) {
            let latency = self.sol_latency_ms_at(db, phase, batch_size as f64, seq_len as f64);
            return Ok(PerformanceResult::new(latency, Source::Sol)
                .clamp_non_negative()
                .scaled(self.scale_factor));
        }
        // Mirrors Python `GDNKernel.query`: try the silicon table; on a
        // `PerfDataNotAvailableError`-class miss (the perf DB doesn't ship
        // every kernel/phase slice), fall back to a per-kernel SOL formula.
        // The op's arg-style SOL is threaded into the table query for
        // beyond-range util-hold (mirrors Python's engine record sol_fn).
        match db.state_space.query_gdn(
            &self.kernel_source,
            phase,
            batch_size,
            seq_len,
            self.d_model,
            self.d_conv,
            self.num_k_heads,
            self.head_k_dim,
            self.num_v_heads,
            self.head_v_dim,
            &self.mamba_ssm_dtype,
            self.linear_attention_backend.as_deref(),
            &|b, s| self.sol_latency_ms_at(db, phase, b, s),
        ) {
            Ok(Some(value)) => {
                Ok(
                    PerformanceResult::with_energy(value.latency, value.energy, Source::Silicon)
                        .clamp_non_negative()
                        .scaled(self.scale_factor),
                )
            }
            Ok(None) | Err(AicError::PerfDatabase(_)) => {
                let latency = self.sol_latency_ms_at(db, phase, batch_size as f64, seq_len as f64);
                Ok(PerformanceResult::new(latency, Source::Sol)
                    .clamp_non_negative()
                    .scaled(self.scale_factor))
            }
            Err(other) => Err(other),
        }
    }

    /// An MTP target-verify layer. The engine prices the generation phase at
    /// `requests * draft_tokens` (`batch * (nextn + 1)`); the verify rows are
    /// keyed by `(requests, draft_tokens)`, so the batch is divided back down
    /// (ties to even, as `KdaOp::effective_coords` does). `seq_len`, the KV
    /// position, does not enter the verify rows.
    ///
    /// SILICON and HYBRID sum the verify rows of the resolved lane
    /// ([`Self::verify_kernels`]). When any of them is missing for this shape,
    /// or on a backend without verify rows, the op is priced as before verify
    /// rows existed: the generation rows of its kernel at the scaled batch on
    /// the decode lane, reported `estimated` because decode rows stand in for
    /// the verify kernels (a decode-row miss stays `sol`). No verify value is
    /// synthesized. SOL and EMPIRICAL price the verify byte model of the
    /// resolved kernels, or the generation one where no lane resolves.
    fn query_verify(
        &self,
        db: &PerfDatabase,
        batch_size: u32,
        seq_len: u32,
    ) -> Result<PerformanceResult, AicError> {
        if self.draft_tokens == 0 {
            return Err(AicError::InvalidEngineConfig(format!(
                "GDN verify operation {:?} needs draft_tokens > 0",
                self.name
            )));
        }
        let width = self.draft_tokens;
        let requests = (batch_size as f64 / width as f64)
            .round_ties_even()
            .max(1.0) as u32;
        let sol = |label: &str, b: f64, s: f64| self.verify_sol_latency_ms(db, label, b, s);
        let sol_mode = matches!(
            db.database_mode,
            DatabaseMode::Sol | DatabaseMode::SolFull | DatabaseMode::Empirical
        );
        match self.verify_kernels(db)? {
            Some(kernels) if sol_mode => {
                let latency = kernels
                    .labels()
                    .map(|label| sol(label, requests as f64, width as f64))
                    .sum();
                return Ok(PerformanceResult::new(latency, Source::Sol)
                    .clamp_non_negative()
                    .scaled(self.scale_factor));
            }
            Some(kernels) => match db.state_space.query_gdn_verify(
                kernels,
                requests,
                width,
                self.d_model,
                self.d_conv,
                self.num_k_heads,
                self.head_k_dim,
                self.num_v_heads,
                self.head_v_dim,
                &self.mamba_ssm_dtype,
                &sol,
            ) {
                Ok(Some(value)) => {
                    return Ok(PerformanceResult::with_energy(
                        value.latency,
                        value.energy,
                        Source::Silicon,
                    )
                    .clamp_non_negative()
                    .scaled(self.scale_factor));
                }
                Ok(None) | Err(AicError::PerfDatabase(_)) => {}
                Err(other) => return Err(other),
            },
            None => {}
        }
        let mut fallback = self.query_phase(db, "generation", batch_size, seq_len)?;
        if fallback.source == Source::Silicon {
            fallback.source = Source::Estimated;
        }
        Ok(fallback)
    }

    /// Memory-bound byte model of one verify row's kernel `label` at
    /// `requests` requests of `draft_tokens` tokens (`x = requests *
    /// draft_tokens`), over GPU memory bandwidth. Activations are BF16 (2 B);
    /// the recurrent state `S = num_v_heads * head_k_dim * head_v_dim`
    /// elements of the op's state dtype. `K = num_k_heads * head_k_dim`,
    /// `V = num_v_heads * head_v_dim`, `C = 2K + V` the packed q/k/v width.
    ///
    /// - `causal_conv1d_update`: the decode convolution's bytes over `x`
    ///   tokens (`x C (d_conv + 1) 2` read, `x C 2` written).
    /// - the projection splits: each token's `[q|k|v|z]` and `[b|a]`
    ///   (`C + V + 2 num_v_heads` elements) read and written once.
    /// - `fused_qkv_split_gdn_prefill`: `x C` elements read and written.
    /// - the Triton and FlashInfer recurrences: q/k/v of `x` tokens and each
    ///   request's committed state read; the output of `x` tokens and one
    ///   intermediate state per token written (the per-draft state buffer).
    /// - `gdn_replayssm_spec_decode`: q/k/v and the committed state read as
    ///   above; the output and each token's ring entries written (`d` and raw
    ///   `v`, `V` each; `k` and raw `k`, `K` each, in BF16; the gate `g`,
    ///   `num_v_heads` float32) instead of per-token states.
    fn verify_sol_latency_ms(
        &self,
        db: &PerfDatabase,
        label: &str,
        requests: f64,
        draft_tokens: f64,
    ) -> f64 {
        let mem_bw = db.system_spec.gpu.mem_bw.max(1.0);
        self.verify_sol_bytes(label, requests, draft_tokens) / mem_bw * 1000.0
    }

    fn verify_sol_bytes(&self, label: &str, requests: f64, draft_tokens: f64) -> f64 {
        let x = requests * draft_tokens.max(1.0);
        let nv = self.num_v_heads as f64;
        let k = self.num_k_heads as f64 * self.head_k_dim as f64;
        let v = nv * self.head_v_dim as f64;
        let c = 2.0 * k + v;
        let state =
            nv * self.head_k_dim as f64 * self.head_v_dim as f64 * self.state_element_bytes();
        let d_conv = self.d_conv as f64;
        let (read, write) = match label {
            "causal_conv1d_update" => (x * c * (d_conv + 1.0) * 2.0, x * c * 2.0),
            "fused_qkvzba_split_reshape_cat_contiguous" | "fix_query_key_value_ordering" => {
                let elements = x * (c + v + 2.0 * nv);
                (elements * 2.0, elements * 2.0)
            }
            "fused_qkv_split_gdn_prefill" => (x * c * 2.0, x * c * 2.0),
            "fused_sigmoid_gating_delta_rule_update" | "flashinfer_gated_delta_rule_mtp" => {
                (x * c * 2.0 + requests * state, x * v * 2.0 + x * state)
            }
            "gdn_replayssm_spec_decode" => (
                x * c * 2.0 + requests * state,
                x * v * 2.0 + x * (2.0 * v + 2.0 * k) * 2.0 + x * nv * 4.0,
            ),
            _ => (x * self.d_model as f64 * 2.0, x * self.d_model as f64 * 2.0),
        };
        read + write
    }

    #[cfg(test)]
    fn sol_latency_ms(&self, db: &PerfDatabase, batch_size: f64, seq_len: f64) -> f64 {
        self.sol_latency_ms_at(db, &self.phase, batch_size, seq_len)
    }

    /// Mirrors Python `GDNKernel.get_sol()`. Per-kernel byte-count formula
    /// divided by GPU memory bandwidth. `f64` coordinates because the
    /// perf_interp engine evaluates SOL at blended/snapped anchor points.
    fn sol_latency_ms_at(
        &self,
        db: &PerfDatabase,
        phase: &str,
        batch_size: f64,
        seq_len: f64,
    ) -> f64 {
        let x = if phase == "context" && seq_len > 0.0 {
            batch_size * seq_len
        } else {
            batch_size
        };
        let bs = batch_size;
        let nk = self.num_k_heads as f64;
        let hk = self.head_k_dim as f64;
        let nv = self.num_v_heads as f64;
        let hv = self.head_v_dim as f64;
        // Packed q/k/v convolution width (2K + V), matching the collector's conv_dim.
        let conv_channels = 2.0 * nk * hk + nv * hv;
        let d_conv = self.d_conv as f64;
        let d_model = self.d_model as f64;
        let state_size = nv * hk * hv;
        let chunk_size = 64.0_f64;
        // Python: `(s // chunk_size) if s else 0` — floor division.
        let num_chunks = if seq_len > 0.0 {
            (seq_len / 64.0).floor()
        } else {
            0.0
        };
        let h_chunks_bytes = num_chunks * state_size * 2.0 * bs;
        let state_element_bytes = self.state_element_bytes();
        let _ = chunk_size; // reserved for clarity / future use

        let (read_bytes, write_bytes) = match self.kernel_source.as_str() {
            "causal_conv1d_fn" | "causal_conv1d_update" => (
                x * conv_channels * (d_conv + 1.0) * 2.0,
                x * conv_channels * 2.0,
            ),
            // q/k/v reads are 2K + V wide; recurrent-state bytes follow the
            // resolved model dtype while h_chunks stay input-dtype BF16.
            "chunk_gated_delta_rule" => (
                x * (2.0 * nk * hk + nv * hv) * 2.0
                    + state_size * state_element_bytes * bs
                    + h_chunks_bytes,
                x * nv * hv * 2.0 + state_size * state_element_bytes * bs + h_chunks_bytes,
            ),
            // GDN single-step decode: reads q/k/v (2K + V wide) plus the
            // recurrent state. The logical FLA recurrence follows the model's
            // resolved state dtype; the explicit FlashInfer lane remains BF16
            // (2 bytes) -- sglang's server_args.py
            // _handle_linear_attn_backend (server_args.py:4884-4915 @ pinned
            // v0.5.14 clone) auto-selects this backend on compute-capability
            // major 10 and hard-errors a non-bf16 state there. q/k/v
            // activation terms stay 2-byte bf16 for both lanes.
            "fused_sigmoid_gating_delta_rule_update" | "flashinfer_gated_delta_rule_decode" => {
                let state_bytes = if self.kernel_source == "flashinfer_gated_delta_rule_decode" {
                    2.0
                } else {
                    state_element_bytes
                };
                (
                    x * (2.0 * nk * hk + nv * hv) * 2.0 + state_size * state_bytes * bs,
                    x * nv * hv * 2.0 + state_size * state_bytes * bs,
                )
            }
            _ => (x * d_model * 2.0, x * d_model * 2.0),
        };
        let mem_bw = db.system_spec.gpu.mem_bw.max(1.0);
        (read_bytes + write_bytes) / mem_bw * 1000.0
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KdaOp {
    pub name: String,
    pub scale_factor: f64,
    /// KDA kernel name. Context uses `causal_conv1d_fn_qkv3` and
    /// `chunk_kda`; generation uses `causal_conv1d_update` and
    /// `fused_recurrent_kda_packed_decode`, or the fused `kda_fused_decode`.
    /// Verify uses
    /// `causal_conv1d_update` and `fused_sigmoid_gating_delta_rule_update`.
    pub kernel_source: String,
    /// "context" | "generation" | "verify" (matches Python; the SOL byte
    /// model and the verify batch division key on this phase).
    pub phase: String,
    pub d_model: u32,
    pub d_conv: u32,
    pub num_k_heads: u32,
    pub head_k_dim: u32,
    pub num_v_heads: u32,
    pub head_v_dim: u32,
    /// Verify-phase token width (speculative block size + 1). Python sends
    /// `op._draft_tokens`; 0 outside verify.
    pub draft_tokens: i64,
    /// Resolved recurrent cache dtype for FPM SOL. Profile compilation fills
    /// this from runtime observations. None means unrecorded, including legacy
    /// JSON; the op-level FP32 contract is unchanged. Never infer it from padding.
    #[serde(default)]
    pub recurrent_state_dtype: Option<String>,
}

impl KdaOp {
    /// Analytic KDA latency for whole-forward SOL transfer. Keep fractional
    /// prefill lengths: FPM back-maps total tokens divided by request count.
    /// This uses the same byte model as the op-level estimate, without probing
    /// silicon tables or selecting a different kernel from their contents.
    pub(crate) fn fpm_sol_latency_ms(
        &self,
        db: &PerfDatabase,
        batch_size: f64,
        seq_len: f64,
    ) -> Result<f64, AicError> {
        // The profile binder resolves auto to float32 only for audited runtime
        // evidence. An unresolved setting has no qualified state byte width.
        if self.recurrent_state_dtype.as_deref() != Some("float32") {
            return Err(AicError::SolNotImplemented(format!(
                "forward_model='fpm' KDA SOL requires observed float32 recurrent state; got {:?}; use direct interpolation",
                self.recurrent_state_dtype
            )));
        }
        let kernel = self.kernel_source.as_str();
        let (seq_len, supported) = match self.phase.as_str() {
            "context" => (
                seq_len,
                matches!(
                    kernel,
                    "causal_conv1d_fn_qkv3"
                        | "chunk_kda"
                        | "chunk_kda_with_fused_gate"
                        | "flashkda_fwd"
                ),
            ),
            "generation" => (
                0.0,
                matches!(
                    kernel,
                    "causal_conv1d_update"
                        | "fused_recurrent_kda_packed_decode"
                        | "fused_kda_decode"
                        | "kda_fused_decode"
                ),
            ),
            phase => {
                return Err(AicError::SolNotImplemented(format!(
                    "forward_model='fpm' KDA SOL supports autoregressive context/generation, got {phase:?}"
                )));
            }
        };
        if !supported {
            return Err(AicError::SolNotImplemented(format!(
                "forward_model='fpm' KDA SOL has no byte model for kernel {kernel:?} in phase {:?}",
                self.phase
            )));
        }
        Ok(
            self.sol_latency_ms_with(db, &self.kernel_source, batch_size, seq_len)
                * self.scale_factor,
        )
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        batch_size: u32,
        seq_len: u32,
    ) -> Result<PerformanceResult, AicError> {
        // Mirrors Python `KDAKernel.query`: silicon-first, SOL fallback on a
        // perf-DB miss, with the op's arg-style SOL threaded into the table
        // query for beyond-range util-hold (same shape as GdnOp above).
        // Verify batching is normalized ONCE here — both the table lookup and
        // the SOL fallback see the adjusted `(batch, seq)` coordinates.
        let (batch_size, seq_len) = self.effective_coords(batch_size, seq_len);
        // SOL (and the retired SOL_FULL alias) never reads the table, as in
        // the GEMM, attention, MoE and mHC operators. KDA has no util-space
        // empirical layer, so EMPIRICAL answers with the same analytic SOL
        // instead of reading measured rows. The fused-kernel reroutes below
        // choose measured rows, so they do not apply here; the fused byte
        // models equal the sum of their constituents, so the per-layer SOL
        // total is unchanged.
        if matches!(
            db.database_mode,
            DatabaseMode::Sol | DatabaseMode::SolFull | DatabaseMode::Empirical
        ) {
            let latency = self.sol_latency_ms_with(
                db,
                &self.kernel_source,
                batch_size as f64,
                seq_len as f64,
            );
            return Ok(PerformanceResult::new(latency, Source::Sol)
                .clamp_non_negative()
                .scaled(self.scale_factor));
        }
        // SM100 sglang datasets verify DSPARK speculation through the fused
        // CuTeDSL kernel (`fused_kda_decode_mtp_dspark`) — one row covering
        // BOTH the conv update and the chain-verify recurrence, with no
        // Triton verify rows collected. Route the recurrence op onto the
        // fused table and fold the conv op to zero (its cost is inside the
        // fused row). Python twin: `KDAKernel._query_kda_table`.
        let mut kernel_source = self.kernel_source.as_str();
        if self.phase == "verify"
            && matches!(
                kernel_source,
                "fused_sigmoid_gating_delta_rule_update" | "causal_conv1d_update"
            )
            && !db.state_space.kda_has_verify_rows(kernel_source)
            && db
                .state_space
                .kda_has_verify_rows("fused_kda_decode_mtp_dspark")
        {
            if kernel_source == "causal_conv1d_update" {
                return Ok(PerformanceResult::new(0.0, Source::Silicon)
                    .clamp_non_negative()
                    .scaled(self.scale_factor));
            }
            kernel_source = "fused_kda_decode_mtp_dspark";
        }
        // Fused attempt-and-verify decode: the K3 TP8 12-head shard serves
        // decode through kda_fused_decode (conv + recurrence + gated RMSNorm
        // in one launch), so SM100-era datasets carry a single fused
        // generation row for that shard and no Triton pair. Route per model
        // key — Python twin does this BEFORE its nearest-shard fallback.
        if self.phase == "generation"
            && matches!(
                kernel_source,
                "fused_recurrent_kda_packed_decode" | "causal_conv1d_update"
            )
            && !db.state_space.kda_has_key(
                kernel_source,
                "generation",
                self.d_model,
                self.d_conv,
                self.num_k_heads,
                self.head_k_dim,
                self.num_v_heads,
                self.head_v_dim,
            )
            && db.state_space.kda_has_key(
                "kda_fused_decode",
                "generation",
                self.d_model,
                self.d_conv,
                self.num_k_heads,
                self.head_k_dim,
                self.num_v_heads,
                self.head_v_dim,
            )
        {
            if kernel_source == "causal_conv1d_update" {
                return Ok(PerformanceResult::new(0.0, Source::Silicon)
                    .clamp_non_negative()
                    .scaled(self.scale_factor));
            }
            kernel_source = "kda_fused_decode";
        }
        match db.state_space.query_kda(
            kernel_source,
            &self.phase,
            batch_size,
            seq_len,
            self.d_model,
            self.d_conv,
            self.num_k_heads,
            self.head_k_dim,
            self.num_v_heads,
            self.head_v_dim,
            &|b, s| self.sol_latency_ms_with(db, kernel_source, b, s),
        ) {
            Ok(Some(value)) => {
                Ok(
                    PerformanceResult::with_energy(value.latency, value.energy, Source::Silicon)
                        .clamp_non_negative()
                        .scaled(self.scale_factor),
                )
            }
            Ok(None) | Err(AicError::PerfDatabase(_)) => {
                let latency =
                    self.sol_latency_ms_with(db, kernel_source, batch_size as f64, seq_len as f64);
                Ok(PerformanceResult::new(latency, Source::Sol)
                    .clamp_non_negative()
                    .scaled(self.scale_factor))
            }
            Err(other) => Err(other),
        }
    }

    /// Phase-normalized `(batch, seq)` for the table lookup and the SOL
    /// fallback. Mirrors Python `KDAKernel.query`:
    /// - context: pass-through.
    /// - verify: `seq_len := draft_tokens`; the backend scales the generation
    ///   batch by `(nextn + 1)` to model the verify token width, and the
    ///   verify table is keyed by `(requests, draft_tokens)`, so divide the
    ///   scaled batch back down: `batch := max(1, round(batch / draft))`.
    /// - generation: `seq := 0` (Python passes `seq_len=None`; generation
    ///   SOL formulas treat it as absent).
    fn effective_coords(&self, batch_size: u32, seq_len: u32) -> (u32, u32) {
        match self.phase.as_str() {
            "context" => (batch_size, seq_len),
            "verify" => {
                let draft = self.draft_tokens.clamp(0, u32::MAX as i64) as u32;
                let batch = if self.draft_tokens > 0 {
                    // Python `round()` is banker's rounding — keep ties-to-even.
                    (batch_size as f64 / self.draft_tokens as f64)
                        .round_ties_even()
                        .max(1.0) as u32
                } else {
                    batch_size
                };
                (batch, draft)
            }
            _ => (batch_size, 0),
        }
    }

    /// `sol_latency_ms` with an explicit kernel source, so the fused-verify
    /// reroute in `query` prices SOL anchors with the routed kernel's byte
    /// model (Python's `get_sol` closure reads the rebound `kernel_source`).
    fn sol_latency_ms_with(
        &self,
        db: &PerfDatabase,
        kernel_source: &str,
        batch_size: f64,
        seq_len: f64,
    ) -> f64 {
        let mem_bw = db.system_spec.gpu.mem_bw.max(1.0);
        self.sol_total_bytes_with(kernel_source, batch_size, seq_len) / mem_bw * 1000.0
    }

    /// Memory-bound byte model (read + write). Pure so the formulas are unit
    /// testable without a `PerfDatabase`.
    fn sol_total_bytes(&self, batch_size: f64, seq_len: f64) -> f64 {
        self.sol_total_bytes_with(&self.kernel_source, batch_size, seq_len)
    }

    fn sol_total_bytes_with(&self, kernel_source: &str, batch_size: f64, seq_len: f64) -> f64 {
        let b = batch_size;
        let s = seq_len;
        let x = if (self.phase == "context" || self.phase == "verify") && s > 0.0 {
            b * s
        } else {
            b
        };
        let proj_size = self.num_v_heads as f64 * self.head_v_dim as f64;
        // fp32 delta-rule state: [num_v_heads, head_k_dim, head_v_dim].
        let state_bytes =
            self.num_v_heads as f64 * self.head_k_dim as f64 * self.head_v_dim as f64 * 4.0;
        let d_conv = self.d_conv as f64;
        let d_model = self.d_model as f64;
        // SOL-only aliasing of the vLLM physical kernels onto the canonical
        // byte models (Python `_query_kda_table`; the TABLE lookup keeps the
        // physical name — no alias map on load, unlike GDN).
        let kernel = match kernel_source {
            // vLLM prefill cores: same chunked-scan byte model as chunk_kda.
            "chunk_kda_with_fused_gate" | "flashkda_fwd" => "chunk_kda",
            // vLLM fused decode = conv update + recurrence + gated norm.
            "fused_kda_decode" => "kda_fused_decode",
            // vLLM chain-verify kernel: same traffic as the sglang verify op.
            "fused_recurrent_kda" => "fused_sigmoid_gating_delta_rule_update",
            other => other,
        };
        let (read_bytes, write_bytes) = match kernel {
            // Three sequential convs, each over proj_size channels.
            "causal_conv1d_fn_qkv3" => (
                3.0 * (x * proj_size * (d_conv + 1.0) * 2.0),
                3.0 * (x * proj_size * 2.0),
            ),
            "causal_conv1d_update" => {
                let conv_channels = 3.0 * proj_size;
                (
                    x * conv_channels * (d_conv + 1.0) * 2.0,
                    x * conv_channels * 2.0,
                )
            }
            "chunk_kda" => {
                // Chunked delta-rule scan; per-chunk states h [B, NT, H, K, V]
                // round-trip through global memory (fp32 state).
                // Python: `(s // chunk_size) if s else 0` — floor division.
                let num_chunks = if s > 0.0 { (s / 64.0).floor() } else { 0.0 };
                let h_chunks_bytes = num_chunks * state_bytes * b;
                // q/k/v plus the per-K gate g are all x * proj_size wide.
                (
                    x * 4.0 * proj_size * 2.0 + state_bytes * b + h_chunks_bytes,
                    x * proj_size * 2.0 + state_bytes * b + h_chunks_bytes,
                )
            }
            "fused_recurrent_kda_packed_decode" => (
                x * (3.0 * proj_size + proj_size) * 2.0 + state_bytes * b,
                x * proj_size * 2.0 + state_bytes * b,
            ),
            // Verify: reads committed state once per request, writes one
            // intermediate fp32 state per draft token.
            "fused_sigmoid_gating_delta_rule_update" => (
                x * 4.0 * proj_size * 2.0 + state_bytes * b,
                x * proj_size * 2.0 + state_bytes * x,
            ),
            // SM100 sglang fused CuTeDSL DSPARK verify: conv update +
            // chain-verify recurrence in one kernel (sum of the two
            // constituent byte models above).
            "fused_kda_decode_mtp_dspark" => {
                let conv_channels = 3.0 * proj_size;
                (
                    x * conv_channels * (d_conv + 1.0) * 2.0
                        + (x * 4.0 * proj_size * 2.0 + state_bytes * b),
                    x * conv_channels * 2.0 + (x * proj_size * 2.0 + state_bytes * x),
                )
            }
            // Fused attempt-and-verify decode (12-head TP8 shard): conv
            // update + packed recurrence + gated RMSNorm in one launch (sum
            // of the two constituent decode byte models above).
            "kda_fused_decode" => {
                let conv_channels = 3.0 * proj_size;
                (
                    x * conv_channels * (d_conv + 1.0) * 2.0
                        + (x * (3.0 * proj_size + proj_size) * 2.0 + state_bytes * b),
                    x * conv_channels * 2.0 + (x * proj_size * 2.0 + state_bytes * b),
                )
            }
            _ => (x * d_model * 2.0, x * d_model * 2.0),
        };
        read_bytes + write_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdp_sol_bytes_include_intermediate_states() {
        let mut op = GdpOp {
            name: "gdp".into(),
            scale_factor: 1.0,
            kernel_source: "causal_conv1d_fwd".into(),
            phase: "context".into(),
            d_model: 5632,
            d_conv: 4,
            num_heads: 40,
            num_groups: 40,
            head_v_dim: 64,
            head_k_dim: 128,
            num_householder: 3,
            verify_width: 0,
            write_intermediate_state: false,
        };
        // 28,160 conv channels, 327,680 FP32 state elements; b=1, s=1.
        assert_eq!(op.sol_total_bytes(1.0, 1.0), 506_880.0);
        op.kernel_source = "gdp_recurrent".into();
        assert_eq!(op.sol_total_bytes(1.0, 1.0), 2_682_880.0);
        op.phase = "generation".into();
        op.kernel_source = "causal_conv1d_update".into();
        assert_eq!(op.sol_total_bytes(1.0, 0.0), 450_560.0);
        op.kernel_source = "gdp_decode".into();
        assert_eq!(op.sol_total_bytes(1.0, 0.0), 2_682_880.0);
        op.phase = "verify".into();
        op.verify_width = 3;
        assert_eq!(op.sol_total_bytes(6.0, 0.0), 5_611_520.0);
        op.write_intermediate_state = true;
        assert_eq!(op.sol_total_bytes(6.0, 0.0), 13_475_840.0);
        op.kernel_source = "causal_conv1d_update".into();
        assert_eq!(op.sol_total_bytes(6.0, 0.0), 3_717_120.0);
    }

    #[test]
    fn gdp_modes_reject_missing_silicon_without_fallback() {
        use crate::common::enums::TransferPolicy;
        use crate::perf_database::energy_test_fixtures::write_energy_systems_root;
        let root = tempfile::tempdir().unwrap();
        write_energy_systems_root(root.path());
        std::fs::create_dir_all(root.path().join("data/test/1.0")).unwrap();
        let db = |mode| {
            PerfDatabase::load(root.path(), "testsys", "test", "1.0")
                .unwrap()
                .with_mode(mode, TransferPolicy::ALL)
        };
        let op = GdpOp {
            name: "gdp".into(),
            scale_factor: 1.0,
            kernel_source: "gdp_decode".into(),
            phase: "generation".into(),
            d_model: 5632,
            d_conv: 4,
            num_heads: 40,
            num_groups: 40,
            head_v_dim: 64,
            head_k_dim: 128,
            num_householder: 3,
            verify_width: 1,
            write_intermediate_state: false,
        };
        for mode in [DatabaseMode::Silicon, DatabaseMode::Hybrid] {
            let view = db(mode);
            assert!(matches!(
                op.query(&view, 1, 0),
                Err(AicError::PerfDatabase(_))
            ));
        }
        let view = db(DatabaseMode::Empirical);
        assert!(matches!(
            op.query(&view, 1, 0),
            Err(AicError::EmpiricalNotImplemented(_))
        ));
        let view = db(DatabaseMode::Sol);
        let result = op.query(&view, 1, 0).unwrap();
        // 2,682,880 bytes at the fixture's 7.7e12 bytes/second.
        assert_eq!(result.source, Source::Sol);
        assert!((result.latency_ms - 2_682_880.0 / 7.7e12 * 1000.0).abs() < 1e-15);
    }

    /// Census anchor for the capability-major-10 sglang GDN FlashInfer decode lane
    /// (AIC-1745 Task 4, Rust twin of Task 3's
    /// `test_flashinfer_lane_sol_matches_census_at_bs128`,
    /// `tests/unit/sdk/database/test_gdn_flashinfer_lane.py`). Same shape:
    /// Qwen3.5-397B GDN dims (num_k_heads=16, head_k_dim=128, num_v_heads=64,
    /// head_v_dim=128) tp4-sharded (head COUNTS only, per qwen35.py's
    /// `gdn_nk_per_tp = nk // tp` / `gdn_nv_per_tp = nv // tp`: nk=4, nv=16),
    /// batch_size=128, real gb300/sglang/0.5.14 spec (mem_bw=8e12,
    /// sm_version=103). `d_model` below is 8192, a deliberate synthetic
    /// stand-in -- not 397B's real value (4096). The current packaged GDN
    /// table has no FlashInfer rows because all declared model cases use
    /// float32 state; this explicit bf16 operation therefore pins the pure-SOL
    /// closed form without claiming packaged silicon coverage.
    ///
    /// Hand-derived expectation (state_bytes=2 for this lane):
    ///   state_size = nv*hk*hv = 16*128*128 = 262144
    ///   read  = b*(2*nk*hk + nv*hv)*2 + state_size*2*b
    ///         = 128*(2*4*128 + 16*128)*2 + 262144*2*128 = 786432 + 67108864 = 67895296
    ///   write = b*nv*hv*2 + state_size*2*b = 128*16*128*2 + 67108864 = 524288 + 67108864 = 67633152
    ///   sol_us = (read+write) / mem_bw * 1e6 = 135528448 / 8e12 * 1e6 = 16.941056
    /// matches Python's pinned "16.94 us/layer" at this exact shape
    /// (task-3-report.md Sec. 7, commit 21a4938).
    #[test]
    fn gdn_flashinfer_lane_sol_matches_python_bs128_census_anchor() {
        let systems_root = crate::test_systems::path("");
        let db = PerfDatabase::load(&systems_root, "gb300", "sglang", "0.5.14")
            .expect("gb300/sglang/0.5.14 must load");
        assert_eq!(db.system_spec.gpu.sm_version, Some(103));

        let op = GdnOp {
            name: "gdn".into(),
            scale_factor: 1.0,
            kernel_source: "flashinfer_gated_delta_rule_decode".into(),
            phase: "generation".into(),
            d_model: 8192,
            d_conv: 4,
            num_k_heads: 4,
            head_k_dim: 128,
            num_v_heads: 16,
            head_v_dim: 128,
            mamba_ssm_dtype: "bfloat16".into(),
            linear_attention_backend: None,
            draft_tokens: 0,
            linear_attention_verify_backend: None,
            linear_attention_replayssm_spec: false,
            linear_attention_prefill_backend: None,
        };

        let sol_us = op.sol_latency_ms(&db, 128.0, 0.0) * 1000.0;
        assert!(
            (sol_us - 16.941056).abs() < 1e-6,
            "sol_us = {sol_us}, expected 16.941056"
        );
    }

    #[test]
    fn gdn_context_and_fla_sol_state_bytes_follow_resolved_dtype() {
        let systems_root = crate::test_systems::path("");
        let db = PerfDatabase::load(&systems_root, "gb300", "sglang", "0.5.14")
            .expect("gb300/sglang/0.5.14 must load");
        let op = |kernel_source: &str, phase: &str, dtype: &str| GdnOp {
            name: "gdn".into(),
            scale_factor: 1.0,
            kernel_source: kernel_source.into(),
            phase: phase.into(),
            d_model: 1,
            d_conv: 4,
            num_k_heads: 0,
            head_k_dim: 1,
            num_v_heads: 1,
            head_v_dim: 1,
            mamba_ssm_dtype: dtype.into(),
            linear_attention_backend: None,
            draft_tokens: 0,
            linear_attention_verify_backend: None,
            linear_attention_replayssm_spec: false,
            linear_attention_prefill_backend: None,
        };

        // Context at (b=1,s=64): activation + chunk terms are 260 bytes;
        // recurrent-state read/write adds 8 bytes for FP32 or 4 for 16-bit.
        let batch = 1.0;
        let seq = 64.0;
        let context_fp32 =
            op("chunk_gated_delta_rule", "context", "float32").sol_latency_ms(&db, batch, seq);
        let context_bf16 =
            op("chunk_gated_delta_rule", "context", "bfloat16").sol_latency_ms(&db, batch, seq);
        let context_fp16 =
            op("chunk_gated_delta_rule", "context", "float16").sol_latency_ms(&db, batch, seq);
        assert!((context_bf16 - context_fp16).abs() < 1e-15);
        assert!((context_bf16 / context_fp32 - 264.0 / 268.0).abs() < 1e-12);

        // Generation at b=1: activation terms are 4 bytes; state read/write
        // adds 8 bytes for FP32 or 4 for 16-bit.
        let generation_fp32 = op(
            "fused_sigmoid_gating_delta_rule_update",
            "generation",
            "float32",
        )
        .sol_latency_ms(&db, batch, 0.0);
        let generation_bf16 = op(
            "fused_sigmoid_gating_delta_rule_update",
            "generation",
            "bfloat16",
        )
        .sol_latency_ms(&db, batch, 0.0);
        let generation_fp16 = op(
            "fused_sigmoid_gating_delta_rule_update",
            "generation",
            "float16",
        )
        .sol_latency_ms(&db, batch, 0.0);
        let generation_invalid = op(
            "fused_sigmoid_gating_delta_rule_update",
            "generation",
            "invalid",
        )
        .sol_latency_ms(&db, batch, 0.0);
        let explicit_flashinfer = op(
            "flashinfer_gated_delta_rule_decode",
            "generation",
            "float32",
        )
        .sol_latency_ms(&db, batch, 0.0);
        assert!((generation_bf16 - generation_fp16).abs() < 1e-15);
        assert!((generation_invalid - generation_fp32).abs() < 1e-15);
        assert!((explicit_flashinfer - generation_bf16).abs() < 1e-15);
        assert!((generation_bf16 / generation_fp32 - 8.0 / 12.0).abs() < 1e-12);
    }

    fn kda_op(kernel_source: &str, phase: &str, draft_tokens: i64) -> KdaOp {
        KdaOp {
            name: "kda".into(),
            scale_factor: 1.0,
            kernel_source: kernel_source.into(),
            phase: phase.into(),
            d_model: 4096,
            d_conv: 4,
            num_k_heads: 16,
            head_k_dim: 128,
            num_v_heads: 16,
            head_v_dim: 128,
            draft_tokens,
            recurrent_state_dtype: Some("float32".into()),
        }
    }

    #[test]
    fn fpm_kda_sol_rejects_unknown_kernels() {
        let systems_root = crate::test_systems::path("");
        let db = PerfDatabase::load(&systems_root, "gb300", "sglang", "0.5.14").unwrap();
        for phase in ["context", "generation"] {
            let error = kda_op("unknown_kda", phase, 0)
                .fpm_sol_latency_ms(&db, 2.0, 65.5)
                .unwrap_err();
            assert!(matches!(error, AicError::SolNotImplemented(_)));
            assert!(error.to_string().contains("unknown_kda"));
        }
    }

    #[test]
    fn fpm_kda_sol_rejects_non_fp32_and_unrecorded_recurrent_state() {
        let systems_root = crate::test_systems::path("");
        let db = PerfDatabase::load(&systems_root, "gb300", "sglang", "0.5.14").unwrap();
        for (phase, kernel) in [
            ("context", "flashkda_fwd"),
            ("generation", "fused_kda_decode"),
        ] {
            let mut op = kda_op(kernel, phase, 0);
            for dtype in [
                None,
                Some("bfloat16"),
                Some("float16"),
                Some("auto"),
                Some("invalid"),
            ] {
                op.recurrent_state_dtype = dtype.map(str::to_owned);
                let error = op.fpm_sol_latency_ms(&db, 2.0, 65.5).unwrap_err();
                assert!(matches!(error, AicError::SolNotImplemented(_)));
                assert!(error.to_string().contains("float32 recurrent state"));
            }
            op.recurrent_state_dtype = Some("float32".into());
            let fp32 = op.fpm_sol_latency_ms(&db, 2.0, 65.5).unwrap();
            assert!(fp32 > 0.0);
        }
    }

    #[test]
    fn fpm_kda_sol_rejects_verify_only_and_cross_phase_kernels() {
        let systems_root = crate::test_systems::path("");
        let db = PerfDatabase::load(&systems_root, "gb300", "sglang", "0.5.14").unwrap();
        for (phase, kernel) in [
            ("generation", "fused_kda_decode_mtp_dspark"),
            ("generation", "fused_recurrent_kda"),
            ("generation", "fused_sigmoid_gating_delta_rule_update"),
            ("context", "fused_kda_decode"),
            ("generation", "flashkda_fwd"),
        ] {
            let error = kda_op(kernel, phase, 0)
                .fpm_sol_latency_ms(&db, 1.0, 64.0)
                .unwrap_err();
            assert!(matches!(error, AicError::SolNotImplemented(_)));
        }
    }

    #[test]
    fn kda_verify_divides_scaled_batch_by_draft_tokens() {
        let op = kda_op("fused_sigmoid_gating_delta_rule_update", "verify", 4);
        // The backend scales the generation batch by (nextn + 1) = draft.
        assert_eq!(op.effective_coords(16, 1), (4, 4));
        // Python `max(1, round(...))` floor.
        assert_eq!(op.effective_coords(1, 1), (1, 4));
        // Python round() is banker's rounding: 10/4 = 2.5 -> 2, not 3.
        assert_eq!(op.effective_coords(10, 1), (2, 4));
        // draft_tokens == 0: batch untouched, seq collapses to 0 (SOL x = b).
        let op0 = kda_op("fused_sigmoid_gating_delta_rule_update", "verify", 0);
        assert_eq!(op0.effective_coords(16, 1), (16, 0));
        // Generation drops the runtime seq (Python passes seq_len=None).
        let generation = kda_op("fused_recurrent_kda_packed_decode", "generation", 0);
        assert_eq!(generation.effective_coords(8, 4096), (8, 0));
    }

    #[test]
    fn kda_fused_decode_sol_is_conv_plus_packed_recurrence() {
        // The fused attempt-and-verify decode covers the conv update AND the
        // packed recurrence (plus the folded gated RMSNorm); its byte model
        // must equal the sum of the two constituent models (Python parity).
        let fused = kda_op("kda_fused_decode", "generation", 0);
        let vllm = kda_op("fused_kda_decode", "generation", 0);
        let conv = kda_op("causal_conv1d_update", "generation", 0);
        let recurrence = kda_op("fused_recurrent_kda_packed_decode", "generation", 0);
        for b in [1.0, 8.0, 256.0] {
            assert_eq!(
                fused.sol_total_bytes(b, 0.0),
                conv.sol_total_bytes(b, 0.0) + recurrence.sol_total_bytes(b, 0.0)
            );
            // Per sequence: two FP32 16x128x128 states plus 5 BF16
            // projections of 2048 elements = 2,117,632 bytes. A four-tap
            // update reads five and writes one BF16 value on 3x2048 channels.
            assert_eq!(vllm.sol_total_bytes(b, 0.0), b * (2_117_632.0 + 73_728.0));
        }
    }

    #[test]
    fn kda_fused_verify_sol_is_conv_plus_recurrence() {
        // The SM100 fused CuTeDSL DSPARK verify kernel covers the conv update
        // AND the chain-verify recurrence; its byte model must equal the sum
        // of the two constituent models (Python `get_sol` parity).
        let fused = kda_op("fused_kda_decode_mtp_dspark", "verify", 4);
        let conv = kda_op("causal_conv1d_update", "verify", 4);
        let recurrence = kda_op("fused_sigmoid_gating_delta_rule_update", "verify", 4);
        for (b, s) in [(1.0, 2.0), (4.0, 4.0), (64.0, 8.0)] {
            assert_eq!(
                fused.sol_total_bytes(b, s),
                conv.sol_total_bytes(b, s) + recurrence.sol_total_bytes(b, s)
            );
        }
    }

    #[test]
    fn kda_sol_byte_model_matches_python_formulas() {
        // Shape: proj_size = 16*128 = 2048; state_bytes = 16*128*128*4 = 1048576.
        let proj = 2048.0;
        let state = 1_048_576.0;

        // Verify recurrence at (b=2, s=4): x = 8.
        // read = 8*4*2048*2 + state*2; write = 8*2048*2 + state*8.
        let op = kda_op("fused_sigmoid_gating_delta_rule_update", "verify", 4);
        let x = 8.0;
        let expected = (x * 4.0 * proj * 2.0 + state * 2.0) + (x * proj * 2.0 + state * x);
        assert_eq!(op.sol_total_bytes(2.0, 4.0), expected);

        // vLLM prefill core aliases onto the chunk_kda byte model
        // (b=1, s=128 -> x=128, num_chunks=2).
        let op = kda_op("flashkda_fwd", "context", 0);
        let x = 128.0;
        let h_chunks = 2.0 * state * 1.0;
        let expected =
            (x * 4.0 * proj * 2.0 + state + h_chunks) + (x * proj * 2.0 + state + h_chunks);
        assert_eq!(op.sol_total_bytes(1.0, 128.0), expected);

        // Packed conv update (generation, x = b): 3P channels.
        let op = kda_op("causal_conv1d_update", "generation", 0);
        let ch = 3.0 * proj;
        let expected = 8.0 * ch * 5.0 * 2.0 + 8.0 * ch * 2.0;
        assert_eq!(op.sol_total_bytes(8.0, 0.0), expected);

        // qkv3 context conv: three sequential convs over proj channels.
        let op = kda_op("causal_conv1d_fn_qkv3", "context", 0);
        let x = 2.0 * 64.0;
        let expected = 3.0 * (x * proj * 5.0 * 2.0) + 3.0 * (x * proj * 2.0);
        assert_eq!(op.sol_total_bytes(2.0, 64.0), expected);

        // Unknown kernel: d_model round-trip.
        let op = kda_op("mystery_kernel", "generation", 0);
        assert_eq!(op.sol_total_bytes(4.0, 0.0), 4.0 * 4096.0 * 2.0 * 2.0);
    }

    /// A decode op reads its measured row instead of the analytic estimate.
    /// Synthetic fixture: one `causal_conv1d_update` row at `batch=2`; the
    /// query hits it exactly, so the expected latency is the stored value
    /// times `scale_factor`. A decode kernel without rows keeps the analytic
    /// estimate.
    #[test]
    fn mamba2_decode_op_reads_its_measured_row() {
        use crate::perf_database::energy_test_fixtures::{
            Col, write_energy_systems_root, write_parquet,
        };
        let root = tempfile::tempdir().expect("tmpdir");
        write_energy_systems_root(root.path());
        let data = root.path().join("data/test/1.0");
        std::fs::create_dir_all(&data).expect("mkdir data");
        write_parquet(
            &data.join("mamba2_perf.parquet"),
            &[
                Col::Str("kernel_source", vec!["causal_conv1d_update"]),
                Col::Str("phase", vec!["generation"]),
                Col::I64("batch_size", vec![2]),
                Col::I64("seq_len", vec![1]),
                Col::I64("d_model", vec![1024]),
                Col::I64("d_state", vec![64]),
                Col::I64("d_conv", vec![4]),
                Col::I64("nheads", vec![16]),
                Col::I64("head_dim", vec![64]),
                Col::I64("n_groups", vec![4]),
                Col::I64("chunk_size", vec![128]),
                Col::F64("latency", vec![0.25]),
            ],
        );
        let db = PerfDatabase::load(root.path(), "testsys", "test", "1.0").expect("load");
        let op = |kernel_source: &str| Mamba2Op {
            name: "generation_mamba".into(),
            scale_factor: 2.0,
            kernel_source: kernel_source.into(),
            phase: "generation".into(),
            d_model: 1024,
            d_state: 64,
            d_conv: 4,
            nheads: 16,
            head_dim: 64,
            n_groups: 4,
            chunk_size: 128,
        };
        let measured = op("causal_conv1d_update").query(&db, 2, 1024).unwrap();
        assert_eq!(measured.source, Source::Silicon);
        assert_eq!(measured.latency_ms, 0.5);
        let analytic = op("selective_state_update").query(&db, 2, 1024).unwrap();
        assert_eq!(analytic.source, Source::Sol);
    }

    /// A per-shard op (8 heads, 2 groups) over a table that holds only the
    /// full layer (16 heads, 4 groups) prices at the analytic estimate in
    /// SILICON and HYBRID instead of reading the full-layer row. Hand-derived
    /// SOL for the shard: conv_dim = 8*64 + 2*2*64 = 768 channels; x = b*s =
    /// 1024; bytes = x*conv_dim*(d_conv+1)*2 + x*conv_dim*2 = 9_437_184 over
    /// the fixture's 7.7e12 B/s memory bandwidth, times `scale_factor` 2.0.
    #[test]
    fn mamba2_per_shard_shape_miss_prices_at_sol_in_silicon_and_hybrid() {
        use crate::common::enums::{DatabaseMode, TransferPolicy};
        use crate::perf_database::energy_test_fixtures::{
            Col, write_energy_systems_root, write_parquet,
        };
        let root = tempfile::tempdir().expect("tmpdir");
        write_energy_systems_root(root.path());
        let data = root.path().join("data/test/1.0");
        std::fs::create_dir_all(&data).expect("mkdir data");
        write_parquet(
            &data.join("mamba2_perf.parquet"),
            &[
                Col::Str("kernel_source", vec!["causal_conv1d_fn"]),
                Col::Str("phase", vec!["context"]),
                Col::I64("batch_size", vec![2]),
                Col::I64("seq_len", vec![512]),
                Col::I64("d_model", vec![1024]),
                Col::I64("d_state", vec![64]),
                Col::I64("d_conv", vec![4]),
                Col::I64("nheads", vec![16]),
                Col::I64("head_dim", vec![64]),
                Col::I64("n_groups", vec![4]),
                Col::I64("chunk_size", vec![128]),
                Col::F64("latency", vec![0.5]),
            ],
        );
        let shard = Mamba2Op {
            name: "context_mamba".into(),
            scale_factor: 2.0,
            kernel_source: "causal_conv1d_fn".into(),
            phase: "context".into(),
            d_model: 1024,
            d_state: 64,
            d_conv: 4,
            nheads: 8,
            head_dim: 64,
            n_groups: 2,
            chunk_size: 128,
        };
        let expected = 9_437_184.0 / 7.7e12 * 1000.0 * 2.0;
        for mode in [DatabaseMode::Silicon, DatabaseMode::Hybrid] {
            let db = PerfDatabase::load(root.path(), "testsys", "test", "1.0")
                .expect("load")
                .with_mode(mode, TransferPolicy::ALL);
            let result = shard.query(&db, 2, 512).unwrap();
            assert_eq!(result.source, Source::Sol, "{mode:?}");
            assert!(
                (result.latency_ms - expected).abs() <= 1e-12 * expected,
                "{mode:?}"
            );
        }
    }

    /// Mamba2 follows the database-mode semantics of the other table-backed
    /// operators: SILICON and HYBRID read measured rows, while SOL, the
    /// retired SOL_FULL alias and EMPIRICAL never read them. Mamba2 has no
    /// util-space empirical layer, so EMPIRICAL answers with the analytic SOL.
    ///
    /// Synthetic fixture: one context row at `[batch=2][seq=512]` and one
    /// decode row at `[batch=2]`; both queries hit them exactly, so a row
    /// read returns the stored value times `scale_factor` (2.0). Hand-derived
    /// SOL for this shape: conv_dim = 16*64 + 2*4*64 = 1536 channels and
    /// bytes = x*conv_dim*(d_conv+1)*2 + x*conv_dim*2, with x = b*s = 1024 for
    /// context (18_874_368 bytes) and x = b = 2 for decode (36_864 bytes),
    /// over the fixture's 7.7e12 B/s memory bandwidth.
    #[test]
    fn mamba2_reads_measured_rows_only_in_silicon_and_hybrid() {
        use crate::common::enums::{DatabaseMode, TransferPolicy};
        use crate::perf_database::energy_test_fixtures::{
            Col, write_energy_systems_root, write_parquet,
        };
        let root = tempfile::tempdir().expect("tmpdir");
        write_energy_systems_root(root.path());
        let data = root.path().join("data/test/1.0");
        std::fs::create_dir_all(&data).expect("mkdir data");
        write_parquet(
            &data.join("mamba2_perf.parquet"),
            &[
                Col::Str(
                    "kernel_source",
                    vec!["causal_conv1d_fn", "causal_conv1d_update"],
                ),
                Col::Str("phase", vec!["context", "generation"]),
                Col::I64("batch_size", vec![2, 2]),
                Col::I64("seq_len", vec![512, 1]),
                Col::I64("d_model", vec![1024, 1024]),
                Col::I64("d_state", vec![64, 64]),
                Col::I64("d_conv", vec![4, 4]),
                Col::I64("nheads", vec![16, 16]),
                Col::I64("head_dim", vec![64, 64]),
                Col::I64("n_groups", vec![4, 4]),
                Col::I64("chunk_size", vec![128, 128]),
                Col::F64("latency", vec![0.5, 0.25]),
            ],
        );
        let op = |kernel_source: &str, phase: &str| Mamba2Op {
            name: format!("{phase}_mamba"),
            scale_factor: 2.0,
            kernel_source: kernel_source.into(),
            phase: phase.into(),
            d_model: 1024,
            d_state: 64,
            d_conv: 4,
            nheads: 16,
            head_dim: 64,
            n_groups: 4,
            chunk_size: 128,
        };
        let context = op("causal_conv1d_fn", "context");
        let decode = op("causal_conv1d_update", "generation");
        let sol_ms = |bytes: f64| bytes / 7.7e12 * 1000.0 * 2.0;
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Hybrid,
            DatabaseMode::Empirical,
            DatabaseMode::Sol,
            DatabaseMode::SolFull,
        ] {
            let db = PerfDatabase::load(root.path(), "testsys", "test", "1.0")
                .expect("load")
                .with_mode(mode, TransferPolicy::ALL);
            let ctx = context.query(&db, 2, 512).unwrap();
            let dec = decode.query(&db, 2, 1024).unwrap();
            if matches!(mode, DatabaseMode::Silicon | DatabaseMode::Hybrid) {
                assert_eq!(
                    (ctx.source, ctx.latency_ms),
                    (Source::Silicon, 1.0),
                    "{mode:?}"
                );
                assert_eq!(
                    (dec.source, dec.latency_ms),
                    (Source::Silicon, 0.5),
                    "{mode:?}"
                );
            } else {
                assert_eq!(
                    (ctx.source, dec.source),
                    (Source::Sol, Source::Sol),
                    "{mode:?}"
                );
                let (ctx_sol, dec_sol) = (sol_ms(18_874_368.0), sol_ms(36_864.0));
                assert!(
                    (ctx.latency_ms - ctx_sol).abs() <= 1e-12 * ctx_sol,
                    "{mode:?}"
                );
                assert!(
                    (dec.latency_ms - dec_sol).abs() <= 1e-12 * dec_sol,
                    "{mode:?}"
                );
            }
        }
    }

    /// GDN follows the database-mode semantics of the other table-backed
    /// operators: SILICON and HYBRID read measured rows and fall back to the
    /// analytic SOL on a miss; SOL, the retired SOL_FULL alias and EMPIRICAL
    /// never read them. GDN has no util-space empirical layer, so EMPIRICAL
    /// answers with the analytic SOL.
    ///
    /// Synthetic fixture: one context row at `[batch=2][seq=512]` and one
    /// decode row at `[batch=2]`; both queries hit exactly, so a row read
    /// returns the stored value times `scale_factor` (2.0). Hand-derived SOL:
    /// conv_channels = 2*4*64 + 8*64 = 1024; context conv bytes =
    /// x*1024*5*2 + x*1024*2 with x = 2*512 (12_582_912 bytes); decode
    /// recurrence bytes with x = b = 2, state_size = 8*64*64 = 32768 at
    /// 4 bytes: read 2*1024*2 + 32768*4*2 = 266_240, write 2*512*2 +
    /// 32768*4*2 = 264_192, total 530_432 bytes; over the fixture's 7.7e12
    /// B/s memory bandwidth.
    #[test]
    fn gdn_reads_measured_rows_only_in_silicon_and_hybrid() {
        use crate::common::enums::TransferPolicy;
        use crate::perf_database::energy_test_fixtures::{
            Col, write_energy_systems_root, write_parquet,
        };
        let root = tempfile::tempdir().expect("tmpdir");
        write_energy_systems_root(root.path());
        let data = root.path().join("data/test/1.0");
        std::fs::create_dir_all(&data).expect("mkdir data");
        write_parquet(
            &data.join("gdn_perf.parquet"),
            &[
                Col::Str(
                    "kernel_source",
                    vec!["causal_conv1d_fn", "fused_sigmoid_gating_delta_rule_update"],
                ),
                Col::Str("phase", vec!["context", "generation"]),
                Col::I64("batch_size", vec![2, 2]),
                Col::I64("seq_len", vec![512, 1]),
                Col::I64("d_model", vec![1024, 1024]),
                Col::I64("d_conv", vec![4, 4]),
                Col::I64("num_k_heads", vec![4, 4]),
                Col::I64("head_k_dim", vec![64, 64]),
                Col::I64("num_v_heads", vec![8, 8]),
                Col::I64("head_v_dim", vec![64, 64]),
                Col::F64("latency", vec![0.5, 0.25]),
            ],
        );
        let op = |kernel_source: &str, phase: &str| GdnOp {
            name: format!("{phase}_gdn"),
            scale_factor: 2.0,
            kernel_source: kernel_source.into(),
            phase: phase.into(),
            d_model: 1024,
            d_conv: 4,
            num_k_heads: 4,
            head_k_dim: 64,
            num_v_heads: 8,
            head_v_dim: 64,
            mamba_ssm_dtype: "float32".into(),
            linear_attention_backend: None,
            draft_tokens: 0,
            linear_attention_verify_backend: None,
            linear_attention_replayssm_spec: false,
            linear_attention_prefill_backend: None,
        };
        let context = op("causal_conv1d_fn", "context");
        let decode = op("fused_sigmoid_gating_delta_rule_update", "generation");
        let missing = op("chunk_gated_delta_rule", "context");
        let sol_ms = |bytes: f64| bytes / 7.7e12 * 1000.0 * 2.0;
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Hybrid,
            DatabaseMode::Empirical,
            DatabaseMode::Sol,
            DatabaseMode::SolFull,
        ] {
            let db = PerfDatabase::load(root.path(), "testsys", "test", "1.0")
                .expect("load")
                .with_mode(mode, TransferPolicy::ALL);
            let ctx = context.query(&db, 2, 512).unwrap();
            let dec = decode.query(&db, 2, 1024).unwrap();
            let miss = missing.query(&db, 2, 512).unwrap();
            assert_eq!(miss.source, Source::Sol, "{mode:?}");
            if matches!(mode, DatabaseMode::Silicon | DatabaseMode::Hybrid) {
                assert_eq!(
                    (ctx.source, ctx.latency_ms),
                    (Source::Silicon, 1.0),
                    "{mode:?}"
                );
                assert_eq!(
                    (dec.source, dec.latency_ms),
                    (Source::Silicon, 0.5),
                    "{mode:?}"
                );
            } else {
                assert_eq!(
                    (ctx.source, dec.source),
                    (Source::Sol, Source::Sol),
                    "{mode:?}"
                );
                let (ctx_sol, dec_sol) = (sol_ms(12_582_912.0), sol_ms(530_432.0));
                assert!(
                    (ctx.latency_ms - ctx_sol).abs() <= 1e-12 * ctx_sol,
                    "{mode:?}"
                );
                assert!(
                    (dec.latency_ms - dec_sol).abs() <= 1e-12 * dec_sol,
                    "{mode:?}"
                );
            }
        }
    }

    /// KDA follows the database-mode semantics of the other table-backed
    /// operators: SILICON and HYBRID read measured rows and fall back to the
    /// analytic SOL on a miss; SOL, the retired SOL_FULL alias and EMPIRICAL
    /// never read them. KDA has no util-space empirical layer, so EMPIRICAL
    /// answers with the analytic SOL.
    ///
    /// Synthetic fixture (the `kda_op` shape, scale_factor 1.0): one context
    /// row at `[batch=2][seq=64]`, one decode row at `[batch=2]` and one
    /// verify row at `[batch=2][draft=4]`; every query hits exactly, so a row
    /// read returns the stored value. Hand-derived SOL with proj = 2048 and
    /// the fp32 state = 16*128*128*4 = 1_048_576 bytes:
    /// - context qkv3 conv, x = 2*64 = 128: read 3*(128*2048*5*2) =
    ///   7_864_320, write 3*(128*2048*2) = 1_572_864, total 9_437_184;
    /// - decode packed recurrence, x = b = 2: read 2*(3*2048+2048)*2 +
    ///   1_048_576*2 = 2_129_920, write 2*2048*2 + 1_048_576*2 = 2_105_344,
    ///   total 4_235_264;
    /// - verify recurrence at (b=2, s=4), x = 8: read 8*4*2048*2 +
    ///   1_048_576*2 = 2_228_224, write 8*2048*2 + 1_048_576*8 = 8_421_376,
    ///   total 10_649_600;
    /// each over the fixture's 7.7e12 B/s memory bandwidth.
    #[test]
    fn kda_reads_measured_rows_only_in_silicon_and_hybrid() {
        use crate::common::enums::TransferPolicy;
        use crate::perf_database::energy_test_fixtures::{
            Col, write_energy_systems_root, write_parquet,
        };
        let root = tempfile::tempdir().expect("tmpdir");
        write_energy_systems_root(root.path());
        let data = root.path().join("data/test/1.0");
        std::fs::create_dir_all(&data).expect("mkdir data");
        write_parquet(
            &data.join("kda_perf.parquet"),
            &[
                Col::Str(
                    "kernel_source",
                    vec![
                        "causal_conv1d_fn_qkv3",
                        "fused_recurrent_kda_packed_decode",
                        "fused_sigmoid_gating_delta_rule_update",
                    ],
                ),
                Col::Str("phase", vec!["context", "generation", "verify"]),
                Col::I64("batch_size", vec![2, 2, 2]),
                Col::I64("seq_len", vec![64, 1, 4]),
                Col::I64("d_model", vec![4096, 4096, 4096]),
                Col::I64("d_conv", vec![4, 4, 4]),
                Col::I64("num_k_heads", vec![16, 16, 16]),
                Col::I64("head_k_dim", vec![128, 128, 128]),
                Col::I64("num_v_heads", vec![16, 16, 16]),
                Col::I64("head_v_dim", vec![128, 128, 128]),
                Col::F64("latency", vec![0.5, 0.25, 0.125]),
            ],
        );
        let context = kda_op("causal_conv1d_fn_qkv3", "context", 0);
        let decode = kda_op("fused_recurrent_kda_packed_decode", "generation", 0);
        let verify = kda_op("fused_sigmoid_gating_delta_rule_update", "verify", 4);
        let missing = kda_op("chunk_kda", "context", 0);
        let sol_ms = |bytes: f64| bytes / 7.7e12 * 1000.0;
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Hybrid,
            DatabaseMode::Empirical,
            DatabaseMode::Sol,
            DatabaseMode::SolFull,
        ] {
            let db = PerfDatabase::load(root.path(), "testsys", "test", "1.0")
                .expect("load")
                .with_mode(mode, TransferPolicy::ALL);
            let ctx = context.query(&db, 2, 64).unwrap();
            // Generation drops the runtime seq.
            let dec = decode.query(&db, 2, 4096).unwrap();
            // Verify: effective_coords(8, 1) with draft 4 -> (2, 4).
            let ver = verify.query(&db, 8, 1).unwrap();
            let miss = missing.query(&db, 2, 64).unwrap();
            assert_eq!(miss.source, Source::Sol, "{mode:?}");
            if matches!(mode, DatabaseMode::Silicon | DatabaseMode::Hybrid) {
                assert_eq!(
                    (ctx.source, ctx.latency_ms),
                    (Source::Silicon, 0.5),
                    "{mode:?}"
                );
                assert_eq!(
                    (dec.source, dec.latency_ms),
                    (Source::Silicon, 0.25),
                    "{mode:?}"
                );
                assert_eq!(
                    (ver.source, ver.latency_ms),
                    (Source::Silicon, 0.125),
                    "{mode:?}"
                );
            } else {
                assert_eq!(
                    (ctx.source, dec.source, ver.source),
                    (Source::Sol, Source::Sol, Source::Sol),
                    "{mode:?}"
                );
                for (got, bytes) in [
                    (ctx.latency_ms, 9_437_184.0),
                    (dec.latency_ms, 4_235_264.0),
                    (ver.latency_ms, 10_649_600.0),
                ] {
                    let want = sol_ms(bytes);
                    assert!((got - want).abs() <= 1e-12 * want, "{mode:?}");
                }
            }
        }
    }

    /// The fused verify reroute exists to pick a measured row: when only
    /// `fused_kda_decode_mtp_dspark` verify rows exist, SILICON folds the
    /// conv op to zero and routes the recurrence onto the fused row. The
    /// analytic modes neither probe the table nor return that zero: each op
    /// prices its own kernel's byte model (the fused byte model equals the
    /// sum of the two, so the per-layer SOL total is unchanged). The
    /// recurrence bytes at (b=2, s=4) are the 10_649_600 derived above.
    #[test]
    fn kda_analytic_modes_skip_the_fused_verify_reroute() {
        use crate::common::enums::TransferPolicy;
        use crate::perf_database::energy_test_fixtures::{
            Col, write_energy_systems_root, write_parquet,
        };
        let root = tempfile::tempdir().expect("tmpdir");
        write_energy_systems_root(root.path());
        let data = root.path().join("data/test/1.0");
        std::fs::create_dir_all(&data).expect("mkdir data");
        write_parquet(
            &data.join("kda_perf.parquet"),
            &[
                Col::Str("kernel_source", vec!["fused_kda_decode_mtp_dspark"]),
                Col::Str("phase", vec!["verify"]),
                Col::I64("batch_size", vec![2]),
                Col::I64("seq_len", vec![4]),
                Col::I64("d_model", vec![4096]),
                Col::I64("d_conv", vec![4]),
                Col::I64("num_k_heads", vec![16]),
                Col::I64("head_k_dim", vec![128]),
                Col::I64("num_v_heads", vec![16]),
                Col::I64("head_v_dim", vec![128]),
                Col::F64("latency", vec![0.3]),
            ],
        );
        let conv = kda_op("causal_conv1d_update", "verify", 4);
        let rec = kda_op("fused_sigmoid_gating_delta_rule_update", "verify", 4);
        let sol_ms = |bytes: f64| bytes / 7.7e12 * 1000.0;

        for mode in [DatabaseMode::Silicon, DatabaseMode::Hybrid] {
            let db = PerfDatabase::load(root.path(), "testsys", "test", "1.0")
                .expect("load")
                .with_mode(mode, TransferPolicy::ALL);
            let conv_si = conv.query(&db, 8, 1).unwrap();
            let rec_si = rec.query(&db, 8, 1).unwrap();
            assert_eq!(
                (conv_si.source, conv_si.latency_ms),
                (Source::Silicon, 0.0),
                "{mode:?}"
            );
            assert_eq!(
                (rec_si.source, rec_si.latency_ms),
                (Source::Silicon, 0.3),
                "{mode:?}"
            );
        }

        // Conv update byte model at (b=2, s=4), x = 8, conv channels
        // 3*proj = 6144: read 8*6144*(4+1)*2 = 491_520, write 8*6144*2 =
        // 98_304, total 589_824.
        let conv_want = sol_ms(589_824.0);
        let rec_want = sol_ms(10_649_600.0);
        for mode in [
            DatabaseMode::Sol,
            DatabaseMode::SolFull,
            DatabaseMode::Empirical,
        ] {
            let db = PerfDatabase::load(root.path(), "testsys", "test", "1.0")
                .expect("load")
                .with_mode(mode, TransferPolicy::ALL);
            let conv_sol = conv.query(&db, 8, 1).unwrap();
            let rec_sol = rec.query(&db, 8, 1).unwrap();
            assert_eq!(conv_sol.source, Source::Sol, "{mode:?}");
            assert!(
                (conv_sol.latency_ms - conv_want).abs() <= 1e-12 * conv_want,
                "{mode:?}"
            );
            assert_eq!(rec_sol.source, Source::Sol, "{mode:?}");
            assert!(
                (rec_sol.latency_ms - rec_want).abs() <= 1e-12 * rec_want,
                "{mode:?}"
            );
        }
    }

    /// Generation twin of the verify test: when only `kda_fused_decode`
    /// generation rows exist for the model key, SILICON folds the conv
    /// update to zero and routes the packed recurrence onto the fused row.
    /// The analytic modes price each op's own kernel instead: the decode
    /// packed recurrence at x = b = 2 is the 4_235_264 bytes derived above;
    /// the conv update at x = b = 2 with conv channels 3*proj = 6144 reads
    /// 2*6144*(4+1)*2 = 122_880 and writes 2*6144*2 = 24_576, total 147_456.
    #[test]
    fn kda_analytic_modes_skip_the_fused_decode_reroute() {
        use crate::common::enums::TransferPolicy;
        use crate::perf_database::energy_test_fixtures::{
            Col, write_energy_systems_root, write_parquet,
        };
        let root = tempfile::tempdir().expect("tmpdir");
        write_energy_systems_root(root.path());
        let data = root.path().join("data/test/1.0");
        std::fs::create_dir_all(&data).expect("mkdir data");
        write_parquet(
            &data.join("kda_perf.parquet"),
            &[
                Col::Str("kernel_source", vec!["kda_fused_decode"]),
                Col::Str("phase", vec!["generation"]),
                Col::I64("batch_size", vec![2]),
                Col::I64("seq_len", vec![1]),
                Col::I64("d_model", vec![4096]),
                Col::I64("d_conv", vec![4]),
                Col::I64("num_k_heads", vec![16]),
                Col::I64("head_k_dim", vec![128]),
                Col::I64("num_v_heads", vec![16]),
                Col::I64("head_v_dim", vec![128]),
                Col::F64("latency", vec![0.3]),
            ],
        );
        let conv = kda_op("causal_conv1d_update", "generation", 0);
        let rec = kda_op("fused_recurrent_kda_packed_decode", "generation", 0);
        let sol_ms = |bytes: f64| bytes / 7.7e12 * 1000.0;

        for mode in [DatabaseMode::Silicon, DatabaseMode::Hybrid] {
            let db = PerfDatabase::load(root.path(), "testsys", "test", "1.0")
                .expect("load")
                .with_mode(mode, TransferPolicy::ALL);
            let conv_si = conv.query(&db, 2, 4096).unwrap();
            let rec_si = rec.query(&db, 2, 4096).unwrap();
            assert_eq!(
                (conv_si.source, conv_si.latency_ms),
                (Source::Silicon, 0.0),
                "{mode:?}"
            );
            assert_eq!(
                (rec_si.source, rec_si.latency_ms),
                (Source::Silicon, 0.3),
                "{mode:?}"
            );
        }

        let conv_want = sol_ms(147_456.0);
        let rec_want = sol_ms(4_235_264.0);
        for mode in [
            DatabaseMode::Sol,
            DatabaseMode::SolFull,
            DatabaseMode::Empirical,
        ] {
            let db = PerfDatabase::load(root.path(), "testsys", "test", "1.0")
                .expect("load")
                .with_mode(mode, TransferPolicy::ALL);
            let conv_sol = conv.query(&db, 2, 4096).unwrap();
            let rec_sol = rec.query(&db, 2, 4096).unwrap();
            assert_eq!(conv_sol.source, Source::Sol, "{mode:?}");
            assert!(
                (conv_sol.latency_ms - conv_want).abs() <= 1e-12 * conv_want,
                "{mode:?}"
            );
            assert_eq!(rec_sol.source, Source::Sol, "{mode:?}");
            assert!(
                (rec_sol.latency_ms - rec_want).abs() <= 1e-12 * rec_want,
                "{mode:?}"
            );
        }
    }

    /// A GDN op of the Qwen3.8-Flash-Next TP-`tp` shard (d_model 2560, 16 key
    /// and 48 value heads of 128 over `tp`, d_conv 4) with a BF16 state.
    fn qwen38_gdn(kernel_source: &str, phase: &str, tp: u32) -> GdnOp {
        GdnOp {
            name: format!("{phase}_gdn"),
            scale_factor: 2.0,
            kernel_source: kernel_source.into(),
            phase: phase.into(),
            d_model: 2560,
            d_conv: 4,
            num_k_heads: 16 / tp,
            head_k_dim: 128,
            num_v_heads: 48 / tp,
            head_v_dim: 128,
            mamba_ssm_dtype: "bfloat16".into(),
            linear_attention_backend: None,
            draft_tokens: if phase == "verify" { 4 } else { 0 },
            linear_attention_verify_backend: None,
            linear_attention_replayssm_spec: false,
            linear_attention_prefill_backend: None,
        }
    }

    /// SGLang MTP target-verify GDN ops (`nextn` 3, width 4) on an SM100
    /// fixture whose BF16 state defaults the decode, and so the verify, lane to
    /// FlashInfer. The engine hands them the generation batch `8 * 4 = 32`.
    ///
    /// Fixture (TP2 shard, scale_factor 2): verify rows at 8 requests x 4
    /// tokens, `flashinfer_gated_delta_rule_mtp` 8 us and
    /// `fused_qkv_split_gdn_prefill` 1.5 us (packed width 2*1024 + 3072 = 5120
    /// <= 8192), `fused_qkvzba_split_reshape_cat_contiguous` 3 us and
    /// `causal_conv1d_update` 4 us; decode rows at batch 32 for the FlashInfer
    /// recurrence (20 us) and SGLang's fused decode convolution (10 us).
    ///
    /// SOL: x = 32 tokens, C = 2K + V = 5120, V = 3072, 24 value heads, BF16
    /// state 24 * 128 * 128 * 2 = 786_432 B per request:
    /// - recurrence: mtp read 32*5120*2 + 8*786_432 = 6_619_136, write
    ///   32*3072*2 + 32*786_432 = 25_362_432; q/k/v split 2 * 32*5120*2 =
    ///   655_360; total 32_636_928 B;
    /// - ReplaySSM: read 6_619_136, write 32*3072*2 + 32*(6144 + 2048)*2 +
    ///   32*24*4 = 723_968; total 7_343_104 B;
    /// - convolution: conv 32*5120*5*2 + 32*5120*2 = 1_966_080, split
    ///   4 * 32*(5120 + 3072 + 48) = 1_054_720; total 3_020_800 B;
    ///
    /// each over the fixture's 7.7e12 B/s, times scale_factor 2.
    #[test]
    fn gdn_verify_ops_sum_lane_rows_and_fall_back_to_decode_rows() {
        use crate::common::enums::TransferPolicy;
        use crate::perf_database::energy_test_fixtures::{
            Col, write_energy_systems_root, write_parquet,
        };
        let root = tempfile::tempdir().expect("tmpdir");
        write_energy_systems_root(root.path());
        let data = root.path().join("data/sglang/0.5.23");
        std::fs::create_dir_all(&data).expect("mkdir data");
        write_parquet(
            &data.join("gdn_perf.parquet"),
            &[
                Col::Str(
                    "kernel_source",
                    vec![
                        "flashinfer_gated_delta_rule_mtp",
                        "fused_qkv_split_gdn_prefill",
                        "fused_qkvzba_split_reshape_cat_contiguous",
                        "causal_conv1d_update",
                        "flashinfer_gated_delta_rule_decode",
                        "fused_qkvzba_causal_conv1d_update_contiguous",
                    ],
                ),
                Col::Str(
                    "phase",
                    vec![
                        "verify",
                        "verify",
                        "verify",
                        "verify",
                        "generation",
                        "generation",
                    ],
                ),
                Col::I64("batch_size", vec![8, 8, 8, 8, 32, 32]),
                Col::I64("seq_len", vec![4, 4, 4, 4, 1, 1]),
                Col::I64("d_model", vec![2560; 6]),
                Col::I64("d_conv", vec![4; 6]),
                Col::I64("num_k_heads", vec![8; 6]),
                Col::I64("head_k_dim", vec![128; 6]),
                Col::I64("num_v_heads", vec![24; 6]),
                Col::I64("head_v_dim", vec![128; 6]),
                Col::F64("latency", vec![0.008, 0.0015, 0.003, 0.004, 0.02, 0.01]),
                Col::Str("mamba_ssm_dtype", vec!["bfloat16"; 6]),
            ],
        );
        let recurrence = qwen38_gdn("fused_sigmoid_gating_delta_rule_update", "verify", 2);
        let conv = qwen38_gdn("causal_conv1d_update", "verify", 2);
        let replay = |op: &GdnOp| GdnOp {
            linear_attention_replayssm_spec: true,
            ..op.clone()
        };
        let fp32 = |op: &GdnOp| GdnOp {
            mamba_ssm_dtype: "float32".into(),
            ..op.clone()
        };
        let decode = |op: &GdnOp| GdnOp {
            phase: "generation".into(),
            draft_tokens: 0,
            ..op.clone()
        };
        let sol_ms = |bytes: f64| bytes / 7.7e12 * 1000.0 * 2.0;
        let close = |got: f64, want: f64| (got - want).abs() <= 1e-12 * want.abs().max(1e-12);
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Hybrid,
            DatabaseMode::Empirical,
            DatabaseMode::Sol,
            DatabaseMode::SolFull,
        ] {
            let db = PerfDatabase::load(root.path(), "testsys", "sglang", "0.5.23")
                .expect("load")
                .with_mode(mode, TransferPolicy::ALL);
            // 8 requests x 4 tokens; the KV position does not enter verify.
            let query = |op: &GdnOp| op.query(&db, 32, 4097).unwrap();
            let (rec, cv) = (query(&recurrence), query(&conv));
            if matches!(mode, DatabaseMode::Silicon | DatabaseMode::Hybrid) {
                assert_eq!(rec.source, Source::Silicon, "{mode:?}");
                assert!(close(rec.latency_ms, 2.0 * (0.008 + 0.0015)), "{mode:?}");
                assert_eq!(cv.source, Source::Silicon, "{mode:?}");
                assert!(close(cv.latency_ms, 2.0 * (0.004 + 0.003)), "{mode:?}");
                // No ReplaySSM rows for the recurrence and no float32 split
                // rows for the convolution: each op prices exactly its decode
                // pricing at the scaled batch (FlashInfer decode 20 us, the
                // dtype-independent fused decode convolution 10 us), reported
                // estimated.
                for op in [replay(&recurrence), fp32(&conv)] {
                    let fallback = query(&op);
                    let generation = query(&decode(&op));
                    assert_eq!(generation.source, Source::Silicon, "{mode:?}");
                    assert_eq!(fallback.source, Source::Estimated, "{mode:?}");
                    assert_eq!(fallback.latency_ms, generation.latency_ms, "{mode:?}");
                }
                assert_eq!(query(&decode(&recurrence)).latency_ms, 2.0 * 0.02);
                assert_eq!(query(&decode(&fp32(&conv))).latency_ms, 2.0 * 0.01);
            } else {
                assert_eq!((rec.source, cv.source), (Source::Sol, Source::Sol));
                assert!(close(rec.latency_ms, sol_ms(32_636_928.0)), "{mode:?}");
                assert!(close(cv.latency_ms, sol_ms(3_020_800.0)), "{mode:?}");
                let replay_sol = query(&replay(&recurrence));
                assert_eq!(replay_sol.source, Source::Sol);
                assert!(
                    close(replay_sol.latency_ms, sol_ms(7_343_104.0)),
                    "{mode:?}"
                );
            }
            // A decode op prices the same whatever verify fields it carries.
            for op in [&recurrence, &conv] {
                let plain = decode(op);
                let flagged = GdnOp {
                    draft_tokens: 4,
                    linear_attention_verify_backend: Some("triton".into()),
                    linear_attention_replayssm_spec: true,
                    ..plain.clone()
                };
                assert_eq!(query(&plain), query(&flagged), "{mode:?}");
            }
            // A verify op without a width is a configuration error.
            let widthless = GdnOp {
                draft_tokens: 0,
                ..recurrence.clone()
            };
            assert!(matches!(
                widthless.query(&db, 32, 4097),
                Err(AicError::InvalidEngineConfig(_))
            ));
        }
    }

    /// The pinned SGLang 0.5.23 verify rows (ai-dynamo/aisim-data
    /// a395fc63d0aeec25a6608bbb5ade98af1b0d1dc9, `gdn_perf.parquet`) price the
    /// Qwen3.8-Flash-Next serving lanes at 8 requests x 4 tokens. Expected
    /// values are the rows themselves (ms), read from the parquet: the
    /// recurrence op sums its lane's recurrence and, on FlashInfer up to a
    /// packed width of 8192 (TP >= 2), `fused_qkv_split_gdn_prefill`; the
    /// convolution op sums `fused_qkvzba_split_reshape_cat_contiguous` and the
    /// `causal_conv1d_update` row of the op's own state dtype (each cell holds
    /// one per dtype).
    #[test]
    fn gdn_verify_reads_the_pinned_qwen38_rows_of_each_serving_config() {
        // (system, TP, state, decode lane, verify lane, ReplaySSM,
        //  recurrence rows, convolution rows)
        type Case = (
            &'static str,
            u32,
            &'static str,
            Option<&'static str>,
            Option<&'static str>,
            bool,
            &'static [f64],
            &'static [f64],
        );
        let cases: [Case; 8] = [
            (
                "b200_sxm",
                1,
                "bfloat16",
                Some("flashinfer"),
                None,
                false,
                &[0.014075520038604735],
                &[0.005379199981689453, 0.0031555199623107912],
            ),
            (
                "b200_sxm",
                2,
                "bfloat16",
                Some("flashinfer"),
                None,
                false,
                &[0.008446400165557862, 0.0014764800667762755],
                &[0.003835200071334839, 0.0033046400547027586],
            ),
            (
                "b300_sxm",
                1,
                "bfloat16",
                None,
                Some("triton"),
                true,
                &[0.007605119943618774],
                &[0.005205439925193787, 0.0031088000535964963],
            ),
            (
                "b300_sxm",
                4,
                "bfloat16",
                None,
                Some("triton"),
                true,
                &[0.005752320289611816],
                &[0.0029900801181793214, 0.002916159927845001],
            ),
            (
                "gb300",
                1,
                "bfloat16",
                None,
                Some("triton"),
                true,
                &[0.007450559735298156],
                &[0.004779199957847595, 0.0034720000624656674],
            ),
            (
                "gb300",
                4,
                "bfloat16",
                None,
                Some("triton"),
                true,
                &[0.005620480179786682],
                &[0.0030563199520111085, 0.002980799973011017],
            ),
            (
                "h200_sxm",
                2,
                "float32",
                None,
                None,
                true,
                &[0.010757440328598022],
                &[0.00413919985294342, 0.002919999957084656],
            ),
            (
                "h200_sxm",
                4,
                "float32",
                Some("flashinfer"),
                None,
                false,
                &[0.010542080402374268, 0.0011657600104808808],
                &[0.002798720002174377, 0.003032639920711517],
            ),
        ];
        let systems_root = crate::test_systems::path("");
        for (system, tp, dtype, decode, verify, replayssm, recurrence, conv) in cases {
            let db = PerfDatabase::load(&systems_root, system, "sglang", "0.5.23")
                .expect("pinned SGLang 0.5.23 data must load");
            for (kernel, rows) in [
                ("fused_sigmoid_gating_delta_rule_update", recurrence),
                ("causal_conv1d_update", conv),
            ] {
                let op = GdnOp {
                    scale_factor: 1.0,
                    mamba_ssm_dtype: dtype.into(),
                    linear_attention_backend: decode.map(str::to_owned),
                    linear_attention_verify_backend: verify.map(str::to_owned),
                    linear_attention_replayssm_spec: replayssm,
                    ..qwen38_gdn(kernel, "verify", tp)
                };
                let got = op.query(&db, 32, 4097).unwrap();
                let want: f64 = rows.iter().sum();
                assert_eq!(got.source, Source::Silicon, "{system} TP{tp} {kernel}");
                assert!(
                    (got.latency_ms - want).abs() <= 1e-12 * want,
                    "{system} TP{tp} {kernel}: {} vs {want}",
                    got.latency_ms
                );
            }
        }
        // B200 BF16 with a Triton decode and an explicit FlashInfer verify:
        // SGLang builds no FlashInfer kernel without a FlashInfer decode or
        // prefill lane (the unset prefill is Triton at B200's default chunk), so
        // verify runs Triton, which has no BF16 rows on SM10x: the op keeps its
        // decode pricing. A FlashInfer prefill lane makes verify FlashInfer.
        let db = PerfDatabase::load(&systems_root, "b200_sxm", "sglang", "0.5.23").unwrap();
        let op = |prefill: Option<&str>| GdnOp {
            scale_factor: 1.0,
            linear_attention_backend: Some("triton".into()),
            linear_attention_verify_backend: Some("flashinfer".into()),
            linear_attention_prefill_backend: prefill.map(str::to_owned),
            ..qwen38_gdn("fused_sigmoid_gating_delta_rule_update", "verify", 1)
        };
        let decode = GdnOp {
            phase: "generation".into(),
            draft_tokens: 0,
            ..op(None)
        }
        .query(&db, 32, 4097)
        .unwrap();
        for prefill in [None, Some("triton")] {
            let fallback = op(prefill).query(&db, 32, 4097).unwrap();
            assert_eq!(fallback.latency_ms, decode.latency_ms, "{prefill:?}");
            assert_ne!(fallback.source, Source::Silicon, "{prefill:?}");
        }
        let flashinfer = op(Some("flashinfer")).query(&db, 32, 4097).unwrap();
        assert_eq!(
            (flashinfer.source, flashinfer.latency_ms),
            (Source::Silicon, 0.014075520038604735)
        );
    }

    /// Independent oracle for the verify byte model: the buffers SGLang
    /// v0.5.23's verify recurrence touches for the Qwen3.8-Flash-Next TP1
    /// shard (16 key and 48 value heads of 128) with a BF16 state at 8
    /// requests x 4 tokens, as `collect_gdn.run_gdn_verify_benchmark` hands
    /// them to `target_verify` (`fused_sigmoid_gating_delta_rule_update` with
    /// `disable_state_update=True`, or FlashInfer's `gated_delta_rule_mtp` on
    /// the same buffers). Reads: q and k `[32, 16, 128]` BF16, 131_072 B each;
    /// v `[32, 48, 128]` BF16, 393_216 B; the 8 requests' committed states
    /// `[48, 128, 128]` BF16, 8 * 1_572_864 = 12_582_912 B. Writes: the output
    /// `[32, 48, 128]` BF16, 393_216 B; `intermediate_states_buffer`
    /// `[8, 4, 48, 128, 128]` BF16, 50_331_648 B. Total 63_963_136 B. The
    /// gates a and b (`[32, 48]` BF16, 3_072 B each) and the per-head A_log
    /// and dt_bias are left out, under 0.01 % of the total.
    #[test]
    fn gdn_verify_recurrence_bytes_match_the_kernel_buffers() {
        let reads = 131_072.0 + 131_072.0 + 393_216.0 + 12_582_912.0;
        let writes = 393_216.0 + 50_331_648.0;
        assert_eq!(reads + writes, 63_963_136.0);
        let op = qwen38_gdn("fused_sigmoid_gating_delta_rule_update", "verify", 1);
        for label in [
            "fused_sigmoid_gating_delta_rule_update",
            "flashinfer_gated_delta_rule_mtp",
        ] {
            assert_eq!(
                op.verify_sol_bytes(label, 8.0, 4.0),
                reads + writes,
                "{label}"
            );
        }
    }
}
