// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! State-space layer perf tables: Mamba2, Gated Delta Network (GDN) and
//! Kimi Delta Attention (KDA).
//!
//! Used by hybrid models such as Nemotron-H, Qwen3.5 and Kimi-K3. The files
//! share a similar shape: a `phase` discriminator (`context` /
//! `generation`, plus `verify` for GDN and KDA), a model-name key, and several
//! layer-specific dimension columns.
//!
//! Resolution mirrors Python v2 (`operations/mamba.py` + the perf_interp
//! engine): after shape-key selection, context queries are a 2-axis Grid
//! RAW engine query over `[batch][seq_len]`, generation queries a 1-axis
//! Grid RAW query over `[batch]` (generation rows are collected at a single
//! seq, and the query's seq only feeds SOL — where generation formulas
//! ignore it). The operator layer owns the SOL closure and the SOL
//! degradation contract: any `PerfDatabase` error here makes the op fall
//! back to its analytic `sol_latency_ms` (`source="sol"`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::OnceLock;

use pep440_rs::Version;

use super::perf_interp::{LeafValue, Node, OpInterpConfig, PreparedGrid};
use super::{SourceResolver, kernel_source_ok};
use crate::common::error::AicError;
use crate::config::{PerfDbSources, PerfSource};
use crate::perf_database::parquet_loader::PerfReader;

pub struct StateSpaceTable {
    data_root: PathBuf,
    /// Ordered, priority-sorted sources for each state-space perf file
    /// (shared-layer aware; see [`PerfSource`]). Single-primary, no-filter by
    /// default (`StateSpaceTable::new`).
    mamba2_sources: Vec<PerfSource>,
    gdn_sources: Vec<PerfSource>,
    kda_sources: Vec<PerfSource>,
    gdp_sources: Vec<PerfSource>,
    /// Which backend-specific physical GDN kernel labels this
    /// (backend, version) persists in place of the logical modeling names
    /// (see [`GdnAliasProfile`]).
    gdn_alias_profile: GdnAliasProfile,
    /// The SGLang GDN kernel-lane facts of this system, `None` for every
    /// other backend (see [`StateSpaceTable::gdn_lane`]). Computed once at
    /// construction, same convention as `gdn_alias_profile`.
    sglang_gdn_lanes: Option<SglangGdnLaneFacts>,
    mamba2: OnceLock<Result<Mamba2Grids, AicError>>,
    gdn: OnceLock<Result<GdnGrids, AicError>>,
    kda: OnceLock<Result<KdaGrids, AicError>>,
    gdp: OnceLock<Result<GdpGrids, AicError>>,
}

/// The physical GDN kernel labels a backend persists in place of the
/// logical modeling names, per version. The lookup ranks candidates by the
/// source that contributed them (the requested version's own table first,
/// then the shared-layer donors in resolver order), prefers the backend's own
/// physical rows over a logical lane from the same or a later source (after
/// the shared-layer merge that lane can hold cross-backend donor rows), and
/// fails closed only when one source carries several physical labels for the
/// same shape.
///
/// - `VllmPhysical`: vLLM >= 0.24.0 persists per-system context-scan labels
///   (`chunk_gated_delta_rule_{flashinfer,triton,cutedsl}`) and the packed
///   decode recurrence. 0.22.0-era tables persist the logical label directly
///   and stay outside the gate (their only physical-labelled rows would be
///   donors).
/// - `TrtllmPhysical`: TRT-LLM >= 1.3.0rc29 persists the FlashInfer context
///   scan (`chunk_gated_delta_rule_flashinfer`) and the decode recurrence of
///   whichever kernel the platform runs
///   (`fused_sigmoid_gating_delta_rule_update_{flashinfer,triton}`; L40S and
///   RTX PRO 6000 run the Triton one); rc20 persisted the logical names.
/// - `SglangPhysical`: SGLang >= 0.5.21 persists the fused decode convolution
///   (`fused_qkvzba_causal_conv1d_update_contiguous`) instead of
///   `causal_conv1d_update`, and its default prefill backend can resolve to
///   FlashInfer (see [`SglangGdnLaneFacts`]). SGLang's context scan and decode
///   recurrence are not aliases: the resolved kernel lane names exactly one
///   label ([`sglang_lane_label`]).
///
/// The same TRT-LLM floor also covers Mamba2 (`mamba2_aliases`): rc29
/// persists the token-major context convolution
/// (`causal_conv1d_fn_token_major`) where rc20 persisted `causal_conv1d_fn`,
/// and the decode state update under `selective_state_update_flashinfer` or
/// `selective_state_update_triton` where rc20 held no such rows.
///
/// Versions are compared as PEP 440; an unparseable version gets no profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GdnAliasProfile {
    None,
    VllmPhysical,
    TrtllmPhysical,
    SglangPhysical,
}

impl GdnAliasProfile {
    fn for_backend_version(backend: &str, version: &str) -> Self {
        let at_least = |floor: &str| match (Version::from_str(version), Version::from_str(floor)) {
            (Ok(v), Ok(f)) => v >= f,
            _ => false,
        };
        match backend {
            "vllm" if at_least("0.24.0") => Self::VllmPhysical,
            "trtllm" if at_least("1.3.0rc29") => Self::TrtllmPhysical,
            "sglang" if at_least("0.5.21") => Self::SglangPhysical,
            _ => Self::None,
        }
    }

    /// Physical Mamba2 labels to try for a logical `(kernel_source, phase)` query.
    fn mamba2_aliases(self, kernel_source: &str, phase: &str) -> &'static [&'static str] {
        match (self, kernel_source, phase) {
            (Self::TrtllmPhysical, "causal_conv1d_fn", "context") => {
                &["causal_conv1d_fn_token_major"]
            }
            (Self::TrtllmPhysical, "selective_state_update", "generation") => &[
                "selective_state_update_flashinfer",
                "selective_state_update_triton",
            ],
            _ => &[],
        }
    }

    /// Physical GDN labels to try (in this order) for a logical `(kernel_source, phase)` query.
    fn aliases(self, kernel_source: &str, phase: &str) -> &'static [&'static str] {
        match (self, kernel_source, phase) {
            (Self::VllmPhysical, "chunk_gated_delta_rule", "context") => &[
                "chunk_gated_delta_rule_flashinfer",
                "chunk_gated_delta_rule_triton",
                "chunk_gated_delta_rule_cutedsl",
            ],
            (Self::VllmPhysical, "fused_sigmoid_gating_delta_rule_update", "generation") => {
                &["fused_recurrent_gated_delta_rule_packed_decode"]
            }
            (Self::TrtllmPhysical, "chunk_gated_delta_rule", "context") => {
                &["chunk_gated_delta_rule_flashinfer"]
            }
            (Self::TrtllmPhysical, "fused_sigmoid_gating_delta_rule_update", "generation") => &[
                "fused_sigmoid_gating_delta_rule_update_flashinfer",
                "fused_sigmoid_gating_delta_rule_update_triton",
            ],
            (Self::SglangPhysical, "causal_conv1d_update", "generation") => {
                &["fused_qkvzba_causal_conv1d_update_contiguous"]
            }
            _ => &[],
        }
    }
}

/// The values of the SGLang `--linear-attn-prefill-backend`,
/// `--linear-attn-decode-backend` and `--linear-attn-verify-backend` selectors
/// AISim models (`linear_attention_prefill_backend`,
/// `linear_attention_decode_backend`, `linear_attention_verify_backend`).
/// SGLang's verify selector also accepts the KDA-only `nv_cutedsl`, which no
/// GDN lane uses.
pub const LINEAR_ATTENTION_BACKENDS: [&str; 2] = ["triton", "flashinfer"];

/// One SGLang GDN kernel lane: the backend that runs the context scan or the
/// decode recurrence of a linear-attention layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnLane {
    Triton,
    FlashInfer,
}

impl GdnLane {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Triton => "triton",
            Self::FlashInfer => "flashinfer",
        }
    }

    /// Parse an explicit lane selector. `field` names the rejected setting.
    pub fn parse(field: &str, value: &str) -> Result<Self, AicError> {
        match value {
            "triton" => Ok(Self::Triton),
            "flashinfer" => Ok(Self::FlashInfer),
            other => Err(AicError::InvalidEngineConfig(format!(
                "unsupported {field} {other:?}; expected one of {}",
                LINEAR_ATTENTION_BACKENDS.join(", ")
            ))),
        }
    }
}

/// The SGLang lane that runs the recurrence of a GDN layer's MTP
/// target-verify forward (see [`StateSpaceTable::gdn_verify_kernels`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnVerifyLane {
    /// `TritonGDNKernel.target_verify`.
    Triton,
    /// `FlashInferGDNKernel.target_verify` (`gated_delta_rule_mtp`).
    FlashInfer,
    /// `--enable-linear-replayssm-spec`: `gdn_replayssm_spec_decode`.
    ReplaySsm,
}

impl GdnVerifyLane {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Triton => "triton",
            Self::FlashInfer => "flashinfer",
            Self::ReplaySsm => "replayssm",
        }
    }
}

/// The `gdn_perf.parquet` verify-phase rows one GDN verify operation sums, as
/// the SGLang v0.5.23 collector times them per layer
/// (`collect_gdn.run_gdn_verify_benchmark`): the kernel the operation stands
/// for and the split serving runs next to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnVerifyKernels {
    pub lane: GdnVerifyLane,
    pub kernel: &'static str,
    pub split: Option<&'static str>,
}

impl GdnVerifyKernels {
    pub fn labels(self) -> impl Iterator<Item = &'static str> {
        std::iter::once(self.kernel).chain(self.split)
    }
}

/// SGLang's `MAX_FUSED_QKV_SPLIT_DIM` (srt/layers/attention/linear/
/// gdn_backend.py at v0.5.23, read by the verify collector): the FlashInfer
/// verify lane copies q/k/v out of the convolution output with
/// `fused_qkv_split_gdn_prefill` only up to this packed width.
const MAX_FUSED_QKV_SPLIT_DIM: u32 = 8192;

/// Validate an optional explicit lane selector of an engine-wide setting:
/// one of [`LINEAR_ATTENTION_BACKENDS`], and only on SGLang.
pub fn validate_linear_attention_backend(
    field: &str,
    value: Option<&str>,
    sglang: bool,
) -> Result<(), AicError> {
    let Some(value) = value else {
        return Ok(());
    };
    GdnLane::parse(field, value)?;
    if !sglang {
        return Err(AicError::InvalidEngineConfig(format!(
            "{field} requires backend=sglang"
        )));
    }
    Ok(())
}

/// Validate the engine-wide SGLang `--enable-linear-replayssm-spec` switch
/// (`linear_attention_replayssm_spec`): only SGLang has it.
///
/// SGLang v0.5.23 `handle_linear_attn_backend`
/// (srt/arg_groups/attention_hook.py:450-525) also refuses it with an EAGLE
/// tree draft (`--speculative-eagle-topk` > 1), with a decode backend other
/// than Triton or FlashInfer, with `--enable-linear-replayssm` and on a PD
/// prefill server, and defaults an unset `--mamba-ssm-dtype` to float32.
/// AISim's MTP is a linear chain, its decode lanes are Triton or
/// FlashInfer, and it does not model `--enable-linear-replayssm`. The field is
/// engine-wide, so a disaggregated prefill worker carries it although its
/// server never verifies; the deployment generator renders the flag on the
/// workers that run verify only. As for every GDN lane, AISim reads the
/// model's resolved `mamba_ssm_dtype`, assuming the deployment's
/// `--mamba-ssm-dtype` matches it.
pub fn validate_linear_attention_replayssm_spec(
    enabled: bool,
    sglang: bool,
) -> Result<(), AicError> {
    if enabled && !sglang {
        return Err(AicError::InvalidEngineConfig(
            "linear_attention_replayssm_spec requires backend=sglang".into(),
        ));
    }
    Ok(())
}

/// The system facts SGLang's GDN lane defaults read.
#[derive(Clone, Copy, Debug)]
struct SglangGdnLaneFacts {
    /// CUDA compute-capability major (`gpu.sm_version / 10`); `None` when the
    /// system spec declares no SM version.
    sm_major: Option<u32>,
    /// SGLang's default `chunked_prefill_size` for this GPU's memory, `None`
    /// when the system spec declares no `gpu.mem_capacity`.
    default_chunked_prefill_size: Option<u32>,
    /// SGLang >= 0.5.21 (the `SglangPhysical` profile) can default the GDN
    /// prefill to FlashInfer; earlier releases always run the Triton scan.
    flashinfer_prefill_default: bool,
}

impl SglangGdnLaneFacts {
    /// SGLang's prefill default (see [`StateSpaceTable::gdn_lane`]).
    fn default_prefill_lane(
        self,
        mamba_ssm_dtype: &str,
        head_k_dim: u32,
        head_v_dim: u32,
    ) -> Result<GdnLane, AicError> {
        // The chunk bound: SM9's 32768 tokens admits every default SGLang
        // derives (2048-16384, or 4096 without a memory reading), so only SM10
        // depends on the GPU memory.
        let (state_dtype, max_chunk) = match self.sm_major {
            Some(9) => ("float32", None),
            // SGLang also requires CUDA >= 13 here; AISim assumes it.
            Some(10) => ("bfloat16", Some(8192)),
            _ => return Ok(GdnLane::Triton),
        };
        if !self.flashinfer_prefill_default
            || head_k_dim != 128
            || head_v_dim != 128
            || mamba_ssm_dtype != state_dtype
        {
            return Ok(GdnLane::Triton);
        }
        let Some(max_chunk) = max_chunk else {
            return Ok(GdnLane::FlashInfer);
        };
        let chunk = self.default_chunked_prefill_size.ok_or_else(|| {
            AicError::InvalidEngineConfig(
                "SGLang's default SM10 GDN prefill backend depends on the default chunked \
                 prefill size, which needs gpu.mem_capacity in the system spec; set \
                 linear_attention_prefill_backend explicitly"
                    .into(),
            )
        })?;
        Ok(if chunk <= max_chunk {
            GdnLane::FlashInfer
        } else {
            GdnLane::Triton
        })
    }
}

/// The `chunked_prefill_size` an SGLang server launched without that flag
/// derives from device memory: `_handle_gpu_memory_settings`
/// (srt/arg_groups/memory_hook.py:89-180 at v0.5.23) compares the MiB
/// `get_device_memory_capacity` reports against 20, 60 and 160 GiB. AISim
/// does not know a deployment's chunk size, so the prefill lane default
/// assumes this one. SGLang divides the chunk by the attention-DP size
/// (parallel_hook.py:326-336); this default does not, so a DP > 1 SM10x
/// deployment that serves the FlashInfer prefill needs the explicit selector.
fn sglang_default_chunked_prefill_size(mem_capacity_bytes: u64) -> u32 {
    let mib = mem_capacity_bytes / (1024 * 1024);
    if mib < 20 * 1024 {
        2048
    } else if mib < 60 * 1024 {
        4096
    } else if mib < 160 * 1024 {
        8192
    } else {
        16384
    }
}

/// The exact SGLang label a lane-dependent GDN kernel reads on `lane`; `None`
/// for the lane-independent convolutions and for physical labels queried
/// directly. The logical labels are the Triton lane's.
fn sglang_lane_label(kernel_source: &str, phase: &str, lane: GdnLane) -> Option<&'static str> {
    match (kernel_source, phase, lane) {
        ("chunk_gated_delta_rule", "context", GdnLane::Triton) => Some("chunk_gated_delta_rule"),
        ("chunk_gated_delta_rule", "context", GdnLane::FlashInfer) => {
            Some("flashinfer_chunk_gated_delta_rule")
        }
        ("fused_sigmoid_gating_delta_rule_update", "generation", GdnLane::Triton) => {
            Some("fused_sigmoid_gating_delta_rule_update")
        }
        ("fused_sigmoid_gating_delta_rule_update", "generation", GdnLane::FlashInfer) => {
            Some("flashinfer_gated_delta_rule_decode")
        }
        _ => None,
    }
}

/// Per shape-key engine table. Context keys hold a 2-level `[batch][seq]`
/// node; generation keys hold a 1-level `[batch]` node (Python v2 keys
/// generation leaves by batch only).
struct Mamba2Grids {
    by_keys: BTreeMap<Mamba2Key, PreparedGrid>,
}

struct GdnGrids {
    by_keys: BTreeMap<GdnKey, PreparedGrid>,
    /// Position, in the priority-sorted source list, of the first source that
    /// contributed rows to each key: 0 is the requested version's own table,
    /// higher values are shared-layer donors in resolver order.
    source_rank: BTreeMap<GdnKey, usize>,
}

struct KdaGrids {
    by_keys: BTreeMap<KdaKey, PreparedGrid>,
}

struct GdpGrids {
    by_keys: BTreeMap<GdpKey, PreparedGrid>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GdpKey {
    kernel_source: String,
    phase: String,
    d_model: u32,
    d_conv: u32,
    num_heads: u32,
    num_groups: u32,
    head_v_dim: u32,
    head_k_dim: u32,
    num_householder: u32,
    write_intermediate_state: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Mamba2Key {
    /// Kernel routine name (e.g. `causal_conv1d_fn` /
    /// `causal_conv1d_update`); discriminates between context and
    /// generation kernels that share the rest of the shape.
    kernel_source: String,
    phase: String,
    d_model: u32,
    d_state: u32,
    d_conv: u32,
    nheads: u32,
    head_dim: u32,
    n_groups: u32,
    chunk_size: u32,
    // Note: Python keys by SHAPE tuple, not by `model_name`. The CSV's
    // `model_name` column is metadata identifying which model the row
    // was collected against; the lookup itself is shape-based, so a
    // matching shape is reused across model names. We mirror that.
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GdnKey {
    kernel_source: String,
    /// Recurrent-state precision of the measured rows (`float32`,
    /// `bfloat16`, `float16`), or `not_applicable` for the convolution
    /// kernels, which do not touch recurrent state. See
    /// [`gdn_state_dtype_key`].
    mamba_ssm_dtype: String,
    phase: String,
    d_model: u32,
    d_conv: u32,
    num_k_heads: u32,
    head_k_dim: u32,
    num_v_heads: u32,
    head_v_dim: u32,
    // See `Mamba2Key`: shape is the key, `model_name` is metadata.
}

/// Same structural key as [`GdnKey`] — KDA shares the GDN shape tuple but is
/// a distinct kernel family collected into `kda_perf.parquet`. Its `phase`
/// also spans "verify" (2-axis `[batch][draft_tokens]` leaves).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct KdaKey {
    kernel_source: String,
    phase: String,
    d_model: u32,
    d_conv: u32,
    num_k_heads: u32,
    head_k_dim: u32,
    num_v_heads: u32,
    head_v_dim: u32,
    // See `Mamba2Key`: shape is the key, `model_name` is metadata.
}

impl StateSpaceTable {
    /// Construct an empty table for the given data directory. No I/O. Each
    /// perf file is sourced solely from `data_root/<basename>` with no
    /// `kernel_source` filter (pre-shared-layer behaviour).
    pub fn new(data_root: PathBuf, backend: &str, version: &str) -> Self {
        Self::with_sources(
            data_root,
            backend,
            version,
            None,
            None,
            &SourceResolver::fixed(PerfDbSources::default()),
        )
        .expect("fixed-map resolution is infallible")
    }

    /// Construct with shared-layer (sibling/cross-version) sources supplied by the
    /// engine's `SourceResolver` (live resolution owns the shared-layer walk;
    /// a fixed source map is the test-only path). Each state-space file falls back to
    /// its primary `data_root/<basename>` when the resolver names no override. No I/O.
    ///
    /// `sm_version` and `mem_capacity` are the system spec's `gpu.sm_version`
    /// and `gpu.mem_capacity` (bytes), absent on systems that don't declare
    /// them: SGLang's GDN lane defaults read both ([`Self::gdn_lane`]).
    pub fn with_sources(
        data_root: PathBuf,
        backend: &str,
        version: &str,
        sm_version: Option<u32>,
        mem_capacity: Option<u64>,
        resolver: &SourceResolver,
    ) -> Result<Self, AicError> {
        let mamba2_sources = resolver.sources_for("mamba2_perf.parquet", &data_root)?;
        let gdn_sources = resolver.sources_for("gdn_perf.parquet", &data_root)?;
        let kda_sources = resolver.sources_for("kda_perf.parquet", &data_root)?;
        let gdp_sources = resolver.sources_for("gdp_perf.parquet", &data_root)?;
        let gdn_alias_profile = GdnAliasProfile::for_backend_version(backend, version);
        Ok(Self {
            data_root,
            mamba2_sources,
            gdn_sources,
            kda_sources,
            gdp_sources,
            gdn_alias_profile,
            sglang_gdn_lanes: (backend == "sglang").then(|| SglangGdnLaneFacts {
                sm_major: sm_version.map(|sm| sm / 10),
                default_chunked_prefill_size: mem_capacity.map(sglang_default_chunked_prefill_size),
                flashinfer_prefill_default: gdn_alias_profile == GdnAliasProfile::SglangPhysical,
            }),
            mamba2: OnceLock::new(),
            gdn: OnceLock::new(),
            kda: OnceLock::new(),
            gdp: OnceLock::new(),
        })
    }

    /// Mamba2 latency for a layer instance, resolved on the perf_interp
    /// engine (context: 2-axis `(batch, seq_len)` Grid RAW; see module
    /// doc). `sol` is the operator's analytic SOL in `(batch, seq)` order
    /// — it anchors util-hold beyond the collected range. `Ok(None)` when
    /// the table has no row for the exact shape.
    #[allow(clippy::too_many_arguments)]
    pub fn query_mamba2(
        &self,
        kernel_source: &str,
        phase: &str,
        batch_size: u32,
        seq_len: u32,
        d_model: u32,
        d_state: u32,
        d_conv: u32,
        nheads: u32,
        head_dim: u32,
        n_groups: u32,
        chunk_size: u32,
        sol: &dyn Fn(f64, f64) -> f64,
    ) -> Result<Option<LeafValue>, AicError> {
        let grids = self.load_mamba2()?;
        let key = Mamba2Key {
            kernel_source: kernel_source.to_string(),
            phase: phase.to_string(),
            d_model,
            d_state,
            d_conv,
            nheads,
            head_dim,
            n_groups,
            chunk_size,
        };
        // Exact per-shard geometry only, the same rule as `query_gdn`: a row
        // with the same `d_model` but another head, group, state or chunk
        // geometry is a different kernel launch, so it is never substituted.
        // A miss is `Ok(None)` with no message: the operator prices it at
        // SOL, and a TP >= 2 shard misses on every query against TP 1 rows.
        //
        // The backend's own persisted physical label (TRT-LLM rc29 renamed
        // the context convolution `causal_conv1d_fn_token_major`) takes
        // precedence over the logical lane, which after the shared-layer
        // merge can hold an earlier version's or another backend's rows.
        let aliases = self
            .gdn_alias_profile
            .mamba2_aliases(key.kernel_source.as_str(), key.phase.as_str());
        let own_physical = aliases.iter().find_map(|alias| {
            let mut alias_key = key.clone();
            alias_key.kernel_source = (*alias).to_string();
            grids.by_keys.get(&alias_key)
        });
        let node = match own_physical.or_else(|| grids.by_keys.get(&key)) {
            Some(node) => node,
            None => return Ok(None),
        };
        engine_query(node, phase, batch_size, seq_len, sol).map(Some)
    }

    /// The SGLang kernel lane of a GDN layer's `phase`, mirroring SGLang
    /// v0.5.23's resolution of `--linear-attn-prefill-backend` /
    /// `--linear-attn-decode-backend`; `None` on every other backend, which
    /// has no lane selector (an explicit lane there is a configuration
    /// error). `requested` is the explicit selector, `None` for SGLang's own
    /// default:
    ///
    /// - prefill (`flashinfer_gdn_prefill_default`,
    ///   srt/layers/attention/linear/gdn_backend.py:190-236): FlashInfer only
    ///   from 0.5.21 on, on SM major 9 or 10, with
    ///   `linear_key_head_dim == linear_value_head_dim == 128`, and on SM9 a
    ///   float32 state with a chunk of at most 32768 tokens, on SM10 a
    ///   bfloat16 state with a chunk of at most 8192 tokens (the chunk is
    ///   [`sglang_default_chunked_prefill_size`]); Triton otherwise. SM10
    ///   additionally needs CUDA >= 13, which AISim assumes: the SM10x
    ///   SGLang deployments it models run CUDA 13 runtimes.
    /// - decode (`handle_linear_attn_backend`,
    ///   srt/arg_groups/attention_hook.py:283-345): FlashInfer on SM major 10
    ///   with a bfloat16 state, Triton otherwise. An explicit FlashInfer
    ///   decode with any other state on SM major >= 10 is an error, as in
    ///   SGLang (:327-337).
    ///
    /// A system without the SM version resolves both defaults to Triton. A
    /// prefill default that depends on the chunk size fails when the system
    /// spec declares no `gpu.mem_capacity`.
    pub fn gdn_lane(
        &self,
        phase: &str,
        requested: Option<&str>,
        mamba_ssm_dtype: &str,
        head_k_dim: u32,
        head_v_dim: u32,
    ) -> Result<Option<GdnLane>, AicError> {
        let field = match phase {
            "context" => "linear_attention_prefill_backend",
            "generation" => "linear_attention_decode_backend",
            _ => "linear_attention_backend",
        };
        let requested = requested
            .map(|value| GdnLane::parse(field, value))
            .transpose()?;
        let Some(facts) = self.sglang_gdn_lanes else {
            return match requested {
                Some(_) => Err(AicError::InvalidEngineConfig(format!(
                    "{field} requires backend=sglang"
                ))),
                None => Ok(None),
            };
        };
        match phase {
            "context" => match requested {
                Some(lane) => Ok(Some(lane)),
                None => facts
                    .default_prefill_lane(mamba_ssm_dtype, head_k_dim, head_v_dim)
                    .map(Some),
            },
            "generation" => {
                if requested == Some(GdnLane::FlashInfer)
                    && mamba_ssm_dtype != "bfloat16"
                    && facts.sm_major.is_some_and(|major| major >= 10)
                {
                    return Err(AicError::InvalidEngineConfig(format!(
                        "{field}=\"flashinfer\" on SM100+ requires mamba_ssm_dtype bfloat16, \
                         got {mamba_ssm_dtype:?} (SGLang refuses the same deployment)"
                    )));
                }
                Ok(Some(requested.unwrap_or(
                    if facts.sm_major == Some(10) && mamba_ssm_dtype == "bfloat16" {
                        GdnLane::FlashInfer
                    } else {
                        GdnLane::Triton
                    },
                )))
            }
            _ => match requested {
                Some(_) => Err(AicError::InvalidEngineConfig(format!(
                    "{field} does not apply to GDN phase {phase:?}"
                ))),
                None => Ok(None),
            },
        }
    }

    /// The resolved SGLang lane and the exact label a lane-dependent GDN
    /// kernel (the context scan or the decode recurrence) reads; `None` for
    /// the convolutions and on other backends. Diagnostics name this label,
    /// which differs from the op's logical kernel on the FlashInfer lane.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_lane_label(
        &self,
        kernel_source: &str,
        phase: &str,
        requested: Option<&str>,
        mamba_ssm_dtype: &str,
        head_k_dim: u32,
        head_v_dim: u32,
    ) -> Result<Option<(GdnLane, &'static str)>, AicError> {
        let lane = self.gdn_lane(phase, requested, mamba_ssm_dtype, head_k_dim, head_v_dim)?;
        Ok(lane.and_then(|lane| {
            sglang_lane_label(kernel_source, phase, lane).map(|label| (lane, label))
        }))
    }

    /// SGLang's refusal of an explicit `--linear-attn-verify-backend
    /// flashinfer` on SM major >= 10 unless the SSM state is bfloat16
    /// (v0.5.23 `handle_linear_attn_backend`,
    /// srt/arg_groups/attention_hook.py:347-377), the verify twin of the
    /// decode check in [`Self::gdn_lane`]. `requested` is
    /// `linear_attention_verify_backend` and `mamba_ssm_dtype` the state of a
    /// generation-phase GDN layer. An unset verify lane follows a FlashInfer
    /// decode lane in SGLang, which the decode check already covers. SGLang
    /// compares the `--mamba-ssm-dtype` server flag; like the decode check,
    /// AISim compares the model's resolved dtype. No other backend has the
    /// selector.
    pub fn validate_gdn_verify_lane(
        &self,
        requested: Option<&str>,
        mamba_ssm_dtype: &str,
    ) -> Result<(), AicError> {
        const FIELD: &str = "linear_attention_verify_backend";
        let Some(requested) = requested
            .map(|value| GdnLane::parse(FIELD, value))
            .transpose()?
        else {
            return Ok(());
        };
        let Some(facts) = self.sglang_gdn_lanes else {
            return Err(AicError::InvalidEngineConfig(format!(
                "{FIELD} requires backend=sglang"
            )));
        };
        if requested == GdnLane::FlashInfer
            && mamba_ssm_dtype != "bfloat16"
            && facts.sm_major.is_some_and(|major| major >= 10)
        {
            return Err(AicError::InvalidEngineConfig(format!(
                "{FIELD}=\"flashinfer\" on SM100+ requires mamba_ssm_dtype bfloat16, \
                 got {mamba_ssm_dtype:?} (SGLang refuses the same deployment)"
            )));
        }
        Ok(())
    }

    /// The SGLang lane that runs a GDN layer's MTP target-verify recurrence;
    /// `None` on every other backend, which has no verify rows. Mirrors
    /// SGLang v0.5.23:
    ///
    /// - `--enable-linear-replayssm-spec` (`replayssm_spec`) runs
    ///   `gdn_replayssm_spec_decode` whatever the verify selector says
    ///   (`GDNAttnBackend.forward_extend`, gdn_backend.py:1104-1137);
    /// - otherwise the verify backend is the explicit
    ///   `--linear-attn-verify-backend` (`verify_requested`) or, unset,
    ///   FlashInfer after a FlashInfer decode lane (`decode_requested`
    ///   resolved) and Triton otherwise (`resolve_linear_attn_backends`,
    ///   layers/attention/linear/utils.py:96-99);
    /// - `GDNKernelDispatcher` (gdn_backend.py:347-362) runs a FlashInfer
    ///   verify backend on FlashInfer only when the decode or the prefill lane
    ///   (`prefill_requested` resolved) built the FlashInfer kernel and that
    ///   kernel verifies, on SM major 9 and 10 (kernels/gdn_flashinfer.py:211);
    ///   Triton otherwise.
    ///
    /// The explicit verify selector obeys [`Self::validate_gdn_verify_lane`]
    /// and the decode and prefill selectors [`Self::gdn_lane`]; the prefill
    /// lane is resolved only when it decides the verify lane.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_verify_lane(
        &self,
        verify_requested: Option<&str>,
        replayssm_spec: bool,
        decode_requested: Option<&str>,
        prefill_requested: Option<&str>,
        mamba_ssm_dtype: &str,
        head_k_dim: u32,
        head_v_dim: u32,
    ) -> Result<Option<GdnVerifyLane>, AicError> {
        self.validate_gdn_verify_lane(verify_requested, mamba_ssm_dtype)?;
        validate_linear_attention_replayssm_spec(replayssm_spec, self.sglang_gdn_lanes.is_some())?;
        let decode = self.gdn_lane(
            "generation",
            decode_requested,
            mamba_ssm_dtype,
            head_k_dim,
            head_v_dim,
        )?;
        let Some(facts) = self.sglang_gdn_lanes else {
            return Ok(None);
        };
        if replayssm_spec {
            return Ok(Some(GdnVerifyLane::ReplaySsm));
        }
        let verify = match verify_requested {
            Some(value) => GdnLane::parse("linear_attention_verify_backend", value)?,
            None => decode.unwrap_or(GdnLane::Triton),
        };
        if verify == GdnLane::Triton {
            return Ok(Some(GdnVerifyLane::Triton));
        }
        let verifies = facts.sm_major.is_none_or(|major| matches!(major, 9 | 10));
        let flashinfer_kernel = decode == Some(GdnLane::FlashInfer)
            || self.gdn_lane(
                "context",
                prefill_requested,
                mamba_ssm_dtype,
                head_k_dim,
                head_v_dim,
            )? == Some(GdnLane::FlashInfer);
        Ok(Some(if verifies && flashinfer_kernel {
            GdnVerifyLane::FlashInfer
        } else {
            GdnVerifyLane::Triton
        }))
    }

    /// The verify-phase rows a GDN verify operation with logical kernel
    /// `kernel_source` sums on its resolved lane ([`Self::gdn_verify_lane`]);
    /// `None` on other backends and for kernels that are not a GDN verify
    /// operation's. SGLang v0.5.23's TARGET_VERIFY forward
    /// (`collect_gdn.run_gdn_verify_benchmark`) runs, per layer:
    ///
    /// - for the convolution operation (`causal_conv1d_update`): the
    ///   projection split instead of the fused decode convolution
    ///   (`fused_qkvzba_split_reshape_cat_contiguous` at head ratios
    ///   `num_v_heads / num_k_heads` 1-4, `fix_query_key_value_ordering`
    ///   otherwise) and `causal_conv1d_update` over the draft tokens, on every
    ///   lane;
    /// - for the recurrence operation (`fused_sigmoid_gating_delta_rule_update`):
    ///   the lane's recurrence (`fused_sigmoid_gating_delta_rule_update`,
    ///   `flashinfer_gated_delta_rule_mtp` or `gdn_replayssm_spec_decode`) and,
    ///   on the FlashInfer lane up to a packed q/k/v width of
    ///   [`MAX_FUSED_QKV_SPLIT_DIM`], the q/k/v copy
    ///   `fused_qkv_split_gdn_prefill`.
    ///
    /// Not covered by any row: the gated RMSNorm after the recurrence and the
    /// ReplaySSM state commit, which runs once per step over every layer after
    /// the verify forward.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_verify_kernels(
        &self,
        kernel_source: &str,
        verify_requested: Option<&str>,
        replayssm_spec: bool,
        decode_requested: Option<&str>,
        prefill_requested: Option<&str>,
        mamba_ssm_dtype: &str,
        num_k_heads: u32,
        head_k_dim: u32,
        num_v_heads: u32,
        head_v_dim: u32,
    ) -> Result<Option<GdnVerifyKernels>, AicError> {
        let Some(lane) = self.gdn_verify_lane(
            verify_requested,
            replayssm_spec,
            decode_requested,
            prefill_requested,
            mamba_ssm_dtype,
            head_k_dim,
            head_v_dim,
        )?
        else {
            return Ok(None);
        };
        Ok(match kernel_source {
            "causal_conv1d_update" => {
                let ratio = num_v_heads.checked_div(num_k_heads).unwrap_or(0);
                Some(GdnVerifyKernels {
                    lane,
                    kernel: "causal_conv1d_update",
                    split: Some(if (1..=4).contains(&ratio) {
                        "fused_qkvzba_split_reshape_cat_contiguous"
                    } else {
                        "fix_query_key_value_ordering"
                    }),
                })
            }
            "fused_sigmoid_gating_delta_rule_update" => Some(match lane {
                GdnVerifyLane::Triton => GdnVerifyKernels {
                    lane,
                    kernel: "fused_sigmoid_gating_delta_rule_update",
                    split: None,
                },
                GdnVerifyLane::FlashInfer => GdnVerifyKernels {
                    lane,
                    kernel: "flashinfer_gated_delta_rule_mtp",
                    split: (2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
                        <= MAX_FUSED_QKV_SPLIT_DIM)
                        .then_some("fused_qkv_split_gdn_prefill"),
                },
                GdnVerifyLane::ReplaySsm => GdnVerifyKernels {
                    lane,
                    kernel: "gdn_replayssm_spec_decode",
                    split: None,
                },
            }),
            _ => None,
        })
    }

    /// GDN latency for a layer instance. Same engine resolution as Mamba2
    /// (generation queries resolve on a 1-axis `(batch,)` Grid RAW over the
    /// generation curve, per Python v2). `linear_attention_backend` is the
    /// op's explicit SGLang lane for its phase (see [`Self::gdn_lane`]).
    #[allow(clippy::too_many_arguments)]
    pub fn query_gdn(
        &self,
        kernel_source: &str,
        phase: &str,
        batch_size: u32,
        seq_len: u32,
        d_model: u32,
        d_conv: u32,
        num_k_heads: u32,
        head_k_dim: u32,
        num_v_heads: u32,
        head_v_dim: u32,
        mamba_ssm_dtype: &str,
        linear_attention_backend: Option<&str>,
        sol: &dyn Fn(f64, f64) -> f64,
    ) -> Result<Option<LeafValue>, AicError> {
        let lane = self.gdn_lane(
            phase,
            linear_attention_backend,
            mamba_ssm_dtype,
            head_k_dim,
            head_v_dim,
        )?;
        // A FlashInfer decode label queried directly is read only where the
        // SGLang decode lane is FlashInfer. The state dtype is part of the
        // persisted key: rows written without a `mamba_ssm_dtype` column are
        // the historical FP32 collections, so a BF16 or FP16 recurrence query
        // never borrows FP32 measurements (and vice versa). Convolution rows
        // are dtype-independent.
        if kernel_source == "flashinfer_gated_delta_rule_decode"
            && !(phase == "generation" && lane == Some(GdnLane::FlashInfer))
        {
            return Ok(None);
        }

        let grids = self.load_gdn()?;
        let mut key = GdnKey {
            kernel_source: kernel_source.to_string(),
            mamba_ssm_dtype: gdn_state_dtype_key(kernel_source, mamba_ssm_dtype)?,
            phase: phase.to_string(),
            d_model,
            d_conv,
            num_k_heads,
            head_k_dim,
            num_v_heads,
            head_v_dim,
        };
        // Mirror Python `_query_gdn_table`: exact geometry (or an exact
        // physical-alias hit) only. A miss is `Ok(None)` with no message: the
        // operator prices it at SOL, and a slice the table does not ship
        // misses on every query.
        //
        // SGLang's context scan and decode recurrence read exactly the label
        // of the resolved lane, never another lane because its rows exist:
        // Triton reads the logical label, FlashInfer
        // `flashinfer_chunk_gated_delta_rule` or
        // `flashinfer_gated_delta_rule_decode`, both at the op's state dtype.
        // `sol` closes over the op's logical kernel and state dtype, which is
        // also the state the FlashInfer rows were measured with.
        if let Some(label) = lane.and_then(|lane| sglang_lane_label(kernel_source, phase, lane)) {
            key.kernel_source = label.to_string();
            return match grids.by_keys.get(&key) {
                Some(node) => engine_query(node, phase, batch_size, seq_len, sol).map(Some),
                None => Ok(None),
            };
        }
        // The framework's own persisted physical kernels (see
        // `GdnAliasProfile`: vLLM >= 0.24.0 context-scan labels, TRT-LLM
        // >= 1.3.0rc29 context scan and decode recurrence, SGLang >= 0.5.21
        // fused decode convolution) take precedence over the logical lane,
        // which after the shared-layer merge can hold cross-backend donor
        // rows. Candidates are ranked by source first: the requested
        // version's own rows, then its donors in resolver order. A donor's
        // physical label therefore neither makes the own label ambiguous nor
        // beats the own logical row; several physical labels from the same
        // best source fail closed.
        let aliases = self
            .gdn_alias_profile
            .aliases(key.kernel_source.as_str(), key.phase.as_str());
        let rank_of = |k: &GdnKey| grids.source_rank.get(k).copied().unwrap_or(usize::MAX);
        let alias_matches: Vec<_> = aliases
            .iter()
            .filter_map(|alias| {
                let mut alias_key = key.clone();
                alias_key.kernel_source = (*alias).to_string();
                grids.by_keys.get_key_value(&alias_key)
            })
            .collect();
        let logical = grids.by_keys.get_key_value(&key);
        let logical_rank = logical.map(|(k, _)| rank_of(k));
        if let Some(best_rank) = alias_matches.iter().map(|(k, _)| rank_of(k)).min() {
            let logical_from_earlier_source = logical_rank.is_some_and(|rank| rank < best_rank);
            if !logical_from_earlier_source {
                let best_aliases: Vec<_> = alias_matches
                    .iter()
                    .filter(|(k, _)| rank_of(k) == best_rank)
                    .collect();
                if best_aliases.len() > 1 {
                    let sources: Vec<_> = best_aliases
                        .iter()
                        .map(|(alias_key, _)| alias_key.kernel_source.as_str())
                        .collect();
                    return Err(AicError::PerfDatabase(format!(
                        "ambiguous GDN physical kernels for {key:?}: {}",
                        sources.join(", ")
                    )));
                }
                // `sol` closes over the caller's logical kernel source, not the
                // winning physical alias; every alias here keeps the query's
                // state dtype, so beyond-range util-hold stays on its byte model.
                let (_, node) = best_aliases[0];
                return engine_query(node, phase, batch_size, seq_len, sol).map(Some);
            }
        }
        let node = match logical {
            Some((_, node)) => node,
            None => return Ok(None),
        };
        engine_query(node, phase, batch_size, seq_len, sol).map(Some)
    }

    /// GDN target-verify latency of one operation: the sum of its
    /// [`GdnVerifyKernels`] rows, each a 2-axis `(requests, draft_tokens)`
    /// Grid RAW query over the `verify` rows of exactly that label at the op's
    /// state dtype. `causal_conv1d_update` does not touch the state: its rows of
    /// the op's own state dtype win, and only a shape without them reads the
    /// other dtype's rows ([`gdn_verify_row_dtypes`]), whatever the parquet
    /// order. `sol(label, requests, draft_tokens)` anchors each
    /// label's util-hold beyond the collected range. `Ok(None)` when any of the
    /// labels has no row for the exact shape: the operation then falls back to
    /// its generation pricing (see `GdnOp::query`). Only the SGLang collector
    /// writes verify rows, so there is no alias or donor resolution.
    #[allow(clippy::too_many_arguments)]
    pub fn query_gdn_verify(
        &self,
        kernels: GdnVerifyKernels,
        requests: u32,
        draft_tokens: u32,
        d_model: u32,
        d_conv: u32,
        num_k_heads: u32,
        head_k_dim: u32,
        num_v_heads: u32,
        head_v_dim: u32,
        mamba_ssm_dtype: &str,
        sol: &dyn Fn(&str, f64, f64) -> f64,
    ) -> Result<Option<LeafValue>, AicError> {
        let grids = self.load_gdn()?;
        let mut total = LeafValue::latency_only(0.0);
        for label in kernels.labels() {
            // Validates the op's dtype like every other GDN lookup.
            gdn_state_dtype_key(label, mamba_ssm_dtype)?;
            let node = gdn_verify_row_dtypes(label, mamba_ssm_dtype)
                .into_iter()
                .find_map(|dtype| {
                    grids.by_keys.get(&GdnKey {
                        kernel_source: label.to_string(),
                        mamba_ssm_dtype: dtype.to_string(),
                        phase: "verify".to_string(),
                        d_model,
                        d_conv,
                        num_k_heads,
                        head_k_dim,
                        num_v_heads,
                        head_v_dim,
                    })
                });
            let Some(node) = node else {
                return Ok(None);
            };
            let value = engine_query(node, "verify", requests, draft_tokens, &|b, s| {
                sol(label, b, s)
            })?;
            total.latency += value.latency;
            total.energy += value.energy;
        }
        Ok(Some(total))
    }

    /// KDA (Kimi Delta Attention) latency for a layer instance. Same engine
    /// resolution as GDN, plus a "verify" phase that — like context — is a
    /// 2-axis `(batch, seq_len)` Grid RAW query (the caller passes
    /// `seq_len = draft_tokens` and the verify-normalized batch; see
    /// `operators/mamba.rs::KdaOp::effective_coords`). Generation is the
    /// 1-axis `(batch,)` curve. Unlike GDN there is NO physical
    /// kernel-source alias map — only the same-`d_model` nearest-shard
    /// fallback (collector rows are per-TP shard).
    #[allow(clippy::too_many_arguments)]
    pub fn query_kda(
        &self,
        kernel_source: &str,
        phase: &str,
        batch_size: u32,
        seq_len: u32,
        d_model: u32,
        d_conv: u32,
        num_k_heads: u32,
        head_k_dim: u32,
        num_v_heads: u32,
        head_v_dim: u32,
        sol: &dyn Fn(f64, f64) -> f64,
    ) -> Result<Option<LeafValue>, AicError> {
        let grids = self.load_kda()?;
        let key = KdaKey {
            kernel_source: kernel_source.to_string(),
            phase: phase.to_string(),
            d_model,
            d_conv,
            num_k_heads,
            head_k_dim,
            num_v_heads,
            head_v_dim,
        };
        // Mirror Python `_query_kda_table`: on exact-shape miss, fall back to
        // any same-d_model entry within the SAME kernel source and phase,
        // breaking ties by minimum `|num_v_heads - query.num_v_heads|`.
        // `Ok(None)` with no message if no d_model match exists: the operator
        // prices it at SOL, and a model without rows misses on every query.
        let node = match grids.by_keys.get(&key) {
            Some(node) => node,
            None => {
                let nearest = grids
                    .by_keys
                    .iter()
                    .filter(|(k, _)| {
                        k.kernel_source == key.kernel_source
                            && k.phase == key.phase
                            && k.d_model == key.d_model
                    })
                    .min_by_key(|(k, _)| (k.num_v_heads as i64 - key.num_v_heads as i64).abs());
                match nearest {
                    Some((_, node)) => node,
                    None => return Ok(None),
                }
            }
        };
        engine_query(node, phase, batch_size, seq_len, sol).map(Some)
    }

    fn load_mamba2(&self) -> Result<&Mamba2Grids, AicError> {
        let cell = self
            .mamba2
            .get_or_init(|| load_mamba2_parquet(&self.mamba2_sources));
        cell.as_ref().map_err(clone_err)
    }

    fn load_gdn(&self) -> Result<&GdnGrids, AicError> {
        let cell = self.gdn.get_or_init(|| load_gdn_parquet(&self.gdn_sources));
        cell.as_ref().map_err(clone_err)
    }

    fn load_kda(&self) -> Result<&KdaGrids, AicError> {
        let cell = self.kda.get_or_init(|| load_kda_parquet(&self.kda_sources));
        cell.as_ref().map_err(clone_err)
    }

    fn load_gdp(&self) -> Result<&GdpGrids, AicError> {
        self.gdp
            .get_or_init(|| load_gdp_parquet(&self.gdp_sources))
            .as_ref()
            .map_err(clone_err)
    }

    pub fn gdp_has_kernel(
        &self,
        kernel_source: &str,
        phase: &str,
        write_intermediate_state: bool,
    ) -> Result<bool, AicError> {
        if !self.gdp_sources.iter().any(|source| source.path().exists()) {
            return Ok(false);
        }
        let grids = self.load_gdp()?;
        Ok(grids.by_keys.keys().any(|key| {
            key.kernel_source == kernel_source
                && key.phase == phase
                && key.write_intermediate_state == write_intermediate_state
        }))
    }

    pub fn query_gdp(
        &self,
        op: &crate::operators::GdpOp,
        batch_size: u32,
        seq_len: u32,
        sol: &dyn Fn(f64, f64) -> f64,
    ) -> Result<LeafValue, AicError> {
        let key = GdpKey {
            kernel_source: op.kernel_source.clone(),
            phase: op.phase.clone(),
            d_model: op.d_model,
            d_conv: op.d_conv,
            num_heads: op.num_heads,
            num_groups: op.num_groups,
            head_v_dim: op.head_v_dim,
            head_k_dim: op.head_k_dim,
            num_householder: op.num_householder,
            write_intermediate_state: op.write_intermediate_state,
        };
        let node = self
            .load_gdp()?
            .by_keys
            .get(&key)
            .ok_or_else(|| missing("GDP", &self.data_root, format!("{key:?}")))?;
        engine_query(node, &op.phase, batch_size, seq_len, sol)
    }

    /// Whether the loaded KDA table holds any verify-phase rows for
    /// `kernel_source`, across every model key. Mirrors the Python
    /// `_has_verify_rows` probe in `KDAKernel._query_kda_table` (detects
    /// fused-CuTeDSL SM100 verify datasets); `false` when the KDA table
    /// itself is absent.
    pub fn kda_has_verify_rows(&self, kernel_source: &str) -> bool {
        match self.load_kda() {
            Ok(grids) => grids
                .by_keys
                .keys()
                .any(|k| k.kernel_source == kernel_source && k.phase == "verify"),
            Err(_) => false,
        }
    }

    /// Whether the loaded KDA table holds rows for exactly this
    /// (kernel_source, phase, model dims) key. Python twin: the per-model-key
    /// membership checks in `KDAKernel._query_kda_table` that route the
    /// fused-decode shard (the 12-head TP8 shard has a single
    /// `kda_fused_decode` generation row and no Triton pair).
    #[allow(clippy::too_many_arguments)]
    pub fn kda_has_key(
        &self,
        kernel_source: &str,
        phase: &str,
        d_model: u32,
        d_conv: u32,
        num_k_heads: u32,
        head_k_dim: u32,
        num_v_heads: u32,
        head_v_dim: u32,
    ) -> bool {
        match self.load_kda() {
            Ok(grids) => grids.by_keys.contains_key(&KdaKey {
                kernel_source: kernel_source.to_string(),
                phase: phase.to_string(),
                d_model,
                d_conv,
                num_k_heads,
                head_k_dim,
                num_v_heads,
                head_v_dim,
            }),
            Err(_) => false,
        }
    }

    /// Whether the Mamba2 table holds rows for the logical `(kernel_source, phase)` under the
    /// label `query_mamba2` would read: the physical aliases of this backend version or the
    /// logical name. Shape coverage stays a query-time matter. A missing, empty, unreadable or
    /// malformed table reads as `Ok(false)`: the loaders report all of those as missing
    /// performance data.
    pub fn mamba2_has_kernel(&self, kernel_source: &str, phase: &str) -> Result<bool, AicError> {
        let Some(grids) = loaded(self.load_mamba2())? else {
            return Ok(false);
        };
        let aliases = self.gdn_alias_profile.mamba2_aliases(kernel_source, phase);
        Ok(grids.by_keys.keys().any(|k| {
            k.phase == phase
                && (k.kernel_source == kernel_source || aliases.contains(&k.kernel_source.as_str()))
        }))
    }

    /// GDN twin of [`Self::mamba2_has_kernel`], resolved like `query_gdn` at the op's state
    /// dtype: an SGLang context scan or decode recurrence is covered only by its resolved lane's
    /// label, every other kernel by the profile aliases plus the logical name.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_has_kernel(
        &self,
        kernel_source: &str,
        phase: &str,
        mamba_ssm_dtype: &str,
        linear_attention_backend: Option<&str>,
        head_k_dim: u32,
        head_v_dim: u32,
    ) -> Result<bool, AicError> {
        let lane = self.gdn_lane(
            phase,
            linear_attention_backend,
            mamba_ssm_dtype,
            head_k_dim,
            head_v_dim,
        )?;
        if kernel_source == "flashinfer_gated_delta_rule_decode"
            && !(phase == "generation" && lane == Some(GdnLane::FlashInfer))
        {
            return Ok(false);
        }
        let Some(grids) = loaded(self.load_gdn())? else {
            return Ok(false);
        };
        let state = gdn_state_dtype_key(kernel_source, mamba_ssm_dtype)?;
        let lane_label = lane.and_then(|lane| sglang_lane_label(kernel_source, phase, lane));
        let aliases = self.gdn_alias_profile.aliases(kernel_source, phase);
        let covers = |label: &str| match lane_label {
            Some(lane_label) => label == lane_label,
            None => label == kernel_source || aliases.contains(&label),
        };
        Ok(grids.by_keys.keys().any(|k| {
            k.phase == phase && k.mamba_ssm_dtype == state && covers(k.kernel_source.as_str())
        }))
    }

    /// KDA twin of [`Self::mamba2_has_kernel`], resolved like `KdaOp::query`: the logical name,
    /// plus the fused DSPARK verify row for the verify-phase recurrence and conv update, plus the
    /// fused decode row for the generation-phase packed recurrence and conv update.
    pub fn kda_has_kernel(&self, kernel_source: &str, phase: &str) -> Result<bool, AicError> {
        let Some(grids) = loaded(self.load_kda())? else {
            return Ok(false);
        };
        let fused = match (phase, kernel_source) {
            ("verify", "fused_sigmoid_gating_delta_rule_update" | "causal_conv1d_update") => {
                Some("fused_kda_decode_mtp_dspark")
            }
            ("generation", "fused_recurrent_kda_packed_decode" | "causal_conv1d_update") => {
                Some("kda_fused_decode")
            }
            _ => None,
        };
        Ok(grids.by_keys.keys().any(|k| {
            k.phase == phase
                && (k.kernel_source == kernel_source || fused == Some(k.kernel_source.as_str()))
        }))
    }
}

/// The `*_has_kernel` probes' view of a loaded table: `None` when the loaders reported missing
/// performance data. The loaders flatten every failure (no file, no rows, an unreadable or
/// malformed parquet) into `PerfDatabase`, and `clone_err` keeps it there, so
/// `is_missing_perf_data` covers every error that reaches this point.
fn loaded<T>(table: Result<&T, AicError>) -> Result<Option<&T>, AicError> {
    match table {
        Ok(grids) => Ok(Some(grids)),
        Err(e) if e.is_missing_perf_data() => Ok(None),
        // Unreachable today; kept so a future typed load error propagates instead of reading as "no rows".
        Err(e) => Err(e),
    }
}

/// One perf_interp engine query per phase, mirroring Python v2's
/// `_query_mamba2_table` / `_query_gdn_table`:
///
/// - context (and the GDN and KDA verify, which share the 2-axis layout with
///   `seq_len = draft_tokens`): `axes=("batch", "seq_len")`, Grid RAW,
///   coords `(b, s)` — the same axis order as the Python record.
/// - generation: `axes=("batch",)`, Grid RAW over the per-batch curve. The
///   query's `seq_len` is forwarded to `sol` only (Python passes the op's
///   `seq_len=None` there; generation SOL formulas ignore it either way).
fn engine_query(
    node: &PreparedGrid,
    phase: &str,
    batch_size: u32,
    seq_len: u32,
    sol: &dyn Fn(f64, f64) -> f64,
) -> Result<LeafValue, AicError> {
    if phase == "generation" {
        let s = seq_len as f64;
        let sol1 = move |c: &[f64]| sol(c[0], s);
        let cfg = OpInterpConfig::grid(&["batch"], &sol1);
        node.query_value(&cfg, &[batch_size as f64])
    } else {
        // Python: `if seq_len is None or seq_len <= 0: return SOL` — surface
        // as a PerfDatabase error so the operator's SOL branch fires.
        if seq_len == 0 {
            return Err(AicError::PerfDatabase(
                "state-space context/verify query needs seq_len > 0".to_string(),
            ));
        }
        let sol2 = move |c: &[f64]| sol(c[0], c[1]);
        let cfg = OpInterpConfig::grid(&["batch", "seq_len"], &sol2);
        node.query_value(&cfg, &[batch_size as f64, seq_len as f64])
    }
}

/// First-wins measured-leaf insert (Python loaders skip rows whose
/// coordinate is already populated; `Node::insert_value` would overwrite).
fn insert_first_wins(root: &mut Node, path: &[u32], value: LeafValue) {
    let Node::Branch(map) = root else {
        return; // malformed nesting; keep the earlier row
    };
    if path.len() == 1 {
        map.entry(path[0]).or_insert(Node::Leaf(value));
    } else {
        let child = map.entry(path[0]).or_insert_with(Node::branch);
        insert_first_wins(child, &path[1..], value);
    }
}

fn prepare_nodes<K: Ord>(by_keys: BTreeMap<K, Node>) -> BTreeMap<K, PreparedGrid> {
    by_keys
        .into_iter()
        .map(|(key, node)| (key, PreparedGrid::new(node)))
        .collect()
}

/// Load the Mamba2 table from an ordered, priority-sorted source list. Sources
/// are read in order; the first source containing a coordinate wins
/// (`insert_first_wins`), mirroring Python's `_read_filtered_rows` concatenation
/// + `load_mamba2_data` skip-on-key-conflict. Missing files are skipped (a
/// sibling declared in the manifest need not exist for every system); an error
/// is returned only when no source yields rows.
fn load_mamba2_parquet(sources: &[PerfSource]) -> Result<Mamba2Grids, AicError> {
    let mut by_keys: BTreeMap<Mamba2Key, Node> = BTreeMap::new();
    let mut any_source = false;
    for source in sources {
        let path = source.path();
        if !path.exists() {
            continue;
        }
        any_source = true;
        let reader = PerfReader::open(path)?;
        let kernel_source_col = reader.col("kernel_source")?;
        let phase_col = reader.col("phase")?;
        let batch_size_col = reader.col("batch_size")?;
        let seq_len_col = reader.col("seq_len")?;
        let d_model_col = reader.col("d_model")?;
        let d_state_col = reader.col("d_state")?;
        let d_conv_col = reader.col("d_conv")?;
        let nheads_col = reader.col("nheads")?;
        let head_dim_col = reader.col("head_dim")?;
        let n_groups_col = reader.col("n_groups")?;
        let chunk_size_col = reader.col("chunk_size")?;
        let latency_col = reader.col("latency")?;
        let power_col = reader.col_optional("power");
        let ks_col = reader.col_optional("kernel_source");
        for row in reader.rows()? {
            let row = row?;
            if !kernel_source_ok(source.kernel_sources(), ks_col, &row)? {
                continue;
            }
            let phase = row.str_owned(phase_col)?;
            let key = Mamba2Key {
                kernel_source: row.str_owned(kernel_source_col)?,
                phase: phase.clone(),
                d_model: row.u32(d_model_col)?,
                d_state: row.u32(d_state_col)?,
                d_conv: row.u32(d_conv_col)?,
                nheads: row.u32(nheads_col)?,
                head_dim: row.u32(head_dim_col)?,
                n_groups: row.u32(n_groups_col)?,
                chunk_size: row.u32(chunk_size_col)?,
            };
            // First-wins parity with Python `load_mamba2_data`, extended across
            // shared-layer sources (earlier source wins). Generation rows are
            // keyed by batch only (Python drops seq for generation).
            let node = by_keys.entry(key).or_insert_with(Node::branch);
            let batch = row.u32(batch_size_col)?;
            let latency = row.f64(latency_col)?;
            let power = row.f64_optional(power_col)?.unwrap_or(0.0);
            let leaf = LeafValue::with_power(latency, power);
            if phase == "generation" {
                insert_first_wins(node, &[batch], leaf);
            } else {
                insert_first_wins(node, &[batch, row.u32(seq_len_col)?], leaf);
            }
        }
    }
    if !any_source || by_keys.is_empty() {
        return Err(AicError::PerfDatabase(format!(
            "no Mamba2 rows loaded from {} source(s) (first: {})",
            sources.len(),
            sources
                .first()
                .map(|s| s.path().display().to_string())
                .unwrap_or_default()
        )));
    }
    Ok(Mamba2Grids {
        by_keys: prepare_nodes(by_keys),
    })
}

/// Load the GDN table from an ordered, priority-sorted source list. Same
/// first-wins-across-sources + missing-file-skip semantics as
/// [`load_mamba2_parquet`].
/// The GDN decode-recurrence kernel name drifted across sglang releases
/// (0.5.10: `fused_recurrent_gated_delta_rule`; 0.5.14 records the executed
/// `fused_recurrent_gated_delta_rule_packed_decode`). Consumers query one
/// canonical modeling identity; normalize the LOOKUP key here (mirrors
/// Python `_GDN_DECODE_RECURRENCE_ALIASES`) — the parquet keeps the
/// executed-kernel truth.
/// Recurrent state is a physical lookup dimension; the convolution kernels do
/// not consume it. The loader, the raw view and every query canonicalize the
/// same way.
pub(crate) fn gdn_state_dtype_key(kernel_source: &str, dtype: &str) -> Result<String, AicError> {
    if !matches!(dtype, "float32" | "bfloat16" | "float16") {
        return Err(AicError::InvalidPerfData(format!(
            "invalid GDN mamba_ssm_dtype {dtype:?}"
        )));
    }
    Ok(if is_gdn_conv_kernel(kernel_source) {
        "not_applicable"
    } else {
        dtype
    }
    .to_string())
}

/// The persisted-key state dtype of a row of `phase`. Context and generation
/// rows canonicalize like [`gdn_state_dtype_key`]. Verify rows keep the state
/// dtype of the case that timed them for every kernel: the SGLang verify
/// collector times `causal_conv1d_update` once per state dtype, so each verify
/// convolution cell holds a row of each, and a verify query reads its own
/// state's row first (`StateSpaceTable::query_gdn_verify`) instead of
/// whichever row the parquet lists first.
fn gdn_row_dtype_key(kernel_source: &str, phase: &str, dtype: &str) -> Result<String, AicError> {
    let key = gdn_state_dtype_key(kernel_source, dtype)?;
    Ok(if phase == "verify" {
        dtype.to_string()
    } else {
        key
    })
}

/// The verify-row state dtypes a verify query reads for `label`, in order:
/// the op's own, then, for a convolution (which does not touch the state),
/// the other dtypes in a fixed order.
fn gdn_verify_row_dtypes(label: &str, own: &str) -> Vec<&'static str> {
    const DTYPES: [&str; 3] = ["float32", "bfloat16", "float16"];
    let mut dtypes: Vec<_> = DTYPES.into_iter().filter(|dtype| *dtype == own).collect();
    if is_gdn_conv_kernel(label) {
        dtypes.extend(DTYPES.into_iter().filter(|dtype| *dtype != own));
    }
    dtypes
}

fn is_gdn_conv_kernel(kernel_source: &str) -> bool {
    matches!(
        kernel_source,
        "causal_conv1d_fn"
            | "causal_conv1d_update"
            | "fused_qkvzba_causal_conv1d_update_contiguous"
    )
}

pub(crate) fn normalize_gdn_kernel_source(kernel_source: String) -> String {
    match kernel_source.as_str() {
        "fused_recurrent_gated_delta_rule" | "fused_recurrent_gated_delta_rule_packed_decode" => {
            "fused_sigmoid_gating_delta_rule_update".to_string()
        }
        _ => kernel_source,
    }
}

fn load_gdn_parquet(sources: &[PerfSource]) -> Result<GdnGrids, AicError> {
    let mut by_keys: BTreeMap<GdnKey, Node> = BTreeMap::new();
    let mut source_rank: BTreeMap<GdnKey, usize> = BTreeMap::new();
    let mut any_source = false;
    for (rank, source) in sources.iter().enumerate() {
        let path = source.path();
        if !path.exists() {
            continue;
        }
        any_source = true;
        let reader = PerfReader::open(path)?;
        let kernel_source_col = reader.col("kernel_source")?;
        let phase_col = reader.col("phase")?;
        let batch_size_col = reader.col("batch_size")?;
        let seq_len_col = reader.col("seq_len")?;
        let d_model_col = reader.col("d_model")?;
        let d_conv_col = reader.col("d_conv")?;
        let num_k_heads_col = reader.col("num_k_heads")?;
        let head_k_dim_col = reader.col("head_k_dim")?;
        let num_v_heads_col = reader.col("num_v_heads")?;
        let head_v_dim_col = reader.col("head_v_dim")?;
        let latency_col = reader.col("latency")?;
        let power_col = reader.col_optional("power");
        let ks_col = reader.col_optional("kernel_source");
        let state_dtype_col = reader.col_optional("mamba_ssm_dtype");
        for row in reader.rows()? {
            let row = row?;
            if !kernel_source_ok(source.kernel_sources(), ks_col, &row)? {
                continue;
            }
            let phase = row.str_owned(phase_col)?;
            let kernel_source = normalize_gdn_kernel_source(row.str_owned(kernel_source_col)?);
            // Absence is the historical contract: FP32 state, except the
            // FlashInfer decode label, which serving and collection select
            // only for a BF16 state pool (SGLang `_handle_linear_attn_backend`;
            // `collect_gdn.py` `_resolve_flashinfer_gdn_decode`). Present
            // null/invalid cells fail.
            let state_dtype = match state_dtype_col {
                Some(col) => row.str_owned(col)?,
                None if kernel_source == "flashinfer_gated_delta_rule_decode" => {
                    "bfloat16".to_string()
                }
                None => "float32".to_string(),
            };
            let key = GdnKey {
                mamba_ssm_dtype: gdn_row_dtype_key(&kernel_source, &phase, &state_dtype)?,
                kernel_source,
                phase: phase.clone(),
                d_model: row.u32(d_model_col)?,
                d_conv: row.u32(d_conv_col)?,
                num_k_heads: row.u32(num_k_heads_col)?,
                head_k_dim: row.u32(head_k_dim_col)?,
                num_v_heads: row.u32(num_v_heads_col)?,
                head_v_dim: row.u32(head_v_dim_col)?,
            };
            // First-wins parity with Python `load_gdn_data`, extended across
            // shared-layer sources (earlier source wins): context leaves at
            // `[batch][seq]`, generation leaves at `[batch]`, and the SGLang
            // target-verify rows at `[requests][draft_tokens]` (`seq_len`
            // carries the verify width).
            source_rank.entry(key.clone()).or_insert(rank);
            let node = by_keys.entry(key).or_insert_with(Node::branch);
            let batch = row.u32(batch_size_col)?;
            let latency = row.f64(latency_col)?;
            let power = row.f64_optional(power_col)?.unwrap_or(0.0);
            let leaf = LeafValue::with_power(latency, power);
            if phase == "generation" {
                insert_first_wins(node, &[batch], leaf);
            } else {
                insert_first_wins(node, &[batch, row.u32(seq_len_col)?], leaf);
            }
        }
    }
    if !any_source || by_keys.is_empty() {
        return Err(AicError::PerfDatabase(format!(
            "no GDN rows loaded from {} source(s) (first: {})",
            sources.len(),
            sources
                .first()
                .map(|s| s.path().display().to_string())
                .unwrap_or_default()
        )));
    }
    Ok(GdnGrids {
        by_keys: prepare_nodes(by_keys),
        source_rank,
    })
}

fn invalid_data(err: AicError) -> AicError {
    match err {
        AicError::InvalidPerfData(msg) => AicError::InvalidPerfData(msg),
        other => AicError::InvalidPerfData(other.to_string()),
    }
}

/// Load the GDP table from an ordered, priority-sorted source list. Same
/// first-wins-across-sources + missing-file-skip semantics as
fn load_gdp_parquet(sources: &[PerfSource]) -> Result<GdpGrids, AicError> {
    let mut by_keys: BTreeMap<GdpKey, Node> = BTreeMap::new();
    for source in sources {
        if !source.path().exists() {
            continue;
        }
        let reader = PerfReader::open(source.path()).map_err(invalid_data)?;
        let kernel_source = reader.col("kernel_source").map_err(invalid_data)?;
        let phase = reader.col("phase").map_err(invalid_data)?;
        let batch = reader.col("batch_size").map_err(invalid_data)?;
        let seq = reader.col("seq_len").map_err(invalid_data)?;
        let width = reader.col_optional("verify_width");
        let intermediate = reader.col_optional("write_intermediate_state");
        let d_model = reader.col("d_model").map_err(invalid_data)?;
        let d_conv = reader.col("d_conv").map_err(invalid_data)?;
        let heads = reader.col("num_heads").map_err(invalid_data)?;
        let groups = reader.col("num_groups").map_err(invalid_data)?;
        let v_dim = reader.col("head_v_dim").map_err(invalid_data)?;
        let k_dim = reader.col("head_k_dim").map_err(invalid_data)?;
        let householder = reader.col("num_householder").map_err(invalid_data)?;
        let latency = reader.col("latency").map_err(invalid_data)?;
        let power = reader.col_optional("power");
        for row in reader.rows().map_err(invalid_data)? {
            let row = row.map_err(invalid_data)?;
            if !kernel_source_ok(source.kernel_sources(), Some(kernel_source), &row)
                .map_err(invalid_data)?
            {
                continue;
            }
            let phase = row.str_owned(phase).map_err(invalid_data)?;
            let write_intermediate_state = match intermediate {
                Some(col) => row.bool_strict(col).map_err(invalid_data)?,
                None if phase != "verify" => false,
                None => {
                    return Err(AicError::InvalidPerfData(
                        "GDP verify rows require write_intermediate_state".into(),
                    ));
                }
            };
            let key = GdpKey {
                kernel_source: row.str_owned(kernel_source).map_err(invalid_data)?,
                phase: phase.clone(),
                d_model: row.u32(d_model).map_err(invalid_data)?,
                d_conv: row.u32(d_conv).map_err(invalid_data)?,
                num_heads: row.u32(heads).map_err(invalid_data)?,
                num_groups: row.u32(groups).map_err(invalid_data)?,
                head_v_dim: row.u32(v_dim).map_err(invalid_data)?,
                head_k_dim: row.u32(k_dim).map_err(invalid_data)?,
                num_householder: row.u32(householder).map_err(invalid_data)?,
                write_intermediate_state,
            };
            let leaf = LeafValue::with_power(
                row.f64(latency).map_err(invalid_data)?,
                row.f64_optional(power)
                    .map_err(invalid_data)?
                    .unwrap_or(0.0),
            );
            let node = by_keys.entry(key).or_insert_with(Node::branch);
            let batch = row.u32(batch).map_err(invalid_data)?;
            match phase.as_str() {
                "context" => {
                    insert_first_wins(node, &[batch, row.u32(seq).map_err(invalid_data)?], leaf)
                }
                "verify" => {
                    let col = width.ok_or_else(|| {
                        AicError::InvalidPerfData("GDP verify rows require verify_width".into())
                    })?;
                    insert_first_wins(node, &[batch, row.u32(col).map_err(invalid_data)?], leaf)
                }
                "generation" => insert_first_wins(node, &[batch], leaf),
                _ => {
                    return Err(AicError::InvalidPerfData(format!(
                        "invalid GDP phase {phase:?}"
                    )));
                }
            }
        }
    }
    if by_keys.is_empty() {
        return Err(AicError::PerfDatabase("no GDP rows loaded".into()));
    }
    Ok(GdpGrids {
        by_keys: prepare_nodes(by_keys),
    })
}

/// KDA uses `[batch][seq]` for context and verify and `[batch]` for generation.
fn load_kda_parquet(sources: &[PerfSource]) -> Result<KdaGrids, AicError> {
    let mut by_keys: BTreeMap<KdaKey, Node> = BTreeMap::new();
    let mut any_source = false;
    for source in sources {
        let path = source.path();
        if !path.exists() {
            continue;
        }
        any_source = true;
        let reader = PerfReader::open(path)?;
        let kernel_source_col = reader.col("kernel_source")?;
        let phase_col = reader.col("phase")?;
        let batch_size_col = reader.col("batch_size")?;
        let seq_len_col = reader.col("seq_len")?;
        let d_model_col = reader.col("d_model")?;
        let d_conv_col = reader.col("d_conv")?;
        let num_k_heads_col = reader.col("num_k_heads")?;
        let head_k_dim_col = reader.col("head_k_dim")?;
        let num_v_heads_col = reader.col("num_v_heads")?;
        let head_v_dim_col = reader.col("head_v_dim")?;
        let latency_col = reader.col("latency")?;
        let power_col = reader.col_optional("power");
        let ks_col = reader.col_optional("kernel_source");
        for row in reader.rows()? {
            let row = row?;
            if !kernel_source_ok(source.kernel_sources(), ks_col, &row)? {
                continue;
            }
            let phase = row.str_owned(phase_col)?;
            let key = KdaKey {
                kernel_source: row.str_owned(kernel_source_col)?,
                phase: phase.clone(),
                d_model: row.u32(d_model_col)?,
                d_conv: row.u32(d_conv_col)?,
                num_k_heads: row.u32(num_k_heads_col)?,
                head_k_dim: row.u32(head_k_dim_col)?,
                num_v_heads: row.u32(num_v_heads_col)?,
                head_v_dim: row.u32(head_v_dim_col)?,
            };
            // First-wins parity with Python `load_kda_data`, extended across
            // shared-layer sources (earlier source wins): context AND verify
            // leaves at `[batch][seq]`, generation leaves at `[batch]`.
            let node = by_keys.entry(key).or_insert_with(Node::branch);
            let batch = row.u32(batch_size_col)?;
            let latency = row.f64(latency_col)?;
            let power = row.f64_optional(power_col)?.unwrap_or(0.0);
            let leaf = LeafValue::with_power(latency, power);
            if phase == "context" || phase == "verify" {
                insert_first_wins(node, &[batch, row.u32(seq_len_col)?], leaf);
            } else {
                insert_first_wins(node, &[batch], leaf);
            }
        }
    }
    if !any_source || by_keys.is_empty() {
        return Err(AicError::PerfDatabase(format!(
            "no KDA rows loaded from {} source(s) (first: {})",
            sources.len(),
            sources
                .first()
                .map(|s| s.path().display().to_string())
                .unwrap_or_default()
        )));
    }
    Ok(KdaGrids {
        by_keys: prepare_nodes(by_keys),
    })
}

fn missing(table: &str, data_root: &Path, descriptor: String) -> AicError {
    AicError::PerfDatabase(format!(
        "{table} data missing for {descriptor} at {}",
        data_root.display()
    ))
}

fn clone_err(err: &AicError) -> AicError {
    match err {
        AicError::InvalidPerfData(msg) => AicError::InvalidPerfData(msg.clone()),
        _ => AicError::PerfDatabase(err.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::system_spec::SystemSpec;

    fn data_root(rel: &str) -> PathBuf {
        crate::test_systems::path("data").join(rel)
    }

    fn h100_sxm_mem_bw() -> f64 {
        let yaml = crate::test_systems::path("h100_sxm.yaml");
        SystemSpec::load(&yaml)
            .expect("h100_sxm.yaml must parse")
            .gpu
            .mem_bw
    }

    fn dummy_sol(_b: f64, _s: f64) -> f64 {
        1.0
    }

    #[test]
    fn gdp_parquet_uses_exact_geometry_and_verify_width() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let tmp = tempfile::tempdir().unwrap();
        write_parquet(
            &tmp.path().join("gdp_perf.parquet"),
            &[
                Col::Str("kernel_source", vec!["gdp_decode", "gdp_decode"]),
                Col::Str("phase", vec!["verify", "verify"]),
                Col::I64("batch_size", vec![2, 2]),
                Col::I64("seq_len", vec![0, 0]),
                Col::I64("verify_width", vec![2, 4]),
                Col::Bool("write_intermediate_state", vec![true, true]),
                Col::I64("d_model", vec![5632, 5632]),
                Col::I64("d_conv", vec![4, 4]),
                Col::I64("num_heads", vec![40, 40]),
                Col::I64("num_groups", vec![40, 40]),
                Col::I64("head_v_dim", vec![64, 64]),
                Col::I64("head_k_dim", vec![128, 128]),
                Col::I64("num_householder", vec![3, 3]),
                Col::F64("latency", vec![1.0, 3.0]),
            ],
        );
        let table = StateSpaceTable::new(tmp.path().to_path_buf(), "trtllm", "1.0");
        let mut op = crate::operators::GdpOp {
            name: "gdp".into(),
            scale_factor: 1.0,
            kernel_source: "gdp_decode".into(),
            phase: "verify".into(),
            d_model: 5632,
            d_conv: 4,
            num_heads: 40,
            num_groups: 40,
            head_v_dim: 64,
            head_k_dim: 128,
            num_householder: 3,
            verify_width: 3,
            write_intermediate_state: true,
        };
        assert!(table.gdp_has_kernel("gdp_decode", "verify", true).unwrap());
        assert!(!table.gdp_has_kernel("gdp_decode", "verify", false).unwrap());
        assert_eq!(table.query_gdp(&op, 2, 3, &dummy_sol).unwrap().latency, 2.0);
        op.write_intermediate_state = false;
        assert!(matches!(
            table.query_gdp(&op, 2, 3, &dummy_sol),
            Err(AicError::PerfDatabase(_))
        ));
        op.write_intermediate_state = true;
        op.num_heads = 20;
        assert!(matches!(
            table.query_gdp(&op, 2, 3, &dummy_sol),
            Err(AicError::PerfDatabase(_))
        ));
    }

    #[test]
    fn gdp_verify_requires_intermediate_identity() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let tmp = tempfile::tempdir().unwrap();
        write_parquet(
            &tmp.path().join("gdp_perf.parquet"),
            &[
                Col::Str("kernel_source", vec!["gdp_decode"]),
                Col::Str("phase", vec!["verify"]),
                Col::I64("batch_size", vec![1]),
                Col::I64("seq_len", vec![0]),
                Col::I64("verify_width", vec![2]),
                Col::I64("d_model", vec![5632]),
                Col::I64("d_conv", vec![4]),
                Col::I64("num_heads", vec![40]),
                Col::I64("num_groups", vec![40]),
                Col::I64("head_v_dim", vec![64]),
                Col::I64("head_k_dim", vec![128]),
                Col::I64("num_householder", vec![3]),
                Col::F64("latency", vec![1.0]),
            ],
        );
        let table = StateSpaceTable::new(tmp.path().to_path_buf(), "trtllm", "1.0");
        assert!(matches!(
            table.gdp_has_kernel("gdp_decode", "verify", true),
            Err(AicError::InvalidPerfData(_))
        ));
        assert!(matches!(
            table.gdp_has_kernel("gdp_decode", "verify", true),
            Err(AicError::InvalidPerfData(_))
        ));
    }

    #[test]
    fn gdp_nonverify_missing_intermediate_defaults_false() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let tmp = tempfile::tempdir().unwrap();
        write_parquet(
            &tmp.path().join("gdp_perf.parquet"),
            &[
                Col::Str("kernel_source", vec!["gdp_decode"]),
                Col::Str("phase", vec!["generation"]),
                Col::I64("batch_size", vec![1]),
                Col::I64("seq_len", vec![0]),
                Col::I64("d_model", vec![5632]),
                Col::I64("d_conv", vec![4]),
                Col::I64("num_heads", vec![40]),
                Col::I64("num_groups", vec![40]),
                Col::I64("head_v_dim", vec![64]),
                Col::I64("head_k_dim", vec![128]),
                Col::I64("num_householder", vec![3]),
                Col::F64("latency", vec![1.0]),
            ],
        );
        let table = StateSpaceTable::new(tmp.path().to_path_buf(), "trtllm", "1.0");
        assert!(
            table
                .gdp_has_kernel("gdp_decode", "generation", false)
                .unwrap()
        );
        assert!(
            !table
                .gdp_has_kernel("gdp_decode", "generation", true)
                .unwrap()
        );
    }

    #[test]
    fn first_wins_keeps_existing_leaf_at_mixed_depth() {
        let first = LeafValue::latency_only(1.0);
        let mut node = Node::branch();
        insert_first_wins(&mut node, &[4], first);
        insert_first_wins(&mut node, &[4, 8], LeafValue::latency_only(2.0));

        let Node::Branch(root) = node else {
            panic!("expected root branch");
        };
        match root.get(&4) {
            Some(Node::Leaf(actual)) => assert_eq!(*actual, first),
            other => panic!("expected first leaf, got {other:?}"),
        }
    }

    /// In-memory GDN table over one fixed model shape (d_model=5120,
    /// heads 16/128, v-dim 128), varying only `(kernel_source, phase,
    /// num_v_heads)`. Context rows land at `[batch=1][seq=1024]`, generation
    /// rows at `[batch=1]`, matching the loader's leaf layout — queries below
    /// hit those coordinates exactly, so engine RAW returns the stored value.
    fn in_memory_gdn_table(
        backend: &str,
        version: &str,
        rows: &[(&str, &str, u32, f64)],
    ) -> StateSpaceTable {
        let ranked: Vec<_> = rows
            .iter()
            .map(|&(kernel_source, phase, num_v_heads, latency)| {
                (kernel_source, phase, num_v_heads, latency, 0)
            })
            .collect();
        in_memory_gdn_table_ranked(backend, version, &ranked)
    }

    /// Like `in_memory_gdn_table`, with the source rank `load_gdn_parquet`
    /// records per row (0 = the requested version's own table, higher =
    /// shared-layer donors in resolver order).
    fn in_memory_gdn_table_ranked(
        backend: &str,
        version: &str,
        rows: &[(&str, &str, u32, f64, usize)],
    ) -> StateSpaceTable {
        let table = StateSpaceTable::new(PathBuf::from("test-data"), backend, version);
        assert!(table.gdn.set(Ok(in_memory_gdn_grids(rows))).is_ok());
        table
    }

    /// Builds the grids the way `load_gdn_parquet` does: sources are folded
    /// in rank order, first source wins per leaf and per key rank.
    fn in_memory_gdn_grids(rows: &[(&str, &str, u32, f64, usize)]) -> GdnGrids {
        let mut rows = rows.to_vec();
        rows.sort_by_key(|row| row.4);
        let mut by_keys: BTreeMap<GdnKey, Node> = BTreeMap::new();
        let mut source_rank: BTreeMap<GdnKey, usize> = BTreeMap::new();
        for (kernel_source, phase, num_v_heads, latency, rank) in rows {
            // These in-memory fixtures model typed tables: the FlashInfer
            // decode lane is BF16 state, every other recurrence FP32.
            let dtype = if kernel_source == "flashinfer_gated_delta_rule_decode" {
                "bfloat16"
            } else {
                "float32"
            };
            let key = GdnKey {
                kernel_source: kernel_source.to_string(),
                mamba_ssm_dtype: gdn_state_dtype_key(kernel_source, dtype).unwrap(),
                phase: phase.to_string(),
                d_model: 5120,
                d_conv: 4,
                num_k_heads: 16,
                head_k_dim: 128,
                num_v_heads,
                head_v_dim: 128,
            };
            source_rank.entry(key.clone()).or_insert(rank);
            let node = by_keys.entry(key).or_insert_with(Node::branch);
            let leaf = LeafValue::latency_only(latency);
            if phase == "generation" {
                insert_first_wins(node, &[1], leaf);
            } else {
                insert_first_wins(node, &[1, 1024], leaf);
            }
        }
        GdnGrids {
            by_keys: prepare_nodes(by_keys),
            source_rank,
        }
    }

    fn query_gdn_test_shape(
        table: &StateSpaceTable,
        kernel_source: &str,
        phase: &str,
        num_v_heads: u32,
    ) -> Option<f64> {
        // Default state dtype (every bundled Qwen3.5/3.6 config pins
        // float32); the flashinfer-lane tests below pass "bfloat16"
        // explicitly via query_gdn_test_shape_with_dtype.
        query_gdn_test_shape_with_dtype(table, kernel_source, phase, num_v_heads, "float32")
    }

    fn query_gdn_test_shape_with_dtype(
        table: &StateSpaceTable,
        kernel_source: &str,
        phase: &str,
        num_v_heads: u32,
        mamba_ssm_dtype: &str,
    ) -> Option<f64> {
        query_gdn_result(table, kernel_source, phase, num_v_heads, mamba_ssm_dtype).unwrap()
    }

    /// `Ok(None)` is a miss; the ambiguity tests read the error.
    fn query_gdn_result(
        table: &StateSpaceTable,
        kernel_source: &str,
        phase: &str,
        num_v_heads: u32,
        mamba_ssm_dtype: &str,
    ) -> Result<Option<f64>, AicError> {
        table
            .query_gdn(
                kernel_source,
                phase,
                1,
                1024,
                5120,
                4,
                16,
                128,
                num_v_heads,
                128,
                mamba_ssm_dtype,
                None,
                &dummy_sol,
            )
            .map(|v| v.map(|v| v.latency))
    }

    #[test]
    fn vllm_024_gdn_resolves_context_and_generation_physical_aliases() {
        for source in [
            "chunk_gated_delta_rule_flashinfer",
            "chunk_gated_delta_rule_triton",
            "chunk_gated_delta_rule_cutedsl",
        ] {
            let table = in_memory_gdn_table("vllm", "0.24.0", &[(source, "context", 48, 2.0)]);
            assert_eq!(
                query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
                2.0
            );
        }

        let table = in_memory_gdn_table(
            "vllm",
            "0.24.0",
            &[(
                "fused_recurrent_gated_delta_rule_packed_decode",
                "generation",
                48,
                3.0,
            )],
        );
        assert_eq!(
            query_gdn_test_shape(
                &table,
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48,
            )
            .unwrap(),
            3.0
        );
    }

    #[test]
    fn gdn_causal_conv_rows_are_state_dtype_independent() {
        let table = in_memory_gdn_table(
            "sglang",
            "0.5.14",
            &[
                ("causal_conv1d_fn", "context", 48, 2.0),
                ("causal_conv1d_update", "generation", 48, 3.0),
            ],
        );
        for dtype in ["bfloat16", "float16"] {
            assert_eq!(
                query_gdn_test_shape_with_dtype(&table, "causal_conv1d_fn", "context", 48, dtype,)
                    .unwrap(),
                2.0
            );
            assert_eq!(
                query_gdn_test_shape_with_dtype(
                    &table,
                    "causal_conv1d_update",
                    "generation",
                    48,
                    dtype,
                )
                .unwrap(),
                3.0
            );
        }
    }

    #[test]
    fn gdn_context_scan_rows_require_fp32_state() {
        let table = in_memory_gdn_table(
            "sglang",
            "0.5.14",
            &[("chunk_gated_delta_rule", "context", 48, 2.0)],
        );
        assert_eq!(
            query_gdn_test_shape_with_dtype(
                &table,
                "chunk_gated_delta_rule",
                "context",
                48,
                "float32"
            )
            .unwrap(),
            2.0
        );
        for dtype in ["bfloat16", "float16"] {
            assert!(
                query_gdn_test_shape_with_dtype(
                    &table,
                    "chunk_gated_delta_rule",
                    "context",
                    48,
                    dtype
                )
                .is_none()
            );
        }
    }

    #[test]
    fn vllm_024_gdn_own_physical_lane_wins_over_logical_lane() {
        // The logical lane can hold cross-backend donor rows after the
        // shared-layer merge; the own physical lane must beat it.
        let table = in_memory_gdn_table(
            "vllm",
            "0.24.0",
            &[
                ("chunk_gated_delta_rule", "context", 48, 1.0),
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            2.0
        );
    }

    #[test]
    fn gdn_physical_aliases_are_version_gated() {
        for (backend, version) in [("vllm", "0.22.0"), ("vllm", "0.23.0"), ("sglang", "0.24.0")] {
            let table = in_memory_gdn_table(
                backend,
                version,
                &[("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0)],
            );
            assert!(
                query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).is_none()
            );
        }
        // TRT-LLM rc20 and SGLang 0.5.14 persisted the logical names: a
        // FlashInfer / fused-conv label in their tables could only be a donor.
        let table = in_memory_gdn_table(
            "trtllm",
            "1.3.0rc20",
            &[("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0)],
        );
        assert!(query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).is_none());
        let table = in_memory_gdn_table(
            "sglang",
            "0.5.14",
            &[(
                "fused_qkvzba_causal_conv1d_update_contiguous",
                "generation",
                48,
                2.0,
            )],
        );
        assert!(query_gdn_test_shape(&table, "causal_conv1d_update", "generation", 48).is_none());
    }

    #[test]
    fn gdn_alias_profile_follows_pep440_floors() {
        use GdnAliasProfile::{None, SglangPhysical, TrtllmPhysical, VllmPhysical};
        for (backend, version, expected) in [
            ("vllm", "0.22.0", None),
            ("vllm", "0.24.0", VllmPhysical),
            ("vllm", "0.27.1", VllmPhysical),
            ("vllm", "0.30.0", VllmPhysical),
            ("vllm", "0.31.0", VllmPhysical),
            ("trtllm", "1.3.0rc20", None),
            ("trtllm", "1.3.0rc29", TrtllmPhysical),
            ("trtllm", "1.3.0", TrtllmPhysical),
            ("sglang", "0.5.14", None),
            ("sglang", "0.5.20", None),
            ("sglang", "0.5.21", SglangPhysical),
            ("vllm", "next", None),
            ("nccl", "2.30.7", None),
        ] {
            assert_eq!(
                GdnAliasProfile::for_backend_version(backend, version),
                expected,
                "{backend} {version}"
            );
        }
    }

    #[test]
    fn vllm_0300_gdn_resolves_physical_aliases_like_0240() {
        // The 2026-10 campaign tables (0.30.0) and the GLM-5.3-Flash drop
        // (0.31.0, no gdn table of its own -> 0.30.0 fallback) persist the
        // same physical labels as 0.24.0; a version whitelist would silently
        // send the model's context scan to SOL.
        for version in ["0.30.0", "0.31.0"] {
            let table = in_memory_gdn_table(
                "vllm",
                version,
                &[
                    ("chunk_gated_delta_rule", "context", 48, 1.0),
                    ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0),
                    (
                        "fused_recurrent_gated_delta_rule_packed_decode",
                        "generation",
                        48,
                        3.0,
                    ),
                ],
            );
            assert_eq!(
                query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
                2.0,
                "{version}"
            );
            assert_eq!(
                query_gdn_test_shape(
                    &table,
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    48
                )
                .unwrap(),
                3.0,
                "{version}"
            );
        }
    }

    #[test]
    fn trtllm_rc29_gdn_resolves_flashinfer_aliases_over_donor_logical_rows() {
        let table = in_memory_gdn_table(
            "trtllm",
            "1.3.0rc29",
            &[
                ("chunk_gated_delta_rule", "context", 48, 1.0),
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0),
                (
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    48,
                    1.0,
                ),
                (
                    "fused_sigmoid_gating_delta_rule_update_flashinfer",
                    "generation",
                    48,
                    3.0,
                ),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            2.0
        );
        assert_eq!(
            query_gdn_test_shape(
                &table,
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48
            )
            .unwrap(),
            3.0
        );
    }

    #[test]
    fn sglang_0521_gdn_conv_update_resolves_fused_alias_for_any_state_dtype() {
        let table = in_memory_gdn_table(
            "sglang",
            "0.5.21",
            &[
                ("causal_conv1d_update", "generation", 48, 1.0),
                (
                    "fused_qkvzba_causal_conv1d_update_contiguous",
                    "generation",
                    48,
                    3.0,
                ),
            ],
        );
        for dtype in ["float32", "bfloat16"] {
            assert_eq!(
                query_gdn_test_shape_with_dtype(
                    &table,
                    "causal_conv1d_update",
                    "generation",
                    48,
                    dtype
                )
                .unwrap(),
                3.0,
                "{dtype}"
            );
        }
        // The context convolution and the fp32 context scan keep their logical rows.
        let table = in_memory_gdn_table(
            "sglang",
            "0.5.21",
            &[
                ("causal_conv1d_fn", "context", 48, 2.0),
                ("chunk_gated_delta_rule", "context", 48, 4.0),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "causal_conv1d_fn", "context", 48).unwrap(),
            2.0
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            4.0
        );
    }

    #[test]
    fn vllm_0271_gdn_own_physical_lane_wins_over_logical_donor_lane() {
        let table = in_memory_gdn_table(
            "vllm",
            "0.27.1",
            &[
                ("chunk_gated_delta_rule", "context", 48, 1.0),
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            2.0
        );
    }

    #[test]
    fn vllm_024_gdn_ambiguous_exact_aliases_error() {
        // The logical-lane row must not mask the ambiguity between physical lanes.
        let table = in_memory_gdn_table(
            "vllm",
            "0.24.0",
            &[
                ("chunk_gated_delta_rule", "context", 48, 1.0),
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0),
                ("chunk_gated_delta_rule_triton", "context", 48, 3.0),
            ],
        );
        match query_gdn_result(&table, "chunk_gated_delta_rule", "context", 48, "float32") {
            Err(AicError::PerfDatabase(message)) => {
                assert!(message.contains("ambiguous GDN physical kernels"));
                assert!(message.contains("chunk_gated_delta_rule_flashinfer"));
                assert!(message.contains("chunk_gated_delta_rule_triton"));
            }
            other => panic!("expected an explicit ambiguity error, got {other:?}"),
        }
    }

    #[test]
    fn gdn_donor_physical_label_does_not_make_the_own_label_ambiguous() {
        // RTX PRO 6000 vLLM 0.24.0 collected the Triton context scan; the
        // shared layer adds TRT-LLM rc29's FlashInfer label (and 0.30.0's).
        // Both are vLLM physical labels, but only the own one is this
        // version's measurement (PR #517 review, simone-chen).
        let table = in_memory_gdn_table_ranked(
            "vllm",
            "0.24.0",
            &[
                ("chunk_gated_delta_rule_triton", "context", 48, 3.0, 0),
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0, 1),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            3.0
        );
        // 0.30.0 collected FlashInfer; the 0.24.0 Triton rows are a donor.
        let table = in_memory_gdn_table_ranked(
            "vllm",
            "0.30.0",
            &[
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0, 0),
                ("chunk_gated_delta_rule_triton", "context", 48, 3.0, 2),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            2.0
        );
        // With no own row, the earliest donor serves; two labels from that
        // same donor are still ambiguous.
        let table = in_memory_gdn_table_ranked(
            "vllm",
            "0.30.0",
            &[
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0, 1),
                ("chunk_gated_delta_rule_triton", "context", 48, 3.0, 2),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            2.0
        );
        let table = in_memory_gdn_table_ranked(
            "vllm",
            "0.30.0",
            &[
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0, 1),
                ("chunk_gated_delta_rule_triton", "context", 48, 3.0, 1),
            ],
        );
        assert!(matches!(
            query_gdn_result(&table, "chunk_gated_delta_rule", "context", 48, "float32"),
            Err(AicError::PerfDatabase(message)) if message.contains("ambiguous GDN physical kernels")
        ));
    }

    #[test]
    fn gdn_own_logical_row_beats_a_donor_physical_label() {
        // L40S TRT-LLM rc29 persisted the logical context scan; a FlashInfer
        // label reachable only through a donor must not replace it.
        let table = in_memory_gdn_table_ranked(
            "trtllm",
            "1.3.0rc29",
            &[
                ("chunk_gated_delta_rule", "context", 48, 1.0, 0),
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0, 1),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            1.0
        );
        // Ambiguity between donor labels is irrelevant when the own logical
        // row exists.
        let table = in_memory_gdn_table_ranked(
            "vllm",
            "0.30.0",
            &[
                ("chunk_gated_delta_rule", "context", 48, 1.0, 0),
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0, 1),
                ("chunk_gated_delta_rule_triton", "context", 48, 3.0, 1),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            1.0
        );
        // A donor's logical rows still lose to the own physical label.
        let table = in_memory_gdn_table_ranked(
            "vllm",
            "0.30.0",
            &[
                ("chunk_gated_delta_rule", "context", 48, 1.0, 1),
                ("chunk_gated_delta_rule_flashinfer", "context", 48, 2.0, 0),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            2.0
        );
    }

    #[test]
    fn trtllm_rc29_gdn_resolves_the_triton_decode_recurrence() {
        // L40S / RTX PRO 6000 rc29 persist the Triton recurrence.
        let table = in_memory_gdn_table_ranked(
            "trtllm",
            "1.3.0rc29",
            &[
                (
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    48,
                    1.0,
                    1,
                ),
                (
                    "fused_sigmoid_gating_delta_rule_update_triton",
                    "generation",
                    48,
                    3.0,
                    0,
                ),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(
                &table,
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48
            )
            .unwrap(),
            3.0
        );
    }

    #[test]
    fn sglang_0521_gdn_resolves_the_hopper_flashinfer_context_scan() {
        // H100 / H200 SGLang 0.5.21 default the FP32 context scan to
        // FlashInfer and persist it under its own label.
        let table = sglang_lane_table(
            "0.5.21",
            Some(H100),
            &[
                ("chunk_gated_delta_rule", "context", "float32", 1.0),
                (
                    "flashinfer_chunk_gated_delta_rule",
                    "context",
                    "float32",
                    2.0,
                ),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).unwrap(),
            2.0
        );
        // SGLang 0.5.14 has no FlashInfer prefill default: its default lane
        // never reads that label.
        let table = sglang_lane_table(
            "0.5.14",
            Some(H100),
            &[(
                "flashinfer_chunk_gated_delta_rule",
                "context",
                "float32",
                2.0,
            )],
        );
        assert!(query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).is_none());
    }

    #[test]
    fn vllm_024_gdn_alias_has_no_nearest_shape_fallback() {
        let table = in_memory_gdn_table(
            "vllm",
            "0.24.0",
            &[("chunk_gated_delta_rule_flashinfer", "context", 32, 2.0)],
        );
        assert!(query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).is_none());
    }

    #[test]
    fn vllm_024_gdn_does_not_borrow_nearest_shape_within_logical_source() {
        // Exact geometry only: nearest-num_v_heads rows are never returned as
        // silicon (mirrors the Python twin test).
        let table = in_memory_gdn_table(
            "vllm",
            "0.24.0",
            &[
                ("chunk_gated_delta_rule_flashinfer", "context", 32, 2.0),
                ("chunk_gated_delta_rule", "context", 16, 4.0),
                ("chunk_gated_delta_rule", "context", 64, 5.0),
            ],
        );
        assert!(query_gdn_test_shape(&table, "chunk_gated_delta_rule", "context", 48).is_none());
    }

    /// Like `in_memory_gdn_table`, but threads an explicit `sm_version`
    /// through `StateSpaceTable::with_sources` -- needed to exercise the
    /// capability-major-10 sglang GDN flashinfer-lane branch below
    /// (`in_memory_gdn_table`'s `StateSpaceTable::new` always passes
    /// `sm_version=None`, so it can't reach that branch).
    fn in_memory_gdn_table_with_sm(
        backend: &str,
        version: &str,
        sm_version: Option<u32>,
        rows: &[(&str, &str, u32, f64)],
    ) -> StateSpaceTable {
        let ranked: Vec<_> = rows
            .iter()
            .map(|&(kernel_source, phase, num_v_heads, latency)| {
                (kernel_source, phase, num_v_heads, latency, 0)
            })
            .collect();
        let table = StateSpaceTable::with_sources(
            PathBuf::from("test-data"),
            backend,
            version,
            sm_version,
            None,
            &SourceResolver::fixed(PerfDbSources::default()),
        )
        .expect("fixed-map resolution is infallible");
        assert!(table.gdn.set(Ok(in_memory_gdn_grids(&ranked))).is_ok());
        table
    }

    #[test]
    fn sglang_sm100_gdn_prefers_flashinfer_decode_lane_for_bf16_state() {
        // Serving predicate (server_args.py:4884-4915 @ pinned v0.5.14):
        // capability major exactly 10 AND mamba_ssm_dtype == "bfloat16".
        let table = in_memory_gdn_table_with_sm(
            "sglang",
            "0.5.14",
            Some(103),
            &[
                (
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    48,
                    4.0,
                ),
                ("flashinfer_gated_delta_rule_decode", "generation", 48, 2.1),
            ],
        );
        assert_eq!(
            query_gdn_test_shape_with_dtype(
                &table,
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48,
                "bfloat16"
            )
            .unwrap(),
            2.1
        );
    }

    #[test]
    fn sglang_sm100_gdn_keeps_fla_lane_for_fp32_state_even_if_flashinfer_present() {
        // Every bundled Qwen3.5/3.6 config pins mamba_ssm_dtype=float32;
        // serving auto-selects FlashInfer only for bfloat16 state, so the
        // default query must resolve the fla lane's own row even when this
        // explicit fixture includes a FlashInfer row at the same shape.
        let table = in_memory_gdn_table_with_sm(
            "sglang",
            "0.5.14",
            Some(103),
            &[
                (
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    48,
                    4.0,
                ),
                ("flashinfer_gated_delta_rule_decode", "generation", 48, 2.1),
            ],
        );
        assert_eq!(
            query_gdn_test_shape(
                &table,
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48
            )
            .unwrap(),
            4.0
        );
    }

    #[test]
    fn sglang_sm120_gdn_uses_fla_rows_only_for_fp32_state() {
        // Untyped FLA rows were collected with FP32 recurrent state. SM120
        // never selects the SM-major-10 FlashInfer exception, so non-FP32
        // state must miss instead of consuming those rows.
        let table = in_memory_gdn_table_with_sm(
            "sglang",
            "0.5.14",
            Some(120),
            &[
                (
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    48,
                    4.0,
                ),
                ("flashinfer_gated_delta_rule_decode", "generation", 48, 2.1),
            ],
        );
        assert_eq!(
            query_gdn_test_shape_with_dtype(
                &table,
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48,
                "float32"
            )
            .unwrap(),
            4.0
        );
        for dtype in ["bfloat16", "float16"] {
            assert!(
                query_gdn_test_shape_with_dtype(
                    &table,
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    48,
                    dtype
                )
                .is_none()
            );
        }
    }

    #[test]
    fn sglang_sm100_gdn_misses_when_required_flashinfer_alias_is_absent() {
        // This explicit fixture contains no FlashInfer row. A BF16 query must
        // miss instead of falling through to the untyped FLA row.
        let table = in_memory_gdn_table_with_sm(
            "sglang",
            "0.5.14",
            Some(103),
            &[(
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48,
                4.0,
            )],
        );
        assert!(
            query_gdn_test_shape_with_dtype(
                &table,
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48,
                "bfloat16"
            )
            .is_none()
        );
    }

    #[test]
    fn sglang_sm90_gdn_uses_fla_rows_only_for_fp32_state() {
        // Hopper never selects the FlashInfer exception. FP32 keeps the
        // collected FLA row; non-FP32 state must miss even if an unrelated
        // FlashInfer row is present.
        let table = in_memory_gdn_table_with_sm(
            "sglang",
            "0.5.10",
            Some(90),
            &[
                (
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    48,
                    4.0,
                ),
                ("flashinfer_gated_delta_rule_decode", "generation", 48, 2.1),
            ],
        );
        assert_eq!(
            query_gdn_test_shape_with_dtype(
                &table,
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48,
                "float32"
            )
            .unwrap(),
            4.0
        );
        for dtype in ["bfloat16", "float16"] {
            assert!(
                query_gdn_test_shape_with_dtype(
                    &table,
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    48,
                    dtype
                )
                .is_none()
            );
        }
    }

    // --- SGLang GDN kernel lanes (`linear_attention_{prefill,decode}_backend`) ---

    /// H100 SXM: SM 90, 80 GiB, so SGLang's default chunk is 8192 tokens.
    const H100: (u32, u64) = (90, 80 << 30);
    /// B200: SM 100, 180 GiB, so the default chunk is 16384 tokens, above the
    /// SM10 FlashInfer prefill bound of 8192.
    const B200: (u32, u64) = (100, 180 << 30);

    /// A typed in-memory SGLang table on `(sm_version, mem_capacity)` with the
    /// `in_memory_gdn_table` shape (num_v_heads 48, head dims 128): each row
    /// is `(label, phase, state dtype, latency)`.
    fn sglang_lane_table(
        version: &str,
        system: Option<(u32, u64)>,
        rows: &[(&str, &str, &str, f64)],
    ) -> StateSpaceTable {
        let table = StateSpaceTable::with_sources(
            PathBuf::from("test-data"),
            "sglang",
            version,
            system.map(|(sm, _)| sm),
            system.map(|(_, mem)| mem),
            &SourceResolver::fixed(PerfDbSources::default()),
        )
        .expect("fixed-map resolution is infallible");
        let mut by_keys: BTreeMap<GdnKey, Node> = BTreeMap::new();
        let mut source_rank = BTreeMap::new();
        for &(kernel_source, phase, dtype, latency) in rows {
            let key = GdnKey {
                kernel_source: kernel_source.to_string(),
                mamba_ssm_dtype: gdn_state_dtype_key(kernel_source, dtype).unwrap(),
                phase: phase.to_string(),
                d_model: 5120,
                d_conv: 4,
                num_k_heads: 16,
                head_k_dim: 128,
                num_v_heads: 48,
                head_v_dim: 128,
            };
            source_rank.insert(key.clone(), 0);
            let node = by_keys.entry(key).or_insert_with(Node::branch);
            let path: &[u32] = if phase == "generation" {
                &[1]
            } else {
                &[1, 1024]
            };
            insert_first_wins(node, path, LeafValue::latency_only(latency));
        }
        let grids = GdnGrids {
            by_keys: prepare_nodes(by_keys),
            source_rank,
        };
        assert!(table.gdn.set(Ok(grids)).is_ok());
        table
    }

    /// Query the lane-dependent kernel of `phase` (the context scan or the
    /// decode recurrence) with an explicit lane or SGLang's default.
    fn query_lane(
        table: &StateSpaceTable,
        phase: &str,
        dtype: &str,
        lane: Option<&str>,
    ) -> Result<Option<f64>, AicError> {
        let kernel = if phase == "context" {
            "chunk_gated_delta_rule"
        } else {
            "fused_sigmoid_gating_delta_rule_update"
        };
        table
            .query_gdn(
                kernel, phase, 1, 1024, 5120, 4, 16, 128, 48, 128, dtype, lane, &dummy_sol,
            )
            .map(|v| v.map(|v| v.latency))
    }

    #[test]
    fn sglang_default_chunk_follows_the_memory_table() {
        // memory_hook.py:89-180 @ v0.5.23, thresholds in MiB.
        for (gib, chunk) in [
            (16, 2048),
            (24, 4096),
            (48, 4096),
            (80, 8192),
            (141, 8192),
            (159, 8192),
            (160, 16384),
            (180, 16384),
            (284, 16384),
        ] {
            assert_eq!(
                sglang_default_chunked_prefill_size(gib << 30),
                chunk,
                "{gib} GiB"
            );
        }
    }

    #[test]
    fn sglang_hopper_fp32_prefill_defaults_to_the_flashinfer_label_only() {
        // SM90, FP32 state, head dims 128, chunk 8192 <= 32768: FlashInfer,
        // even though the Triton (logical) rows exist at the same shape.
        let both = sglang_lane_table(
            "0.5.21",
            Some(H100),
            &[
                ("chunk_gated_delta_rule", "context", "float32", 1.0),
                (
                    "flashinfer_chunk_gated_delta_rule",
                    "context",
                    "float32",
                    2.0,
                ),
            ],
        );
        assert_eq!(
            both.gdn_lane("context", None, "float32", 128, 128).unwrap(),
            Some(GdnLane::FlashInfer)
        );
        assert_eq!(
            query_lane(&both, "context", "float32", None).unwrap(),
            Some(2.0)
        );
        // Without the FlashInfer rows the default lane misses; the Triton rows
        // measure another kernel and are never substituted.
        let triton_only = sglang_lane_table(
            "0.5.23",
            Some(H100),
            &[("chunk_gated_delta_rule", "context", "float32", 1.0)],
        );
        assert_eq!(
            query_lane(&triton_only, "context", "float32", None).unwrap(),
            None
        );
        assert!(
            !triton_only
                .gdn_has_kernel(
                    "chunk_gated_delta_rule",
                    "context",
                    "float32",
                    None,
                    128,
                    128
                )
                .unwrap()
        );
        // The explicit Triton lane reads them.
        assert_eq!(
            query_lane(&triton_only, "context", "float32", Some("triton")).unwrap(),
            Some(1.0)
        );
        assert!(
            triton_only
                .gdn_has_kernel(
                    "chunk_gated_delta_rule",
                    "context",
                    "float32",
                    Some("triton"),
                    128,
                    128
                )
                .unwrap()
        );
    }

    #[test]
    fn sglang_blackwell_prefill_defaults_to_triton_despite_flashinfer_rows() {
        // The case the removed row-presence preference got wrong: SM10 with a
        // BF16 state runs FlashInfer only at a chunk <= 8192, and B200's
        // default chunk is 16384.
        let table = sglang_lane_table(
            "0.5.23",
            Some(B200),
            &[
                ("chunk_gated_delta_rule", "context", "bfloat16", 1.0),
                (
                    "flashinfer_chunk_gated_delta_rule",
                    "context",
                    "bfloat16",
                    2.0,
                ),
            ],
        );
        assert_eq!(
            query_lane(&table, "context", "bfloat16", None).unwrap(),
            Some(1.0)
        );
        assert_eq!(
            query_lane(&table, "context", "bfloat16", Some("flashinfer")).unwrap(),
            Some(2.0)
        );
        // A smaller SM10 part whose default chunk is 8192 does default to
        // FlashInfer with a BF16 state, but never with an FP32 one.
        let small = sglang_lane_table(
            "0.5.23",
            Some((100, 96 << 30)),
            &[
                ("chunk_gated_delta_rule", "context", "bfloat16", 1.0),
                (
                    "flashinfer_chunk_gated_delta_rule",
                    "context",
                    "bfloat16",
                    2.0,
                ),
                ("chunk_gated_delta_rule", "context", "float32", 3.0),
                (
                    "flashinfer_chunk_gated_delta_rule",
                    "context",
                    "float32",
                    4.0,
                ),
            ],
        );
        assert_eq!(
            query_lane(&small, "context", "bfloat16", None).unwrap(),
            Some(2.0)
        );
        assert_eq!(
            query_lane(&small, "context", "float32", None).unwrap(),
            Some(3.0)
        );
    }

    #[test]
    fn sglang_prefill_default_gates_on_version_platform_and_head_dims() {
        let rows = [
            ("chunk_gated_delta_rule", "context", "float32", 1.0),
            (
                "flashinfer_chunk_gated_delta_rule",
                "context",
                "float32",
                2.0,
            ),
        ];
        // SGLang < 0.5.21 has no FlashInfer prefill default.
        let old = sglang_lane_table("0.5.14", Some(H100), &rows);
        assert_eq!(
            query_lane(&old, "context", "float32", None).unwrap(),
            Some(1.0)
        );
        assert_eq!(
            query_lane(&old, "context", "float32", Some("flashinfer")).unwrap(),
            Some(2.0)
        );
        // SM120, a system without an SM version, a BF16 state on SM90 and a
        // head dim other than 128 keep Triton.
        for system in [Some((120, 96u64 << 30)), None] {
            let table = sglang_lane_table("0.5.23", system, &rows);
            assert_eq!(
                query_lane(&table, "context", "float32", None).unwrap(),
                Some(1.0)
            );
        }
        let hopper = sglang_lane_table("0.5.23", Some(H100), &rows);
        assert_eq!(
            hopper
                .gdn_lane("context", None, "bfloat16", 128, 128)
                .unwrap(),
            Some(GdnLane::Triton)
        );
        assert_eq!(
            hopper
                .gdn_lane("context", None, "float32", 128, 256)
                .unwrap(),
            Some(GdnLane::Triton)
        );
        // Every SGLang default chunk is within SM9's 32768-token bound, so a
        // Hopper system without the GPU memory still resolves FlashInfer.
        let no_memory = |sm| {
            StateSpaceTable::with_sources(
                PathBuf::from("test-data"),
                "sglang",
                "0.5.23",
                Some(sm),
                None,
                &SourceResolver::fixed(PerfDbSources::default()),
            )
            .unwrap()
        };
        assert_eq!(
            no_memory(90)
                .gdn_lane("context", None, "float32", 128, 128)
                .unwrap(),
            Some(GdnLane::FlashInfer)
        );
        // SM10's 8192-token bound makes the default depend on the memory.
        let blackwell = no_memory(100);
        let error = blackwell
            .gdn_lane("context", None, "bfloat16", 128, 128)
            .unwrap_err();
        assert!(error.to_string().contains("gpu.mem_capacity"), "{error}");
        assert_eq!(
            blackwell
                .gdn_lane("context", Some("triton"), "bfloat16", 128, 128)
                .unwrap(),
            Some(GdnLane::Triton)
        );
        // Without a BF16 state the SM10 default is Triton whatever the chunk.
        assert_eq!(
            blackwell
                .gdn_lane("context", None, "float32", 128, 128)
                .unwrap(),
            Some(GdnLane::Triton)
        );
    }

    #[test]
    fn sglang_decode_lanes_read_only_their_label_at_the_state_dtype() {
        let table = sglang_lane_table(
            "0.5.23",
            Some(B200),
            &[
                (
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    "bfloat16",
                    1.0,
                ),
                (
                    "flashinfer_gated_delta_rule_decode",
                    "generation",
                    "bfloat16",
                    2.0,
                ),
            ],
        );
        // SM10 with a BF16 state defaults to FlashInfer; explicit Triton
        // reads the logical BF16 rows, never the FlashInfer ones.
        assert_eq!(
            query_lane(&table, "generation", "bfloat16", None).unwrap(),
            Some(2.0)
        );
        assert_eq!(
            query_lane(&table, "generation", "bfloat16", Some("triton")).unwrap(),
            Some(1.0)
        );
        let flashinfer_only = sglang_lane_table(
            "0.5.23",
            Some(B200),
            &[(
                "flashinfer_gated_delta_rule_decode",
                "generation",
                "bfloat16",
                2.0,
            )],
        );
        assert_eq!(
            query_lane(&flashinfer_only, "generation", "bfloat16", Some("triton")).unwrap(),
            None
        );
        assert!(
            !flashinfer_only
                .gdn_has_kernel(
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    "bfloat16",
                    Some("triton"),
                    128,
                    128
                )
                .unwrap()
        );
        // SGLang refuses an explicit FlashInfer decode with a non-BF16 state
        // on SM100+; so does every lookup and readiness probe.
        for dtype in ["float32", "float16"] {
            let error = query_lane(&table, "generation", dtype, Some("flashinfer")).unwrap_err();
            assert!(matches!(error, AicError::InvalidEngineConfig(_)), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("requires mamba_ssm_dtype bfloat16")
            );
            assert!(
                table
                    .gdn_has_kernel(
                        "fused_sigmoid_gating_delta_rule_update",
                        "generation",
                        dtype,
                        Some("flashinfer"),
                        128,
                        128
                    )
                    .is_err()
            );
        }
    }

    #[test]
    fn sglang_hopper_explicit_flashinfer_decode_reads_fp32_flashinfer_rows() {
        // SM90 FP32 FlashInfer decode (the gather/scatter lane collected
        // under an explicit --linear-attn-decode-backend flashinfer).
        let table = sglang_lane_table(
            "0.5.23",
            Some(H100),
            &[
                (
                    "fused_sigmoid_gating_delta_rule_update",
                    "generation",
                    "float32",
                    1.0,
                ),
                (
                    "flashinfer_gated_delta_rule_decode",
                    "generation",
                    "float32",
                    2.0,
                ),
            ],
        );
        assert_eq!(
            query_lane(&table, "generation", "float32", None).unwrap(),
            Some(1.0)
        );
        assert_eq!(
            query_lane(&table, "generation", "float32", Some("flashinfer")).unwrap(),
            Some(2.0)
        );
        // The FlashInfer label is read at the op's state dtype only.
        assert_eq!(
            query_lane(&table, "generation", "bfloat16", Some("flashinfer")).unwrap(),
            None
        );
    }

    #[test]
    fn sglang_convolutions_ignore_the_lane() {
        let table = sglang_lane_table(
            "0.5.23",
            Some(H100),
            &[
                ("causal_conv1d_fn", "context", "float32", 1.0),
                ("causal_conv1d_update", "generation", "float32", 2.0),
                (
                    "fused_qkvzba_causal_conv1d_update_contiguous",
                    "generation",
                    "float32",
                    3.0,
                ),
            ],
        );
        let sol = |_: f64, _: f64| 1.0;
        for lane in [None, Some("triton"), Some("flashinfer")] {
            let conv = table
                .query_gdn(
                    "causal_conv1d_fn",
                    "context",
                    1,
                    1024,
                    5120,
                    4,
                    16,
                    128,
                    48,
                    128,
                    "float32",
                    lane,
                    &sol,
                )
                .unwrap()
                .map(|v| v.latency);
            assert_eq!(conv, Some(1.0), "{lane:?}");
            // The fused decode convolution alias stays the 0.5.21+ resolution.
            let update = table
                .query_gdn(
                    "causal_conv1d_update",
                    "generation",
                    1,
                    1,
                    5120,
                    4,
                    16,
                    128,
                    48,
                    128,
                    "float32",
                    lane,
                    &sol,
                )
                .unwrap()
                .map(|v| v.latency);
            assert_eq!(update, Some(3.0), "{lane:?}");
        }
    }

    #[test]
    fn explicit_lanes_are_validated_and_sglang_only() {
        let sglang = sglang_lane_table("0.5.23", Some(H100), &[]);
        let error = sglang
            .gdn_lane("context", Some("cutedsl"), "float32", 128, 128)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unsupported linear_attention_prefill_backend \"cutedsl\""),
            "{error}"
        );
        for backend in ["vllm", "trtllm"] {
            let table = StateSpaceTable::new(PathBuf::from("test-data"), backend, "1.0");
            assert_eq!(
                table
                    .gdn_lane("generation", None, "float32", 128, 128)
                    .unwrap(),
                None
            );
            let error = table
                .gdn_lane("generation", Some("triton"), "float32", 128, 128)
                .unwrap_err();
            assert_eq!(
                error.to_string(),
                "invalid engine config: linear_attention_decode_backend requires backend=sglang"
            );
        }
        assert!(validate_linear_attention_backend("f", None, false).is_ok());
        assert!(validate_linear_attention_backend("f", Some("flashinfer"), true).is_ok());
        assert!(validate_linear_attention_backend("f", Some("triton"), false).is_err());
        assert!(validate_linear_attention_backend("f", Some("Triton"), true).is_err());
    }

    /// In-memory KDA table over one fixed model shape (d_model=4096, heads
    /// 16/128, v-dim 128). Verify rows land at `[batch=1][seq=4]` (seq is the
    /// draft-token count), generation rows at `[batch=1]`.
    fn in_memory_kda_table(rows: &[(&str, &str, u32, f64)]) -> StateSpaceTable {
        let mut by_keys: BTreeMap<KdaKey, Node> = BTreeMap::new();
        for &(kernel_source, phase, num_v_heads, latency) in rows {
            let key = KdaKey {
                kernel_source: kernel_source.to_string(),
                phase: phase.to_string(),
                d_model: 4096,
                d_conv: 4,
                num_k_heads: 16,
                head_k_dim: 128,
                num_v_heads,
                head_v_dim: 128,
            };
            let node = by_keys.entry(key).or_insert_with(Node::branch);
            let leaf = LeafValue::latency_only(latency);
            if phase == "generation" {
                insert_first_wins(node, &[1], leaf);
            } else {
                insert_first_wins(node, &[1, 4], leaf);
            }
        }
        let table = StateSpaceTable::new(PathBuf::from("test-data"), "sglang", "0.5.14");
        assert!(
            table
                .kda
                .set(Ok(KdaGrids {
                    by_keys: prepare_nodes(by_keys),
                }))
                .is_ok()
        );
        table
    }

    fn query_kda_test_shape(
        table: &StateSpaceTable,
        kernel_source: &str,
        phase: &str,
        num_v_heads: u32,
    ) -> Option<f64> {
        table
            .query_kda(
                kernel_source,
                phase,
                1,
                4,
                4096,
                4,
                16,
                128,
                num_v_heads,
                128,
                &dummy_sol,
            )
            .unwrap()
            .map(|v| v.latency)
    }

    #[test]
    fn kda_verify_is_a_two_axis_grid_and_generation_one_axis() {
        let table = in_memory_kda_table(&[
            ("fused_sigmoid_gating_delta_rule_update", "verify", 16, 2.5),
            ("fused_recurrent_kda_packed_decode", "generation", 16, 1.5),
        ]);
        // Verify resolves at [batch=1][seq=draft_tokens=4].
        assert_eq!(
            query_kda_test_shape(
                &table,
                "fused_sigmoid_gating_delta_rule_update",
                "verify",
                16
            )
            .unwrap(),
            2.5
        );
        // Generation resolves on the 1-axis batch curve (seq feeds SOL only).
        assert_eq!(
            query_kda_test_shape(
                &table,
                "fused_recurrent_kda_packed_decode",
                "generation",
                16
            )
            .unwrap(),
            1.5
        );
    }

    #[test]
    fn kda_nearest_shard_fallback_has_no_alias_sources() {
        // Same logical source, other num_v_heads shards: nearest wins.
        let table = in_memory_kda_table(&[
            ("chunk_kda", "context", 8, 4.0),
            ("chunk_kda", "context", 32, 5.0),
        ]);
        assert_eq!(
            query_kda_test_shape(&table, "chunk_kda", "context", 24).unwrap(),
            5.0
        );
        // Unlike GDN, a physical vLLM kernel name is NOT aliased at lookup:
        // querying the logical name against physical-only rows must miss
        // (the SOL byte model in the operator handles those names instead).
        let table = in_memory_kda_table(&[("chunk_kda_with_fused_gate", "context", 16, 2.0)]);
        assert!(query_kda_test_shape(&table, "chunk_kda", "context", 16).is_none());
    }

    #[test]
    fn state_space_loaders_smoke() {
        // GDN data exists on vLLM b200 (Nemotron-H slice); Mamba2 may not.
        let root = data_root("b200_sxm/vllm/0.24.0");
        let table = StateSpaceTable::new(root, "vllm", "0.24.0");
        // Just verify loader doesn't panic on missing-key path; we don't
        // assert a specific value here.
        let _ = table
            .query_gdn(
                "causal_conv1d_fn",
                "prefill",
                1,
                1024,
                4096,
                4,
                16,
                128,
                32,
                128,
                "float32",
                None,
                &dummy_sol,
            )
            .err();
    }

    #[test]
    fn gdn_table_finds_qwen35_27b_conv1d_update() {
        let root = data_root("b200_sxm/vllm/0.24.0");
        let table = StateSpaceTable::new(root, "vllm", "0.24.0");
        let r = table.query_gdn(
            "causal_conv1d_update",
            "generation",
            1,
            1,
            5120,
            4,
            16,
            128,
            48,
            128,
            "float32",
            None,
            &dummy_sol,
        );
        eprintln!("query: {r:?}");
        assert!(r.is_ok(), "expected silicon lookup to succeed: {r:?}");
        let latency = r.unwrap().unwrap().latency;
        assert!(latency > 0.0, "non-zero latency: {latency}");
        eprintln!("latency: {latency}");
    }

    /// Values generated from Python v2 on the same tables
    /// (`db.query_gdn` / `db.query_mamba2` via `get_database(...)`, default
    /// SILICON mode; the shared layer was verified to contribute no rows to
    /// these slices, so both engines see identical data; the KDA oracle
    /// below was generated against `get_database(..., shared_layer=False)`
    /// to match this table's single-source view). Covers, per table:
    /// exact hit, in-range interpolation, and beyond-range util-hold (which
    /// exercises the SOL closure). SOL closures replicate the operators'
    /// `sol_latency_ms` for the queried kernels. Latencies compared at the
    /// table/db layer — Python applies no extra factors there (the op-layer
    /// `scale_factor` sits above `db.query_*`).
    // NOTE(shared-layer merge): oracle generated pre-shared-layer; regenerate
    // if this fails (the multi-source loaders may now merge sibling/shared
    // rows into these curves).
    #[test]
    fn gdn_energy_matches_python_oracle() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let tmp = tempfile::tempdir().expect("tmpdir");
        write_parquet(
            &tmp.path().join("gdn_perf.parquet"),
            &[
                Col::Str("kernel_source", vec!["causal_conv1d_fn"; 2]),
                Col::Str("phase", vec!["context", "context"]),
                Col::I64("batch_size", vec![1, 1]),
                Col::I64("seq_len", vec![1024, 2048]),
                Col::I64("d_model", vec![2048, 2048]),
                Col::I64("d_conv", vec![4, 4]),
                Col::I64("num_k_heads", vec![16, 16]),
                Col::I64("head_k_dim", vec![128, 128]),
                Col::I64("num_v_heads", vec![32, 32]),
                Col::I64("head_v_dim", vec![128, 128]),
                Col::F64("latency", vec![1.0, 3.0]),
                Col::F64("power", vec![100.0, 200.0]),
            ],
        );
        let table = StateSpaceTable::new(tmp.path().to_path_buf(), "vllm", "1.0");
        let v = table
            .query_gdn(
                "causal_conv1d_fn",
                "context",
                1,
                1536,
                2048,
                4,
                16,
                128,
                32,
                128,
                "float32",
                None,
                &dummy_sol,
            )
            .unwrap()
            .unwrap();
        assert!((v.latency - 2.0).abs() < 1e-9, "latency {}", v.latency);
        assert!(
            (v.energy - 300.0).abs() < 1e-9 * 300.0,
            "energy {}",
            v.energy
        );
    }

    fn in_memory_mamba2_table(
        backend: &str,
        version: &str,
        rows: &[(&str, f64)],
    ) -> StateSpaceTable {
        let mut by_keys: BTreeMap<Mamba2Key, Node> = BTreeMap::new();
        for &(kernel_source, latency) in rows {
            let key = Mamba2Key {
                kernel_source: kernel_source.to_string(),
                phase: "context".to_string(),
                d_model: 8192,
                d_state: 128,
                d_conv: 4,
                nheads: 128,
                head_dim: 64,
                n_groups: 8,
                chunk_size: 256,
            };
            let node = by_keys.entry(key).or_insert_with(Node::branch);
            insert_first_wins(node, &[1, 1024], LeafValue::latency_only(latency));
        }
        let table = StateSpaceTable::new(PathBuf::from("test-data"), backend, version);
        assert!(
            table
                .mamba2
                .set(Ok(Mamba2Grids {
                    by_keys: prepare_nodes(by_keys),
                }))
                .is_ok()
        );
        table
    }

    fn query_mamba2_conv(table: &StateSpaceTable) -> Option<f64> {
        let dummy_sol = |_: f64, _: f64| 1.0;
        table
            .query_mamba2(
                "causal_conv1d_fn",
                "context",
                1,
                1024,
                8192,
                128,
                4,
                128,
                64,
                8,
                256,
                &dummy_sol,
            )
            .unwrap()
            .map(|v| v.latency)
    }

    #[test]
    fn trtllm_rc29_mamba2_context_conv_resolves_token_major_over_donor_logical_rows() {
        let table = in_memory_mamba2_table(
            "trtllm",
            "1.3.0rc29",
            &[
                ("causal_conv1d_fn", 1.0),
                ("causal_conv1d_fn_token_major", 2.0),
            ],
        );
        assert_eq!(query_mamba2_conv(&table).unwrap(), 2.0);
        // rc20 persisted the logical name: no alias, the logical row serves.
        let table = in_memory_mamba2_table(
            "trtllm",
            "1.3.0rc20",
            &[
                ("causal_conv1d_fn", 1.0),
                ("causal_conv1d_fn_token_major", 2.0),
            ],
        );
        assert_eq!(query_mamba2_conv(&table).unwrap(), 1.0);
        // Without any matching row the query still misses (SOL at the operator).
        let table =
            in_memory_mamba2_table("trtllm", "1.3.0rc29", &[("mamba_chunk_scan_combined", 3.0)]);
        assert_eq!(query_mamba2_conv(&table), None);
    }

    fn in_memory_mamba2_decode_table(
        backend: &str,
        version: &str,
        rows: &[(&str, f64)],
    ) -> StateSpaceTable {
        let mut by_keys: BTreeMap<Mamba2Key, Node> = BTreeMap::new();
        for &(kernel_source, latency) in rows {
            let key = Mamba2Key {
                kernel_source: kernel_source.to_string(),
                phase: "generation".to_string(),
                d_model: 8192,
                d_state: 128,
                d_conv: 4,
                nheads: 128,
                head_dim: 64,
                n_groups: 8,
                chunk_size: 256,
            };
            let node = by_keys.entry(key).or_insert_with(Node::branch);
            insert_first_wins(node, &[1], LeafValue::latency_only(latency));
        }
        let table = StateSpaceTable::new(PathBuf::from("test-data"), backend, version);
        assert!(
            table
                .mamba2
                .set(Ok(Mamba2Grids {
                    by_keys: prepare_nodes(by_keys),
                }))
                .is_ok()
        );
        table
    }

    fn query_mamba2_update(table: &StateSpaceTable) -> Option<f64> {
        let dummy_sol = |_: f64, _: f64| 1.0;
        table
            .query_mamba2(
                "selective_state_update",
                "generation",
                1,
                1,
                8192,
                128,
                4,
                128,
                64,
                8,
                256,
                &dummy_sol,
            )
            .unwrap()
            .map(|v| v.latency)
    }

    #[test]
    fn trtllm_rc29_mamba2_decode_update_resolves_flashinfer_then_triton_labels() {
        let table = in_memory_mamba2_decode_table(
            "trtllm",
            "1.3.0rc29",
            &[
                ("selective_state_update", 1.0),
                ("selective_state_update_flashinfer", 2.0),
                ("selective_state_update_triton", 3.0),
            ],
        );
        assert_eq!(query_mamba2_update(&table).unwrap(), 2.0);
        let table = in_memory_mamba2_decode_table(
            "trtllm",
            "1.3.0rc29",
            &[("selective_state_update_triton", 3.0)],
        );
        assert_eq!(query_mamba2_update(&table).unwrap(), 3.0);
        // Without a physical row the merged logical lane still serves.
        let table = in_memory_mamba2_decode_table(
            "trtllm",
            "1.3.0rc29",
            &[("selective_state_update", 1.0)],
        );
        assert_eq!(query_mamba2_update(&table).unwrap(), 1.0);
        // rc20 persisted no FlashInfer label: no alias, a physical-only table misses (SOL at the
        // operator).
        let table = in_memory_mamba2_decode_table(
            "trtllm",
            "1.3.0rc20",
            &[("selective_state_update_flashinfer", 2.0)],
        );
        assert_eq!(query_mamba2_update(&table), None);
    }

    /// One Mamba2 shape written through the parquet loader: a context row at
    /// `[batch=2][seq=512]` and a decode row at `[batch=2]`. Each query hits
    /// its stored coordinate, so Grid RAW returns the stored fixture value
    /// itself; `dummy_sol` returns 1.0, which would mark an analytic estimate.
    #[test]
    fn mamba2_decode_rows_resolve_like_context_rows() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let tmp = tempfile::tempdir().expect("tmpdir");
        write_parquet(
            &tmp.path().join("mamba2_perf.parquet"),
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
        let table = StateSpaceTable::new(tmp.path().to_path_buf(), "test", "1.0");
        let query = |kernel_source: &str, phase: &str, seq_len: u32| {
            table
                .query_mamba2(
                    kernel_source,
                    phase,
                    2,
                    seq_len,
                    1024,
                    64,
                    4,
                    16,
                    64,
                    4,
                    128,
                    &dummy_sol,
                )
                .unwrap()
                .map(|v| v.latency)
        };
        // The context path keeps resolving on its 2-axis grid.
        assert_eq!(query("causal_conv1d_fn", "context", 512).unwrap(), 0.5);
        // Decode resolves on the 1-axis batch curve; its seq feeds SOL only.
        assert_eq!(
            query("causal_conv1d_update", "generation", 1024).unwrap(),
            0.25
        );
    }

    fn query_mamba2_conv_shape(
        table: &StateSpaceTable,
        d_model: u32,
        nheads: u32,
        n_groups: u32,
    ) -> Option<f64> {
        let dummy_sol = |_: f64, _: f64| 1.0;
        table
            .query_mamba2(
                "causal_conv1d_fn",
                "context",
                1,
                1024,
                d_model,
                128,
                4,
                nheads,
                64,
                n_groups,
                256,
                &dummy_sol,
            )
            .unwrap()
            .map(|v| v.latency)
    }

    /// The in-memory table holds one full-layer row (d_model 8192, 128 heads,
    /// 8 groups). A TP 2 shard of that layer (64 heads, 4 groups) has no row and
    /// must not be priced with the full-layer row.
    #[test]
    fn mamba2_same_d_model_row_is_not_substituted_for_a_per_shard_shape() {
        let table = in_memory_mamba2_table("trtllm", "1.3.0rc20", &[("causal_conv1d_fn", 1.0)]);
        assert_eq!(query_mamba2_conv_shape(&table, 8192, 128, 8).unwrap(), 1.0);
        assert_eq!(query_mamba2_conv_shape(&table, 8192, 64, 4), None);
    }

    #[test]
    fn mamba2_rc29_alias_rows_are_not_substituted_for_a_per_shard_shape() {
        let table = in_memory_mamba2_table(
            "trtllm",
            "1.3.0rc29",
            &[
                ("causal_conv1d_fn", 1.0),
                ("causal_conv1d_fn_token_major", 2.0),
            ],
        );
        assert_eq!(query_mamba2_conv_shape(&table, 8192, 128, 8).unwrap(), 2.0);
        assert_eq!(query_mamba2_conv_shape(&table, 8192, 64, 4), None);
    }

    /// Packaged TRT-LLM rows hold the TP 1 geometry of each model. The TP 1
    /// query of nvidia/Nemotron-H-56B-Base-8K hits; its TP 8 shard misses.
    #[test]
    fn mamba2_packaged_table_hits_tp1_shape_and_rejects_per_shard_shape() {
        let table = StateSpaceTable::new(
            data_root("b200_sxm/linear_attention/trtllm/1.3.0rc29"),
            "trtllm",
            "1.3.0rc29",
        );
        let dummy_sol = |_: f64, _: f64| 1.0;
        let query = |nheads: u32, n_groups: u32| {
            table.query_mamba2(
                "causal_conv1d_fn",
                "context",
                1,
                1024,
                8192,
                256,
                4,
                nheads,
                64,
                n_groups,
                128,
                &dummy_sol,
            )
        };
        assert!(query(256, 8).unwrap().is_some_and(|v| v.latency > 0.0));
        assert_eq!(query(32, 1).unwrap(), None);
    }

    #[test]
    fn mamba2_has_kernel_resolves_the_rc29_decode_alias_and_reports_empty_tables() {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let table = in_memory_mamba2_decode_table(
            "trtllm",
            "1.3.0rc29",
            &[("selective_state_update_flashinfer", 2.0)],
        );
        assert!(
            table
                .mamba2_has_kernel("selective_state_update", "generation")
                .unwrap()
        );
        assert!(
            !table
                .mamba2_has_kernel("causal_conv1d_update", "generation")
                .unwrap()
        );
        assert!(
            !table
                .mamba2_has_kernel("selective_state_update", "context")
                .unwrap()
        );
        // rc20 has no decode alias: the physical label alone does not cover the logical kernel.
        let table = in_memory_mamba2_decode_table(
            "trtllm",
            "1.3.0rc20",
            &[("selective_state_update_flashinfer", 2.0)],
        );
        assert!(
            !table
                .mamba2_has_kernel("selective_state_update", "generation")
                .unwrap()
        );
        // An absent table and an empty table both answer `false`, not an error.
        let tmp = tempfile::tempdir().expect("tmpdir");
        let table = StateSpaceTable::new(tmp.path().to_path_buf(), "vllm", "0.24.0");
        assert!(
            !table
                .mamba2_has_kernel("causal_conv1d_fn", "context")
                .unwrap()
        );
        write_parquet(
            &tmp.path().join("mamba2_perf.parquet"),
            &[
                Col::Str("kernel_source", vec![]),
                Col::Str("phase", vec![]),
                Col::I64("batch_size", vec![]),
                Col::I64("seq_len", vec![]),
                Col::I64("d_model", vec![]),
                Col::I64("d_state", vec![]),
                Col::I64("d_conv", vec![]),
                Col::I64("nheads", vec![]),
                Col::I64("head_dim", vec![]),
                Col::I64("n_groups", vec![]),
                Col::I64("chunk_size", vec![]),
                Col::F64("latency", vec![]),
            ],
        );
        let table = StateSpaceTable::new(tmp.path().to_path_buf(), "vllm", "0.24.0");
        assert!(
            !table
                .mamba2_has_kernel("causal_conv1d_fn", "context")
                .unwrap()
        );
    }

    fn write_typed_gdn_fixture(
        path: &Path,
        kernel: &'static str,
        dtypes: Option<Vec<&'static str>>,
    ) {
        use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
        let n = dtypes.as_ref().map_or(1, Vec::len);
        let mut columns = vec![
            Col::Str("kernel_source", vec![kernel; n]),
            Col::Str("phase", vec!["generation"; n]),
            Col::I64("batch_size", vec![1; n]),
            Col::I64("seq_len", vec![1; n]),
            Col::I64("d_model", vec![2560; n]),
            Col::I64("d_conv", vec![4; n]),
            Col::I64("num_k_heads", vec![16; n]),
            Col::I64("head_k_dim", vec![128; n]),
            Col::I64("num_v_heads", vec![48; n]),
            Col::I64("head_v_dim", vec![128; n]),
            Col::F64("latency", (1..=n).map(|v| v as f64).collect()),
            Col::F64("power", vec![100.0; n]),
        ];
        if let Some(dtypes) = dtypes {
            columns.push(Col::Str("mamba_ssm_dtype", dtypes));
        }
        write_parquet(path, &columns);
    }

    fn query_typed_gdn(table: &StateSpaceTable, kernel: &str, dtype: &str) -> Option<f64> {
        let sol = |_: f64, _: f64| 1.0;
        table
            .query_gdn(
                kernel,
                "generation",
                1,
                1,
                2560,
                4,
                16,
                128,
                48,
                128,
                dtype,
                None,
                &sol,
            )
            .unwrap()
            .map(|leaf| leaf.latency)
    }

    #[test]
    fn untyped_flashinfer_decode_rows_stay_on_the_bf16_lane() {
        // Packaged SGLang tables carry FlashInfer decode rows without the
        // state-dtype column; that kernel only ever ran a BF16 state.
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("gdn_perf.parquet");
        write_typed_gdn_fixture(&path, "flashinfer_gated_delta_rule_decode", None);
        let table = StateSpaceTable::with_sources(
            tmp.path().to_path_buf(),
            "sglang",
            "0.5.17",
            Some(100),
            None,
            &SourceResolver::fixed(PerfDbSources::default()),
        )
        .unwrap();
        assert!(
            table
                .gdn
                .set(load_gdn_parquet(&[PerfSource(path, None)]))
                .is_ok()
        );
        let kernel = "fused_sigmoid_gating_delta_rule_update";
        assert_eq!(query_typed_gdn(&table, kernel, "bfloat16"), Some(1.0));
        assert!(
            table
                .gdn_has_kernel(kernel, "generation", "bfloat16", None, 128, 128)
                .unwrap()
        );
        assert_eq!(query_typed_gdn(&table, kernel, "float32"), None);
    }

    #[test]
    fn gdn_persisted_state_dtype_separates_recurrence_and_keeps_legacy_fp32() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("gdn_perf.parquet");
        let kernel = "fused_sigmoid_gating_delta_rule_update";
        write_typed_gdn_fixture(&path, kernel, Some(vec!["bfloat16", "float32", "float16"]));
        let table = StateSpaceTable::new(tmp.path().to_path_buf(), "sglang", "test");
        for (dtype, latency) in [("bfloat16", 1.0), ("float32", 2.0), ("float16", 3.0)] {
            assert_eq!(query_typed_gdn(&table, kernel, dtype), Some(latency));
            assert!(
                table
                    .gdn_has_kernel(kernel, "generation", dtype, None, 128, 128)
                    .unwrap()
            );
        }
        // The legacy raw view stays FP32: typed BF16 rows never enter it.
        let view = super::super::table_view::view_gdn(&[PerfSource(path.clone(), None)])
            .unwrap()
            .unwrap();
        fn latencies(node: &super::super::table_view::ViewNode) -> Vec<f64> {
            use super::super::table_view::{ViewNode, ViewValue};
            match node {
                ViewNode::Branch(entries) => entries
                    .iter()
                    .flat_map(|(_, node)| latencies(node))
                    .collect(),
                ViewNode::Leaf(fields) => fields
                    .iter()
                    .filter_map(|(key, value)| match (key, value) {
                        (&"latency", ViewValue::F64(value)) => Some(*value),
                        _ => None,
                    })
                    .collect(),
            }
        }
        assert_eq!(latencies(&view), vec![2.0]);
        // Rows without the column are the historical FP32 collections.
        write_typed_gdn_fixture(&path, kernel, None);
        let legacy = StateSpaceTable::new(tmp.path().to_path_buf(), "sglang", "test");
        assert_eq!(query_typed_gdn(&legacy, kernel, "float32"), Some(1.0));
        assert_eq!(query_typed_gdn(&legacy, kernel, "bfloat16"), None);
        assert!(
            !legacy
                .gdn_has_kernel(kernel, "generation", "bfloat16", None, 128, 128)
                .unwrap()
        );
        // Convolution rows serve every state dtype.
        write_typed_gdn_fixture(&path, "causal_conv1d_update", Some(vec!["bfloat16"]));
        let conv = StateSpaceTable::new(tmp.path().to_path_buf(), "sglang", "test");
        assert_eq!(
            query_typed_gdn(&conv, "causal_conv1d_update", "float32"),
            Some(1.0)
        );
        // A present but invalid dtype fails closed: the load errors and
        // readiness reports the invalid data instead of reading it as no rows.
        write_typed_gdn_fixture(&path, kernel, Some(vec!["int8"]));
        let bad = StateSpaceTable::new(tmp.path().to_path_buf(), "sglang", "test");
        let sol = |_: f64, _: f64| 1.0;
        assert!(
            bad.query_gdn(
                kernel,
                "generation",
                1,
                1,
                2560,
                4,
                16,
                128,
                48,
                128,
                "float32",
                None,
                &sol
            )
            .is_err()
        );
        assert!(matches!(
            bad.gdn_has_kernel(kernel, "generation", "float32", None, 128, 128),
            Err(AicError::InvalidPerfData(_))
        ));
    }

    #[test]
    fn gdn_has_kernel_resolves_profile_aliases_and_the_bf16_flashinfer_lane() {
        // vLLM >= 0.24.0 persists the context scan under physical labels.
        let table = in_memory_gdn_table(
            "vllm",
            "0.24.0",
            &[("chunk_gated_delta_rule_triton", "context", 32, 1.0)],
        );
        assert!(
            table
                .gdn_has_kernel(
                    "chunk_gated_delta_rule",
                    "context",
                    "float32",
                    None,
                    128,
                    128
                )
                .unwrap()
        );
        assert!(
            !table
                .gdn_has_kernel("causal_conv1d_fn", "context", "float32", None, 128, 128)
                .unwrap()
        );
        assert!(
            !table
                .gdn_has_kernel(
                    "chunk_gated_delta_rule",
                    "generation",
                    "float32",
                    None,
                    128,
                    128
                )
                .unwrap()
        );
        // The state dtype is part of the persisted key: FP32 rows never
        // cover a BF16-state recurrence.
        assert!(
            !table
                .gdn_has_kernel(
                    "chunk_gated_delta_rule",
                    "context",
                    "bfloat16",
                    None,
                    128,
                    128
                )
                .unwrap()
        );
        // On that lane the BF16 decode recurrence needs its own FlashInfer rows; FP32 and the
        // other versions keep the logical row.
        let fla_only = in_memory_gdn_table_with_sm(
            "sglang",
            "0.5.14",
            Some(103),
            &[(
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48,
                4.0,
            )],
        );
        let kernel = "fused_sigmoid_gating_delta_rule_update";
        assert!(
            !fla_only
                .gdn_has_kernel(kernel, "generation", "bfloat16", None, 128, 128)
                .unwrap()
        );
        assert!(
            fla_only
                .gdn_has_kernel(kernel, "generation", "float32", None, 128, 128)
                .unwrap()
        );
        let flashinfer_only = in_memory_gdn_table_with_sm(
            "sglang",
            "0.5.14",
            Some(103),
            &[("flashinfer_gated_delta_rule_decode", "generation", 48, 2.1)],
        );
        assert!(
            flashinfer_only
                .gdn_has_kernel(kernel, "generation", "bfloat16", None, 128, 128)
                .unwrap()
        );
        assert!(
            !flashinfer_only
                .gdn_has_kernel(kernel, "generation", "float32", None, 128, 128)
                .unwrap()
        );
        let sm120 = in_memory_gdn_table_with_sm(
            "sglang",
            "0.5.14",
            Some(120),
            &[(
                "fused_sigmoid_gating_delta_rule_update",
                "generation",
                48,
                4.0,
            )],
        );
        // Off the FlashInfer lane a BF16-state recurrence still needs typed
        // BF16 rows: FP32 measurements never cover it.
        assert!(
            !sm120
                .gdn_has_kernel(kernel, "generation", "bfloat16", None, 128, 128)
                .unwrap()
        );
        // No table at all answers `false`.
        let tmp = tempfile::tempdir().expect("tmpdir");
        let absent = StateSpaceTable::new(tmp.path().to_path_buf(), "vllm", "0.24.0");
        assert!(
            !absent
                .gdn_has_kernel("causal_conv1d_fn", "context", "float32", None, 128, 128)
                .unwrap()
        );
    }

    #[test]
    fn kda_has_kernel_accepts_fused_verify_and_fused_decode_routes() {
        let table = in_memory_kda_table(&[("chunk_kda", "context", 16, 1.0)]);
        assert!(table.kda_has_kernel("chunk_kda", "context").unwrap());
        assert!(
            !table
                .kda_has_kernel("causal_conv1d_fn_qkv3", "context")
                .unwrap()
        );
        assert!(!table.kda_has_kernel("chunk_kda", "generation").unwrap());
        // Fused DSPARK verify rows cover the recurrence and the conv update, verify phase only.
        let fused_verify =
            in_memory_kda_table(&[("fused_kda_decode_mtp_dspark", "verify", 16, 2.5)]);
        for kernel in [
            "fused_sigmoid_gating_delta_rule_update",
            "causal_conv1d_update",
        ] {
            assert!(
                fused_verify.kda_has_kernel(kernel, "verify").unwrap(),
                "{kernel}"
            );
            assert!(
                !fused_verify.kda_has_kernel(kernel, "generation").unwrap(),
                "{kernel}"
            );
        }
        assert!(!fused_verify.kda_has_kernel("chunk_kda", "verify").unwrap());
        // Fused decode rows cover the packed decode recurrence and the conv update, generation only.
        let fused_decode = in_memory_kda_table(&[("kda_fused_decode", "generation", 12, 1.5)]);
        for kernel in ["fused_recurrent_kda_packed_decode", "causal_conv1d_update"] {
            assert!(
                fused_decode.kda_has_kernel(kernel, "generation").unwrap(),
                "{kernel}"
            );
            assert!(
                !fused_decode.kda_has_kernel(kernel, "verify").unwrap(),
                "{kernel}"
            );
        }
        assert!(
            !fused_decode
                .kda_has_kernel("fused_kda_decode", "generation")
                .unwrap()
        );
        // No table at all answers `false`.
        let tmp = tempfile::tempdir().expect("tmpdir");
        let absent = StateSpaceTable::new(tmp.path().to_path_buf(), "sglang", "0.5.14");
        assert!(!absent.kda_has_kernel("chunk_kda", "context").unwrap());
    }

    /// An SGLang 0.5.23 table on `sm_version` holding verify rows of the
    /// Qwen3.8-Flash-Next TP-`tp` shard (d_model 2560, 16 key and 48 value
    /// heads of 128 over `tp`, d_conv 4). Each row is
    /// `(label, state dtype, requests, draft_tokens, latency)`, inserted in
    /// order (first wins, as in `load_gdn_parquet`).
    fn sglang_verify_table(
        sm_version: u32,
        tp: u32,
        rows: &[(&str, &str, u32, u32, f64)],
    ) -> StateSpaceTable {
        let table = StateSpaceTable::with_sources(
            PathBuf::from("test-data"),
            "sglang",
            "0.5.23",
            Some(sm_version),
            Some(180 << 30),
            &SourceResolver::fixed(PerfDbSources::default()),
        )
        .expect("fixed-map resolution is infallible");
        let mut by_keys: BTreeMap<GdnKey, Node> = BTreeMap::new();
        let mut source_rank = BTreeMap::new();
        for &(label, dtype, requests, draft_tokens, latency) in rows {
            let key = GdnKey {
                kernel_source: label.to_string(),
                mamba_ssm_dtype: gdn_row_dtype_key(label, "verify", dtype).unwrap(),
                phase: "verify".to_string(),
                d_model: 2560,
                d_conv: 4,
                num_k_heads: 16 / tp,
                head_k_dim: 128,
                num_v_heads: 48 / tp,
                head_v_dim: 128,
            };
            source_rank.insert(key.clone(), 0);
            let node = by_keys.entry(key).or_insert_with(Node::branch);
            insert_first_wins(
                node,
                &[requests, draft_tokens],
                LeafValue::latency_only(latency),
            );
        }
        let grids = GdnGrids {
            by_keys: prepare_nodes(by_keys),
            source_rank,
        };
        assert!(table.gdn.set(Ok(grids)).is_ok());
        table
    }

    /// The verify selectors of one serving configuration:
    /// `(decode lane, verify lane, ReplaySSM)`.
    type VerifyFlags<'a> = (Option<&'a str>, Option<&'a str>, bool);

    fn verify_kernels(
        table: &StateSpaceTable,
        kernel: &str,
        dtype: &str,
        (decode, verify, replayssm): VerifyFlags<'_>,
        tp: u32,
    ) -> Result<Option<GdnVerifyKernels>, AicError> {
        table.gdn_verify_kernels(
            kernel,
            verify,
            replayssm,
            decode,
            None,
            dtype,
            16 / tp,
            128,
            48 / tp,
            128,
        )
    }

    fn query_verify(
        table: &StateSpaceTable,
        kernel: &str,
        dtype: &str,
        flags: VerifyFlags<'_>,
        tp: u32,
        requests: u32,
        draft_tokens: u32,
    ) -> Option<f64> {
        let kernels = verify_kernels(table, kernel, dtype, flags, tp)
            .unwrap()
            .unwrap();
        table
            .query_gdn_verify(
                kernels,
                requests,
                draft_tokens,
                2560,
                4,
                16 / tp,
                128,
                48 / tp,
                128,
                dtype,
                &|_, _, _| 1.0,
            )
            .unwrap()
            .map(|v| v.latency)
    }

    #[test]
    fn gdn_verify_lanes_resolve_the_qwen38_serving_configs() {
        // SGLang v0.5.23 verify dispatch (collector `op_plans._sglang_gdn_dispatch`)
        // for the Qwen3.8-Flash-Next serving flags of each deployment:
        // `(system SM, state dtype, flags, TP, lane, recurrence labels)`.
        const RECURRENCE: &str = "fused_sigmoid_gating_delta_rule_update";
        let mtp = "flashinfer_gated_delta_rule_mtp";
        let qkv_split = "fused_qkv_split_gdn_prefill";
        let replay = "gdn_replayssm_spec_decode";
        type Case<'a> = (
            u32,
            &'a str,
            VerifyFlags<'a>,
            u32,
            GdnVerifyLane,
            &'a [&'a str],
        );
        let cases: [Case<'_>; 8] = [
            // B200: --linear-attn-decode-backend flashinfer, verify unset. The
            // packed q/k/v width 2*2048 + 6144 = 10240 at TP1 exceeds 8192, so
            // only TP2 (5120) copies q/k/v.
            (
                100,
                "bfloat16",
                (Some("flashinfer"), None, false),
                1,
                GdnVerifyLane::FlashInfer,
                &[mtp],
            ),
            (
                100,
                "bfloat16",
                (Some("flashinfer"), None, false),
                2,
                GdnVerifyLane::FlashInfer,
                &[mtp, qkv_split],
            ),
            // B300 / GB300: ReplaySSM with --linear-attn-verify-backend triton.
            (
                103,
                "bfloat16",
                (None, Some("triton"), true),
                1,
                GdnVerifyLane::ReplaySsm,
                &[replay],
            ),
            (
                103,
                "bfloat16",
                (None, Some("triton"), true),
                4,
                GdnVerifyLane::ReplaySsm,
                &[replay],
            ),
            // H200 TP2: ReplaySSM with a float32 state.
            (
                90,
                "float32",
                (None, None, true),
                2,
                GdnVerifyLane::ReplaySsm,
                &[replay],
            ),
            // H200 TP4: no ReplaySSM; verify follows the FlashInfer decode lane,
            // which SM90 serves with a float32 state (width 2560 <= 8192).
            (
                90,
                "float32",
                (Some("flashinfer"), None, false),
                4,
                GdnVerifyLane::FlashInfer,
                &[mtp, qkv_split],
            ),
            // Unset everywhere: SM100 bf16 decodes, so verifies, on FlashInfer;
            // an fp32 state stays on Triton.
            (
                100,
                "bfloat16",
                (None, None, false),
                1,
                GdnVerifyLane::FlashInfer,
                &[mtp],
            ),
            (
                100,
                "float32",
                (None, None, false),
                1,
                GdnVerifyLane::Triton,
                &[RECURRENCE],
            ),
        ];
        for (sm, dtype, flags, tp, lane, labels) in cases {
            let table = sglang_verify_table(sm, tp, &[]);
            let what = format!("SM{sm} {dtype} {flags:?} TP{tp}");
            let recurrence = verify_kernels(&table, RECURRENCE, dtype, flags, tp)
                .unwrap()
                .unwrap();
            assert_eq!(recurrence.lane, lane, "{what}");
            assert_eq!(recurrence.labels().collect::<Vec<_>>(), labels, "{what}");
            // The convolution op sums the fused projection split (head ratio 3)
            // and the conv update on every lane.
            let conv = verify_kernels(&table, "causal_conv1d_update", dtype, flags, tp)
                .unwrap()
                .unwrap();
            assert_eq!(
                conv.labels().collect::<Vec<_>>(),
                [
                    "causal_conv1d_update",
                    "fused_qkvzba_split_reshape_cat_contiguous"
                ],
                "{what}"
            );
            // Other kernels are not verify ops.
            assert_eq!(
                verify_kernels(&table, "chunk_gated_delta_rule", dtype, flags, tp).unwrap(),
                None,
                "{what}"
            );
        }
    }

    #[test]
    fn gdn_verify_lane_edges_follow_sglang() {
        // `(SM, state, decode, verify, ReplaySSM, prefill)`; the tables declare
        // 180 GiB, so an unset SM100 prefill resolves to Triton (default chunk
        // 16384 > 8192) and an unset SM90 FP32 prefill to FlashInfer.
        let lane = |sm: u32,
                    dtype: &str,
                    decode: Option<&str>,
                    verify: Option<&str>,
                    replayssm: bool,
                    prefill: Option<&str>| {
            sglang_verify_table(sm, 1, &[])
                .gdn_verify_lane(verify, replayssm, decode, prefill, dtype, 128, 128)
                .map(|lane| lane.map(GdnVerifyLane::as_str))
        };
        let triton = Some("triton");
        let flashinfer = Some("flashinfer");
        // An explicit Triton verify wins over a FlashInfer decode; ReplaySSM
        // wins over every selector.
        assert_eq!(
            lane(100, "bfloat16", flashinfer, triton, false, None).unwrap(),
            Some("triton")
        );
        assert_eq!(
            lane(100, "bfloat16", triton, flashinfer, true, None).unwrap(),
            Some("replayssm")
        );
        // GDNKernelDispatcher builds the FlashInfer kernel only for a
        // FlashInfer decode or prefill lane: an explicit FlashInfer verify
        // beside Triton decode and prefill lanes runs Triton (SM100 BF16 with
        // the prefill unset or Triton; SM90 FP32 with a Triton prefill)...
        for (sm, dtype, prefill) in [
            (100, "bfloat16", None),
            (100, "bfloat16", triton),
            (90, "float32", triton),
        ] {
            assert_eq!(
                lane(sm, dtype, triton, flashinfer, false, prefill).unwrap(),
                Some("triton"),
                "SM{sm} {dtype} prefill {prefill:?}"
            );
        }
        // ...and FlashInfer beside a FlashInfer prefill lane, explicit or
        // SM90 FP32's default.
        for (sm, dtype, prefill) in [(100, "bfloat16", flashinfer), (90, "float32", None)] {
            assert_eq!(
                lane(sm, dtype, triton, flashinfer, false, prefill).unwrap(),
                Some("flashinfer"),
                "SM{sm} {dtype} prefill {prefill:?}"
            );
        }
        // An unset verify lane follows the decode lane only: a FlashInfer
        // prefill beside a Triton decode leaves verify on Triton.
        assert_eq!(
            lane(100, "bfloat16", triton, None, false, flashinfer).unwrap(),
            Some("triton")
        );
        // FlashInfer has no target-verify kernel outside SM9/SM10: Triton runs.
        assert_eq!(
            lane(120, "bfloat16", flashinfer, None, false, None).unwrap(),
            Some("triton")
        );
        // SGLang refuses a FlashInfer verify without a bfloat16 state on SM100+.
        assert!(matches!(
            lane(100, "float32", None, flashinfer, false, None),
            Err(AicError::InvalidEngineConfig(_))
        ));
        // Head ratio 6 runs the unfused split.
        let conv = sglang_verify_table(100, 1, &[])
            .gdn_verify_kernels(
                "causal_conv1d_update",
                None,
                false,
                None,
                None,
                "bfloat16",
                8,
                128,
                48,
                128,
            )
            .unwrap()
            .unwrap();
        assert_eq!(conv.split, Some("fix_query_key_value_ordering"));
        // Other backends have no verify rows and no verify selectors.
        let vllm = StateSpaceTable::new(PathBuf::from("test-data"), "vllm", "0.24.0");
        assert_eq!(
            vllm.gdn_verify_lane(None, false, None, None, "bfloat16", 128, 128)
                .unwrap(),
            None
        );
        for (verify, replayssm) in [(triton, false), (None, true)] {
            assert!(matches!(
                vllm.gdn_verify_lane(verify, replayssm, None, None, "bfloat16", 128, 128),
                Err(AicError::InvalidEngineConfig(_))
            ));
        }
    }

    #[test]
    fn gdn_verify_sums_the_lane_rows_on_the_requests_by_width_grid() {
        const RECURRENCE: &str = "fused_sigmoid_gating_delta_rule_update";
        let flashinfer = (None, None, false); // SM100 bf16 default lane
        let rows = [
            ("flashinfer_gated_delta_rule_mtp", "bfloat16", 8, 3, 7.0),
            ("flashinfer_gated_delta_rule_mtp", "bfloat16", 8, 4, 8.0),
            ("fused_qkv_split_gdn_prefill", "bfloat16", 8, 3, 1.0),
            ("fused_qkv_split_gdn_prefill", "bfloat16", 8, 4, 1.5),
            // Another lane's rows at the same shape are never read.
            ("gdn_replayssm_spec_decode", "bfloat16", 8, 4, 90.0),
            (
                "fused_sigmoid_gating_delta_rule_update",
                "bfloat16",
                8,
                4,
                99.0,
            ),
            (
                "fused_qkvzba_split_reshape_cat_contiguous",
                "bfloat16",
                8,
                4,
                3.0,
            ),
            (
                "fused_qkvzba_split_reshape_cat_contiguous",
                "float32",
                8,
                4,
                30.0,
            ),
            // The collector times the conv update once per state dtype; the
            // op reads its own state's row.
            ("causal_conv1d_update", "float32", 8, 4, 4.0),
            ("causal_conv1d_update", "bfloat16", 8, 4, 4.5),
        ];
        let table = sglang_verify_table(100, 2, &rows);
        // The width is a grid axis: width 3 and width 4 read their own rows.
        assert_eq!(
            query_verify(&table, RECURRENCE, "bfloat16", flashinfer, 2, 8, 4),
            Some(8.0 + 1.5)
        );
        assert_eq!(
            query_verify(&table, RECURRENCE, "bfloat16", flashinfer, 2, 8, 3),
            Some(7.0 + 1.0)
        );
        assert_eq!(
            query_verify(
                &table,
                "causal_conv1d_update",
                "bfloat16",
                flashinfer,
                2,
                8,
                4
            ),
            Some(3.0 + 4.5)
        );
        // A width a label's grid does not hold is held at the nearest measured
        // utilization over that label's SOL (a constant 1.0 here), like every
        // other grid axis.
        assert_eq!(
            query_verify(
                &table,
                "causal_conv1d_update",
                "bfloat16",
                flashinfer,
                2,
                8,
                3
            ),
            Some(3.0 + 4.5)
        );
        // A label of the sum without rows for the shape misses the whole op
        // instead of pricing a partial layer.
        let without_split: Vec<_> = rows
            .iter()
            .filter(|row| row.0 != "fused_qkvzba_split_reshape_cat_contiguous")
            .copied()
            .collect();
        let no_split = sglang_verify_table(100, 2, &without_split);
        assert_eq!(
            query_verify(
                &no_split,
                "causal_conv1d_update",
                "bfloat16",
                flashinfer,
                2,
                8,
                4
            ),
            None
        );
        assert_eq!(
            query_verify(&no_split, RECURRENCE, "bfloat16", flashinfer, 2, 8, 4),
            Some(8.0 + 1.5)
        );
        // ReplaySSM reads its own label at the op's state dtype only.
        let replay = (None, None, true);
        assert_eq!(
            query_verify(&table, RECURRENCE, "bfloat16", replay, 2, 8, 4),
            Some(90.0)
        );
        assert_eq!(
            query_verify(&table, RECURRENCE, "float32", replay, 2, 8, 4),
            None
        );
    }

    #[test]
    fn gdn_verify_conv_prefers_its_own_state_dtype_row_in_any_order() {
        // `(conv rows, BF16 op, FP32 op)`: the convolution op sums the split of
        // its own state dtype (3 or 30) and the conv update of its own state
        // dtype when that row exists, else the other dtype's row.
        let split = [
            (
                "fused_qkvzba_split_reshape_cat_contiguous",
                "bfloat16",
                8,
                4,
                3.0,
            ),
            (
                "fused_qkvzba_split_reshape_cat_contiguous",
                "float32",
                8,
                4,
                30.0,
            ),
        ];
        let fp32 = ("causal_conv1d_update", "float32", 8, 4, 4.0);
        let bf16 = ("causal_conv1d_update", "bfloat16", 8, 4, 4.5);
        for (conv, bf16_op, fp32_op) in [
            (vec![fp32, bf16], 3.0 + 4.5, 30.0 + 4.0),
            (vec![bf16, fp32], 3.0 + 4.5, 30.0 + 4.0),
            (vec![fp32], 3.0 + 4.0, 30.0 + 4.0),
            (vec![bf16], 3.0 + 4.5, 30.0 + 4.5),
        ] {
            let rows: Vec<_> = split.iter().copied().chain(conv.iter().copied()).collect();
            let table = sglang_verify_table(100, 2, &rows);
            let query = |dtype| {
                query_verify(
                    &table,
                    "causal_conv1d_update",
                    dtype,
                    (None, None, false),
                    2,
                    8,
                    4,
                )
            };
            assert_eq!(query("bfloat16"), Some(bf16_op), "{conv:?}");
            assert_eq!(query("float32"), Some(fp32_op), "{conv:?}");
        }
    }
}
