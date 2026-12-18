// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Construction-time table availability. Shape, slice and interpolation-domain
//! coverage remains a query-time check; no synthetic workload is queried here.
//! Exceptions are keys that have no estimate to fall back on: the
//! Qwen3.8-Flash-Next module keys under SILICON, and a MoE slice whose
//! distribution is read only from its own rows (`zipf_<s>`) under SILICON and
//! HYBRID.

use std::collections::HashMap;

use crate::AicError;
use crate::common::enums::{
    ComputeDtype, DatabaseMode, GemmQuantMode, KvCacheQuantMode, MoeQuantMode, QuantMapping,
    TransferKind,
};
use crate::config::PerfSource;
use crate::operators::Op;
use crate::operators::fpm_forward::{FpmForwardOp, FpmInterpolation, FpmPhase};
use crate::operators::kimi_fused_allreduce::needs_component_fallback;
use crate::perf_database::moe::{MoeKernel, requires_own_rows};
use crate::perf_database::{PerfDatabase, kernel_source_ok, parquet_loader::PerfReader};

pub(super) fn validate<'a>(
    db: &PerfDatabase,
    ops: impl Iterator<Item = &'a Op>,
) -> Result<(), AicError> {
    let mut check = Availability {
        db,
        tables: HashMap::new(),
    };
    for op in ops {
        check.op(op)?;
    }
    Ok(())
}

pub(super) fn validate_fpm(db: &PerfDatabase, fpm: &FpmForwardOp) -> Result<(), AicError> {
    // FPM profiles may have no original SOL ops. Check the preserved compute
    // identity before selecting a measured cell, independently of data presence.
    for (field, value) in crate::perf_database::fpm_forward::FPM_CELL_MATCH_COLUMNS
        .iter()
        .zip(&fpm.match_identity)
    {
        let quant = match *field {
            "gemm_quant_mode" => serde_json::from_value::<GemmQuantMode>(value.clone().into())
                .ok()
                .map(GemmQuantMode::mapping),
            "moe_quant_mode" => serde_json::from_value::<MoeQuantMode>(value.clone().into())
                .ok()
                .map(MoeQuantMode::mapping),
            _ => None,
        };
        if let Some(quant) = quant {
            validate_compute_capability(db, quant)?;
        }
    }
    let cell = db
        .fpm_forward
        .select_cell(&fpm.match_identity, &fpm.model_path, fpm.dcp_size)?;
    fpm.reject_speculative_on_ar_cell(cell)?;
    // An invalid cap is a configuration error on the operation, identical for
    // every root, so it must not be retried as a missing profile.
    if let Some(cap_w) = fpm.tgp_cap_w {
        if fpm.interpolation != FpmInterpolation::Direct || !cap_w.is_finite() || cap_w <= 0.0 {
            return Err(AicError::InvalidEngineConfig(
                "FPM tgp_cap_w requires direct interpolation and a finite positive value".into(),
            ));
        }
    }
    if fpm.interpolation == FpmInterpolation::Direct
        && match fpm.phase {
            FpmPhase::Prefill => cell.direct_prefill.is_empty(),
            FpmPhase::Decode => cell.direct_decode.is_empty(),
        }
    {
        let phase = fpm.phase.as_str();
        return Err(AicError::PerfDatabase(format!(
            "direct FPM {phase} interpolation has no genuine measurements for {:?} at {}. \
             Collect genuine {phase} FPM rows for this model and identity, or provide a \
             systems root containing them.",
            fpm.model_path,
            db.data_root.display(),
        )));
    }
    // Root selection pins the first root that passes this check. A requested
    // cap needs the sidecar limits, not a particular wattage: bracket coverage
    // stays query-time. Missing limits is a retryable miss so the next systems
    // root can supply a cap-aware profile.
    if let Some(cap_w) = fpm.tgp_cap_w {
        if cell.tgp_limits.is_none() {
            return Err(AicError::PerfDatabase(format!(
                "direct FPM TGP cap {cap_w} W/GPU requires tgp_limits for {:?} at {}. \
                 Collect a cap-aware profile, or provide a systems root that contains one.",
                fpm.model_path,
                db.data_root.display(),
            )));
        }
    }
    Ok(())
}

fn validate_compute_capability(db: &PerfDatabase, quant: QuantMapping) -> Result<(), AicError> {
    // FP8 tensor-core compute starts at SM89 (Ada). Weight-only formats
    // that dequantize to BF16 must not be rejected by their storage name.
    // https://docs.nvidia.com/cuda/archive/12.9.0/ada-tuning-guide/index.html
    if quant.compute_dtype == Some(ComputeDtype::Fp8)
        && let Some(sm) = db.system_spec.gpu.sm_version
        && sm < 89
    {
        return Err(AicError::InvalidEngineConfig(format!(
            "GPU {} (SM{sm}) does not support FP8 tensor-core compute required by quant mode '{}'. \
             AISim does not model FP8 weight-only (Marlin) execution on pre-SM89 GPUs. \
             Use a BF16 checkpoint on this GPU, or select an FP8-capable GPU such as h100_sxm or h200_sxm \
             with matching backend performance data.",
            db.system, quant.name,
        )));
    }
    Ok(())
}

/// No collected attention table has NVFP4 KV rows. Failing here, at
/// construction, lets `auto` fall through to measured FPM data. `SOL` returns
/// before this check and evaluates the bound at the NVFP4 width.
fn no_nvfp4_kv_data(op: &str, kv: KvCacheQuantMode) -> Result<(), AicError> {
    if kv == KvCacheQuantMode::Nvfp4 {
        return Err(AicError::PerfDatabase(format!(
            "{op}: no op-level attention data for an NVFP4 KV cache; time it with measured \
             FPM data or database mode SOL"
        )));
    }
    Ok(())
}

/// Hopper FP8 KV requires a runtime that implements the GLM IndexPool path.
/// vLLM 0.32.0 fixes the SM90 FlashInfer plan dtype (#55222, c37f86e5721f),
/// and SGLang 0.5.22 enables CUDA TileLang FP8 KV (#42957, 9336681310c7).
/// The latter requires TileLang for both DSA prefill and decode. These are
/// runtime restrictions, not a hardware prohibition or measured-data coverage.
/// Sources: https://github.com/vllm-project/vllm/pull/55222
///          https://github.com/sgl-project/sglang/pull/42957
fn validate_glm53_kv_capability(
    db: &PerfDatabase,
    op: &crate::operators::glm53flash::Glm53AttentionOp,
) -> Result<(), AicError> {
    if op.layer_kind == "sparse_mla"
        && op.kv_cache_dtype == KvCacheQuantMode::Fp8
        && let Some(sm) = db.system_spec.gpu.sm_version
        && (90..100).contains(&sm)
    {
        let minimum = match op.backend.as_str() {
            "vllm" => "0.32.0",
            "sglang" => "0.5.22",
            _ => return Ok(()),
        };
        if db
            .version
            .parse::<pep440_rs::Version>()
            .is_ok_and(|version| version >= minimum.parse::<pep440_rs::Version>().unwrap())
        {
            return Ok(());
        }
        return Err(AicError::InvalidEngineConfig(format!(
            "GLM-5.3-Flash on GPU {} (SM{sm}) cannot use FP8 sparse-MLA KV with {}: the \
             requested backend_version={} requires {} >= {}. Select a supported runtime \
             (SGLang requires TileLang DSA prefill and decode), or pass \
             kvcache_quant_mode=\"bfloat16\".",
            db.system, op.backend, db.version, op.backend, minimum,
        )));
    }
    Ok(())
}

/// Sources of one GLM-consumed table, refusing any borrowed file. The
/// generic readers merge every resolved source into one table, so with the
/// shared layer on a nearest-earlier or cross-backend file could answer a
/// GLM lookup with another runtime's row, labelled silicon.
fn glm53_exact_sources(
    db: &PerfDatabase,
    name: &str,
) -> Result<Vec<crate::perf_database::source_resolution::PrioritizedSource>, AicError> {
    let sources = db
        .source_resolver
        .prioritized_sources_for(name, &db.data_root)?;
    if let Some(borrowed) = sources.iter().find(|source| {
        !matches!(source.channel, "primary" | "declared_reuse") && source.source.path().is_file()
    }) {
        return Err(AicError::PerfDatabase(format!(
            "GLM-5.3-Flash SILICON reads {name} only from the exact runtime {}/{}, but \
             the shared layer also loads {} ({} channel, version {}); set \
             enable_shared_layer=False",
            db.backend,
            db.version,
            borrowed.source.path().display(),
            borrowed.channel,
            borrowed.version,
        )));
    }
    Ok(sources)
}

/// Generic tables a GLM-5.3-Flash op reads in SILICON.
fn glm53_tables(op: &Op, tables: &mut std::collections::BTreeSet<&'static str>) {
    use Op::*;
    let measured = match op {
        Glm53Mhc(_) => {
            tables.insert("mhc_module_perf.parquet");
            return;
        }
        Glm53Attention(o) => &o.measured,
        Glm53Ffn(o) => &o.measured,
        Glm53Primitive(o) => &o.measured,
        TokenScale(o) => return glm53_tables(&o.op, tables),
        TokenSwitch(o) => {
            for child in o.ops() {
                glm53_tables(child, tables);
            }
            return;
        }
        Overlap(o) => {
            for child in o.group_a.iter().chain(&o.group_b) {
                glm53_tables(child, tables);
            }
            return;
        }
        Fallback(o) => {
            glm53_tables(&o.primary, tables);
            for child in &o.fallback {
                glm53_tables(child, tables);
            }
            return;
        }
        _ => return,
    };
    for child in measured {
        match child {
            Gemm(_) => tables.insert("gemm_perf.parquet"),
            Moe(_) => tables.insert("moe_perf.parquet"),
            Kda(_) => tables.insert("kda_perf.parquet"),
            Mhc(_) => tables.insert("mhc_module_perf.parquet"),
            CustomAllReduce(comm) if comm.tp_size > 1 => {
                tables.insert("custom_allreduce_perf.parquet")
            }
            _ => false,
        };
    }
}

/// Engine-construction guard shared by every entry point (forward-pass model,
/// `EngineHandle`, CLI) in every database mode: applies
/// the SM90 GLM-5.3-Flash sparse-KV rule to every attention op, including
/// ops nested in token-scale, overlap, fallback, FPM (`sol_ops`) and DSV4.1
/// stage wrappers. No table is read.
pub(super) fn validate_glm53_kv<'a>(
    db: &PerfDatabase,
    ops: impl Iterator<Item = &'a Op>,
) -> Result<(), AicError> {
    fn visit(db: &PerfDatabase, op: &Op) -> Result<(), AicError> {
        match op {
            Op::Glm53Attention(attention) => validate_glm53_kv_capability(db, attention),
            Op::TokenScale(o) => visit(db, &o.op),
            Op::TokenSwitch(o) => o.ops().try_for_each(|c| visit(db, c)),
            Op::Overlap(o) => o
                .group_a
                .iter()
                .chain(&o.group_b)
                .try_for_each(|c| visit(db, c)),
            Op::Fallback(o) => {
                visit(db, &o.primary)?;
                o.fallback.iter().try_for_each(|c| visit(db, c))
            }
            // The FPM rewrite keeps the original phase graph as its SOL
            // anchor, and DSV4.1 stages hold child ops; both are traversed.
            Op::FpmForward(o) => o.sol_ops.iter().try_for_each(|c| visit(db, c)),
            Op::Dsv41Stage(o) => o.children.iter().try_for_each(|c| visit(db, c)),
            _ => Ok(()),
        }
    }
    ops.into_iter().try_for_each(|op| visit(db, op))
}

/// Engine-construction guard shared by every entry point (forward-pass model,
/// `EngineHandle`, CLI) in every database mode: resolves
/// the SGLang kernel lane of every GDN op, including nested ones, so an
/// invalid or unsupported lane selector fails at construction rather than
/// pricing SOL (`StateSpaceTable::gdn_lane`). A verify op resolves its decode
/// lane, its verify lane (`StateSpaceTable::gdn_verify_lane`) and needs a
/// verify width. No table is read.
pub(super) fn validate_gdn_lanes<'a>(
    db: &PerfDatabase,
    ops: impl Iterator<Item = &'a Op>,
) -> Result<(), AicError> {
    fn visit(db: &PerfDatabase, op: &Op) -> Result<(), AicError> {
        match op {
            Op::Gdn(o) => {
                db.state_space.gdn_lane(
                    o.lane_phase(),
                    o.linear_attention_backend.as_deref(),
                    &o.mamba_ssm_dtype,
                    o.head_k_dim,
                    o.head_v_dim,
                )?;
                if o.phase != "verify" {
                    return Ok(());
                }
                if o.draft_tokens == 0 {
                    return Err(AicError::InvalidEngineConfig(format!(
                        "GDN verify operation {:?} needs draft_tokens > 0",
                        o.name
                    )));
                }
                o.verify_kernels(db).map(|_| ())
            }
            Op::TokenScale(o) => visit(db, &o.op),
            Op::TokenSwitch(o) => o.ops().try_for_each(|c| visit(db, c)),
            Op::Overlap(o) => o
                .group_a
                .iter()
                .chain(&o.group_b)
                .try_for_each(|c| visit(db, c)),
            Op::Fallback(o) => {
                visit(db, &o.primary)?;
                o.fallback.iter().try_for_each(|c| visit(db, c))
            }
            Op::FpmForward(o) => o.sol_ops.iter().try_for_each(|c| visit(db, c)),
            Op::Dsv41Stage(o) => o.children.iter().try_for_each(|c| visit(db, c)),
            _ => Ok(()),
        }
    }
    ops.into_iter().try_for_each(|op| visit(db, op))
}

/// Engine-construction guard for the engine-wide SGLang
/// `linear_attention_verify_backend` and `linear_attention_replayssm_spec`
/// selectors, shared by every entry point in every database mode. GDN verify
/// ops carry their own copy, which `validate_gdn_lanes` resolves. A set
/// selector needs a Gated DeltaNet generation or verify op
/// (including a nested one), the layer whose state MTP verification updates;
/// dense, Mamba2 and KDA graphs reject it instead of discarding it, as they
/// reject the prefill and decode lanes. An explicit verify lane also obeys
/// SGLang's SM100+ bfloat16-state rule for each such op
/// (`StateSpaceTable::validate_gdn_verify_lane`). No table is read.
pub(super) fn validate_gdn_verify_selectors<'a>(
    db: &PerfDatabase,
    verify_backend: Option<&str>,
    replayssm_spec: bool,
    ops: impl Iterator<Item = &'a Op>,
) -> Result<(), AicError> {
    fn visit(
        db: &PerfDatabase,
        verify: Option<&str>,
        op: &Op,
        found: &mut bool,
    ) -> Result<(), AicError> {
        match op {
            Op::Gdn(o) if matches!(o.phase.as_str(), "generation" | "verify") => {
                db.state_space
                    .validate_gdn_verify_lane(verify, &o.mamba_ssm_dtype)?;
                *found = true;
                Ok(())
            }
            Op::TokenScale(o) => visit(db, verify, &o.op, found),
            Op::TokenSwitch(o) => o.ops().try_for_each(|c| visit(db, verify, c, found)),
            Op::Overlap(o) => o
                .group_a
                .iter()
                .chain(&o.group_b)
                .try_for_each(|c| visit(db, verify, c, found)),
            Op::Fallback(o) => {
                visit(db, verify, &o.primary, found)?;
                o.fallback
                    .iter()
                    .try_for_each(|c| visit(db, verify, c, found))
            }
            Op::FpmForward(o) => o
                .sol_ops
                .iter()
                .try_for_each(|c| visit(db, verify, c, found)),
            Op::Dsv41Stage(o) => o
                .children
                .iter()
                .try_for_each(|c| visit(db, verify, c, found)),
            _ => Ok(()),
        }
    }
    if verify_backend.is_none() && !replayssm_spec {
        return Ok(());
    }
    let mut found = false;
    for op in ops {
        visit(db, verify_backend, op, &mut found)?;
    }
    if found {
        return Ok(());
    }
    let field = if verify_backend.is_some() {
        "linear_attention_verify_backend"
    } else {
        "linear_attention_replayssm_spec"
    };
    Err(AicError::InvalidEngineConfig(format!(
        "{field} is not supported: the model has no Gated DeltaNet generation operator"
    )))
}

/// Engine-construction guard shared by every entry point (forward-pass model,
/// `EngineHandle`, CLI): a SILICON engine containing GLM-5.3-Flash ops
/// must not load any of their tables from a borrowed source. Other models
/// and other modes are untouched.
pub(super) fn validate_glm53_sources<'a>(
    db: &PerfDatabase,
    ops: impl Iterator<Item = &'a Op>,
) -> Result<(), AicError> {
    if db.database_mode != DatabaseMode::Silicon {
        return Ok(());
    }
    let mut tables = std::collections::BTreeSet::new();
    for op in ops {
        glm53_tables(op, &mut tables);
    }
    for name in tables {
        glm53_exact_sources(db, name)?;
    }
    Ok(())
}

struct Availability<'a> {
    db: &'a PerfDatabase,
    tables: HashMap<String, bool>,
}

impl Availability<'_> {
    fn has(&mut self, name: &str) -> Result<bool, AicError> {
        if let Some(found) = self.tables.get(name) {
            return Ok(*found);
        }
        if name == "moe_perf.parquet" {
            let found = match self.db.moe.available_quants(MoeKernel::Standard) {
                Ok(quants) => !quants.is_empty(),
                Err(error) if error.is_missing_perf_data() => false,
                Err(error) => return Err(error),
            };
            self.tables.insert(name.to_owned(), found);
            return Ok(found);
        }
        let sources = match name {
            "nccl_perf.parquet" => self
                .db
                .communication
                .nccl_root()
                .map(|root| vec![PerfSource(root.join(name), None)])
                .unwrap_or_default(),
            "oneccl_perf.parquet" => self
                .db
                .communication
                .oneccl_root()
                .map(|root| vec![PerfSource(root.join(name), None)])
                .unwrap_or_default(),
            "dsv4_megamoe_module_perf.parquet" => {
                vec![PerfSource(
                    self.db.dsv4_megamoe.primary_path().to_owned(),
                    None,
                )]
            }
            _ => self
                .db
                .source_resolver
                .sources_for(name, &self.db.data_root)?,
        };
        let mut found = false;
        for source in sources {
            if !source.path().is_file() {
                continue;
            }
            let reader = PerfReader::open(source.path())?;
            let kernel = reader.col_optional("kernel_source");
            for row in reader.rows()? {
                if kernel_source_ok(source.kernel_sources(), kernel, &row?)? {
                    found = true;
                    break;
                }
            }
            if found {
                break;
            }
        }
        self.tables.insert(name.to_owned(), found);
        Ok(found)
    }

    fn any(&mut self, names: &[&str]) -> Result<(), AicError> {
        for name in names {
            if self.has(name)? {
                return Ok(());
            }
        }
        Err(AicError::PerfDatabase(format!(
            "required op-level data unavailable for {:?}: no rows in {} at {}",
            self.db.database_mode,
            names.join(" or "),
            self.db.data_root.display(),
        )))
    }

    /// GLM tables must come from the exact requested runtime: the primary
    /// file of this system/backend/version or an explicitly declared
    /// `reuse.yaml` donor. Nearest-earlier siblings and cross-backend fill
    /// are not admitted for GLM SILICON: the generic readers merge every
    /// resolved source into one table, so a borrowed source (shared layer
    /// on) is rejected by [`glm53_exact_sources`].
    fn exact(&mut self, name: &str) -> Result<(), AicError> {
        let key = format!("exact:{name}");
        if let Some(found) = self.tables.get(&key) {
            return if *found {
                Ok(())
            } else {
                Err(self.exact_miss(name))
            };
        }
        let sources = glm53_exact_sources(self.db, name)?;
        let mut found = false;
        for source in sources {
            if !matches!(source.channel, "primary" | "declared_reuse")
                || !source.source.path().is_file()
            {
                continue;
            }
            let reader = PerfReader::open(source.source.path())?;
            let kernel = reader.col_optional("kernel_source");
            for row in reader.rows()? {
                if kernel_source_ok(source.source.kernel_sources(), kernel, &row?)? {
                    found = true;
                    break;
                }
            }
            if found {
                break;
            }
        }
        self.tables.insert(key, found);
        if found {
            Ok(())
        } else {
            Err(self.exact_miss(name))
        }
    }

    fn exact_miss(&self, name: &str) -> AicError {
        AicError::PerfDatabase(format!(
            "GLM-5.3-Flash SILICON requires {name} measured on the exact runtime {}/{} \
             (primary or declared reuse.yaml donor) under {}; earlier-version and \
             cross-backend tables are not admitted",
            self.db.backend,
            self.db.version,
            self.db.data_root.display(),
        ))
    }

    /// SILICON rule for Mamba2, GDN and KDA: the table must hold rows for the
    /// kernel the layer runs, resolved through the same physical aliases and
    /// fused routes as the queries. Shape coverage stays a query-time matter.
    fn linear_attention(&self, op: &Op) -> Result<(), AicError> {
        use Op::*;
        let table = &self.db.state_space;
        let mut lane_note = String::new();
        let (family, dir, name, kernel, phase, found) = match op {
            Mamba2(o) => (
                "Mamba2",
                "linear_attention",
                "mamba2_perf.parquet",
                o.kernel_source.as_str(),
                o.phase.as_str(),
                table.mamba2_has_kernel(&o.kernel_source, &o.phase)?,
            ),
            Gdn(o) => {
                // A verify op prices its decode rows wherever its lane has no
                // verify rows (`GdnOp::query`), so SILICON requires those;
                // the verify rows themselves are optional.
                let phase = o.lane_phase();
                let requested = o.linear_attention_backend.as_deref();
                let found = table.gdn_has_kernel(
                    &o.kernel_source,
                    phase,
                    &o.mamba_ssm_dtype,
                    requested,
                    o.head_k_dim,
                    o.head_v_dim,
                )?;
                // Name the label the lookup reads: an SGLang lane reads its
                // own label, not the op's logical kernel.
                let kernel = match table.gdn_lane_label(
                    &o.kernel_source,
                    phase,
                    requested,
                    &o.mamba_ssm_dtype,
                    o.head_k_dim,
                    o.head_v_dim,
                )? {
                    Some((lane, label)) if label != o.kernel_source => {
                        lane_note = format!(
                            ", the SGLang {} lane of {} with a {} state,",
                            lane.as_str(),
                            o.kernel_source,
                            o.mamba_ssm_dtype
                        );
                        label
                    }
                    _ => o.kernel_source.as_str(),
                };
                (
                    "GDN",
                    "linear_attention",
                    "gdn_perf.parquet",
                    kernel,
                    phase,
                    found,
                )
            }
            Kda(o) => (
                "KDA",
                "kda",
                "kda_perf.parquet",
                o.kernel_source.as_str(),
                o.phase.as_str(),
                table.kda_has_kernel(&o.kernel_source, &o.phase)?,
            ),
            _ => return Ok(()),
        };
        if found {
            return Ok(());
        }
        // The family tables live beside the `<backend>/<version>` data root, under the
        // system's data dir: `<data dir>/<family dir>/<backend>/<version>/<table>`.
        let data_dir = self
            .db
            .data_root
            .parent()
            .and_then(std::path::Path::parent)
            .unwrap_or(&self.db.data_root);
        Err(AicError::LinearAttentionDataMissing(format!(
            "{family} SILICON data missing for kernel {kernel} ({phase}){lane_note} in {dir}/{}/{}/{name} \
             under {}: the table is missing, empty, or has no rows for this kernel; HYBRID, \
             EMPIRICAL and SOL use the analytic estimate",
            self.db.backend,
            self.db.version,
            data_dir.display(),
        )))
    }

    /// SILICON rule for the Qwen3.8-Flash-Next modules: the exact-runtime
    /// table must hold rows for the op's key (QSA/PLE) or this architecture's
    /// hyper-connection role (HC). Other models' rows never count.
    fn qwen38_silicon(&mut self, op: &Op) -> Result<(), AicError> {
        use crate::operators::qwen38::ARCHITECTURE;
        use crate::perf_database::qwen38::BASENAME;
        let module_file = || {
            self.db
                .qwen38
                .primary_path()
                .is_some_and(|path| path.is_file())
        };
        let (covered, what) = match op {
            Op::Qwen38Hc(o) => {
                self.qwen38_hc_exact()?;
                // Fused sites run fused only for one row on SM10x and fall
                // back to the plain call otherwise, so both must be covered
                // where both are reachable.
                let spec = &self.db.system_spec;
                let mut roles = vec![o.effective_role(spec, 2).to_owned()];
                if o.effective_role(spec, 1) != roles[0] {
                    roles.push(o.effective_role(spec, 1).to_owned());
                }
                let mut covered = true;
                for role in &roles {
                    covered &= self.db.mhc.has_architecture_rows(
                        ARCHITECTURE,
                        role,
                        o.hc_count,
                        o.hidden_size,
                    )?;
                }
                (
                    covered,
                    format!(
                        "{ARCHITECTURE} mhc_module_perf rows for roles {roles:?} (hc_count={}, \
                         hidden_size={})",
                        o.hc_count, o.hidden_size
                    ),
                )
            }
            Op::Qwen38Qsa(o) => (
                module_file() && self.db.qwen38.covers_qsa(o)?,
                format!(
                    "{BASENAME} QSA rows for {} (role={}, tp_size={}, is_context={}, \
                     kv_cache_dtype={}, indexer_dtype={})",
                    o.name,
                    o.role,
                    o.tp_size,
                    o.is_context,
                    o.kv_cache_dtype.mapping().name,
                    o.indexer_dtype
                ),
            ),
            Op::Qwen38Ple(o) => (
                module_file() && self.db.qwen38.covers_ple(o)?,
                format!(
                    "{BASENAME} PLE rows for {} (tp_size={}, is_context={}, table_dtype={})",
                    o.name, o.tp_size, o.is_context, o.table_dtype
                ),
            ),
            _ => return Ok(()),
        };
        if covered {
            Ok(())
        } else {
            Err(AicError::PerfDatabase(format!(
                "Qwen3.8-Flash-Next SILICON has no {what} on the exact runtime {}/{} under {}; \
                 earlier-version and cross-backend module tables are not admitted",
                self.db.backend,
                self.db.version,
                self.db.data_root.display(),
            )))
        }
    }

    /// The mHC reader merges every resolved source into one table, so with
    /// the shared layer on a nearest-earlier or cross-backend file could
    /// answer a Qwen3.8 HC lookup with another runtime's row, labelled
    /// silicon. Refuse a borrowed file that holds this architecture's rows;
    /// borrowed files of other models are never read for Qwen3.8.
    fn qwen38_hc_exact(&mut self) -> Result<(), AicError> {
        use crate::operators::qwen38::ARCHITECTURE;
        const NAME: &str = "mhc_module_perf.parquet";
        let key = format!("qwen38_hc_exact:{NAME}");
        if self.tables.contains_key(&key) {
            return Ok(());
        }
        let sources = self
            .db
            .source_resolver
            .prioritized_sources_for(NAME, &self.db.data_root)?;
        for source in sources {
            let path = source.source.path();
            if matches!(source.channel, "primary" | "declared_reuse") || !path.is_file() {
                continue;
            }
            let reader = PerfReader::open(path)?;
            let kernel = reader.col_optional("kernel_source");
            let architecture = reader.col_optional("architecture");
            for row in reader.rows()? {
                let row = row?;
                if kernel_source_ok(source.source.kernel_sources(), kernel, &row)?
                    && row.str_optional(architecture)? == Some(ARCHITECTURE)
                {
                    return Err(AicError::PerfDatabase(format!(
                        "Qwen3.8-Flash-Next SILICON reads {ARCHITECTURE} {NAME} rows only from \
                         the exact runtime {}/{}, but the shared layer also loads them from {} \
                         ({} channel, version {}); set enable_shared_layer=False",
                        self.db.backend,
                        self.db.version,
                        path.display(),
                        source.channel,
                        source.version,
                    )));
                }
            }
        }
        self.tables.insert(key, true);
        Ok(())
    }

    fn glm53_silicon(&mut self, op: &Op) -> Result<(), AicError> {
        use Op::*;
        let (name, measured) = match op {
            Glm53Attention(o) if o.layer_kind == "sparse_mla" => {
                use crate::perf_database::glm53flash::BASENAME;
                if !self
                    .db
                    .glm53_attention
                    .primary_path()
                    .is_some_and(|path| path.is_file())
                {
                    return Err(self.exact_miss(BASENAME));
                }
                // Load and validate the table, then require this op's exact
                // geometry so a missing TP/checkpoint/phase fails here rather
                // than on the first step.
                return if self.db.glm53_attention.covers(o)? {
                    Ok(())
                } else {
                    Err(AicError::PerfDatabase(format!(
                        "GLM-5.3-Flash SILICON has no {BASENAME} rows for {} \
                         (tp_size={}, checkpoint_format={}, is_context={}) on the exact \
                         runtime {}/{} under {}",
                        o.name,
                        o.tp_size,
                        o.checkpoint_format,
                        o.is_context,
                        self.db.backend,
                        self.db.version,
                        self.db.data_root.display(),
                    )))
                };
            }
            // mHC reads GLM-tagged mhc_module_perf rows directly (GLM role
            // semantics); another model's rows of the same shape never count.
            Glm53Mhc(o) => {
                use crate::operators::glm53flash::MHC_ARCHITECTURE;
                self.exact("mhc_module_perf.parquet")?;
                return if self.db.mhc.has_architecture_rows(
                    MHC_ARCHITECTURE,
                    &o.role,
                    o.hc_mult,
                    o.hidden_size,
                )? {
                    Ok(())
                } else {
                    Err(AicError::PerfDatabase(format!(
                        "GLM-5.3-Flash SILICON has no {MHC_ARCHITECTURE} mhc_module_perf rows \
                         for role {} (hc_mult={}, hidden_size={}) on the exact runtime {}/{} \
                         under {}",
                        o.role,
                        o.hc_mult,
                        o.hidden_size,
                        self.db.backend,
                        self.db.version,
                        self.db.data_root.display(),
                    )))
                };
            }
            Glm53Attention(o) => (&o.name, &o.measured),
            Glm53Ffn(o) => (&o.name, &o.measured),
            Glm53Primitive(o) => (&o.name, &o.measured),
            _ => {
                return Err(AicError::PerfDatabase(format!(
                    "{} is a GLM-5.3-Flash analytical child without measured data",
                    op.name()
                )));
            }
        };
        if measured.is_empty() {
            return Err(AicError::PerfDatabase(format!(
                "GLM-5.3-Flash {name} has no measured generic composition"
            )));
        }
        for child in measured {
            self.op(child)?;
            match child {
                Gemm(_) => self.exact("gemm_perf.parquet")?,
                Moe(_) => self.exact("moe_perf.parquet")?,
                Kda(_) => self.exact("kda_perf.parquet")?,
                Mhc(_) => self.exact("mhc_module_perf.parquet")?,
                CustomAllReduce(comm) if comm.tp_size > 1 => {
                    self.exact("custom_allreduce_perf.parquet")?
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn op(&mut self, op: &Op) -> Result<(), AicError> {
        use Op::*;
        let quant = match op {
            Gemm(gemm) => Some(gemm.quant_mode.mapping()),
            Moe(moe) => Some(moe.quant_mode.mapping()),
            _ => None,
        };
        if let Some(quant) = quant {
            validate_compute_capability(self.db, quant)?;
        }
        if let Glm53Attention(attention) = op {
            validate_glm53_kv_capability(self.db, attention)?;
        }
        // CSA context parallelism consumes both sparse correction tables even
        // when its base module uses the analytic SOL. HCA never consumes them.
        if let Dsv4Context(module) = op
            && module.cp_size > 1
            && module.attn_kind == crate::perf_database::dsv4::AttnKind::Csa
        {
            self.any(&["dsv4_paged_mqa_logits_module_perf.parquet"])?;
            self.any(&["dsv4_csa_topk_calib_perf.parquet"])?;
        }
        let sol = matches!(
            self.db.database_mode,
            DatabaseMode::Sol | DatabaseMode::SolFull
        );
        match op {
            Dsv41Stage(stage) => {
                for child in &stage.children {
                    self.op(child)?;
                }
                return Ok(());
            }
            Overlap(group) => {
                for child in group.group_a.iter().chain(&group.group_b) {
                    self.op(child)?;
                }
                return Ok(());
            }
            Fallback(group) => {
                let primary = if self.db.database_mode == DatabaseMode::Hybrid {
                    validate(&self.db.silicon_view(), [&*group.primary].into_iter())
                } else {
                    self.op(&group.primary)
                };
                return match primary {
                    Ok(()) if !needs_component_fallback(&group.primary) => Ok(()),
                    Err(error) if !error.is_missing_perf_data() => Err(error),
                    _ => group.fallback.iter().try_for_each(|child| self.op(child)),
                };
            }
            TokenScale(scale) => return self.op(&scale.op),
            // Either branch can run, so both need their data.
            TokenSwitch(switch) => {
                switch.validate()?;
                for child in switch.ops() {
                    self.op(child)?;
                }
                return Ok(());
            }
            FpmForward(fpm) => return validate_fpm(self.db, fpm),
            // These families have no analytic/empirical implementation.
            MoeAllToAll(_) | MoeExpertCompute(_) | Dsv4MegaMoe(_)
                if !matches!(
                    self.db.database_mode,
                    DatabaseMode::Silicon | DatabaseMode::Hybrid
                ) =>
            {
                return Err(AicError::UnsupportedModel(format!(
                    "{} requires silicon data; {:?} is unsupported",
                    op.name(),
                    self.db.database_mode,
                )));
            }
            _ if sol => return Ok(()),
            _ => {}
        }
        match op {
            NvsaContext(_) | NvsaGeneration(_)
                if self.db.database_mode == DatabaseMode::Empirical =>
            {
                Err(AicError::EmpiricalNotImplemented("NVSA".into()))
            }
            NvsaContext(_) => self.any(&["nvsa_context_module_perf.parquet"]),
            NvsaGeneration(_) => self.any(&["nvsa_generation_module_perf.parquet"]),
            Gdp(o) => {
                if self.db.database_mode == DatabaseMode::Empirical {
                    return Err(AicError::EmpiricalNotImplemented("GDP".into()));
                }
                if self.db.state_space.gdp_has_kernel(
                    &o.kernel_source,
                    &o.phase,
                    o.write_intermediate_state,
                )? {
                    Ok(())
                } else {
                    Err(AicError::PerfDatabase(format!(
                        "GDP missing gdp_perf.parquet kernel {} phase {}",
                        o.kernel_source, o.phase
                    )))
                }
            }
            Gemm(gemm) => {
                self.any(&["gemm_perf.parquet"])?;
                if gemm.quant_mode == GemmQuantMode::Fp8Static {
                    // Direct `fp8_static` rows need no compute_scale subtraction.
                    if !self.db.gemm.has_direct_fp8_static()? {
                        self.any(&["computescale_perf.parquet"])?;
                    }
                    if gemm.low_precision_input {
                        // Like other GEMM tables, check availability here;
                        // the query validates the normalized fp8 slice.
                        self.any(&["scale_matrix_perf.parquet"])?;
                    }
                }
                Ok(())
            }
            ContextAttention(attention) => {
                no_nvfp4_kv_data(&attention.name, attention.kv_cache_dtype)?;
                self.any(&["context_attention_perf.parquet"])
            }
            GenerationAttention(attention) => {
                no_nvfp4_kv_data(&attention.name, attention.kv_cache_dtype)?;
                self.any(&["generation_attention_perf.parquet"])
            }
            EncoderAttention(_) => self.any(&["encoder_attention_perf.parquet"]),
            ContextMla(_) => self.any(&["context_mla_perf.parquet"]),
            GenerationMla(_) => self.any(&["generation_mla_perf.parquet"]),
            MlaModuleContext(_) => self.any(&["mla_context_module_perf.parquet"]),
            MlaModuleGeneration(_) => self.any(&["mla_generation_module_perf.parquet"]),
            MlaBmm(_) => self.any(&["mla_bmm_perf.parquet"]),
            Moe(moe) => {
                let found = match moe.moe_kernel_source.as_deref() {
                    Some(source) => !self
                        .db
                        .moe
                        .available_quants_for_kernel_source(source)?
                        .is_empty(),
                    None => {
                        self.has("moe_perf.parquet")?
                            || (moe.is_gated
                                && moe.quant_mode == MoeQuantMode::Nvfp4
                                && self.db.moe.low_latency_available()?)
                    }
                };
                if !found {
                    return Err(AicError::PerfDatabase(format!(
                        "required MoE data unavailable for kernel_source={:?} at {}",
                        moe.moe_kernel_source,
                        self.db.data_root.display()
                    )));
                }
                // A distribution read only from its own rows has no estimate
                // for a missing slice in SILICON or HYBRID, so its slice is
                // required here rather than failing on the first step.
                if requires_own_rows(&moe.workload_distribution)
                    && matches!(
                        self.db.database_mode,
                        DatabaseMode::Silicon | DatabaseMode::Hybrid
                    )
                    && !self.db.moe.covers_slice(
                        moe.moe_kernel_source.as_deref(),
                        moe.hidden_size,
                        moe.inter_size,
                        moe.topk,
                        moe.num_experts,
                        moe.moe_tp_size,
                        moe.moe_ep_size,
                        moe.quant_mode,
                        &moe.workload_distribution,
                    )?
                {
                    return Err(self.db.moe.missing_slice(
                        moe.moe_kernel_source.as_deref(),
                        moe.hidden_size,
                        moe.inter_size,
                        moe.topk,
                        moe.num_experts,
                        moe.moe_tp_size,
                        moe.moe_ep_size,
                        moe.quant_mode,
                        &moe.workload_distribution,
                    ));
                }
                Ok(())
            }
            // State-space kernels keep their analytic SOL on a miss in every mode but SILICON,
            // where a missing table, an empty table, or a table without the kernel is a typed miss.
            Mamba2(_) | Gdn(_) | Kda(_) => {
                if self.db.database_mode == DatabaseMode::Silicon {
                    self.linear_attention(op)
                } else {
                    Ok(())
                }
            }
            KimiK31FusedAllReduce(op) => op.validate_database(self.db),
            KimiK31FusedMoe(op) => op.validate_readiness(self.db),
            MeasuredComposite(op) => {
                op.validate()?;
                op.validate_database(self.db)
            }
            Mhc(_) => self.any(&["mhc_module_perf.parquet"]),
            WideEpContextMla(_) => self.any(&["wideep_context_mla_perf.parquet"]),
            WideEpGenerationMla(_) => self.any(&["wideep_generation_mla_perf.parquet"]),
            DsaContext(module) => {
                self.any(&["dsa_context_module_perf.parquet"])?;
                if module.cp_size > 1 {
                    let prefix =
                        crate::perf_database::dsa::dsa_sparse_file_prefix(&module.architecture);
                    self.any(&[&format!("{prefix}_mqa_logits_module_perf.parquet")])?;
                    self.any(&[&format!("{prefix}_topk_module_perf.parquet")])?;
                }
                Ok(())
            }
            DsaGeneration(_) => self.any(&["dsa_generation_module_perf.parquet"]),
            MsaContext(_) | MsaGeneration(_) => {
                let phase = if matches!(op, MsaContext(_)) {
                    "context"
                } else {
                    "generation"
                };
                let own = format!("msa_{phase}_module_perf.parquet");
                if self.db.database_mode != DatabaseMode::Empirical && self.has(&own)? {
                    return Ok(());
                }
                if self.db.database_mode != DatabaseMode::Silicon
                    && self.db.transfer_policy.contains(TransferKind::XOp)
                {
                    return self.any(&[&format!("dsa_{phase}_module_perf.parquet")]);
                }
                self.any(&[&own])
            }
            Dsv4Context(module) | Dsv4Generation(module) => {
                use crate::perf_database::dsv4::AttnKind;
                let kind = match module.attn_kind {
                    AttnKind::Csa => "csa",
                    AttnKind::Hca => "hca",
                };
                let phase = if matches!(op, Dsv4Context(_)) {
                    "context"
                } else {
                    "generation"
                };
                self.any(&[&format!("dsv4_{kind}_{phase}_module_perf.parquet")])
            }
            Dsv4MegaMoe(_) => self.any(&["dsv4_megamoe_module_perf.parquet"]),
            MoeAllToAll(_) => self.any(&[
                "moe_a2a_perf.parquet",
                "wideep_deepep_ll_perf.parquet",
                "wideep_deepep_normal_perf.parquet",
                "trtllm_alltoall_perf.parquet",
            ]),
            MoeExpertCompute(_) => self.any(&[
                "moe_expert_compute_perf.parquet",
                "wideep_context_moe_perf.parquet",
                "wideep_generation_moe_perf.parquet",
                "wideep_moe_perf.parquet",
                "moe_perf.parquet",
            ]),
            CustomAllReduce(comm) if comm.tp_size > 1 => {
                if self.db.system_spec.node.num_gpus_per_node == 72
                    && comm.tp_size > 4
                    && matches!(
                        self.db.database_mode,
                        DatabaseMode::Silicon | DatabaseMode::Hybrid
                    )
                {
                    self.any(&["nccl_perf.parquet", "oneccl_perf.parquet"])
                } else {
                    self.any(&["custom_allreduce_perf.parquet"])
                }
            }
            Nccl(comm) if comm.num_gpus > 1 => {
                self.any(&["nccl_perf.parquet", "oneccl_perf.parquet"])
            }
            // Dispatch chooses its comm legs from topology at query time. A
            // single-rank graph needs no communication table.
            MoeDispatch(dispatch) if dispatch.moe_tp_size * dispatch.moe_ep_size > 1 => {
                self.any(&[
                    "custom_allreduce_perf.parquet",
                    "nccl_perf.parquet",
                    "oneccl_perf.parquet",
                    "trtllm_alltoall_perf.parquet",
                ])
            }
            Vision(_) => {
                self.any(&["gemm_perf.parquet"])?;
                self.any(&["encoder_attention_perf.parquet"])
            }
            Embedding(_) | Elementwise(_) | P2P(_) | CustomAllReduce(_) | Nccl(_)
            | MoeDispatch(_) => Ok(()),
            Glm53Attention(_) | Glm53Mhc(_) | Glm53Router(_) | Glm53Ffn(_) | Glm53Primitive(_) => {
                match self.db.database_mode {
                    DatabaseMode::Silicon => self.glm53_silicon(op),
                    DatabaseMode::Empirical => Err(AicError::EmpiricalNotImplemented(
                        "GLM-5.3-Flash has no empirical anchor".into(),
                    )),
                    _ => Ok(()),
                }
            }
            // Measured constants in the operator: no table to cover.
            Qwen38PrefillHost(_) | Qwen38MtpGraph(_) | Qwen38MtpIteration(_) => Ok(()),
            Qwen38Qsa(_) | Qwen38Ple(_) | Qwen38Hc(_) => match self.db.database_mode {
                DatabaseMode::Silicon => self.qwen38_silicon(op),
                DatabaseMode::Empirical => Err(AicError::EmpiricalNotImplemented(format!(
                    "Qwen3.8-Flash-Next {} has no empirical anchor",
                    op.name()
                ))),
                _ => Ok(()),
            },
            Dsv41Attention(_) | Dsv41Mhc(_) | Dsv41Engram(_) | Dsv41Linear(_) => {
                match self.db.database_mode {
                    DatabaseMode::Silicon => self.any(&["dsv41_module_perf.parquet"]),
                    DatabaseMode::Empirical => Err(AicError::EmpiricalNotImplemented(format!(
                        "DeepSeek-V4.1 {} has no empirical anchor",
                        op.name()
                    ))),
                    _ => Ok(()),
                }
            }
            // AFD comm ops compose the standard P2P/NCCL/ElementWise twins:
            // transfer and combine need no table of their own; the F-node
            // collectives need the NCCL table exactly when the twin
            // collective is active (multi-GPU node + one-to-one mapping) —
            // the same condition as the `Nccl` arm.
            AfdFAllGather(comm) | AfdFReduceScatter(comm)
                if comm.f_gpus_in_node() > 1
                    && comm.rank_mapping == crate::operators::AfdRankMapping::OneToOne =>
            {
                self.any(&["nccl_perf.parquet", "oneccl_perf.parquet"])
            }
            AfdTransfer(_) | AfdFAllGather(_) | AfdFReduceScatter(_) | AfdCombine(_) => Ok(()),
            Overlap(_) | Fallback(_) | TokenScale(_) | TokenSwitch(_) | FpmForward(_)
            | Dsv41Stage(_) | HostEmbedding(_) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::enums::TransferPolicy;
    use crate::config::PerfDbSources;
    use crate::operators::dsv4::{Dsv4MegaMoeOp, Dsv4ModuleOp};
    use crate::operators::op::{FallbackOp, OverlapOp};
    use crate::operators::{EmbeddingOp, GemmOp};
    use crate::perf_database::energy_test_fixtures::{Col, write_parquet};
    use crate::perfmodel::engine::{Engine, spec::EngineSpec};
    use std::sync::Arc;

    fn systems() -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        let spec = crate::test_systems::path("b200_sxm.yaml");
        std::fs::copy(spec, root.path().join("b200_sxm.yaml")).unwrap();
        std::fs::create_dir_all(root.path().join("data/b200_sxm/vllm/0.24.0")).unwrap();
        root
    }

    fn engine_readiness(db: PerfDatabase, op: Op) -> Result<(), AicError> {
        let config = serde_json::from_value(serde_json::json!({
            "schema_version": crate::ENGINE_CONFIG_SCHEMA_VERSION,
            "model_name": "readiness-fixture",
            "system_name": "b200_sxm", "backend": "vllm", "backend_version": "0.24.0",
            "tp_size": 1, "pp_size": 1, "database_mode": db.database_mode,
        }))
        .unwrap();
        let (context, generation) = if matches!(op, Op::Dsv4Generation(_)) {
            (vec![], vec![op])
        } else {
            (vec![op], vec![])
        };
        Engine::build(EngineSpec::new(config, context, generation), Arc::new(db))?
            .validate_forward_pass_readiness(crate::ForwardPassWorkerType::Aggregated)
    }

    fn dsv4_op(kind: &str, context: bool, cp: u32) -> Op {
        let module: Dsv4ModuleOp = serde_json::from_value(serde_json::json!({
            "name": "attention", "scale_factor": 1.0, "attn_kind": kind,
            "num_heads": 64, "native_heads": 64, "tp_size": 1, "cp_size": cp,
            "kv_cache_dtype": "bfloat16", "fmha_quant_mode": "bfloat16",
            "gemm_quant_mode": "bfloat16", "architecture": "DeepseekV4ForCausalLM",
        }))
        .unwrap();
        if context {
            Op::Dsv4Context(module)
        } else {
            Op::Dsv4Generation(module)
        }
    }

    fn table(path: &std::path::Path) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        write_parquet(path, &[Col::Str("kernel_source", vec!["fixture"])]);
    }

    #[test]
    fn nvfp4_kv_attention_has_no_op_level_data_outside_sol() {
        use crate::operators::GenerationAttentionOp;
        let root = systems();
        table(
            &root
                .path()
                .join("data/b200_sxm/vllm/0.24.0/generation_attention_perf.parquet"),
        );
        let op = |kv| {
            Op::GenerationAttention(GenerationAttentionOp::new(
                "generation_attention",
                8,
                1,
                128,
                kv,
            ))
        };
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Hybrid,
            DatabaseMode::Empirical,
            DatabaseMode::Sol,
        ] {
            let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                .unwrap()
                .with_mode(mode, TransferPolicy::ALL);
            validate(&db, [&op(KvCacheQuantMode::Fp8)].into_iter()).unwrap();
            match validate(&db, [&op(KvCacheQuantMode::Nvfp4)].into_iter()) {
                Ok(()) => assert_eq!(mode, DatabaseMode::Sol),
                // A missing-data error lets `auto` fall through to FPM data.
                Err(error) => assert!(
                    mode != DatabaseMode::Sol && error.is_missing_perf_data(),
                    "{mode:?}: {error}"
                ),
            }
        }
    }

    #[test]
    fn nvsa_nvfp4_readiness_uses_its_own_tables() {
        let root = systems();
        let data = root.path().join("data/b200_sxm/vllm/0.24.0");
        let module: crate::operators::NvsaModuleOp = serde_json::from_value(serde_json::json!({
            "name": "nvsa", "scale_factor": 1.0, "architecture": "test",
            "num_heads": 32, "num_kv_heads": 1, "head_dim": 256,
            "index_n_heads": 1, "index_kv_heads": 1, "index_head_dim": 128,
            "index_topk": 2048, "kv_cache_dtype": "nvfp4",
            "fmha_quant_mode": "bfloat16", "verify_width": 1,
        }))
        .unwrap();
        let context = Op::NvsaContext(module.clone());
        let generation = Op::NvsaGeneration(module);
        let db = || {
            PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                .unwrap()
                .with_mode(DatabaseMode::Silicon, TransferPolicy::ALL)
        };
        for op in [&context, &generation] {
            let error = validate(&db(), [op].into_iter()).unwrap_err();
            assert!(error.is_missing_perf_data());
            assert!(error.to_string().contains("nvsa_"), "{error}");
            assert!(!error.to_string().contains("no op-level attention data"));
        }
        table(&data.join("nvsa_context_module_perf.parquet"));
        table(&data.join("nvsa_generation_module_perf.parquet"));
        for op in [&context, &generation] {
            validate(&db(), [op].into_iter()).unwrap();
        }
    }

    #[test]
    fn fp8_compute_capability_is_checked_before_tables_and_sol() {
        let root = systems();
        for mode in [DatabaseMode::Silicon, DatabaseMode::Sol] {
            for sm in [Some(80), Some(86), Some(89), Some(90), None] {
                let path = root.path().join("b200_sxm.yaml");
                let mut spec: serde_yaml::Value =
                    serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
                spec["gpu"]["sm_version"] = serde_yaml::to_value(sm).unwrap();
                std::fs::write(path, serde_yaml::to_string(&spec).unwrap()).unwrap();
                let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                    .unwrap()
                    .with_mode(mode, TransferPolicy::ALL);
                let op = Op::Gemm(GemmOp::new("gemm", 16, 16, GemmQuantMode::Fp8Block));
                let result = validate(&db, [&op].into_iter());
                if sm.is_some_and(|value| value < 89) {
                    assert!(matches!(result, Err(AicError::InvalidEngineConfig(_))));
                } else {
                    assert!(!matches!(result, Err(AicError::InvalidEngineConfig(_))));
                }
                let op = Op::Gemm(GemmOp::new("gemm", 16, 16, GemmQuantMode::W4a16Nvfp4));
                assert!(!matches!(
                    validate(&db, [&op].into_iter()),
                    Err(AicError::InvalidEngineConfig(_))
                ));
            }
        }
    }

    /// First root whose readiness error is a missing-data miss is skipped.
    /// `build_native_candidate` continues on `AicError::is_missing_perf_data`,
    /// which includes this `PerfDatabase` result, and stops on any other error.
    fn first_ready<'a>(
        roots: &[&'a PerfDatabase],
        op: &FpmForwardOp,
    ) -> Result<&'a PerfDatabase, AicError> {
        let mut last = None;
        for db in roots {
            let wrapped = Op::FpmForward(op.clone());
            match validate(db, [&wrapped].into_iter()) {
                Ok(()) => return Ok(*db),
                Err(err) if err.is_missing_perf_data() => last = Some(err),
                Err(err) => return Err(err),
            }
        }
        Err(last.expect("at least one root"))
    }

    fn prefill_row(
        latency_ms: f64,
        power_w: f64,
        policy: &'static str,
        cap_mw: Option<i32>,
    ) -> crate::perf_database::fpm_forward::tests::RowSpec {
        use crate::perf_database::fpm_forward::tests::{PowerCell, RowSpec};
        RowSpec {
            workload_kind: "prefill",
            batch_size: 1,
            total_prefill_tokens: 1024,
            total_kv_read_tokens: 0,
            latency_ms,
            measurement: Some((policy, 1)),
            power_w: Some(PowerCell::Double(Some(power_w))),
            enforced_tgp_cap_mw: cap_mw,
            ..RowSpec::default()
        }
    }

    fn fpm_db(dir: &std::path::Path) -> PerfDatabase {
        let mut db = PerfDatabase::load(systems().path(), "b200_sxm", "vllm", "0.24.0").unwrap();
        db.set_fpm_forward_for_test(crate::perf_database::FpmForwardTable::new(
            dir.to_path_buf(),
            "b200_sxm",
            "vllm",
            "0.25.1",
        ));
        db
    }

    fn direct_prefill(cap_w: Option<f64>) -> FpmForwardOp {
        use crate::perf_database::fpm_forward::tests::default_identity;
        FpmForwardOp {
            tgp_cap_w: cap_w,
            dcp_size: None,
            batch_bracket_fallback: false,
            name: "fpm_forward_prefill".into(),
            phase: FpmPhase::Prefill,
            model_path: "org/model-a".into(),
            match_identity: default_identity(4),
            weight_bytes: 0.0,
            verify_width: 1,
            interpolation: FpmInterpolation::Direct,
            original_fmha_quant_mode: None,
            sol_ops: vec![],
        }
    }

    #[test]
    fn requested_tgp_cap_skips_a_root_without_tgp_limits() {
        use crate::perf_database::fpm_forward::{
            FPM_FORWARD_POWER_MEASUREMENT_POLICY, FPM_TGP_MEASUREMENT_POLICY, tests::write_pair,
        };
        // 512.5 W is the equal-weight midpoint of the 475 W and 550 W
        // endpoints. Both endpoints are 15 ms, so the blend is 15 ms.
        // Endpoint energy is 0.5*15*450 + 0.5*15*550 = 7500 W·ms.
        // The ordinary root's only latency is 40 ms, and the cap-aware
        // baseline is 9 ms at 650 W, so neither can produce 15 ms.
        let ordinary_dir = tempfile::tempdir().unwrap();
        write_pair(
            ordinary_dir.path(),
            &[prefill_row(
                40.0,
                650.0,
                FPM_FORWARD_POWER_MEASUREMENT_POLICY,
                None,
            )],
        );
        let cap_dir = tempfile::tempdir().unwrap();
        write_pair(
            cap_dir.path(),
            &[
                prefill_row(9.0, 650.0, FPM_TGP_MEASUREMENT_POLICY, None),
                prefill_row(15.0, 450.0, FPM_TGP_MEASUREMENT_POLICY, Some(475_000)),
                prefill_row(15.0, 550.0, FPM_TGP_MEASUREMENT_POLICY, Some(550_000)),
            ],
        );
        let ordinary = fpm_db(ordinary_dir.path());
        let cap_aware = fpm_db(cap_dir.path());
        let capped = direct_prefill(Some(512.5));
        let coords = [1.0, 1024.0, 0.0];

        for roots in [&[&ordinary, &cap_aware][..], &[&cap_aware, &ordinary][..]] {
            let selected = first_ready(roots, &capped).unwrap();
            let result = capped.query_totals(selected, &coords).unwrap();
            assert_eq!((result.latency_ms, result.energy_wms), (15.0, 7_500.0));
        }

        let missing = match first_ready(&[&ordinary], &capped) {
            Err(err) => err,
            Ok(_) => panic!("ordinary root must not satisfy a requested cap"),
        };
        assert!(
            matches!(missing, AicError::PerfDatabase(ref text) if text.contains("tgp_limits")),
            "{missing:#}"
        );
        assert!(missing.is_missing_perf_data());
        // A non-positive cap is invalid on every root, so selection stops
        // instead of treating it as a missing profile.
        let invalid = match first_ready(&[&ordinary, &cap_aware], &direct_prefill(Some(0.0))) {
            Err(err) => err,
            Ok(_) => panic!("a non-positive cap must fail readiness"),
        };
        assert!(
            matches!(invalid, AicError::InvalidEngineConfig(_)),
            "{invalid:#}"
        );
        assert!(!invalid.is_missing_perf_data());

        let uncapped = direct_prefill(None);
        let selected = first_ready(&[&ordinary, &cap_aware], &uncapped).unwrap();
        let result = uncapped.query_totals(selected, &coords).unwrap();
        assert_eq!(result.latency_ms, 40.0);

        // A cap inside the verified range with no measured bracket is still a
        // query-time miss. Readiness only requires the limits to be present.
        let below_brackets = direct_prefill(Some(400.0));
        first_ready(&[&cap_aware], &below_brackets).unwrap();
        assert!(matches!(
            below_brackets.query_totals(&cap_aware, &coords),
            Err(AicError::FpmQueryUnsupported(_))
        ));
    }

    #[test]
    fn a100_fpm_precision_is_checked_before_table_readiness() {
        use crate::perf_database::fpm_forward::tests::default_identity;
        let root = systems();
        let source = crate::test_systems::path("a100_sxm.yaml");
        std::fs::copy(source, root.path().join("a100_sxm.yaml")).unwrap();
        std::fs::create_dir_all(root.path().join("data/a100_sxm/vllm/0.24.0")).unwrap();
        let db = PerfDatabase::load(root.path(), "a100_sxm", "vllm", "0.24.0").unwrap();
        for (gemm, moe, rejected) in [
            ("fp8_block", "bfloat16", true),
            ("bfloat16", "fp8", true),
            ("w4a16_nvfp4", "w4a16_nvfp4", false),
            ("bfloat16", "bfloat16", false),
        ] {
            let mut identity = default_identity(4);
            identity[0] = gemm.into();
            identity[1] = moe.into();
            let op = FpmForwardOp {
                tgp_cap_w: None,
                name: "fpm_forward_decode".into(),
                phase: FpmPhase::Decode,
                model_path: "org/model-a".into(),
                match_identity: identity,
                weight_bytes: 0.0,
                verify_width: 1,
                interpolation: FpmInterpolation::Direct,
                sol_ops: vec![],
                original_fmha_quant_mode: None,
                dcp_size: None,
                batch_bracket_fallback: false,
            };
            let error = validate_fpm(&db, &op).unwrap_err();
            assert_eq!(matches!(error, AicError::InvalidEngineConfig(_)), rejected);
            if rejected {
                assert!(
                    error
                        .to_string()
                        .contains("GPU a100_sxm (SM80) does not support FP8")
                );
            }
        }
    }

    #[test]
    fn glm53_hopper_fp8_kv_admission_tracks_runtime_fixes() {
        let root = systems();
        let path = root.path().join("b200_sxm.yaml");
        let mut spec: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        spec["gpu"]["sm_version"] = serde_yaml::to_value(90).unwrap();
        std::fs::write(path, serde_yaml::to_string(&spec).unwrap()).unwrap();

        // Stable upstream release boundaries; prereleases of the first fixed
        // version and unknown labels do not establish that the fix is present.
        for (backend, version, supported) in [
            ("vllm", "0.31.0", false),
            ("vllm", "0.32.0rc1", false),
            ("vllm", "0.32.0", true),
            ("vllm", "0.32.0+cu130", true),
            ("vllm", "0.33.0", true),
            ("sglang", "0.5.20", false),
            ("sglang", "0.5.21", false),
            ("sglang", "0.5.22.dev1", false),
            ("sglang", "0.5.22", true),
            ("sglang", "0.5.22.post1", true),
            ("sglang", "main", false),
        ] {
            for mode in [
                DatabaseMode::Silicon,
                DatabaseMode::Hybrid,
                DatabaseMode::Sol,
            ] {
                let mut db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                    .unwrap()
                    .with_mode(mode, TransferPolicy::ALL);
                db.tables_mut().version = version.into();
                let mut sparse = crate::operators::glm53flash::tests::attention("sparse_mla");
                sparse.backend = backend.into();
                sparse.checkpoint_format = "fp8".into();
                let op = Op::TokenScale(crate::operators::op::TokenScaleOp {
                    op: Box::new(Op::Glm53Attention(sparse.clone())),
                    numerator: 1,
                    denominator: 1,
                });
                let result = validate_glm53_kv(&db, [&op].into_iter());
                assert_eq!(result.is_ok(), supported, "{backend} {version}: {result:?}");
                if supported {
                    let ready = validate(&db, [&op].into_iter());
                    if mode == DatabaseMode::Silicon {
                        // Reopening the runtime path must not supply missing
                        // measurements or silently switch the FP8 identity.
                        assert!(matches!(ready, Err(AicError::PerfDatabase(_))), "{ready:?}");
                    } else {
                        ready.unwrap();
                    }
                }
                sparse.kv_cache_dtype = KvCacheQuantMode::Bfloat16;
                validate_glm53_kv_capability(&db, &sparse).unwrap();
            }
        }
    }

    #[test]
    fn glm53_fp8_sparse_kv_is_rejected_on_sm90_in_every_mode() {
        let root = systems();
        for (sm, rejected) in [
            (Some(90), true),
            (Some(100), false),
            (Some(103), false),
            (None, false),
        ] {
            let path = root.path().join("b200_sxm.yaml");
            let mut spec: serde_yaml::Value =
                serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            spec["gpu"]["sm_version"] = serde_yaml::to_value(sm).unwrap();
            std::fs::write(path, serde_yaml::to_string(&spec).unwrap()).unwrap();
            for mode in [
                DatabaseMode::Silicon,
                DatabaseMode::Hybrid,
                DatabaseMode::Sol,
            ] {
                let mut db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                    .unwrap()
                    .with_mode(mode, TransferPolicy::ALL);
                for backend in ["vllm", "sglang"] {
                    db.tables_mut().version = match backend {
                        "vllm" => "0.31.0",
                        _ => "0.5.20",
                    }
                    .into();
                    let mut sparse = crate::operators::glm53flash::tests::attention("sparse_mla");
                    sparse.backend = backend.into();
                    sparse.checkpoint_format = "fp8".into();
                    let mut bf16 = sparse.clone();
                    bf16.kv_cache_dtype = KvCacheQuantMode::Bfloat16;
                    let kda = crate::operators::glm53flash::tests::attention("kda");
                    let fp8 = Op::Glm53Attention(sparse);
                    let result = validate(&db, [&fp8].into_iter());
                    let wrapped = Op::TokenScale(crate::operators::op::TokenScaleOp {
                        op: Box::new(fp8.clone()),
                        numerator: 1,
                        denominator: 1,
                    });
                    let nested = validate(&db, [&wrapped].into_iter());
                    if rejected {
                        for error in [result.unwrap_err(), nested.unwrap_err()] {
                            assert!(matches!(error, AicError::InvalidEngineConfig(_)), "{error}");
                            let text = error.to_string();
                            assert!(text.contains("SM90") && text.contains("bfloat16"), "{text}");
                        }
                    } else {
                        assert!(!matches!(result, Err(AicError::InvalidEngineConfig(_))));
                        assert!(!matches!(nested, Err(AicError::InvalidEngineConfig(_))));
                    }
                    // BF16 latent KV and KDA layers are never refused here.
                    for op in [Op::Glm53Attention(bf16), Op::Glm53Attention(kda.clone())] {
                        assert!(!matches!(
                            validate(&db, [&op].into_iter()),
                            Err(AicError::InvalidEngineConfig(_))
                        ));
                    }
                }
            }
        }
    }

    #[test]
    fn glm53_fp8_sparse_kv_is_rejected_by_every_engine_build_on_sm90() {
        // Engine::build is shared by EngineHandle and the
        // forward-pass model, so the rule holds without readiness validation.
        let root = systems();
        for (sm, rejected) in [(Some(90), true), (Some(100), false), (None, false)] {
            let path = root.path().join("b200_sxm.yaml");
            let mut spec: serde_yaml::Value =
                serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            spec["gpu"]["sm_version"] = serde_yaml::to_value(sm).unwrap();
            std::fs::write(path, serde_yaml::to_string(&spec).unwrap()).unwrap();
            for mode in [DatabaseMode::Hybrid, DatabaseMode::Sol] {
                let build = |kv| {
                    let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                        .unwrap()
                        .with_mode(mode, TransferPolicy::ALL);
                    let config = serde_json::from_value(serde_json::json!({
                        "schema_version": crate::ENGINE_CONFIG_SCHEMA_VERSION,
                        "model_name": "glm-fixture",
                        "system_name": "b200_sxm", "backend": "vllm", "backend_version": "0.24.0",
                        "tp_size": 2, "pp_size": 1, "database_mode": mode,
                    }))
                    .unwrap();
                    let mut sparse = crate::operators::glm53flash::tests::attention("sparse_mla");
                    sparse.checkpoint_format = "fp8".into();
                    sparse.kv_cache_dtype = kv;
                    let mut decode = sparse.clone();
                    decode.is_context = false;
                    // Generation op nested in a token-scale wrapper.
                    let generation = Op::TokenScale(crate::operators::op::TokenScaleOp {
                        op: Box::new(Op::Glm53Attention(decode)),
                        numerator: 1,
                        denominator: 1,
                    });
                    Engine::build(
                        EngineSpec::new(config, vec![Op::Glm53Attention(sparse)], vec![generation]),
                        Arc::new(db),
                    )
                };
                match build(KvCacheQuantMode::Fp8) {
                    Err(error) => {
                        assert!(rejected, "{sm:?} {mode:?}: {error}");
                        assert!(matches!(error, AicError::InvalidEngineConfig(_)), "{error}");
                        assert!(error.to_string().contains("bfloat16"), "{error}");
                    }
                    Ok(_) => assert!(!rejected, "{sm:?} {mode:?}"),
                }
                build(KvCacheQuantMode::Bfloat16).unwrap();
            }
        }
    }

    #[test]
    fn glm53_fp8_sparse_kv_nested_in_fpm_sol_ops_is_rejected_at_engine_build_on_sm90() {
        use crate::perf_database::fpm_forward::tests::default_identity;
        let root = systems();
        let path = root.path().join("b200_sxm.yaml");
        let mut spec: serde_yaml::Value =
            serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        spec["gpu"]["sm_version"] = serde_yaml::to_value(Some(90)).unwrap();
        std::fs::write(path, serde_yaml::to_string(&spec).unwrap()).unwrap();
        let build = |kv| {
            let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                .unwrap()
                .with_mode(DatabaseMode::Sol, TransferPolicy::ALL);
            let config = serde_json::from_value(serde_json::json!({
                "schema_version": crate::ENGINE_CONFIG_SCHEMA_VERSION,
                "model_name": "glm-fixture",
                "system_name": "b200_sxm", "backend": "vllm", "backend_version": "0.24.0",
                "tp_size": 2, "pp_size": 1, "database_mode": DatabaseMode::Sol,
            }))
            .unwrap();
            let mut sparse = crate::operators::glm53flash::tests::attention("sparse_mla");
            sparse.checkpoint_format = "fp8".into();
            sparse.kv_cache_dtype = kv;
            let fpm = |phase: FpmPhase, sparse: crate::operators::glm53flash::Glm53AttentionOp| {
                Op::FpmForward(FpmForwardOp {
                    tgp_cap_w: None,
                    name: format!("fpm_forward_{}", phase.as_str()),
                    phase,
                    model_path: "org/model-a".into(),
                    match_identity: default_identity(2),
                    weight_bytes: 0.0,
                    verify_width: 1,
                    interpolation: FpmInterpolation::Sol,
                    sol_ops: vec![Op::TokenScale(crate::operators::op::TokenScaleOp {
                        op: Box::new(Op::Glm53Attention(sparse)),
                        numerator: 1,
                        denominator: 1,
                    })],
                    original_fmha_quant_mode: None,
                    dcp_size: None,
                    batch_bracket_fallback: false,
                })
            };
            let mut decode = sparse.clone();
            decode.is_context = false;
            Engine::build(
                EngineSpec::new(
                    config,
                    vec![fpm(FpmPhase::Prefill, sparse)],
                    vec![fpm(FpmPhase::Decode, decode)],
                ),
                Arc::new(db),
            )
        };
        let error = build(KvCacheQuantMode::Fp8)
            .err()
            .expect("SM90 FP8 KV in sol_ops");
        assert!(matches!(error, AicError::InvalidEngineConfig(_)), "{error}");
        let text = error.to_string();
        for needle in ["SM90", "sparse-MLA KV", "bfloat16"] {
            assert!(text.contains(needle), "{needle}: {text}");
        }
        build(KvCacheQuantMode::Bfloat16).expect("BF16 KV in sol_ops builds on SM90");
    }

    #[test]
    fn glm53_silicon_admits_only_exact_runtime_generic_tables() {
        const RUNTIME: &str = "0.31.0";
        let root = systems();
        let data = root.path().join("data/b200_sxm");
        // Earlier runtime rows exist; the requested GLM runtime has only GEMM.
        table(&data.join("mhc/vllm/0.24.0/mhc_module_perf.parquet"));
        table(&data.join("glm53_attention/vllm/0.24.0/glm53_attention_module_perf.parquet"));
        table(&data.join(format!("gemm/vllm/{RUNTIME}/gemm_perf.parquet")));
        let mhc: Op = serde_json::from_value(serde_json::json!({"Glm53Mhc": {
            "name": "mhc_pre_attn_1", "role": "pre", "backend": "vllm",
            "checkpoint_format": "fp8", "tp_size": 2, "is_context": true,
            "hidden_size": 4096, "hc_mult": 4, "sinkhorn_iters": 20,
        }}))
        .unwrap();
        let mut sparse_op = crate::operators::glm53flash::tests::attention("sparse_mla");
        sparse_op.checkpoint_format = "fp8".into();
        let sparse = Op::Glm53Attention(sparse_op.clone());
        let load_shared = |mode, shared| {
            PerfDatabase::load_resolved(
                root.path(),
                "b200_sxm",
                "vllm",
                RUNTIME,
                shared,
                false,
                false,
            )
            .unwrap()
            .with_mode(mode, TransferPolicy::ALL)
        };
        let load = |mode| load_shared(mode, true);
        for op in [&mhc, &sparse] {
            let error = validate(&load(DatabaseMode::Silicon), [op].into_iter()).unwrap_err();
            assert!(error.to_string().contains("exact runtime"), "{error}");
            // HYBRID stays constructible; its fallbacks are labelled per query.
            validate(&load(DatabaseMode::Hybrid), [op].into_iter()).unwrap();
            validate(&load(DatabaseMode::Sol), [op].into_iter()).unwrap();
        }
        let mhc_table = data.join(format!("mhc/vllm/{RUNTIME}/mhc_module_perf.parquet"));
        std::fs::create_dir_all(mhc_table.parent().unwrap()).unwrap();
        let mhc_rows = |architecture| {
            [
                Col::Str("architecture", vec![architecture; 2]),
                Col::Str("op_name", vec!["pre"; 2]),
                Col::I64("num_tokens", vec![16, 1024]),
                Col::I64("hc_mult", vec![4; 2]),
                Col::I64("hidden_size", vec![4096; 2]),
                Col::F64("latency", vec![0.02, 0.04]),
                Col::Str("kernel_source", vec!["fixture"; 2]),
            ]
        };
        // Same-shape rows from another model are not GLM mHC evidence.
        write_parquet(&mhc_table, &mhc_rows("DeepseekV4ForCausalLM"));
        let error = validate(
            &load_shared(DatabaseMode::Silicon, false),
            [&mhc].into_iter(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("for role pre"), "{error}");
        write_parquet(
            &mhc_table,
            &mhc_rows(crate::operators::glm53flash::MHC_ARCHITECTURE),
        );
        let attention_table = data.join(format!(
            "glm53_attention/vllm/{RUNTIME}/glm53_attention_module_perf.parquet"
        ));
        // A present but invalid GLM attention table fails readiness through
        // the loader's validation instead of passing on row count.
        table(&attention_table);
        let error = validate(
            &load_shared(DatabaseMode::Silicon, false),
            [&sparse].into_iter(),
        )
        .unwrap_err();
        assert!(matches!(error, AicError::InvalidPerfData(_)), "{error}");
        write_parquet(
            &attention_table,
            &crate::perf_database::glm53flash::tests::rows(
                &sparse_op,
                &[(1, 0, 512, 1.0), (1, 0, 4096, 6.0)],
                "n/a",
            ),
        );
        // Valid rows for another geometry do not cover a TP4 or decode op.
        let mut tp4 = sparse_op.clone();
        tp4.tp_size = 4;
        tp4.num_heads = 16;
        let mut decode = sparse_op.clone();
        decode.is_context = false;
        for uncovered in [tp4, decode] {
            let error = validate(
                &load_shared(DatabaseMode::Silicon, false),
                [&Op::Glm53Attention(uncovered)].into_iter(),
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("rows for") && error.to_string().contains("exact"),
                "{error}"
            );
        }
        // The exact tables exist, but the shared layer would merge the
        // earlier runtime's mHC rows into the same reader.
        let error = validate(&load(DatabaseMode::Silicon), [&mhc].into_iter()).unwrap_err();
        assert!(
            error.to_string().contains("enable_shared_layer=False"),
            "{error}"
        );
        validate(
            &load_shared(DatabaseMode::Silicon, false),
            [&mhc, &sparse].into_iter(),
        )
        .unwrap();
        // A GLM boundary without a generic composition cannot be SILICON.
        let bare = Op::Glm53Attention(crate::operators::glm53flash::tests::attention("kda"));
        let error = validate(
            &load_shared(DatabaseMode::Silicon, false),
            [&bare].into_iter(),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("no measured generic composition"),
            "{error}"
        );
    }

    #[test]
    fn glm53_silicon_rejects_shared_layer_rows_from_another_runtime() {
        // Review probe: vLLM 0.31.0 has only a `post` mHC row and 0.30.0 a
        // 14 ms `pre` row with the same (hc_mult, hidden_size) key. With the
        // shared layer on, the generic reader answers GLM `pre` with the
        // borrowed row (7 ms per site, labelled silicon); readiness must
        // refuse that database, and without sharing the lookup must miss.
        use crate::operators::glm53flash::tests::{ctx, mhc_site};
        let root = tempfile::tempdir().unwrap();
        let systems = crate::test_systems::path("");
        std::fs::copy(systems.join("gb300.yaml"), root.path().join("gb300.yaml")).unwrap();
        let data = root.path().join("data/gb300/mhc/vllm");
        for (version, role, latency) in [("0.31.0", "post", 0.03), ("0.30.0", "pre", 14.0)] {
            let dir = data.join(version);
            std::fs::create_dir_all(&dir).unwrap();
            write_parquet(
                &dir.join("mhc_module_perf.parquet"),
                &[
                    Col::Str(
                        "architecture",
                        vec![crate::operators::glm53flash::MHC_ARCHITECTURE; 2],
                    ),
                    Col::Str("op_name", vec![role; 2]),
                    Col::I64("num_tokens", vec![16, 1024]),
                    Col::I64("hc_mult", vec![4; 2]),
                    Col::I64("hidden_size", vec![4096; 2]),
                    Col::F64("latency", vec![latency; 2]),
                    Col::Str("kernel_source", vec!["fixture"; 2]),
                ],
            );
        }
        let load = |shared| {
            PerfDatabase::load_resolved(
                root.path(),
                "gb300",
                "vllm",
                "0.31.0",
                shared,
                false,
                false,
            )
            .unwrap()
            .with_mode(DatabaseMode::Silicon, TransferPolicy::ALL)
        };
        let mut pre = mhc_site("pre");
        pre.backend = "vllm".into();
        let c = ctx(1024, 1, 0, false);
        let shared = load(true);
        let borrowed = pre.query(&shared, &c).unwrap();
        assert_eq!(borrowed.latency_ms, 7.0);
        let op = Op::Glm53Mhc(pre.clone());
        let error = validate(&shared, [&op].into_iter()).unwrap_err();
        assert!(
            error.to_string().contains("enable_shared_layer=False"),
            "{error}"
        );
        assert!(error.to_string().contains("0.30.0"), "{error}");
        let exact = load(false);
        // Without sharing, the exact runtime has no GLM `pre` row: readiness
        // and the lookup both miss.
        let error = validate(&exact, [&op].into_iter()).unwrap_err();
        assert!(error.to_string().contains("for role pre"), "{error}");
        assert!(pre.query(&exact, &c).is_err());
        // Every public entry point (forward-pass model, EngineHandle, CLI)
        // builds its engine through Engine::build, which enforces the same
        // restriction before any query.
        let build = |db: PerfDatabase| {
            let config = serde_json::from_value(serde_json::json!({
                "schema_version": crate::ENGINE_CONFIG_SCHEMA_VERSION,
                "model_name": "glm53-borrowed-mhc", "system_name": "gb300", "backend": "vllm",
                "backend_version": "0.31.0", "tp_size": 2, "pp_size": 1,
                "database_mode": DatabaseMode::Silicon,
            }))
            .unwrap();
            Engine::build(
                EngineSpec::new(config, vec![op.clone()], vec![]),
                Arc::new(db),
            )
        };
        let error = build(load(true)).err().unwrap();
        assert!(
            error.to_string().contains("enable_shared_layer=False"),
            "{error}"
        );
        build(load(false)).unwrap();
        let hybrid = load(true).with_mode(DatabaseMode::Hybrid, TransferPolicy::ALL);
        validate_glm53_sources(&hybrid, [&op].into_iter()).unwrap();
    }

    #[test]
    fn qwen38_silicon_rejects_hc_rows_borrowed_from_another_runtime() {
        // SGLang 0.5.23 holds only DeepSeek-V4 mHC rows and 0.5.21 a Qwen3.8
        // `mix` row. With the shared layer on, the merged mHC table would answer
        // the Qwen HC lookup with the 0.5.21 row; readiness must refuse it.
        use crate::operators::qwen38::{ARCHITECTURE, tests::hc};
        let write = |root: &std::path::Path, version: &str, architecture: &'static str| {
            let dir = root.join("data/gb300/mhc/sglang").join(version);
            std::fs::create_dir_all(&dir).unwrap();
            write_parquet(
                &dir.join("mhc_module_perf.parquet"),
                &[
                    Col::Str("architecture", vec![architecture; 2]),
                    Col::Str("op_name", vec!["mix"; 2]),
                    Col::I64("num_tokens", vec![16, 1024]),
                    Col::I64("hc_mult", vec![4; 2]),
                    Col::I64("hidden_size", vec![2560; 2]),
                    Col::F64("latency", vec![0.01; 2]),
                    Col::Str("kernel_source", vec!["fixture"; 2]),
                ],
            );
        };
        let database = |primary: &'static str, earlier: &'static str, shared| {
            let root = tempfile::tempdir().unwrap();
            let systems = crate::test_systems::path("");
            std::fs::copy(systems.join("gb300.yaml"), root.path().join("gb300.yaml")).unwrap();
            write(root.path(), "0.5.23", primary);
            write(root.path(), "0.5.21", earlier);
            let db = PerfDatabase::load_resolved(
                root.path(),
                "gb300",
                "sglang",
                "0.5.23",
                shared,
                false,
                false,
            )
            .unwrap()
            .with_mode(DatabaseMode::Silicon, TransferPolicy::ALL);
            (root, db)
        };
        let op = Op::Qwen38Hc(hc("mix"));
        let (_root, borrowed) = database("DeepseekV4ForCausalLM", ARCHITECTURE, true);
        let error = validate(&borrowed, [&op].into_iter()).unwrap_err();
        assert!(
            error.to_string().contains("enable_shared_layer=False"),
            "{error}"
        );
        assert!(error.to_string().contains("0.5.21"), "{error}");
        // Without sharing, the exact runtime has no Qwen3.8 rows: a miss.
        let (_root, exact) = database("DeepseekV4ForCausalLM", ARCHITECTURE, false);
        let error = validate(&exact, [&op].into_iter()).unwrap_err();
        assert!(error.to_string().contains("has no"), "{error}");
        // Qwen3.8 rows on the exact runtime and another model's rows earlier
        // (the published layout) pass with the shared layer on.
        let (_root, published) = database(ARCHITECTURE, "DeepseekV4ForCausalLM", true);
        validate(&published, [&op].into_iter()).unwrap();
    }

    #[test]
    fn direct_fpm_readiness_requires_genuine_rows_only_for_requested_phases() {
        use crate::perf_database::fpm_forward::tests::{RowSpec, default_identity, write_pair};

        for missing_phase in [FpmPhase::Prefill, FpmPhase::Decode] {
            for fake_only in [false, true] {
                let root = systems();
                let data = root.path().join("data/b200_sxm/vllm/0.25.1");
                std::fs::create_dir_all(&data).unwrap();
                let present_phase = match missing_phase {
                    FpmPhase::Prefill => FpmPhase::Decode,
                    FpmPhase::Decode => FpmPhase::Prefill,
                };
                let row = |phase: FpmPhase, regime| RowSpec {
                    workload_kind: phase.as_str(),
                    total_prefill_tokens: if phase == FpmPhase::Prefill { 8 } else { 0 },
                    kv_seed_regime: Some(regime),
                    ..RowSpec::default()
                };
                let mut rows = vec![row(present_phase, "real_kv")];
                if fake_only {
                    rows.push(row(missing_phase, "fake_fallback"));
                }
                write_pair(&data, &rows);
                let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.25.1").unwrap();
                let op = |phase: FpmPhase| {
                    Op::FpmForward(FpmForwardOp {
                        tgp_cap_w: None,
                        dcp_size: None,
                        batch_bracket_fallback: false,
                        name: format!("fpm_forward_{}", phase.as_str()),
                        phase,
                        model_path: "org/model-a".into(),
                        match_identity: default_identity(4),
                        weight_bytes: 0.0,
                        verify_width: 1,
                        interpolation: FpmInterpolation::Direct,
                        sol_ops: vec![],
                        original_fmha_quant_mode: None,
                    })
                };
                let present = op(present_phase);
                let missing = op(missing_phase);
                // A single-phase operation requires only its own measurements.
                validate(&db, [&present].into_iter()).unwrap();
                for requested in [vec![&missing], vec![&present, &missing]] {
                    let error = validate(&db, requested.into_iter())
                        .unwrap_err()
                        .to_string();
                    assert!(error.contains(missing_phase.as_str()), "{error}");
                    assert!(error.contains("no genuine measurements"), "{error}");
                    assert!(error.contains("Collect genuine"), "{error}");
                    assert!(error.contains(data.to_str().unwrap()), "{error}");
                }
            }
        }
    }

    #[test]
    fn dsv41_stage_requires_measured_module_for_silicon() {
        use crate::operators::dsv41::{Dsv41LinearOp, Dsv41StageOp};
        let root = systems();
        let stage = Op::Dsv41Stage(Dsv41StageOp {
            name: "stage".into(),
            is_context: true,
            decoder_replay: true,
            bounded: true,
            window_size: 128,
            children: vec![Op::Dsv41Linear(Dsv41LinearOp {
                name: "projection".into(),
                n: 16,
                k: 16,
                quant_mode: GemmQuantMode::Fp8Block,
            })],
        });
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Empirical,
            DatabaseMode::Hybrid,
            DatabaseMode::Sol,
            DatabaseMode::SolFull,
        ] {
            let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                .unwrap()
                .with_mode(mode, TransferPolicy::ALL);
            assert_eq!(
                validate(&db, [&stage].into_iter()).is_ok(),
                !matches!(mode, DatabaseMode::Silicon | DatabaseMode::Empirical)
            );
        }
        table(
            &root
                .path()
                .join("data/b200_sxm/vllm/0.24.0/dsv41_module_perf.parquet"),
        );
        let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
            .unwrap()
            .with_mode(DatabaseMode::Silicon, TransferPolicy::ALL);
        assert!(validate(&db, [&stage].into_iter()).is_ok());
    }

    #[test]
    fn dsv4_requires_its_phase_module_not_an_auxiliary_table() {
        for kind in ["Csa", "Hca"] {
            for context in [true, false] {
                let root = systems();
                let data = root.path().join("data/b200_sxm/vllm/0.24.0");
                table(&data.join("dsv4_paged_mqa_logits_module_perf.parquet"));
                let load =
                    || PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0").unwrap();
                let phase = if context { "context" } else { "generation" };
                let required = format!("dsv4_{}_{phase}_module_perf.parquet", kind.to_lowercase());
                let error = engine_readiness(load(), dsv4_op(kind, context, 1)).unwrap_err();
                assert!(error.to_string().contains(&required), "{error}");
                table(&data.join(required));
                engine_readiness(load(), dsv4_op(kind, context, 1)).unwrap();
            }
        }
    }

    #[test]
    fn csa_context_parallel_requires_both_sparse_tables() {
        let mqa = "dsv4_paged_mqa_logits_module_perf.parquet";
        let topk = "dsv4_csa_topk_calib_perf.parquet";
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Hybrid,
            DatabaseMode::Empirical,
            DatabaseMode::Sol,
        ] {
            for present in [vec![], vec![mqa], vec![topk], vec![mqa, topk]] {
                let root = systems();
                let data = root.path().join("data/b200_sxm/vllm/0.24.0");
                if mode != DatabaseMode::Sol {
                    table(&data.join("dsv4_csa_context_module_perf.parquet"));
                    table(&data.join("dsv4_hca_context_module_perf.parquet"));
                }
                for name in &present {
                    table(&data.join(name));
                }
                let load = || {
                    PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                        .unwrap()
                        .with_mode(mode, TransferPolicy::ALL)
                };
                assert_eq!(
                    engine_readiness(load(), dsv4_op("Csa", true, 2)).is_ok(),
                    present.len() == 2,
                    "{mode:?}, {present:?}"
                );
                engine_readiness(load(), dsv4_op("Hca", true, 2)).unwrap();
            }
        }
    }

    #[test]
    fn megamoe_readiness_uses_only_the_resolved_primary() {
        let root = systems();
        let name = "dsv4_megamoe_module_perf.parquet";
        let family = root.path().join("data/b200_sxm/moe/vllm/0.24.0").join(name);
        table(&family);
        let op = || {
            Op::Dsv4MegaMoe(Dsv4MegaMoeOp {
                name: "megamoe".into(),
                scale_factor: 1.0,
                hidden_size: 4096,
                inter_size: 2048,
                topk: 8,
                num_experts: 256,
                moe_tp_size: 1,
                moe_ep_size: 8,
                quant_mode: crate::common::enums::MoeQuantMode::Fp8,
                workload_distribution: "balanced".into(),
                is_context: true,
                source_policy: "primary".into(),
                pre_dispatch: "none".into(),
                num_fused_shared_experts: 0,
                kernel_source: "fixture".into(),
                kernel_dtype: "fp8".into(),
            })
        };
        let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0").unwrap();
        assert_eq!(db.dsv4_megamoe.primary_path(), family);
        engine_readiness(db, op()).unwrap();

        let custom = root.path().join("custom.parquet");
        table(&custom);
        for primary in [&custom, &root.path().join("missing.parquet")] {
            // MegaMoE ignores row filters and additional sources at query time.
            let sources = PerfDbSources::from([(
                name.into(),
                vec![
                    PerfSource(primary.clone(), Some(vec!["excluded".into()])),
                    PerfSource(family.clone(), None),
                ],
            )]);
            let db = PerfDatabase::load_with_sources(
                root.path(),
                "b200_sxm",
                "vllm",
                "0.24.0",
                &sources,
            )
            .unwrap();
            assert_eq!(db.dsv4_megamoe.primary_path(), primary);
            assert_eq!(engine_readiness(db, op()).is_ok(), primary == &custom);
        }
    }

    #[test]
    fn absent_tables_respect_modes_and_composite_fallbacks() {
        let root = systems();
        let gemm = Op::Gemm(GemmOp::new("gemm", 16, 16, GemmQuantMode::Bfloat16));
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Hybrid,
            DatabaseMode::Empirical,
            DatabaseMode::Sol,
        ] {
            let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                .unwrap()
                .with_mode(mode, TransferPolicy::ALL);
            assert_eq!(
                validate(&db, [&gemm].into_iter()).is_ok(),
                mode == DatabaseMode::Sol
            );
            let fallback = Op::Fallback(FallbackOp::new(
                "fallback",
                gemm.clone(),
                vec![Op::Embedding(EmbeddingOp::new(
                    "embedding",
                    16,
                    16,
                    GemmQuantMode::Bfloat16,
                ))],
            ));
            validate(&db, [&fallback].into_iter()).unwrap();
            let overlap = Op::Overlap(OverlapOp::new(
                "overlap",
                vec![fallback],
                vec![gemm.clone()],
            ));
            assert_eq!(
                validate(&db, [&overlap].into_iter()).is_ok(),
                mode == DatabaseMode::Sol
            );
        }
    }

    /// Either branch of a token switch can run, so readiness needs the data of
    /// both: a GEMM without `gemm_perf` rows fails whether it runs at or above
    /// `max_tokens`, except under SOL.
    #[test]
    fn token_switch_needs_the_rows_of_both_branches() {
        use crate::operators::TokenSwitchOp;
        let root = systems();
        let gemm = Op::Gemm(GemmOp::new("gemm", 16, 16, GemmQuantMode::Bfloat16));
        let embedding = Op::Embedding(EmbeddingOp::new(
            "embedding",
            16,
            16,
            GemmQuantMode::Bfloat16,
        ));
        // Both 16 x 16 BF16 ops hold 512 B, so any pairing keeps the weights equal.
        let switch = |at_most: &Op, above: &Op| {
            Op::TokenSwitch(TokenSwitchOp {
                name: "switch".into(),
                max_tokens: 1024,
                at_most: Box::new(at_most.clone()),
                above: vec![above.clone()],
            })
        };
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Hybrid,
            DatabaseMode::Empirical,
            DatabaseMode::Sol,
        ] {
            let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                .unwrap()
                .with_mode(mode, TransferPolicy::ALL);
            validate(&db, [&switch(&embedding, &embedding)].into_iter()).unwrap();
            for op in [switch(&gemm, &embedding), switch(&embedding, &gemm)] {
                let result = validate(&db, [&op].into_iter());
                if mode == DatabaseMode::Sol {
                    result.unwrap();
                } else {
                    let error = result.unwrap_err().to_string();
                    assert!(error.contains("no rows in gemm_perf.parquet"), "{error}");
                }
            }
        }
    }

    #[test]
    fn kimi_curve_requires_ready_children_for_unmeasured_shapes() {
        let root = tempfile::tempdir().unwrap();
        let spec = crate::test_systems::path("gb300.yaml");
        std::fs::copy(spec, root.path().join("gb300.yaml")).unwrap();
        std::fs::create_dir_all(root.path().join("data/gb300/sglang/0.5.21")).unwrap();
        let db = PerfDatabase::load(root.path(), "gb300", "sglang", "0.5.21").unwrap();
        let curve: Op = serde_json::from_value(serde_json::json!({
            "KimiK31FusedAllReduce": {"name": "fused_ar", "scale_factor": 1.0,
                "cells": [{"batch": 1, "past": 512, "exposed_ms": 0.05}]}
        }))
        .unwrap();
        let child = crate::operators::CustomAllReduceOp::new("ar", 1.0, 3584, 8);
        let norm = crate::operators::ElementwiseOp::new("norm", 8192.0);
        let mut group = FallbackOp::new(
            "fallback",
            curve,
            vec![Op::CustomAllReduce(child), Op::Elementwise(norm)],
        );
        let fallback = Op::Fallback(group.clone());
        let error = validate(&db, [&fallback].into_iter()).unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("custom_allreduce_perf.parquet"),
            "{message}"
        );
        // Both diagnostics use the TP8 ring bound and the norm's memory traffic,
        // even at a measured coordinate and with no silicon component table.
        let ctx = crate::operators::RuntimeContext {
            s: 513,
            ..Default::default()
        };
        let ring_ms =
            2.0 * (7.0 / 8.0) * (3584.0 * 2.0) / db.system_spec.get_p2p_bandwidth(8) * 1000.0;
        let expected_ms = ring_ms + 8192.0 / db.system_spec.gpu.mem_bw * 1000.0;
        let diagnostic = db.sol_full_view();
        let result = fallback.query(&diagnostic, &ctx).unwrap();
        assert_eq!(
            (result.source, result.latency_ms),
            (crate::operators::Source::Sol, expected_ms)
        );
        let roofline =
            |op| crate::operators::fpm_sol::op_sol_latency_ms(op, &db, 1.0, 1.0, 512.0, 0.0);
        assert!(
            matches!(roofline(&group.primary), Err(AicError::PerfDatabase(s)) if s == "Kimi fused all-reduce and MoE calibrations use component SOL models")
        );
        assert_eq!(roofline(&fallback).unwrap(), expected_ms);

        // A child that needs measured data even in SOL_FULL propagates its miss.
        group.fallback.push(dsv4_op("Csa", true, 2));
        assert!(matches!(Op::Fallback(group).query(&diagnostic, &ctx),
            Err(AicError::PerfDatabase(s)) if s.contains("sparse tables")));

        let mut moe = crate::perfmodel::engine::spec::tests::all_op_variants()
            .into_iter()
            .find(|op| matches!(op, Op::KimiK31FusedMoe(_)))
            .unwrap();
        assert!(matches!(
            validate(&db, [&moe].into_iter()),
            Err(AicError::InvalidEngineConfig(_))
        ));
        let Op::KimiK31FusedMoe(curve) = &mut moe else {
            unreachable!()
        };
        curve.expert.scale_factor = 92.0;
        curve.expert.moe_kernel_source = Some(crate::operators::kimi_fused_moe::KERNEL.into());
        assert!(needs_component_fallback(&moe));
        let wrapped = Op::Fallback(FallbackOp::new("moe", moe, vec![]));
        assert!(
            matches!(validate(&db, [&wrapped].into_iter()), Err(AicError::InvalidPerfData(s)) if s.contains("at 1 tokens"))
        );
    }

    /// A GEMM table with `fp8_static` rows prices `fp8_static` directly, so
    /// readiness asks for no `computescale` table. A low-precision input still
    /// needs `scale_matrix`. A table with only `fp8` rows keeps the derived
    /// path, which still needs `computescale`.
    #[test]
    fn fp8_static_direct_rows_drop_only_the_compute_scale_requirement() {
        fn gemm_root(dtype: &'static str) -> tempfile::TempDir {
            let root = systems();
            // No computescale file and no scale_matrix file.
            write_parquet(
                &root
                    .path()
                    .join("data/b200_sxm/vllm/0.24.0/gemm_perf.parquet"),
                &[
                    Col::Str("gemm_dtype", vec![dtype, dtype]),
                    Col::I64("m", vec![128, 256]),
                    Col::I64("n", vec![1024, 1024]),
                    Col::I64("k", vec![1024, 1024]),
                    Col::F64("latency", vec![0.5, 1.5]),
                ],
            );
            root
        }
        let plain = Op::Gemm(GemmOp::new("gemm", 1024, 1024, GemmQuantMode::Fp8Static));
        let low = Op::Gemm(GemmOp {
            low_precision_input: true,
            ..GemmOp::new("gemm", 1024, 1024, GemmQuantMode::Fp8Static)
        });
        let root = gemm_root("fp8_static");
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Hybrid,
            DatabaseMode::Empirical,
        ] {
            let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                .unwrap()
                .with_mode(mode, TransferPolicy::ALL);
            validate(&db, [&plain].into_iter()).unwrap();
            let err = validate(&db, [&low].into_iter()).unwrap_err();
            assert!(
                err.is_missing_perf_data() && err.to_string().contains("scale_matrix_perf.parquet"),
                "{mode:?}: {err}"
            );
        }
        // Readiness guarantees table availability, not quant-slice coverage
        // (the module contract; changing it is tracked by AISIM-2453). A
        // non-fp8 scale table is available but must fail loudly at query time.
        // Reopen the database for each immutable table snapshot.
        for dtype in ["fp8", "bfloat16"] {
            write_parquet(
                &root
                    .path()
                    .join("data/b200_sxm/vllm/0.24.0/scale_matrix_perf.parquet"),
                &[
                    Col::Str("quant_dtype", vec![dtype, dtype]),
                    Col::I64("m", vec![128, 256]),
                    Col::I64("k", vec![1024, 1024]),
                    Col::F64("latency", vec![0.1, 0.2]),
                ],
            );
            let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                .unwrap()
                .with_mode(DatabaseMode::Silicon, TransferPolicy::ALL);
            validate(&db, [&low].into_iter()).unwrap();
            let Op::Gemm(gemm) = &low else { unreachable!() };
            let result = gemm.query(&db, 192, None);
            if dtype == "fp8" {
                result.unwrap();
            } else {
                let err = result.unwrap_err();
                assert!(err.is_missing_perf_data(), "{err}");
                assert!(err.to_string().contains("quant 'fp8'"), "{err}");
            }
        }
        // Second root, same rows with gemm_dtype "fp8", checked in SILICON
        // only: the derived path still needs compute_scale, as before.
        let root_fp8 = gemm_root("fp8");
        let db_fp8 = PerfDatabase::load(root_fp8.path(), "b200_sxm", "vllm", "0.24.0")
            .unwrap()
            .with_mode(DatabaseMode::Silicon, TransferPolicy::ALL);
        let err = validate(&db_fp8, [&plain].into_iter()).unwrap_err();
        assert!(
            err.to_string().contains("computescale_perf.parquet"),
            "{err}"
        );
        // With a computescale table on that root, the plain op passes and a
        // low-precision input still needs scale_matrix, as before.
        table(
            &root_fp8
                .path()
                .join("data/b200_sxm/vllm/0.24.0/computescale_perf.parquet"),
        );
        validate(&db_fp8, [&plain].into_iter()).unwrap();
        let err = validate(&db_fp8, [&low].into_iter()).unwrap_err();
        assert!(
            err.is_missing_perf_data() && err.to_string().contains("scale_matrix_perf.parquet"),
            "{err}"
        );
    }

    /// Shape columns of `load_mamba2_parquet`.
    const MAMBA2_SHAPE: &[(&str, i64)] = &[
        ("d_model", 4096),
        ("d_state", 128),
        ("d_conv", 4),
        ("nheads", 128),
        ("head_dim", 64),
        ("n_groups", 8),
        ("chunk_size", 256),
    ];

    /// Shape columns shared by the GDN and KDA loaders.
    const DELTA_RULE_SHAPE: &[(&str, i64)] = &[
        ("d_model", 2048),
        ("d_conv", 4),
        ("num_k_heads", 16),
        ("head_k_dim", 128),
        ("num_v_heads", 32),
        ("head_v_dim", 128),
    ];

    /// State-space fixture rows, one row per kernel: the loader's key and axis columns,
    /// the family's `shape` columns, and a latency.
    fn state_space_rows(
        path: &std::path::Path,
        phase: &'static str,
        kernels: &[&'static str],
        shape: &[(&'static str, i64)],
    ) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let n = kernels.len();
        let mut cols = vec![
            Col::Str("kernel_source", kernels.to_vec()),
            Col::Str("phase", vec![phase; n]),
            Col::I64("batch_size", vec![1; n]),
            Col::I64("seq_len", vec![1024; n]),
        ];
        cols.extend(
            shape
                .iter()
                .map(|&(name, value)| Col::I64(name, vec![value; n])),
        );
        cols.push(Col::F64("latency", vec![1.0; n]));
        write_parquet(path, &cols);
    }

    fn linear_attention_db(
        root: &std::path::Path,
        backend: &str,
        version: &str,
        mode: DatabaseMode,
    ) -> PerfDatabase {
        PerfDatabase::load(root, "b200_sxm", backend, version)
            .unwrap()
            .with_mode(mode, TransferPolicy::ALL)
    }

    fn assert_typed_miss(result: Result<(), AicError>, table: &str, kernel: &str, phase: &str) {
        match result {
            Err(AicError::LinearAttentionDataMissing(message)) => {
                assert!(
                    message.contains(table)
                        && message.contains(&format!("kernel {kernel} ({phase})")),
                    "{message}"
                );
            }
            other => panic!("expected a typed {table} miss for {kernel}, got {other:?}"),
        }
    }

    /// Four table states per family under vLLM 0.24.0: no table, an empty
    /// table, a table without the kernel, a table with the kernel. Only
    /// SILICON refuses, and only when the kernel is absent.
    fn check_family_readiness(
        op: &Op,
        relative_table: &str,
        other_kernel: &'static str,
        kernel: &'static str,
        phase: &'static str,
        shape: &[(&'static str, i64)],
    ) {
        let table = relative_table.rsplit('/').next().unwrap();
        let states: [(Option<&[&'static str]>, bool); 4] = [
            (None, false),
            (Some(&[]), false),
            (Some(&[other_kernel]), false),
            (Some(&[kernel]), true),
        ];
        for (rows, ready) in states {
            let root = systems();
            if let Some(kernels) = rows {
                state_space_rows(&root.path().join(relative_table), phase, kernels, shape);
            }
            for mode in [
                DatabaseMode::Silicon,
                DatabaseMode::Hybrid,
                DatabaseMode::Empirical,
                DatabaseMode::Sol,
            ] {
                let db = linear_attention_db(root.path(), "vllm", "0.24.0", mode);
                let result = validate(&db, [op].into_iter());
                if mode != DatabaseMode::Silicon || ready {
                    result.unwrap_or_else(|e| panic!("{mode:?} rows={rows:?}: {e}"));
                    continue;
                }
                assert_typed_miss(result, table, kernel, phase);
            }
        }
    }

    #[test]
    fn mamba2_silicon_readiness_needs_rows_for_the_kernel_and_other_modes_do_not() {
        use crate::operators::Mamba2Op;
        let conv = Op::Mamba2(Mamba2Op {
            name: "context_mamba_conv1d".into(),
            scale_factor: 1.0,
            kernel_source: "causal_conv1d_fn".into(),
            phase: "context".into(),
            d_model: 4096,
            d_state: 128,
            d_conv: 4,
            nheads: 128,
            head_dim: 64,
            n_groups: 8,
            chunk_size: 256,
        });
        check_family_readiness(
            &conv,
            "data/b200_sxm/linear_attention/vllm/0.24.0/mamba2_perf.parquet",
            "mamba_chunk_scan_combined",
            "causal_conv1d_fn",
            "context",
            MAMBA2_SHAPE,
        );
        // The TensorRT-LLM rc29 decode alias counts for readiness; rc20 has no alias.
        let Op::Mamba2(mut update) = conv else {
            unreachable!()
        };
        update.name = "generation_mamba_ssm".into();
        update.kernel_source = "selective_state_update".into();
        update.phase = "generation".into();
        let update = Op::Mamba2(update);
        for (version, ready) in [("1.3.0rc29", true), ("1.3.0rc20", false)] {
            let root = systems();
            state_space_rows(
                &root.path().join(format!(
                    "data/b200_sxm/linear_attention/trtllm/{version}/mamba2_perf.parquet"
                )),
                "generation",
                &["selective_state_update_flashinfer"],
                MAMBA2_SHAPE,
            );
            let db = linear_attention_db(root.path(), "trtllm", version, DatabaseMode::Silicon);
            let result = validate(&db, [&update].into_iter());
            if ready {
                result.unwrap();
            } else {
                assert_typed_miss(
                    result,
                    "mamba2_perf.parquet",
                    "selective_state_update",
                    "generation",
                );
            }
            validate(
                &linear_attention_db(root.path(), "trtllm", version, DatabaseMode::Hybrid),
                [&update].into_iter(),
            )
            .unwrap();
        }
    }

    #[test]
    fn gdn_silicon_readiness_needs_rows_for_the_kernel_and_other_modes_do_not() {
        use crate::operators::GdnOp;
        let scan = Op::Gdn(GdnOp {
            name: "context_gdn_scan".into(),
            scale_factor: 1.0,
            kernel_source: "chunk_gated_delta_rule".into(),
            phase: "context".into(),
            d_model: 2048,
            d_conv: 4,
            num_k_heads: 16,
            head_k_dim: 128,
            num_v_heads: 32,
            head_v_dim: 128,
            mamba_ssm_dtype: "float32".into(),
            linear_attention_backend: None,
            draft_tokens: 0,
            linear_attention_verify_backend: None,
            linear_attention_replayssm_spec: false,
            linear_attention_prefill_backend: None,
        });
        check_family_readiness(
            &scan,
            "data/b200_sxm/linear_attention/vllm/0.24.0/gdn_perf.parquet",
            "causal_conv1d_fn",
            "chunk_gated_delta_rule",
            "context",
            DELTA_RULE_SHAPE,
        );
    }

    #[test]
    fn gdn_silicon_readiness_names_the_label_of_the_sglang_lane() {
        use crate::operators::GdnOp;
        // The Triton (logical) rows exist; the explicit FlashInfer prefill
        // lane reads its own label, which the table lacks.
        let root = systems();
        state_space_rows(
            &root
                .path()
                .join("data/b200_sxm/linear_attention/sglang/0.5.23/gdn_perf.parquet"),
            "context",
            &["chunk_gated_delta_rule"],
            DELTA_RULE_SHAPE,
        );
        let scan = |lane: Option<&str>| {
            Op::Gdn(GdnOp {
                name: "context_gdn_scan".into(),
                scale_factor: 1.0,
                kernel_source: "chunk_gated_delta_rule".into(),
                phase: "context".into(),
                d_model: 2048,
                d_conv: 4,
                num_k_heads: 16,
                head_k_dim: 128,
                num_v_heads: 32,
                head_v_dim: 128,
                mamba_ssm_dtype: "float32".into(),
                linear_attention_backend: lane.map(str::to_owned),
                draft_tokens: 0,
                linear_attention_verify_backend: None,
                linear_attention_replayssm_spec: false,
                linear_attention_prefill_backend: None,
            })
        };
        let db = linear_attention_db(root.path(), "sglang", "0.5.23", DatabaseMode::Silicon);
        // B200's default prefill lane for an FP32 state is Triton.
        validate(&db, [&scan(None)].into_iter()).unwrap();
        validate(&db, [&scan(Some("triton"))].into_iter()).unwrap();
        let result = validate(&db, [&scan(Some("flashinfer"))].into_iter());
        assert_typed_miss(
            result,
            "gdn_perf.parquet",
            "flashinfer_chunk_gated_delta_rule",
            "context",
        );
        let Err(AicError::LinearAttentionDataMissing(message)) =
            validate(&db, [&scan(Some("flashinfer"))].into_iter())
        else {
            unreachable!()
        };
        assert!(
            message.contains(
                "the SGLang flashinfer lane of chunk_gated_delta_rule with a float32 state"
            ),
            "{message}"
        );
        assert!(
            !message.contains("kernel chunk_gated_delta_rule ("),
            "{message}"
        );
    }

    fn kda_op(kernel: &str, phase: &str) -> Op {
        Op::Kda(crate::operators::KdaOp {
            name: format!("{phase}_kda_{kernel}"),
            scale_factor: 1.0,
            kernel_source: kernel.into(),
            phase: phase.into(),
            d_model: 2048,
            d_conv: 4,
            num_k_heads: 16,
            head_k_dim: 128,
            num_v_heads: 32,
            head_v_dim: 128,
            draft_tokens: 0,
            recurrent_state_dtype: None,
        })
    }

    #[test]
    fn kda_silicon_readiness_needs_rows_for_the_kernel_and_other_modes_do_not() {
        check_family_readiness(
            &kda_op("chunk_kda", "context"),
            "data/b200_sxm/kda/vllm/0.24.0/kda_perf.parquet",
            "causal_conv1d_fn_qkv3",
            "chunk_kda",
            "context",
            DELTA_RULE_SHAPE,
        );
        // The fused decode route covers the packed decode recurrence.
        let root = systems();
        state_space_rows(
            &root
                .path()
                .join("data/b200_sxm/kda/vllm/0.24.0/kda_perf.parquet"),
            "generation",
            &["kda_fused_decode"],
            DELTA_RULE_SHAPE,
        );
        let db = linear_attention_db(root.path(), "vllm", "0.24.0", DatabaseMode::Silicon);
        validate(
            &db,
            [&kda_op("fused_recurrent_kda_packed_decode", "generation")].into_iter(),
        )
        .unwrap();
        assert_typed_miss(
            validate(&db, [&kda_op("chunk_kda", "context")].into_iter()),
            "kda_perf.parquet",
            "chunk_kda",
            "context",
        );
    }

    #[test]
    fn glm53_silicon_probes_the_kda_kernels_of_its_measured_children() {
        // GLM-5.3-Flash on vLLM runs `causal_conv1d_fn` and `flashkda_fwd` in
        // context; the exact-runtime table must hold rows for both kernels.
        const RUNTIME: &str = "0.31.0";
        let mut attention = crate::operators::glm53flash::tests::attention("kda");
        attention.measured = vec![
            kda_op("causal_conv1d_fn", "context"),
            kda_op("flashkda_fwd", "context"),
        ];
        let op = Op::Glm53Attention(attention);
        for (kernels, ready) in [
            (&["causal_conv1d_fn", "flashkda_fwd"][..], true),
            (&["causal_conv1d_fn"][..], false),
        ] {
            let root = systems();
            state_space_rows(
                &root
                    .path()
                    .join(format!("data/b200_sxm/kda/vllm/{RUNTIME}/kda_perf.parquet")),
                "context",
                kernels,
                DELTA_RULE_SHAPE,
            );
            // The GLM pin only admits the exact runtime, so load it with the shared layer off.
            let db = PerfDatabase::load_resolved(
                root.path(),
                "b200_sxm",
                "vllm",
                RUNTIME,
                false,
                false,
                false,
            )
            .unwrap()
            .with_mode(DatabaseMode::Silicon, TransferPolicy::ALL);
            let result = validate(&db, [&op].into_iter());
            if ready {
                result.unwrap();
            } else {
                assert_typed_miss(result, "kda_perf.parquet", "flashkda_fwd", "context");
            }
        }
    }

    #[test]
    fn table_presence_honors_source_filters_and_empty_tables() {
        let root = systems();
        let data = root
            .path()
            .join("data/b200_sxm/vllm/0.24.0/gemm_perf.parquet");
        let gemm = Op::Gemm(GemmOp::new("gemm", 16, 16, GemmQuantMode::Bfloat16));
        for rows in [vec![], vec!["allowed"]] {
            write_parquet(&data, &[Col::Str("kernel_source", rows.clone())]);
            for filter in ["allowed", "excluded"] {
                let sources = PerfDbSources::from([(
                    "gemm_perf.parquet".into(),
                    vec![PerfSource(data.clone(), Some(vec![filter.into()]))],
                )]);
                let db = PerfDatabase::load_with_sources(
                    root.path(),
                    "b200_sxm",
                    "vllm",
                    "0.24.0",
                    &sources,
                )
                .unwrap();
                assert_eq!(
                    validate(&db, [&gemm].into_iter()).is_ok(),
                    !rows.is_empty() && filter == "allowed"
                );
            }
        }
    }

    #[test]
    fn moe_readiness_requires_eligible_or_exact_source_rows() {
        use crate::common::enums::MoeQuantMode;
        use crate::operators::MoeOp;

        let root = systems();
        let data = root
            .path()
            .join("data/b200_sxm/vllm/0.24.0/moe_perf.parquet");
        for eligibility in [None, Some(true), Some(false)] {
            let mut columns = vec![
                Col::Str("moe_dtype", vec!["fp8_block"]),
                Col::I64("num_tokens", vec![32]),
                Col::I64("hidden_size", vec![8192]),
                Col::I64("inter_size", vec![2048]),
                Col::I64("topk", vec![8]),
                Col::I64("num_experts", vec![256]),
                Col::I64("moe_tp_size", vec![1]),
                Col::I64("moe_ep_size", vec![1]),
                Col::Str("distribution", vec!["uniform"]),
                Col::Str("kernel_source", vec!["exact"]),
                Col::F64("latency", vec![0.25]),
            ];
            if let Some(eligible) = eligibility {
                columns.push(Col::Bool("default_eligible", vec![eligible]));
            }
            write_parquet(&data, &columns);
            for source in [None, Some("exact")] {
                let db = PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0").unwrap();
                let mut op = MoeOp::new(
                    "moe",
                    8192,
                    2048,
                    8,
                    256,
                    1,
                    1,
                    MoeQuantMode::Fp8Block,
                    "uniform",
                );
                op.moe_kernel_source = source.map(str::to_owned);
                let expected = source.is_some() || eligibility != Some(false);
                assert_eq!(engine_readiness(db, Op::Moe(op)).is_ok(), expected);
            }
        }
    }

    #[test]
    fn zipf_moe_readiness_requires_the_slice_in_silicon_and_hybrid() {
        use crate::common::enums::MoeQuantMode;
        use crate::operators::MoeOp;

        // zipf_1.04 rows at moe_ep 2 only; power_law_1.2 at moe_ep 4.
        let root = systems();
        write_parquet(
            &root
                .path()
                .join("data/b200_sxm/vllm/0.24.0/moe_perf.parquet"),
            &[
                Col::Str("moe_dtype", vec!["fp8_block"; 2]),
                Col::I64("num_tokens", vec![32; 2]),
                Col::I64("hidden_size", vec![2560; 2]),
                Col::I64("inter_size", vec![640; 2]),
                Col::I64("topk", vec![10; 2]),
                Col::I64("num_experts", vec![512; 2]),
                Col::I64("moe_tp_size", vec![1; 2]),
                Col::I64("moe_ep_size", vec![2, 4]),
                Col::Str("distribution", vec!["zipf_1.04", "power_law_1.2"]),
                Col::F64("latency", vec![0.14, 0.12]),
            ],
        );
        let op = |distribution: &str, ep: u32| {
            Op::Moe(MoeOp::new(
                "generation_gdn_moe",
                2560,
                640,
                10,
                512,
                1,
                ep,
                MoeQuantMode::Fp8Block,
                distribution,
            ))
        };
        for mode in [
            DatabaseMode::Silicon,
            DatabaseMode::Hybrid,
            DatabaseMode::Empirical,
            DatabaseMode::Sol,
        ] {
            let db = || {
                PerfDatabase::load(root.path(), "b200_sxm", "vllm", "0.24.0")
                    .unwrap()
                    .with_mode(mode, TransferPolicy::ALL)
            };
            assert!(
                engine_readiness(db(), op("zipf_1.04", 2)).is_ok(),
                "{mode:?}"
            );
            // Table presence is all other distributions need.
            assert!(
                engine_readiness(db(), op("power_law_1.2", 8)).is_ok(),
                "{mode:?}"
            );
            let missing = engine_readiness(db(), op("zipf_1.04", 4));
            if matches!(mode, DatabaseMode::Silicon | DatabaseMode::Hybrid) {
                let message = missing.expect_err("no zipf rows at moe_ep 4").to_string();
                assert!(
                    message.contains("routing distribution zipf_1.04")
                        && message.contains("moe_ep_size: 4")
                        && message.contains("unsupported until zipf_1.04 rows are collected"),
                    "{mode:?}: {message}"
                );
            } else {
                assert!(missing.is_ok(), "{mode:?}: {missing:?}");
            }
        }
    }
}
