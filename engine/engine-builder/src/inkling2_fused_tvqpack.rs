//! Self-contained single-backbone `Inkling-2 + JevMoRDecisionHead + ZeroInitGatedWriteback`
//! standalone `TVQPACK` v1.0 codec, Merkle-verified loader (`parent_reads == 0`), fused Loop-1/2/3
//! inference runtime with Aura Zone-A/C prefix caching, and 3-way writeback ablation harness.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_traits::Tokenizer;
use tensvode_core_types::{IsolationDomainId, TokenId};
use tensvode_engine_core::realtime::CancellationToken;
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_model_head::{JevMoRDecisionHead, WritebackSiteId, ZeroInitGatedWritebackModule};
use tensvode_model_ir::{HeadBundle, HeadTensorEntry, sha256_hex};

pub use crate::inkling2_decisions_logprobs::{
    DEFAULT_DECISION_WINDOW_STRIDE, DEFAULT_DECISION_WINDOW_TOKENS, Inkling2Loop1WindowBatch,
    Inkling2Loop1WindowProbe, TvqPackGenerateOptions, TvqPackTokenLogprob, TvqPackTopLogprobEntry,
    build_sliding_window_spans, compute_exact_vocab_token_logprob, select_window_frontier_offsets,
};
pub use crate::inkling2_fused_decode::{
    Inkling2CausalComputeAccel, Inkling2CausalDecodeSession, Inkling2CausalStepOutput,
};
use crate::inkling2_fused_decode::{Inkling2CausalGlobalParams, Inkling2CausalLayerParams};
pub use crate::inkling2_fused_math::{
    Utf8StreamByteBuffer, embed_inkling2_token_mean, run_inkling2_loop1_fast_pass,
    tokenize_inkling2_text,
};
use crate::inkling2_fused_math::{
    dequantize_experts_parallel, read_bytes, read_f32, read_f32_vec, read_str, read_u8, read_u32,
    sample_token_from_logits,
};
use crate::inkling2_gguf::format_inkling2_turn_prompt;
use crate::inkling2_group_quant::{Inkling2ExpertQuantFormat, Inkling2PackedExpertSlab};
use crate::inkling2_hf_causal_load::{
    decode_causal_global_params, decode_causal_layer_params, encode_causal_global_params,
    encode_causal_layer_params,
};
use crate::inkling2_native_bridge::{
    INKLING2_CONTEXT_BASELINE_1M, Inkling2SourceFormat, Inkling2TopologySpec, Inkling2WorkingLayer,
    Inkling2WorkingWeights,
};
pub use crate::inkling2_ssd_kv::Inkling2PrefixCacheStats;
use crate::inkling2_ssd_kv::{
    Inkling2L1PrefixCache, Inkling2SsdKvCache, prefill_with_l1_and_ssd_kv,
    resolve_inkling2_static_prefix_len,
};
use crate::qwen4_ssd_kv_bridge::SsdKvBridgeStats;
use crate::tvqpack_runtime::{TVQPACK_BASELINE_CONTEXT_TOKENS, TvqPackGenerateReport};

/// Canonical manifest schema identifier for standalone fused `Inkling-2 + JEV` `TVQPACK` dirs.
pub const INKLING2_FUSED_TVQPACK_SCHEMA: &str = "tv-tvqpack-inkling2/v1";

/// Canonical quantization codec identifier for fused `Inkling-2` per-group-32 MoE packages.
pub const INKLING2_FUSED_QUANT_CODEC: &str = "tvq.inkling2.mixed_q4g32_ste_v1";

/// Binary magic header for self-contained fused `Inkling-2` `payload.tvq` blobs.
pub const INKLING2_FUSED_PAYLOAD_MAGIC: &[u8; 8] = b"TVQINK2F";

/// Full Stage 0 -> Stage 4 provenance lineage recorded into `quant.manifest.json`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inkling2FusionLineage {
    pub abliteration_patch_sha256: Option<String>,
    pub sft_adapter_sha256: Option<String>,
    pub rl_adapter_sha256: Option<String>,
    pub merged_adapter_sha256: Option<String>,
    pub quant_codec: String,
}

impl Inkling2FusionLineage {
    #[must_use]
    pub fn with_abliteration(abliteration_patch_sha256: Option<&str>) -> Self {
        Self {
            abliteration_patch_sha256: abliteration_patch_sha256.map(ToOwned::to_owned),
            sft_adapter_sha256: None,
            rl_adapter_sha256: None,
            merged_adapter_sha256: None,
            quant_codec: Inkling2ExpertQuantFormat::default_from_env()
                .codec_name()
                .to_string(),
        }
    }
}

/// Evaluation mode for fused Loop-1 -> Loop-2/3 writeback steering and 3-way ablation proofs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Inkling2WritebackEvalMode {
    /// Normal production path: embedded `JevMoRDecisionHead` + trained `writeback_gate`.
    TrainedEmbedded,
    /// Ablation control 1: force `gate_alpha = 0.0` (bit-exact identity writeback).
    AblateAlphaZero,
    /// Online `gate_alpha` override for causal writeback sensitivity / A-B evaluation.
    OverrideGateAlpha { alpha: f32 },
    /// Ablation control 2: perturb embedded `JevMoRDecisionHead` weights by `+delta`.
    PerturbedJevHead { delta: f32 },
}

/// Explicit per-backend capability declaration (`J22`). Unverified combinations return
/// `false` / `CoreError::Unsupported` instead of silently diverging.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inkling2BackendCapabilities {
    pub backend_kind: String,
    pub causal_loop1_h1: bool,
    pub resident_gpu_loop1: bool,
    pub resident_gpu_causal_decode: bool,
    pub variable_depth: bool,
    pub dspark_speculative: bool,
    pub kv_ssd_paging: bool,
    pub writeback_single_step: bool,
    pub writeback_batch_prefill: bool,
    pub writeback_spec_verify: bool,
}

/// Cache epoch key binding model, adapter, head, writeback, depth, and generation so equal-length
/// prefixes across model/head/depth switches never collide (`J19`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FusedCacheEpochKey {
    pub payload_sha256: String,
    pub adapter_sha256: String,
    pub head_sha256: String,
    pub writeback_tag: String,
    pub depth: usize,
    pub generation: u64,
}

/// Output of a fused Loop-1 hidden extraction with Zone-A prefix reuse (Aura `fc12a72` compatible).
#[derive(Clone, Debug)]
pub struct Inkling2FusedLoop1Output {
    pub hidden: Vec<f32>,
    pub used_resident_gpu: bool,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub loop_passes_executed: u8,
    pub feature_mode: &'static str,
    pub layers_executed: usize,
}

/// Output of a fused Loop-1 -> Loop-2/3 forward pass with embedded JEV decision + writeback.
#[derive(Clone, Debug)]
pub struct Inkling2FusedForwardOutput {
    pub loop1_hidden: Vec<f32>,
    pub final_hidden: Vec<f32>,
    pub logits: Vec<f32>,
    pub decision_16d: [f32; 16],
    pub writeback_applied: bool,
    pub writeback_site: Option<WritebackSiteId>,
    pub writeback_gate_alpha: f32,
}

/// 3-way writeback ablation report proving that both `writeback_gate` (`alpha != 0`) and the
/// embedded `JevMoRDecisionHead` weights materially steer Loop-2/3 outputs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Inkling2WritebackAblationReport {
    pub trained_gate_alpha: f32,
    pub l2_diff_trained_vs_alpha0: f64,
    pub max_logit_diff_trained_vs_alpha0: f64,
    pub l2_diff_trained_vs_perturbed_head: f64,
    pub max_logit_diff_trained_vs_perturbed_head: f64,
    pub ablation_passed: bool,
}

/// Serializes full `Inkling2WorkingWeights` (with 2-bit group-symmetric `experts_w2`) and
/// optional embedded [`HeadBundle`] into a self-contained `TVQINK2F` binary payload.
///
/// Returns `(payload_bytes, unified_jev_head_sha256, writeback_enabled, writeback_site, gate_alpha)`.
#[allow(clippy::type_complexity)]
pub fn encode_inkling2_fused_payload(
    weights: &Inkling2WorkingWeights,
    jev_bundle: Option<&HeadBundle>,
) -> CoreResult<(
    Vec<u8>,
    Option<String>,
    bool,
    Option<WritebackSiteId>,
    Option<f32>,
    Inkling2PayloadBlockSummary,
)> {
    weights.spec.validate()?;
    let spec_json = serde_json::to_vec(&weights.spec)
        .map_err(|_| CoreError::Config("failed to serialize Inkling2TopologySpec"))?;
    let mut buf = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(INKLING2_FUSED_PAYLOAD_MAGIC);
    write_u32(&mut buf, 5); // payload format version 5: per-group-32 (Q4/Q2) packed MoE slabs + full causal params + unpadded_vocab
    write_bytes(&mut buf, &spec_json);
    write_f32_slice(&mut buf, &weights.embed_tokens);
    write_f32_slice(&mut buf, &weights.final_norm);
    write_f32_slice(&mut buf, &weights.lm_head);
    encode_causal_global_params(&mut buf, &weights.causal_global);
    write_u32(&mut buf, weights.layers.len() as u32);

    let n_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4);
    let q_fmt = Inkling2ExpertQuantFormat::default_from_env();
    let h = weights.spec.hidden_size;
    let inter = weights.spec.intermediate_size;
    let mut q4_slabs = 0_usize;
    let mut q2_slabs = 0_usize;
    let mut packed_bytes = 0_usize;
    let mut scale_bytes = 0_usize;
    let mut total_elems = 0_usize;
    for l in &weights.layers {
        write_u32(&mut buf, l.layer_idx as u32);
        buf.push(u8::from(l.in_loop_core));
        write_f32_slice(&mut buf, &l.attn_norm);
        write_f32_slice(&mut buf, &l.mlp_norm);
        write_f32_slice(&mut buf, &l.wq_du);
        write_f32_slice(&mut buf, &l.wk_dv);
        write_f32_slice(&mut buf, &l.wv_dv);
        write_f32_slice(&mut buf, &l.wo_ud);
        write_f32_slice(&mut buf, &l.router_weight);
        write_f32_slice(&mut buf, &l.router_bias);
        let s13_owned;
        let s13_ref = if let Some(ref s13) = l.packed_w13 {
            s13
        } else {
            s13_owned = Inkling2PackedExpertSlab::pack_from_f32_experts(
                &l.experts_w13,
                2 * inter,
                h,
                q_fmt,
                n_threads,
            )?;
            &s13_owned
        };
        s13_ref.encode_v5(&mut buf);
        match s13_ref.format {
            Inkling2ExpertQuantFormat::Group32Q4 => q4_slabs += 1,
            Inkling2ExpertQuantFormat::Group32Q2 => q2_slabs += 1,
        }
        packed_bytes += s13_ref.packed_bytes().len();
        scale_bytes += s13_ref.scales_u16().len() * 2;
        total_elems += s13_ref.n_experts * s13_ref.rows * s13_ref.cols;

        let s2_owned;
        let s2_ref = if let Some(ref s2) = l.packed_w2 {
            s2
        } else {
            s2_owned = Inkling2PackedExpertSlab::pack_from_f32_experts(
                &l.experts_w2,
                h,
                inter,
                q_fmt,
                n_threads,
            )?;
            &s2_owned
        };
        s2_ref.encode_v5(&mut buf);
        match s2_ref.format {
            Inkling2ExpertQuantFormat::Group32Q4 => q4_slabs += 1,
            Inkling2ExpertQuantFormat::Group32Q2 => q2_slabs += 1,
        }
        packed_bytes += s2_ref.packed_bytes().len();
        scale_bytes += s2_ref.scales_u16().len() * 2;
        total_elems += s2_ref.n_experts * s2_ref.rows * s2_ref.cols;
        encode_causal_layer_params(&mut buf, &l.causal);
    }
    let block_summary = Inkling2PayloadBlockSummary::from_counts(
        q4_slabs,
        q2_slabs,
        packed_bytes,
        scale_bytes,
        total_elems,
    );

    let mut jev_head_sha256 = None;
    let mut writeback_enabled = false;
    let mut wb_site = None;
    let mut wb_alpha = None;
    if let Some(bundle) = jev_bundle {
        let head = JevMoRDecisionHead::from_head_bundle(bundle)?;
        head.validate()?;
        if let Some(wb) = ZeroInitGatedWritebackModule::from_head_bundle(bundle)? {
            wb.validate()?;
            writeback_enabled = true;
            wb_site = Some(wb.site_id.clone());
            wb_alpha = Some(wb.gate_alpha);
        }
        // Unified canonical digest: ALWAYS `bundle.content_sha256()` (identical to `save_head_bundle_dir`).
        let unified_sha = bundle.content_sha256();
        jev_head_sha256 = Some(unified_sha);
        buf.push(1);
        encode_head_bundle(&mut buf, bundle)?;
    } else {
        buf.push(0);
    }

    Ok((
        buf,
        jev_head_sha256,
        writeback_enabled,
        wb_site,
        wb_alpha,
        block_summary,
    ))
}

/// Actual quantized block telemetry counted directly from encoded/decoded TVQPACK v5 slabs.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Inkling2PayloadBlockSummary {
    pub actual_block_codec: String,
    pub actual_avg_bits: f64,
    pub actual_q4_slabs: usize,
    pub actual_q2_slabs: usize,
    pub actual_packed_bytes: usize,
    pub actual_scale_bytes: usize,
    pub actual_total_elems: usize,
}

impl Inkling2PayloadBlockSummary {
    #[must_use]
    pub fn from_counts(
        q4_slabs: usize,
        q2_slabs: usize,
        packed_bytes: usize,
        scale_bytes: usize,
        total_elems: usize,
    ) -> Self {
        let actual_block_codec = match (q4_slabs, q2_slabs) {
            (q4, 0) if q4 > 0 => crate::inkling2_group_quant::INKLING2_CODEC_Q4_G32.to_string(),
            (0, q2) if q2 > 0 => crate::inkling2_group_quant::INKLING2_CODEC_Q2_G32.to_string(),
            (q4, q2) if q4 > 0 && q2 > 0 => "tvq.inkling2.mixed_q4_q2_g32_v1".to_string(),
            _ => "tvq.inkling2.unquantized_f32_v1".to_string(),
        };
        let actual_avg_bits = if total_elems > 0 {
            ((packed_bytes + scale_bytes) as f64) * 8.0 / (total_elems as f64)
        } else {
            0.0
        };
        Self {
            actual_block_codec,
            actual_avg_bits,
            actual_q4_slabs: q4_slabs,
            actual_q2_slabs: q2_slabs,
            actual_packed_bytes: packed_bytes,
            actual_scale_bytes: scale_bytes,
            actual_total_elems: total_elems,
        }
    }

    #[must_use]
    pub fn from_weights(weights: &Inkling2WorkingWeights) -> Self {
        let mut q4 = 0_usize;
        let mut q2 = 0_usize;
        let mut packed_bytes = 0_usize;
        let mut scale_bytes = 0_usize;
        let mut total_elems = 0_usize;
        for l in &weights.layers {
            for slab in [l.packed_w13.as_ref(), l.packed_w2.as_ref()]
                .into_iter()
                .flatten()
            {
                match slab.format {
                    Inkling2ExpertQuantFormat::Group32Q4 => q4 += 1,
                    Inkling2ExpertQuantFormat::Group32Q2 => q2 += 1,
                }
                packed_bytes += slab.packed_bytes().len();
                scale_bytes += slab.scales_u16().len() * 2;
                total_elems += slab.n_experts * slab.rows * slab.cols;
            }
        }
        Self::from_counts(q4, q2, packed_bytes, scale_bytes, total_elems)
    }
}

/// Builds the canonical `quant.manifest.json` separating planner choices from actual encoded block tags.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_inkling2_manifest_json(
    weights: &Inkling2WorkingWeights,
    lineage: &Inkling2FusionLineage,
    tokenizer_sha256: Option<&str>,
    jev_head_sha256: Option<&str>,
    writeback_enabled: bool,
    wb_site: Option<&WritebackSiteId>,
    wb_alpha: Option<f32>,
    protected_item_count: usize,
    payload_sha256: &str,
    payload_bytes: usize,
    merkle_root_sha256: &str,
    block_summary: &Inkling2PayloadBlockSummary,
    planned_choices: Vec<serde_json::Value>,
) -> serde_json::Value {
    let planned_codec = if lineage.quant_codec.trim().is_empty() {
        INKLING2_FUSED_QUANT_CODEC.to_string()
    } else {
        lineage.quant_codec.clone()
    };
    let actual_codec = block_summary.actual_block_codec.clone();
    serde_json::json!({
        "schema": INKLING2_FUSED_TVQPACK_SCHEMA,
        "model_type": weights.spec.model_type,
        "source_format": weights.source_format,
        "base_sha256": weights.base_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "context_baseline_tokens": weights.spec.context_baseline_tokens,
        "physical_layers": weights.spec.num_hidden_layers,
        "effective_layers_3pass": weights.spec.effective_layer_count(weights.spec.num_passes),
        "active_experts": weights.spec.n_routed_experts,
        "abliteration_patch_sha256": lineage.abliteration_patch_sha256,
        "sft_adapter_sha256": lineage.sft_adapter_sha256,
        "rl_adapter_sha256": lineage.rl_adapter_sha256,
        "adapter_sha256": lineage.merged_adapter_sha256,
        "planned_codec": planned_codec,
        "quant_codec": actual_codec,
        "actual_block_codec": block_summary.actual_block_codec,
        "actual_avg_bits": block_summary.actual_avg_bits,
        "actual_q4_slabs": block_summary.actual_q4_slabs,
        "actual_q2_slabs": block_summary.actual_q2_slabs,
        "actual_packed_bytes": block_summary.actual_packed_bytes,
        "actual_scale_bytes": block_summary.actual_scale_bytes,
        "actual_payload_bytes": payload_bytes,
        "jev_head_sha256": jev_head_sha256,
        "jev_head_source": jev_head_sha256.map(|_| "embedded"),
        "writeback_enabled": writeback_enabled,
        "writeback_layer": wb_site.map(|s| s.layer),
        "writeback_pass": wb_site.map(|s| s.pass),
        "writeback_gate_alpha": wb_alpha,
        "protected_layers_verified": protected_item_count,
        "moe_expert_layers_2bpw": block_summary.actual_q2_slabs / 2,
        "moe_expert_layers_4bpw": block_summary.actual_q4_slabs / 2,
        "payload_sha256": payload_sha256,
        "merkle_root_sha256": merkle_root_sha256,
        "planned_choices": planned_choices,
    })
}

/// Checks whether a directory holds a `tv-tvqpack-inkling2/v1` standalone fused package.
#[must_use]
pub fn is_inkling2_fused_tvqpack_dir(dir: &Path) -> bool {
    let manifest_path = dir.join("quant.manifest.json");
    if !manifest_path.is_file() {
        return false;
    }
    let Ok(raw) = std::fs::read(&manifest_path) else {
        return false;
    };
    let Ok(doc) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return false;
    };
    doc.get("schema").and_then(serde_json::Value::as_str) == Some(INKLING2_FUSED_TVQPACK_SCHEMA)
}

/// Verified in-memory fused `Inkling-2 + JevMoRDecisionHead + ZeroInitGatedWriteback` runtime
/// opened strictly from a standalone `TVQPACK` directory (`parent_reads == 0`).
pub struct Inkling2FusedRuntime {
    package_dir: PathBuf,
    pub(crate) weights: Arc<Inkling2WorkingWeights>,
    pub(crate) tokenizer: Option<HfJsonTokenizer>,
    #[cfg(feature = "cuda")]
    cuda_loop1: Option<Mutex<tensvode_cuda_core::CudaInkling2Loop1Resident>>,
    #[cfg(feature = "cuda")]
    pub(crate) cuda_causal: Option<Mutex<tensvode_cuda_core::CudaInkling2CausalResident>>,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) metal_causal:
        Option<Mutex<crate::inkling2_fused_metal::MetalInkling2CausalResident>>,
    embedded_head: Option<JevMoRDecisionHead>,
    embedded_head_sha256: Option<String>,
    embedded_writeback: Option<ZeroInitGatedWritebackModule>,
    lineage: Inkling2FusionLineage,
    manifest_sha256: String,
    payload_sha256: String,
    verified_payload_bytes: usize,
    block_summary: Inkling2PayloadBlockSummary,
    parent_reads: AtomicUsize,
    zone_a_cache: Mutex<HashMap<(FusedCacheEpochKey, Vec<u32>), Inkling2CausalDecodeSession>>,
    prefix_cache: Mutex<Inkling2L1PrefixCache>,
    cache_generation: AtomicUsize,
    ssd_kv: Option<Inkling2SsdKvCache>,
}

impl Inkling2FusedRuntime {
    /// Opens and cryptographically verifies a standalone `tv-tvqpack-inkling2/v1` directory.
    ///
    /// Guarantees `parent_reads == 0` (reads ONLY `quant.manifest.json`, `payload.tvq`, and
    /// `merkle.mrkl` inside `dir`), enforces `context_baseline_tokens >= 1_048_576`, and verifies
    /// unified `jev_head_sha256 == embedded_bundle.content_sha256()`.
    pub fn open_tvqpack_dir(dir: &Path) -> CoreResult<Self> {
        let manifest_bytes = std::fs::read(dir.join("quant.manifest.json")).map_err(|e| {
            CoreError::IoError(format!(
                "failed reading {}/quant.manifest.json: {e}",
                dir.display()
            ))
        })?;
        let payload_path = dir.join("payload.tvq");
        let merkle_bytes = std::fs::read(dir.join("merkle.mrkl")).map_err(|e| {
            CoreError::IoError(format!("failed reading {}/merkle.mrkl: {e}", dir.display()))
        })?;

        let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes)
            .map_err(|_| CoreError::ArtifactCorrupted("corrupted quant.manifest.json"))?;
        if manifest["schema"].as_str() != Some(INKLING2_FUSED_TVQPACK_SCHEMA) {
            return Err(CoreError::ArtifactCorrupted(
                "quant.manifest.json schema is not tv-tvqpack-inkling2/v1",
            ));
        }

        let expected_payload_sha = manifest["payload_sha256"]
            .as_str()
            .ok_or(CoreError::ArtifactCorrupted("missing payload_sha256"))?;
        let expected_merkle_root = manifest["merkle_root_sha256"]
            .as_str()
            .ok_or(CoreError::ArtifactCorrupted("missing merkle_root_sha256"))?;
        let actual_merkle_root = sha256_hex(&merkle_bytes);
        if actual_merkle_root != expected_merkle_root {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 TVQPACK merkle_root_sha256 mismatch",
            ));
        }
        let expected_pages: Vec<String> = serde_json::from_slice(&merkle_bytes)
            .map_err(|_| CoreError::ArtifactCorrupted("corrupted merkle.mrkl"))?;

        let ctx_tokens = manifest["context_baseline_tokens"].as_u64().unwrap_or(0);
        if ctx_tokens < INKLING2_CONTEXT_BASELINE_1M {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 TVQPACK context_baseline_tokens below mandatory 1M baseline",
            ));
        }

        let base_sha = manifest["base_sha256"].as_str().unwrap_or("");
        #[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(unused_mut))]
        let (mut weights, maybe_bundle, actual_payload_sha, verified_payload_bytes) =
            if crate::inkling2_gguf_to_tvqpack::peek_payload_version(&payload_path)? == 5 {
                let (w, b, nbytes) =
                    crate::inkling2_gguf_to_tvqpack::stream_verify_and_decode_v5_file(
                        &payload_path,
                        expected_payload_sha,
                        &expected_pages,
                        base_sha,
                    )?;
                (w, b, expected_payload_sha.to_string(), nbytes)
            } else {
                let payload_bytes = std::fs::read(&payload_path).map_err(|e| {
                    CoreError::IoError(format!("failed reading {}: {e}", payload_path.display()))
                })?;
                let actual_sha = sha256_hex(&payload_bytes);
                if actual_sha != expected_payload_sha {
                    return Err(CoreError::ArtifactVerify(
                        "Inkling2 TVQPACK payload_sha256 mismatch",
                    ));
                }
                let actual_pages: Vec<String> =
                    payload_bytes.chunks(16 * 1024).map(sha256_hex).collect();
                if actual_pages != expected_pages {
                    return Err(CoreError::ArtifactVerify(
                        "Inkling2 TVQPACK Merkle 16 KiB page digest mismatch",
                    ));
                }
                let (w, b) = decode_inkling2_fused_payload(&payload_bytes, base_sha)?;
                (w, b, actual_sha, payload_bytes.len())
            };

        let manifest_jev_sha = manifest["jev_head_sha256"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);

        let (embedded_head, embedded_head_sha256, embedded_writeback) = match maybe_bundle {
            Some(bundle) => {
                let actual_sha = bundle.content_sha256();
                if let Some(ref expected) = manifest_jev_sha
                    && !expected.eq_ignore_ascii_case(&actual_sha)
                {
                    return Err(CoreError::ArtifactVerify(
                        "Inkling2 TVQPACK embedded jev_head_sha256 mismatch vs quant.manifest.json",
                    ));
                }
                let head = JevMoRDecisionHead::from_head_bundle(&bundle)?;
                head.validate()?;
                let wb = ZeroInitGatedWritebackModule::from_head_bundle(&bundle)?;
                if let Some(ref w) = wb {
                    w.validate()?;
                }
                (Some(head), Some(actual_sha), wb)
            }
            None => {
                if manifest_jev_sha.is_some()
                    || manifest["writeback_enabled"].as_bool() == Some(true)
                {
                    return Err(CoreError::ArtifactVerify(
                        "quant.manifest.json claims embedded JEV/writeback but payload.tvq has no HeadBundle",
                    ));
                }
                (None, None, None)
            }
        };

        let block_summary = Inkling2PayloadBlockSummary::from_weights(&weights);
        if let Some(declared_codec) = manifest["actual_block_codec"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && declared_codec != block_summary.actual_block_codec
        {
            return Err(CoreError::ArtifactCorrupted(
                "quant.manifest.json actual_block_codec mismatches decoded payload block tags",
            ));
        }
        if let Some(declared_bits) = manifest["actual_avg_bits"].as_f64()
            && (!declared_bits.is_finite()
                || (declared_bits - block_summary.actual_avg_bits).abs() > 0.05)
        {
            return Err(CoreError::ArtifactCorrupted(
                "quant.manifest.json actual_avg_bits mismatches decoded payload blocks",
            ));
        }

        let opt_str = |key: &str| -> Option<String> {
            manifest[key]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
                .map(ToOwned::to_owned)
        };
        let lineage = Inkling2FusionLineage {
            abliteration_patch_sha256: opt_str("abliteration_patch_sha256"),
            sft_adapter_sha256: opt_str("sft_adapter_sha256"),
            rl_adapter_sha256: opt_str("rl_adapter_sha256"),
            merged_adapter_sha256: opt_str("adapter_sha256")
                .or_else(|| opt_str("merged_adapter_sha256")),
            quant_codec: opt_str("quant_codec")
                .unwrap_or_else(|| INKLING2_FUSED_QUANT_CODEC.to_string()),
        };

        let tokenizer = {
            let tok_path = dir.join("tokenizer.json");
            let expected_tok_sha = opt_str("tokenizer_sha256");
            if tok_path.is_file() {
                let tok_bytes = std::fs::read(&tok_path).map_err(|e| {
                    CoreError::IoError(format!("failed reading {}: {e}", tok_path.display()))
                })?;
                if let Some(ref exp_sha) = expected_tok_sha
                    && !exp_sha.eq_ignore_ascii_case(&sha256_hex(&tok_bytes))
                {
                    return Err(CoreError::ArtifactVerify(
                        "Inkling2 TVQPACK tokenizer_sha256 mismatch vs quant.manifest.json",
                    ));
                }
                Some(HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?)
            } else if expected_tok_sha.is_some() {
                return Err(CoreError::ArtifactVerify(
                    "quant.manifest.json declares tokenizer_sha256 but tokenizer.json is missing",
                ));
            } else {
                None
            }
        };

        #[cfg(feature = "cuda")]
        let cuda_loop1 = {
            let handle = tensvode_cuda_core::CudaBackendHandle::new_sm80();
            if handle.live_driver_and_ctx().is_some() {
                let pass1_end = weights.spec.loop_end.min(weights.layers.len());
                let layer_refs: Vec<(&[f32], &[f32], &[f32])> = weights
                    .layers
                    .iter()
                    .take(pass1_end)
                    .map(|l| {
                        (
                            l.attn_norm.as_slice(),
                            l.wq_du.as_slice(),
                            l.wo_ud.as_slice(),
                        )
                    })
                    .collect();
                Some(Mutex::new(handle.create_inkling2_loop1_resident(
                    weights.spec.hidden_size,
                    weights.spec.q_dim(),
                    weights.spec.rms_norm_eps,
                    &layer_refs,
                )?))
            } else {
                None
            }
        };

        #[cfg(all(feature = "metal", target_os = "macos"))]
        let metal_causal =
            crate::inkling2_fused_metal::MetalInkling2CausalResident::try_build_in_place(
                &mut weights,
            )?
            .map(Mutex::new);

        let weights = Arc::new(weights);

        #[cfg(feature = "cuda")]
        let cuda_causal =
            crate::inkling2_fused_cuda::try_build_cuda_causal_resident(&weights)?.map(Mutex::new);

        let manifest_sha256 = sha256_hex(&manifest_bytes);
        let ssd_fp = format!("inkling2_tvqpack:{actual_payload_sha}:{manifest_sha256}");
        let ssd_kv = Inkling2SsdKvCache::open_from_env(&ssd_fp);

        Ok(Self {
            package_dir: dir.to_path_buf(),
            weights,
            tokenizer,
            #[cfg(feature = "cuda")]
            cuda_loop1,
            #[cfg(feature = "cuda")]
            cuda_causal,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            metal_causal,
            embedded_head,
            embedded_head_sha256,
            embedded_writeback,
            lineage,
            manifest_sha256,
            payload_sha256: actual_payload_sha,
            verified_payload_bytes,
            block_summary,
            parent_reads: AtomicUsize::new(0),
            zone_a_cache: Mutex::new(HashMap::new()),
            prefix_cache: Mutex::new(Inkling2L1PrefixCache::from_env()),
            cache_generation: AtomicUsize::new(1),
            ssd_kv,
        })
    }

    #[must_use]
    pub fn package_dir(&self) -> &Path {
        &self.package_dir
    }

    #[must_use]
    pub fn spec(&self) -> &Inkling2TopologySpec {
        &self.weights.spec
    }

    #[must_use]
    pub fn weights(&self) -> &Inkling2WorkingWeights {
        &self.weights
    }

    #[must_use]
    pub fn base_sha256(&self) -> &str {
        &self.weights.base_sha256
    }

    #[must_use]
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    #[must_use]
    pub fn payload_sha256(&self) -> &str {
        &self.payload_sha256
    }

    #[must_use]
    pub fn verified_payload_bytes(&self) -> usize {
        self.verified_payload_bytes
    }

    #[must_use]
    pub fn block_summary(&self) -> &Inkling2PayloadBlockSummary {
        &self.block_summary
    }

    /// Runs the 3-way writeback ablation harness across multiple distinct task prompts so
    /// generalization is verified across coding, tool/agent, and safety domains.
    pub fn run_multi_task_writeback_ablation(
        &self,
        prompts: &[&str],
    ) -> CoreResult<Vec<(String, Inkling2WritebackAblationReport)>> {
        if prompts.is_empty() {
            return Err(CoreError::Config(
                "run_multi_task_writeback_ablation requires at least one prompt",
            ));
        }
        let mut out = Vec::with_capacity(prompts.len());
        for &p in prompts {
            let rep = self.run_writeback_ablation_harness(p)?;
            out.push((p.to_string(), rep));
        }
        Ok(out)
    }

    #[must_use]
    pub fn context_length(&self) -> usize {
        let baseline = (self.weights.spec.context_baseline_tokens as usize)
            .max(TVQPACK_BASELINE_CONTEXT_TOKENS);
        std::env::var("TV_MAX_SEQ_LEN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 64)
            .map_or(baseline, |v| v.min(baseline))
    }

    #[must_use]
    pub fn lineage(&self) -> &Inkling2FusionLineage {
        &self.lineage
    }

    /// Always `0` for a sealed standalone `TVQPACK` (zero reads against parent GGUF/SafeTensors).
    #[must_use]
    pub fn parent_reads(&self) -> usize {
        self.parent_reads.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn embedded_jev_head(&self) -> Option<(&JevMoRDecisionHead, &str)> {
        match (
            self.embedded_head.as_ref(),
            self.embedded_head_sha256.as_deref(),
        ) {
            (Some(h), Some(sha)) => Some((h, sha)),
            _ => None,
        }
    }

    #[must_use]
    pub fn embedded_writeback(&self) -> Option<&ZeroInitGatedWritebackModule> {
        self.embedded_writeback.as_ref()
    }

    #[must_use]
    pub fn backend_label(&self) -> &'static str {
        "tvqpack-inkling2-fused"
    }

    /// Explicit non-silent causal decode execution device (`"cuda-resident"`, `"metal-resident"`, or `"cpu"`).
    #[must_use]
    pub fn causal_decode_device(&self) -> &'static str {
        #[cfg(feature = "cuda")]
        if self.cuda_causal.is_some() {
            return "cuda-resident";
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if self.metal_causal.is_some() {
            return "metal-resident";
        }
        "cpu"
    }

    #[must_use]
    pub fn ssd_kv_stats(&self) -> Option<SsdKvBridgeStats> {
        self.ssd_kv.as_ref().map(Inkling2SsdKvCache::stats)
    }

    /// Returns live telemetry for the L1 in-memory + L2 SSD causal prefix cache.
    #[must_use]
    pub fn prefix_cache_stats(&self) -> Inkling2PrefixCacheStats {
        self.prefix_cache
            .lock()
            .map_or_else(|_| Inkling2PrefixCacheStats::default(), |c| c.stats())
    }

    /// Clears all entries currently resident in the L1 in-memory causal prefix cache.
    pub fn clear_prefix_cache(&self) {
        if let Ok(mut c) = self.prefix_cache.lock() {
            c.clear();
        }
    }

    /// Deterministic token IDs using bundled `HfJsonTokenizer` (failing closed on `Some(hf)`
    /// errors; using FNV-1a fixture tokenization only when `tokenizer` is `None`).
    pub fn tokenize_text(&self, text: &str) -> CoreResult<Vec<u32>> {
        let vocab = self.weights.spec.vocab_size.max(1);
        let max_tok = (self.weights.embed_tokens.len() / self.weights.spec.hidden_size.max(1))
            .saturating_sub(1);
        tokenize_inkling2_text(self.tokenizer.as_ref(), vocab, max_tok, text)
    }

    /// Returns the explicit capability declaration for this fused runtime (`J22`).
    #[must_use]
    pub fn backend_capabilities(&self) -> Inkling2BackendCapabilities {
        let cuda_l1 = {
            #[cfg(feature = "cuda")]
            {
                self.cuda_causal.is_some() || self.cuda_loop1.is_some()
            }
            #[cfg(not(feature = "cuda"))]
            {
                false
            }
        };
        let cuda_dec = {
            #[cfg(feature = "cuda")]
            {
                self.cuda_causal.is_some()
            }
            #[cfg(not(feature = "cuda"))]
            {
                false
            }
        };
        let metal_res = {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                self.metal_causal.is_some()
            }
            #[cfg(not(all(feature = "metal", target_os = "macos")))]
            {
                false
            }
        };
        let res_l1 = cuda_l1 || metal_res;
        let res_dec = cuda_dec || metal_res;
        let backend_kind = match self.causal_decode_device() {
            "cuda-resident" => "cuda-resident-tvqpack",
            "metal-resident" => "metal-resident-tvqpack",
            _ => "cpu-tvqpack",
        };
        Inkling2BackendCapabilities {
            backend_kind: backend_kind.to_string(),
            causal_loop1_h1: true,
            resident_gpu_loop1: res_l1,
            resident_gpu_causal_decode: res_dec,
            variable_depth: false,
            dspark_speculative: false,
            kv_ssd_paging: self.ssd_kv.is_some(),
            writeback_single_step: self.embedded_writeback.is_some(),
            writeback_batch_prefill: self.embedded_writeback.is_some() && metal_res,
            writeback_spec_verify: false,
        }
    }

    fn current_cache_epoch(&self, depth: usize) -> FusedCacheEpochKey {
        self.current_cache_epoch_for_mode(depth, Inkling2WritebackEvalMode::TrainedEmbedded)
    }

    fn current_cache_epoch_for_mode(
        &self,
        depth: usize,
        mode: Inkling2WritebackEvalMode,
    ) -> FusedCacheEpochKey {
        FusedCacheEpochKey {
            payload_sha256: self.payload_sha256.clone(),
            adapter_sha256: self
                .lineage
                .merged_adapter_sha256
                .clone()
                .unwrap_or_else(|| "none".to_string()),
            head_sha256: self
                .embedded_head_sha256
                .clone()
                .unwrap_or_else(|| "none".to_string()),
            writeback_tag: mode.cache_tag(),
            depth,
            generation: self.cache_generation.load(Ordering::Acquire) as u64,
        }
    }

    /// Invalidates cached Zone-A and full-causal L1 snapshots by advancing the generation epoch (`J19`).
    pub fn bump_cache_generation(&self) -> u64 {
        let next = self.cache_generation.fetch_add(1, Ordering::AcqRel) + 1;
        if let Ok(mut cache) = self.zone_a_cache.lock() {
            cache.clear();
        }
        if let Ok(mut pcache) = self.prefix_cache.lock() {
            pcache.clear();
        }
        next as u64
    }

    /// Steps a batch of causal Loop-1 tokens through the mounted resident GPU accelerator (CUDA or
    /// Apple Silicon Metal) fail-closed, returning `(last_hidden, used_resident_gpu)`.
    pub(crate) fn step_loop1_batch_with_resident_device(
        &self,
        sess: &mut Inkling2CausalDecodeSession,
        tokens: &[u32],
    ) -> CoreResult<(Vec<f32>, bool)> {
        let seq = if tokens.is_empty() {
            &[1_u32][..]
        } else {
            tokens
        };
        #[cfg(feature = "cuda")]
        if let Some(ref gpu_mtx) = self.cuda_causal {
            let mut gpu = gpu_mtx
                .lock()
                .map_err(|_| CoreError::Config("CUDA causal Loop-1 mutex poisoned"))?;
            let mut last = Vec::new();
            for &tok in seq {
                last = sess.step_token_loop1_only_with_accel(
                    &self.weights,
                    tok,
                    Some(&mut *gpu as &mut dyn Inkling2CausalComputeAccel),
                )?;
            }
            return Ok((last, true));
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(ref gpu_mtx) = self.metal_causal {
            let mut gpu = gpu_mtx
                .lock()
                .map_err(|_| CoreError::Config("Metal causal Loop-1 mutex poisoned"))?;
            let h = gpu.prefill_loop1_batch(sess, &self.weights, seq)?;
            return Ok((h, true));
        }
        let mut last = Vec::new();
        for &tok in seq {
            last = sess.step_token_loop1_only(&self.weights, tok)?;
        }
        Ok((last, false))
    }

    /// Pins Zone-A shared prefix in the epoch-bound causal Loop-1 L1 KV state cache (`J05`, `J19`).
    pub fn pin_zone_a_prefix_text(&self, prefix_text: &str) -> CoreResult<(Vec<u32>, usize)> {
        let tokens = self.tokenize_text(prefix_text)?;
        if tokens.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let mut sess = self.start_causal_session();
        let _ = self.step_loop1_batch_with_resident_device(&mut sess, &tokens)?;
        let epoch = self.current_cache_epoch(1);
        if let Ok(mut cache) = self.zone_a_cache.lock() {
            if cache.len() >= 16 {
                cache.clear();
            }
            cache.insert((epoch, tokens.clone()), sess);
        }
        let len = tokens.len();
        Ok((tokens, len))
    }

    /// Extracts real order-sensitive causal Loop-1 (`prelude + pass 1 core`, zero LM-head) hidden
    /// state `H1` with epoch-bound Zone-A causal KV snapshot reuse (`J05`, `J19`). Dispatches onto
    /// the mounted resident GPU accelerator (CUDA or Apple Silicon Metal) fail-closed.
    pub fn extract_loop1_hidden_with_zone_a(
        &self,
        zone_a_tokens: &[u32],
        zone_c_text: &str,
    ) -> CoreResult<Inkling2FusedLoop1Output> {
        let zone_c_tokens = self.tokenize_text(zone_c_text)?;
        let epoch = self.current_cache_epoch(1);
        let cached_sess = if !zone_a_tokens.is_empty() {
            self.zone_a_cache
                .lock()
                .ok()
                .and_then(|c| c.get(&(epoch, zone_a_tokens.to_vec())).cloned())
        } else {
            None
        };

        let (mut sess, cached_prefix_tokens, tokens_to_step): (
            Inkling2CausalDecodeSession,
            usize,
            Vec<u32>,
        ) = if let Some(s) = cached_sess {
            (s, zone_a_tokens.len(), zone_c_tokens.clone())
        } else {
            let mut all = Vec::with_capacity(zone_a_tokens.len() + zone_c_tokens.len());
            all.extend_from_slice(zone_a_tokens);
            all.extend_from_slice(&zone_c_tokens);
            (self.start_causal_session(), 0, all)
        };

        let (loop1_hidden, used_resident_gpu) =
            self.step_loop1_batch_with_resident_device(&mut sess, &tokens_to_step)?;
        let layers_executed = self.weights.spec.loop_end.min(self.weights.layers.len());
        Ok(Inkling2FusedLoop1Output {
            hidden: loop1_hidden,
            used_resident_gpu,
            prompt_tokens: zone_a_tokens.len() + zone_c_tokens.len(),
            cached_prefix_tokens,
            loop_passes_executed: 1,
            feature_mode: "causal_h1",
            layers_executed,
        })
    }

    /// Explicit CPU-only Loop-1 causal reference extractor for GPU-vs-CPU numerical parity checks.
    pub fn extract_loop1_decision_hidden_cpu_ref(&self, prompt: &str) -> CoreResult<Vec<f32>> {
        let tokens = self.tokenize_text(prompt)?;
        let mut sess = self.start_causal_session();
        let mut loop1_hidden = Vec::new();
        for &tok in &tokens {
            loop1_hidden = sess.step_token_loop1_only(&self.weights, tok)?;
        }
        if loop1_hidden.is_empty() {
            loop1_hidden = sess.step_token_loop1_only(&self.weights, 1)?;
        }
        Ok(loop1_hidden)
    }

    /// Explicit opt-in legacy mean-embedding proxy Loop-1 path (`feature_mode = "proxy_mean"`).
    /// Order-insensitive; kept strictly separate from real causal `H1` extraction (`J05`).
    pub fn extract_loop1_proxy_mean(&self, tokens: &[u32]) -> CoreResult<Inkling2FusedLoop1Output> {
        let h0 = self.embed_token_mean(tokens);
        let (loop1_hidden, used_resident_gpu) = self.run_loop1_pass_with_device(h0)?;
        let layers_executed = self.weights.spec.loop_end.min(self.weights.layers.len());
        Ok(Inkling2FusedLoop1Output {
            hidden: loop1_hidden,
            used_resident_gpu,
            prompt_tokens: tokens.len(),
            cached_prefix_tokens: 0,
            loop_passes_executed: 1,
            feature_mode: "proxy_mean",
            layers_executed,
        })
    }

    /// Runs single-pass Loop-1 hidden extraction for `/v1/decisions`.
    pub fn extract_loop1_decision_hidden(&self, prompt: &str) -> CoreResult<(Vec<f32>, bool)> {
        let out = self.extract_loop1_hidden_with_zone_a(&[], prompt)?;
        Ok((out.hidden, out.used_resident_gpu))
    }

    /// Creates a fresh stateful causal autoregressive decode session honoring `self.context_length()`.
    #[must_use]
    pub fn start_causal_session(&self) -> Inkling2CausalDecodeSession {
        Inkling2CausalDecodeSession::new_with_limit(&self.weights, self.context_length())
    }

    /// Executes a contiguous slice of causal autoregressive tokens on `session`, using full-graph
    /// batched Metal prefill/decode when `metal-resident` is active (fail-closed, zero silent CPU fallback).
    pub fn prefill_causal_slice(
        &self,
        session: &mut Inkling2CausalDecodeSession,
        tokens: &[u32],
        mode: Inkling2WritebackEvalMode,
        compute_last_logits: bool,
        cancel: Option<&CancellationToken>,
    ) -> CoreResult<Inkling2CausalStepOutput> {
        if tokens.is_empty() {
            return Err(CoreError::InvalidLayout(
                "empty token slice in Inkling2FusedRuntime::prefill_causal_slice",
            ));
        }
        #[cfg(feature = "cuda")]
        if let Some(ref gpu_mtx) = self.cuda_causal {
            let mut gpu = gpu_mtx
                .lock()
                .map_err(|_| CoreError::Config("CUDA causal decode mutex poisoned"))?;
            let last_idx = tokens.len() - 1;
            let mut last_out = None;
            for (idx, &tok) in tokens.iter().enumerate() {
                if cancel.is_some_and(CancellationToken::is_cancelled) {
                    return Err(CoreError::Cancelled(
                        "fused Inkling2 TVQPACK prefill cancelled",
                    ));
                }
                let out = session.step_token_with_accel(
                    &self.weights,
                    tok,
                    mode,
                    self.embedded_head.as_ref(),
                    self.embedded_writeback.as_ref(),
                    compute_last_logits && idx == last_idx,
                    Some(&mut *gpu as &mut dyn Inkling2CausalComputeAccel),
                )?;
                if idx == last_idx {
                    last_out = Some(out);
                }
            }
            return last_out.ok_or(CoreError::InvalidLayout(
                "CUDA causal prefill produced no terminal step",
            ));
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(ref gpu_mtx) = self.metal_causal {
            let mut gpu = gpu_mtx
                .lock()
                .map_err(|_| CoreError::Config("Metal causal decode mutex poisoned"))?;
            return gpu.prefill_or_step_causal_batch(
                session,
                &self.weights,
                tokens,
                mode,
                self.embedded_head.as_ref(),
                self.embedded_writeback.as_ref(),
                compute_last_logits,
                cancel,
            );
        }
        let last_idx = tokens.len() - 1;
        let mut last_out = None;
        for (idx, &tok) in tokens.iter().enumerate() {
            if cancel.is_some_and(CancellationToken::is_cancelled) {
                return Err(CoreError::Cancelled(
                    "fused Inkling2 TVQPACK prefill cancelled",
                ));
            }
            let out = session.step_token(
                &self.weights,
                tok,
                mode,
                self.embedded_head.as_ref(),
                self.embedded_writeback.as_ref(),
                compute_last_logits && idx == last_idx,
            )?;
            if idx == last_idx {
                last_out = Some(out);
            }
        }
        last_out.ok_or(CoreError::InvalidLayout(
            "CPU causal prefill produced no terminal step",
        ))
    }

    /// Executes one stateful causal autoregressive token step on `session`.
    pub fn step_causal_session(
        &self,
        session: &mut Inkling2CausalDecodeSession,
        token_id: u32,
        mode: Inkling2WritebackEvalMode,
        compute_logits: bool,
    ) -> CoreResult<Inkling2CausalStepOutput> {
        self.prefill_causal_slice(session, &[token_id], mode, compute_logits, None)
    }

    /// Runs full causal autoregressive prefill over explicit token IDs with embedded JEV decision
    /// and pass-aware `layer=17, pass=2` gated writeback.
    pub fn forward_causal_tokens_with_mode(
        &self,
        tokens: &[u32],
        mode: Inkling2WritebackEvalMode,
    ) -> CoreResult<Inkling2FusedForwardOutput> {
        let ctx_limit = self.context_length();
        if tokens.len() > ctx_limit {
            return Err(CoreError::ResourceExhausted(
                "prompt token count exceeds Inkling2 TVQPACK context_length",
            ));
        }
        let mut session = self.start_causal_session();
        let fallback = [0_u32];
        let seq = if tokens.is_empty() {
            &fallback[..]
        } else {
            tokens
        };
        let step = self.prefill_causal_slice(&mut session, seq, mode, true, None)?;
        Ok(Inkling2FusedForwardOutput {
            loop1_hidden: step.loop1_hidden,
            final_hidden: step.final_hidden,
            logits: step.logits,
            decision_16d: step.decision_16d,
            writeback_applied: step.writeback_applied,
            writeback_site: step.writeback_site,
            writeback_gate_alpha: step.writeback_gate_alpha,
        })
    }

    /// Executes legacy sequential per-token `Inkling2CausalComputeAccel` prefill (`0.6.5` baseline)
    /// for side-by-side parity and hardware throughput comparison against batched prefill.
    #[doc(hidden)]
    pub fn forward_causal_tokens_sequential_ref(
        &self,
        tokens: &[u32],
        mode: Inkling2WritebackEvalMode,
    ) -> CoreResult<Inkling2FusedForwardOutput> {
        let mut session = self.start_causal_session();
        let fallback = [0_u32];
        let seq = if tokens.is_empty() {
            &fallback[..]
        } else {
            tokens
        };
        let last_idx = seq.len() - 1;
        let mut last_out = None;
        for (idx, &tok) in seq.iter().enumerate() {
            let want = idx == last_idx;
            let step = {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                if let Some(ref gpu_mtx) = self.metal_causal {
                    let mut gpu = gpu_mtx
                        .lock()
                        .map_err(|_| CoreError::Config("Metal causal decode mutex poisoned"))?;
                    session.step_token_with_accel(
                        &self.weights,
                        tok,
                        mode,
                        self.embedded_head.as_ref(),
                        self.embedded_writeback.as_ref(),
                        want,
                        Some(&mut *gpu as &mut dyn Inkling2CausalComputeAccel),
                    )?
                } else {
                    session.step_token(
                        &self.weights,
                        tok,
                        mode,
                        self.embedded_head.as_ref(),
                        self.embedded_writeback.as_ref(),
                        want,
                    )?
                }
                #[cfg(not(all(feature = "metal", target_os = "macos")))]
                {
                    session.step_token(
                        &self.weights,
                        tok,
                        mode,
                        self.embedded_head.as_ref(),
                        self.embedded_writeback.as_ref(),
                        want,
                    )?
                }
            };
            if want {
                last_out = Some(step);
            }
        }
        let step = last_out.ok_or(CoreError::InvalidLayout(
            "sequential reference prefill produced no terminal step",
        ))?;
        Ok(Inkling2FusedForwardOutput {
            loop1_hidden: step.loop1_hidden,
            final_hidden: step.final_hidden,
            logits: step.logits,
            decision_16d: step.decision_16d,
            writeback_applied: step.writeback_applied,
            writeback_site: step.writeback_site,
            writeback_gate_alpha: step.writeback_gate_alpha,
        })
    }

    /// Runs full causal autoregressive prefill over `prompt` (GQA+SWA+ShortConv+AttnRes+VarLoop +
    /// 2-bit SITU MoE + embedded JEV 16D decision + `layer=17, pass=2` gated writeback).
    pub fn forward_fused_logits_with_mode(
        &self,
        prompt: &str,
        mode: Inkling2WritebackEvalMode,
    ) -> CoreResult<Inkling2FusedForwardOutput> {
        let tokens = self.tokenize_text(prompt)?;
        self.forward_causal_tokens_with_mode(&tokens, mode)
    }

    /// Executes the mandatory 3-way ablation harness comparing:
    /// 1) `TrainedEmbedded` (trained `gate_alpha` + embedded JEV head),
    /// 2) `AblateAlphaZero` (`gate_alpha = 0.0`),
    /// 3) `PerturbedJevHead` (`+0.35` perturbation to embedded JEV head weights).
    pub fn run_writeback_ablation_harness(
        &self,
        prompt: &str,
    ) -> CoreResult<Inkling2WritebackAblationReport> {
        let trained = self
            .forward_fused_logits_with_mode(prompt, Inkling2WritebackEvalMode::TrainedEmbedded)?;
        let alpha0 = self
            .forward_fused_logits_with_mode(prompt, Inkling2WritebackEvalMode::AblateAlphaZero)?;
        let perturbed = self.forward_fused_logits_with_mode(
            prompt,
            Inkling2WritebackEvalMode::PerturbedJevHead { delta: 0.35 },
        )?;

        let unpadded = self.weights.spec.effective_unpadded_vocab();
        let (l2_a0, max_a0) = vec_l2_and_max_diff(
            &trained.logits[..unpadded.min(trained.logits.len())],
            &alpha0.logits[..unpadded.min(alpha0.logits.len())],
        );
        let (l2_pert, max_pert) = vec_l2_and_max_diff(
            &trained.logits[..unpadded.min(trained.logits.len())],
            &perturbed.logits[..unpadded.min(perturbed.logits.len())],
        );
        let ablation_passed = trained.writeback_applied
            && trained.writeback_gate_alpha.abs() > 1e-4
            && l2_a0.is_finite()
            && l2_pert.is_finite()
            && l2_a0 > 1e-4
            && l2_pert > 1e-4;

        Ok(Inkling2WritebackAblationReport {
            trained_gate_alpha: trained.writeback_gate_alpha,
            l2_diff_trained_vs_alpha0: l2_a0,
            max_logit_diff_trained_vs_alpha0: max_a0,
            l2_diff_trained_vs_perturbed_head: l2_pert,
            max_logit_diff_trained_vs_perturbed_head: max_pert,
            ablation_passed,
        })
    }
}

/// Domain-isolated causal autoregressive generation with optional SSD KV paging & eviction.
impl Inkling2FusedRuntime {
    /// Generates tokens autoregressively through the full causal `Inkling-2` graph with optional
    /// lease-protected SSD KV prefix paging (`--kv-cache-dir` / `--kv-cache-max-mib`).
    #[allow(clippy::type_complexity)]
    pub fn generate_tokens_streaming(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        cancel: Option<&CancellationToken>,
        on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<TvqPackGenerateReport> {
        self.generate_tokens_streaming_with_domain(
            IsolationDomainId::authorized_public(),
            prompt,
            max_tokens,
            temperature,
            cancel,
            on_delta,
        )
    }

    /// Domain-isolated causal autoregressive generation with optional SSD KV paging & eviction.
    #[allow(clippy::type_complexity)]
    pub fn generate_tokens_streaming_with_domain(
        &self,
        domain: IsolationDomainId,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        cancel: Option<&CancellationToken>,
        on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<TvqPackGenerateReport> {
        self.generate_tokens_streaming_with_options(
            domain,
            prompt,
            &TvqPackGenerateOptions {
                max_tokens,
                temperature,
                ..TvqPackGenerateOptions::default()
            },
            cancel,
            on_delta,
        )
    }

    /// Domain-isolated causal autoregressive generation honoring sampling temperature, top-p,
    /// deterministic seed, stop sequences, byte-buffered UTF-8 streaming, and pure decode timing.
    #[allow(clippy::type_complexity)]
    pub fn generate_tokens_streaming_with_options(
        &self,
        domain: IsolationDomainId,
        prompt: &str,
        opts: &TvqPackGenerateOptions,
        cancel: Option<&CancellationToken>,
        mut on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<TvqPackGenerateReport> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CoreError::Cancelled("fused Inkling2 TVQPACK cancelled"));
        }
        if !opts.temperature.is_finite() || opts.temperature < 0.0 {
            return Err(CoreError::Config("temperature must be finite >= 0.0"));
        }
        if opts.json_schema.is_some() || opts.json_grammar {
            return Err(CoreError::Unsupported(
                "json_schema/json_grammar constrained decoding is not supported on fused Inkling2 TVQPACK",
            ));
        }
        let wb_mode = opts.effective_writeback_mode()?;
        if opts.writeback_alpha_override.is_some_and(|a| a != 0.0_f32)
            && self.embedded_writeback.is_none()
        {
            return Err(CoreError::Unsupported(
                "fused Inkling2 TVQPACK has no embedded writeback module to apply non-zero writeback_alpha",
            ));
        }
        let max_new = opts.max_tokens.max(1);
        let t_start = Instant::now();
        let formatted_prompt;
        let effective_prompt = if self.tokenizer.is_some() && !prompt.contains("<|message_") {
            formatted_prompt = format_inkling2_turn_prompt(prompt, "none", true);
            formatted_prompt.as_str()
        } else {
            prompt
        };
        let prompt_ids = self.tokenize_text(effective_prompt)?;
        let prompt_tokens = prompt_ids.len().max(1);
        let ctx_limit = self.context_length();
        if prompt_tokens > ctx_limit || prompt_tokens.saturating_add(max_new) > ctx_limit {
            return Err(CoreError::ResourceExhausted(
                "prompt_tokens + max_tokens exceeds Inkling2 TVQPACK context_length",
            ));
        }

        // 1. Batched causal prefill with writeback-isolated L1 in-memory + L2 SSD static-prefix KV reuse.
        let static_prefix_len = resolve_inkling2_static_prefix_len(
            effective_prompt,
            &prompt_ids,
            opts.shared_prefix_hint.as_deref(),
            |s| self.tokenize_text(s),
        )?;
        let epoch = self.current_cache_epoch_for_mode(self.weights.spec.num_passes.max(1), wb_mode);
        let ctx_digest = opts.cache_context_digest.as_deref().unwrap_or("");
        let active_ssd_kv = wb_mode
            .is_trained_default()
            .then_some(self.ssd_kv.as_ref())
            .flatten();
        let mut obs_wb_applied = false;
        let mut obs_wb_alpha = wb_mode.alpha_override().unwrap_or_else(|| {
            self.embedded_writeback
                .as_ref()
                .map_or(0.0_f32, |w| w.gate_alpha)
        });
        let (mut session, mut cur_logits, restored_prefix, _ssd_lease) =
            prefill_with_l1_and_ssd_kv(
                &self.prefix_cache,
                &epoch,
                active_ssd_kv,
                domain,
                ctx_digest,
                &prompt_ids,
                static_prefix_len,
                &self.weights,
                ctx_limit,
                cancel,
                |sess, slice, compute_logits| {
                    let out =
                        self.prefill_causal_slice(sess, slice, wb_mode, compute_logits, cancel)?;
                    obs_wb_applied |= out.writeback_applied;
                    obs_wb_alpha = out.writeback_gate_alpha;
                    Ok(out)
                },
            )?;

        // 2. Stateful token-by-token autoregressive decode reusing KV + ShortConv cache.
        let eos_id = self.tokenizer.as_ref().map(|t| t.eos_token().0 as usize);
        let has_hf_tok = self.tokenizer.is_some();
        let unpadded_vocab = self.weights.spec.effective_unpadded_vocab();
        let top_lp_k = opts.top_logprobs.max(1);
        let mut token_logprobs: Vec<TvqPackTokenLogprob> = Vec::new();
        let mut fallback_step0_lp: Option<TvqPackTokenLogprob> = None;
        let mut rng_state = opts.seed.unwrap_or_else(|| {
            let mut h = 0x517C_C1B7_2722_0A95_u64;
            for &id in &prompt_ids {
                h = h.wrapping_mul(0x1000_0000_01B3) ^ u64::from(id);
            }
            h | 1
        });
        let mut utf8_buf = Utf8StreamByteBuffer::default();
        let mut emitted_text = String::new();
        let mut emitted_byte_len = 0_usize;
        let max_stop_len = opts
            .stop_sequences
            .iter()
            .filter(|s| !s.is_empty())
            .map(String::len)
            .max()
            .unwrap_or(0);
        let mut generated_count = 0_usize;
        let mut finish_reason: &'static str = "length";
        let mut ttft_ms = 0.0_f64;
        let mut first_visible_recorded = false;
        let mut decode_start: Option<Instant> = None;

        for step in 0..max_new {
            if cancel.is_some_and(CancellationToken::is_cancelled) {
                finish_reason = "cancelled";
                break;
            }
            let best_tok = sample_token_from_logits(
                &cur_logits,
                unpadded_vocab,
                opts.temperature,
                opts.top_p,
                &mut rng_state,
            );
            let step_lp = if opts.logprobs {
                Some(compute_exact_vocab_token_logprob(
                    &cur_logits,
                    unpadded_vocab,
                    best_tok,
                    top_lp_k,
                    |tid| self.decode_token_bytes(tid),
                )?)
            } else {
                None
            };
            if step == 0 && fallback_step0_lp.is_none() {
                fallback_step0_lp.clone_from(&step_lp);
            }
            let raw_bytes_opt = self
                .tokenizer
                .as_ref()
                .and_then(|t| t.raw_token_bytes(TokenId(best_tok as u32)).ok());
            let raw_lossy = raw_bytes_opt.map(|b| String::from_utf8_lossy(b).into_owned());
            let is_eos = eos_id == Some(best_tok)
                || raw_lossy.as_deref() == Some("<|end_message|>")
                || raw_lossy.as_deref() == Some("<|endoftext|>")
                || best_tok == 200_006;
            if is_eos && generated_count > 0 {
                finish_reason = "stop";
                break;
            }
            if has_hf_tok
                && raw_lossy
                    .as_deref()
                    .is_some_and(|s| s.starts_with("<|") && s.ends_with("|>"))
            {
                if step + 1 < max_new {
                    let next =
                        self.step_causal_session(&mut session, best_tok as u32, wb_mode, true)?;
                    obs_wb_applied |= next.writeback_applied;
                    obs_wb_alpha = next.writeback_gate_alpha;
                    cur_logits = next.logits;
                }
                continue;
            }

            let chunk = if let Some(raw_bytes) = raw_bytes_opt {
                utf8_buf.push_and_drain(raw_bytes)
            } else if !has_hf_tok {
                if generated_count > 0 {
                    format!(" tok_{best_tok}")
                } else {
                    format!("tok_{best_tok}")
                }
            } else {
                format!("tok_{best_tok}")
            };

            let prev_emitted_len = emitted_text.len();
            generated_count += 1;
            if !first_visible_recorded && (!chunk.is_empty() || generated_count == 1) {
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                decode_start = Some(Instant::now());
                first_visible_recorded = true;
            }
            emitted_text.push_str(&chunk);

            // Check stop sequences cleanly without emitting stop suffix in streaming deltas.
            let mut hit_stop = None;
            for stop in &opts.stop_sequences {
                if !stop.is_empty()
                    && let Some(pos) = emitted_text.find(stop.as_str())
                {
                    hit_stop = Some(hit_stop.map_or(pos, |cur: usize| cur.min(pos)));
                }
            }
            if let Some(cut) = hit_stop {
                if cut > prev_emitted_len
                    && let Some(lp) = step_lp
                {
                    token_logprobs.push(lp);
                }
                emitted_text.truncate(cut);
                if let Some(cb) = on_delta.as_deref_mut()
                    && emitted_text.len() > emitted_byte_len
                {
                    cb(&emitted_text[emitted_byte_len..])?;
                    emitted_byte_len = emitted_text.len();
                }
                finish_reason = "stop";
                break;
            }
            if let Some(lp) = step_lp {
                token_logprobs.push(lp);
            }

            if let Some(cb) = on_delta.as_deref_mut() {
                let safe_end = if max_stop_len == 0 {
                    emitted_text.len()
                } else {
                    let raw_safe = emitted_text.len().saturating_sub(max_stop_len);
                    let mut idx = raw_safe;
                    while idx > emitted_byte_len && !emitted_text.is_char_boundary(idx) {
                        idx -= 1;
                    }
                    idx
                };
                if safe_end > emitted_byte_len {
                    cb(&emitted_text[emitted_byte_len..safe_end])?;
                    emitted_byte_len = safe_end;
                }
            }

            if step + 1 < max_new {
                let next =
                    self.step_causal_session(&mut session, best_tok as u32, wb_mode, true)?;
                obs_wb_applied |= next.writeback_applied;
                obs_wb_alpha = next.writeback_gate_alpha;
                cur_logits = next.logits;
            }
        }
        if opts.logprobs
            && token_logprobs.is_empty()
            && let Some(lp0) = fallback_step0_lp
        {
            token_logprobs.push(lp0);
        }

        let tail = utf8_buf.flush_remaining();
        if !tail.is_empty() && finish_reason != "stop" {
            emitted_text.push_str(&tail);
        }
        if let Some(cb) = on_delta
            && emitted_text.len() > emitted_byte_len
        {
            cb(&emitted_text[emitted_byte_len..])?;
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let pure_decode_ms = decode_start
            .map(|t| t.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let itl_ms = if generated_count > 1 {
            pure_decode_ms / ((generated_count - 1) as f64)
        } else {
            0.0
        };
        let decode_tok_s = if generated_count > 1 {
            ((generated_count - 1) as f64) / (pure_decode_ms / 1000.0).max(1e-6)
        } else if generated_count == 1 {
            1.0 / (pure_decode_ms / 1000.0).max(1e-6)
        } else {
            0.0
        };

        Ok(TvqPackGenerateReport {
            text: emitted_text,
            prompt_tokens,
            generated_token_count: generated_count,
            restored_prefix,
            finish_reason,
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
            verified_weight_bytes_read: self.verified_payload_bytes,
            verified_engram_rows_read: 0,
            token_logprobs,
            writeback_applied: obs_wb_applied && obs_wb_alpha != 0.0_f32,
            writeback_gate_alpha: obs_wb_alpha,
        })
    }

    fn embed_token_mean(&self, tokens: &[u32]) -> Vec<f32> {
        embed_inkling2_token_mean(&self.weights, tokens)
    }

    fn run_loop1_pass_with_device(&self, cur: Vec<f32>) -> CoreResult<(Vec<f32>, bool)> {
        #[cfg(feature = "cuda")]
        if let Some(ref gpu_mtx) = self.cuda_loop1 {
            let mut gpu = gpu_mtx
                .lock()
                .map_err(|_| CoreError::Config("CUDA Loop-1 mutex poisoned"))?;
            return Ok((gpu.run_loop1(&cur)?, true));
        }
        Ok((run_inkling2_loop1_fast_pass(&self.weights, cur), false))
    }
}

pub(crate) fn build_jev_16d_signal(
    head: &JevMoRDecisionHead,
    hidden: &[f32],
) -> CoreResult<[f32; 16]> {
    // Strictly time-t observable encoder shared with training:
    // zero ground-truth action index, zero post-hoc reward, zero hardcoded 3-class labels.
    tensvode_model_head::encode_mor_t_observable_writeback_16d(head, hidden)
}

fn vec_l2_and_max_diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut sq = 0.0_f64;
    let mut mx = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        // Identically masked `-inf` padding logits contribute zero difference,
        // while real NaNs or mismatched infinities remain non-finite (fail-closed).
        if x == f32::NEG_INFINITY && y == f32::NEG_INFINITY {
            continue;
        }
        let d = (f64::from(x) - f64::from(y)).abs();
        sq += d * d;
        if d.is_nan() || d > mx {
            mx = d;
        }
    }
    (sq.sqrt(), mx)
}

fn dequantize_2bit_packed(packed: &[u8], scale: f32, expected_len: usize) -> CoreResult<Vec<f32>> {
    if !scale.is_finite() {
        return Err(CoreError::ArtifactCorrupted(
            "non-finite 2-bit group scale in Inkling2 TVQPACK payload",
        ));
    }
    if packed.len() < expected_len.div_ceil(4) {
        return Err(CoreError::ArtifactCorrupted(
            "truncated 2-bit packed expert weights in Inkling2 TVQPACK payload",
        ));
    }
    let levels = [-1.5_f32, -0.5_f32, 0.5_f32, 1.5_f32];
    Ok((0..expected_len)
        .map(|i| {
            let code = ((packed[i / 4] >> ((i % 4) * 2)) & 0x03) as usize;
            levels[code] * scale
        })
        .collect())
}

fn decode_inkling2_fused_payload(
    raw: &[u8],
    base_sha256: &str,
) -> CoreResult<(Inkling2WorkingWeights, Option<HeadBundle>)> {
    if raw.len() < 12 || &raw[..8] != INKLING2_FUSED_PAYLOAD_MAGIC {
        return Err(CoreError::ArtifactCorrupted(
            "invalid Inkling2 TVQPACK payload magic (expected TVQINK2F)",
        ));
    }
    let mut cur = 8_usize;
    let ver = read_u32(raw, &mut cur)?;
    if !(1..=5).contains(&ver) {
        return Err(CoreError::Unsupported(
            "unsupported Inkling2 fused TVQPACK payload version",
        ));
    }
    let spec_bytes = read_bytes(raw, &mut cur)?;
    let spec: Inkling2TopologySpec = serde_json::from_slice(spec_bytes)
        .map_err(|_| CoreError::ArtifactCorrupted("corrupted Inkling2TopologySpec in payload"))?;
    spec.validate()?;

    let embed_tokens = read_f32_vec(raw, &mut cur)?;
    let final_norm = read_f32_vec(raw, &mut cur)?;
    let lm_head = read_f32_vec(raw, &mut cur)?;
    let causal_global = if ver >= 3 {
        decode_causal_global_params(raw, &mut cur)?
    } else {
        Inkling2CausalGlobalParams::default_for_spec(&spec)
    };
    let num_layers = read_u32(raw, &mut cur)? as usize;

    let mut layers = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        let layer_idx = read_u32(raw, &mut cur)? as usize;
        let in_loop_core = read_u8(raw, &mut cur)? != 0;
        let attn_norm = read_f32_vec(raw, &mut cur)?;
        let mlp_norm = read_f32_vec(raw, &mut cur)?;
        let wq_du = read_f32_vec(raw, &mut cur)?;
        let wk_dv = read_f32_vec(raw, &mut cur)?;
        let wv_dv = read_f32_vec(raw, &mut cur)?;
        let wo_ud = read_f32_vec(raw, &mut cur)?;
        let router_weight = read_f32_vec(raw, &mut cur)?;
        let router_bias = read_f32_vec(raw, &mut cur)?;
        let (experts_w13, experts_w2, packed_w13, packed_w2) = if ver >= 5 {
            let s13 = Inkling2PackedExpertSlab::decode_v5(raw, &mut cur)?;
            let s2 = Inkling2PackedExpertSlab::decode_v5(raw, &mut cur)?;
            (Vec::new(), Vec::new(), Some(s13), Some(s2))
        } else {
            let n_w13 = read_u32(raw, &mut cur)? as usize;
            let w13 = if ver >= 2 {
                let mut items = Vec::with_capacity(n_w13);
                for _ in 0..n_w13 {
                    let expected_len = read_u32(raw, &mut cur)? as usize;
                    let scale = read_f32(raw, &mut cur)?;
                    let packed = read_bytes(raw, &mut cur)?;
                    items.push((packed, scale, expected_len));
                }
                dequantize_experts_parallel(&items, dequantize_2bit_packed)?
            } else {
                let mut exps = Vec::with_capacity(n_w13);
                for _ in 0..n_w13 {
                    exps.push(read_f32_vec(raw, &mut cur)?);
                }
                exps
            };
            let n_w2 = read_u32(raw, &mut cur)? as usize;
            let mut w2_items = Vec::with_capacity(n_w2);
            for _ in 0..n_w2 {
                let expected_len = read_u32(raw, &mut cur)? as usize;
                let scale = read_f32(raw, &mut cur)?;
                let packed = read_bytes(raw, &mut cur)?;
                w2_items.push((packed, scale, expected_len));
            }
            let w2 = dequantize_experts_parallel(&w2_items, dequantize_2bit_packed)?;
            (w13, w2, None, None)
        };
        let causal = if ver >= 3 {
            decode_causal_layer_params(raw, &mut cur, ver)?
        } else {
            Inkling2CausalLayerParams::default_for_layer(&spec, layer_idx)
        };
        layers.push(Inkling2WorkingLayer {
            layer_idx,
            in_loop_core,
            attn_norm,
            mlp_norm,
            wq_du,
            wk_dv,
            wv_dv,
            wo_ud,
            router_weight,
            router_bias,
            experts_w13,
            experts_w2,
            packed_w13,
            packed_w2,
            causal,
        });
    }

    let has_bundle = read_u8(raw, &mut cur)? != 0;
    let bundle = if has_bundle {
        Some(decode_head_bundle(raw, &mut cur)?)
    } else {
        None
    };

    let weights = Inkling2WorkingWeights {
        spec,
        source_format: Inkling2SourceFormat::CompactNativeTopology,
        base_sha256: base_sha256.to_string(),
        tokenizer_json_bytes: None,
        embed_tokens,
        final_norm,
        lm_head,
        layers,
        causal_global,
    };
    Ok((weights, bundle))
}

fn encode_head_bundle(buf: &mut Vec<u8>, bundle: &HeadBundle) -> CoreResult<()> {
    write_str(buf, &bundle.schema);
    write_str(buf, &bundle.bundle_id);
    write_str(buf, &bundle.base_content_sha256);
    write_str(buf, &bundle.graph_semantic_digest);
    write_str(buf, &bundle.observer_spec_digest);
    write_u32(buf, bundle.candidate_codec_version);
    buf.extend_from_slice(&bundle.calibration_temp.to_le_bytes());
    write_str(buf, &bundle.provenance);
    match bundle.signature_hex.as_deref() {
        Some(sig) => {
            buf.push(1);
            write_str(buf, sig);
        }
        None => buf.push(0),
    }
    write_u32(buf, bundle.tensors.len() as u32);
    for t in &bundle.tensors {
        write_str(buf, &t.name);
        write_u32(buf, t.shape.len() as u32);
        for &d in &t.shape {
            write_u32(buf, d as u32);
        }
        write_f32_slice(buf, &t.values);
    }
    Ok(())
}

fn decode_head_bundle(raw: &[u8], cur: &mut usize) -> CoreResult<HeadBundle> {
    let schema = read_str(raw, cur)?;
    let bundle_id = read_str(raw, cur)?;
    let base_content_sha256 = read_str(raw, cur)?;
    let graph_semantic_digest = read_str(raw, cur)?;
    let observer_spec_digest = read_str(raw, cur)?;
    let candidate_codec_version = read_u32(raw, cur)?;
    let calibration_temp = read_f32(raw, cur)?;
    let provenance = read_str(raw, cur)?;
    let has_sig = read_u8(raw, cur)? != 0;
    let signature_hex = if has_sig {
        Some(read_str(raw, cur)?)
    } else {
        None
    };
    let n_tensors = read_u32(raw, cur)? as usize;
    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = read_str(raw, cur)?;
        let n_dims = read_u32(raw, cur)? as usize;
        let mut shape = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            shape.push(read_u32(raw, cur)? as usize);
        }
        let values = read_f32_vec(raw, cur)?;
        tensors.push(HeadTensorEntry {
            name,
            shape,
            values,
        });
    }
    Ok(HeadBundle {
        schema,
        bundle_id,
        base_content_sha256,
        graph_semantic_digest,
        observer_spec_digest,
        candidate_codec_version,
        calibration_temp,
        provenance,
        tensors,
        signature_hex,
    })
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    write_u32(buf, bytes.len() as u32);
    buf.extend_from_slice(bytes);
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_bytes(buf, s.as_bytes());
}

fn write_f32_slice(buf: &mut Vec<u8>, vals: &[f32]) {
    write_u32(buf, vals.len() as u32);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}
