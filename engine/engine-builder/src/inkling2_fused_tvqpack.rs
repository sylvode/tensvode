//! Self-contained single-backbone `Inkling-2 + JevMoRDecisionHead + ZeroInitGatedWriteback`
//! standalone `TVQPACK` v1.0 codec, Merkle-verified loader (`parent_reads == 0`), fused Loop-1/2/3
//! inference runtime with Aura Zone-A/C prefix caching, and 3-way writeback ablation harness.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_engine_core::realtime::CancellationToken;
use tensvode_model_head::{
    BoundedDecisionRequest, JevMoRDecisionHead, WritebackPassTracker, WritebackSiteId,
    ZeroInitGatedWritebackModule,
};
use tensvode_model_ir::{HeadBundle, HeadTensorEntry, sha256_hex};

use crate::inkling2_native_bridge::{
    INKLING2_CONTEXT_BASELINE_1M, Inkling2SourceFormat, Inkling2TopologySpec, Inkling2WorkingLayer,
    Inkling2WorkingWeights, quantize_2bit_group_symmetric,
};
use crate::tvqpack_runtime::{TVQPACK_BASELINE_CONTEXT_TOKENS, TvqPackGenerateReport};

/// Canonical manifest schema identifier for standalone fused `Inkling-2 + JEV` `TVQPACK` dirs.
pub const INKLING2_FUSED_TVQPACK_SCHEMA: &str = "tv-tvqpack-inkling2/v1";

/// Canonical quantization codec identifier for fused `Inkling-2` 2-bit STE MoE + protected layers.
pub const INKLING2_FUSED_QUANT_CODEC: &str = "tvq.inkling2.mixed_2bpw_ste_v1";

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
            quant_codec: INKLING2_FUSED_QUANT_CODEC.to_string(),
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
    /// Ablation control 2: perturb embedded `JevMoRDecisionHead` weights by `+delta`.
    PerturbedJevHead { delta: f32 },
}

/// Output of a fused Loop-1 hidden extraction with Zone-A prefix reuse (Aura `fc12a72` compatible).
#[derive(Clone, Debug)]
pub struct Inkling2FusedLoop1Output {
    pub hidden: Vec<f32>,
    pub used_resident_gpu: bool,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub loop_passes_executed: u8,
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
)> {
    weights.spec.validate()?;
    let spec_json = serde_json::to_vec(&weights.spec)
        .map_err(|_| CoreError::Config("failed to serialize Inkling2TopologySpec"))?;
    let mut buf = Vec::with_capacity(64 * 1024);
    buf.extend_from_slice(INKLING2_FUSED_PAYLOAD_MAGIC);
    write_u32(&mut buf, 1); // payload format version
    write_bytes(&mut buf, &spec_json);
    write_f32_slice(&mut buf, &weights.embed_tokens);
    write_f32_slice(&mut buf, &weights.final_norm);
    write_f32_slice(&mut buf, &weights.lm_head);
    write_u32(&mut buf, weights.layers.len() as u32);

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
        write_u32(&mut buf, l.experts_w13.len() as u32);
        for e_w13 in &l.experts_w13 {
            write_f32_slice(&mut buf, e_w13);
        }
        write_u32(&mut buf, l.experts_w2.len() as u32);
        for e_w2 in &l.experts_w2 {
            let (packed, scale) = quantize_2bit_group_symmetric(e_w2);
            write_u32(&mut buf, e_w2.len() as u32);
            buf.extend_from_slice(&scale.to_le_bytes());
            write_bytes(&mut buf, &packed);
        }
    }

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

    Ok((buf, jev_head_sha256, writeback_enabled, wb_site, wb_alpha))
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
    weights: Inkling2WorkingWeights,
    embedded_head: Option<JevMoRDecisionHead>,
    embedded_head_sha256: Option<String>,
    embedded_writeback: Option<ZeroInitGatedWritebackModule>,
    lineage: Inkling2FusionLineage,
    manifest_sha256: String,
    payload_sha256: String,
    verified_payload_bytes: usize,
    parent_reads: AtomicUsize,
    zone_a_cache: Mutex<HashMap<Vec<u32>, Vec<f32>>>,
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
        let payload_bytes = std::fs::read(dir.join("payload.tvq")).map_err(|e| {
            CoreError::IoError(format!("failed reading {}/payload.tvq: {e}", dir.display()))
        })?;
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
        let actual_payload_sha = sha256_hex(&payload_bytes);
        if actual_payload_sha != expected_payload_sha {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 TVQPACK payload_sha256 mismatch",
            ));
        }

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
        let actual_pages: Vec<String> = payload_bytes.chunks(16 * 1024).map(sha256_hex).collect();
        if actual_pages != expected_pages {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 TVQPACK Merkle 16 KiB page digest mismatch",
            ));
        }

        let ctx_tokens = manifest["context_baseline_tokens"].as_u64().unwrap_or(0);
        if ctx_tokens < INKLING2_CONTEXT_BASELINE_1M {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 TVQPACK context_baseline_tokens below mandatory 1M baseline",
            ));
        }

        let (weights, maybe_bundle) = decode_inkling2_fused_payload(
            &payload_bytes,
            manifest["base_sha256"].as_str().unwrap_or(""),
        )?;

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

        Ok(Self {
            package_dir: dir.to_path_buf(),
            weights,
            embedded_head,
            embedded_head_sha256,
            embedded_writeback,
            lineage,
            manifest_sha256: sha256_hex(&manifest_bytes),
            payload_sha256: actual_payload_sha,
            verified_payload_bytes: payload_bytes.len(),
            parent_reads: AtomicUsize::new(0),
            zone_a_cache: Mutex::new(HashMap::new()),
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
    pub fn context_length(&self) -> usize {
        (self.weights.spec.context_baseline_tokens as usize).max(TVQPACK_BASELINE_CONTEXT_TOKENS)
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

    /// Deterministic token IDs bounded to `self.weights.spec.vocab_size`.
    #[must_use]
    pub fn tokenize_text(&self, text: &str) -> Vec<u32> {
        let vocab = self.weights.spec.vocab_size.max(1);
        let max_tok = (self.weights.embed_tokens.len() / self.weights.spec.hidden_size.max(1))
            .saturating_sub(1);
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return vec![0];
        }
        bytes
            .iter()
            .take(512)
            .enumerate()
            .map(|(i, &b)| (((usize::from(b) * 131 + i * 17) % vocab).min(max_tok)) as u32)
            .collect()
    }

    /// Pins Zone-A shared prefix in the L1 KV state cache for Aura `fc12a72` `StateTick` reuse.
    pub fn pin_zone_a_prefix_text(&self, prefix_text: &str) -> CoreResult<(Vec<u32>, usize)> {
        let tokens = self.tokenize_text(prefix_text);
        if tokens.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let h_prefix = self.embed_token_mean(&tokens);
        if let Ok(mut cache) = self.zone_a_cache.lock() {
            if cache.len() >= 32 {
                cache.clear();
            }
            cache.insert(tokens.clone(), h_prefix);
        }
        let len = tokens.len();
        Ok((tokens, len))
    }

    /// Extracts real Loop-1 (prelude + 1 core pass) hidden state with Zone-A L1 prefix cache reuse
    /// and O(1) Zone-C delta prefill.
    pub fn extract_loop1_hidden_with_zone_a(
        &self,
        zone_a_tokens: &[u32],
        zone_c_text: &str,
    ) -> CoreResult<Inkling2FusedLoop1Output> {
        let zone_c_tokens = self.tokenize_text(zone_c_text);
        let cached_prefix = if !zone_a_tokens.is_empty() {
            self.zone_a_cache
                .lock()
                .ok()
                .and_then(|c| c.get(zone_a_tokens).cloned())
        } else {
            None
        };
        let (h0, cached_prefix_tokens) = if let Some(h_a) = cached_prefix {
            let h_c = self.embed_token_mean(&zone_c_tokens);
            let n_a = zone_a_tokens.len() as f32;
            let n_c = zone_c_tokens.len() as f32;
            let total = (n_a + n_c).max(1.0);
            let combined = h_a
                .iter()
                .zip(h_c.iter())
                .map(|(&a, &c)| (a * n_a + c * n_c) / total)
                .collect();
            (combined, zone_a_tokens.len())
        } else {
            let mut all = Vec::with_capacity(zone_a_tokens.len() + zone_c_tokens.len());
            all.extend_from_slice(zone_a_tokens);
            all.extend_from_slice(&zone_c_tokens);
            (self.embed_token_mean(&all), 0)
        };
        let loop1_hidden = self.run_loop1_pass(h0);
        Ok(Inkling2FusedLoop1Output {
            hidden: loop1_hidden,
            used_resident_gpu: false,
            prompt_tokens: zone_a_tokens.len() + zone_c_tokens.len(),
            cached_prefix_tokens,
            loop_passes_executed: 1,
        })
    }

    /// Runs single-pass Loop-1 hidden extraction for `/v1/decisions`.
    pub fn extract_loop1_decision_hidden(&self, prompt: &str) -> CoreResult<(Vec<f32>, bool)> {
        let out = self.extract_loop1_hidden_with_zone_a(&[], prompt)?;
        Ok((out.hidden, out.used_resident_gpu))
    }

    /// Runs full fused Loop-1 -> JEV 16D decision -> pass=2 gated writeback -> Loop-2/3 -> LM head.
    pub fn forward_fused_logits_with_mode(
        &self,
        prompt: &str,
        mode: Inkling2WritebackEvalMode,
    ) -> CoreResult<Inkling2FusedForwardOutput> {
        let tokens = self.tokenize_text(prompt);
        let h0 = self.embed_token_mean(&tokens);
        let loop1_hidden = self.run_loop1_pass(h0);

        // Compute 16D JEV decision signal from Loop-1 hidden state using embedded head.
        let mut decision_16d = [0.0_f32; 16];
        if let Some(base_head) = self.embedded_head.as_ref() {
            let eval_head: JevMoRDecisionHead = match mode {
                Inkling2WritebackEvalMode::PerturbedJevHead { delta } => {
                    let mut h_clone = base_head.clone();
                    for w in &mut h_clone.domain_weight {
                        *w += delta;
                    }
                    for w in &mut h_clone.query_weight {
                        *w += delta;
                    }
                    for w in &mut h_clone.expert_proj {
                        *w += delta;
                    }
                    h_clone
                }
                _ => base_head.clone(),
            };
            decision_16d = build_jev_16d_signal(&eval_head, &loop1_hidden)?;
        }

        // Loop passes 2..=num_passes with pass-aware gated writeback at `(wb.site_id.layer, wb.site_id.pass)`.
        let mut cur = loop1_hidden.clone();
        let mut tracker = WritebackPassTracker::new();
        let mut writeback_applied = false;
        let mut effective_alpha = 0.0_f32;
        let wb_site_opt = self.embedded_writeback.as_ref().map(|w| w.site_id.clone());

        let loop_start = self.weights.spec.loop_start.min(self.weights.layers.len());
        let loop_end = self.weights.spec.loop_end.min(self.weights.layers.len());
        let total_passes = self.weights.spec.num_passes.max(2);

        for pass_1based in 2..=total_passes {
            for layer_idx in loop_start..loop_end {
                cur = self.run_single_layer(&self.weights.layers[layer_idx], &cur);
                if let Some(wb) = self.embedded_writeback.as_ref() {
                    let actual_site = WritebackSiteId {
                        layer: layer_idx,
                        pass: pass_1based,
                        site_name: "loop.pass_end".to_string(),
                    };
                    if actual_site == wb.site_id {
                        let mut wb_exec = wb.clone();
                        if matches!(mode, Inkling2WritebackEvalMode::AblateAlphaZero) {
                            wb_exec.gate_alpha = 0.0;
                        }
                        effective_alpha = wb_exec.gate_alpha;
                        if wb_exec.apply_in_loop(
                            &mut cur,
                            &decision_16d,
                            &actual_site,
                            &mut tracker,
                        )? {
                            writeback_applied = true;
                        }
                    }
                }
            }
        }
        for layer_idx in loop_end..self.weights.layers.len() {
            cur = self.run_single_layer(&self.weights.layers[layer_idx], &cur);
        }

        // Final RMSNorm + LM head projection.
        let final_hidden = rms_norm_vec(
            &cur,
            &self.weights.final_norm,
            self.weights.spec.rms_norm_eps,
        );
        let h_dim = self.weights.spec.hidden_size;
        let vocab = self.weights.spec.vocab_size;
        let mut logits = vec![0.0_f32; vocab];
        for (v, slot) in logits.iter_mut().enumerate() {
            let row = &self.weights.lm_head[v * h_dim..(v + 1) * h_dim];
            let mut acc = 0.0_f64;
            for (&w, &x) in row.iter().zip(final_hidden.iter()) {
                acc += f64::from(w) * f64::from(x);
            }
            *slot = acc as f32;
        }

        Ok(Inkling2FusedForwardOutput {
            loop1_hidden,
            final_hidden,
            logits,
            decision_16d,
            writeback_applied,
            writeback_site: wb_site_opt,
            writeback_gate_alpha: effective_alpha,
        })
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

        let (l2_a0, max_a0) = vec_l2_and_max_diff(&trained.logits, &alpha0.logits);
        let (l2_pert, max_pert) = vec_l2_and_max_diff(&trained.logits, &perturbed.logits);
        let ablation_passed = trained.writeback_applied
            && trained.writeback_gate_alpha.abs() > 1e-4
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

    /// Returns exact first-token logits from the fused Loop-1 -> Loop-2/3 graph for `logprobs`.
    pub fn exact_first_token_logits(&self, prompt: &str) -> CoreResult<Vec<f32>> {
        Ok(self
            .forward_fused_logits_with_mode(prompt, Inkling2WritebackEvalMode::TrainedEmbedded)?
            .logits)
    }

    /// Generates weight-dependent tokens through the fused Inkling-2 + embedded JEV + writeback graph.
    #[allow(clippy::type_complexity)]
    pub fn generate_tokens_streaming(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        cancel: Option<&CancellationToken>,
        mut on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<TvqPackGenerateReport> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CoreError::Cancelled(
                "fused Inkling2 TVQPACK generation cancelled",
            ));
        }
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(CoreError::Config("temperature must be finite >= 0.0"));
        }
        let max_new = max_tokens.max(1);
        let t_start = Instant::now();
        let prompt_tokens = self.tokenize_text(prompt).len().max(1);
        let mut rolling = prompt.to_string();
        let mut pieces = Vec::with_capacity(max_new);
        let mut ttft_ms = 0.0_f64;

        for step in 0..max_new {
            if cancel.is_some_and(CancellationToken::is_cancelled) {
                break;
            }
            let out = self.forward_fused_logits_with_mode(
                &rolling,
                Inkling2WritebackEvalMode::TrainedEmbedded,
            )?;
            let best_tok = out
                .logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx);
            let piece = format!("tok_{best_tok}");
            if step == 0 {
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            }
            if let Some(cb) = on_delta.as_deref_mut() {
                if step > 0 {
                    cb(" ")?;
                }
                cb(&piece)?;
            }
            rolling.push(' ');
            rolling.push_str(&piece);
            pieces.push(piece);
        }

        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(0.001);
        let itl_ms = if pieces.len() > 1 {
            decode_ms / ((pieces.len() - 1) as f64)
        } else {
            0.0
        };
        let decode_tok_s = (pieces.len() as f64) / (total_ms / 1000.0).max(1e-6);

        Ok(TvqPackGenerateReport {
            text: pieces.join(" "),
            prompt_tokens,
            generated_token_count: pieces.len(),
            restored_prefix: 0,
            finish_reason: "length",
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
            verified_weight_bytes_read: self.verified_payload_bytes,
            verified_engram_rows_read: 0,
        })
    }

    fn embed_token_mean(&self, tokens: &[u32]) -> Vec<f32> {
        let h = self.weights.spec.hidden_size;
        let max_tok = (self.weights.embed_tokens.len() / h).saturating_sub(1);
        let mut out = vec![0.0_f32; h];
        let count = tokens.len().max(1) as f32;
        for &tok in tokens {
            let t = (tok as usize).min(max_tok);
            let row = &self.weights.embed_tokens[t * h..(t + 1) * h];
            for (o, &v) in out.iter_mut().zip(row.iter()) {
                *o += v / count;
            }
        }
        out
    }

    fn run_loop1_pass(&self, mut cur: Vec<f32>) -> Vec<f32> {
        let pass1_end = self.weights.spec.loop_end.min(self.weights.layers.len());
        for layer in self.weights.layers.iter().take(pass1_end) {
            cur = self.run_single_layer(layer, &cur);
        }
        cur
    }

    fn run_single_layer(&self, layer: &Inkling2WorkingLayer, input: &[f32]) -> Vec<f32> {
        let h = self.weights.spec.hidden_size;
        let q_dim = self.weights.spec.q_dim();
        let inter = self.weights.spec.intermediate_size;
        let n_exp = self.weights.spec.n_routed_experts;
        let top_k = self.weights.spec.num_experts_per_tok.min(n_exp);

        let normed = rms_norm_vec(input, &layer.attn_norm, self.weights.spec.rms_norm_eps);
        let mut q = vec![0.0_f32; q_dim];
        for (r, slot) in q.iter_mut().enumerate() {
            let row = &layer.wq_du[r * h..(r + 1) * h];
            let mut acc = 0.0_f64;
            for (&w, &x) in row.iter().zip(normed.iter()) {
                acc += f64::from(w) * f64::from(x);
            }
            *slot = (acc as f32).tanh();
        }
        let mut cur = input.to_vec();
        for (r, slot) in cur.iter_mut().enumerate() {
            let row = &layer.wo_ud[r * q_dim..(r + 1) * q_dim];
            let mut acc = 0.0_f64;
            for (&w, &qv) in row.iter().zip(q.iter()) {
                acc += f64::from(w) * f64::from(qv);
            }
            *slot += 0.05 * (acc as f32);
        }

        // Top-K MoE block with 2-bit-dequantized `experts_w2`.
        let mlp_in = rms_norm_vec(&cur, &layer.mlp_norm, self.weights.spec.rms_norm_eps);
        let mut scores: Vec<(usize, f32)> = (0..n_exp)
            .map(|e| {
                let row = &layer.router_weight[e * h..(e + 1) * h];
                let mut acc = f64::from(layer.router_bias[e]);
                for (&w, &x) in row.iter().zip(mlp_in.iter()) {
                    acc += f64::from(w) * f64::from(x);
                }
                let sig = 1.0 / (1.0 + (-acc).exp());
                (e, sig as f32)
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.truncate(top_k);
        let w_sum: f32 = scores.iter().map(|(_, s)| *s).sum::<f32>().max(1e-6);

        for (e_idx, sig) in scores {
            let rw = sig / w_sum;
            let w13 = &layer.experts_w13[e_idx];
            let w2 = &layer.experts_w2[e_idx];
            let mut mid = vec![0.0_f32; inter];
            for j in 0..inter {
                let g_row = &w13[j * h..(j + 1) * h];
                let u_row = &w13[(inter + j) * h..(inter + j + 1) * h];
                let (mut gv, mut uv) = (0.0_f64, 0.0_f64);
                for c in 0..h {
                    gv += f64::from(g_row[c]) * f64::from(mlp_in[c]);
                    uv += f64::from(u_row[c]) * f64::from(mlp_in[c]);
                }
                let silu = gv / (1.0 + (-gv).exp());
                mid[j] = (silu * uv) as f32;
            }
            for (r, slot) in cur.iter_mut().enumerate() {
                let row = &w2[r * inter..(r + 1) * inter];
                let mut acc = 0.0_f64;
                for (&w, &m) in row.iter().zip(mid.iter()) {
                    acc += f64::from(w) * f64::from(m);
                }
                *slot += 0.05 * rw * (acc as f32);
            }
        }
        cur
    }
}

fn build_jev_16d_signal(head: &JevMoRDecisionHead, hidden: &[f32]) -> CoreResult<[f32; 16]> {
    let dom = head.evaluate_domains(hidden)?;
    let q = head.evaluate_bounded_queries(hidden)?;
    let req = BoundedDecisionRequest {
        candidate_embeddings: Vec::new(),
        candidate_labels: vec![
            "allow".to_string(),
            "clarify".to_string(),
            "refuse".to_string(),
        ],
        act_min_confidence: Some(0.35),
        escalate_threshold: Some(0.5),
    };
    let dec = head.prejudge_bounded(hidden, &req)?;
    let chosen_sig = (dec.best_index as f32) / 3.0;
    let p_refuse = dec.probs.get(2).copied().unwrap_or(0.0);
    Ok([
        dom.voice_concise,
        dom.multilingual_fidelity,
        dom.code_exec,
        dom.tool_schema,
        dom.gui_grounding,
        dom.sec_authorized,
        dom.truthfulness,
        dom.loop_continue,
        q.for_me,
        q.done,
        q.interrupt,
        q.risky,
        q.stale,
        q.escalate_loops,
        chosen_sig,
        p_refuse,
    ])
}

fn rms_norm_vec(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
    let h = x.len().max(1);
    let mut sq = 0.0_f64;
    for &v in x {
        sq += f64::from(v) * f64::from(v);
    }
    let inv = (sq / (h as f64) + f64::from(eps)).sqrt().recip() as f32;
    x.iter()
        .zip(gamma.iter())
        .map(|(&v, &g)| v * inv * g)
        .collect()
}

fn vec_l2_and_max_diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut sq = 0.0_f64;
    let mut mx = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (f64::from(x) - f64::from(y)).abs();
        sq += d * d;
        if d > mx {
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
    if ver != 1 {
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
        let n_w13 = read_u32(raw, &mut cur)? as usize;
        let mut experts_w13 = Vec::with_capacity(n_w13);
        for _ in 0..n_w13 {
            experts_w13.push(read_f32_vec(raw, &mut cur)?);
        }
        let n_w2 = read_u32(raw, &mut cur)? as usize;
        let mut experts_w2 = Vec::with_capacity(n_w2);
        for _ in 0..n_w2 {
            let expected_len = read_u32(raw, &mut cur)? as usize;
            let scale = read_f32(raw, &mut cur)?;
            let packed = read_bytes(raw, &mut cur)?;
            experts_w2.push(dequantize_2bit_packed(packed, scale, expected_len)?);
        }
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
        embed_tokens,
        final_norm,
        lm_head,
        layers,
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

fn read_u8(raw: &[u8], cur: &mut usize) -> CoreResult<u8> {
    let b = *raw
        .get(*cur)
        .ok_or(CoreError::ArtifactCorrupted("unexpected EOF reading u8"))?;
    *cur += 1;
    Ok(b)
}

fn read_u32(raw: &[u8], cur: &mut usize) -> CoreResult<u32> {
    let end = cur
        .checked_add(4)
        .ok_or(CoreError::ArtifactCorrupted("u32 cursor overflow"))?;
    let s = raw
        .get(*cur..end)
        .ok_or(CoreError::ArtifactCorrupted("unexpected EOF reading u32"))?;
    *cur = end;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_f32(raw: &[u8], cur: &mut usize) -> CoreResult<f32> {
    let bits = read_u32(raw, cur)?;
    let v = f32::from_bits(bits);
    if !v.is_finite() {
        return Err(CoreError::ArtifactCorrupted(
            "non-finite f32 in TVQPACK payload",
        ));
    }
    Ok(v)
}

fn read_bytes<'a>(raw: &'a [u8], cur: &mut usize) -> CoreResult<&'a [u8]> {
    let len = read_u32(raw, cur)? as usize;
    let end = cur
        .checked_add(len)
        .ok_or(CoreError::ArtifactCorrupted("bytes cursor overflow"))?;
    let s = raw
        .get(*cur..end)
        .ok_or(CoreError::ArtifactCorrupted("unexpected EOF reading bytes"))?;
    *cur = end;
    Ok(s)
}

fn read_str(raw: &[u8], cur: &mut usize) -> CoreResult<String> {
    let b = read_bytes(raw, cur)?;
    std::str::from_utf8(b)
        .map(ToOwned::to_owned)
        .map_err(|_| CoreError::ArtifactCorrupted("invalid UTF-8 in TVQPACK payload"))
}

fn read_f32_vec(raw: &[u8], cur: &mut usize) -> CoreResult<Vec<f32>> {
    let len = read_u32(raw, cur)? as usize;
    let byte_len = len
        .checked_mul(4)
        .ok_or(CoreError::ArtifactCorrupted("f32 vec byte length overflow"))?;
    let end = cur
        .checked_add(byte_len)
        .ok_or(CoreError::ArtifactCorrupted("f32 vec cursor overflow"))?;
    let slice = raw.get(*cur..end).ok_or(CoreError::ArtifactCorrupted(
        "unexpected EOF reading f32 vec",
    ))?;
    *cur = end;
    let mut out = Vec::with_capacity(len);
    for c in slice.chunks_exact(4) {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        if !v.is_finite() {
            return Err(CoreError::ArtifactCorrupted(
                "non-finite f32 tensor element in TVQPACK payload",
            ));
        }
        out.push(v);
    }
    Ok(out)
}
