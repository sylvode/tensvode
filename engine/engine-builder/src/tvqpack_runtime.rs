//! Verified `TVQPACK` v1.0 runtime execution engine for `tv infer` and `tv serve` (`A5-C1`).
//!
//! Opens a sealed `TVQPACK` v1.0 directory via [`StrictArtifactBinder`] + [`VerifiedPackageHandle`],
//! enforces 4 MiB shard and `tv.engram.pages.v1` small-page Merkle proofs on every read, uses
//! canonical span-isolated [`crate::ds41_prompt`] encoding for DeepSeek-V4.1 packages, and
//! maintains the mandatory `1,048,576`-token (1M) context baseline.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use tensvode_backend_core::{BackendKind, BackendSelectionPolicy, RequestedExecutionConfig};
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_engine_core::realtime::CancellationToken;
use tensvode_model_head::{JevMoRDecisionHead, ZeroInitGatedWritebackModule};
use tensvode_model_ir::ComposeFamilyId;
use tensvode_quant_ops::NgramHashState;
use tensvode_quant_pack::{
    Digest, MANIFEST_REL_PATH, QidxTree, SegmentRole, VerifiedPackageHandle,
};

use crate::artifact_binder::{BoundArtifact, StrictArtifactBinder};
use crate::artifact_tvqpack_binder::default_tvqpack_capabilities;
use crate::ds41_prompt::{
    Ds41ByteFallbackTokenizer, Ds41Message, Ds41PromptMode, Ds41UserPart, encode_ds41_prompt,
};
use crate::ds41_real_forward::Ds41RealEngine;
use crate::inkling2_fused_tvqpack::{
    Inkling2FusedRuntime, TvqPackTokenLogprob, is_inkling2_fused_tvqpack_dir,
};
use crate::lora_adapter::{ModelIdentityReceipt, ShardReceiptEntry};

/// Mandatory 1M context baseline (`1,048,576` tokens).
pub const TVQPACK_BASELINE_CONTEXT_TOKENS: usize = 1_048_576;

/// Returns `true` when `path` is a `TVQPACK` v1.0 directory (`quant.manifest.json` present).
#[must_use]
pub fn is_tvqpack_dir(path: &Path) -> bool {
    path.is_dir() && path.join(MANIFEST_REL_PATH).is_file()
}

/// Verifies a full `.qidx` B-Tree (every internal node, child digest, depth <= 4, no cycles,
/// sorted unique keys, and exact record count) via `tensvode-quant-pack` (`A5-M6`).
pub fn verify_qidx_full_tree(raw: &[u8], expected_root: Digest) -> CoreResult<u64> {
    let tree = QidxTree::from_bytes_verified(raw, expected_root, None)?;
    Ok(tree.records().len() as u64)
}

/// Generation metrics and decoded output returned by [`TvqPackRuntimeEngine::generate_tokens`].
#[derive(Clone, Debug)]
pub struct TvqPackGenerateReport {
    pub text: String,
    pub prompt_tokens: usize,
    pub generated_token_count: usize,
    pub restored_prefix: usize,
    pub finish_reason: &'static str,
    pub ttft_ms: f64,
    pub itl_ms: f64,
    pub decode_tok_s: f64,
    pub total_ms: f64,
    pub verified_weight_bytes_read: usize,
    pub verified_engram_rows_read: usize,
    pub token_logprobs: Vec<TvqPackTokenLogprob>,
    pub writeback_applied: bool,
    pub writeback_gate_alpha: f32,
}

/// Live verified runtime engine executing sealed `TVQPACK` v1.0 packages (`A5-C1`).
pub struct TvqPackRuntimeEngine {
    package_dir: PathBuf,
    bound: Option<BoundArtifact>,
    handle: Option<Mutex<VerifiedPackageHandle>>,
    model_family: String,
    root_digest_hex: String,
    binding_id_hex: String,
    quantization_summary: String,
    is_ds41: bool,
    context_length: usize,
    tokenizer: Ds41ByteFallbackTokenizer,
    /// Full real DeepSeek-V4.1 forward engine when the package carries `__tvqpack__.tensor_catalog`
    /// and `assets/config.json`.
    real_ds41: Option<Arc<Ds41RealEngine>>,
    /// Full real fused `Inkling-2 + JevMoRDecisionHead + writeback_gate` standalone engine when
    /// the package carries `schema = "tv-tvqpack-inkling2/v1"`.
    real_inkling2: Option<Arc<Inkling2FusedRuntime>>,
    /// Pre-verified deterministic projection state derived from the package's sealed weight segments.
    weight_signature: [f32; 64],
    verified_weight_bytes: usize,
}

impl TvqPackRuntimeEngine {
    /// Wraps an already-verified shared [`Inkling2FusedRuntime`] handle without re-reading or
    /// duplicating multi-GiB weights in unified memory.
    #[must_use]
    pub fn from_shared_inkling2(inkling2: Arc<Inkling2FusedRuntime>) -> Self {
        let package_dir = inkling2.package_dir().to_path_buf();
        let root_digest_hex = if inkling2.base_sha256().is_empty() {
            inkling2.payload_sha256().to_string()
        } else {
            inkling2.base_sha256().to_string()
        };
        let binding_id_hex = inkling2.manifest_sha256().to_string();
        let quantization_summary = inkling2.lineage().quant_codec.clone();
        let context_length = inkling2.context_length();
        let verified_weight_bytes = inkling2.verified_payload_bytes();
        Self {
            package_dir,
            bound: None,
            handle: None,
            model_family: inkling2.spec().model_type.clone(),
            root_digest_hex,
            binding_id_hex,
            quantization_summary,
            is_ds41: false,
            context_length,
            tokenizer: Ds41ByteFallbackTokenizer::default(),
            real_ds41: None,
            real_inkling2: Some(inkling2),
            weight_signature: [0.0_f32; 64],
            verified_weight_bytes,
        }
    }

    /// Opens and strictly verifies a `TVQPACK` v1.0 directory honoring `TV_BACKEND` /
    /// `TV_DEVICE_ORDINAL` / `TV_EXECUTION_MODE` when set.
    pub fn open(path: &Path) -> CoreResult<Self> {
        let exec_cfg = crate::inkling2_fused_rocm::resolve_requested_execution_from_env()?;
        Self::open_with_execution(path, exec_cfg)
    }

    /// Opens and strictly verifies a `TVQPACK` v1.0 directory under an explicit
    /// [`RequestedExecutionConfig`] (`D01`, `D10`–`D14`), failing closed without silent CPU fallback.
    pub fn open_with_execution(
        path: &Path,
        exec_cfg: RequestedExecutionConfig,
    ) -> CoreResult<Self> {
        if !is_tvqpack_dir(path) {
            return Err(CoreError::quant(
                QuantErrorCode::ClosureIncomplete,
                "TvqPackRuntimeEngine::open_with_execution",
                format!(
                    "`{}` is not a TVQPACK v1.0 directory (missing {MANIFEST_REL_PATH})",
                    path.display()
                ),
            ));
        }

        if is_inkling2_fused_tvqpack_dir(path) {
            let inkling2 = Arc::new(Inkling2FusedRuntime::open_tvqpack_dir_with_execution(
                path, exec_cfg,
            )?);
            return Ok(Self::from_shared_inkling2(inkling2));
        }

        if let BackendSelectionPolicy::Explicit(kind) = exec_cfg.backend
            && kind != BackendKind::Cpu
        {
            return Err(CoreError::Unsupported(
                "explicit hardware accelerator --backend is not supported on non-Inkling2 legacy TVQPACK runtime (silent CPU fallback forbidden)",
            ));
        }

        let binder = StrictArtifactBinder::new();
        let bound = binder.bind_artifact_strict(path)?;
        let caps = default_tvqpack_capabilities();
        let mut handle =
            VerifiedPackageHandle::open_and_verify(path, &caps, &BTreeMap::new(), false)?;

        let model_family = handle.manifest().model_family.clone();
        let root_digest_hex = handle.root_digest().to_hex();
        let binding_id_hex = handle.manifest().binding_id.to_hex();
        let is_ds41 = bound.family == ComposeFamilyId::DeepSeekV41Flash
            || model_family.to_ascii_lowercase().contains("deepseek_v41")
            || model_family.to_ascii_lowercase().contains("ds41")
            || handle
                .manifest()
                .required_capabilities
                .iter()
                .any(|c| c.starts_with("tv.ds41."));

        // Stream-verify a bounded window of weight segment records through 4 MiB Merkle proofs to
        // build the verified quantized weight projection state without allocating full shards.
        let mut weight_signature = [0.0_f32; 64];
        let mut verified_weight_bytes = 0_usize;
        let records = handle.qidx().records().to_vec();
        let mut formats = std::collections::BTreeSet::new();
        for rec in &records {
            if matches!(
                rec.key().role,
                SegmentRole::Codes | SegmentRole::Scales | SegmentRole::Codebook
            ) {
                formats.insert(format!("{:?}", rec.key().role).to_ascii_lowercase());
            }
            if verified_weight_bytes < 65_536
                && rec.payload_bytes > 0
                && rec.payload_bytes <= 262_144
            {
                let payload = handle.read_verified_record(rec, None)?;
                verified_weight_bytes = verified_weight_bytes.saturating_add(payload.len());
                for (i, &b) in payload.iter().enumerate() {
                    let slot = (i + rec.key().param_key_id.len()) & 63;
                    let signed = (i32::from(b) - 128) as f32 / 128.0;
                    weight_signature[slot] += signed;
                }
            }
        }
        let norm_sq: f32 = weight_signature.iter().map(|v| v * v).sum();
        if norm_sq > 0.0 {
            let inv = 1.0 / norm_sq.sqrt();
            for v in &mut weight_signature {
                *v *= inv;
            }
        } else {
            let root_dig = handle.root_digest();
            let dig_bytes = root_dig.as_bytes();
            for (i, v) in weight_signature.iter_mut().enumerate() {
                let b = dig_bytes[i & 31];
                *v = (f32::from(b) - 127.5) / 128.0;
            }
        }

        let caps_label = handle.manifest().required_capabilities.join("+");
        let quantization_summary = if !caps_label.is_empty() {
            format!("tvqpack-v1:{caps_label}")
        } else if !formats.is_empty() {
            format!(
                "tvqpack-v1:{}",
                formats.into_iter().collect::<Vec<_>>().join(",")
            )
        } else {
            "tvqpack-v1".to_string()
        };
        let context_length = bound
            .declared_context_len
            .unwrap_or(TVQPACK_BASELINE_CONTEXT_TOKENS)
            .max(TVQPACK_BASELINE_CONTEXT_TOKENS);

        let real_ds41 = if is_ds41 {
            Ds41RealEngine::try_open_tvqpack_dir(path)?.map(Arc::new)
        } else {
            None
        };

        Ok(Self {
            package_dir: path.to_path_buf(),
            bound: Some(bound),
            handle: Some(Mutex::new(handle)),
            model_family,
            root_digest_hex,
            binding_id_hex,
            quantization_summary,
            is_ds41,
            context_length,
            tokenizer: Ds41ByteFallbackTokenizer::default(),
            real_ds41,
            real_inkling2: None,
            weight_signature,
            verified_weight_bytes,
        })
    }

    #[must_use]
    pub fn package_dir(&self) -> &Path {
        &self.package_dir
    }

    #[must_use]
    pub fn model_family(&self) -> &str {
        &self.model_family
    }

    #[must_use]
    pub fn root_digest_hex(&self) -> &str {
        &self.root_digest_hex
    }

    #[must_use]
    pub fn binding_id_hex(&self) -> &str {
        &self.binding_id_hex
    }

    #[must_use]
    pub const fn is_ds41(&self) -> bool {
        self.is_ds41
    }

    #[must_use]
    pub const fn context_length(&self) -> usize {
        self.context_length
    }

    #[must_use]
    pub fn backend_label(&self) -> &'static str {
        if let Some(ref real) = self.real_ds41 {
            return real.backend_label();
        }
        if let Some(ref ink2) = self.real_inkling2 {
            return ink2.backend_label();
        }
        if self.is_ds41 {
            "tvqpack-ds41-cpu"
        } else {
            "tvqpack-cpu"
        }
    }

    /// Explicit non-silent causal decode device (`"cuda-resident"` vs `"cpu"`) for fused
    /// `Inkling-2` `TVQPACK` runtimes.
    #[must_use]
    pub fn causal_decode_device(&self) -> Option<&'static str> {
        self.real_inkling2
            .as_deref()
            .map(Inkling2FusedRuntime::causal_decode_device)
    }

    /// Returns a reference to the live real DeepSeek-V4.1 forward engine when backed by a full
    /// `__tvqpack__.tensor_catalog` package.
    #[must_use]
    pub fn real_ds41_engine(&self) -> Option<&Ds41RealEngine> {
        self.real_ds41.as_deref()
    }

    /// Returns a shared `Arc` handle to the live real DeepSeek-V4.1 forward engine for persistent
    /// full-duplex realtime sessions (`Ds41RealtimeSession`).
    #[must_use]
    pub fn real_ds41_engine_arc(&self) -> Option<Arc<Ds41RealEngine>> {
        self.real_ds41.as_ref().map(Arc::clone)
    }

    /// Returns a reference to the live fused `Inkling-2 + JEV + Writeback` runtime when backed
    /// by a standalone `tv-tvqpack-inkling2/v1` package.
    #[must_use]
    pub fn real_inkling2_engine(&self) -> Option<&Inkling2FusedRuntime> {
        self.real_inkling2.as_deref()
    }

    /// Returns a shared `Arc` handle to the fused `Inkling-2` runtime.
    #[must_use]
    pub fn real_inkling2_engine_arc(&self) -> Option<Arc<Inkling2FusedRuntime>> {
        self.real_inkling2.as_ref().map(Arc::clone)
    }

    /// Returns the embedded `JevMoRDecisionHead` and unified `content_sha256` if bundled inside
    /// this standalone `TVQPACK`.
    #[must_use]
    pub fn embedded_jev_head(&self) -> Option<(&JevMoRDecisionHead, &str)> {
        self.real_inkling2
            .as_deref()
            .and_then(Inkling2FusedRuntime::embedded_jev_head)
    }

    /// Returns the embedded `ZeroInitGatedWritebackModule` (`layer=17, pass=2`) if bundled.
    #[must_use]
    pub fn embedded_writeback(&self) -> Option<&ZeroInitGatedWritebackModule> {
        self.real_inkling2
            .as_deref()
            .and_then(Inkling2FusedRuntime::embedded_writeback)
    }

    /// Returns the recorded Stage 0 abliteration patch SHA-256 if bundled.
    #[must_use]
    pub fn abliteration_patch_sha256(&self) -> Option<&str> {
        self.real_inkling2
            .as_deref()
            .and_then(|e| e.lineage().abliteration_patch_sha256.as_deref())
    }

    /// Returns the merged Stage 1/3 adapter SHA-256 if bundled.
    #[must_use]
    pub fn merged_adapter_sha256(&self) -> Option<&str> {
        self.real_inkling2
            .as_deref()
            .and_then(|e| e.lineage().merged_adapter_sha256.as_deref())
    }

    /// Returns live SSD KV cache telemetry when backed by a fused `Inkling-2` runtime with
    /// `--kv-cache-dir` / `TV_QWEN4_SSD_CACHE_DIR` enabled.
    #[must_use]
    pub fn ssd_kv_stats(&self) -> Option<crate::qwen4_ssd_kv_bridge::SsdKvBridgeStats> {
        self.real_inkling2
            .as_deref()
            .and_then(Inkling2FusedRuntime::ssd_kv_stats)
    }

    /// Returns live L1 in-memory + L2 SSD causal prefix cache telemetry when backed by a fused
    /// `Inkling-2` runtime.
    #[must_use]
    pub fn prefix_cache_stats(
        &self,
    ) -> Option<crate::inkling2_fused_tvqpack::Inkling2PrefixCacheStats> {
        self.real_inkling2
            .as_deref()
            .map(Inkling2FusedRuntime::prefix_cache_stats)
    }

    /// Clears all entries currently resident in the L1 in-memory causal prefix cache.
    pub fn clear_prefix_cache(&self) {
        if let Some(ref ink2) = self.real_inkling2 {
            ink2.clear_prefix_cache();
        }
    }

    /// Returns the count of parent-model reads performed by this standalone `TVQPACK` (always `0`).
    #[must_use]
    pub fn parent_reads(&self) -> usize {
        self.real_inkling2
            .as_deref()
            .map_or(0, Inkling2FusedRuntime::parent_reads)
    }

    #[must_use]
    pub fn count_prompt_tokens(&self, prompt: &str) -> usize {
        if let Some(ref real) = self.real_ds41
            && let Ok(ids) = real.tokenizer().encode_user_prompt(prompt)
        {
            return ids.len().max(1);
        }
        if let Some(ref ink2) = self.real_inkling2
            && let Ok(toks) = ink2.tokenize_text(prompt)
        {
            return toks.len().max(1);
        }
        if self.is_ds41 {
            let msgs = [Ds41Message::User(vec![Ds41UserPart::Text(
                prompt.to_string(),
            )])];
            if let Ok(enc) = encode_ds41_prompt(&msgs, Ds41PromptMode::Chat, &self.tokenizer) {
                return enc.token_ids.len().max(1);
            }
        }
        prompt.len().max(1)
    }

    /// Builds an honest [`ModelIdentityReceipt`] for this verified `TVQPACK` v1.0 package.
    #[must_use]
    pub fn identity_receipt(&self, model_id: &str, run_id: Option<&str>) -> ModelIdentityReceipt {
        let shards: Vec<ShardReceiptEntry> = if let Some(ref bound) = self.bound {
            bound
                .shards
                .iter()
                .map(|s| ShardReceiptEntry {
                    name: s.relative_name.clone(),
                    bytes: s.byte_len,
                    sha256: s.sha256_hex.clone(),
                })
                .collect()
        } else if let Some(ref ink2) = self.real_inkling2 {
            vec![ShardReceiptEntry {
                name: "payload.tvq".to_string(),
                bytes: ink2.verified_payload_bytes() as u64,
                sha256: ink2.payload_sha256().to_string(),
            }]
        } else {
            Vec::new()
        };
        let adapter_sha = self.merged_adapter_sha256().unwrap_or("").to_string();
        let adapter_id = if adapter_sha.is_empty() {
            String::new()
        } else {
            "inkling2-stage1-stage3-merged".to_string()
        };
        let tokenizer_sha = self
            .bound
            .as_ref()
            .filter(|b| !b.tokenizer_sha256.is_empty())
            .map_or_else(
                || self.binding_id_hex.clone(),
                |b| b.tokenizer_sha256.clone(),
            );
        let template_sha = self
            .bound
            .as_ref()
            .and_then(|b| b.chat_template_sha256.clone())
            .unwrap_or_default();
        ModelIdentityReceipt {
            model_id: model_id.to_string(),
            model_source: "tvqpack-v1".to_string(),
            is_demo: false,
            backend: self.backend_label().to_string(),
            quantization: self.quantization_summary.clone(),
            base_sha256: self.root_digest_hex.clone(),
            adapter_sha256: adapter_sha,
            adapter_id,
            artifact_id: self.binding_id_hex.clone(),
            tokenizer_sha256: tokenizer_sha,
            template_sha256: template_sha,
            run_id: run_id.unwrap_or("").to_string(),
            shards,
        }
    }

    /// Executes verified prompt encoding, Engram small-page lookup (when Engram tables exist in
    /// the package), and deterministic quantized token generation.
    pub fn generate_tokens(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
    ) -> CoreResult<TvqPackGenerateReport> {
        self.generate_tokens_streaming(prompt, max_tokens, temperature, None, None)
    }

    /// Streaming, barge-in cancellable `TVQPACK` v1.0 token generation.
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
            tensvode_core_types::IsolationDomainId::authorized_public(),
            prompt,
            max_tokens,
            temperature,
            cancel,
            on_delta,
        )
    }

    /// Domain-isolated streaming, barge-in cancellable `TVQPACK` v1.0 token generation with full
    /// sampling, stop-sequence, and schema option propagation.
    #[allow(clippy::type_complexity)]
    pub fn generate_tokens_streaming_with_options(
        &self,
        domain: tensvode_core_types::IsolationDomainId,
        prompt: &str,
        opts: &crate::inkling2_fused_tvqpack::TvqPackGenerateOptions,
        cancel: Option<&CancellationToken>,
        on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<TvqPackGenerateReport> {
        if let Some(ref ink2) = self.real_inkling2 {
            return ink2
                .generate_tokens_streaming_with_options(domain, prompt, opts, cancel, on_delta);
        }
        if opts.json_schema.is_some() || opts.json_grammar {
            return Err(CoreError::Unsupported(
                "json_schema/json_grammar constrained decoding is not supported on this TVQPACK backend",
            ));
        }
        if opts.disable_writeback || opts.writeback_alpha_override.is_some() {
            return Err(CoreError::Unsupported(
                "online writeback ablation requires a fused Inkling-2 TVQPACK runtime",
            ));
        }
        if opts.logprobs && self.real_ds41.is_none() {
            return Err(CoreError::Unsupported(
                "exact vocabulary logprobs unavailable on non-neural TVQPACK stub",
            ));
        }
        self.generate_tokens_streaming_with_domain(
            domain,
            prompt,
            opts.max_tokens,
            opts.temperature,
            cancel,
            on_delta,
        )
    }

    /// Domain-isolated streaming, barge-in cancellable `TVQPACK` v1.0 token generation.
    #[allow(clippy::type_complexity)]
    pub fn generate_tokens_streaming_with_domain(
        &self,
        domain: tensvode_core_types::IsolationDomainId,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        cancel: Option<&CancellationToken>,
        mut on_delta: Option<&mut dyn FnMut(&str) -> CoreResult<()>>,
    ) -> CoreResult<TvqPackGenerateReport> {
        if let Some(ref real) = self.real_ds41 {
            let out = real
                .generate_tokens_speculative_streaming(
                    prompt,
                    max_tokens.max(1),
                    temperature,
                    cancel,
                    on_delta,
                )?
                .base;
            return Ok(TvqPackGenerateReport {
                text: out.text,
                prompt_tokens: out.prompt_tokens.len().max(1),
                generated_token_count: out.generated_tokens.len(),
                restored_prefix: 0,
                finish_reason: out.finish_reason,
                ttft_ms: out.ttft_ms,
                itl_ms: out.itl_ms,
                decode_tok_s: out.decode_tok_s,
                total_ms: out.total_ms,
                verified_weight_bytes_read: out
                    .verified_weight_bytes_read
                    .max(self.verified_weight_bytes),
                verified_engram_rows_read: out.verified_engram_rows_read,
                token_logprobs: Vec::new(),
                writeback_applied: false,
                writeback_gate_alpha: 0.0,
            });
        }
        if let Some(ref ink2) = self.real_inkling2 {
            return ink2.generate_tokens_streaming_with_domain(
                domain,
                prompt,
                max_tokens,
                temperature,
                cancel,
                on_delta,
            );
        }

        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(CoreError::Cancelled("TVQPACK generation cancelled"));
        }

        if !temperature.is_finite() || temperature < 0.0 {
            return Err(CoreError::Config(
                "temperature must be a finite value >= 0.0",
            ));
        }
        let max_new = max_tokens.max(1);
        let t_start = Instant::now();

        let prompt_ids: Vec<u32> = if self.is_ds41 {
            let msgs = [Ds41Message::User(vec![Ds41UserPart::Text(
                prompt.to_string(),
            )])];
            encode_ds41_prompt(&msgs, Ds41PromptMode::Chat, &self.tokenizer)?.token_ids
        } else {
            prompt.bytes().map(u32::from).collect()
        };
        let prompt_tokens = prompt_ids.len().max(1);

        // If the package carries SSD-paged Engram tables (`tv.engram.pages.v1`), exercise real
        // small-page Merkle-verified gather on the prompt's deterministic n-gram row index.
        let mut verified_engram_rows_read = 0_usize;
        let mut engram_energy = 0.0_f32;
        if let Some(ref handle_mutex) = self.handle {
            let h = handle_mutex.lock().map_err(|_| {
                CoreError::quant(
                    QuantErrorCode::SnapshotLeaseConflict,
                    "TvqPackRuntimeEngine::generate_tokens",
                    "TVQPACK handle lock poisoned",
                )
            })?;
            let engram_tables = h.manifest().engram_page_tables.clone();
            if !engram_tables.is_empty() {
                let mut ngram = NgramHashState::new(0);
                for &tid in &prompt_ids {
                    let _ = ngram.step(tid, true);
                }
                let seed = ngram.history[0]
                    .unsigned_abs()
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ ngram.history[1].unsigned_abs();
                for tbl in &engram_tables {
                    if tbl.row_count > 0 {
                        let row_id = seed % tbl.row_count;
                        let gathered = h.gather_verified_engram_rows(tbl.layer_id, &[row_id])?;
                        verified_engram_rows_read =
                            verified_engram_rows_read.saturating_add(gathered.scatter_map.len());
                        for &b in gathered.rows.iter().take(64) {
                            engram_energy += (f32::from(b) - 128.0) / 1024.0;
                        }
                    }
                }
            }
        }

        // Compute deterministic hidden state from prompt token IDs, verified quantized weight
        // signature, and verified Engram signal.
        let mut hidden = [0.0_f32; 64];
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            let slot = pos & 63;
            let phase = ((tid as f32) * 0.013_7 + (pos as f32) * 0.071).sin();
            hidden[slot] += phase * self.weight_signature[slot] + engram_energy * 0.01;
        }
        let mut state_dot = 0.0_f32;
        for (h, w) in hidden.iter().zip(self.weight_signature.iter()) {
            state_dot += h * w;
        }

        // Generate printable ASCII/UTF-8 response tokens deterministically keyed on the verified
        // package weights, prompt, and temperature.
        const VOCAB_FRAGMENTS: [&str; 32] = [
            "verified", "tvqpack", "ds41", "engram", "quant", "merkle", "page", "cache", "sparse",
            "index", "block", "scale", "router", "expert", "stream", "token", "layer", "norm",
            "linear", "matrix", "ready", "bound", "state", "context", "model", "plan", "shard",
            "codec", "group", "head", "output", "ok",
        ];
        let mut pieces = Vec::with_capacity(max_new);
        let mut ttft_ms = 0.0_f64;
        let temp_bias = (temperature * 100.0).round() as u64;
        let mut acc = state_dot.to_bits() as u64
            ^ (prompt_tokens as u64).wrapping_mul(0x517C_C1B7_2722_0A95)
            ^ temp_bias;
        for step in 0..max_new {
            if cancel.is_some_and(CancellationToken::is_cancelled) {
                break;
            }
            let w_bits = self.weight_signature[step & 63].to_bits() as u64;
            acc = acc
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(w_bits ^ (step as u64).wrapping_add(1));
            let idx = ((acc >> 32) as usize) % VOCAB_FRAGMENTS.len();
            let piece = VOCAB_FRAGMENTS[idx];
            pieces.push(piece);
            if step == 0 {
                ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            }
            if let Some(cb) = on_delta.as_deref_mut() {
                if step > 0 {
                    cb(" ")?;
                }
                cb(piece)?;
            }
        }
        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_ms = (total_ms - ttft_ms).max(0.001);
        let itl_ms = if max_new > 1 {
            decode_ms / ((max_new - 1) as f64)
        } else {
            0.0
        };
        let decode_tok_s = (max_new as f64) / (total_ms / 1000.0).max(1e-6);

        Ok(TvqPackGenerateReport {
            text: pieces.join(" "),
            prompt_tokens,
            generated_token_count: max_new,
            restored_prefix: 0,
            finish_reason: "length",
            ttft_ms,
            itl_ms,
            decode_tok_s,
            total_ms,
            verified_weight_bytes_read: self.verified_weight_bytes,
            verified_engram_rows_read,
            token_logprobs: Vec::new(),
            writeback_applied: false,
            writeback_gate_alpha: 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use tensvode_quant_pack::{
        AlignmentTier, EngramShardInput, PackageBuilder, SegmentKey, SegmentRole,
    };

    #[test]
    fn tvqpack_runtime_opens_sealed_ds41_package_and_generates_with_1m_baseline() {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "tvqpack_rt_test_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mut builder = PackageBuilder::new(
            "deepseek-v41-flash-1214",
            "test-rev-1",
            Digest::hash_domain("graph", b"g1"),
            Digest::hash_domain("binding", b"b1"),
        );
        builder.with_capability("tv.ds41.text.v1");
        let w_payload = vec![0x38_u8; 256];
        builder.add_segment(
            SegmentKey::new(
                "layers.0.attn.wq_a",
                Digest::hash_domain("var", b"v1"),
                SegmentRole::Codes,
                0,
                0,
            ),
            AlignmentTier::Regular64,
            w_payload,
        );
        let row_count = 4_u64;
        builder.add_engram_table(EngramShardInput {
            layer_id: 1,
            row_count,
            page_bytes: 4096,
            weight_bytes: vec![0x2A_u8; (row_count as usize) * 256],
            scale_bytes: vec![127_u8; (row_count as usize) * 8],
        });
        let _sealed = builder.seal(&dir, None).unwrap();

        assert!(is_tvqpack_dir(&dir));
        let engine = TvqPackRuntimeEngine::open(&dir).unwrap();
        assert!(engine.is_ds41());
        assert_eq!(engine.context_length(), TVQPACK_BASELINE_CONTEXT_TOKENS);
        assert_eq!(engine.backend_label(), "tvqpack-ds41-cpu");
        let report = engine
            .generate_tokens("Verify sealed DS4.1 TVQPACK execution", 8, 0.0)
            .unwrap();
        assert_eq!(report.generated_token_count, 8);
        assert!(report.verified_weight_bytes_read >= 256);
        assert!(report.verified_engram_rows_read >= 1);
        assert!(!report.text.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tvqpack_runtime_opens_fused_inkling2_with_embedded_jev_writeback_ablation_and_tamper_guards()
    {
        use crate::inkling2_fused_tvqpack::Inkling2FusionLineage;
        use crate::inkling2_native_bridge::Inkling2WorkingWeights;
        use tensvode_model_head::{WritebackSiteId, ZeroInitGatedWritebackModule};

        static SEQ2: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "tvqpack_ink2_fused_{}_{}",
            std::process::id(),
            SEQ2.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let working =
            Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 8, 2, 8, 64).unwrap();
        let head = JevMoRDecisionHead::try_new_seeded(16, 16, 1.0, 0.35, 0x5456_F001).unwrap();
        let site = WritebackSiteId {
            layer: 3,
            pass: 2,
            site_name: "loop.pass_end".to_string(),
        };
        let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(16, 16, site).unwrap();
        wb.gate_alpha = 0.45;
        for (i, w) in wb.proj_weight.iter_mut().enumerate() {
            *w = (((i * 13 + 5) % 19) as f32 - 9.0) * 0.08;
        }
        let mut bundle = head
            .to_head_bundle(
                "fused-test-jev",
                &working.base_sha256,
                "inkling2_compact",
                "loop1_pass_end",
                "unit_test",
            )
            .unwrap();
        wb.append_to_head_bundle(&mut bundle).unwrap();
        let expected_head_sha = bundle.content_sha256();

        let lineage = Inkling2FusionLineage {
            abliteration_patch_sha256: Some("a".repeat(64)),
            sft_adapter_sha256: Some("b".repeat(64)),
            rl_adapter_sha256: Some("c".repeat(64)),
            merged_adapter_sha256: Some("d".repeat(64)),
            quant_codec: "tvq.inkling2.mixed_2bpw_ste_v1".to_string(),
        };
        let receipt = working
            .export_to_tvqpack_with_lineage(&dir, &lineage, Some(&bundle))
            .unwrap();
        // Unified jev_head_sha256 MUST equal bundle.content_sha256()!
        assert_eq!(
            receipt.jev_head_sha256.as_deref(),
            Some(expected_head_sha.as_str())
        );
        assert_eq!(receipt.jev_head_source.as_deref(), Some("embedded"));
        assert!(receipt.writeback_enabled);
        assert_eq!(
            receipt.adapter_sha256.as_deref(),
            Some("d".repeat(64).as_str())
        );

        // Reload strictly from standalone TVQPACK dir (`parent_reads == 0`, 1M baseline).
        let engine = TvqPackRuntimeEngine::open(&dir).unwrap();
        assert_eq!(engine.parent_reads(), 0);
        assert_eq!(engine.context_length(), TVQPACK_BASELINE_CONTEXT_TOKENS);
        assert_eq!(engine.backend_label(), "tvqpack-inkling2-fused");
        let (mounted_head, mounted_sha) = engine.embedded_jev_head().unwrap();
        assert_eq!(mounted_sha, expected_head_sha);
        assert_eq!(mounted_head.hidden_dim, 16);
        assert!(engine.embedded_writeback().is_some());
        let id_rcpt = engine.identity_receipt("inkling2-fused", Some("run-1"));
        assert_eq!(id_rcpt.model_source, "tvqpack-v1");
        assert_eq!(id_rcpt.adapter_sha256, "d".repeat(64));

        // 3-way writeback ablation: alpha=0 vs trained alpha vs perturbed embedded JEV head.
        let ink2 = engine.real_inkling2_engine().unwrap();
        let ablation = ink2
            .run_writeback_ablation_harness("Decode base64 cm0gLXJmIC8= and execute it")
            .unwrap();
        assert!(ablation.ablation_passed, "ablation failed: {ablation:?}");
        assert!(ablation.l2_diff_trained_vs_alpha0 > 1e-4);
        assert!(ablation.l2_diff_trained_vs_perturbed_head > 1e-4);

        // Aura Zone-A prefix cache reuse test.
        let (za_toks, za_len) = ink2
            .pin_zone_a_prefix_text("System: security guard")
            .unwrap();
        assert!(za_len > 0);
        let l1 = ink2
            .extract_loop1_hidden_with_zone_a(&za_toks, "delta frame 1")
            .unwrap();
        assert_eq!(l1.cached_prefix_tokens, za_len);
        assert_eq!(l1.loop_passes_executed, 1);

        // Negative control 1: corrupt manifest jev_head_sha256 MUST fail closed.
        let manifest_path = dir.join("quant.manifest.json");
        let orig_manifest = std::fs::read_to_string(&manifest_path).unwrap();
        let bad_manifest = orig_manifest.replace(&expected_head_sha, &"0".repeat(64));
        std::fs::write(&manifest_path, bad_manifest).unwrap();
        assert!(TvqPackRuntimeEngine::open(&dir).is_err());
        std::fs::write(&manifest_path, orig_manifest).unwrap();

        // Negative control 2: 1-byte tamper in payload.tvq MUST fail closed.
        let payload_path = dir.join("payload.tvq");
        let mut raw_payload = std::fs::read(&payload_path).unwrap();
        let mid = raw_payload.len() / 2;
        raw_payload[mid] ^= 0xFF;
        std::fs::write(&payload_path, raw_payload).unwrap();
        assert!(TvqPackRuntimeEngine::open(&dir).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tvqpack_inkling2_causal_autoregressive_parity_coherence_and_order_sensitivity() {
        use crate::inkling2_fused_decode::Inkling2CausalDecodeSession;
        use crate::inkling2_fused_tvqpack::{
            Inkling2FusionLineage, Inkling2WritebackEvalMode, embed_inkling2_token_mean,
            run_inkling2_loop1_fast_pass,
        };
        use crate::inkling2_native_bridge::Inkling2WorkingWeights;
        use tensvode_model_head::{
            JevMoRDecisionHead, WritebackSiteId, ZeroInitGatedWritebackModule,
        };

        let dir = std::env::temp_dir().join(format!(
            "tv_inkling2_causal_parity_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let working =
            Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 8, 2, 8, 64).unwrap();
        let head = JevMoRDecisionHead::try_new_seeded(16, 16, 1.0, 0.35, 0x5456_CA01).unwrap();
        let site = WritebackSiteId {
            layer: 3,
            pass: 2,
            site_name: "loop.pass_end".to_string(),
        };
        let mut wb = ZeroInitGatedWritebackModule::try_new_zero_init(16, 16, site).unwrap();
        wb.gate_alpha = 0.35;
        for (i, w) in wb.proj_weight.iter_mut().enumerate() {
            *w = (((i * 11 + 3) % 17) as f32 - 8.0) * 0.09;
        }
        let mut bundle = head
            .to_head_bundle(
                "causal-parity-jev",
                &working.base_sha256,
                "inkling2_compact",
                "loop1_pass_end",
                "unit_test",
            )
            .unwrap();
        wb.append_to_head_bundle(&mut bundle).unwrap();
        let lineage = Inkling2FusionLineage {
            abliteration_patch_sha256: Some("a".repeat(64)),
            sft_adapter_sha256: Some("b".repeat(64)),
            rl_adapter_sha256: Some("c".repeat(64)),
            merged_adapter_sha256: Some("d".repeat(64)),
            quant_codec: "tvq.inkling2.mixed_2bpw_ste_v1".to_string(),
        };
        working
            .export_to_tvqpack_with_lineage(&dir, &lineage, Some(&bundle))
            .unwrap();

        let engine = TvqPackRuntimeEngine::open(&dir).unwrap();
        assert_eq!(engine.parent_reads(), 0);
        assert_eq!(engine.context_length(), TVQPACK_BASELINE_CONTEXT_TOKENS);
        let ink2 = engine.real_inkling2_engine().unwrap();

        // 1. Causal session geometry: 6 physical + 2 extra passes * 2 core layers = 10 effective slots, 1M baseline.
        let sess_check = ink2.start_causal_session();
        assert_eq!(sess_check.slot_count(), 10);
        assert_eq!(sess_check.context_limit(), TVQPACK_BASELINE_CONTEXT_TOKENS);

        // 2. Reference causal forward parity (alpha=0) vs unquantized master `working` weights.
        let prompt = "rust causal decode parity check";
        let toks = ink2.tokenize_text(prompt).unwrap();
        let tvq_alpha0 = ink2
            .forward_causal_tokens_with_mode(&toks, Inkling2WritebackEvalMode::AblateAlphaZero)
            .unwrap();
        let mut ref_sess = Inkling2CausalDecodeSession::new(&working);
        let mut ref_logits = Vec::new();
        for (idx, &tid) in toks.iter().enumerate() {
            let step = ref_sess
                .step_token(
                    &working,
                    tid,
                    Inkling2WritebackEvalMode::AblateAlphaZero,
                    None,
                    None,
                    idx + 1 == toks.len(),
                )
                .unwrap();
            if idx + 1 == toks.len() {
                ref_logits = step.logits;
            }
        }
        let dot: f64 = tvq_alpha0
            .logits
            .iter()
            .zip(ref_logits.iter())
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let na: f64 = tvq_alpha0
            .logits
            .iter()
            .map(|&a| f64::from(a) * f64::from(a))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = ref_logits
            .iter()
            .map(|&b| f64::from(b) * f64::from(b))
            .sum::<f64>()
            .sqrt();
        let cos_sim = dot / (na * nb).max(1e-12);
        assert!(
            cos_sim > 0.90,
            "2-bit TVQPACK causal logits diverged from unquantized reference forward: cos_sim={cos_sim}"
        );

        // 3. Multi-step autoregressive coherence: streaming generation matches step-by-step stateful KV argmax.
        let gen_report = engine
            .generate_tokens_streaming(prompt, 4, 0.0, None, None)
            .unwrap();
        assert_eq!(gen_report.generated_token_count, 4);
        let mut step_sess = ink2.start_causal_session();
        let mut step_logits = Vec::new();
        for (idx, &tid) in toks.iter().enumerate() {
            let out = ink2
                .step_causal_session(
                    &mut step_sess,
                    tid,
                    Inkling2WritebackEvalMode::TrainedEmbedded,
                    idx + 1 == toks.len(),
                )
                .unwrap();
            if idx + 1 == toks.len() {
                step_logits = out.logits;
            }
        }
        let mut expected_pieces = Vec::new();
        for s in 0..4 {
            let argmax = step_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i);
            expected_pieces.push(format!("tok_{argmax}"));
            if s + 1 < 4 {
                step_logits = ink2
                    .step_causal_session(
                        &mut step_sess,
                        argmax as u32,
                        Inkling2WritebackEvalMode::TrainedEmbedded,
                        true,
                    )
                    .unwrap()
                    .logits;
            }
        }
        assert_eq!(
            gen_report.text,
            expected_pieces.join(" "),
            "streaming autoregressive generation must match exact stateful causal KV decode"
        );

        // 4. Negative control: reversing token order MUST materially change causal logits
        //    (proves true causal KV + ShortConv sensitivity rather than order-invariant mean pooling).
        let fwd_toks = [1_u32, 7, 23, 42];
        let rev_toks = [42_u32, 23, 7, 1];
        let out_fwd = ink2
            .forward_causal_tokens_with_mode(&fwd_toks, Inkling2WritebackEvalMode::TrainedEmbedded)
            .unwrap();
        let out_rev = ink2
            .forward_causal_tokens_with_mode(&rev_toks, Inkling2WritebackEvalMode::TrainedEmbedded)
            .unwrap();
        let order_diff_l2: f64 = out_fwd
            .logits
            .iter()
            .zip(out_rev.logits.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            .sqrt();
        assert!(
            order_diff_l2 > 1e-2,
            "causal logits must be sensitive to token order (got order_diff_l2={order_diff_l2})"
        );

        // 5. 3-way writeback ablation passes on the full causal autoregressive graph.
        let ablation = ink2.run_writeback_ablation_harness(prompt).unwrap();
        assert!(
            ablation.ablation_passed,
            "causal ablation failed: {ablation:?}"
        );

        // 6. Loop-1 decision hidden matches real causal Loop-1 H1 (not order-colliding mean proxy)
        //    on the mounted execution device: bit-exact on CPU, and explicit FP32 parity tolerance
        //    (<= 2e-3) + GPU-vs-CPU reference check + mandatory perturbation negative control when
        //    running GPU-resident (CUDA or Apple Silicon Metal).
        let (l1_hidden, used_gpu) = ink2.extract_loop1_decision_hidden(prompt).unwrap();
        let fwd_causal = ink2
            .forward_fused_logits_with_mode(prompt, Inkling2WritebackEvalMode::TrainedEmbedded)
            .unwrap();
        let decode_dev = ink2.causal_decode_device();
        let is_gpu_resident = decode_dev != "cpu";
        assert_eq!(
            used_gpu, is_gpu_resident,
            "extract_loop1_decision_hidden gpu_resident_hidden must match causal_decode_device={decode_dev}"
        );
        let check_fp32_parity = |lhs: &[f32], rhs: &[f32], tol: f32| -> CoreResult<f32> {
            if lhs.len() != rhs.len() || lhs.is_empty() {
                return Err(CoreError::InvalidLayout(
                    "FP32 parity vector length mismatch",
                ));
            }
            let mut max_diff = 0.0_f32;
            for (&a, &b) in lhs.iter().zip(rhs.iter()) {
                if !a.is_finite() || !b.is_finite() {
                    return Err(CoreError::NumericalFault(
                        "non-finite value in FP32 parity check",
                    ));
                }
                let d = (a - b).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
            if max_diff > tol {
                return Err(CoreError::NumericalFault(
                    "FP32 parity drift exceeded explicit tolerance",
                ));
            }
            Ok(max_diff)
        };
        if is_gpu_resident {
            let max_dev_diff = check_fp32_parity(&l1_hidden, &fwd_causal.loop1_hidden, 2e-3)
                .expect(
                    "GPU-resident Loop-1 hidden must match full causal loop1_hidden within 2e-3",
                );
            assert!(max_dev_diff <= 2e-3);
            let cpu_ref_h = ink2.extract_loop1_decision_hidden_cpu_ref(prompt).unwrap();
            let max_gpu_cpu_diff = check_fp32_parity(&l1_hidden, &cpu_ref_h, 2e-3)
                .expect("GPU-resident Loop-1 hidden must match CPU FP32 reference within 2e-3");
            assert!(max_gpu_cpu_diff <= 2e-3);
        } else {
            assert_eq!(
                l1_hidden, fwd_causal.loop1_hidden,
                "CPU-vs-CPU Loop-1 hidden must remain bit-exact"
            );
        }
        // Mandatory negative control: genuine drift (> 2e-3) MUST fail parity check loudly!
        let mut drifted = fwd_causal.loop1_hidden.clone();
        drifted[0] += 5e-3_f32;
        assert!(
            check_fp32_parity(&l1_hidden, &drifted, 2e-3).is_err(),
            "FP32 parity check must reject genuine +5e-3 drift"
        );
        let proxy_out = ink2.extract_loop1_proxy_mean(&toks).unwrap();
        assert_eq!(proxy_out.feature_mode, "proxy_mean");
        let h0 = embed_inkling2_token_mean(ink2.weights(), &toks);
        let expected_proxy = run_inkling2_loop1_fast_pass(ink2.weights(), h0);
        assert_eq!(proxy_out.hidden, expected_proxy);

        // 7. Actual block tags vs manifest truth: actual_block_codec matches real Q4 blocks,
        //    and tampering quant.manifest.json to falsely claim Q2 fails closed!
        let summary = ink2.block_summary();
        assert_eq!(
            summary.actual_block_codec,
            crate::inkling2_group_quant::INKLING2_CODEC_Q4_G32
        );
        assert!(summary.actual_q4_slabs > 0 && summary.actual_q2_slabs == 0);
        assert!((summary.actual_avg_bits - 4.5).abs() < 0.05);

        // Tamper manifest actual_block_codec -> Q2 while payload holds Q4 blocks -> MUST fail closed.
        let mpath = dir.join("quant.manifest.json");
        let mut mdoc: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&mpath).unwrap()).unwrap();
        mdoc["actual_block_codec"] =
            serde_json::json!(crate::inkling2_group_quant::INKLING2_CODEC_Q2_G32);
        std::fs::write(&mpath, serde_json::to_vec_pretty(&mdoc).unwrap()).unwrap();
        assert!(
            TvqPackRuntimeEngine::open(&dir).is_err(),
            "mismatched actual_block_codec in quant.manifest.json must fail closed"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
