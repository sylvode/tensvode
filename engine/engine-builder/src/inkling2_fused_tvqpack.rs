//! Self-contained single-backbone `Inkling-2 + JevMoRDecisionHead + ZeroInitGatedWriteback`
//! standalone `TVQPACK` v5 runtime (`parent_reads == 0`), explicit hardware execution contract
//! (`cpu`, `cuda`, `metal`, `rocm` across `resident` / `streamed` / `hybrid`), 8-axis epoch-bound
//! Zone-A & L1/SSD prefix KV caching, atomic cancellation rollback, and 3-way writeback ablation.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tensvode_backend_core::{
    BackendKind, BackendSelectionPolicy, DeviceExecutionMode, RequestedExecutionConfig,
    StageDeviceProvenance,
};
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::IsolationDomainId;
use tensvode_engine_core::realtime::CancellationToken;
use tensvode_loader_tokenizer::HfJsonTokenizer;
use tensvode_model_head::{JevMoRDecisionHead, WritebackSiteId, ZeroInitGatedWritebackModule};
use tensvode_model_ir::sha256_hex;

pub use crate::inkling2_decisions_logprobs::{
    DEFAULT_DECISION_WINDOW_STRIDE, DEFAULT_DECISION_WINDOW_TOKENS, Inkling2Loop1WindowBatch,
    Inkling2Loop1WindowProbe, Inkling2WritebackAblationReport, TvqPackGenerateOptions,
    TvqPackTokenLogprob, TvqPackTopLogprobEntry, build_sliding_window_spans,
    compute_exact_vocab_token_logprob, finalize_and_verify_window_batch,
    select_window_frontier_offsets,
};
pub use crate::inkling2_fused_decode::{
    Inkling2CausalComputeAccel, Inkling2CausalDecodeSession, Inkling2CausalStepOutput,
};
pub use crate::inkling2_fused_math::{
    Utf8StreamByteBuffer, embed_inkling2_token_mean, run_inkling2_loop1_fast_pass,
    tokenize_inkling2_text,
};
pub use crate::inkling2_fused_rocm::{
    RocmRuntimeTelemetry, resolve_requested_execution_from_env, rocm_causal_device_label,
    rocm_device_layout_tag,
};
use crate::inkling2_group_quant::Inkling2ExpertQuantFormat;
use crate::inkling2_native_bridge::{
    INKLING2_CONTEXT_BASELINE_1M, Inkling2TopologySpec, Inkling2WorkingWeights,
};
pub use crate::inkling2_rocm_kv::{
    FusedCacheEpochKey, Inkling2ContextExecutionProof, capture_session_checkpoint,
    context_execution_proof, rollback_session_checkpoint,
};
pub use crate::inkling2_ssd_kv::Inkling2PrefixCacheStats;
use crate::inkling2_ssd_kv::{Inkling2L1PrefixCache, Inkling2SsdKvCache};
pub(crate) use crate::inkling2_v5_verify::build_inkling2_manifest_json;
use crate::inkling2_v5_verify::{
    DEFAULT_MAX_V5_HOST_DECODE_BUDGET_BYTES, open_verify_and_decode_payload_single_fd,
};
pub use crate::inkling2_v5_verify::{
    Inkling2PayloadBlockSummary, Inkling2V5PackageAudit, encode_inkling2_fused_payload,
    inspect_and_verify_tvqpack_v5_package, is_inkling2_fused_tvqpack_dir,
    verify_manifest_against_physical_summary,
};
use crate::qwen4_ssd_kv_bridge::SsdKvBridgeStats;
use crate::tvqpack_runtime::TVQPACK_BASELINE_CONTEXT_TOKENS;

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

/// Verified in-memory fused `Inkling-2 + JevMoRDecisionHead + ZeroInitGatedWriteback` runtime
/// opened strictly from a standalone `TVQPACK` directory (`parent_reads == 0`).
pub struct Inkling2FusedRuntime {
    package_dir: PathBuf,
    pub(crate) weights: Arc<Inkling2WorkingWeights>,
    pub(crate) tokenizer: Option<HfJsonTokenizer>,
    tokenizer_sha256: String,
    requested_execution: RequestedExecutionConfig,
    actual_backend: BackendKind,
    actual_device_ordinal: u16,
    actual_execution_mode: DeviceExecutionMode,
    device_layout_tag: String,
    #[cfg(feature = "rocm")]
    pub(crate) rocm_causal: Option<Mutex<crate::inkling2_fused_rocm::RocmMountedCausalEngine>>,
    #[cfg(feature = "cuda")]
    cuda_loop1: Option<Mutex<tensvode_cuda_core::CudaInkling2Loop1Resident>>,
    #[cfg(feature = "cuda")]
    pub(crate) cuda_causal: Option<Mutex<tensvode_cuda_core::CudaInkling2CausalResident>>,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) metal_causal:
        Option<Mutex<crate::inkling2_fused_metal::MetalInkling2CausalResident>>,
    pub(crate) embedded_head: Option<JevMoRDecisionHead>,
    embedded_head_sha256: Option<String>,
    pub(crate) embedded_writeback: Option<ZeroInitGatedWritebackModule>,
    lineage: Inkling2FusionLineage,
    manifest_sha256: String,
    payload_sha256: String,
    pub(crate) verified_payload_bytes: usize,
    block_summary: Inkling2PayloadBlockSummary,
    parent_reads: AtomicUsize,
    max_executed_context_tokens: AtomicUsize,
    zone_a_cache: Mutex<HashMap<(FusedCacheEpochKey, Vec<u32>), Inkling2CausalDecodeSession>>,
    pub(crate) prefix_cache: Mutex<Inkling2L1PrefixCache>,
    cache_generation: AtomicUsize,
    pub(crate) ssd_kv: Option<Inkling2SsdKvCache>,
}

impl Inkling2FusedRuntime {
    /// Opens and cryptographically verifies a standalone `tv-tvqpack-inkling2/v1` directory
    /// honoring `TV_BACKEND` / `TV_DEVICE_ORDINAL` / `TV_EXECUTION_MODE` when set.
    pub fn open_tvqpack_dir(dir: &Path) -> CoreResult<Self> {
        let exec_cfg = resolve_requested_execution_from_env()?;
        Self::open_tvqpack_dir_with_execution(dir, exec_cfg)
    }

    /// Opens and cryptographically verifies a standalone `tv-tvqpack-inkling2/v1` directory
    /// under an explicit [`RequestedExecutionConfig`] (`D01`, `D08`, `D10`–`D13`).
    ///
    /// - Single-FD TOCTOU-free `payload.tvq` verification + bounded v5 decode (`remaining_bytes == 0` at EOF).
    /// - Strict `quant.manifest.json` vs physical v5 slab cross-check (`F10` Package B conflict rejected!).
    /// - Explicit `--backend <rocm|cuda|metal|cpu>` fails closed if unavailable or over memory budget
    ///   with ZERO silent fallback to host CPU.
    pub fn open_tvqpack_dir_with_execution(
        dir: &Path,
        exec_cfg: RequestedExecutionConfig,
    ) -> CoreResult<Self> {
        #[cfg(not(feature = "rocm"))]
        crate::inkling2_fused_rocm::reject_explicit_rocm_without_feature(exec_cfg)?;

        match exec_cfg.backend {
            BackendSelectionPolicy::Auto
            | BackendSelectionPolicy::Explicit(BackendKind::Cpu)
            | BackendSelectionPolicy::Explicit(BackendKind::Rocm)
            | BackendSelectionPolicy::Explicit(BackendKind::Cuda)
            | BackendSelectionPolicy::Explicit(BackendKind::Metal) => {}
            BackendSelectionPolicy::Explicit(_) => {
                return Err(CoreError::Unsupported(
                    "explicit --backend does not support fused Inkling-2 TVQPACK v5 execution (silent fallback forbidden)",
                ));
            }
        }
        if exec_cfg.backend == BackendSelectionPolicy::Explicit(BackendKind::Cpu)
            && exec_cfg.execution_mode_explicit
            && exec_cfg.execution_mode != DeviceExecutionMode::Resident
        {
            return Err(CoreError::Unsupported(
                "explicit --backend cpu supports only `resident` host execution mode",
            ));
        }
        #[cfg(not(feature = "cuda"))]
        if exec_cfg.backend == BackendSelectionPolicy::Explicit(BackendKind::Cuda) {
            return Err(CoreError::Unsupported(
                "explicit --backend cuda requested, but `cuda` feature is not compiled",
            ));
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        if exec_cfg.backend == BackendSelectionPolicy::Explicit(BackendKind::Metal) {
            return Err(CoreError::Unsupported(
                "explicit --backend metal requested, but `metal` macOS feature is not compiled",
            ));
        }

        let manifest_bytes = std::fs::read(dir.join("quant.manifest.json")).map_err(|e| {
            CoreError::IoError(format!(
                "failed reading {}/quant.manifest.json: {e}",
                dir.display()
            ))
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
        let ctx_tokens = manifest["context_baseline_tokens"].as_u64().unwrap_or(0);
        if ctx_tokens < INKLING2_CONTEXT_BASELINE_1M {
            return Err(CoreError::ArtifactVerify(
                "Inkling2 TVQPACK context_baseline_tokens below mandatory 1M baseline",
            ));
        }
        let base_sha = manifest["base_sha256"].as_str().unwrap_or("");

        #[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(unused_mut))]
        let (mut weights, maybe_bundle, actual_payload_sha, verified_payload_bytes, _, _, _) =
            open_verify_and_decode_payload_single_fd(
                dir,
                &manifest,
                expected_payload_sha,
                expected_merkle_root,
                base_sha,
                DEFAULT_MAX_V5_HOST_DECODE_BUDGET_BYTES,
            )?;

        let manifest_jev_sha = manifest["jev_head_sha256"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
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
                .unwrap_or_else(|| block_summary.actual_block_codec.clone()),
        };

        let (tokenizer, tokenizer_sha256) = {
            let tok_path = dir.join("tokenizer.json");
            let expected_tok_sha = opt_str("tokenizer_sha256");
            if tok_path.is_file() {
                let tok_bytes = std::fs::read(&tok_path).map_err(|e| {
                    CoreError::IoError(format!("failed reading {}: {e}", tok_path.display()))
                })?;
                let actual_tok_sha = sha256_hex(&tok_bytes);
                if let Some(ref exp_sha) = expected_tok_sha
                    && !exp_sha.eq_ignore_ascii_case(&actual_tok_sha)
                {
                    return Err(CoreError::ArtifactVerify(
                        "Inkling2 TVQPACK tokenizer_sha256 mismatch vs quant.manifest.json",
                    ));
                }
                (
                    Some(HfJsonTokenizer::from_tokenizer_json_bytes(&tok_bytes)?),
                    actual_tok_sha,
                )
            } else if expected_tok_sha.is_some() {
                return Err(CoreError::ArtifactVerify(
                    "quant.manifest.json declares tokenizer_sha256 but tokenizer.json is missing",
                ));
            } else {
                (None, "fnv1a_fixture_tokenizer".to_string())
            }
        };

        let baseline_ctx =
            (weights.spec.context_baseline_tokens as usize).max(TVQPACK_BASELINE_CONTEXT_TOKENS);
        let active_ctx_limit = std::env::var("TV_MAX_SEQ_LEN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v >= 64)
            .map_or(baseline_ctx, |v| v.min(baseline_ctx));
        let _ = active_ctx_limit;

        let allow_cuda = matches!(
            exec_cfg.backend,
            BackendSelectionPolicy::Auto | BackendSelectionPolicy::Explicit(BackendKind::Cuda)
        );
        let allow_metal = matches!(
            exec_cfg.backend,
            BackendSelectionPolicy::Auto | BackendSelectionPolicy::Explicit(BackendKind::Metal)
        );
        let _ = (allow_cuda, allow_metal);

        #[cfg(feature = "rocm")]
        let rocm_causal = crate::inkling2_fused_rocm::RocmMountedCausalEngine::try_build(
            &weights,
            exec_cfg,
            verified_payload_bytes as u64,
            active_ctx_limit,
        )?
        .map(Mutex::new);
        #[cfg(feature = "rocm")]
        if exec_cfg.backend == BackendSelectionPolicy::Explicit(BackendKind::Rocm)
            && rocm_causal.is_none()
        {
            return Err(CoreError::Unsupported(
                "explicit --backend rocm requested, but no verified AMD ROCm device was mounted",
            ));
        }

        #[cfg(feature = "cuda")]
        let cuda_loop1 = if allow_cuda {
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
        } else {
            None
        };

        #[cfg(all(feature = "metal", target_os = "macos"))]
        let metal_causal = if allow_metal {
            crate::inkling2_fused_metal::MetalInkling2CausalResident::try_build_in_place(
                &mut weights,
            )?
            .map(Mutex::new)
        } else {
            None
        };
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if exec_cfg.backend == BackendSelectionPolicy::Explicit(BackendKind::Metal)
            && metal_causal.is_none()
        {
            return Err(CoreError::Unsupported(
                "explicit --backend metal requested, but no live Apple Metal device was mounted",
            ));
        }

        let weights = Arc::new(weights);

        #[cfg(feature = "cuda")]
        let cuda_causal = if allow_cuda {
            crate::inkling2_fused_cuda::try_build_cuda_causal_resident(&weights)?.map(Mutex::new)
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        if exec_cfg.backend == BackendSelectionPolicy::Explicit(BackendKind::Cuda)
            && cuda_causal.is_none()
        {
            return Err(CoreError::Unsupported(
                "explicit --backend cuda requested, but no live NVIDIA CUDA device was mounted",
            ));
        }

        // Determine truthful actual backend, ordinal, execution mode, and KV layout tag.
        #[allow(unused_mut)]
        let mut actual_backend = BackendKind::Cpu;
        #[allow(unused_mut)]
        let mut actual_device_ordinal = 0_u16;
        #[allow(unused_mut)]
        let mut actual_execution_mode = DeviceExecutionMode::Resident;
        #[allow(unused_mut)]
        let mut device_layout_tag = "cpu:fp32_flat_slots48".to_string();

        #[cfg(all(feature = "metal", target_os = "macos"))]
        if metal_causal.is_some() {
            actual_backend = BackendKind::Metal;
            actual_device_ordinal = 0;
            actual_execution_mode = DeviceExecutionMode::Resident;
            device_layout_tag = "metal:uma_batched_tile128_slots48".to_string();
        }
        #[cfg(feature = "cuda")]
        if cuda_causal.is_some() {
            actual_backend = BackendKind::Cuda;
            actual_device_ordinal = exec_cfg.device_ordinal;
            actual_execution_mode = DeviceExecutionMode::Resident;
            device_layout_tag = format!("cuda:ord{}:resident_bf16_g32", exec_cfg.device_ordinal);
        }
        #[cfg(feature = "rocm")]
        if let Some(ref rocm_mtx) = rocm_causal
            && let Ok(rocm) = rocm_mtx.lock()
        {
            actual_backend = BackendKind::Rocm;
            actual_device_ordinal = rocm.device_ordinal();
            actual_execution_mode = rocm.mode();
            device_layout_tag = rocm.layout_tag().to_string();
        }

        if exec_cfg.execution_mode_explicit && actual_execution_mode != exec_cfg.execution_mode {
            return Err(CoreError::Unsupported(
                "mounted backend cannot honor explicit --execution mode contract",
            ));
        }

        let manifest_sha256 = sha256_hex(&manifest_bytes);
        let ssd_fp = format!("inkling2_tvqpack:{actual_payload_sha}:{manifest_sha256}");
        let ssd_kv = Inkling2SsdKvCache::open_from_env(&ssd_fp);

        Ok(Self {
            package_dir: dir.to_path_buf(),
            weights,
            tokenizer,
            tokenizer_sha256,
            requested_execution: exec_cfg,
            actual_backend,
            actual_device_ordinal,
            actual_execution_mode,
            device_layout_tag,
            #[cfg(feature = "rocm")]
            rocm_causal,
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
            max_executed_context_tokens: AtomicUsize::new(0),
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
    pub fn tokenizer_sha256(&self) -> &str {
        &self.tokenizer_sha256
    }

    #[must_use]
    pub fn verified_payload_bytes(&self) -> usize {
        self.verified_payload_bytes
    }

    #[must_use]
    pub fn block_summary(&self) -> &Inkling2PayloadBlockSummary {
        &self.block_summary
    }

    #[must_use]
    pub const fn requested_execution(&self) -> RequestedExecutionConfig {
        self.requested_execution
    }

    #[must_use]
    pub const fn actual_backend_kind(&self) -> BackendKind {
        self.actual_backend
    }

    #[must_use]
    pub const fn actual_device_ordinal(&self) -> u16 {
        self.actual_device_ordinal
    }

    #[must_use]
    pub const fn actual_execution_mode(&self) -> DeviceExecutionMode {
        self.actual_execution_mode
    }

    #[must_use]
    pub fn device_layout_tag(&self) -> &str {
        &self.device_layout_tag
    }

    /// Returns live ROCm hardware telemetry when an AMD ROCm engine is mounted.
    #[must_use]
    pub fn rocm_telemetry(&self) -> Option<RocmRuntimeTelemetry> {
        #[cfg(feature = "rocm")]
        if let Some(ref rocm_mtx) = self.rocm_causal
            && let Ok(rocm) = rocm_mtx.lock()
        {
            return Some(rocm.telemetry());
        }
        None
    }

    pub(crate) fn record_executed_context_tokens(&self, total_pos: usize) {
        let _ = self
            .max_executed_context_tokens
            .fetch_max(total_pos, Ordering::AcqRel);
    }

    /// Returns an honest [`Inkling2ContextExecutionProof`] separating `1,048,576`-token capability
    /// from the maximum context sequence actually executed on this runtime (`D13`).
    #[must_use]
    pub fn context_execution_proof(&self) -> Inkling2ContextExecutionProof {
        context_execution_proof(
            self.weights.spec.context_baseline_tokens,
            self.max_executed_context_tokens.load(Ordering::Acquire),
        )
    }

    /// Returns truthful per-stage device placement provenance (`D01` / `D11` / `D12`).
    #[must_use]
    pub fn stage_device_provenance(&self) -> Vec<StageDeviceProvenance> {
        let stage_backend = self.actual_backend;
        let kv_backend = if self.actual_execution_mode == DeviceExecutionMode::Hybrid {
            BackendKind::Cpu
        } else {
            stage_backend
        };
        vec![
            StageDeviceProvenance {
                stage_name: "backbone",
                actual_backend: stage_backend,
                device_ordinal: self.actual_device_ordinal,
                execution_mode: self.actual_execution_mode,
            },
            StageDeviceProvenance {
                stage_name: "kv_cache",
                actual_backend: kv_backend,
                device_ordinal: self.actual_device_ordinal,
                execution_mode: self.actual_execution_mode,
            },
            StageDeviceProvenance {
                stage_name: "moe_experts",
                actual_backend: stage_backend,
                device_ordinal: self.actual_device_ordinal,
                execution_mode: self.actual_execution_mode,
            },
            StageDeviceProvenance {
                stage_name: "lm_head",
                actual_backend: stage_backend,
                device_ordinal: self.actual_device_ordinal,
                execution_mode: self.actual_execution_mode,
            },
            StageDeviceProvenance {
                stage_name: "decision_head",
                actual_backend: BackendKind::Cpu,
                device_ordinal: 0,
                execution_mode: DeviceExecutionMode::Hybrid,
            },
        ]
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

    /// Explicit non-silent causal decode execution device (`"rocm-resident"`, `"rocm-streamed"`,
    /// `"rocm-hybrid"`, `"cuda-resident"`, `"metal-resident"`, or `"cpu"`).
    #[must_use]
    pub fn causal_decode_device(&self) -> &'static str {
        #[cfg(feature = "rocm")]
        if let Some(ref rocm_mtx) = self.rocm_causal
            && let Ok(rocm) = rocm_mtx.lock()
        {
            return rocm.device_label();
        }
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

    #[must_use]
    pub fn prefix_cache_stats(&self) -> Inkling2PrefixCacheStats {
        self.prefix_cache
            .lock()
            .map_or_else(|_| Inkling2PrefixCacheStats::default(), |c| c.stats())
    }

    pub fn clear_prefix_cache(&self) {
        if let Ok(mut c) = self.prefix_cache.lock() {
            c.clear();
        }
    }

    pub fn tokenize_text(&self, text: &str) -> CoreResult<Vec<u32>> {
        let vocab = self.weights.spec.vocab_size.max(1);
        let max_tok = (self.weights.embed_tokens.len() / self.weights.spec.hidden_size.max(1))
            .saturating_sub(1);
        tokenize_inkling2_text(self.tokenizer.as_ref(), vocab, max_tok, text)
    }

    #[must_use]
    pub fn backend_capabilities(&self) -> Inkling2BackendCapabilities {
        let dev = self.causal_decode_device();
        let is_strict_resident_gpu =
            matches!(dev, "rocm-resident" | "cuda-resident" | "metal-resident");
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
        let metal_res = dev == "metal-resident";
        let rocm_res = dev == "rocm-resident";
        let backend_kind = match dev {
            "rocm-resident" => "rocm-resident-tvqpack",
            "rocm-streamed" => "rocm-streamed-tvqpack",
            "rocm-hybrid" => "rocm-hybrid-tvqpack",
            "cuda-resident" => "cuda-resident-tvqpack",
            "metal-resident" => "metal-resident-tvqpack",
            _ => "cpu-tvqpack",
        };
        Inkling2BackendCapabilities {
            backend_kind: backend_kind.to_string(),
            causal_loop1_h1: true,
            resident_gpu_loop1: is_strict_resident_gpu || cuda_l1,
            resident_gpu_causal_decode: is_strict_resident_gpu,
            variable_depth: false,
            dspark_speculative: false,
            kv_ssd_paging: self.ssd_kv.is_some(),
            writeback_single_step: self.embedded_writeback.is_some(),
            writeback_batch_prefill: self.embedded_writeback.is_some() && (metal_res || rocm_res),
            writeback_spec_verify: false,
        }
    }

    fn current_cache_epoch(&self, depth: usize) -> FusedCacheEpochKey {
        self.current_cache_epoch_for_domain_and_mode(
            depth,
            IsolationDomainId::authorized_public(),
            Inkling2WritebackEvalMode::TrainedEmbedded,
        )
    }

    pub(crate) fn current_cache_epoch_for_domain_and_mode(
        &self,
        depth: usize,
        domain: IsolationDomainId,
        mode: Inkling2WritebackEvalMode,
    ) -> FusedCacheEpochKey {
        FusedCacheEpochKey {
            payload_sha256: self.payload_sha256.clone(),
            tokenizer_sha256: self.tokenizer_sha256.clone(),
            head_sha256: self
                .embedded_head_sha256
                .clone()
                .unwrap_or_else(|| "none".to_string()),
            adapter_sha256: self
                .lineage
                .merged_adapter_sha256
                .clone()
                .unwrap_or_else(|| "none".to_string()),
            quant_codec: self.block_summary.actual_block_codec.clone(),
            device_layout_tag: self.device_layout_tag.clone(),
            tenant_domain: domain.raw(),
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

    /// Steps a batch of causal Loop-1 tokens through the mounted accelerator fail-closed,
    /// returning `(last_hidden, used_strict_resident_gpu)`.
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
        let ckpt = capture_session_checkpoint(sess, seq.len());
        let res: CoreResult<(Vec<f32>, bool)> = (|| {
            #[cfg(feature = "rocm")]
            if let Some(ref rocm_mtx) = self.rocm_causal {
                let mut rocm = rocm_mtx
                    .lock()
                    .map_err(|_| CoreError::Config("ROCm causal Loop-1 mutex poisoned"))?;
                let is_res = rocm.mode() == DeviceExecutionMode::Resident;
                let h = rocm.step_loop1_batch(sess, &self.weights, seq)?;
                return Ok((h, is_res));
            }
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
        })();

        match res {
            Ok(pair) => {
                self.record_executed_context_tokens(sess.pos());
                Ok(pair)
            }
            Err(e) => {
                rollback_session_checkpoint(sess, ckpt);
                #[cfg(feature = "rocm")]
                if let Some(ref rocm_mtx) = self.rocm_causal
                    && let Ok(mut rocm) = rocm_mtx.lock()
                {
                    rocm.invalidate_on_rollback();
                }
                Err(e)
            }
        }
    }

    /// Pins Zone-A shared prefix in the 8-axis epoch-bound causal Loop-1 L1 KV state cache.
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
    /// state `H1` with 8-axis epoch-bound Zone-A causal KV snapshot reuse.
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

    /// Executes a contiguous slice of causal autoregressive tokens on `session` with atomic
    /// cancellation/error rollback (`D13` — mid-slice abort leaves `session` 100% untorn).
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
        let ckpt = capture_session_checkpoint(session, tokens.len());
        let res =
            self.prefill_causal_slice_inner(session, tokens, mode, compute_last_logits, cancel);
        match res {
            Ok(out) => {
                self.record_executed_context_tokens(session.pos());
                Ok(out)
            }
            Err(e) => {
                rollback_session_checkpoint(session, ckpt);
                #[cfg(feature = "rocm")]
                if let Some(ref rocm_mtx) = self.rocm_causal
                    && let Ok(mut rocm) = rocm_mtx.lock()
                {
                    rocm.invalidate_on_rollback();
                }
                Err(e)
            }
        }
    }

    fn prefill_causal_slice_inner(
        &self,
        session: &mut Inkling2CausalDecodeSession,
        tokens: &[u32],
        mode: Inkling2WritebackEvalMode,
        compute_last_logits: bool,
        cancel: Option<&CancellationToken>,
    ) -> CoreResult<Inkling2CausalStepOutput> {
        #[cfg(feature = "rocm")]
        if let Some(ref rocm_mtx) = self.rocm_causal {
            let mut rocm = rocm_mtx
                .lock()
                .map_err(|_| CoreError::Config("ROCm causal decode mutex poisoned"))?;
            return rocm.prefill_or_step_causal_slice(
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

    /// Executes legacy sequential per-token `Inkling2CausalComputeAccel` prefill (`0.6.5` baseline).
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
            let step = self.run_single_sequential_accel_step(&mut session, tok, mode, want)?;
            if want {
                last_out = Some(step);
            }
        }
        self.record_executed_context_tokens(session.pos());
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

    fn run_single_sequential_accel_step(
        &self,
        session: &mut Inkling2CausalDecodeSession,
        tok: u32,
        mode: Inkling2WritebackEvalMode,
        want_logits: bool,
    ) -> CoreResult<Inkling2CausalStepOutput> {
        #[cfg(feature = "rocm")]
        if let Some(ref rocm_mtx) = self.rocm_causal {
            let mut rocm = rocm_mtx
                .lock()
                .map_err(|_| CoreError::Config("ROCm causal decode mutex poisoned"))?;
            return session.step_token_with_accel(
                &self.weights,
                tok,
                mode,
                self.embedded_head.as_ref(),
                self.embedded_writeback.as_ref(),
                want_logits,
                Some(&mut *rocm as &mut dyn Inkling2CausalComputeAccel),
            );
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(ref gpu_mtx) = self.metal_causal {
            let mut gpu = gpu_mtx
                .lock()
                .map_err(|_| CoreError::Config("Metal causal decode mutex poisoned"))?;
            return session.step_token_with_accel(
                &self.weights,
                tok,
                mode,
                self.embedded_head.as_ref(),
                self.embedded_writeback.as_ref(),
                want_logits,
                Some(&mut *gpu as &mut dyn Inkling2CausalComputeAccel),
            );
        }
        session.step_token(
            &self.weights,
            tok,
            mode,
            self.embedded_head.as_ref(),
            self.embedded_writeback.as_ref(),
            want_logits,
        )
    }

    /// Runs full causal autoregressive prefill over `prompt`.
    pub fn forward_fused_logits_with_mode(
        &self,
        prompt: &str,
        mode: Inkling2WritebackEvalMode,
    ) -> CoreResult<Inkling2FusedForwardOutput> {
        let tokens = self.tokenize_text(prompt)?;
        self.forward_causal_tokens_with_mode(&tokens, mode)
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
    tensvode_model_head::encode_mor_t_observable_writeback_16d(head, hidden)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::tvqpack_runtime::TvqPackRuntimeEngine;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_pkg_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let p = std::env::temp_dir().join(format!(
            "tv_fused_rt_rocm_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        let weights =
            Inkling2WorkingWeights::build_compact_native(16, 6, 2, 4, 3, 4, 2, 8, 32).unwrap();
        let lineage = Inkling2FusionLineage::with_abliteration(None);
        weights
            .export_to_tvqpack(&p, lineage.abliteration_patch_sha256.as_deref(), None)
            .unwrap();
        p
    }

    #[test]
    fn explicit_backend_rocm_fails_closed_without_hardware_and_cpu_runtime_tracks_execution_proof()
    {
        let dir = tmp_pkg_dir("exec_contract");

        // 1. Explicit `--backend rocm` without live AMD hardware MUST fail closed (zero silent CPU fallback).
        let req_rocm =
            RequestedExecutionConfig::explicit(BackendKind::Rocm, 0, DeviceExecutionMode::Resident);
        assert!(Inkling2FusedRuntime::open_tvqpack_dir_with_execution(&dir, req_rocm).is_err());
        assert!(TvqPackRuntimeEngine::open_with_execution(&dir, req_rocm).is_err());

        // 2. Explicit `--backend cpu --execution streamed` MUST fail closed.
        let req_cpu_stream =
            RequestedExecutionConfig::explicit(BackendKind::Cpu, 0, DeviceExecutionMode::Streamed);
        assert!(
            Inkling2FusedRuntime::open_tvqpack_dir_with_execution(&dir, req_cpu_stream).is_err()
        );

        // 3. Explicit `--backend cpu --execution resident` opens cleanly, tracks 1M capability vs
        //    actual executed context tokens honestly, and rolls back torn sessions on cancellation.
        let req_cpu =
            RequestedExecutionConfig::explicit(BackendKind::Cpu, 0, DeviceExecutionMode::Resident);
        let rt = Inkling2FusedRuntime::open_tvqpack_dir_with_execution(&dir, req_cpu).unwrap();
        assert_eq!(rt.actual_backend_kind(), BackendKind::Cpu);
        assert_eq!(rt.causal_decode_device(), "cpu");
        assert_eq!(rt.parent_reads(), 0);

        let cold_proof = rt.context_execution_proof();
        assert!(cold_proof.capability_1m_declared);
        assert!(!cold_proof.execution_1m_verified);
        assert_eq!(cold_proof.max_executed_context_tokens, 0);
        assert_eq!(cold_proof.execution_1m_gate_status, "NOT_EXECUTED");

        let mut sess = rt.start_causal_session();
        let _ = rt
            .prefill_causal_slice(
                &mut sess,
                &[1, 2, 3, 4],
                Inkling2WritebackEvalMode::AblateAlphaZero,
                false,
                None,
            )
            .unwrap();
        assert_eq!(sess.pos(), 4);
        let after_4_proof = rt.context_execution_proof();
        assert_eq!(after_4_proof.max_executed_context_tokens, 4);
        assert!(!after_4_proof.execution_1m_verified);

        // Pre-cancelled slice MUST roll back / preserve `sess.pos() == 4` and exact logits.
        let clean_clone = sess.clone();
        let cancel = CancellationToken::new();
        cancel.cancel(1);
        let cancelled = rt.prefill_causal_slice(
            &mut sess,
            &[5, 6, 7],
            Inkling2WritebackEvalMode::AblateAlphaZero,
            true,
            Some(&cancel),
        );
        assert!(matches!(cancelled, Err(CoreError::Cancelled(_))));
        assert_eq!(sess.pos(), 4);

        let mut ref_sess = clean_clone;
        let out_after_cancel = rt
            .step_causal_session(
                &mut sess,
                9,
                Inkling2WritebackEvalMode::AblateAlphaZero,
                true,
            )
            .unwrap();
        let out_ref = rt
            .step_causal_session(
                &mut ref_sess,
                9,
                Inkling2WritebackEvalMode::AblateAlphaZero,
                true,
            )
            .unwrap();
        assert_eq!(out_after_cancel.logits, out_ref.logits);

        // Sliding-window decision probe provenance on CPU reports `windows_on_cpu == spans`,
        // `windows_on_accelerator == 0`, `used_resident_gpu == false`.
        let batch = rt
            .extract_loop1_decision_probes("alpha beta gamma delta epsilon zeta", 16, 16, true)
            .unwrap();
        assert_eq!(batch.windows_on_accelerator, 0);
        assert_eq!(batch.windows_on_cpu, batch.windows_evaluated);
        assert!(!batch.used_resident_gpu);
        assert_eq!(batch.decision_head_device, "cpu");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
