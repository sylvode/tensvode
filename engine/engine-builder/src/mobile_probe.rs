//! Header-only mobile model probe and honest backend/budget diagnostics (`Work Package F`).
//!
//! Reads only GGUF metadata and tensor headers without loading weight payloads or expanding
//! weights to FP32, computes fixed-resident vs streamed-expert byte estimates, and reports
//! requested backend, effective backend, fallback reason, and quantization formats.

use std::collections::BTreeSet;
use std::path::Path;

use tensvode_core_error::{CoreError, CoreResult};
use tensvode_loader_gguf::ShardedGgufReader;

use crate::qwen4_expert_pool::{
    ExecutionBackendKind, MobileMemoryBudgetInput, MobileMemoryBudgetPlan, ggml_type_name,
};
use crate::qwen4_gguf::Qwen4MemoryMode;

/// Classified model family used by mobile session adapters to choose the right engine path
/// (never routing Qwen4 or quantized mobile models into full-FP32 `HybridSecurityModel`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MobileModelFamily {
    Tier0Builtin,
    Qwen4Exp,
    Inkling2Loop,
    DenseGguf,
    HuggingFaceDir,
    Unknown,
}

impl MobileModelFamily {
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Tier0Builtin => 0,
            Self::Qwen4Exp => 1,
            Self::Inkling2Loop => 2,
            Self::DenseGguf => 3,
            Self::HuggingFaceDir => 4,
            Self::Unknown => 255,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tier0Builtin => "tier0-builtin",
            Self::Qwen4Exp => "qwen4exp",
            Self::Inkling2Loop => "inkling2-loop",
            Self::DenseGguf => "dense-gguf",
            Self::HuggingFaceDir => "hf-dir",
            Self::Unknown => "unknown",
        }
    }
}

/// Caller-requested device backend in mobile session configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestedMobileBackend {
    Auto = 0,
    Cpu = 1,
    Metal = 2,
    Vulkan = 3,
}

impl RequestedMobileBackend {
    #[must_use]
    pub const fn from_u32(code: u32) -> Self {
        match code {
            1 => Self::Cpu,
            2 => Self::Metal,
            3 => Self::Vulkan,
            _ => Self::Auto,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Vulkan => "vulkan",
        }
    }
}

/// Complete header-only probe report returned before opening a mobile inference session.
#[derive(Clone, Debug)]
pub struct ModelProbeReport {
    pub model_family: MobileModelFamily,
    pub architecture: String,
    pub shard_count: usize,
    pub total_tensor_bytes: usize,
    pub context_length: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub layer_count: usize,
    pub hidden_dim: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub estimated_fixed_resident_bytes: usize,
    pub estimated_streamed_expert_bytes: usize,
    pub single_expert_bytes: usize,
    pub quant_types: Vec<u32>,
    pub quant_names: Vec<&'static str>,
    pub requested_backend: RequestedMobileBackend,
    pub effective_backend: ExecutionBackendKind,
    pub fallback_reason: Option<String>,
    pub recommended_mode: Qwen4MemoryMode,
    pub can_run_in_budget: bool,
    pub budget_plan: Option<MobileMemoryBudgetPlan>,
    pub budget_error: Option<String>,
}

/// Unified mobile session execution plan resolved prior to budget validation and engine open.
#[derive(Clone, Debug)]
pub struct MobileExecutionPlan {
    pub memory_mode: Qwen4MemoryMode,
    pub requested_backend: RequestedMobileBackend,
    pub effective_backend: ExecutionBackendKind,
    pub fallback_reason: Option<String>,
    pub max_context_tokens: usize,
    pub expert_pool_slots: Option<usize>,
    pub expert_pool_bytes: Option<usize>,
    pub budget_plan: Option<MobileMemoryBudgetPlan>,
}

/// Structured rejection error from [`plan_mobile_execution`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MobilePlanError {
    InvalidConfig(String),
    UnsupportedBackend(String),
    BudgetExhausted(String),
}

impl core::fmt::Display for MobilePlanError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidConfig(m) | Self::UnsupportedBackend(m) | Self::BudgetExhausted(m) => {
                f.write_str(m)
            }
        }
    }
}

impl ModelProbeReport {
    /// Computes the streaming expert cache budget plan for a specific app memory budget and context length.
    pub fn plan_streaming_budget(
        &self,
        app_budget_bytes: usize,
        context_tokens: usize,
    ) -> Result<MobileMemoryBudgetPlan, String> {
        let kv_tokens = context_tokens.clamp(512, 32_768);
        let kv_est = self
            .layer_count
            .saturating_mul(self.head_count_kv.max(1))
            .saturating_mul(self.head_dim.max(1))
            .saturating_mul(kv_tokens);
        let scratch_est = self.single_expert_bytes.saturating_mul(2);
        let safety = app_budget_bytes / 16;
        let inp = MobileMemoryBudgetInput {
            app_budget_bytes,
            fixed_resident_bytes: self.estimated_fixed_resident_bytes,
            kv_and_recurrent_bytes: kv_est,
            compute_scratch_bytes: scratch_est,
            inflight_io_and_device_bytes: self.single_expert_bytes,
            draft_model_bytes: 0,
            safety_margin_bytes: safety,
            single_expert_bytes: self.single_expert_bytes,
            top_k: self.expert_used_count.max(1),
        };
        inp.plan().map_err(|e| e.to_string())
    }
}

/// Resolves and strictly validates a single unified mobile execution plan BEFORE opening any engine.
#[allow(clippy::too_many_arguments)]
pub fn plan_mobile_execution(
    probe: &ModelProbeReport,
    memory_mode_code: u32,
    requested_backend_code: u32,
    app_budget_bytes: usize,
    max_context_tokens: usize,
    enable_draft: bool,
    expert_pool_slots: usize,
    expert_pool_bytes: usize,
) -> Result<MobileExecutionPlan, MobilePlanError> {
    if enable_draft {
        return Err(MobilePlanError::InvalidConfig(
            "speculative draft decoding is not configured for TvSessionConfig v1".to_string(),
        ));
    }
    let requested_backend = match requested_backend_code {
        0 => RequestedMobileBackend::Auto,
        1 => RequestedMobileBackend::Cpu,
        2 => RequestedMobileBackend::Metal,
        3 => RequestedMobileBackend::Vulkan,
        other => {
            return Err(MobilePlanError::InvalidConfig(format!(
                "unsupported requested_backend code {other}"
            )));
        }
    };
    let memory_mode = match memory_mode_code {
        0 => probe.recommended_mode,
        1 => Qwen4MemoryMode::FullResident,
        2 => Qwen4MemoryMode::StreamingExperts32Gb,
        other => {
            return Err(MobilePlanError::InvalidConfig(format!(
                "unsupported memory_mode code {other}"
            )));
        }
    };

    let metal_available = cfg!(all(
        any(target_os = "macos", target_os = "ios"),
        feature = "metal"
    ));
    match requested_backend {
        RequestedMobileBackend::Metal if !metal_available => {
            return Err(MobilePlanError::UnsupportedBackend(
                "explicit Metal backend requested, but Metal is unavailable on this build/host"
                    .to_string(),
            ));
        }
        RequestedMobileBackend::Vulkan => {
            return Err(MobilePlanError::UnsupportedBackend(
                "explicit Vulkan GPU backend is not yet dispatchable in mobile sessions; use auto or cpu"
                    .to_string(),
            ));
        }
        _ => {}
    }

    let model_ctx_cap = if probe.context_length > 0 {
        probe.context_length
    } else {
        1_048_576
    };
    if max_context_tokens > model_ctx_cap {
        return Err(MobilePlanError::InvalidConfig(format!(
            "requested max_context_tokens {max_context_tokens} exceeds model context ceiling {model_ctx_cap}"
        )));
    }
    let effective_ctx = if max_context_tokens == 0 {
        model_ctx_cap.min(2048)
    } else {
        max_context_tokens
    };

    let (effective_backend, fallback_reason) =
        resolve_mobile_backend(requested_backend, memory_mode);

    let mut budget_plan = None;
    if app_budget_bytes > 0 {
        match memory_mode {
            Qwen4MemoryMode::FullResident => {
                let required = probe
                    .estimated_fixed_resident_bytes
                    .saturating_add(probe.estimated_streamed_expert_bytes)
                    .max(probe.total_tensor_bytes);
                if required > app_budget_bytes {
                    return Err(MobilePlanError::BudgetExhausted(format!(
                        "full-resident mode requires {required} bytes exceeding app budget {app_budget_bytes} bytes"
                    )));
                }
                if expert_pool_bytes > 0
                    && required.saturating_add(expert_pool_bytes) > app_budget_bytes
                {
                    return Err(MobilePlanError::BudgetExhausted(format!(
                        "full-resident model ({required} bytes) plus expert_pool_bytes ({expert_pool_bytes} bytes) exceeds app budget {app_budget_bytes} bytes"
                    )));
                }
            }
            Qwen4MemoryMode::StreamingExperts32Gb => {
                if probe.expert_count <= 1 || probe.single_expert_bytes == 0 {
                    if probe.total_tensor_bytes > app_budget_bytes {
                        return Err(MobilePlanError::BudgetExhausted(format!(
                            "non-MoE model requires {} bytes exceeding app budget {app_budget_bytes} bytes",
                            probe.total_tensor_bytes
                        )));
                    }
                } else {
                    let plan = probe
                        .plan_streaming_budget(app_budget_bytes, effective_ctx)
                        .map_err(MobilePlanError::BudgetExhausted)?;
                    if expert_pool_bytes > 0
                        && expert_pool_bytes > plan.expert_cache_available_bytes
                    {
                        return Err(MobilePlanError::BudgetExhausted(format!(
                            "requested expert_pool_bytes {expert_pool_bytes} exceeds remaining streaming cache budget {} bytes",
                            plan.expert_cache_available_bytes
                        )));
                    }
                    if expert_pool_slots > 0 {
                        let min_bytes = expert_pool_slots.saturating_mul(probe.single_expert_bytes);
                        let effective_req = if expert_pool_bytes > 0 {
                            expert_pool_bytes.max(min_bytes)
                        } else {
                            min_bytes
                        };
                        if effective_req > plan.expert_cache_available_bytes {
                            return Err(MobilePlanError::BudgetExhausted(format!(
                                "requested expert_pool_slots {expert_pool_slots} ({effective_req} bytes) exceeds remaining streaming cache budget {} bytes",
                                plan.expert_cache_available_bytes
                            )));
                        }
                    }
                    budget_plan = Some(plan);
                }
            }
        }
    }

    let (resolved_slots, resolved_bytes) = if memory_mode == Qwen4MemoryMode::StreamingExperts32Gb {
        if expert_pool_slots > 0 && expert_pool_bytes > 0 {
            (Some(expert_pool_slots), Some(expert_pool_bytes))
        } else if expert_pool_slots > 0 && probe.single_expert_bytes > 0 {
            (
                Some(expert_pool_slots),
                Some(expert_pool_slots.saturating_mul(probe.single_expert_bytes)),
            )
        } else if expert_pool_bytes > 0 && probe.single_expert_bytes > 0 {
            let slots = (expert_pool_bytes / probe.single_expert_bytes).max(1);
            (Some(slots), Some(expert_pool_bytes))
        } else if let Some(ref plan) = budget_plan {
            (
                Some(plan.expert_cache_slots),
                Some(plan.expert_cache_available_bytes),
            )
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    Ok(MobileExecutionPlan {
        memory_mode,
        requested_backend,
        effective_backend,
        fallback_reason,
        max_context_tokens: effective_ctx,
        expert_pool_slots: resolved_slots,
        expert_pool_bytes: resolved_bytes,
        budget_plan,
    })
}

/// Resolves the honest effective backend and fallback explanation for a requested mobile backend.
#[must_use]
pub fn resolve_mobile_backend(
    requested: RequestedMobileBackend,
    memory_mode: Qwen4MemoryMode,
) -> (ExecutionBackendKind, Option<String>) {
    let metal_available = cfg!(all(
        any(target_os = "macos", target_os = "ios"),
        feature = "metal"
    ));

    match requested {
        RequestedMobileBackend::Cpu => (
            match memory_mode {
                Qwen4MemoryMode::FullResident => ExecutionBackendKind::CpuFullResident,
                Qwen4MemoryMode::StreamingExperts32Gb => ExecutionBackendKind::CpuQuantStreaming,
            },
            None,
        ),
        RequestedMobileBackend::Metal => {
            if metal_available {
                (
                    match memory_mode {
                        Qwen4MemoryMode::FullResident => ExecutionBackendKind::FullResidentMetal,
                        Qwen4MemoryMode::StreamingExperts32Gb => {
                            ExecutionBackendKind::HybridMetalStreaming
                        }
                    },
                    None,
                )
            } else {
                (
                    match memory_mode {
                        Qwen4MemoryMode::FullResident => ExecutionBackendKind::CpuFullResident,
                        Qwen4MemoryMode::StreamingExperts32Gb => {
                            ExecutionBackendKind::CpuQuantStreaming
                        }
                    },
                    Some(
                        "Metal backend unavailable on this build/host; falling back to CPU"
                            .to_string(),
                    ),
                )
            }
        }
        RequestedMobileBackend::Vulkan => (
            match memory_mode {
                Qwen4MemoryMode::FullResident => ExecutionBackendKind::CpuFullResident,
                Qwen4MemoryMode::StreamingExperts32Gb => ExecutionBackendKind::CpuQuantStreaming,
            },
            Some(
                "Vulkan backend currently provides SPIR-V validation and host-reference kernels only (GPU queue submission not active); falling back to CPU"
                    .to_string(),
            ),
        ),
        RequestedMobileBackend::Auto => {
            if metal_available {
                (
                    match memory_mode {
                        Qwen4MemoryMode::FullResident => ExecutionBackendKind::FullResidentMetal,
                        Qwen4MemoryMode::StreamingExperts32Gb => {
                            ExecutionBackendKind::HybridMetalStreaming
                        }
                    },
                    None,
                )
            } else {
                (
                    match memory_mode {
                        Qwen4MemoryMode::FullResident => ExecutionBackendKind::CpuFullResident,
                        Qwen4MemoryMode::StreamingExperts32Gb => {
                            ExecutionBackendKind::CpuQuantStreaming
                        }
                    },
                    None,
                )
            }
        }
    }
}

/// Performs a zero-FP32-expansion, header-only probe of a local `.gguf` file or sharded directory.
pub fn probe_local_model(
    path: &Path,
    requested_backend: RequestedMobileBackend,
    app_budget_bytes: usize,
) -> CoreResult<ModelProbeReport> {
    if !path.exists() {
        return Err(CoreError::IoError(format!(
            "model path does not exist: {}",
            path.display()
        )));
    }
    if path.is_dir() && path.join("config.json").is_file() {
        let (effective_backend, fallback_reason) =
            resolve_mobile_backend(requested_backend, Qwen4MemoryMode::FullResident);
        return Ok(ModelProbeReport {
            model_family: MobileModelFamily::HuggingFaceDir,
            architecture: "hf-safetensors".to_string(),
            shard_count: 1,
            total_tensor_bytes: 0,
            context_length: 0,
            head_count_kv: 0,
            head_dim: 0,
            vocab_size: 0,
            layer_count: 0,
            hidden_dim: 0,
            expert_count: 0,
            expert_used_count: 0,
            estimated_fixed_resident_bytes: 0,
            estimated_streamed_expert_bytes: 0,
            single_expert_bytes: 0,
            quant_types: Vec::new(),
            quant_names: Vec::new(),
            requested_backend,
            effective_backend,
            fallback_reason,
            recommended_mode: Qwen4MemoryMode::FullResident,
            can_run_in_budget: true,
            budget_plan: None,
            budget_error: None,
        });
    }

    let reader = ShardedGgufReader::open(path)?;
    let hp = reader.extract_model_hyperparams()?;
    let model_family = if hp.architecture == "qwen4exp" {
        MobileModelFamily::Qwen4Exp
    } else if reader.inkling2_loop_metadata().is_ok() {
        MobileModelFamily::Inkling2Loop
    } else {
        MobileModelFamily::DenseGguf
    };

    let mut total_tensor_bytes = 0_usize;
    let mut fixed_resident = 0_usize;
    let mut streamed_experts = 0_usize;
    let mut max_gate_e = 0_usize;
    let mut max_up_e = 0_usize;
    let mut max_down_e = 0_usize;
    let mut quant_set = BTreeSet::new();

    for name in reader.tensor_names() {
        let Some(info) = reader.tensor_info(name) else {
            continue;
        };
        total_tensor_bytes = total_tensor_bytes.saturating_add(info.byte_len);
        quant_set.insert(info.ggml_type);

        let is_expert_slab = info.dims.len() == 3
            && (name.ends_with("ffn_gate_exps.weight")
                || name.ends_with("ffn_up_exps.weight")
                || name.ends_with("ffn_down_exps.weight"));
        let is_streamed_table =
            name == "token_embd.weight" || name == "per_layer_token_embd.weight";

        if is_expert_slab {
            streamed_experts = streamed_experts.saturating_add(info.byte_len);
            let n_exp = info.dims[2].max(1);
            let per_expert = info.byte_len / n_exp;
            if name.ends_with("ffn_gate_exps.weight") {
                max_gate_e = max_gate_e.max(per_expert);
            } else if name.ends_with("ffn_up_exps.weight") {
                max_up_e = max_up_e.max(per_expert);
            } else {
                max_down_e = max_down_e.max(per_expert);
            }
        } else if is_streamed_table {
            streamed_experts = streamed_experts.saturating_add(info.byte_len);
        } else {
            fixed_resident = fixed_resident.saturating_add(info.byte_len);
        }
    }

    let single_expert_bytes = max_gate_e
        .saturating_add(max_up_e)
        .saturating_add(max_down_e);
    let expert_count = hp.expert_count.unwrap_or(0);
    let expert_used_count = hp.expert_used_count.unwrap_or(0);
    let has_moe = expert_count > 1 && single_expert_bytes > 0;

    let recommended_mode =
        if has_moe && app_budget_bytes > 0 && total_tensor_bytes > app_budget_bytes {
            Qwen4MemoryMode::StreamingExperts32Gb
        } else {
            Qwen4MemoryMode::FullResident
        };

    let (effective_backend, fallback_reason) =
        resolve_mobile_backend(requested_backend, recommended_mode);

    let quant_types: Vec<u32> = quant_set.into_iter().collect();
    let quant_names: Vec<&'static str> = quant_types.iter().map(|&t| ggml_type_name(t)).collect();

    let mut report = ModelProbeReport {
        model_family,
        architecture: hp.architecture,
        shard_count: reader.shard_count(),
        total_tensor_bytes,
        context_length: hp.context_length as usize,
        head_count_kv: hp.head_count_kv,
        head_dim: hp.head_dim,
        vocab_size: hp.vocab_size.unwrap_or(0),
        layer_count: hp.block_count,
        hidden_dim: hp.embedding_length,
        expert_count,
        expert_used_count,
        estimated_fixed_resident_bytes: fixed_resident,
        estimated_streamed_expert_bytes: streamed_experts,
        single_expert_bytes,
        quant_types,
        quant_names,
        requested_backend,
        effective_backend,
        fallback_reason,
        recommended_mode,
        can_run_in_budget: true,
        budget_plan: None,
        budget_error: None,
    };

    if app_budget_bytes > 0 {
        if recommended_mode == Qwen4MemoryMode::StreamingExperts32Gb {
            match report.plan_streaming_budget(app_budget_bytes, 512) {
                Ok(plan) => {
                    report.can_run_in_budget = true;
                    report.budget_plan = Some(plan);
                }
                Err(e) => {
                    report.can_run_in_budget = false;
                    report.budget_error = Some(e);
                }
            }
        } else {
            let fits = fixed_resident.saturating_add(streamed_experts) <= app_budget_bytes;
            report.can_run_in_budget = fits;
            if !fits {
                report.budget_error = Some(format!(
                    "model requires {total_tensor_bytes} bytes exceeding app budget {app_budget_bytes} bytes"
                ));
            }
        }
    }

    Ok(report)
}
