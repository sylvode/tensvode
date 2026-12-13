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
                "Vulkan backend is unimplemented (capability-only stub); falling back to CPU"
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

    let (can_run_in_budget, budget_plan, budget_error) = if app_budget_bytes == 0 {
        (true, None, None)
    } else if recommended_mode == Qwen4MemoryMode::StreamingExperts32Gb {
        let kv_est = hp
            .block_count
            .saturating_mul(hp.head_count_kv.max(1))
            .saturating_mul(hp.head_dim.max(1))
            .saturating_mul(512);
        let scratch_est = single_expert_bytes.saturating_mul(2);
        let safety = app_budget_bytes / 16;
        let inp = MobileMemoryBudgetInput {
            app_budget_bytes,
            fixed_resident_bytes: fixed_resident,
            kv_and_recurrent_bytes: kv_est,
            compute_scratch_bytes: scratch_est,
            inflight_io_and_device_bytes: single_expert_bytes,
            draft_model_bytes: 0,
            safety_margin_bytes: safety,
            single_expert_bytes,
            top_k: expert_used_count.max(1),
        };
        match inp.plan() {
            Ok(plan) => (true, Some(plan), None),
            Err(e) => (false, None, Some(e.to_string())),
        }
    } else {
        let fits = fixed_resident.saturating_add(streamed_experts) <= app_budget_bytes;
        let err = if fits {
            None
        } else {
            Some(format!(
                "model requires {} bytes exceeding app budget {} bytes",
                total_tensor_bytes, app_budget_bytes
            ))
        };
        (fits, None, err)
    };

    let quant_types: Vec<u32> = quant_set.into_iter().collect();
    let quant_names: Vec<&'static str> = quant_types.iter().map(|&t| ggml_type_name(t)).collect();

    Ok(ModelProbeReport {
        model_family,
        architecture: hp.architecture,
        shard_count: reader.shard_count(),
        total_tensor_bytes,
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
        can_run_in_budget,
        budget_plan,
        budget_error,
    })
}
