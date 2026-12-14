//! TV-11: Single-source-of-truth Capabilities Manifest (`docs/CAPABILITIES.json` &
//! `tv-train capabilities --json`).
//!
//! Every entry explicitly states `model`, `device`, `operation`, `format`, `actual_backend`,
//! `artifact_kind`, `loadable_by`, and `verified_level` (`hardware_measured`, `unit_verified`,
//! `compile_stub`, or `unsupported`) so README, docs, and runtime CLI never contradict each other.

use crate::rsi_json::write_escaped_str;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapabilityRow {
    pub model: &'static str,
    pub device: &'static str,
    pub operation: &'static str,
    pub format: &'static str,
    pub actual_backend: &'static str,
    pub artifact_kind: &'static str,
    pub loadable_by: &'static [&'static str],
    pub verified_level: &'static str,
    pub notes: &'static str,
}

pub const CAPABILITIES_SCHEMA_VERSION: &str = "tv-capabilities-v1";

pub const CANONICAL_CAPABILITIES: &[CapabilityRow] = &[
    CapabilityRow {
        model: "Qwen4-35B-A3B / Inkling-2-Mini / Dense GGUF (Qwen2/Qwen3/Llama/Gemma3)",
        device: "Apple Silicon (M2..M5, Metal 3/4)",
        operation: "inference_prefill_decode_serve",
        format: "GGUF (Q4_0/Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/NVFP4) & HF SafeTensors",
        actual_backend: "metal-resident",
        artifact_kind: "gguf_or_hf_safetensors",
        loadable_by: &["tv infer", "tv chat", "tv serve", "tv bench"],
        verified_level: "hardware_measured",
        notes: "Primary verified local inference target; M2 Max & M5 Max measured in docs/BENCHMARKS.md.",
    },
    CapabilityRow {
        model: "Dense HF SafeTensors & Direct GGUF (SmolLM2/Qwen2.5/Qwen3/Inkling2/Qwen4)",
        device: "NVIDIA CUDA (SM70 V100 .. SM120 Blackwell)",
        operation: "inference_prefill_decode_serve",
        format: "HF SafeTensors (FP16/Q4_0/Q4_0Dp4a/FP8/NVFP4) & Direct GGUF K-Quant",
        actual_backend: "cuda-resident",
        artifact_kind: "gguf_or_hf_safetensors",
        loadable_by: &["tv infer", "tv serve"],
        verified_level: "hardware_measured",
        notes: "Zero-SDK runtime NVRTC + cuBLAS prefill; measured on T4/V100/3090/A100/4090/6000Ada/H100/5090/PRO6000.",
    },
    CapabilityRow {
        model: "Dense HF SafeTensors (GQA: SmolLM2/Llama/Qwen2/Qwen3)",
        device: "NVIDIA CUDA (SM70 V100 / SM80 A100 / SM89 L4+)",
        operation: "train_lora_multi_all_layers_all_7_projs",
        format: "HF SafeTensors (FP32 compute)",
        actual_backend: "cuda",
        artifact_kind: "tv-lora-v2",
        loadable_by: &[
            "tv serve --adapter",
            "tv-train eval --adapter",
            "tv-train verify",
        ],
        verified_level: "hardware_measured",
        notes: "Full 7-proj (q/k/v/o/gate/up/down) GPU forward/backward/AdamW, Flash GQA, batched XA reuse, --grad-checkpoint, TVCKPT17 resume.",
    },
    CapabilityRow {
        model: "Dense HF SafeTensors (GQA: SmolLM2/Llama/Qwen2/Qwen3)",
        device: "Apple Silicon (M2..M5, --features metal)",
        operation: "train_lora_multi_all_layers_all_7_projs",
        format: "HF SafeTensors (FP32 compute)",
        actual_backend: "metal",
        artifact_kind: "tv-lora-v2",
        loadable_by: &[
            "tv serve --adapter",
            "tv-train eval --adapter",
            "tv-train verify",
        ],
        verified_level: "hardware_measured",
        notes: "Native Apple GPU MSL FP32 forward/Flash GQA/backward/AdamW with batched XA reuse, --grad-checkpoint, TVCKPT17 resume.",
    },
    CapabilityRow {
        model: "Dense HF SafeTensors (GQA: SmolLM2/Llama/Qwen2/Qwen3)",
        device: "CPU (macOS/Linux)",
        operation: "train_sft_dpo_lora_and_qlora_nf4",
        format: "HF SafeTensors (FP32 / 4-bit Double-Quant NF4 b=32)",
        actual_backend: "cpu",
        artifact_kind: "tv-lora-v2",
        loadable_by: &[
            "tv serve --adapter",
            "tv-train eval --adapter",
            "tv-train verify",
        ],
        verified_level: "unit_verified",
        notes: "SFT (--lora-targets), DPO (--lora-targets), and 4-bit NF4 QLoRA (tv-train qlora) update LoRA A/B with frozen base.",
    },
    CapabilityRow {
        model: "Dense HF SafeTensors (GQA)",
        device: "CPU / NVIDIA CUDA",
        operation: "train_sft_dpo_grpo_lm_head_only",
        format: "HF SafeTensors (FP32, configurable vocab chunking)",
        actual_backend: "cpu_or_cuda_head",
        artifact_kind: "tv-head-v1",
        loadable_by: &[
            "tv serve --adapter",
            "tv-train eval --adapter",
            "tv-train verify",
        ],
        verified_level: "hardware_measured",
        notes: "LM-head-only SFT/DPO/GRPO export tv-head-v1 (head_weights.bin) now loadable and rollbackable via tv serve --adapter.",
    },
    CapabilityRow {
        model: "Dense HF SafeTensors (GQA)",
        device: "CPU / NVIDIA CUDA",
        operation: "train_rm_prm_ppo_verified_evidence",
        format: "HF SafeTensors + PRX Evidence JSONL",
        actual_backend: "cpu_or_cuda_head",
        artifact_kind: "TVCKPT17",
        loadable_by: &[
            "tv-train ppo --resume-ckpt",
            "tv-train ppo --fork-from-ckpt",
        ],
        verified_level: "unit_verified",
        notes: "PPO enforces shared GRPO/R12 evidence validation, reward-digest resume binding, and explicit --fork-from-ckpt.",
    },
    CapabilityRow {
        model: "GGUF Quantized Base Models",
        device: "Any (CPU / Metal / CUDA)",
        operation: "train_lora_or_sft_direct_on_gguf",
        format: "GGUF",
        actual_backend: "none",
        artifact_kind: "unsupported",
        loadable_by: &[],
        verified_level: "unsupported",
        notes: "Explicitly rejected fail-closed; training requires HF SafeTensors base models.",
    },
    CapabilityRow {
        model: "Constrained Decoding (tv serve response_format)",
        device: "Any (CPU / Metal / CUDA)",
        operation: "json_schema_fsm_constrained_decode",
        format: "JSON Schema Supported Subset",
        actual_backend: "decode-grammar",
        artifact_kind: "runtime_fsm",
        loadable_by: &["tv serve"],
        verified_level: "unit_verified",
        notes: "Supports type, properties, required, additionalProperties, enum, items, nullable, title, description; unsupported keywords ($ref, allOf, pattern, etc.) fail closed.",
    },
    CapabilityRow {
        model: "Any Model",
        device: "Huawei Ascend CANN / AMD ROCm / Intel Level Zero",
        operation: "runtime_dlopen_accelerator_backend",
        format: "Dynamic FFI / Compile-Time Zero-SDK",
        actual_backend: "cann_rocm_intel_stub",
        artifact_kind: "none",
        loadable_by: &[],
        verified_level: "compile_stub",
        notes: "Zero-SDK dynamic loader architecture verified at compile/unit level; not hardware-benchmarked in CI.",
    },
];

/// Renders the canonical machine-readable capabilities manifest JSON (`docs/CAPABILITIES.json`).
#[must_use]
pub fn render_capabilities_manifest_json() -> String {
    let mut out = String::with_capacity(4096);
    out.push_str("{\n  \"schema_version\": ");
    write_escaped_str(&mut out, CAPABILITIES_SCHEMA_VERSION);
    out.push_str(",\n  \"entries\": [\n");
    for (i, row) in CANONICAL_CAPABILITIES.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        out.push_str("    {\n      \"model\": ");
        write_escaped_str(&mut out, row.model);
        out.push_str(",\n      \"device\": ");
        write_escaped_str(&mut out, row.device);
        out.push_str(",\n      \"operation\": ");
        write_escaped_str(&mut out, row.operation);
        out.push_str(",\n      \"format\": ");
        write_escaped_str(&mut out, row.format);
        out.push_str(",\n      \"actual_backend\": ");
        write_escaped_str(&mut out, row.actual_backend);
        out.push_str(",\n      \"artifact_kind\": ");
        write_escaped_str(&mut out, row.artifact_kind);
        out.push_str(",\n      \"loadable_by\": [");
        for (j, lb) in row.loadable_by.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            write_escaped_str(&mut out, lb);
        }
        out.push_str("],\n      \"verified_level\": ");
        write_escaped_str(&mut out, row.verified_level);
        out.push_str(",\n      \"notes\": ");
        write_escaped_str(&mut out, row.notes);
        out.push_str("\n    }");
    }
    out.push_str("\n  ]\n}\n");
    out
}
