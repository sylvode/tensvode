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
        format: "GGUF (Q4_0/Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/NVFP4) & HF SafeTensors (1M dynamic paged KV + YaRN)",
        actual_backend: "metal-resident",
        artifact_kind: "gguf_or_hf_safetensors",
        loadable_by: &["tv infer", "tv chat", "tv serve", "tv bench"],
        verified_level: "hardware_measured",
        notes: "Primary verified local inference target with 1M (1,048,576) default context, 4096->1M dynamic KV growth, YaRN NTK-by-parts RoPE, and AES-GCM encrypted SSD KV.",
    },
    CapabilityRow {
        model: "Dense HF SafeTensors & Direct GGUF (SmolLM2/Qwen2.5/Qwen3/Inkling2/Qwen4)",
        device: "NVIDIA CUDA (SM70 V100 .. SM120 Blackwell, TP=1/2/4/8)",
        operation: "inference_prefill_decode_serve",
        format: "HF SafeTensors (FP16/Q4_0/Q4_0Dp4a/FP8/NVFP4, 1M dynamic KV + YaRN) & Direct GGUF K-Quant",
        actual_backend: "cuda-resident",
        artifact_kind: "gguf_or_hf_safetensors",
        loadable_by: &["tv infer", "tv serve"],
        verified_level: "hardware_measured",
        notes: "Zero-SDK runtime NVRTC + cuBLAS prefill, multi-GPU TP=2/4/8 Megatron sharding (DirectUvaP2p / PeerCopyAsync), chunked prefill, and 1M dynamic KV.",
    },
    CapabilityRow {
        model: "Dense HF SafeTensors (GQA: SmolLM2/Llama/Qwen2/Qwen3)",
        device: "NVIDIA CUDA (SM70 V100 / SM80 A100 / SM89 L4+)",
        operation: "train_lora_and_qlora_multi_all_layers_all_7_projs",
        format: "HF SafeTensors (FP32 / FP16 / BF16 / 4-bit Double-Quant NF4 b=32)",
        actual_backend: "cuda",
        artifact_kind: "tv-lora-v2",
        loadable_by: &[
            "tv serve --adapter",
            "tv-train eval --adapter",
            "tv-train verify",
        ],
        verified_level: "hardware_measured",
        notes: "Full 7-proj GPU forward/backward/AdamW with --precision fp32|fp16|bf16 and GPU-native 4-bit NF4 QLoRA (7.53x base VRAM savings), Flash GQA, batched XA, --grad-checkpoint, TVCKPT17 resume.",
    },
    CapabilityRow {
        model: "Dense HF SafeTensors (GQA: SmolLM2/Llama/Qwen2/Qwen3)",
        device: "Apple Silicon (M2..M5, --features metal)",
        operation: "train_lora_and_qlora_multi_all_layers_all_7_projs",
        format: "HF SafeTensors (FP32 / FP16 / BF16 / 4-bit Double-Quant NF4 b=32)",
        actual_backend: "metal",
        artifact_kind: "tv-lora-v2",
        loadable_by: &[
            "tv serve --adapter",
            "tv-train eval --adapter",
            "tv-train verify",
        ],
        verified_level: "hardware_measured",
        notes: "Native Apple GPU MSL forward/Flash GQA/backward/AdamW with --precision fp32|fp16|bf16 and GPU-native 4-bit NF4 QLoRA (7.53x base memory savings), batched XA, --grad-checkpoint, TVCKPT17 resume.",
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
        format: "OpenAI Structured Outputs JSON Schema Subset",
        actual_backend: "decode-grammar",
        artifact_kind: "runtime_fsm",
        loadable_by: &["tv serve"],
        verified_level: "unit_verified",
        notes: "Supports $defs/definitions, local $ref (with cycle guard), anyOf, oneOf, allOf, const, enum, type arrays, minLength/maxLength, minItems/maxItems, minimum/maximum/exclusiveBounds; regex pattern/format/not fail closed.",
    },
    CapabilityRow {
        model: "DeepSeek-V3 MLA & Qwen3-MoE Architecture Primitives",
        device: "Any (CPU / Backend ComputeBackend)",
        operation: "mla_latent_kv_and_sparse_moe_routing",
        format: "HF config.json + MultiHeadLatentAttention + SparseMoeRouterBlock",
        actual_backend: "model-attention",
        artifact_kind: "runtime_layer",
        loadable_by: &["tensvode-model-config", "tensvode-model-attention"],
        verified_level: "unit_verified",
        notes: "Compressed MLA latent KV cache (c_kv + decoupled RoPE k_pe) and Qwen3 Softmax / DeepSeek-V3 Sigmoid+Bias+Shared sparse MoE router verified against full-prefill parity.",
    },
    CapabilityRow {
        model: "Tensvode Composition Framework (tv-compose/v1: MicroSecHybrid, Dense HF, Inkling 2, Qwen4)",
        device: "CPU / Apple Metal / NVIDIA CUDA (Single GPU + Multi-GPU Dense TP)",
        operation: "declarative_graph_ir_taps_writeback_depth_lock_jepa_hotswap",
        format: "tv-compose/v1 (JSON/TOML), tv-compose-head-v1, tv-compose-approval-v1, tv-decision-step-v1",
        actual_backend: "model-ir + engine-plan + engine-builder + runtime-scheduler + runtime-lifecycle + trainer-cli",
        artifact_kind: "ComposeOverlayBundle / HeadBundle",
        loadable_by: &[
            "tv compose",
            "tv-train compose",
            "tv serve /v1/tensvode/compose/*",
        ],
        verified_level: "hardware_measured",
        notes: "v0.3.0 tv-compose/v1 verified across Apple Silicon M5 Max (Metal 4) and 4x NVIDIA RTX 3090 (CUDA + TP=3 1M dynamic KV growth) with 14 deterministic ComposeErrorCode exit codes (10..=23), truthful Metal/CUDA reporting (F25), and Phase B B1-B6 receipts.",
    },
    CapabilityRow {
        model: "Tensvode A1-B2 Component Surgery, Recovery, Modular Supernet & PRX Evidence Gate",
        device: "CPU (macOS/Linux; Metal/CUDA hardware gates tracked per frozen V01..V08 manifest)",
        operation: "component_profile_select_extract_materialize_recover_handoff_modular_review_stats",
        format: "tv-diy-action/v1, tv-handoff/v1, tv-supernet/v1, tv-evidence-v1, tv-verification-manifest/v1",
        actual_backend: "engine-sdk + cli-core + cli-infer + trainer-cli + model-ir + trainer-loop + trainer-eval",
        artifact_kind: "ComponentManifest / AHandoffManifest / SupernetSpec",
        loadable_by: &[
            "tv component",
            "tv compose",
            "tv serve /v1/components/plans",
            "tv serve /v1/jobs",
            "tv-train recover",
            "tv-train handoff",
            "tv-train modular",
            "tv-train review-stats",
        ],
        verified_level: "unit_verified",
        notes: "Unified typed DIY action layer (A3.10), acyclic module lineage registry (B1.10), independent model compare (A1.08), stage-token & isolation-domain HTTP hot-swap (B2.09), B01-B10 PRX/TV evidence & dual-estimand cluster bootstrap (B2.01/B2.06), fixed-budget multi-seed recovery & A->B handoff (A4.07/A4.10), and frozen V01..V08 verification gating (A1.01/B2.10).",
    },
    CapabilityRow {
        model: "Unified Quantization & TVQPACK (tv.sym_int*, tv.ds_ih4_swar_v1, tv.ds_pair_v1, IQ2_S, Dual NVFP4, DeepSeek-V4.1-Flash-1214)",
        device: "Apple Silicon M5 Max (live MSL dispatch for ih4_swar / ds_pair / a8_hadamard / mxfp4 / iq2_s); CPU / CUDA / ROCm / Vulkan / WGPU / Intel / CANN / ANE contracts",
        operation: "quant_decompose_edit_calibrate_plan_build_verify_import_serve_recover",
        format: "TVQPACK v1.0, tv.engram.pages.v1 (4 KiB / 16 KiB), tv-ds-edit/v1, tv-ds-profile/v1, tv-handoff/v1, TVCKPT17",
        actual_backend: "quant-* (13 crates) + engine-builder + engine-sdk + cli-core + cli-infer + trainer-cli + metal-kernels",
        artifact_kind: "TVQPACK / Delta / AHandoffManifest",
        loadable_by: &[
            "tv quant",
            "tv infer",
            "tv serve /v1/quant/*",
            "tv-train quant-recover",
            "tv-train quant-handoff",
        ],
        verified_level: "unit_verified",
        notes: "Full 13-crate unified quantization stack with 64 .v1 operators, exit codes 31/32 and 50..=64, canonical GGUF/FP8/UE8M0/FP4 numerical contracts, live Apple M5 Max Metal execution for ih4_swar/ds_pair/mxfp4/iq2_s/a8_hadamard kernels, direct TVQPACK execution in tv infer/tv serve at the 1M context baseline, and offline synthetic DeepSeek-V4.1-Flash-1214 pipeline. Hardware-measured production release receipts and full 510 GB snapshot results are published out-of-tree under release/<candidate_sha>/ per quant/v1 V01..V08 verification; absent hardware targets remain honestly BLOCKED.",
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
