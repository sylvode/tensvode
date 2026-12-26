//! Single-source-of-truth Capabilities Manifest (`docs/CAPABILITIES.json` &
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
        model: "Qwen4-35B-A3B / Qwen3.5 / Inkling-2-Mini / Dense GGUF (Gemma4/Gemma3/Qwen2/Qwen3/Llama/HY-MT)",
        device: "Apple Silicon (M2..M5, Metal 3/4)",
        operation: "inference_prefill_decode_serve",
        format: "GGUF (Q4_0/Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/NVFP4) & HF SafeTensors (1M dynamic paged KV + YaRN)",
        actual_backend: "metal-resident",
        artifact_kind: "gguf_or_hf_safetensors",
        loadable_by: &["tv infer", "tv chat", "tv serve", "tv bench"],
        verified_level: "hardware_measured",
        notes: "Primary verified local inference target with 1M (1,048,576) default context, 4096->1M dynamic KV growth, YaRN NTK-by-parts RoPE, GPU Blit prefix caching, and encrypted SSD KV persistence.",
    },
    CapabilityRow {
        model: "DeepSeek-V4.1-Flash-1214 (48-Shard 510 GB, Native MXFP4 & Online 2.50 bpw)",
        device: "Apple Silicon M5 Max (128 GB, Metal 4 NAX)",
        operation: "deepseek_v41_metal_inference_and_realtime_serve",
        format: "48-Shard HF SafeTensors (MXFP4/FP8/UE8M0/BF16/F32 + 203 GB 16 KiB Direct-I/O Engram) & Standalone TVQPACK v1.0",
        actual_backend: "hf-ds41-r0-metal / tvqpack-ds41-metal",
        artifact_kind: "hf_safetensors_or_tvqpack",
        loadable_by: &["tv infer", "tv serve"],
        verified_level: "hardware_measured",
        notes: "Full 40-layer execution with QD16 Direct-I/O Engram (1.17 ms p50), mtp.0..2 DSpark 5-token speculation (47.8%-84.4% acceptance, 100% greedy bit-exact), 1M context + 0.177 ms O(1) rollback, and 5/5 Rust compile/test pass on MXFP4 and 2.50 bpw. Online 1.00-1.15 bpw profiles are research-only and rejected by the production quality gate.",
    },
    CapabilityRow {
        model: "Full-Duplex Real-Time Serving (OpenAI SSE, Anthropic /v1/messages, WebSocket /v1/realtime, tv-tcp/v1, QUIC/WebTransport)",
        device: "Apple Silicon (Metal 4) / CPU",
        operation: "realtime_multiplexed_streaming_and_barge_in_rollback",
        format: "HTTP/SSE, RFC 6455 WebSocket, tv-tcp/v1 (24B binary TCP), UDP QUIC ALPN tv-rt/1 + RFC 9221 Datagrams",
        actual_backend: "server-stream + server-ws + server-quic + cli-infer",
        artifact_kind: "runtime_service",
        loadable_by: &["tv serve --enable-ws --enable-quic"],
        verified_level: "hardware_measured",
        notes: "Verified end-to-end across standalone TVQPACK v1.0 (11.35 ms TCP barge-in, 11.68 ms WS truncate, 0.080 ms QUIC Datagram RTT) and live 48-shard DeepSeek-V4.1-Flash-1214 (0.086 ms QUIC Datagram RTT) plus Gemma 4, Qwen3.5, and Inkling-2-Mini persistent 1M slots.",
    },
    CapabilityRow {
        model: "Inkling-2-Mini Single-Backbone Fused TVQPACK v5 (128E Group32Q4 + Embedded JEV & Writeback)",
        device: "NVIDIA H100 NVL 94 GB (SM90, cuda-resident) / Apple Silicon CPU",
        operation: "single_backbone_fused_tvqpack_v5_train_verify_and_serve",
        format: "TVQPACK v5 (tv-tvqpack-inkling2/v1, tvq.inkling2.mixed_q4g32_ste_v1, optional Group32Q2)",
        actual_backend: "tvqpack-inkling2-fused (cuda-resident)",
        artifact_kind: "standalone_tvqpack_v5",
        loadable_by: &[
            "tv-train inkling2-pilot",
            "tv-train inkling2-pilot --verify-tvqpack",
            "tv serve --model <dir> --require-real-model",
        ],
        verified_level: "hardware_measured",
        notes: "Hardware-verified on NVIDIA H100 NVL 94 GB (commit 123edbd): 17.0 GiB VRAM / 19.7 GiB host RSS, 8/8 coherent chat at 12.94 tok/s avg (0 padding leaks), 10/10 security probes at p50=3.71 ms / p95=4.04 ms with gpu_resident_hidden=true, 32 MiB lease-protected SSD-KV 5.64x cold->warm (3563.4->631.7 ms, exact parity, eviction_skips_active_lease=1), independent-process reload parent_reads=0 with 3-way writeback ablation, and 24-way SSE stress (p95=6.28 ms). The 1,048,576-token (1M) context contract is enforced; full 1M online prefill awaits batched prefill GEMM.",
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
        notes: "LM-head-only SFT/DPO/GRPO export tv-head-v1 (head_weights.bin) loadable and rollbackable via tv serve --adapter.",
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
        notes: "PPO enforces shared GRPO evidence validation, reward-digest resume binding, and explicit --fork-from-ckpt.",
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
        model: "Constrained Decoding (tv serve response_format across Dense, Gemma 4, Qwen4, Inkling 2)",
        device: "Any (CPU / Metal / CUDA)",
        operation: "json_schema_fsm_constrained_decode",
        format: "OpenAI Structured Outputs JSON Schema Subset",
        actual_backend: "decode-grammar",
        artifact_kind: "runtime_fsm",
        loadable_by: &["tv serve"],
        verified_level: "hardware_measured",
        notes: "Supports $defs/definitions, local $ref (with cycle guard), anyOf, oneOf, allOf, const, enum, type arrays, minLength/maxLength, minItems/maxItems, minimum/maximum/exclusiveBounds; unsupported keywords such as regex pattern/format/not fail closed with HTTP 400.",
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
        notes: "Verified across Apple Silicon M5 Max (Metal 4, including Inkling-2-Mini live head hot-swap and variable loop depth) and 4x NVIDIA RTX 3090 (CUDA + TP=3 1M dynamic KV growth) with 14 deterministic ComposeErrorCode exit codes (10..=23).",
    },
    CapabilityRow {
        model: "Component Surgery, MoE Pruning, Frozen-Base Recovery & Evidence Evaluation",
        device: "Apple Silicon M5 Max (Inkling-2-Mini DIY verified) / CPU (macOS/Linux)",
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
        notes: "Typed DIY action layer, acyclic module lineage registry, lossless MoE expert pruning and reverse-patch reconstruction, independent model comparison, stage-token & isolation-domain HTTP hot-swap, cluster-bootstrap statistical review, and fixed-budget recovery handoff.",
    },
    CapabilityRow {
        model: "Unified Quantization & TVQPACK (tv.sym_int*, tv.ds_ih4_swar_v1, tv.ds_pair_v1, IQ2_S, Dual NVFP4, DeepSeek-V4.1-Flash-1214)",
        device: "Apple Silicon M5 Max (live MSL dispatch); CPU / CUDA / ROCm / Vulkan / WGPU / Intel / CANN / ANE contracts",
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
        notes: "Full 13-crate unified quantization stack with 64 .v1 operators, canonical GGUF/FP8/UE8M0/FP4 numerical contracts, live Apple M5 Max Metal execution for ih4_swar/ds_pair/mxfp4/iq2_s/a8_hadamard kernels, Merkle-verified standalone TVQPACK execution at the 1M context baseline, and fail-closed production gating (ultra-low-bit 1.00-1.15 bpw online RTN remains research-only; absent accelerator hardware targets remain honestly untested).",
    },
    CapabilityRow {
        model: "CUDA DeepSeek-V4.1 40L, New Unified Quant CUDA Kernels & Multi-Node Distributed (EP / CP / TCP Ring / ZeRO)",
        device: "NVIDIA CUDA / Multi-Node TCP (awaiting physical GPU hardware verification)",
        operation: "cuda_ds41_single_stream_graph_and_multinode_distributed",
        format: "CUDA Graph + NVRTC + Distributed Collectives",
        actual_backend: "cuda-kernels + distributed-*",
        artifact_kind: "runtime_layer",
        loadable_by: &[],
        verified_level: "unit_verified",
        notes: "Compile- and unit-verified single-stream 40L CUDA DS4.1 pipeline, CUDA Graph invalidation guards, and multi-rank EP/CP/TCP Ring crates; not yet benchmarked on physical NVIDIA GPUs.",
    },
    CapabilityRow {
        model: "C11 FFI, iOS & Android JNI Mobile Bindings",
        device: "macOS / Linux / iOS / Android (aarch64-linux-android)",
        operation: "c11_ios_android_ffi_session_and_pressure_bridge",
        format: "64-bit Generational TvHandle C ABI / Swift / JNI",
        actual_backend: "engine-ffi + engine-ios + engine-android",
        artifact_kind: "native_ffi",
        loadable_by: &[],
        verified_level: "unit_verified",
        notes: "ABI- and host-unit-verified streaming, real-time truncation, iOS Jetsam, and Android onTrimMemory adapters; prebuilt mobile SDK artifacts and physical phone benchmarks are planned.",
    },
    CapabilityRow {
        model: "Native Composite Single-Trunk Models (Inkling-2-Mini Fixed 3-Loop, Inkling-2 VarLoop, Qwen4, Dense HF + JAM-Small/Base)",
        device: "CPU / Apple Silicon Metal; NVIDIA CUDA & AMD ROCm runtime contracts",
        operation: "native_composite_single_trunk_build_calibrate_seal_verify_rollback_and_serve",
        format: "tv-native-composite/v1, tv-native-recipe/v1, tv-native-request/v1, tv-action-request/v1, tv-action-response/v1, action-event/v1",
        actual_backend: "model-ir + model-head + model-jam + engine-plan + engine-builder + runtime-scheduler + cli-core + cli-infer",
        artifact_kind: "NativeCompositeBundle (tv-native-composite/v1)",
        loadable_by: &[
            "tv compose native",
            "tv serve --native-bundle",
            "tv-train stream verify",
            "tv-train tv26-bench",
        ],
        verified_level: "unit_verified",
        notes: "Single-trunk causal dual-tap (h_state / h_choice) packaging, C0/C1 direct choice heads, linear v3 & JAM-Small/Base successor subgraphs, dynamic compute router, pass 2->3 gated writeback, single-temperature CascadeChoiceCalibrator, offline parent_reads=0 probes, CAS generation rollback, and PRX multi-question/action wire adapters at the 1M context baseline; formal N8-N10 end-to-end release freeze remains pending.",
    },
    CapabilityRow {
        model: "Unified Stream & Joint Multi-Task Post-Training (Dense HF & Inkling-2 Looped MoE + C0/C1 + JAM + Value + Route, S0-S4 & Action GRPO)",
        device: "CPU (macOS/Linux) & Apple Silicon (M2..M5, --features metal)",
        operation: "stream_plan_run_resume_export_verify_and_joint_multitask_s0_s4_grpo",
        format: "tv-stream-run/v1, tv-native-train-plan/v1, tv-stream-plan/v1, tv-native-stream-ckpt/v1 (TVSHMF02)",
        actual_backend: "trainer-store + trainer-stream + trainer-loop + trainer-checkpoint + metal-kernels (metal_native_stream) + trainer-cli",
        artifact_kind: "NativeStreamCheckpoint / NativeCandidateBundle",
        loadable_by: &[
            "tv-train stream plan",
            "tv-train stream run",
            "tv-train stream resume",
            "tv-train stream export",
            "tv-train stream verify",
            "tv-train tv26-bench",
        ],
        verified_level: "hardware_measured",
        notes: "Mode-invariant NativeTrainPlan (Resident == StreamSync == StreamAsync math_plan_digest), per-task global valid denominators, 20 == 7 + 13 bit-exact sharded checkpoint resume with V10 durability_unconfirmed guard, tied-alias fold-once LoRA export, Action GRPO (100% / uniform 25% / importance 25%), and live Apple Silicon Metal MSL dual-tap/backward compute shaders with completion-fenced StorageModeShared UMA page pools.",
    },
    CapabilityRow {
        model: "Unified Stream & Joint Multi-Task Post-Training (CUDA 3-Timeline & AMD ROCm/HIP Stream Backward)",
        device: "NVIDIA CUDA (SM70+ Volta/Ampere/Hopper) & AMD ROCm/HIP (wave32/wave64, awaiting physical GPU hardware verification)",
        operation: "cuda_and_rocm_native_stream_backward_and_multigpu_collectives",
        format: "tv-stream-run/v1, Header-Free NVRTC/HIPRTC Kernels, NCCL/RCCL Collectives",
        actual_backend: "cuda-kernels (cuda_stream_train) + backend-rocm (rocm_stream_train) + distributed-ddp",
        artifact_kind: "NativeStreamCheckpoint",
        loadable_by: &["tv-train stream plan", "tv-train stream run"],
        verified_level: "unit_verified",
        notes: "Compile- and unit-verified 3-timeline upload/compute/D2H async stream sessions, header-free backward kernels (rmsnorm_dgamma, embedding_scatter_add, linear_lora_bwd, gated_bridge_bwd, chunked_ce_lse_bwd), and fail-closed SM70 BF16 / unregistered ROCm backward / missing hipMemcpyAsync gates with zero silent CPU fallback; awaiting physical NVIDIA and AMD GPU benchmark runs.",
    },
    CapabilityRow {
        model: "Any Model",
        device: "AMD ROCm/HIP, Huawei Ascend CANN, Intel Level Zero/XMX, Vulkan SPIR-V, WebGPU WGSL, Apple Neural Engine (ANE)",
        operation: "runtime_dlopen_accelerator_backend",
        format: "Dynamic FFI / SPIR-V / WGSL / Zero-SDK Skeletons",
        actual_backend: "rocm_cann_intel_vulkan_wgpu_ane_stub",
        artifact_kind: "none",
        loadable_by: &[],
        verified_level: "compile_stub",
        notes: "Compile- and contract-verified dynamic loader skeletons and kernel planners; fail closed on missing drivers/symbols; not hardware-benchmarked in CI.",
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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn capabilities_manifest_includes_tv26_native_composite_and_stream_rows_and_matches_docs_byte_for_byte()
     {
        let rendered = render_capabilities_manifest_json();
        assert!(rendered.contains("tv-native-composite/v1"));
        assert!(rendered.contains("tv-action-request/v1"));
        assert!(rendered.contains("tv-stream-run/v1"));
        assert!(rendered.contains("tv-train stream plan"));
        assert!(rendered.contains("metal_native_stream"));

        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/CAPABILITIES.json");
        let on_disk = std::fs::read_to_string(&manifest_path).unwrap();
        assert_eq!(
            on_disk, rendered,
            "docs/CAPABILITIES.json must match render_capabilities_manifest_json() byte-for-byte"
        );
    }
}
