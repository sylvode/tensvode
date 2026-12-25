//! `tensvode-metal-core` -- Apple GPU `ComputeBackend` implementation.
//! On non-Apple hosts, compiles cleanly with zero external SDK dependency and returns `CoreError::Unsupported`
//! unless explicitly instantiated in simulated host-verification mode for CI correctness auditing.

use tensvode_backend_core::{
    BackendResidentLayerWeights, BackendResidentSpec, ComputeBackend, ExecutionContext,
    LogicalOpKind, ResidentDecodeSession,
};
use tensvode_backend_device::{CapabilityMaturityTier, DeviceDescriptor, OrthogonalCapabilityAxes};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_metal_device::{AppleGpuFamily, MetalDeviceProfile, probe_native_metal_profile};
use tensvode_metal_fusion::metal_fused_residual_rmsnorm_f32;
pub use tensvode_metal_kernels::metal_apple_plan::{
    APPLE_PLAN_CONTEXT_BASELINE_1M, AppleHardwareCapabilities, AppleSiliconGpuTier,
    AppleUnifiedMemoryPlan, MemoryPlanRequest,
};
pub use tensvode_metal_kernels::metal_expert_map::{
    DeviceExpertKey, DeviceExpertMap, DeviceExpertMapStats, FrozenDeviceSubmission,
    FrozenSlotBinding,
};
pub use tensvode_metal_kernels::metal_inkling2_dspark::{
    DsparkConfig, DsparkLayerUpload, DsparkModelUpload, MetalInkling2DsparkDrafter,
};
pub use tensvode_metal_kernels::metal_inkling2_resident::{
    Ink2MoeQuantKind, Ink2SlotRouterTrace, Inkling2HeaderUpload, Inkling2LayerUpload,
    Inkling2LoopLayerUpload, Inkling2ModelUpload, Inkling2PrefixCheckpoint, Inkling2ResidentConfig,
    MetalResidentInkling2Session,
};
pub use tensvode_metal_kernels::metal_lora_train::{
    MSL_TRAIN_BACKWARD_SOURCE, MetalTrainBackwardSession, MetalTrainBuffer,
    ensure_live_metal_training_session,
};
pub use tensvode_metal_kernels::metal_nvfp4_gpu::MetalGpuNvfp4Executor;
pub use tensvode_metal_kernels::metal_qlora_train::{
    MSL_TRAIN_QLORA_SOURCE, MetalBaseMatrix, MetalTrainPrecision, MetalTrainQloraExt,
};
pub use tensvode_metal_kernels::metal_qwen4_indexer::*;
pub use tensvode_metal_kernels::metal_qwen4_mtp::*;
pub use tensvode_metal_kernels::metal_qwen4_prefix_cache::*;
pub use tensvode_metal_kernels::metal_qwen4_resident::*;
pub use tensvode_metal_kernels::metal_sparse_kv_pool::{
    MetalSparseVirtualKvPool, SparseKvBackingMode, SparseKvPoolConfig,
};
pub use tensvode_metal_kernels::metal_weight_repack::{
    RepackedQ4KMatrix, RepackedQ40Matrix, repack_q4_0_for_apple_simd, repack_q4_k_for_apple_simd,
    unpack_q4_k_simd_to_ggml,
};
pub use tensvode_metal_kernels::{
    DEFAULT_INK2_CAUSAL_PREFILL_TILE, DS41_VERIFY_MAX_BATCH, Ds41DedupExpertDispatch,
    Ds41DedupRoutingBatch, Ds41MetalDecodePipe, Ds41MetalVerifyPipe, Ds41PipeLayerAttnArgs,
    Ds41ResidentExpertRef, Ds41ResidentLinearRef, Ds41SharedBuffer, Ds41VerifyLayerAttnArgs,
    Ds41VerifySourcePrecompArgs, Ds41VerifySourcePrecompOut, KV_INT4_GROUP_BYTES,
    KV_INT4_GROUP_ELEMS, MAX_INK2_CAUSAL_PREFILL_TILE, MSL_INKLING2_CAUSAL_PREFILL_SOURCE,
    MSL_INKLING2_CAUSAL_SOURCE, MetalInk2BatchedCausalGraph, MetalInk2CausalGraphConfig,
    MetalInk2HostSlotRef, MetalInk2LayerInit, MetalInk2LoopLayerInit, MetalInkling2AttnOut,
    MetalInkling2CausalExec, gpu_ds41_batch_bidir_attn_wo_ab, gpu_ds41_batch_gemm,
    gpu_ds41_batch_gemm_group, gpu_ds41_batch_moe_dedup, gpu_ds41_batch_sparse_attn_wo_ab,
    gpu_ds41_bf16_gemv, gpu_ds41_fp8_32x32_gemv, gpu_ds41_indexer_score_fp4,
    gpu_ds41_metal4_nax_active, gpu_ds41_mxfp4_gemv, gpu_ds41_recommended_working_set_bytes,
    gpu_ds41_resident_gemv, gpu_ds41_resident_gemv_pair, gpu_ds41_resident_moe_fused,
    gpu_ds41_resident_qkv_fused, gpu_ds41_resident_sparse_attn_wo_ab, gpu_ds41_resident_wo_ab,
    gpu_fused_residual_rmsnorm_swiglu, gpu_gated_deltanet_step_f32, gpu_gemv_q4_k, gpu_gemv_q5_k,
    gpu_gemv_q6_k, gpu_gemv_q8_0, gpu_kv_quant_pack_and_attn_fp8_e4m3,
    gpu_kv_quant_pack_and_attn_int4, gpu_moe_top_k_gemv_iq4_xs, gpu_moe_top_k_gemv_q2_k,
    gpu_moe_top_k_gemv_q3_k, gpu_moe_top_k_gemv_q4_k, gpu_moe_top_k_gemv_q5_k,
    gpu_moe_top_k_gemv_q6_k, gpu_partial_rope_f32, gpu_q4_0_moe_top_k_gemv, iq4_nl_lookup_row_f32,
};
pub use tensvode_metal_kernels::{
    GEMMA4_MAX_PREFILL_BATCH, Gemma4ArchParams, Gemma4BatchDecodeInput, Gemma4BatchDecodeOutput,
    Gemma4BatchPrefillItem, Gemma4LayerUpload, Gemma4ModelUpload, Gemma4PrefixSnapshot,
    Gemma4QuantKind, Gemma4QuantMatrixUpload, Gemma4ResidentConfig, Gemma4SlotFactory,
    MetalResidentGemma4Session, compute_gemma4_inv_freqs_f32, validate_gemma4_upload,
};
use tensvode_metal_kernels::{
    MetalPsoCache, MetalResidentDecodeSession, ResidentKvFormat, ResidentLayerWeightsRef,
    ResidentSessionOptions, ResidentTransformerSpec, ResidentWeightPrecision,
};
pub use tensvode_metal_kernels::{gpu_matmul_f32, gpu_rmsnorm_f32};
use tensvode_metal_matmul::metal_reference_matmul_f32;
use tensvode_metal_planner::select_verified_gemm_pso;

#[derive(Clone, Debug)]
pub struct MetalBackendHandle {
    profile: MetalDeviceProfile,
    axes: OrthogonalCapabilityAxes,
    pso_cache: MetalPsoCache,
    allow_host_simulation: bool,
}

impl Default for MetalBackendHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl MetalBackendHandle {
    /// Probes native Apple GPU runtime state (`runtime_driver_ready` is `false` on non-Apple targets).
    #[must_use]
    pub fn new() -> Self {
        let feature_on = cfg!(any(feature = "metal", feature = "metal-sdk"));
        if let Ok(hw_profile) = probe_native_metal_profile() {
            return Self {
                profile: hw_profile,
                axes: OrthogonalCapabilityAxes {
                    compile_feature_enabled: feature_on,
                    runtime_driver_ready: true,
                    calibration_cache_valid: false,
                    maturity_tier: CapabilityMaturityTier::HardwareMeasured,
                },
                pso_cache: MetalPsoCache::new(),
                allow_host_simulation: false,
            };
        }
        let profile =
            MetalDeviceProfile::simulated_apple_silicon(AppleGpuFamily::Apple9M3, 16, "host-probe");
        Self {
            profile,
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: feature_on,
                runtime_driver_ready: false,
                calibration_cache_valid: false,
                maturity_tier: CapabilityMaturityTier::Compilable,
            },
            pso_cache: MetalPsoCache::new(),
            allow_host_simulation: false,
        }
    }

    /// Explicit host-simulation constructor allowing CI on Linux/x86_64 to test the full PSO planner & tile engine.
    #[must_use]
    pub fn new_simulated_for_ci(family: AppleGpuFamily, memory_gib: usize, os_build: &str) -> Self {
        Self {
            profile: MetalDeviceProfile::simulated_apple_silicon(family, memory_gib, os_build),
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: true,
                calibration_cache_valid: false,
                maturity_tier: CapabilityMaturityTier::CorrectnessVerified,
            },
            pso_cache: MetalPsoCache::new(),
            allow_host_simulation: true,
        }
    }

    #[must_use]
    pub const fn descriptor(&self) -> &DeviceDescriptor {
        &self.profile.descriptor
    }

    #[must_use]
    pub const fn device_profile(&self) -> &MetalDeviceProfile {
        &self.profile
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    #[must_use]
    pub const fn pso_cache(&self) -> &MetalPsoCache {
        &self.pso_cache
    }

    /// Creates a live Apple Silicon Metal FP32 LoRA forward/backward/AdamW training session (`TV-18`).
    pub fn create_train_backward_session(&self) -> CoreResult<MetalTrainBackwardSession> {
        if self.allow_host_simulation {
            return Err(CoreError::Unsupported(
                "Metal training backward session requires live Apple Silicon Metal GPU (host simulation rejected)",
            ));
        }
        MetalTrainBackwardSession::new()
    }

    fn ensure_ready(&self) -> CoreResult<()> {
        if self.axes.is_executable() || self.allow_host_simulation {
            Ok(())
        } else {
            Err(CoreError::Unsupported(
                "Metal backend is not available on non-Apple target or without active Metal framework",
            ))
        }
    }
}

struct MetalResidentSessionAdapter(MetalResidentDecodeSession);

impl ResidentDecodeSession for MetalResidentSessionAdapter {
    fn reset_kv(&mut self) {
        self.0.reset_kv();
    }

    fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
        self.0.step_token_logits(token_id, pos)
    }

    fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
        self.0.step_token_argmax(token_id, pos)
    }

    fn step_batch_logits(&mut self, token_ids: &[u32], start_pos: usize) -> CoreResult<Vec<f32>> {
        self.0.step_batch_logits(token_ids, start_pos)
    }

    fn prefill_tokens(&mut self, token_ids: &[u32], start_pos: usize) -> CoreResult<()> {
        self.0.prefill_tokens(token_ids, start_pos)
    }

    fn prefill_final_norm_hidden(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
    ) -> CoreResult<Option<Vec<f32>>> {
        self.0
            .prefill_final_norm_hidden(token_ids, start_pos)
            .map(Some)
    }

    fn score_sequence_logprob(
        &mut self,
        token_ids: &[u32],
        response_start_pos: usize,
    ) -> CoreResult<Option<f64>> {
        self.0
            .score_sequence_logprob(token_ids, response_start_pos)
            .map(Some)
    }
}

impl ComputeBackend for MetalBackendHandle {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.profile.descriptor
    }

    fn supports_op(&self, _op: LogicalOpKind, dtype: DType, backward: bool) -> bool {
        if !self.axes.is_executable() && !self.allow_host_simulation {
            return false;
        }
        if backward {
            return !self.allow_host_simulation
                && cfg!(all(
                    any(target_os = "macos", target_os = "ios"),
                    feature = "metal"
                ))
                && dtype == DType::FP32;
        }
        self.profile.descriptor.supports_dtype(dtype)
    }

    fn matmul_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        self.ensure_ready()?;
        ctx.notify_op(LogicalOpKind::MatMul, &[1, 2], 3)?;
        let _plan = select_verified_gemm_pso(
            &self.profile,
            &self.pso_cache,
            m.max(1) as u32,
            k.max(1) as u32,
            n.max(1) as u32,
            16,
            None,
        )?;
        if !self.allow_host_simulation
            && cfg!(all(
                any(target_os = "macos", target_os = "ios"),
                feature = "metal"
            ))
        {
            return gpu_matmul_f32(a, b, m, k, n);
        }
        metal_reference_matmul_f32(a, b, m, k, n)
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        self.ensure_ready()?;
        ctx.notify_op(LogicalOpKind::RmsNorm, &[1, 2], 3)?;
        if !self.allow_host_simulation
            && cfg!(all(
                any(target_os = "macos", target_os = "ios"),
                feature = "metal"
            ))
        {
            return gpu_rmsnorm_f32(x, weight, eps, hidden);
        }
        let zeros = vec![0.0_f32; x.len()];
        let (_, normed) = metal_fused_residual_rmsnorm_f32(x, &zeros, weight, eps, hidden)?;
        Ok(normed)
    }

    fn create_resident_decode_session(
        &self,
        spec: &BackendResidentSpec,
        embed_table: &[f32],
        layers: &[BackendResidentLayerWeights<'_>],
        final_norm: &[f32],
        lm_head_w: &[f32],
    ) -> CoreResult<Option<Box<dyn ResidentDecodeSession>>> {
        if self.allow_host_simulation
            || !cfg!(all(
                any(target_os = "macos", target_os = "ios"),
                feature = "metal"
            ))
            || !self.axes.is_executable()
        {
            return Ok(None);
        }
        let metal_spec = ResidentTransformerSpec {
            vocab_size: spec.vocab_size,
            hidden_dim: spec.hidden_dim,
            num_layers: spec.num_layers,
            num_q_heads: spec.num_q_heads,
            num_kv_heads: spec.num_kv_heads,
            head_dim: spec.head_dim,
            ffn_dim: spec.ffn_dim,
            max_seq_len: spec.max_seq_len,
            rms_eps: spec.rms_eps,
            rope_theta: spec.rope_theta,
        };
        let metal_layers: Vec<ResidentLayerWeightsRef<'_>> = layers
            .iter()
            .map(|layer| ResidentLayerWeightsRef {
                attn_norm: layer.attn_norm,
                q_w: layer.q_w,
                k_w: layer.k_w,
                v_w: layer.v_w,
                o_w: layer.o_w,
                q_bias: layer.q_bias,
                k_bias: layer.k_bias,
                v_bias: layer.v_bias,
                ffn_norm: layer.ffn_norm,
                gate_w: layer.gate_w,
                up_w: layer.up_w,
                down_w: layer.down_w,
            })
            .collect();
        let weight_precision = match std::env::var("TV_METAL_QUANT")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "q4" | "q4_0" => ResidentWeightPrecision::Q4_0,
            _ => ResidentWeightPrecision::Fp16,
        };
        let kv_format = match std::env::var("TV_METAL_KV_INT8")
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "1" | "true" | "yes" | "int8" => ResidentKvFormat::Int8,
            _ => ResidentKvFormat::Fp16,
        };
        let options = ResidentSessionOptions {
            weight_precision,
            kv_format,
        };
        let session = MetalResidentDecodeSession::new_with_options(
            metal_spec,
            embed_table,
            &metal_layers,
            final_norm,
            lm_head_w,
            options,
        )?;
        Ok(Some(Box::new(MetalResidentSessionAdapter(session))))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn non_apple_default_returns_unsupported_while_ci_simulation_executes_pso_pipeline() {
        let native_probe = MetalBackendHandle::new();
        if !cfg!(any(target_os = "macos", target_os = "ios")) {
            let mut ctx = ExecutionContext::eager();
            assert!(matches!(
                native_probe.matmul_f32(&[1.0], &[1.0], 1, 1, 1, &mut ctx),
                Err(CoreError::Unsupported(_))
            ));
        }

        let sim = MetalBackendHandle::new_simulated_for_ci(AppleGpuFamily::Apple9M4, 24, "24D60");
        let mut ctx = ExecutionContext::eager();
        let out = sim
            .matmul_f32(&[2.0, 3.0], &[4.0, 5.0], 1, 2, 1, &mut ctx)
            .unwrap();
        assert_eq!(out, vec![23.0]);
        assert_eq!(sim.pso_cache().cached_count(), 1);
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn apple_silicon_metal_gpu_matmul_and_rmsnorm_match_fp64_reference() {
        let backend = MetalBackendHandle::new();
        assert!(backend.capability_axes().is_executable());
        assert!(!backend.allow_host_simulation);

        let mut ctx = ExecutionContext::eager();

        for (m, k, n) in [(16_usize, 32_usize, 24_usize), (64, 128, 64)] {
            let a: Vec<f32> = (0..(m * k))
                .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.03125)
                .collect();
            let b: Vec<f32> = (0..(k * n))
                .map(|i| (((i * 53 + 7) % 89) as f32 - 44.0) * 0.03125)
                .collect();

            let gpu_out = backend.matmul_f32(&a, &b, m, k, n, &mut ctx).unwrap();
            assert_eq!(gpu_out.len(), m * n);

            let mut max_abs_err = 0.0_f64;
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    for p in 0..k {
                        acc += f64::from(a[r * k + p]) * f64::from(b[p * n + c]);
                    }
                    let err = (f64::from(gpu_out[r * n + c]) - acc).abs();
                    if err > max_abs_err {
                        max_abs_err = err;
                    }
                }
            }
            assert!(
                max_abs_err < 1e-4,
                "Metal GPU matmul ({m}x{k} * {k}x{n}) max_abs_err={max_abs_err} exceeded 1e-4"
            );
        }

        let rows = 8_usize;
        let hidden = 128_usize;
        let eps = 1e-5_f32;
        let x: Vec<f32> = (0..(rows * hidden))
            .map(|i| (((i * 29 + 3) % 101) as f32 - 50.0) * 0.05)
            .collect();
        let weight: Vec<f32> = (0..hidden)
            .map(|i| 0.5 + (((i * 17 + 5) % 41) as f32) * 0.025)
            .collect();

        let gpu_norm = backend
            .rmsnorm_f32(&x, &weight, eps, hidden, &mut ctx)
            .unwrap();
        assert_eq!(gpu_norm.len(), rows * hidden);

        let mut max_norm_err = 0.0_f64;
        for r in 0..rows {
            let base = r * hidden;
            let mean_sq = x[base..(base + hidden)]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / (hidden as f64);
            let inv_rms = 1.0_f64 / (mean_sq + f64::from(eps)).sqrt();
            for c in 0..hidden {
                let expected = f64::from(x[base + c]) * inv_rms * f64::from(weight[c]);
                let err = (f64::from(gpu_norm[base + c]) - expected).abs();
                if err > max_norm_err {
                    max_norm_err = err;
                }
            }
        }
        assert!(
            max_norm_err < 1e-4,
            "Metal GPU rmsnorm ({rows}x{hidden}) max_abs_err={max_norm_err} exceeded 1e-4"
        );
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn apple_silicon_resident_decode_session_matches_cpu_reference() {
        let backend = MetalBackendHandle::new();
        assert!(backend.capability_axes().is_executable());

        let spec = BackendResidentSpec {
            vocab_size: 48,
            hidden_dim: 32,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            ffn_dim: 64,
            max_seq_len: 16,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
        };
        let q_dim = spec.num_q_heads * spec.head_dim;
        let kv_dim = spec.num_kv_heads * spec.head_dim;

        let make_weights = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let v = ((i * 37 + seed * 17 + 13) % 97) as f32 - 48.0;
                    v * scale
                })
                .collect()
        };

        let embed_table = make_weights(spec.vocab_size * spec.hidden_dim, 1, 0.005);
        let final_norm: Vec<f32> = (0..spec.hidden_dim)
            .map(|i| 0.8 + ((i * 7) % 19) as f32 * 0.02)
            .collect();
        let lm_head_w = make_weights(spec.hidden_dim * spec.vocab_size, 2, 0.005);

        struct OwnedLayer {
            attn_norm: Vec<f32>,
            q_w: Vec<f32>,
            k_w: Vec<f32>,
            v_w: Vec<f32>,
            o_w: Vec<f32>,
            q_bias: Vec<f32>,
            k_bias: Vec<f32>,
            v_bias: Vec<f32>,
            ffn_norm: Vec<f32>,
            gate_w: Vec<f32>,
            up_w: Vec<f32>,
            down_w: Vec<f32>,
        }

        let owned_layers: Vec<OwnedLayer> = (0..spec.num_layers)
            .map(|l| OwnedLayer {
                attn_norm: (0..spec.hidden_dim)
                    .map(|i| 0.75 + (((i + l * 5) * 11) % 23) as f32 * 0.02)
                    .collect(),
                q_w: make_weights(spec.hidden_dim * q_dim, 10 + l * 10, 0.005),
                k_w: make_weights(spec.hidden_dim * kv_dim, 11 + l * 10, 0.005),
                v_w: make_weights(spec.hidden_dim * kv_dim, 12 + l * 10, 0.005),
                o_w: make_weights(q_dim * spec.hidden_dim, 13 + l * 10, 0.005),
                q_bias: make_weights(q_dim, 14 + l * 10, 0.003),
                k_bias: make_weights(kv_dim, 15 + l * 10, 0.003),
                v_bias: make_weights(kv_dim, 16 + l * 10, 0.003),
                ffn_norm: (0..spec.hidden_dim)
                    .map(|i| 0.8 + (((i + l * 3) * 13) % 17) as f32 * 0.02)
                    .collect(),
                gate_w: make_weights(spec.hidden_dim * spec.ffn_dim, 17 + l * 10, 0.005),
                up_w: make_weights(spec.hidden_dim * spec.ffn_dim, 18 + l * 10, 0.005),
                down_w: make_weights(spec.ffn_dim * spec.hidden_dim, 19 + l * 10, 0.005),
            })
            .collect();

        let layer_refs: Vec<BackendResidentLayerWeights<'_>> = owned_layers
            .iter()
            .map(|l| BackendResidentLayerWeights {
                attn_norm: &l.attn_norm,
                q_w: &l.q_w,
                k_w: &l.k_w,
                v_w: &l.v_w,
                o_w: &l.o_w,
                q_bias: Some(&l.q_bias),
                k_bias: Some(&l.k_bias),
                v_bias: Some(&l.v_bias),
                ffn_norm: &l.ffn_norm,
                gate_w: &l.gate_w,
                up_w: &l.up_w,
                down_w: &l.down_w,
            })
            .collect();

        let mut session = backend
            .create_resident_decode_session(
                &spec,
                &embed_table,
                &layer_refs,
                &final_norm,
                &lm_head_w,
            )
            .unwrap()
            .unwrap();

        let cpu_rmsnorm = |x: &[f32], w: &[f32], eps: f32| -> Vec<f32> {
            let mean_sq =
                x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / (x.len() as f64);
            let inv_rms = 1.0_f64 / (mean_sq + f64::from(eps)).sqrt();
            x.iter()
                .zip(w.iter())
                .map(|(&xv, &wv)| (f64::from(xv) * inv_rms * f64::from(wv)) as f32)
                .collect()
        };
        let cpu_matvec =
            |x: &[f32], w: &[f32], k: usize, n: usize, bias: Option<&[f32]>| -> Vec<f32> {
                let mut out = vec![0.0_f32; n];
                for col in 0..n {
                    let mut acc = 0.0_f64;
                    for r in 0..k {
                        acc += f64::from(x[r]) * f64::from(w[r * n + col]);
                    }
                    if let Some(b) = bias {
                        acc += f64::from(b[col]);
                    }
                    out[col] = acc as f32;
                }
                out
            };
        let cpu_rope =
            |vec: &mut [f32], num_heads: usize, head_dim: usize, pos: usize, theta: f32| {
                let half = head_dim / 2;
                for h in 0..num_heads {
                    let base = h * head_dim;
                    for i in 0..half {
                        let inv_freq = f64::from(theta).powf(-((2 * i) as f64) / (head_dim as f64));
                        let angle = (pos as f64) * inv_freq;
                        let cs = angle.cos();
                        let sn = angle.sin();
                        let x0 = f64::from(vec[base + i]);
                        let x1 = f64::from(vec[base + half + i]);
                        vec[base + i] = (x0 * cs - x1 * sn) as f32;
                        vec[base + half + i] = (x1 * cs + x0 * sn) as f32;
                    }
                }
            };

        let tokens = [3_u32, 17, 29, 5];
        let mut cpu_k_cache = vec![Vec::<Vec<f32>>::new(); spec.num_layers];
        let mut cpu_v_cache = vec![Vec::<Vec<f32>>::new(); spec.num_layers];
        let mut expected_argmaxes = Vec::with_capacity(tokens.len());

        for (pos, &tok) in tokens.iter().enumerate() {
            let emb_start = (tok as usize) * spec.hidden_dim;
            let mut hidden = embed_table[emb_start..emb_start + spec.hidden_dim].to_vec();

            for (layer_idx, layer) in owned_layers.iter().enumerate() {
                let normed = cpu_rmsnorm(&hidden, &layer.attn_norm, spec.rms_eps);
                let mut q = cpu_matvec(
                    &normed,
                    &layer.q_w,
                    spec.hidden_dim,
                    q_dim,
                    Some(&layer.q_bias),
                );
                let mut k = cpu_matvec(
                    &normed,
                    &layer.k_w,
                    spec.hidden_dim,
                    kv_dim,
                    Some(&layer.k_bias),
                );
                let v = cpu_matvec(
                    &normed,
                    &layer.v_w,
                    spec.hidden_dim,
                    kv_dim,
                    Some(&layer.v_bias),
                );

                cpu_rope(
                    &mut q,
                    spec.num_q_heads,
                    spec.head_dim,
                    pos,
                    spec.rope_theta,
                );
                cpu_rope(
                    &mut k,
                    spec.num_kv_heads,
                    spec.head_dim,
                    pos,
                    spec.rope_theta,
                );
                cpu_k_cache[layer_idx].push(k);
                cpu_v_cache[layer_idx].push(v);

                let gqa_ratio = spec.num_q_heads / spec.num_kv_heads;
                let scale = 1.0_f64 / (spec.head_dim as f64).sqrt();
                let mut attn_out = vec![0.0_f32; q_dim];
                for qh in 0..spec.num_q_heads {
                    let kvh = qh / gqa_ratio;
                    let q_slice = &q[qh * spec.head_dim..(qh + 1) * spec.head_dim];
                    let mut scores = Vec::with_capacity(pos + 1);
                    let mut max_s = f64::NEG_INFINITY;
                    for k_entry in &cpu_k_cache[layer_idx][..=pos] {
                        let k_slice = &k_entry[kvh * spec.head_dim..(kvh + 1) * spec.head_dim];
                        let dot: f64 = q_slice
                            .iter()
                            .zip(k_slice.iter())
                            .map(|(&qv, &kv)| f64::from(qv) * f64::from(kv))
                            .sum();
                        let s = dot * scale;
                        if s > max_s {
                            max_s = s;
                        }
                        scores.push(s);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - max_s).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for d in 0..spec.head_dim {
                        let mut acc = 0.0_f64;
                        for (t, &e) in exps.iter().enumerate() {
                            let vv = cpu_v_cache[layer_idx][t][kvh * spec.head_dim + d];
                            acc += (e / denom) * f64::from(vv);
                        }
                        attn_out[qh * spec.head_dim + d] = acc as f32;
                    }
                }

                let o_proj = cpu_matvec(&attn_out, &layer.o_w, q_dim, spec.hidden_dim, None);
                for (h, &o) in hidden.iter_mut().zip(o_proj.iter()) {
                    *h += o;
                }

                let ffn_normed = cpu_rmsnorm(&hidden, &layer.ffn_norm, spec.rms_eps);
                let gate = cpu_matvec(
                    &ffn_normed,
                    &layer.gate_w,
                    spec.hidden_dim,
                    spec.ffn_dim,
                    None,
                );
                let up = cpu_matvec(
                    &ffn_normed,
                    &layer.up_w,
                    spec.hidden_dim,
                    spec.ffn_dim,
                    None,
                );
                let act: Vec<f32> = gate
                    .iter()
                    .zip(up.iter())
                    .map(|(&g, &u)| {
                        let silu = f64::from(g) / (1.0 + (-f64::from(g)).exp());
                        (silu * f64::from(u)) as f32
                    })
                    .collect();
                let down = cpu_matvec(&act, &layer.down_w, spec.ffn_dim, spec.hidden_dim, None);
                for (h, &d) in hidden.iter_mut().zip(down.iter()) {
                    *h += d;
                }
            }

            let final_h = cpu_rmsnorm(&hidden, &final_norm, spec.rms_eps);
            let cpu_logits =
                cpu_matvec(&final_h, &lm_head_w, spec.hidden_dim, spec.vocab_size, None);
            let gpu_logits = session.step_token_logits(tok, pos).unwrap();
            assert_eq!(gpu_logits.len(), spec.vocab_size);

            let max_err = cpu_logits
                .iter()
                .zip(gpu_logits.iter())
                .map(|(&c, &g)| (f64::from(c) - f64::from(g)).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 2e-2,
                "resident decode logits at pos={pos} diverged: max_err={max_err}"
            );

            let mut best_id = 0_u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in cpu_logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = idx as u32;
                }
            }
            expected_argmaxes.push(best_id);
        }

        session.reset_kv();
        for (pos, (&tok, &expected_id)) in tokens.iter().zip(expected_argmaxes.iter()).enumerate() {
            let gpu_id = session.step_token_argmax(tok, pos).unwrap();
            assert_eq!(
                gpu_id, expected_id,
                "resident decode argmax mismatch at pos={pos}"
            );
        }
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn apple_silicon_qwen4_moe_partial_rope_and_deltanet_match_cpu_reference() {
        use tensvode_metal_kernels::pack_f32_to_q4_0_rowmajor;

        // 1. Sparse Top-K Q4_0 MoE GEMV: 64 experts, top_k = 8, in_dim = 128, out_dim = 256.
        let num_experts = 64_usize;
        let in_dim = 128_usize;
        let out_dim = 256_usize;
        let expert_ids: [u32; 8] = [3, 11, 19, 27, 34, 42, 55, 61];
        let expert_weights: [f32; 8] = [0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];
        let x: Vec<f32> = (0..in_dim)
            .map(|i| (((i * 31 + 7) % 89) as f32 - 44.0) * 0.025)
            .collect();

        let blocks_per_row = in_dim.div_ceil(32);
        let expert_bytes = out_dim * blocks_per_row * 18;
        let mut q4_slab = Vec::with_capacity(num_experts * expert_bytes);
        for e in 0..num_experts {
            let w_f32: Vec<f32> = (0..(in_dim * out_dim))
                .map(|i| (((i * 23 + e * 41 + 5) % 97) as f32 - 48.0) * 0.015)
                .collect();
            let packed = pack_f32_to_q4_0_rowmajor(&w_f32, in_dim, out_dim);
            assert_eq!(packed.len(), expert_bytes);
            q4_slab.extend_from_slice(&packed);
        }

        let gpu_moe = gpu_q4_0_moe_top_k_gemv(
            &x,
            &q4_slab,
            num_experts,
            &expert_ids,
            &expert_weights,
            in_dim,
            out_dim,
        )
        .unwrap();
        assert_eq!(gpu_moe.len(), out_dim);

        let f16_to_f32 = |bits: u16| -> f32 {
            let sign = u32::from(bits & 0x8000) << 16;
            let exp = u32::from((bits >> 10) & 0x1F);
            let mant = u32::from(bits & 0x03FF);
            if exp == 0 {
                if mant == 0 {
                    return f32::from_bits(sign);
                }
                let mut m = mant;
                let mut e = -14_i32;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
            }
            if exp == 31 {
                let f32_mant = if mant == 0 {
                    0
                } else {
                    (mant << 13) | 0x0040_0000
                };
                return f32::from_bits(sign | 0x7F80_0000 | f32_mant);
            }
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        };

        let mut cpu_moe = vec![0.0_f64; out_dim];
        for (&eid, &ew) in expert_ids.iter().zip(expert_weights.iter()) {
            let expert_base = (eid as usize) * expert_bytes;
            for (col, slot) in cpu_moe.iter_mut().enumerate() {
                let row_base = expert_base + col * blocks_per_row * 18;
                let mut acc = 0.0_f64;
                for b in 0..blocks_per_row {
                    let blk = &q4_slab[row_base + b * 18..row_base + (b + 1) * 18];
                    let d = f64::from(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                    let mut sub = 0.0_f64;
                    for j in 0..16 {
                        let q = blk[2 + j];
                        let w_lo = f64::from((q & 0x0F) as i32 - 8);
                        let w_hi = f64::from((q >> 4) as i32 - 8);
                        sub += w_lo * f64::from(x[b * 32 + j]);
                        sub += w_hi * f64::from(x[b * 32 + j + 16]);
                    }
                    acc += d * sub;
                }
                *slot += f64::from(ew) * acc;
            }
        }
        let max_moe_err = gpu_moe
            .iter()
            .zip(cpu_moe.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_moe_err < 1e-3,
            "gpu_q4_0_moe_top_k_gemv max_abs_err={max_moe_err} exceeded 1e-3"
        );

        // 2. Partial RoPE (head_dim = 256, partial_rotary_factor = 0.25 -> rotary_dim = 64)
        // in both NeoX half-split and interleaved modes.
        let positions: [u32; 3] = [0, 7, 129];
        let num_heads = 4_usize;
        let head_dim = 256_usize;
        let rope_theta = 1_000_000.0_f32;
        let partial_rotary_factor = 0.25_f32;
        let rotary_dim = ((head_dim as f32 * partial_rotary_factor).floor() as usize) & !1_usize;
        assert_eq!(rotary_dim, 64);

        let rope_in: Vec<f32> = (0..(positions.len() * num_heads * head_dim))
            .map(|i| (((i * 43 + 13) % 101) as f32 - 50.0) * 0.03)
            .collect();

        for interleaved in [false, true] {
            let gpu_rope = gpu_partial_rope_f32(
                &rope_in,
                &positions,
                num_heads,
                head_dim,
                rope_theta,
                partial_rotary_factor,
                interleaved,
            )
            .unwrap();
            assert_eq!(gpu_rope.len(), rope_in.len());

            let mut cpu_rope = rope_in.clone();
            let half = rotary_dim / 2;
            for (t_idx, &pos) in positions.iter().enumerate() {
                for h in 0..num_heads {
                    let base = (t_idx * num_heads + h) * head_dim;
                    for i in 0..half {
                        let inv_freq =
                            f64::from(rope_theta).powf(-((2 * i) as f64) / (rotary_dim as f64));
                        let angle = f64::from(pos) * inv_freq;
                        let cs = angle.cos();
                        let sn = angle.sin();
                        if !interleaved {
                            let x0 = f64::from(rope_in[base + i]);
                            let x1 = f64::from(rope_in[base + half + i]);
                            cpu_rope[base + i] = (x0 * cs - x1 * sn) as f32;
                            cpu_rope[base + half + i] = (x1 * cs + x0 * sn) as f32;
                        } else {
                            let x0 = f64::from(rope_in[base + 2 * i]);
                            let x1 = f64::from(rope_in[base + 2 * i + 1]);
                            cpu_rope[base + 2 * i] = (x0 * cs - x1 * sn) as f32;
                            cpu_rope[base + 2 * i + 1] = (x0 * sn + x1 * cs) as f32;
                        }
                    }
                }
            }

            let max_rope_err = gpu_rope
                .iter()
                .zip(cpu_rope.iter())
                .map(|(&g, &c)| (f64::from(g) - f64::from(c)).abs())
                .fold(0.0_f64, f64::max);
            // Apple8 (M2 Max) Metal fast-math FP32 pow/sin/cos SFU differs from FP64 CPU by ~1.6e-5.
            assert!(
                max_rope_err < 5e-5,
                "gpu_partial_rope_f32 (interleaved={interleaved}) max_abs_err={max_rope_err} exceeded 5e-5"
            );
        }

        // 3. Gated DeltaNet FP32 matrix recurrence (num_k_heads = 4, num_v_heads = 8, k_dim = 32, v_dim = 32).
        let num_k_heads = 4_usize;
        let num_v_heads = 8_usize;
        let k_dim = 32_usize;
        let v_dim = 32_usize;
        let group_size = num_v_heads / num_k_heads;

        let q: Vec<f32> = (0..(num_k_heads * k_dim))
            .map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let k: Vec<f32> = (0..(num_k_heads * k_dim))
            .map(|i| (((i * 29 + 11) % 71) as f32 - 35.0) * 0.02)
            .collect();
        let v: Vec<f32> = (0..(num_v_heads * v_dim))
            .map(|i| (((i * 37 + 5) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let g: Vec<f32> = (0..(num_v_heads * v_dim))
            .map(|i| (((i * 17 + 9) % 61) as f32 - 30.0) * 0.05)
            .collect();
        let alpha: Vec<f32> = (0..num_v_heads).map(|h| 0.80 + (h as f32) * 0.02).collect();
        let beta: Vec<f32> = (0..num_v_heads).map(|h| 0.15 + (h as f32) * 0.03).collect();
        let init_state: Vec<f32> = (0..(num_v_heads * k_dim * v_dim))
            .map(|i| (((i * 47 + 13) % 97) as f32 - 48.0) * 0.01)
            .collect();

        let mut gpu_state = init_state.clone();
        let gpu_y = gpu_gated_deltanet_step_f32(
            &q,
            &k,
            &v,
            &g,
            &alpha,
            &beta,
            &mut gpu_state,
            num_k_heads,
            num_v_heads,
            k_dim,
            v_dim,
        )
        .unwrap();
        assert_eq!(gpu_y.len(), num_v_heads * v_dim);

        let mut cpu_state: Vec<f64> = init_state.iter().map(|&x| f64::from(x)).collect();
        let mut cpu_y = vec![0.0_f64; num_v_heads * v_dim];
        for h in 0..num_v_heads {
            let kh = h / group_size;
            let q_base = kh * k_dim;
            let k_base = kh * k_dim;
            let s_base = h * k_dim * v_dim;
            for j in 0..v_dim {
                let mut pred = 0.0_f64;
                for i in 0..k_dim {
                    pred += cpu_state[s_base + i * v_dim + j] * f64::from(k[k_base + i]);
                }
                let vj_idx = h * v_dim + j;
                let delta = f64::from(beta[h]) * (f64::from(v[vj_idx]) - pred);
                let mut out_acc = 0.0_f64;
                for i in 0..k_dim {
                    let s_idx = s_base + i * v_dim + j;
                    let s_new =
                        f64::from(alpha[h]) * cpu_state[s_idx] + delta * f64::from(k[k_base + i]);
                    cpu_state[s_idx] = s_new;
                    out_acc += s_new * f64::from(q[q_base + i]);
                }
                let gate = 1.0_f64 / (1.0_f64 + (-f64::from(g[vj_idx])).exp());
                cpu_y[vj_idx] = gate * out_acc;
            }
        }

        let max_y_err = gpu_y
            .iter()
            .zip(cpu_y.iter())
            .map(|(&gv, &cv)| (f64::from(gv) - cv).abs())
            .fold(0.0_f64, f64::max);
        let max_state_err = gpu_state
            .iter()
            .zip(cpu_state.iter())
            .map(|(&gs, &cs)| (f64::from(gs) - cs).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_y_err < 1e-4,
            "gpu_gated_deltanet_step_f32 output max_abs_err={max_y_err} exceeded 1e-4"
        );
        assert!(
            max_state_err < 1e-4,
            "gpu_gated_deltanet_step_f32 state max_abs_err={max_state_err} exceeded 1e-4"
        );
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn apple_silicon_kquant_q8_q4k_q5k_q6k_and_moe_match_ggml_cpu_reference() {
        fn f32_to_f16_le(value: f32) -> [u8; 2] {
            let bits = value.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32;
            let mant = bits & 0x007F_FFFF;
            let h: u16 = if exp == 0xFF {
                if mant == 0 {
                    sign | 0x7C00
                } else {
                    sign | 0x7C00 | ((mant >> 13) as u16).max(1)
                }
            } else {
                let new_exp = exp - 127 + 15;
                if new_exp >= 31 {
                    sign | 0x7C00
                } else if new_exp <= 0 {
                    if new_exp < -10 {
                        sign
                    } else {
                        let m = mant | 0x0080_0000;
                        let shift = (14 - new_exp) as u32;
                        let half = 1_u32 << (shift - 1);
                        let mut sub = m >> shift;
                        let rem = m & ((1_u32 << shift) - 1);
                        if rem > half || (rem == half && (sub & 1) != 0) {
                            sub += 1;
                        }
                        sign | (sub as u16)
                    }
                } else {
                    let half = 0x0000_1000_u32;
                    let rem = mant & 0x0000_1FFF;
                    let mut rm = mant >> 13;
                    if rem > half || (rem == half && (rm & 1) != 0) {
                        rm += 1;
                        if rm == 0x0400 {
                            let inc = (new_exp + 1) as u16;
                            if inc >= 31 {
                                sign | 0x7C00
                            } else {
                                sign | (inc << 10)
                            }
                        } else {
                            sign | ((new_exp as u16) << 10) | (rm as u16)
                        }
                    } else {
                        sign | ((new_exp as u16) << 10) | (rm as u16)
                    }
                }
            };
            h.to_le_bytes()
        }

        fn f16_le_to_f64(bytes: &[u8]) -> f64 {
            let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
            let sign = u32::from(bits & 0x8000) << 16;
            let exp = u32::from((bits >> 10) & 0x1F);
            let mant = u32::from(bits & 0x03FF);
            let f = if exp == 0 {
                if mant == 0 {
                    f32::from_bits(sign)
                } else {
                    let mut m = mant;
                    let mut e = -14_i32;
                    while (m & 0x0400) == 0 {
                        m <<= 1;
                        e -= 1;
                    }
                    m &= 0x03FF;
                    let f32_exp = ((e + 127) as u32) << 23;
                    f32::from_bits(sign | f32_exp | (m << 13))
                }
            } else if exp == 31 {
                let f32_mant = if mant == 0 {
                    0
                } else {
                    (mant << 13) | 0x0040_0000
                };
                f32::from_bits(sign | 0x7F80_0000 | f32_mant)
            } else {
                let f32_exp = (exp + 112) << 23;
                f32::from_bits(sign | f32_exp | (mant << 13))
            };
            f64::from(f)
        }

        fn get_scale_min_k4_cpu(j: usize, scales: &[u8]) -> (u8, u8) {
            if j < 4 {
                (scales[j] & 63, scales[j + 4] & 63)
            } else {
                (
                    (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
                    (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                )
            }
        }

        fn dequant_q5_k_block_cpu(blk: &[u8], out: &mut [f64; 256]) {
            let d = f16_le_to_f64(&blk[0..2]);
            let dmin = f16_le_to_f64(&blk[2..4]);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            for chunk in 0..4 {
                let (sc0, m0) = get_scale_min_k4_cpu(chunk * 2, scales);
                let (sc1, m1) = get_scale_min_k4_cpu(chunk * 2 + 1, scales);
                let d1 = d * f64::from(sc0);
                let min1 = dmin * f64::from(m0);
                let d2 = d * f64::from(sc1);
                let min2 = dmin * f64::from(m1);
                let u1 = 1_u8 << (chunk * 2);
                let u2 = u1 << 1;
                for l in 0..32 {
                    let q = qs[chunk * 32 + l];
                    let q_lo = u32::from(q & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                    let q_hi = u32::from(q >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                    out[chunk * 64 + l] = d1 * f64::from(q_lo) - min1;
                    out[chunk * 64 + 32 + l] = d2 * f64::from(q_hi) - min2;
                }
            }
        }

        fn build_synthetic_q5_k_block(seed: usize) -> [u8; 176] {
            let mut blk = [0_u8; 176];
            let d = 0.002 + ((seed % 19) as f32) * 0.0005;
            let dmin = 0.0015 + ((seed % 13) as f32) * 0.0004;
            blk[0..2].copy_from_slice(&f32_to_f16_le(d));
            blk[2..4].copy_from_slice(&f32_to_f16_le(dmin));
            for i in 0..12 {
                blk[4 + i] = ((seed.wrapping_mul(31) + i.wrapping_mul(17) + 5) & 0xFF) as u8;
            }
            for i in 0..32 {
                blk[16 + i] = ((seed.wrapping_mul(43) + i.wrapping_mul(29) + 11) & 0xFF) as u8;
            }
            for i in 0..128 {
                blk[48 + i] = ((seed.wrapping_mul(67) + i.wrapping_mul(13) + 7) & 0xFF) as u8;
            }
            blk
        }

        let in_dim = 512_usize;
        let out_dim = 128_usize;
        let x: Vec<f32> = (0..in_dim)
            .map(|i| (((i * 23 + 7) % 97) as f32 - 48.0) * 0.015)
            .collect();

        // 1. Q8_0 (34 B / 32 weights, 16 blocks per row).
        let q8_blocks = in_dim / 32;
        let mut q8_bytes = vec![0_u8; out_dim * q8_blocks * 34];
        let mut q8_cpu = vec![0.0_f64; out_dim];
        for (row, dst) in q8_cpu.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for b in 0..q8_blocks {
                let seed = row * 37 + b * 11 + 3;
                let off = (row * q8_blocks + b) * 34;
                let d_val = 0.004 + ((seed % 23) as f32) * 0.0007;
                let d_le = f32_to_f16_le(d_val);
                q8_bytes[off..off + 2].copy_from_slice(&d_le);
                let d = f16_le_to_f64(&d_le);
                for j in 0..32 {
                    let q_i8 = (((seed * 19 + j * 7) % 251) as i32 - 125) as i8;
                    q8_bytes[off + 2 + j] = q_i8 as u8;
                    acc += d * f64::from(q_i8) * f64::from(x[b * 32 + j]);
                }
            }
            *dst = acc;
        }
        let q8_gpu = gpu_gemv_q8_0(&x, &q8_bytes, in_dim, out_dim).unwrap();
        let max_q8_err = q8_gpu
            .iter()
            .zip(q8_cpu.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_q8_err < 1e-3,
            "gpu_gemv_q8_0 max_abs_err={max_q8_err} exceeded 1e-3"
        );

        // 2. Q4_K (144 B / 256 weights, 2 super-blocks per row).
        let qk_blocks = in_dim / 256;
        let mut q4k_bytes = vec![0_u8; out_dim * qk_blocks * 144];
        let mut q4k_cpu = vec![0.0_f64; out_dim];
        for (row, dst) in q4k_cpu.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for b in 0..qk_blocks {
                let seed = row * 41 + b * 17 + 5;
                let off = (row * qk_blocks + b) * 144;
                let d_le = f32_to_f16_le(0.0025 + ((seed % 17) as f32) * 0.0006);
                let dmin_le = f32_to_f16_le(0.0018 + ((seed % 11) as f32) * 0.0005);
                q4k_bytes[off..off + 2].copy_from_slice(&d_le);
                q4k_bytes[off + 2..off + 4].copy_from_slice(&dmin_le);
                for i in 0..12 {
                    q4k_bytes[off + 4 + i] = ((seed * 29 + i * 19 + 3) & 0xFF) as u8;
                }
                for i in 0..128 {
                    q4k_bytes[off + 16 + i] = ((seed * 53 + i * 11 + 9) & 0xFF) as u8;
                }
                let d = f16_le_to_f64(&d_le);
                let dmin = f16_le_to_f64(&dmin_le);
                let scales = &q4k_bytes[off + 4..off + 16];
                let qs = &q4k_bytes[off + 16..off + 144];
                for chunk in 0..4 {
                    let (sc0, m0) = get_scale_min_k4_cpu(chunk * 2, scales);
                    let (sc1, m1) = get_scale_min_k4_cpu(chunk * 2 + 1, scales);
                    let d1 = d * f64::from(sc0);
                    let min1 = dmin * f64::from(m0);
                    let d2 = d * f64::from(sc1);
                    let min2 = dmin * f64::from(m1);
                    for l in 0..32 {
                        let q = qs[chunk * 32 + l];
                        let w_lo = d1 * f64::from(q & 0x0F) - min1;
                        let w_hi = d2 * f64::from(q >> 4) - min2;
                        acc += w_lo * f64::from(x[b * 256 + chunk * 64 + l]);
                        acc += w_hi * f64::from(x[b * 256 + chunk * 64 + 32 + l]);
                    }
                }
            }
            *dst = acc;
        }
        let q4k_gpu = gpu_gemv_q4_k(&x, &q4k_bytes, in_dim, out_dim).unwrap();
        let max_q4k_err = q4k_gpu
            .iter()
            .zip(q4k_cpu.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_q4k_err < 1e-3,
            "gpu_gemv_q4_k max_abs_err={max_q4k_err} exceeded 1e-3"
        );

        // 3. Q5_K (176 B / 256 weights, 2 super-blocks per row).
        let mut q5k_bytes = vec![0_u8; out_dim * qk_blocks * 176];
        let mut q5k_cpu = vec![0.0_f64; out_dim];
        let mut tmp_w = [0.0_f64; 256];
        for (row, dst) in q5k_cpu.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for b in 0..qk_blocks {
                let blk = build_synthetic_q5_k_block(row * 59 + b * 23 + 7);
                let off = (row * qk_blocks + b) * 176;
                q5k_bytes[off..off + 176].copy_from_slice(&blk);
                dequant_q5_k_block_cpu(&blk, &mut tmp_w);
                for i in 0..256 {
                    acc += tmp_w[i] * f64::from(x[b * 256 + i]);
                }
            }
            *dst = acc;
        }
        let q5k_gpu = gpu_gemv_q5_k(&x, &q5k_bytes, in_dim, out_dim).unwrap();
        let max_q5k_err = q5k_gpu
            .iter()
            .zip(q5k_cpu.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_q5k_err < 1e-3,
            "gpu_gemv_q5_k max_abs_err={max_q5k_err} exceeded 1e-3"
        );

        // 4. Q6_K (210 B / 256 weights, 2 super-blocks per row).
        let mut q6k_bytes = vec![0_u8; out_dim * qk_blocks * 210];
        let mut q6k_cpu = vec![0.0_f64; out_dim];
        for (row, dst) in q6k_cpu.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for b in 0..qk_blocks {
                let seed = row * 71 + b * 29 + 13;
                let off = (row * qk_blocks + b) * 210;
                for i in 0..128 {
                    q6k_bytes[off + i] = ((seed * 37 + i * 17 + 5) & 0xFF) as u8;
                }
                for i in 0..64 {
                    q6k_bytes[off + 128 + i] = ((seed * 53 + i * 23 + 11) & 0xFF) as u8;
                }
                for i in 0..16 {
                    let sc_i8 = (((seed * 19 + i * 13) % 63) as i32 - 31) as i8;
                    q6k_bytes[off + 192 + i] = sc_i8 as u8;
                }
                let d_le = f32_to_f16_le(0.0012 + ((seed % 19) as f32) * 0.0003);
                q6k_bytes[off + 208..off + 210].copy_from_slice(&d_le);

                let d = f16_le_to_f64(&d_le);
                let ql_all = &q6k_bytes[off..off + 128];
                let qh_all = &q6k_bytes[off + 128..off + 192];
                let sc_all = &q6k_bytes[off + 192..off + 208];
                for half_idx in 0..2 {
                    let ql = &ql_all[half_idx * 64..(half_idx + 1) * 64];
                    let qh = &qh_all[half_idx * 32..(half_idx + 1) * 32];
                    let sc = &sc_all[half_idx * 8..(half_idx + 1) * 8];
                    let h_base = b * 256 + half_idx * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = i32::from((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32;
                        let q2 = i32::from((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        let s0 = f64::from(sc[is] as i8);
                        let s2 = f64::from(sc[is + 2] as i8);
                        let s4 = f64::from(sc[is + 4] as i8);
                        let s6 = f64::from(sc[is + 6] as i8);
                        acc += d * s0 * f64::from(q1) * f64::from(x[h_base + l]);
                        acc += d * s2 * f64::from(q2) * f64::from(x[h_base + l + 32]);
                        acc += d * s4 * f64::from(q3) * f64::from(x[h_base + l + 64]);
                        acc += d * s6 * f64::from(q4) * f64::from(x[h_base + l + 96]);
                    }
                }
            }
            *dst = acc;
        }
        let q6k_gpu = gpu_gemv_q6_k(&x, &q6k_bytes, in_dim, out_dim).unwrap();
        let max_q6k_err = q6k_gpu
            .iter()
            .zip(q6k_cpu.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_q6k_err < 1e-3,
            "gpu_gemv_q6_k max_abs_err={max_q6k_err} exceeded 1e-3"
        );

        // 5. Sparse Top-8 MoE Q5_K GEMV over a 32-expert slab.
        let num_experts = 32_usize;
        let row_bytes = qk_blocks * 176;
        let expert_bytes = out_dim * row_bytes;
        let mut moe_slab = vec![0_u8; num_experts * expert_bytes];
        for e in 0..num_experts {
            for row in 0..out_dim {
                for b in 0..qk_blocks {
                    let blk = build_synthetic_q5_k_block(e * 1009 + row * 31 + b * 17 + 1);
                    let off = e * expert_bytes + row * row_bytes + b * 176;
                    moe_slab[off..off + 176].copy_from_slice(&blk);
                }
            }
        }
        let expert_ids = [1_u32, 4, 7, 11, 15, 19, 24, 30];
        let expert_weights = [0.22_f32, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05];
        let moe_gpu = gpu_moe_top_k_gemv_q5_k(
            &x,
            &moe_slab,
            num_experts,
            &expert_ids,
            &expert_weights,
            in_dim,
            out_dim,
        )
        .unwrap();
        let mut moe_cpu = vec![0.0_f64; out_dim];
        for (&eid, &w_e) in expert_ids.iter().zip(expert_weights.iter()) {
            let e_off = (eid as usize) * expert_bytes;
            for (row, dst) in moe_cpu.iter_mut().enumerate() {
                let mut dot = 0.0_f64;
                for b in 0..qk_blocks {
                    let off = e_off + row * row_bytes + b * 176;
                    dequant_q5_k_block_cpu(&moe_slab[off..off + 176], &mut tmp_w);
                    for i in 0..256 {
                        dot += tmp_w[i] * f64::from(x[b * 256 + i]);
                    }
                }
                *dst += f64::from(w_e) * dot;
            }
        }
        let max_moe_err = moe_gpu
            .iter()
            .zip(moe_cpu.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_moe_err < 1e-3,
            "gpu_moe_top_k_gemv_q5_k max_abs_err={max_moe_err} exceeded 1e-3"
        );
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn apple_silicon_moe_iq4xs_q4k_q6k_and_iq4nl_ple_match_ggml_reference() {
        const KVALUES_IQ4NL_REF: [i8; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];

        fn f32_to_f16_le(v: f32) -> [u8; 2] {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32;
            let mant = bits & 0x007F_FFFF;
            let h = if exp == 0 {
                sign
            } else if exp == 0xFF {
                sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 }
            } else {
                let new_exp = exp - 127 + 15;
                if new_exp >= 31 {
                    sign | 0x7C00
                } else if new_exp <= 0 {
                    sign
                } else {
                    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
                }
            };
            h.to_le_bytes()
        }

        fn f16_le_to_f64(bytes: &[u8]) -> f64 {
            let h = u16::from_le_bytes([bytes[0], bytes[1]]);
            let sign = u32::from(h & 0x8000) << 16;
            let exp = u32::from((h >> 10) & 0x1F);
            let mant = u32::from(h & 0x03FF);
            let f = if exp == 0 {
                if mant == 0 {
                    f32::from_bits(sign)
                } else {
                    let mut m = mant;
                    let mut e = -14_i32;
                    while (m & 0x0400) == 0 {
                        m <<= 1;
                        e -= 1;
                    }
                    m &= 0x03FF;
                    let f32_exp = ((e + 127) as u32) << 23;
                    f32::from_bits(sign | f32_exp | (m << 13))
                }
            } else if exp == 31 {
                let f32_mant = if mant == 0 {
                    0
                } else {
                    (mant << 13) | 0x0040_0000
                };
                f32::from_bits(sign | 0x7F80_0000 | f32_mant)
            } else {
                let f32_exp = (exp + 112) << 23;
                f32::from_bits(sign | f32_exp | (mant << 13))
            };
            f64::from(f)
        }

        fn get_scale_min_k4_cpu(j: usize, scales: &[u8]) -> (u8, u8) {
            if j < 4 {
                (scales[j] & 63, scales[j + 4] & 63)
            } else {
                (
                    (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
                    (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
                )
            }
        }

        let num_experts = 32_usize;
        let in_dim = 512_usize;
        let out_dim = 128_usize;
        let qk_blocks = in_dim / 256;
        let x: Vec<f32> = (0..in_dim)
            .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) * 0.014)
            .collect();
        let expert_ids = [0_u32, 3, 6, 10, 14, 18, 25, 31];
        let expert_weights = [0.21_f32, 0.17, 0.15, 0.13, 0.11, 0.09, 0.08, 0.06];

        // 1. Sparse Top-8 MoE IQ4_XS GEMV (136 B / 256 weights).
        let iq4xs_row_bytes = qk_blocks * 136;
        let iq4xs_expert_bytes = out_dim * iq4xs_row_bytes;
        let mut iq4xs_slab = vec![0_u8; num_experts * iq4xs_expert_bytes];
        for e in 0..num_experts {
            for row in 0..out_dim {
                for b in 0..qk_blocks {
                    let seed = e * 977 + row * 37 + b * 19 + 3;
                    let off = e * iq4xs_expert_bytes + row * iq4xs_row_bytes + b * 136;
                    let d_le = f32_to_f16_le(0.0004 + ((seed % 17) as f32) * 0.00012);
                    let scales_h = ((seed.wrapping_mul(257) + 17) & 0xFFFF) as u16;
                    iq4xs_slab[off..off + 2].copy_from_slice(&d_le);
                    iq4xs_slab[off + 2..off + 4].copy_from_slice(&scales_h.to_le_bytes());
                    for i in 0..4 {
                        iq4xs_slab[off + 4 + i] =
                            ((seed.wrapping_mul(31) + i.wrapping_mul(23) + 7) & 0xFF) as u8;
                    }
                    for i in 0..128 {
                        iq4xs_slab[off + 8 + i] =
                            ((seed.wrapping_mul(53) + i.wrapping_mul(17) + 11) & 0xFF) as u8;
                    }
                }
            }
        }
        let iq4xs_gpu = gpu_moe_top_k_gemv_iq4_xs(
            &x,
            &iq4xs_slab,
            num_experts,
            &expert_ids,
            &expert_weights,
            in_dim,
            out_dim,
        )
        .unwrap();
        let mut iq4xs_cpu = vec![0.0_f64; out_dim];
        for (&eid, &w_e) in expert_ids.iter().zip(expert_weights.iter()) {
            let e_off = (eid as usize) * iq4xs_expert_bytes;
            for (row, dst) in iq4xs_cpu.iter_mut().enumerate() {
                let mut dot = 0.0_f64;
                for b in 0..qk_blocks {
                    let off = e_off + row * iq4xs_row_bytes + b * 136;
                    let blk = &iq4xs_slab[off..off + 136];
                    let d = f16_le_to_f64(&blk[0..2]);
                    let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                    let scales_l = &blk[4..8];
                    let qs = &blk[8..136];
                    for ib in 0..8 {
                        let ls_lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                        let ls_hi = (((scales_h >> (2 * ib)) & 0x03) as u8) << 4;
                        let ls = i32::from(ls_lo | ls_hi) - 32;
                        let dl = d * f64::from(ls);
                        let q4 = &qs[ib * 16..(ib + 1) * 16];
                        let base = b * 256 + ib * 32;
                        for j in 0..16 {
                            let lo = usize::from(q4[j] & 0x0F);
                            let hi = usize::from(q4[j] >> 4);
                            dot += dl * f64::from(KVALUES_IQ4NL_REF[lo]) * f64::from(x[base + j]);
                            dot +=
                                dl * f64::from(KVALUES_IQ4NL_REF[hi]) * f64::from(x[base + j + 16]);
                        }
                    }
                }
                *dst += f64::from(w_e) * dot;
            }
        }
        let max_iq4xs_err = iq4xs_gpu
            .iter()
            .zip(iq4xs_cpu.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_iq4xs_err < 1e-3,
            "gpu_moe_top_k_gemv_iq4_xs max_abs_err={max_iq4xs_err} exceeded 1e-3"
        );

        // 2. Sparse Top-8 MoE Q4_K GEMV (144 B / 256 weights).
        let q4k_row_bytes = qk_blocks * 144;
        let q4k_expert_bytes = out_dim * q4k_row_bytes;
        let mut q4k_slab = vec![0_u8; num_experts * q4k_expert_bytes];
        for e in 0..num_experts {
            for row in 0..out_dim {
                for b in 0..qk_blocks {
                    let seed = e * 1013 + row * 41 + b * 17 + 5;
                    let off = e * q4k_expert_bytes + row * q4k_row_bytes + b * 144;
                    let d_le = f32_to_f16_le(0.002 + ((seed % 17) as f32) * 0.0005);
                    let dmin_le = f32_to_f16_le(0.0015 + ((seed % 11) as f32) * 0.0004);
                    q4k_slab[off..off + 2].copy_from_slice(&d_le);
                    q4k_slab[off + 2..off + 4].copy_from_slice(&dmin_le);
                    for i in 0..12 {
                        q4k_slab[off + 4 + i] =
                            ((seed.wrapping_mul(29) + i.wrapping_mul(19) + 3) & 0xFF) as u8;
                    }
                    for i in 0..128 {
                        q4k_slab[off + 16 + i] =
                            ((seed.wrapping_mul(53) + i.wrapping_mul(11) + 9) & 0xFF) as u8;
                    }
                }
            }
        }
        let q4k_gpu = gpu_moe_top_k_gemv_q4_k(
            &x,
            &q4k_slab,
            num_experts,
            &expert_ids,
            &expert_weights,
            in_dim,
            out_dim,
        )
        .unwrap();
        let mut q4k_cpu = vec![0.0_f64; out_dim];
        for (&eid, &w_e) in expert_ids.iter().zip(expert_weights.iter()) {
            let e_off = (eid as usize) * q4k_expert_bytes;
            for (row, dst) in q4k_cpu.iter_mut().enumerate() {
                let mut dot = 0.0_f64;
                for b in 0..qk_blocks {
                    let off = e_off + row * q4k_row_bytes + b * 144;
                    let blk = &q4k_slab[off..off + 144];
                    let d = f16_le_to_f64(&blk[0..2]);
                    let dmin = f16_le_to_f64(&blk[2..4]);
                    let scales = &blk[4..16];
                    let qs = &blk[16..144];
                    for chunk in 0..4 {
                        let (sc0, m0) = get_scale_min_k4_cpu(chunk * 2, scales);
                        let (sc1, m1) = get_scale_min_k4_cpu(chunk * 2 + 1, scales);
                        let d1 = d * f64::from(sc0);
                        let min1 = dmin * f64::from(m0);
                        let d2 = d * f64::from(sc1);
                        let min2 = dmin * f64::from(m1);
                        for l in 0..32 {
                            let q = qs[chunk * 32 + l];
                            let w_lo = d1 * f64::from(q & 0x0F) - min1;
                            let w_hi = d2 * f64::from(q >> 4) - min2;
                            dot += w_lo * f64::from(x[b * 256 + chunk * 64 + l]);
                            dot += w_hi * f64::from(x[b * 256 + chunk * 64 + 32 + l]);
                        }
                    }
                }
                *dst += f64::from(w_e) * dot;
            }
        }
        let max_q4k_err = q4k_gpu
            .iter()
            .zip(q4k_cpu.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_q4k_err < 1e-3,
            "gpu_moe_top_k_gemv_q4_k max_abs_err={max_q4k_err} exceeded 1e-3"
        );

        // 3. Sparse Top-8 MoE Q6_K GEMV (210 B / 256 weights).
        let q6k_row_bytes = qk_blocks * 210;
        let q6k_expert_bytes = out_dim * q6k_row_bytes;
        let mut q6k_slab = vec![0_u8; num_experts * q6k_expert_bytes];
        for e in 0..num_experts {
            for row in 0..out_dim {
                for b in 0..qk_blocks {
                    let seed = e * 1031 + row * 71 + b * 29 + 13;
                    let off = e * q6k_expert_bytes + row * q6k_row_bytes + b * 210;
                    for i in 0..128 {
                        q6k_slab[off + i] =
                            ((seed.wrapping_mul(37) + i.wrapping_mul(17) + 5) & 0xFF) as u8;
                    }
                    for i in 0..64 {
                        q6k_slab[off + 128 + i] =
                            ((seed.wrapping_mul(53) + i.wrapping_mul(23) + 11) & 0xFF) as u8;
                    }
                    for i in 0..16_usize {
                        let sc_i8 =
                            (((seed.wrapping_mul(19) + i.wrapping_mul(13)) % 63) as i32 - 31) as i8;
                        q6k_slab[off + 192 + i] = sc_i8 as u8;
                    }
                    let d_le = f32_to_f16_le(0.0012 + ((seed % 19) as f32) * 0.0003);
                    q6k_slab[off + 208..off + 210].copy_from_slice(&d_le);
                }
            }
        }
        let q6k_gpu = gpu_moe_top_k_gemv_q6_k(
            &x,
            &q6k_slab,
            num_experts,
            &expert_ids,
            &expert_weights,
            in_dim,
            out_dim,
        )
        .unwrap();
        let mut q6k_cpu = vec![0.0_f64; out_dim];
        for (&eid, &w_e) in expert_ids.iter().zip(expert_weights.iter()) {
            let e_off = (eid as usize) * q6k_expert_bytes;
            for (row, dst) in q6k_cpu.iter_mut().enumerate() {
                let mut dot = 0.0_f64;
                for b in 0..qk_blocks {
                    let off = e_off + row * q6k_row_bytes + b * 210;
                    let blk = &q6k_slab[off..off + 210];
                    let ql_all = &blk[0..128];
                    let qh_all = &blk[128..192];
                    let sc_all = &blk[192..208];
                    let d = f16_le_to_f64(&blk[208..210]);
                    for half_idx in 0..2 {
                        let ql = &ql_all[half_idx * 64..(half_idx + 1) * 64];
                        let qh = &qh_all[half_idx * 32..(half_idx + 1) * 32];
                        let sc = &sc_all[half_idx * 8..(half_idx + 1) * 8];
                        let h_base = b * 256 + half_idx * 128;
                        for l in 0..32 {
                            let is = l / 16;
                            let q1 = i32::from((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32;
                            let q2 =
                                i32::from((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                            let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                            let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                            let s0 = f64::from(sc[is] as i8);
                            let s2 = f64::from(sc[is + 2] as i8);
                            let s4 = f64::from(sc[is + 4] as i8);
                            let s6 = f64::from(sc[is + 6] as i8);
                            dot += d * s0 * f64::from(q1) * f64::from(x[h_base + l]);
                            dot += d * s2 * f64::from(q2) * f64::from(x[h_base + l + 32]);
                            dot += d * s4 * f64::from(q3) * f64::from(x[h_base + l + 64]);
                            dot += d * s6 * f64::from(q4) * f64::from(x[h_base + l + 96]);
                        }
                    }
                }
                *dst += f64::from(w_e) * dot;
            }
        }
        let max_q6k_err = q6k_gpu
            .iter()
            .zip(q6k_cpu.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_q6k_err < 1e-3,
            "gpu_moe_top_k_gemv_q6_k max_abs_err={max_q6k_err} exceeded 1e-3"
        );

        // 4. Host-streaming IQ4_NL PLE row lookup (dim = 128 -> 72 bytes).
        let ple_dim = 128_usize;
        let ple_blocks = ple_dim / 32;
        let mut ple_row = vec![0_u8; ple_blocks * 18];
        let mut ple_cpu = vec![0.0_f64; ple_dim];
        for b in 0..ple_blocks {
            let off = b * 18;
            let d_le = f32_to_f16_le(0.006 + (b as f32) * 0.0025);
            ple_row[off..off + 2].copy_from_slice(&d_le);
            let d = f16_le_to_f64(&d_le);
            for j in 0..16 {
                let byte = ((b * 41 + j * 13 + 7) & 0xFF) as u8;
                ple_row[off + 2 + j] = byte;
                let lo = usize::from(byte & 0x0F);
                let hi = usize::from(byte >> 4);
                ple_cpu[b * 32 + j] = d * f64::from(KVALUES_IQ4NL_REF[lo]);
                ple_cpu[b * 32 + j + 16] = d * f64::from(KVALUES_IQ4NL_REF[hi]);
            }
        }
        let ple_decoded = iq4_nl_lookup_row_f32(&ple_row, ple_dim).unwrap();
        let max_ple_err = ple_decoded
            .iter()
            .zip(ple_cpu.iter())
            .map(|(&g, &c)| (f64::from(g) - c).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_ple_err < 1e-3,
            "iq4_nl_lookup_row_f32 max_abs_err={max_ple_err} exceeded 1e-3"
        );
    }

    #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
    #[test]
    fn apple_silicon_resident_prefill_tokens_matches_sequential_step_logits() {
        let backend = MetalBackendHandle::new();
        assert!(backend.capability_axes().is_executable());

        let spec = BackendResidentSpec {
            vocab_size: 48,
            hidden_dim: 32,
            num_layers: 2,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            ffn_dim: 64,
            max_seq_len: 16,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
        };
        let q_dim = spec.num_q_heads * spec.head_dim;
        let kv_dim = spec.num_kv_heads * spec.head_dim;

        let make_weights = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| {
                    let v = ((i * 37 + seed * 17 + 13) % 97) as f32 - 48.0;
                    v * scale
                })
                .collect()
        };

        let embed_table = make_weights(spec.vocab_size * spec.hidden_dim, 3, 0.005);
        let final_norm: Vec<f32> = (0..spec.hidden_dim)
            .map(|i| 0.8 + ((i * 7) % 19) as f32 * 0.02)
            .collect();
        let lm_head_w = make_weights(spec.hidden_dim * spec.vocab_size, 4, 0.005);

        struct OwnedLayer {
            attn_norm: Vec<f32>,
            q_w: Vec<f32>,
            k_w: Vec<f32>,
            v_w: Vec<f32>,
            o_w: Vec<f32>,
            q_bias: Vec<f32>,
            k_bias: Vec<f32>,
            v_bias: Vec<f32>,
            ffn_norm: Vec<f32>,
            gate_w: Vec<f32>,
            up_w: Vec<f32>,
            down_w: Vec<f32>,
        }

        let owned_layers: Vec<OwnedLayer> = (0..spec.num_layers)
            .map(|l| OwnedLayer {
                attn_norm: (0..spec.hidden_dim)
                    .map(|i| 0.75 + (((i + l * 5) * 11) % 23) as f32 * 0.02)
                    .collect(),
                q_w: make_weights(spec.hidden_dim * q_dim, 20 + l * 10, 0.005),
                k_w: make_weights(spec.hidden_dim * kv_dim, 21 + l * 10, 0.005),
                v_w: make_weights(spec.hidden_dim * kv_dim, 22 + l * 10, 0.005),
                o_w: make_weights(q_dim * spec.hidden_dim, 23 + l * 10, 0.005),
                q_bias: make_weights(q_dim, 24 + l * 10, 0.003),
                k_bias: make_weights(kv_dim, 25 + l * 10, 0.003),
                v_bias: make_weights(kv_dim, 26 + l * 10, 0.003),
                ffn_norm: (0..spec.hidden_dim)
                    .map(|i| 0.8 + (((i + l * 3) * 13) % 17) as f32 * 0.02)
                    .collect(),
                gate_w: make_weights(spec.hidden_dim * spec.ffn_dim, 27 + l * 10, 0.005),
                up_w: make_weights(spec.hidden_dim * spec.ffn_dim, 28 + l * 10, 0.005),
                down_w: make_weights(spec.ffn_dim * spec.hidden_dim, 29 + l * 10, 0.005),
            })
            .collect();

        let layer_refs: Vec<BackendResidentLayerWeights<'_>> = owned_layers
            .iter()
            .map(|l| BackendResidentLayerWeights {
                attn_norm: &l.attn_norm,
                q_w: &l.q_w,
                k_w: &l.k_w,
                v_w: &l.v_w,
                o_w: &l.o_w,
                q_bias: Some(&l.q_bias),
                k_bias: Some(&l.k_bias),
                v_bias: Some(&l.v_bias),
                ffn_norm: &l.ffn_norm,
                gate_w: &l.gate_w,
                up_w: &l.up_w,
                down_w: &l.down_w,
            })
            .collect();

        let mut session = backend
            .create_resident_decode_session(
                &spec,
                &embed_table,
                &layer_refs,
                &final_norm,
                &lm_head_w,
            )
            .unwrap()
            .unwrap();

        let prompt: [u32; 7] = [3, 17, 5, 42, 0, 29, 11];
        let n = prompt.len();

        // Reference: run step_token_logits sequentially for all n prompt tokens.
        session.reset_kv();
        let mut seq_frontier_logits = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            seq_frontier_logits = session.step_token_logits(tok, pos).unwrap();
        }
        let seq_next_logits = session.step_token_logits(7, n).unwrap();

        // Batched single-command-buffer prefill for 0..n-1, then frontier step_token_logits at n-1.
        session.reset_kv();
        session.prefill_tokens(&prompt[..n - 1], 0).unwrap();
        let prefill_frontier_logits = session.step_token_logits(prompt[n - 1], n - 1).unwrap();
        let prefill_next_logits = session.step_token_logits(7, n).unwrap();

        let frontier_max_err = prefill_frontier_logits
            .iter()
            .zip(seq_frontier_logits.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            frontier_max_err < 1e-4,
            "prefill_tokens frontier logits diverged: max_abs_err={frontier_max_err}"
        );

        let next_max_err = prefill_next_logits
            .iter()
            .zip(seq_next_logits.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            next_max_err < 1e-4,
            "prefill_tokens follow-up decode logits diverged: max_abs_err={next_max_err}"
        );

        // Bounds validation checks.
        assert!(
            session
                .prefill_tokens(&[spec.vocab_size as u32], 0)
                .is_err()
        );
        assert!(
            session
                .prefill_tokens(&[1, 2, 3], spec.max_seq_len - 1)
                .is_err()
        );
    }
}
