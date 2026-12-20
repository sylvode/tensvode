//! `tensvode-cuda-core` -- Zero-SDK-compiled NVIDIA GPU `ComputeBackend` facade.
//! Dynamically binds `libcuda.so.1` (or `TV_CUDA_DRIVER_LIB`) at runtime via `DynamicCudaDriver`,
//! executing real H2D -> PTX `cuLaunchKernel` -> D2H pipelines when a CUDA driver is active, returning
//! clean `CoreError::Unsupported` on driverless hosts, and supporting SM70/SM80/SM90 simulation for CI.

use std::sync::Arc;
use tensvode_backend_core::{
    BackendResidentLayerWeights, BackendResidentSpec, ComputeBackend, ExecutionContext,
    LogicalOpKind, ResidentDecodeSession,
};
use tensvode_backend_device::{CapabilityMaturityTier, DeviceDescriptor, OrthogonalCapabilityAxes};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;
use tensvode_cuda_device::{
    CudaDeviceProfile, DynamicCudaDriver, SmVersion, probe_host_cuda_driver,
};
use tensvode_cuda_fusion::cuda_fused_add_rmsnorm_f32;
pub use tensvode_cuda_kernels::cuda_device_receipt::{
    CudaActualBackend, CudaDeferredFreeError, CudaDeviceReceipt, CudaExecutionReceipt,
    CudaLayerDiff, CudaReceiptExpectation, CudaStepControlCoordinator, CudaStepControlFrame,
    DeviceExecutionMode, StagedAllocationGuard, StagedDeviceAllocEntry, compute_cuda_layer_diff,
    execute_verified_cuda_matmul_receipt, precision_supported_on_sm,
    probe_live_cuda_world_gpu_count, verify_cuda_receipt_authentic,
};
pub use tensvode_cuda_kernels::cuda_inkling2_causal::{
    CUDA_INKLING2_CAUSAL_SOURCE, CudaInkling2CausalLayerRef, CudaInkling2CausalResident,
    CudaInkling2LoopCtrlRef,
};
pub use tensvode_cuda_kernels::cuda_inkling2_loop1_fast::{
    CUDA_INKLING2_LOOP1_FAST_SOURCE, CudaInkling2Loop1Resident,
};
pub use tensvode_cuda_kernels::cuda_inkling2_tap::{
    CUDA_TAP_BIT_EPILOGUE_POST_MIX_NORM, CUDA_TAP_BIT_LOOP_MSG, CUDA_TAP_BIT_LOOP_PASS_END,
    CUDA_TAP_BIT_PRELUDE_OUT, CudaGraphDepthKey, CudaInkling2TapPlan, CudaInkling2TapStageGuard,
    CudaInkling2TxnCoordinator,
};
pub use tensvode_cuda_kernels::cuda_sm90_sm100_tc::{
    TcBlockWrittenCoords, TcTileCoverageReport, compute_tc_grid_dims,
    enumerate_strided_fallback_coords, enumerate_written_coords,
    enumerate_written_coords_per_block, select_effective_kernel_for_shape, verify_tc_tile_coverage,
};
pub use tensvode_cuda_kernels::{
    CUDA_DS41_BATCH_SOURCE, CUDA_DS41_CONTEXT_BASELINE_1M, CUDA_DS41_DEFAULT_LAYERS,
    CUDA_DS41_INITIAL_KV_CAPACITY, CUDA_DS41_MAX_BATCH, CUDA_GEMMA4_KERNEL_NAMES,
    CUDA_GEMMA4_MAX_PREFILL_BATCH, CUDA_GEMMA4_RESIDENT_SOURCE, CUDA_QWEN35_DENSE_SOURCE,
    CUDA_QWEN35_PREFILL_CHUNK, CUDA_SM90_FP8_TC_SOURCE, CUDA_SM100_NVFP4_TC_SOURCE, CudaBaseMatrix,
    CudaDs41DedupExpertRef, CudaDs41GraphCache, CudaDs41GraphInvalidationReason, CudaDs41GraphKey,
    CudaDs41GraphOps, CudaDs41GraphStats, CudaDs41LinearRef, CudaDs41LiveSingleStreamSession,
    CudaDs41MultiGpuRuntime, CudaDs41RuntimeInfo, CudaDs41SharedExpertRef,
    CudaDs41SingleStreamConfig, CudaDs41SingleStreamPipe, CudaGemma4ArchParams, CudaGemma4Config,
    CudaGemma4LayerUpload, CudaGemma4ModelUpload, CudaGemma4PrefixSnapshot, CudaGemma4QuantKind,
    CudaGemma4QuantMatrixUpload, CudaGgufLayerRef as CudaCoreGgufLayerRef,
    CudaGgufMatrixRef as CudaCoreGgufMatrixRef, CudaGgufResidentSpec as CudaCoreGgufResidentSpec,
    CudaGgufSlabExecutor, CudaInk2MoeQuantKind, CudaInkling2Config, CudaInkling2HeaderUpload,
    CudaInkling2KvPlan, CudaInkling2LayerUpload, CudaInkling2LoopLayerUpload, CudaQuantMode,
    CudaQwen4AttnUpload, CudaQwen4Config, CudaQwen4DeltaNetUpload, CudaQwen4ExpertSlabUpload,
    CudaQwen4FullAttnUpload, CudaQwen4HcUpload, CudaQwen4LayerUpload, CudaQwen4MatrixUpload,
    CudaQwen4ModelUpload, CudaQwen4MoeUpload, CudaQwen4PleUpload, CudaQwen4PrefixSnapshot,
    CudaQwen35AttnUpload, CudaQwen35Config, CudaQwen35DeltaNetUpload, CudaQwen35DenseFfnUpload,
    CudaQwen35FullAttnUpload, CudaQwen35LayerUpload, CudaQwen35MatrixUpload, CudaQwen35ModelUpload,
    CudaQwen35PrefixSnapshot, CudaResidentGemma4Session, CudaResidentInkling2Session,
    CudaResidentQwen4Session, CudaResidentQwen35Session, CudaTrainBackwardSession,
    CudaTrainPrecision, CudaTrainQloraExt, DEFAULT_CUDA_QWEN35_INITIAL_KV_TOKENS,
    LiveCudaDriverGraphOps, PackedQuantizedTensorPlan, Sm90Sm100KernelCatalog, Sm90Sm100KernelSpec,
    SmTensorCoreTier, TC_KV_CONTEXT_BASELINE_1M, TcGemmParityReport, TensorCoreDispatchPlan,
    compute_cuda_gemma4_inv_freqs_f32, cuda_ds41_active_summary, f32_to_bf16_bits, f32_to_f16_bits,
    ggml_cuda_block_layout, global_cuda_ds41_runtime, initial_gemma4_global_kv_cap,
    initial_qwen35_cuda_kv_capacity, next_growing_qwen35_cuda_kv_capacity,
    pack_weight_for_sm_dispatch, plan_cuda_inkling2_kv_budget, qwen4_cuda_block_layout,
    qwen35_cuda_block_layout, select_tensor_core_tier, validate_cuda_gemma4_upload,
    validate_cuda_qwen35_upload, validate_guarded_cuda_source_for_sm, validate_tc_dispatch_for_sm,
    verify_fp8_tc_gemm_parity, verify_nvfp4_tc_gemm_parity,
};
use tensvode_cuda_kernels::{
    CudaGgufLayerRef, CudaGgufMatrixRef, CudaGgufResidentSession, CudaGgufResidentSpec,
    CudaQuantQatSession, CudaResidentDecodeSession, CudaResidentLayerWeightsRef,
    CudaResidentPrecision, CudaResidentSpec, CudaResidentTpSession, PTX_TV_MATMUL_F32_NUL,
    PTX_TV_RMSNORM_F32_NUL, select_pipeline_strategy,
};
use tensvode_cuda_matmul::{cuda_splitk_matmul_f32, plan_cuda_matmul_launch};

#[derive(Clone, Debug)]
pub struct CudaBackendHandle {
    profile: CudaDeviceProfile,
    axes: OrthogonalCapabilityAxes,
    driver: Option<Arc<DynamicCudaDriver>>,
    primary_ctx: usize,
    allow_host_simulation: bool,
}

impl Default for CudaBackendHandle {
    fn default() -> Self {
        Self::new_sm80()
    }
}

impl CudaBackendHandle {
    /// Probes runtime `DynamicCudaDriver::open_system_or_env()` without requiring compile-time CUDA Toolkit.
    #[must_use]
    pub fn new_sm80() -> Self {
        if let Ok(drv) = DynamicCudaDriver::open_system_or_env() {
            if let Ok(handle) = Self::try_from_dynamic_driver(Arc::new(drv), 0) {
                return handle;
            }
        }
        let probe = probe_host_cuda_driver();
        let driver_ready = probe.driver_library_found && probe.device_node_present;
        let profile = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::AMPERE_SM80, 40);
        Self {
            profile,
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: driver_ready,
                calibration_cache_valid: true,
                maturity_tier: if driver_ready {
                    CapabilityMaturityTier::CorrectnessVerified
                } else {
                    CapabilityMaturityTier::Compilable
                },
            },
            driver: None,
            primary_ctx: 0,
            allow_host_simulation: false,
        }
    }

    /// Binds `CudaBackendHandle` directly to a live `DynamicCudaDriver` and device ordinal,
    /// retaining and binding the device's primary CUDA context so allocations and launches succeed
    /// on real NVIDIA hardware (SM70 V100 through SM120 Blackwell).
    pub fn try_from_dynamic_driver(
        driver: Arc<DynamicCudaDriver>,
        ordinal: usize,
    ) -> CoreResult<Self> {
        let profiles = driver.enumerate_device_profiles()?;
        let profile = profiles
            .get(ordinal)
            .cloned()
            .ok_or(CoreError::Unsupported(
                "requested CUDA device ordinal out of range",
            ))?;
        let primary_ctx = driver.retain_and_set_primary_context(ordinal)?;
        Ok(Self {
            profile,
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: true,
                calibration_cache_valid: true,
                maturity_tier: CapabilityMaturityTier::HardwareMeasured,
            },
            driver: Some(driver),
            primary_ctx,
            allow_host_simulation: false,
        })
    }

    /// Exposes the underlying `DynamicCudaDriver` and retained primary `CUcontext` for resident engines.
    #[must_use]
    pub fn live_driver_and_ctx(&self) -> Option<(Arc<DynamicCudaDriver>, usize)> {
        self.driver
            .as_ref()
            .map(|d| (Arc::clone(d), self.primary_ctx))
    }

    /// Creates a GPU-resident [`CudaInkling2Loop1Resident`] executor for standalone fused
    /// `Inkling-2` `TVQPACK` `/v1/decisions` low-latency inference.
    pub fn create_inkling2_loop1_resident(
        &self,
        hidden_size: usize,
        q_dim: usize,
        rms_norm_eps: f32,
        pass1_layers: &[(&[f32], &[f32], &[f32])],
    ) -> CoreResult<CudaInkling2Loop1Resident> {
        if self.allow_host_simulation || !self.axes.is_executable() {
            return Err(CoreError::Unsupported(
                "requested backend `cuda` has no live NVIDIA GPU / driver available",
            ));
        }
        let Some(drv) = &self.driver else {
            return Err(CoreError::Unsupported(
                "requested backend `cuda` has no live NVIDIA GPU / driver available",
            ));
        };
        CudaInkling2Loop1Resident::new(
            Arc::clone(drv),
            self.primary_ctx,
            self.profile.sm,
            hidden_size,
            q_dim,
            rms_norm_eps,
            pass1_layers,
        )
    }

    /// Creates a GPU-resident [`CudaInkling2CausalResident`] executor accelerating all 48 effective
    /// layers' dense GEMVs, Top-K 2-bit SITU MoE experts, and 201K LM-head on GPU VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn create_inkling2_causal_resident(
        &self,
        hidden_size: usize,
        q_dim: usize,
        kv_dim: usize,
        n_head: usize,
        d_rel: usize,
        n_exp: usize,
        top_k: usize,
        inter: usize,
        vocab_size: usize,
        expert_bits: u8,
        layers: &[CudaInkling2CausalLayerRef<'_>],
        loop_ctrls: &[[CudaInkling2LoopCtrlRef<'_>; 4]],
        lm_head: &[f32],
    ) -> CoreResult<CudaInkling2CausalResident> {
        if self.allow_host_simulation || !self.axes.is_executable() {
            return Err(CoreError::Unsupported(
                "requested backend `cuda` has no live NVIDIA GPU / driver available",
            ));
        }
        let Some(drv) = &self.driver else {
            return Err(CoreError::Unsupported(
                "requested backend `cuda` has no live NVIDIA GPU / driver available",
            ));
        };
        CudaInkling2CausalResident::new(
            Arc::clone(drv),
            self.primary_ctx,
            self.profile.sm,
            hidden_size,
            q_dim,
            kv_dim,
            n_head,
            d_rel,
            n_exp,
            top_k,
            inter,
            vocab_size,
            expert_bits,
            layers,
            loop_ctrls,
            lm_head,
        )
    }

    /// Creates a real NVRTC + cuBLAS [`CudaQuantQatSession`] for GPU-resident `quant-recover`
    /// low-rank SVD (`correction.fit.v1`) and STE LoRA-QAT (`qat.fake_quant.v1` + `qat.ste.v1`).
    /// Fails closed when no live NVIDIA GPU is attached.
    pub fn create_quant_qat_session(&self) -> CoreResult<CudaQuantQatSession> {
        if self.allow_host_simulation || !self.axes.is_executable() {
            return Err(CoreError::Unsupported(
                "requested backend `cuda` has no live NVIDIA GPU / driver available (no silent CPU fallback)",
            ));
        }
        let Some(drv) = &self.driver else {
            return Err(CoreError::Unsupported(
                "requested backend `cuda` has no live NVIDIA GPU / driver available (no silent CPU fallback)",
            ));
        };
        CudaQuantQatSession::new(Arc::clone(drv), self.primary_ctx, self.profile.sm)
    }

    /// Creates a real NVRTC-compiled [`CudaTrainBackwardSession`] bound to the live NVIDIA GPU
    /// driver (`PT-05`, `R07`). Fails closed with `CoreError::Unsupported` when no live GPU is attached.
    pub fn create_train_backward_session(&self) -> CoreResult<CudaTrainBackwardSession> {
        if self.allow_host_simulation || !self.axes.is_executable() {
            return Err(CoreError::Unsupported(
                "requested backend `cuda` has no live NVIDIA GPU / driver available (no silent CPU fallback)",
            ));
        }
        let Some(drv) = &self.driver else {
            return Err(CoreError::Unsupported(
                "requested backend `cuda` has no live NVIDIA GPU / driver available (no silent CPU fallback)",
            ));
        };
        CudaTrainBackwardSession::new(Arc::clone(drv), self.primary_ctx, self.profile.sm)
    }

    /// Creates a zero-FP32-inflation direct-GGUF CUDA Graph resident decode session when a live
    /// NVIDIA GPU driver is attached.
    pub fn create_gguf_resident_session(
        &self,
        spec: CudaGgufResidentSpec,
        embed_w: CudaGgufMatrixRef<'_>,
        layers: &[CudaGgufLayerRef<'_>],
        final_norm: &[f32],
        lm_head_w: CudaGgufMatrixRef<'_>,
    ) -> CoreResult<Option<Box<dyn ResidentDecodeSession>>> {
        if self.allow_host_simulation || !self.axes.is_executable() {
            return Ok(None);
        }
        let Some(drv) = &self.driver else {
            return Ok(None);
        };
        let mut session = CudaGgufResidentSession::new(
            Arc::clone(drv),
            self.primary_ctx,
            self.profile.sm,
            spec,
            embed_w,
            layers,
            final_norm,
            lm_head_w,
        )?;
        eprintln!(
            "[tv-cuda-gguf] direct K-Quant resident decode active: {} graph={} vram={:.1} MiB compiler={}",
            self.profile.descriptor.name,
            session.cuda_graph_active(),
            session.allocated_vram_bytes() as f64 / (1024.0 * 1024.0),
            session.compiler_used(),
        );
        session.maybe_run_multislot_benchmark_from_env()?;
        Ok(Some(Box::new(CudaGgufResidentAdapter(session))))
    }

    /// Instantiates a specific SM generation (`VOLTA_SM70`, `AMPERE_SM80`, `HOPPER_SM90`, `BLACKWELL_SM120`) in host-simulated verification mode.
    #[must_use]
    pub fn new_simulated_for_ci(sm: SmVersion, vram_gib: usize) -> Self {
        Self {
            profile: CudaDeviceProfile::for_architecture(DeviceId(0), sm, vram_gib),
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: true,
                calibration_cache_valid: true,
                maturity_tier: CapabilityMaturityTier::CorrectnessVerified,
            },
            driver: None,
            primary_ctx: 0,
            allow_host_simulation: true,
        }
    }

    #[must_use]
    pub const fn descriptor(&self) -> &DeviceDescriptor {
        &self.profile.descriptor
    }

    #[must_use]
    pub const fn device_profile(&self) -> &CudaDeviceProfile {
        &self.profile
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    /// Returns [`DeviceExecutionMode::LiveNvidiaGpu`] only when bound to a live NVIDIA CUDA driver
    /// (never in host-simulated CI mode or driverless hosts).
    #[must_use]
    pub fn execution_mode(&self) -> DeviceExecutionMode {
        if self.driver.is_some() && !self.allow_host_simulation {
            DeviceExecutionMode::LiveNvidiaGpu
        } else {
            DeviceExecutionMode::HostUnitOnly
        }
    }

    fn ensure_ready(&self) -> CoreResult<()> {
        if self.driver.is_some() || self.axes.is_executable() || self.allow_host_simulation {
            Ok(())
        } else {
            Err(CoreError::Unsupported(
                "NVIDIA CUDA driver (libcuda.so.1 / /dev/nvidiactl) not present on this host",
            ))
        }
    }

    fn f32_to_le_bytes(slice: &[f32]) -> Vec<u8> {
        slice.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}

impl ComputeBackend for CudaBackendHandle {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.profile.descriptor
    }

    fn supports_op(&self, _op: LogicalOpKind, dtype: DType, _backward: bool) -> bool {
        if self.driver.is_none() && !self.axes.is_executable() && !self.allow_host_simulation {
            return false;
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
        if a.len() != m.saturating_mul(k) || b.len() != k.saturating_mul(n) {
            return Err(CoreError::InvalidLayout(
                "CUDA matmul_f32 dimension mismatch",
            ));
        }
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }

        if let Some(drv) = &self.driver {
            drv.set_current_context(self.primary_ctx)?;
            let stream = drv.create_stream()?;
            let da = drv.alloc_device_bytes((a.len() * 4).max(256))?;
            let db = drv.alloc_device_bytes((b.len() * 4).max(256))?;
            let dc = drv.alloc_device_bytes((m * n * 4).max(256))?;

            let res = (|| -> CoreResult<Vec<f32>> {
                drv.memset_d8_async(dc, 0, m * n * 4, stream)?;
                drv.memcpy_htod_async(da, &Self::f32_to_le_bytes(a), stream)?;
                drv.memcpy_htod_async(db, &Self::f32_to_le_bytes(b), stream)?;
                drv.launch_ptx_kernel_3ptr_dims(
                    PTX_TV_MATMUL_F32_NUL,
                    b"tv_gemm_splitk_f32\0",
                    ((m * n).div_ceil(128)) as u32,
                    128,
                    0,
                    stream,
                    da,
                    db,
                    dc,
                    m as u32,
                    k as u32,
                    n as u32,
                    0.0,
                )?;
                let mut host_out = vec![0_u8; m * n * 4];
                drv.memcpy_dtoh_async(&mut host_out, dc, stream)?;
                drv.synchronize_stream(stream)?;
                Ok(Self::le_bytes_to_f32(&host_out))
            })();

            let _ = drv.free_device_bytes(da);
            let _ = drv.free_device_bytes(db);
            let _ = drv.free_device_bytes(dc);
            drv.destroy_stream(stream);
            return res;
        }

        let strategy = select_pipeline_strategy(&self.profile);
        let plan = plan_cuda_matmul_launch(strategy, m.max(1), k.max(1), n.max(1))?;
        cuda_splitk_matmul_f32(a, b, m, k, n, plan.split_k_slices as usize)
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
        if hidden == 0 || x.len() % hidden != 0 || weight.len() != hidden {
            return Err(CoreError::InvalidLayout(
                "CUDA rmsnorm_f32 dimension mismatch",
            ));
        }

        if let Some(drv) = &self.driver {
            drv.set_current_context(self.primary_ctx)?;
            let rows = x.len() / hidden;
            let stream = drv.create_stream()?;
            let dx = drv.alloc_device_bytes((x.len() * 4).max(256))?;
            let dw = drv.alloc_device_bytes((weight.len() * 4).max(256))?;
            let dout = drv.alloc_device_bytes((x.len() * 4).max(256))?;

            let res = (|| -> CoreResult<Vec<f32>> {
                drv.memcpy_htod_async(dx, &Self::f32_to_le_bytes(x), stream)?;
                drv.memcpy_htod_async(dw, &Self::f32_to_le_bytes(weight), stream)?;
                drv.launch_ptx_kernel_3ptr_dims(
                    PTX_TV_RMSNORM_F32_NUL,
                    b"tv_fused_add_rmsnorm_f32\0",
                    rows.max(1) as u32,
                    256,
                    0,
                    stream,
                    dx,
                    dw,
                    dout,
                    rows as u32,
                    hidden as u32,
                    0,
                    eps,
                )?;
                let mut host_out = vec![0_u8; x.len() * 4];
                drv.memcpy_dtoh_async(&mut host_out, dout, stream)?;
                drv.synchronize_stream(stream)?;
                Ok(Self::le_bytes_to_f32(&host_out))
            })();

            let _ = drv.free_device_bytes(dx);
            let _ = drv.free_device_bytes(dw);
            let _ = drv.free_device_bytes(dout);
            drv.destroy_stream(stream);
            return res;
        }

        let zeros = vec![0.0_f32; x.len()];
        let (_, normed) = cuda_fused_add_rmsnorm_f32(x, &zeros, weight, eps, hidden)?;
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
        if self.allow_host_simulation || !self.axes.is_executable() {
            return Ok(None);
        }
        let Some(drv) = &self.driver else {
            return Ok(None);
        };
        let cuda_spec = CudaResidentSpec {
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
        let cuda_layers: Vec<CudaResidentLayerWeightsRef<'_>> = layers
            .iter()
            .map(|l| CudaResidentLayerWeightsRef {
                attn_norm: l.attn_norm,
                q_w: l.q_w,
                k_w: l.k_w,
                v_w: l.v_w,
                o_w: l.o_w,
                q_bias: l.q_bias,
                k_bias: l.k_bias,
                v_bias: l.v_bias,
                ffn_norm: l.ffn_norm,
                gate_w: l.gate_w,
                up_w: l.up_w,
                down_w: l.down_w,
            })
            .collect();
        let precision = match std::env::var("TV_CUDA_QUANT")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "q4" | "q4_0" => CudaResidentPrecision::Q4_0,
            "q4_dp4a" | "q4_0_dp4a" | "dp4a" => CudaResidentPrecision::Q4_0Dp4a,
            "fp8" | "fp8_e4m3" | "e4m3" => CudaResidentPrecision::Fp8E4M3,
            "nvfp4" | "fp4" | "e2m1" => CudaResidentPrecision::Nvfp4,
            _ => CudaResidentPrecision::Fp16,
        };
        let requested_tp = std::env::var("TV_CUDA_TP")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1);
        if requested_tp > 1 {
            let profiles = drv.enumerate_device_profiles()?;
            if profiles.len() < requested_tp {
                return Err(CoreError::Unsupported(
                    "TV_CUDA_TP exceeds available NVIDIA GPU count",
                ));
            }
            let ordinals: Vec<usize> = (0..requested_tp).collect();
            let tp_session = CudaResidentTpSession::new(
                Arc::clone(drv),
                &ordinals,
                self.profile.sm,
                cuda_spec,
                embed_table,
                &cuda_layers,
                final_norm,
                lm_head_w,
                precision,
            )?;
            eprintln!(
                "[tv-cuda-tp] multi-GPU TP={} active: {} quant={:?} p2p_mesh={} mode={:?} total_vram={:.1} MiB compiler={}",
                tp_session.tp_size(),
                self.profile.descriptor.name,
                precision,
                tp_session.p2p_mesh_enabled(),
                tp_session.allreduce_mode(),
                tp_session.total_vram_bytes() as f64 / (1024.0 * 1024.0),
                tp_session.compiler_used(),
            );
            return Ok(Some(Box::new(CudaResidentTpAdapter(tp_session))));
        }

        let session = CudaResidentDecodeSession::new(
            Arc::clone(drv),
            self.primary_ctx,
            self.profile.sm,
            cuda_spec,
            embed_table,
            &cuda_layers,
            final_norm,
            lm_head_w,
            precision,
        )?;
        eprintln!(
            "[tv-cuda] resident decode active: {} quant={:?} graph={} vram={:.1} MiB compiler={}",
            self.profile.descriptor.name,
            precision,
            session.cuda_graph_active(),
            session.allocated_vram_bytes() as f64 / (1024.0 * 1024.0),
            session.compiler_used(),
        );
        Ok(Some(Box::new(CudaResidentSessionAdapter(session))))
    }
}

struct CudaResidentSessionAdapter(CudaResidentDecodeSession);

impl ResidentDecodeSession for CudaResidentSessionAdapter {
    fn reset_kv(&mut self) {
        self.0.reset_kv();
    }

    fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
        self.0.step_token_logits(token_id, pos)
    }

    fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
        self.0.step_token_argmax(token_id, pos)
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

struct CudaGgufResidentAdapter(CudaGgufResidentSession);

impl ResidentDecodeSession for CudaGgufResidentAdapter {
    fn reset_kv(&mut self) {
        self.0.reset_kv();
    }

    fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
        self.0.step_token_logits(token_id, pos)
    }

    fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
        self.0.step_token_argmax(token_id, pos)
    }

    fn prefill_tokens(&mut self, token_ids: &[u32], start_pos: usize) -> CoreResult<()> {
        self.0.prefill_tokens(token_ids, start_pos)
    }
}

struct CudaResidentTpAdapter(CudaResidentTpSession);

impl ResidentDecodeSession for CudaResidentTpAdapter {
    fn reset_kv(&mut self) {
        self.0.reset_kv();
    }

    fn step_token_logits(&mut self, token_id: u32, pos: usize) -> CoreResult<Vec<f32>> {
        self.0.step_token_logits(token_id, pos)
    }

    fn step_token_argmax(&mut self, token_id: u32, pos: usize) -> CoreResult<u32> {
        self.0.step_token_argmax(token_id, pos)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    use std::path::PathBuf;
    #[cfg(target_os = "linux")]
    use std::process::Command;
    #[cfg(target_os = "linux")]
    use tensvode_backend_event::{TicketIssuer, TimelineId};
    #[cfg(target_os = "linux")]
    use tensvode_core_types::AllocationId;
    #[cfg(target_os = "linux")]
    use tensvode_cuda_graph::{CapturedGraphInstance, GraphState};

    #[test]
    fn enforces_sm70_vs_sm80_dtype_rules_and_runs_splitk_matmul_in_ci_simulation() {
        let sm70 = CudaBackendHandle::new_simulated_for_ci(SmVersion::VOLTA_SM70, 32);
        let sm80 = CudaBackendHandle::new_simulated_for_ci(SmVersion::AMPERE_SM80, 80);

        assert!(!sm70.supports_op(LogicalOpKind::MatMul, DType::BF16, false));
        assert!(sm80.supports_op(LogicalOpKind::MatMul, DType::BF16, false));
        assert_eq!(sm70.execution_mode(), DeviceExecutionMode::HostUnitOnly);
        assert_eq!(sm80.execution_mode(), DeviceExecutionMode::HostUnitOnly);

        let sm100_plan = select_tensor_core_tier(10, 0, CudaQuantMode::Nvfp4);
        assert_eq!(compute_tc_grid_dims(&sm100_plan, 64, 64), [1, 1, 1]);
        assert_eq!(enumerate_written_coords(&sm100_plan, 64, 64).len(), 4096);
        assert_eq!(
            select_effective_kernel_for_shape(&sm100_plan, 64, 64, 33),
            sm100_plan.fallback_kernel_name
        );
        let host_receipt = CudaDeviceReceipt::host_unit_only(
            SmVersion::VOLTA_SM70,
            CudaResidentPrecision::Fp16,
            true,
        );
        assert!(!host_receipt.is_release_eligible_for_cuda_gpu());

        let mut ctx = ExecutionContext::eager();
        let out = sm70
            .matmul_f32(
                &[1.0, 2.0, 3.0, 4.0],
                &[2.0, 0.0, 0.0, 2.0],
                2,
                2,
                2,
                &mut ctx,
            )
            .unwrap();
        assert_eq!(out, vec![2.0, 4.0, 6.0, 8.0]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dynamic_dlopen_c11_cuda_driver_executes_ptx_kernels_events_zeroize_and_graph_drain() {
        let c_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("c_tests/mock_cuda_driver.c");
        let so_path = PathBuf::from("/tmp/libtv_mock_cuda_driver.so");
        let status = Command::new("gcc")
            .args([
                "-shared", "-fPIC", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            ])
            .arg(&c_src)
            .arg("-lm")
            .arg("-o")
            .arg(&so_path)
            .status()
            .unwrap();
        assert!(status.success(), "failed to compile mock_cuda_driver.c");

        let drv = Arc::new(DynamicCudaDriver::open_from_path(&so_path).unwrap());
        assert_eq!(drv.driver_version().unwrap(), 12090);

        let profiles = drv.enumerate_device_profiles().unwrap();
        assert_eq!(profiles.len(), 2);
        assert_eq!(profiles[0].sm, SmVersion::VOLTA_SM70);
        assert_eq!(profiles[1].sm, SmVersion::AMPERE_SM80);

        // Execute real H2D -> PTX cuLaunchKernel -> D2H via `CudaBackendHandle` over dlopen C ABI!
        let backend = CudaBackendHandle::try_from_dynamic_driver(Arc::clone(&drv), 1).unwrap();
        assert_eq!(
            backend.capability_axes().maturity_tier,
            CapabilityMaturityTier::HardwareMeasured
        );
        let mut ctx = ExecutionContext::eager();
        let prod = backend
            .matmul_f32(
                &[1.0, 2.0, 3.0, 4.0],
                &[3.0, 1.0, 2.0, 5.0],
                2,
                2,
                2,
                &mut ctx,
            )
            .unwrap();
        assert_eq!(prod, vec![7.0, 11.0, 17.0, 23.0]);

        let normed = backend
            .rmsnorm_f32(&[3.0, 4.0], &[1.0, 1.0], 0.0, 2, &mut ctx)
            .unwrap();
        // rms([3, 4]) = sqrt((9+16)/2) = sqrt(12.5) = 3.5355339 -> [0.84852815, 1.1313709]
        assert!((normed[0] - 0.848_528_15).abs() < 1e-4);
        assert!((normed[1] - 1.131_370_9).abs() < 1e-4);

        // Verify cuEventRecord / cuEventQuery & CapturedGraphInstance hardware launch drain!
        let stream = drv.create_stream().unwrap();
        let ev = drv.create_event().unwrap();
        drv.record_event(ev, stream).unwrap();
        assert!(drv.query_event_complete(ev).unwrap());

        let graph = CapturedGraphInstance::new(DeviceId(1), vec![AllocationId(77)]);
        let mut issuer = TicketIssuer::new(TimelineId {
            device: DeviceId(1),
            generation: 1,
            queue: 0,
        });
        let ticket = graph
            .launch_hardware_graph(&drv, 0xCAFE_0001, stream, &mut issuer)
            .unwrap();
        assert_eq!(ticket.epoch(), 1);
        let (pinned, cs) = graph.try_invalidate_and_drain().unwrap().unwrap();
        assert_eq!(graph.state(), GraphState::Invalidated);
        assert_eq!(pinned, vec![AllocationId(77)]);
        assert_eq!(cs.entries().len(), 1);

        drv.destroy_event(ev);
        drv.destroy_stream(stream);
    }

    #[test]
    fn tv07_flash_gqa_and_batched_lora_boundary_lengths_gpu_parity() {
        let handle = CudaBackendHandle::new_sm80();
        let Ok(mut sess) = handle.create_train_backward_session() else {
            return;
        };

        // 1. TV-07: Flash GQA fwd + bwd across tile-boundary lengths S = 63, 64, 65, 127, 128, 129.
        let num_q = 4_usize;
        let num_kv = 2_usize;
        let head_dim = 16_usize;
        let gqa_ratio = num_q / num_kv;
        let scale = 1.0_f64 / (head_dim as f64).sqrt();
        for seq_len in [63_usize, 64, 65, 127, 128, 129] {
            let q_dim = num_q * head_dim;
            let kv_dim = num_kv * head_dim;
            let q: Vec<f32> = (0..seq_len * q_dim)
                .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let k: Vec<f32> = (0..seq_len * kv_dim)
                .map(|i| (((i * 29 + 5) % 89) as f32 - 44.0) * 0.02)
                .collect();
            let v: Vec<f32> = (0..seq_len * kv_dim)
                .map(|i| (((i * 41 + 7) % 83) as f32 - 41.0) * 0.02)
                .collect();
            let d_o: Vec<f32> = (0..seq_len * q_dim)
                .map(|i| (((i * 13 + 11) % 79) as f32 - 39.0) * 0.02)
                .collect();

            let mut ref_o = vec![0.0_f64; seq_len * q_dim];
            let mut ref_dq = vec![0.0_f64; seq_len * q_dim];
            let mut ref_dk = vec![0.0_f64; seq_len * kv_dim];
            let mut ref_dv = vec![0.0_f64; seq_len * kv_dim];
            for h in 0..num_q {
                let kvh = h / gqa_ratio;
                for t in 0..seq_len {
                    let mut scores = vec![0.0_f64; t + 1];
                    let mut mx = f64::NEG_INFINITY;
                    for s in 0..=t {
                        let mut dot = 0.0_f64;
                        for d in 0..head_dim {
                            dot += f64::from(q[t * q_dim + h * head_dim + d])
                                * f64::from(k[s * kv_dim + kvh * head_dim + d]);
                        }
                        scores[s] = dot * scale;
                        if scores[s] > mx {
                            mx = scores[s];
                        }
                    }
                    let mut sum_e = 0.0_f64;
                    for sc in &mut scores {
                        *sc = (*sc - mx).exp();
                        sum_e += *sc;
                    }
                    for sc in &mut scores {
                        *sc /= sum_e;
                    }
                    for d in 0..head_dim {
                        let mut acc = 0.0_f64;
                        for (s, &p) in scores.iter().enumerate() {
                            acc += p * f64::from(v[s * kv_dim + kvh * head_dim + d]);
                        }
                        ref_o[t * q_dim + h * head_dim + d] = acc;
                    }
                    let mut d_i = 0.0_f64;
                    for d in 0..head_dim {
                        d_i += ref_o[t * q_dim + h * head_dim + d]
                            * f64::from(d_o[t * q_dim + h * head_dim + d]);
                    }
                    for (s, &p) in scores.iter().enumerate() {
                        let mut dp = 0.0_f64;
                        for d in 0..head_dim {
                            let go = f64::from(d_o[t * q_dim + h * head_dim + d]);
                            ref_dv[s * kv_dim + kvh * head_dim + d] += p * go;
                            dp += go * f64::from(v[s * kv_dim + kvh * head_dim + d]);
                        }
                        let d_sc = p * (dp - d_i) * scale;
                        for d in 0..head_dim {
                            ref_dq[t * q_dim + h * head_dim + d] +=
                                d_sc * f64::from(k[s * kv_dim + kvh * head_dim + d]);
                            ref_dk[s * kv_dim + kvh * head_dim + d] +=
                                d_sc * f64::from(q[t * q_dim + h * head_dim + d]);
                        }
                    }
                }
            }

            let d_q = sess.alloc_managed(seq_len * q_dim * 4).unwrap();
            let d_k = sess.alloc_managed(seq_len * kv_dim * 4).unwrap();
            let d_v = sess.alloc_managed(seq_len * kv_dim * 4).unwrap();
            let d_out = sess.alloc_managed(seq_len * q_dim * 4).unwrap();
            let d_lse = sess.alloc_managed(num_q * seq_len * 4).unwrap();
            let d_delta = sess.alloc_managed(num_q * seq_len * 4).unwrap();
            let d_do = sess.alloc_managed(seq_len * q_dim * 4).unwrap();
            let d_gq = sess.alloc_managed(seq_len * q_dim * 4).unwrap();
            let d_gk = sess.alloc_managed(seq_len * kv_dim * 4).unwrap();
            let d_gv = sess.alloc_managed(seq_len * kv_dim * 4).unwrap();
            sess.upload_f32(d_q, &q).unwrap();
            sess.upload_f32(d_k, &k).unwrap();
            sess.upload_f32(d_v, &v).unwrap();
            sess.upload_f32(d_do, &d_o).unwrap();

            sess.launch_gqa_flash_fwd(
                d_q,
                d_k,
                d_v,
                d_out,
                d_lse,
                seq_len as u32,
                num_q as u32,
                num_kv as u32,
                head_dim as u32,
                scale as f32,
            )
            .unwrap();
            sess.launch_gqa_flash_bwd(
                d_q,
                d_k,
                d_v,
                d_out,
                d_lse,
                d_delta,
                d_do,
                d_gq,
                d_gk,
                d_gv,
                seq_len as u32,
                num_q as u32,
                num_kv as u32,
                head_dim as u32,
                scale as f32,
            )
            .unwrap();

            let mut gpu_o = vec![0.0_f32; seq_len * q_dim];
            let mut gpu_dq = vec![0.0_f32; seq_len * q_dim];
            let mut gpu_dk = vec![0.0_f32; seq_len * kv_dim];
            let mut gpu_dv = vec![0.0_f32; seq_len * kv_dim];
            sess.download_f32(d_out, &mut gpu_o).unwrap();
            sess.download_f32(d_gq, &mut gpu_dq).unwrap();
            sess.download_f32(d_gk, &mut gpu_dk).unwrap();
            sess.download_f32(d_gv, &mut gpu_dv).unwrap();

            let max_err = |a: &[f32], b: &[f64]| -> f64 {
                a.iter()
                    .zip(b.iter())
                    .map(|(&x, &y)| (f64::from(x) - y).abs())
                    .fold(0.0_f64, f64::max)
            };
            let eo = max_err(&gpu_o, &ref_o);
            let edq = max_err(&gpu_dq, &ref_dq);
            let edk = max_err(&gpu_dk, &ref_dk);
            let edv = max_err(&gpu_dv, &ref_dv);
            assert!(
                eo < 1e-4 && edq < 1e-4 && edk < 1e-4 && edv < 1e-4,
                "TV-07 Flash GQA mismatch at S={seq_len}: eo={eo:.3e} edq={edq:.3e} edk={edk:.3e} edv={edv:.3e}"
            );
        }

        // 2. TV-14: Batched XA/GB^T LoRA fwd + bwd parity across rank = 4, 8, 16, 32.
        let (rows, in_d, out_d) = (37_usize, 48_usize, 32_usize);
        let x: Vec<f32> = (0..rows * in_d)
            .map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) * 0.03)
            .collect();
        let w: Vec<f32> = (0..in_d * out_d)
            .map(|i| (((i * 23 + 7) % 67) as f32 - 33.0) * 0.02)
            .collect();
        let g: Vec<f32> = (0..rows * out_d)
            .map(|i| (((i * 31 + 11) % 61) as f32 - 30.0) * 0.03)
            .collect();
        for rank in [4_usize, 8, 16, 32] {
            let scaling = 2.0_f32 / (rank as f32);
            let a: Vec<f32> = (0..in_d * rank)
                .map(|i| (((i * 11 + 5) % 53) as f32 - 26.0) * 0.02)
                .collect();
            let b: Vec<f32> = (0..rank * out_d)
                .map(|i| (((i * 13 + 9) % 59) as f32 - 29.0) * 0.02)
                .collect();
            let dx_buf = sess.alloc_managed(rows * in_d * 4).unwrap();
            let dw_buf = sess.alloc_managed(in_d * out_d * 4).unwrap();
            let da_buf = sess.alloc_managed(in_d * rank * 4).unwrap();
            let db_buf = sess.alloc_managed(rank * out_d * 4).unwrap();
            let dy_bat = sess.alloc_managed(rows * out_d * 4).unwrap();
            let dy_ref = sess.alloc_managed(rows * out_d * 4).unwrap();
            let dg_buf = sess.alloc_managed(rows * out_d * 4).unwrap();
            let dmid = sess.alloc_managed(rows * rank * 4).unwrap();
            let dga_bat = sess.alloc_managed(in_d * rank * 4).unwrap();
            let dgb_bat = sess.alloc_managed(rank * out_d * 4).unwrap();
            let ddx_bat = sess.alloc_managed(rows * in_d * 4).unwrap();
            let dga_ref = sess.alloc_managed(in_d * rank * 4).unwrap();
            let dgb_ref = sess.alloc_managed(rank * out_d * 4).unwrap();
            let ddx_ref = sess.alloc_managed(rows * in_d * 4).unwrap();

            sess.upload_f32(dx_buf, &x).unwrap();
            sess.upload_f32(dw_buf, &w).unwrap();
            sess.upload_f32(da_buf, &a).unwrap();
            sess.upload_f32(db_buf, &b).unwrap();
            sess.upload_f32(dg_buf, &g).unwrap();
            sess.upload_f32(dga_bat, &vec![0.0; in_d * rank]).unwrap();
            sess.upload_f32(dgb_bat, &vec![0.0; rank * out_d]).unwrap();
            sess.upload_f32(dga_ref, &vec![0.0; in_d * rank]).unwrap();
            sess.upload_f32(dgb_ref, &vec![0.0; rank * out_d]).unwrap();

            sess.launch_lora_fwd_batched(
                dx_buf,
                dw_buf,
                da_buf,
                db_buf,
                dmid,
                dy_bat,
                rows as u32,
                in_d as u32,
                out_d as u32,
                rank as u32,
                scaling,
            )
            .unwrap();
            sess.launch_lora_fwd(
                dx_buf,
                dw_buf,
                da_buf,
                db_buf,
                dy_ref,
                rows as u32,
                in_d as u32,
                out_d as u32,
                rank as u32,
                scaling,
            )
            .unwrap();
            sess.launch_lora_bwd_batched(
                dx_buf,
                dw_buf,
                da_buf,
                db_buf,
                dg_buf,
                dmid,
                dga_bat,
                dgb_bat,
                ddx_bat,
                rows as u32,
                in_d as u32,
                out_d as u32,
                rank as u32,
                scaling,
            )
            .unwrap();
            sess.launch_lora_bwd_db(
                dx_buf,
                da_buf,
                dg_buf,
                dgb_ref,
                rows as u32,
                in_d as u32,
                out_d as u32,
                rank as u32,
                scaling,
            )
            .unwrap();
            sess.launch_lora_bwd_da(
                dx_buf,
                db_buf,
                dg_buf,
                dga_ref,
                rows as u32,
                in_d as u32,
                out_d as u32,
                rank as u32,
                scaling,
            )
            .unwrap();
            sess.launch_lora_bwd_dx(
                dw_buf,
                da_buf,
                db_buf,
                dg_buf,
                ddx_ref,
                rows as u32,
                in_d as u32,
                out_d as u32,
                rank as u32,
                scaling,
            )
            .unwrap();

            let mut y_bat = vec![0.0_f32; rows * out_d];
            let mut y_ref = vec![0.0_f32; rows * out_d];
            let mut ga_bat = vec![0.0_f32; in_d * rank];
            let mut ga_ref = vec![0.0_f32; in_d * rank];
            let mut gb_bat = vec![0.0_f32; rank * out_d];
            let mut gb_ref = vec![0.0_f32; rank * out_d];
            let mut dx_b = vec![0.0_f32; rows * in_d];
            let mut dx_r = vec![0.0_f32; rows * in_d];
            sess.download_f32(dy_bat, &mut y_bat).unwrap();
            sess.download_f32(dy_ref, &mut y_ref).unwrap();
            sess.download_f32(dga_bat, &mut ga_bat).unwrap();
            sess.download_f32(dga_ref, &mut ga_ref).unwrap();
            sess.download_f32(dgb_bat, &mut gb_bat).unwrap();
            sess.download_f32(dgb_ref, &mut gb_ref).unwrap();
            sess.download_f32(ddx_bat, &mut dx_b).unwrap();
            sess.download_f32(ddx_ref, &mut dx_r).unwrap();

            let cmp = |u: &[f32], v: &[f32]| -> f32 {
                u.iter()
                    .zip(v.iter())
                    .map(|(&p, &q)| (p - q).abs())
                    .fold(0.0_f32, f32::max)
            };
            let ey = cmp(&y_bat, &y_ref);
            let ega = cmp(&ga_bat, &ga_ref);
            let egb = cmp(&gb_bat, &gb_ref);
            let edx = cmp(&dx_b, &dx_r);
            assert!(
                ey < 1e-4 && ega < 1e-4 && egb < 1e-4 && edx < 1e-4,
                "TV-14 batched XA mismatch at rank={rank}: ey={ey:.3e} ega={ega:.3e} egb={egb:.3e} edx={edx:.3e}"
            );
        }
    }

    /// Track 1 Live-GPU Parity & Racecheck Test: verifies all 6 mixed-precision / NF4 QLoRA
    /// kernels (`nn`/`nt` x `f16`/`bf16`/`nf4`) on non-aligned boundary shapes (`M=17, K=65, N=33`)
    /// against FP64 reference. Target of `compute-sanitizer --tool racecheck --error-exitcode 1`.
    #[test]
    fn track1_fp16_bf16_nf4_qlora_gpu_parity() {
        let handle = CudaBackendHandle::new_sm80();
        let Ok(mut sess) = handle.create_train_backward_session() else {
            return;
        };
        let qlora_ext = CudaTrainQloraExt::new(&sess).unwrap();

        let (m, in_d, out_d) = (17_usize, 65_usize, 33_usize);
        let x: Vec<f32> = (0..m * in_d)
            .map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) * 0.03)
            .collect();
        let g: Vec<f32> = (0..m * out_d)
            .map(|i| (((i * 29 + 7) % 67) as f32 - 33.0) * 0.03)
            .collect();
        let w: Vec<f32> = (0..in_d * out_d)
            .map(|i| (((i * 23 + 11) % 83) as f32 - 41.0) * 0.02)
            .collect();

        let ref_nn = |x_s: &[f32], w_s: &[f32]| -> Vec<f32> {
            let mut y = vec![0.0_f32; m * out_d];
            for r in 0..m {
                for c in 0..out_d {
                    let mut acc = 0.0_f64;
                    for k in 0..in_d {
                        acc += f64::from(x_s[r * in_d + k]) * f64::from(w_s[k * out_d + c]);
                    }
                    y[r * out_d + c] = acc as f32;
                }
            }
            y
        };
        let ref_nt = |g_s: &[f32], w_s: &[f32]| -> Vec<f32> {
            let mut dx = vec![0.0_f32; m * in_d];
            for r in 0..m {
                for k in 0..in_d {
                    let mut acc = 0.0_f64;
                    for c in 0..out_d {
                        acc += f64::from(g_s[r * out_d + c]) * f64::from(w_s[k * out_d + c]);
                    }
                    dx[r * in_d + k] = acc as f32;
                }
            }
            dx
        };
        let max_abs = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&u, &v)| (u - v).abs())
                .fold(0.0_f32, f32::max)
        };

        let dx_buf = sess.alloc_managed(m * in_d * 4).unwrap();
        let dg_buf = sess.alloc_managed(m * out_d * 4).unwrap();
        let dy_buf = sess.alloc_managed(m * out_d * 4).unwrap();
        let ddx_buf = sess.alloc_managed(m * in_d * 4).unwrap();
        sess.upload_f32(dx_buf, &x).unwrap();
        sess.upload_f32(dg_buf, &g).unwrap();

        let y_fp32_ref = ref_nn(&x, &w);
        let dx_fp32_ref = ref_nt(&g, &w);

        // 1. FP16 and BF16 nn + nt parity.
        for (prec, tol) in [
            (CudaTrainPrecision::Fp16, 1e-2_f32),
            (CudaTrainPrecision::Bf16, 3e-2_f32),
        ] {
            let (mat, bytes) =
                CudaTrainQloraExt::upload_dense_base_matrix(&mut sess, &w, prec).unwrap();
            assert_eq!(bytes, w.len() * 2);
            qlora_ext
                .launch_base_matmul_nn(
                    &sess,
                    dx_buf,
                    mat,
                    0,
                    dy_buf,
                    m as u32,
                    in_d as u32,
                    out_d as u32,
                    false,
                )
                .unwrap();
            qlora_ext
                .launch_base_matmul_nt(
                    &sess,
                    dg_buf,
                    mat,
                    ddx_buf,
                    m as u32,
                    in_d as u32,
                    out_d as u32,
                    false,
                )
                .unwrap();
            let mut y_gpu = vec![0.0_f32; m * out_d];
            let mut dx_gpu = vec![0.0_f32; m * in_d];
            sess.download_f32(dy_buf, &mut y_gpu).unwrap();
            sess.download_f32(ddx_buf, &mut dx_gpu).unwrap();
            let ey = max_abs(&y_gpu, &y_fp32_ref);
            let edx = max_abs(&dx_gpu, &dx_fp32_ref);
            assert!(
                ey < tol && edx < tol,
                "Track 1 {prec:?} parity mismatch: ey={ey:.3e} edx={edx:.3e} (tol={tol:.3e})"
            );
        }

        // 2. Double-quantized 4-bit NF4 (block_size=32) nn + nt exact dequantized parity.
        const NF4_LUT: [f32; 16] = [
            -1.0,
            -0.696_192_8,
            -0.525_073_05,
            -0.394_917_5,
            -0.284_441_38,
            -0.184_773_43,
            -0.091_050_04,
            0.0,
            0.079_580_3,
            0.160_930_2,
            0.246_112_3,
            0.337_915_24,
            0.440_709_83,
            0.562_617,
            0.722_956_84,
            1.0,
        ];
        let block_size = 32_usize;
        let num_blocks = w.len().div_ceil(block_size);
        let mut block_scales = vec![0.0_f32; num_blocks];
        for (bi, chunk) in w.chunks(block_size).enumerate() {
            block_scales[bi] = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        }
        let max_s = block_scales.iter().copied().fold(0.0_f32, f32::max);
        let super_scale = if max_s > 0.0 { max_s / 255.0 } else { 1.0 };
        let q_scales: Vec<u8> = block_scales
            .iter()
            .map(|&s| (s / super_scale).round().clamp(0.0, 255.0) as u8)
            .collect();
        let mut packed = vec![0_u8; w.len().div_ceil(2)];
        let mut w_dequant = vec![0.0_f32; w.len()];
        for (idx, &val) in w.iter().enumerate() {
            let s = f32::from(q_scales[idx / block_size]) * super_scale;
            let norm = if s > 0.0 {
                (val / s).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let mut best_q = 0_u8;
            let mut best_d = f32::INFINITY;
            for (q, &lv) in NF4_LUT.iter().enumerate() {
                let d = (norm - lv).abs();
                if d < best_d {
                    best_d = d;
                    best_q = q as u8;
                }
            }
            if idx % 2 == 0 {
                packed[idx / 2] |= best_q & 0x0F;
            } else {
                packed[idx / 2] |= (best_q & 0x0F) << 4;
            }
            w_dequant[idx] = NF4_LUT[best_q as usize] * s;
        }
        let (nf4_mat, nf4_bytes) = CudaTrainQloraExt::upload_nf4_base_matrix(
            &mut sess,
            &packed,
            &q_scales,
            super_scale,
            block_size,
        )
        .unwrap();
        assert!(nf4_bytes * 7 < w.len() * 4);
        qlora_ext
            .launch_base_matmul_nn(
                &sess,
                dx_buf,
                nf4_mat,
                0,
                dy_buf,
                m as u32,
                in_d as u32,
                out_d as u32,
                false,
            )
            .unwrap();
        qlora_ext
            .launch_base_matmul_nt(
                &sess,
                dg_buf,
                nf4_mat,
                ddx_buf,
                m as u32,
                in_d as u32,
                out_d as u32,
                false,
            )
            .unwrap();
        let mut y_nf4 = vec![0.0_f32; m * out_d];
        let mut dx_nf4 = vec![0.0_f32; m * in_d];
        sess.download_f32(dy_buf, &mut y_nf4).unwrap();
        sess.download_f32(ddx_buf, &mut dx_nf4).unwrap();
        let ey_nf4 = max_abs(&y_nf4, &ref_nn(&x, &w_dequant));
        let edx_nf4 = max_abs(&dx_nf4, &ref_nt(&g, &w_dequant));
        assert!(
            ey_nf4 < 1e-4 && edx_nf4 < 1e-4,
            "Track 1 NF4 exact dequant parity mismatch: ey={ey_nf4:.3e} edx={edx_nf4:.3e}"
        );
    }

    #[test]
    fn create_inkling2_causal_resident_fails_closed_without_live_gpu() {
        let handle = CudaBackendHandle::new_sm80();
        if handle.live_driver_and_ctx().is_some() {
            return;
        }
        let res =
            handle.create_inkling2_causal_resident(16, 16, 16, 2, 4, 4, 2, 8, 32, 4, &[], &[], &[]);
        assert!(matches!(res, Err(CoreError::Unsupported(_))));
    }
}
