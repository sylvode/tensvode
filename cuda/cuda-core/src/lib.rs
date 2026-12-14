//! `tensvode-cuda-core` — Zero-SDK-compiled NVIDIA GPU `ComputeBackend` facade.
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
use tensvode_cuda_kernels::{
    CudaGgufLayerRef, CudaGgufMatrixRef, CudaGgufResidentSession, CudaGgufResidentSpec,
    CudaResidentDecodeSession, CudaResidentLayerWeightsRef, CudaResidentPrecision,
    CudaResidentSpec, CudaResidentTpSession, PTX_TV_MATMUL_F32_NUL, PTX_TV_RMSNORM_F32_NUL,
    select_pipeline_strategy,
};
pub use tensvode_cuda_kernels::{
    CudaGgufLayerRef as CudaCoreGgufLayerRef, CudaGgufMatrixRef as CudaCoreGgufMatrixRef,
    CudaGgufResidentSpec as CudaCoreGgufResidentSpec, CudaGgufSlabExecutor, CudaInk2MoeQuantKind,
    CudaInkling2Config, CudaInkling2HeaderUpload, CudaInkling2LayerUpload,
    CudaInkling2LoopLayerUpload, CudaQwen4AttnUpload, CudaQwen4Config, CudaQwen4DeltaNetUpload,
    CudaQwen4ExpertSlabUpload, CudaQwen4FullAttnUpload, CudaQwen4HcUpload, CudaQwen4LayerUpload,
    CudaQwen4MatrixUpload, CudaQwen4ModelUpload, CudaQwen4MoeUpload, CudaQwen4PleUpload,
    CudaResidentInkling2Session, CudaResidentQwen4Session, CudaTrainBackwardSession,
    ggml_cuda_block_layout, qwen4_cuda_block_layout,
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
}
