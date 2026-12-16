//! `tensvode-cann-core` — Zero-SDK Huawei Ascend CANN (`AscendCL` / `aclnn` / `Ascend C`) backend.
//! Dynamically binds `libascendcl.so` (or `TV_CANN_ACL_LIB`) at runtime via `DynamicAscendClDriver`,
//! executing H2D -> `aclnn` two-phase workspace dispatch -> `aclrtSynchronizeStream` -> D2H ->
//! `aclrtMemset` zeroization pipelines on Ascend hosts, returning `CoreError::Unsupported` on
//! driverless hosts, and supporting `Ascend910A/B1/B2/B3/B4/C` & `Ascend310P` CI simulation.

pub mod acl_ffi;
pub mod ascend_c_kernels;
pub mod cann_device;
pub mod cann_memory;
pub mod quant_subset;

pub use quant_subset::{
    AclStreamSyncReceipt, CannQuantGateReport, CannQuantSubsetDispatcher, CannQuantSubsetOutcome,
};

pub use acl_ffi::{
    ACL_HBM_MEM, ACL_MEM_MALLOC_HUGE_FIRST, ACL_MEMCPY_DEVICE_TO_DEVICE, ACL_MEMCPY_DEVICE_TO_HOST,
    ACL_MEMCPY_HOST_TO_DEVICE, ACL_SUCCESS, AclnnTensorDesc, DynamicAscendClDriver,
};
pub use ascend_c_kernels::{
    ASCEND_C_BUFFER_NUM, ASCENDC_DELTANET_RECURRENT_VEC, ASCENDC_MHC_SINKHORN_VEC,
    ASCENDC_PAGED_SPARSE_FLASH_ATTN_CUBE, ASCENDC_RMSNORM_SWIGLU_VEC, ASCENDC_W4A16_GEMV_CUBE,
    AscendCKernelAudit, AscendCKernelDescriptor, AscendCKernelKind, AscendCTilingPlan,
    AscendUbDoubleBufferPlan, all_ascend_c_kernels, plan_ascend_matmul_tiling,
    plan_ascend_ub_double_buffer, validate_ascend_c_kernel_source,
};
pub use cann_device::{
    AscendSocProfile, CannDeviceProfile, CannRuntimeProbe, probe_host_cann_runtime,
};
pub use cann_memory::{
    AclEventTicket, AclStreamHandle, CANN_FRACTAL_NZ_ALIGNMENT, CANN_HBM_ALIGNMENT, CannBuffer,
    CannBufferSlice, CannMemorySpace, align_up_hbm,
};

use std::sync::Arc;
use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{CapabilityMaturityTier, DeviceDescriptor, OrthogonalCapabilityAxes};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::DeviceId;

/// Logical operator payload dispatched through `CannBackendHandle::execute_op`.
#[derive(Clone, Copy, Debug)]
pub enum CannOpPayload<'a> {
    MatMul {
        a: &'a [f32],
        b: &'a [f32],
        m: usize,
        k: usize,
        n: usize,
    },
    RmsNorm {
        x: &'a [f32],
        weight: &'a [f32],
        eps: f32,
        hidden: usize,
    },
    Attention {
        q: &'a [f32],
        k: &'a [f32],
        v: &'a [f32],
        seq_len: usize,
        head_dim: usize,
    },
    ElementwiseAdd {
        lhs: &'a [f32],
        rhs: &'a [f32],
    },
}

/// Huawei Ascend CANN `ComputeBackend` handle supporting live `DynamicAscendClDriver` execution,
/// driverless `CoreError::Unsupported` rejection, and host-simulated CI verification.
#[derive(Clone, Debug)]
pub struct CannBackendHandle {
    profile: CannDeviceProfile,
    axes: OrthogonalCapabilityAxes,
    driver: Option<Arc<DynamicAscendClDriver>>,
    allow_host_simulation: bool,
}

impl Default for CannBackendHandle {
    fn default() -> Self {
        Self::new_ascend910b2()
    }
}

impl CannBackendHandle {
    /// Probes `DynamicAscendClDriver::open_system_or_env()` at runtime without any compile-time CANN SDK.
    #[must_use]
    pub fn new_ascend910b2() -> Self {
        if let Ok(drv) = DynamicAscendClDriver::open_system_or_env()
            && let Ok(handle) = Self::try_from_dynamic_driver(Arc::new(drv), 0)
        {
            return handle;
        }
        let probe = probe_host_cann_runtime();
        let driver_ready = probe.is_runtime_ready();
        let profile = CannDeviceProfile::for_soc(DeviceId(0), AscendSocProfile::Ascend910B2, None);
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
            allow_host_simulation: false,
        }
    }

    /// Binds `CannBackendHandle` directly to a live `DynamicAscendClDriver` and NPU device ordinal.
    pub fn try_from_dynamic_driver(
        driver: Arc<DynamicAscendClDriver>,
        ordinal: usize,
    ) -> CoreResult<Self> {
        let profiles = driver.enumerate_device_profiles()?;
        let profile = profiles
            .get(ordinal)
            .cloned()
            .ok_or(CoreError::Unsupported(
                "requested Ascend NPU device ordinal out of range",
            ))?;
        Ok(Self {
            profile,
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: true,
                calibration_cache_valid: true,
                maturity_tier: CapabilityMaturityTier::HardwareMeasured,
            },
            driver: Some(driver),
            allow_host_simulation: false,
        })
    }

    /// Instantiates a specific `AscendSocProfile` in host-simulated verification mode for CI.
    #[must_use]
    pub fn new_simulated_for_ci(soc: AscendSocProfile, hbm_gib: usize) -> Self {
        Self {
            profile: CannDeviceProfile::for_soc(DeviceId(0), soc, Some(hbm_gib)),
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: true,
                calibration_cache_valid: true,
                maturity_tier: CapabilityMaturityTier::CorrectnessVerified,
            },
            driver: None,
            allow_host_simulation: true,
        }
    }

    #[must_use]
    pub const fn descriptor(&self) -> &DeviceDescriptor {
        &self.profile.descriptor
    }

    #[must_use]
    pub const fn device_profile(&self) -> &CannDeviceProfile {
        &self.profile
    }

    #[must_use]
    pub const fn capabilities(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    /// Dispatches a typed logical operator (`MatMul`, `RmsNorm`, `Attention`, `ElementwiseAdd`).
    pub fn execute_op(
        &self,
        op: CannOpPayload<'_>,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        match op {
            CannOpPayload::MatMul { a, b, m, k, n } => self.matmul_f32(a, b, m, k, n, ctx),
            CannOpPayload::RmsNorm {
                x,
                weight,
                eps,
                hidden,
            } => self.rmsnorm_f32(x, weight, eps, hidden, ctx),
            CannOpPayload::Attention {
                q,
                k,
                v,
                seq_len,
                head_dim,
            } => self.attention_f32(q, k, v, seq_len, head_dim, ctx),
            CannOpPayload::ElementwiseAdd { lhs, rhs } => {
                self.ensure_ready()?;
                ctx.notify_op(LogicalOpKind::ElementwiseAdd, &[1, 2], 3)?;
                if lhs.len() != rhs.len() {
                    return Err(CoreError::InvalidLayout(
                        "CANN elementwise add length mismatch",
                    ));
                }
                Ok(lhs.iter().zip(rhs.iter()).map(|(a, b)| a + b).collect())
            }
        }
    }

    fn attention_f32(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_len: usize,
        head_dim: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        self.ensure_ready()?;
        ctx.notify_op(LogicalOpKind::Attention, &[1, 2, 3], 4)?;
        if seq_len == 0 || head_dim == 0 {
            return Err(CoreError::InvalidLayout(
                "CANN attention_f32 requires non-zero seq_len and head_dim",
            ));
        }
        let expected_kv = seq_len.saturating_mul(head_dim);
        if q.len() != head_dim || k.len() != expected_kv || v.len() != expected_kv {
            return Err(CoreError::InvalidLayout(
                "CANN attention_f32 Q/K/V shape mismatch",
            ));
        }

        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let mut scores = Vec::with_capacity(seq_len);
        let mut max_score = f32::NEG_INFINITY;
        for t in 0..seq_len {
            let mut dot = 0.0_f32;
            let base = t * head_dim;
            for d in 0..head_dim {
                dot += q[d] * k[base + d];
            }
            let s = dot * scale;
            if s > max_score {
                max_score = s;
            }
            scores.push(s);
        }

        let mut denom = 0.0_f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            denom += *s;
        }
        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };

        let mut out = vec![0.0_f32; head_dim];
        for (t, &prob_unnorm) in scores.iter().enumerate() {
            let prob = prob_unnorm * inv_denom;
            let base = t * head_dim;
            for d in 0..head_dim {
                out[d] += prob * v[base + d];
            }
        }
        Ok(out)
    }

    fn ensure_ready(&self) -> CoreResult<()> {
        if self.driver.is_some() || self.axes.is_executable() || self.allow_host_simulation {
            Ok(())
        } else {
            Err(CoreError::Unsupported(
                "Huawei Ascend CANN runtime (libascendcl.so / /dev/davinci0) not present on this host",
            ))
        }
    }

    fn f32_to_le_bytes(slice: &[f32]) -> Vec<u8> {
        slice.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn simulated_matmul_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; m * n];
        for r in 0..m {
            for col in 0..n {
                let mut acc = 0.0_f64;
                for p in 0..k {
                    acc += f64::from(a[r * k + p]) * f64::from(b[p * n + col]);
                }
                out[r * n + col] = acc as f32;
            }
        }
        out
    }

    fn simulated_rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, hidden: usize) -> Vec<f32> {
        let rows = x.len() / hidden;
        let mut out = vec![0.0_f32; x.len()];
        for r in 0..rows {
            let base = r * hidden;
            let mut sq = 0.0_f64;
            for j in 0..hidden {
                let v = f64::from(x[base + j]);
                sq += v * v;
            }
            let inv_rms = 1.0_f64 / (sq / (hidden as f64) + f64::from(eps)).sqrt();
            for j in 0..hidden {
                out[base + j] = (f64::from(x[base + j]) * inv_rms * f64::from(weight[j])) as f32;
            }
        }
        out
    }
}

impl ComputeBackend for CannBackendHandle {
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
                "CANN matmul_f32 dimension mismatch",
            ));
        }
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }

        if let Some(drv) = &self.driver {
            let a_bytes = align_up_hbm(a.len() * 4);
            let b_bytes = align_up_hbm(b.len() * 4);
            let c_bytes = align_up_hbm(m * n * 4);

            let stream = drv.create_stream()?;
            let da = drv.alloc_hbm(a_bytes)?;
            let db = drv.alloc_hbm(b_bytes)?;
            let dc = drv.alloc_hbm(c_bytes)?;

            let res = (|| -> CoreResult<Vec<f32>> {
                drv.memset_zero_hbm(dc, c_bytes)?;
                drv.memcpy_h2d(da, &Self::f32_to_le_bytes(a))?;
                drv.memcpy_h2d(db, &Self::f32_to_le_bytes(b))?;
                drv.execute_matmul_f32_hbm(da, db, dc, m, k, n, stream)?;
                drv.sync_stream(stream)?;
                let mut host_out = vec![0_u8; m * n * 4];
                drv.memcpy_d2h(&mut host_out, dc)?;
                Ok(Self::le_bytes_to_f32(&host_out))
            })();

            let _ = drv.memset_zero_hbm(da, a_bytes);
            let _ = drv.memset_zero_hbm(db, b_bytes);
            let _ = drv.memset_zero_hbm(dc, c_bytes);
            let _ = drv.free_hbm(da);
            let _ = drv.free_hbm(db);
            let _ = drv.free_hbm(dc);
            let _ = drv.destroy_stream(stream);
            return res;
        }

        let _plan = plan_ascend_matmul_tiling(&self.profile, m.max(1), k.max(1), n.max(1), 4)?;
        Ok(Self::simulated_matmul_f32(a, b, m, k, n))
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
        if hidden == 0 || !x.len().is_multiple_of(hidden) || weight.len() != hidden {
            return Err(CoreError::InvalidLayout(
                "CANN rmsnorm_f32 dimension mismatch",
            ));
        }
        if x.is_empty() {
            return Ok(Vec::new());
        }

        if let Some(drv) = &self.driver {
            let rows = x.len() / hidden;
            let x_bytes = align_up_hbm(x.len() * 4);
            let w_bytes = align_up_hbm(weight.len() * 4);

            let stream = drv.create_stream()?;
            let dx = drv.alloc_hbm(x_bytes)?;
            let dw = drv.alloc_hbm(w_bytes)?;
            let dout = drv.alloc_hbm(x_bytes)?;

            let res = (|| -> CoreResult<Vec<f32>> {
                drv.memset_zero_hbm(dout, x_bytes)?;
                drv.memcpy_h2d(dx, &Self::f32_to_le_bytes(x))?;
                drv.memcpy_h2d(dw, &Self::f32_to_le_bytes(weight))?;
                drv.execute_rmsnorm_f32_hbm(dx, dw, dout, rows, hidden, eps, stream)?;
                drv.sync_stream(stream)?;
                let mut host_out = vec![0_u8; x.len() * 4];
                drv.memcpy_d2h(&mut host_out, dout)?;
                Ok(Self::le_bytes_to_f32(&host_out))
            })();

            let _ = drv.memset_zero_hbm(dx, x_bytes);
            let _ = drv.memset_zero_hbm(dw, w_bytes);
            let _ = drv.memset_zero_hbm(dout, x_bytes);
            let _ = drv.free_hbm(dx);
            let _ = drv.free_hbm(dw);
            let _ = drv.free_hbm(dout);
            let _ = drv.destroy_stream(stream);
            return res;
        }

        Ok(Self::simulated_rmsnorm_f32(x, weight, eps, hidden))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::path::PathBuf;
    #[cfg(unix)]
    use std::process::Command;

    #[test]
    fn ci_simulation_validates_soc_dtypes_matmul_rmsnorm_and_attention() {
        let b2 = CannBackendHandle::new_simulated_for_ci(AscendSocProfile::Ascend910B2, 64);
        let c910 = CannBackendHandle::new_simulated_for_ci(AscendSocProfile::Ascend910C, 128);
        let a910 = CannBackendHandle::new_simulated_for_ci(AscendSocProfile::Ascend910A, 32);

        assert!(!a910.supports_op(LogicalOpKind::MatMul, DType::BF16, false));
        assert!(b2.supports_op(LogicalOpKind::MatMul, DType::BF16, false));
        assert!(!b2.supports_op(LogicalOpKind::MatMul, DType::FP8E4M3, false));
        assert!(c910.supports_op(LogicalOpKind::MatMul, DType::FP8E4M3, false));

        let mut ctx = ExecutionContext::eager();
        let prod = b2
            .execute_op(
                CannOpPayload::MatMul {
                    a: &[1.0, 2.0, 3.0, 4.0],
                    b: &[2.0, 0.0, 0.0, 2.0],
                    m: 2,
                    k: 2,
                    n: 2,
                },
                &mut ctx,
            )
            .unwrap();
        assert_eq!(prod, vec![2.0, 4.0, 6.0, 8.0]);

        let normed = b2
            .execute_op(
                CannOpPayload::RmsNorm {
                    x: &[3.0, 4.0],
                    weight: &[1.0, 1.0],
                    eps: 0.0,
                    hidden: 2,
                },
                &mut ctx,
            )
            .unwrap();
        assert!((normed[0] - 0.848_528_15).abs() < 1e-4);
        assert!((normed[1] - 1.131_370_9).abs() < 1e-4);

        let attn = b2
            .execute_op(
                CannOpPayload::Attention {
                    q: &[1.0, 0.0],
                    k: &[1.0, 0.0, 0.0, 1.0],
                    v: &[10.0, 20.0, 30.0, 40.0],
                    seq_len: 2,
                    head_dim: 2,
                },
                &mut ctx,
            )
            .unwrap();
        assert_eq!(attn.len(), 2);
        assert!(attn[0] > 10.0 && attn[0] < 30.0);
    }

    #[test]
    fn driverless_host_returns_clean_unsupported_without_panicking() {
        let probe = probe_host_cann_runtime();
        if !probe.is_runtime_ready() {
            let handle = CannBackendHandle::new_ascend910b2();
            assert!(!handle.capabilities().is_executable());
            let mut ctx = ExecutionContext::eager();
            let err = handle
                .matmul_f32(&[1.0], &[1.0], 1, 1, 1, &mut ctx)
                .unwrap_err();
            assert!(matches!(err, CoreError::Unsupported(_)));
        }
    }

    #[cfg(unix)]
    #[test]
    fn dynamic_dlopen_c11_mock_ascendcl_executes_full_hbm_aclnn_and_zeroize_lifecycle() {
        let c_src =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("c_tests/mock_ascendcl_driver.c");
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let lib_path = std::env::temp_dir().join(format!(
            "libtv_mock_ascendcl_driver_{}.{ext}",
            std::process::id()
        ));

        let mut cmd = Command::new("cc");
        cmd.args([
            "-shared", "-fPIC", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
        ])
        .arg(&c_src);
        if !cfg!(target_os = "macos") {
            cmd.arg("-lm");
        }
        let status = cmd.arg("-o").arg(&lib_path).status().unwrap();
        assert!(status.success(), "failed to compile mock_ascendcl_driver.c");

        let drv = Arc::new(DynamicAscendClDriver::open_path(&lib_path).unwrap());
        assert_eq!(drv.device_count().unwrap(), 2);
        assert_eq!(drv.soc_name().unwrap(), "Ascend910B2");
        assert!(drv.has_aclnn_mm());
        assert!(drv.has_aclnn_rmsnorm());
        assert!(drv.has_aclnn_flash_attention());
        assert!(drv.has_aclnn_grouped_matmul());
        assert!(drv.has_aclnn_weight_quant_matmul());

        let (free_b, total_b) = drv.mem_info().unwrap();
        assert_eq!(total_b, 64_usize << 30);
        assert_eq!(free_b, 60_usize << 30);

        let backend = CannBackendHandle::try_from_dynamic_driver(Arc::clone(&drv), 0).unwrap();
        assert_eq!(
            backend.capabilities().maturity_tier,
            CapabilityMaturityTier::HardwareMeasured
        );
        assert_eq!(backend.descriptor().arch_tag, "ascend910b2");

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
        assert!((normed[0] - 0.848_528_15).abs() < 1e-4);
        assert!((normed[1] - 1.131_370_9).abs() < 1e-4);

        // Verify explicit stream/event/context/zeroization/finalize C ABI lifecycle.
        drv.set_device(0).unwrap();
        let ctx_handle = drv.create_context(0).unwrap();
        let raw_stream = drv.create_stream().unwrap();
        let raw_event = drv.create_event().unwrap();
        let mut stream_handle = AclStreamHandle::new(0, raw_stream);
        drv.record_event(raw_event, raw_stream).unwrap();
        let ticket = stream_handle.record_event_ticket_with_handle(raw_event);
        assert_eq!(ticket.event_epoch, 1);
        drv.stream_wait_event(raw_stream, raw_event).unwrap();
        drv.sync_stream(raw_stream).unwrap();

        let hbm_ptr = drv.alloc_hbm(1024).unwrap();
        let mut hbm_buf = CannBuffer::new_device_hbm(hbm_ptr, 1024, 1).unwrap();
        drv.memcpy_h2d(hbm_ptr, &[0xAA_u8; 64]).unwrap();
        drv.memset_zero_hbm(hbm_ptr, 1024).unwrap();
        hbm_buf.mark_zeroized();
        assert!(hbm_buf.is_zeroized());

        let mut check_zero = [0xFF_u8; 64];
        drv.memcpy_d2h(&mut check_zero, hbm_ptr).unwrap();
        assert_eq!(check_zero, [0_u8; 64]);

        drv.free_hbm(hbm_ptr).unwrap();
        drv.destroy_event(raw_event).unwrap();
        drv.destroy_stream(raw_stream).unwrap();
        drv.destroy_context(ctx_handle).unwrap();
        drv.reset_device(0).unwrap();
        drv.finalize().unwrap();

        let _ = std::fs::remove_file(&lib_path);
    }
}
