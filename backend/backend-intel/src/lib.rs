//! `tensvode-backend-intel` — Zero-SDK Intel oneAPI Level Zero / XMX `ComputeBackend`
//! covering Core Ultra Unified Memory iGPUs (Lunar Lake `xe2_lpg`, Arrow Lake-H `xe2_lpg_plus`,
//! Panther Lake `xe3_lpg`), Intel Arc Battlemage (`xe2_hpg`), and Data Center GPU Max (`xe_hpc`).

pub mod quant_subset;
pub mod xmx_kernels;
pub mod ze_ffi;

pub use quant_subset::{
    IntelQuantGateReport, IntelQuantSubsetDispatcher, IntelQuantSubsetOutcome, ZeEventReceipt,
};

use std::sync::Arc;
use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{
    BackendKind, CapabilityMaturityTier, DeviceDescriptor, OrthogonalCapabilityAxes,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult};
use tensvode_core_types::{ByteSize, DeviceId};

pub use xmx_kernels::{
    IntelXeArchProfile, UsmPlacementPolicy, XmxKernelKind, XmxLaunchPlan,
    plan_fused_rmsnorm_swiglu, plan_gated_deltanet, plan_paged_flash_attention_swa,
    plan_w4a16_xmx_gemv, xmx_kernel_source,
};
pub use ze_ffi::{DynamicLevelZeroDriver, ZeDeviceInfo, ZeEnumeratedDevice};

/// Host runtime probe summary returned by [`probe_host_intel_xpu_runtime`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntelXpuProbeReport {
    pub driver_available: bool,
    pub loaded_library_path: Option<String>,
    pub detected_devices: Vec<ZeDeviceInfo>,
    pub primary_profile: IntelXeArchProfile,
}

/// Probes the host for a live Intel oneAPI Level Zero (`libze_loader.so.1`) runtime and GPU devices.
#[must_use]
pub fn probe_host_intel_xpu_runtime() -> IntelXpuProbeReport {
    let Ok(drv) = DynamicLevelZeroDriver::open_system() else {
        return IntelXpuProbeReport {
            driver_available: false,
            loaded_library_path: None,
            detected_devices: Vec::new(),
            primary_profile: IntelXeArchProfile::Unprobed,
        };
    };
    let loaded_library_path = Some(drv.loaded_path().to_string());
    let devices = drv.enumerate_devices().unwrap_or_default();
    let detected_devices: Vec<ZeDeviceInfo> = devices.into_iter().map(|d| d.info).collect();
    let primary_profile = detected_devices
        .first()
        .map_or(IntelXeArchProfile::Unprobed, |d| {
            IntelXeArchProfile::classify_device(
                d.pci_device_id,
                &d.name,
                d.integrated_unified_memory,
            )
        });
    IntelXpuProbeReport {
        driver_available: !detected_devices.is_empty(),
        loaded_library_path,
        detected_devices,
        primary_profile,
    }
}

enum IntelXpuExecutionMode {
    DynamicLevelZero {
        driver: Arc<DynamicLevelZeroDriver>,
        device: ZeEnumeratedDevice,
    },
    CiSimulated,
    UnprobedReserved,
}

/// Intel oneAPI Level Zero / XMX `ComputeBackend` handle supporting live `dlopen` execution,
/// CI architecture simulation, and safe zero-SDK unprobed fallback.
pub struct IntelXpuBackendHandle {
    desc: DeviceDescriptor,
    axes: OrthogonalCapabilityAxes,
    profile: IntelXeArchProfile,
    usm_policy: UsmPlacementPolicy,
    mode: IntelXpuExecutionMode,
}

impl IntelXpuBackendHandle {
    /// Creates an unprobed zero-SDK backend handle reporting `Compilable` maturity.
    #[must_use]
    pub fn new_unprobed(id: DeviceId) -> Self {
        Self {
            desc: DeviceDescriptor {
                id,
                generation: 1,
                kind: BackendKind::IntelXpu,
                name: IntelXeArchProfile::Unprobed.display_name().to_string(),
                arch_tag: IntelXeArchProfile::Unprobed.arch_tag().to_string(),
                unified_memory: false,
                total_memory: ByteSize(0),
                warp_or_simd_width: 0,
                supported_dtypes: Vec::new(),
            },
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: false,
                calibration_cache_valid: false,
                maturity_tier: CapabilityMaturityTier::Compilable,
            },
            profile: IntelXeArchProfile::Unprobed,
            usm_policy: UsmPlacementPolicy::ExplicitDeviceUsm,
            mode: IntelXpuExecutionMode::UnprobedReserved,
        }
    }

    /// Creates a CI-simulated Intel XPU backend handle for Battlemage, Lunar Lake, Arrow Lake-H,
    /// Panther Lake, or Ponte Vecchio correctness verification without physical Intel hardware.
    #[must_use]
    pub fn new_simulated(id: DeviceId, profile: IntelXeArchProfile) -> Self {
        if profile == IntelXeArchProfile::Unprobed {
            return Self::new_unprobed(id);
        }
        Self {
            desc: DeviceDescriptor {
                id,
                generation: 1,
                kind: BackendKind::IntelXpu,
                name: profile.display_name().to_string(),
                arch_tag: profile.arch_tag().to_string(),
                unified_memory: profile.is_unified_memory(),
                total_memory: ByteSize(
                    usize::try_from(profile.default_memory_bytes()).unwrap_or(usize::MAX),
                ),
                warp_or_simd_width: profile.sub_group_width(),
                supported_dtypes: profile.supported_dtypes(),
            },
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: true,
                calibration_cache_valid: false,
                maturity_tier: CapabilityMaturityTier::CorrectnessVerified,
            },
            profile,
            usm_policy: UsmPlacementPolicy::for_profile(profile),
            mode: IntelXpuExecutionMode::CiSimulated,
        }
    }

    /// Constructs a live backend handle bound to a dynamically `dlopen`'d Level Zero driver.
    pub fn try_from_dynamic_driver(
        driver: Arc<DynamicLevelZeroDriver>,
        device_index: usize,
    ) -> CoreResult<Self> {
        let devices = driver.enumerate_devices()?;
        let device = devices
            .into_iter()
            .nth(device_index)
            .ok_or(CoreError::Config(
                "requested Intel Level Zero device index out of range",
            ))?;
        let profile = IntelXeArchProfile::classify_device(
            device.info.pci_device_id,
            &device.info.name,
            device.info.integrated_unified_memory,
        );
        let unified_memory = device.info.integrated_unified_memory || profile.is_unified_memory();
        let total_mem = if device.info.max_mem_alloc_size > 0 {
            device.info.max_mem_alloc_size
        } else {
            profile.default_memory_bytes()
        };
        let simd_width = if device.info.eu_simd_width >= 16 {
            device.info.eu_simd_width
        } else {
            profile.sub_group_width()
        };
        let usm_policy = if unified_memory {
            UsmPlacementPolicy::ZeroCopySharedUsm
        } else {
            UsmPlacementPolicy::ExplicitDeviceUsm
        };
        let maturity_tier = if driver.has_xmx_matmul() && driver.has_xmx_rmsnorm() {
            CapabilityMaturityTier::HardwareMeasured
        } else {
            CapabilityMaturityTier::CorrectnessVerified
        };

        Ok(Self {
            desc: DeviceDescriptor {
                id: DeviceId(device_index as u16),
                generation: 1,
                kind: BackendKind::IntelXpu,
                name: device.info.name.clone(),
                arch_tag: profile.arch_tag().to_string(),
                unified_memory,
                total_memory: ByteSize(usize::try_from(total_mem).unwrap_or(usize::MAX)),
                warp_or_simd_width: simd_width,
                supported_dtypes: profile.supported_dtypes(),
            },
            axes: OrthogonalCapabilityAxes {
                compile_feature_enabled: true,
                runtime_driver_ready: true,
                calibration_cache_valid: false,
                maturity_tier,
            },
            profile,
            usm_policy,
            mode: IntelXpuExecutionMode::DynamicLevelZero { driver, device },
        })
    }

    /// Probes the host Level Zero library and opens the specified device index.
    pub fn try_probe_system(device_index: usize) -> CoreResult<Self> {
        let driver = Arc::new(DynamicLevelZeroDriver::open_system()?);
        Self::try_from_dynamic_driver(driver, device_index)
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    #[must_use]
    pub const fn arch_profile(&self) -> IntelXeArchProfile {
        self.profile
    }

    #[must_use]
    pub const fn usm_placement_policy(&self) -> UsmPlacementPolicy {
        self.usm_policy
    }

    #[must_use]
    pub const fn is_dynamic_driver_backed(&self) -> bool {
        matches!(self.mode, IntelXpuExecutionMode::DynamicLevelZero { .. })
    }
}

fn ref_matmul_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += f64::from(a[r * k + p]) * f64::from(b[p * n + c]);
            }
            out[r * n + c] = acc as f32;
        }
    }
    out
}

fn ref_rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, hidden: usize) -> Vec<f32> {
    let rows = x.len() / hidden;
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let row_x = &x[r * hidden..(r + 1) * hidden];
        let row_o = &mut out[r * hidden..(r + 1) * hidden];
        let sq_sum: f64 = row_x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv_rms = 1.0 / (sq_sum / (hidden as f64) + f64::from(eps)).sqrt();
        for c in 0..hidden {
            row_o[c] = (f64::from(row_x[c]) * inv_rms * f64::from(weight[c])) as f32;
        }
    }
    out
}

impl ComputeBackend for IntelXpuBackendHandle {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.desc
    }

    fn supports_op(&self, op: LogicalOpKind, dtype: DType, backward: bool) -> bool {
        if !self.axes.is_executable() || !self.desc.supports_dtype(dtype) {
            return false;
        }
        if backward {
            return matches!(
                self.profile,
                IntelXeArchProfile::XeHpcPonteVecchio | IntelXeArchProfile::Xe2HpgBattlemage
            ) && matches!(
                op,
                LogicalOpKind::MatMul | LogicalOpKind::RmsNorm | LogicalOpKind::ElementwiseAdd
            );
        }
        matches!(
            op,
            LogicalOpKind::MatMul
                | LogicalOpKind::RmsNorm
                | LogicalOpKind::RoPE
                | LogicalOpKind::SwiGLU
                | LogicalOpKind::Attention
                | LogicalOpKind::LinearRecurrentScan
                | LogicalOpKind::LogSoftmax
                | LogicalOpKind::ElementwiseAdd
        )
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
        if m == 0
            || k == 0
            || n == 0
            || a.len() != m.saturating_mul(k)
            || b.len() != k.saturating_mul(n)
        {
            return Err(CoreError::InvalidLayout(
                "Intel XPU matmul_f32 dimension mismatch",
            ));
        }
        ctx.notify_op(LogicalOpKind::MatMul, &[0, 1], 2)?;
        match &self.mode {
            IntelXpuExecutionMode::DynamicLevelZero { driver, device } => {
                let use_shared = self.usm_policy == UsmPlacementPolicy::ZeroCopySharedUsm;
                if driver.has_xmx_matmul() {
                    driver.run_matmul_f32(device, use_shared, a, b, m, k, n)
                } else {
                    Err(CoreError::Unsupported(
                        "Intel Level Zero driver lacks native XMX matmul symbol tv_ze_matmul_f32 (fail-closed)",
                    ))
                }
            }
            IntelXpuExecutionMode::CiSimulated => Ok(ref_matmul_f32(a, b, m, k, n)),
            IntelXpuExecutionMode::UnprobedReserved => Err(CoreError::Unsupported(
                "Intel XPU backend is unprobed without libze_loader.so.1",
            )),
        }
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        if hidden == 0
            || x.is_empty()
            || !x.len().is_multiple_of(hidden)
            || weight.len() != hidden
            || !eps.is_finite()
            || eps < 0.0
        {
            return Err(CoreError::InvalidLayout(
                "Intel XPU rmsnorm_f32 dimension or epsilon invalid",
            ));
        }
        ctx.notify_op(LogicalOpKind::RmsNorm, &[0, 1], 2)?;
        match &self.mode {
            IntelXpuExecutionMode::DynamicLevelZero { driver, device } => {
                let use_shared = self.usm_policy == UsmPlacementPolicy::ZeroCopySharedUsm;
                if driver.has_xmx_rmsnorm() {
                    driver.run_rmsnorm_f32(device, use_shared, x, weight, eps, hidden)
                } else {
                    Err(CoreError::Unsupported(
                        "Intel Level Zero driver lacks native XMX rmsnorm symbol tv_ze_rmsnorm_f32 (fail-closed)",
                    ))
                }
            }
            IntelXpuExecutionMode::CiSimulated => Ok(ref_rmsnorm_f32(x, weight, eps, hidden)),
            IntelXpuExecutionMode::UnprobedReserved => Err(CoreError::Unsupported(
                "Intel XPU backend is unprobed without libze_loader.so.1",
            )),
        }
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
    fn all_intel_xe_arch_profiles_report_accurate_capabilities() {
        let profiles = [
            (
                IntelXeArchProfile::Xe2LpgLunarLake,
                "xe2_lpg",
                true,
                8,
                false,
                true,
            ),
            (
                IntelXeArchProfile::XeLpgPlusArrowLake,
                "xe2_lpg_plus",
                true,
                8,
                false,
                true,
            ),
            (
                IntelXeArchProfile::Xe3LpgPantherLake,
                "xe3_lpg",
                true,
                12,
                true,
                true,
            ),
            (
                IntelXeArchProfile::Xe2HpgBattlemage,
                "xe2_hpg",
                false,
                20,
                false,
                true,
            ),
            (
                IntelXeArchProfile::XeHpcPonteVecchio,
                "xe_hpc",
                false,
                128,
                false,
                false,
            ),
        ];

        for (idx, (profile, tag, unified, cores, fp8, int4)) in profiles.into_iter().enumerate() {
            assert_eq!(profile.arch_tag(), tag);
            assert_eq!(profile.is_unified_memory(), unified);
            assert_eq!(profile.xe_core_count(), cores);
            assert_eq!(profile.supports_xmx_fp8(), fp8);
            assert_eq!(profile.supports_xmx_int4(), int4);
            assert_eq!(profile.dpas_tile_shape(), (8, 16, 16));

            let handle = IntelXpuBackendHandle::new_simulated(DeviceId(idx as u16), profile);
            assert_eq!(handle.descriptor().kind, BackendKind::IntelXpu);
            assert!(handle.descriptor().has_tensor_or_simd_matrix());
            assert_eq!(
                handle.usm_placement_policy(),
                if unified {
                    UsmPlacementPolicy::ZeroCopySharedUsm
                } else {
                    UsmPlacementPolicy::ExplicitDeviceUsm
                }
            );
            assert!(handle.supports_op(LogicalOpKind::MatMul, DType::BF16, false));
            assert_eq!(
                handle.supports_op(LogicalOpKind::MatMul, DType::FP8E4M3, false),
                fp8
            );
        }
    }

    #[test]
    fn xmx_launch_planners_and_kernel_templates_cover_unified_and_discrete_gpus() {
        let lnl = IntelXeArchProfile::Xe2LpgLunarLake;
        let ptl = IntelXeArchProfile::Xe3LpgPantherLake;
        let bmg = IntelXeArchProfile::Xe2HpgBattlemage;

        let gemv_lnl = plan_w4a16_xmx_gemv(lnl, 1, 4096, 4096, 128).unwrap();
        assert_eq!(gemv_lnl.usm_policy, UsmPlacementPolicy::ZeroCopySharedUsm);
        assert!(gemv_lnl.use_cpu_vnni_prefetch);
        assert_eq!(
            (gemv_lnl.dpas_m, gemv_lnl.dpas_n, gemv_lnl.dpas_k),
            (8, 16, 16)
        );

        let gemv_bmg = plan_w4a16_xmx_gemv(bmg, 1, 4096, 4096, 128).unwrap();
        assert_eq!(gemv_bmg.usm_policy, UsmPlacementPolicy::ExplicitDeviceUsm);
        assert!(!gemv_bmg.use_cpu_vnni_prefetch);

        let fused = plan_fused_rmsnorm_swiglu(ptl, 4, 3072, 8192).unwrap();
        assert_eq!(fused.usm_policy, UsmPlacementPolicy::ZeroCopySharedUsm);
        assert_eq!(fused.sub_group_size, 16);

        let delta = plan_gated_deltanet(lnl, 1, 16, 128, 1).unwrap();
        assert!(delta.use_cpu_vnni_prefetch);

        let attn = plan_paged_flash_attention_swa(ptl, 2, 32, 8, 128, 2048, 16, 4096).unwrap();
        assert_eq!(attn.global_work_size[1], 32);
        assert_eq!(attn.global_work_size[2], 2);

        assert!(xmx_kernel_source(XmxKernelKind::W4A16Int4Gemv, lnl).contains("zeMemAllocShared"));
        assert!(xmx_kernel_source(XmxKernelKind::W4A16Int4Gemv, bmg).contains("Discrete"));
        assert!(xmx_kernel_source(XmxKernelKind::FusedRmsNormSwiGlu, ptl).contains("sub_group"));
        assert!(xmx_kernel_source(XmxKernelKind::GatedDeltaNetScan, lnl).contains("DeltaNet"));
        assert!(
            xmx_kernel_source(XmxKernelKind::PagedFlashAttentionSwa, ptl).contains("swa_window")
        );
    }

    #[test]
    fn ci_simulation_executes_matmul_and_rmsnorm_across_intel_families() {
        for profile in [
            IntelXeArchProfile::Xe2HpgBattlemage,
            IntelXeArchProfile::Xe2LpgLunarLake,
            IntelXeArchProfile::Xe3LpgPantherLake,
            IntelXeArchProfile::XeHpcPonteVecchio,
        ] {
            let backend = IntelXpuBackendHandle::new_simulated(DeviceId(0), profile);
            let mut ctx = ExecutionContext::eager();
            let c = backend
                .matmul_f32(
                    &[1.0, 2.0, 3.0, 4.0],
                    &[3.0, 1.0, 2.0, 5.0],
                    2,
                    2,
                    2,
                    &mut ctx,
                )
                .unwrap();
            assert_eq!(c, vec![7.0, 11.0, 17.0, 23.0]);

            let normed = backend
                .rmsnorm_f32(&[3.0, 4.0], &[1.0, 1.0], 0.0, 2, &mut ctx)
                .unwrap();
            assert!((normed[0] - 0.848_528_15).abs() < 1e-4);
            assert!((normed[1] - 1.131_370_9).abs() < 1e-4);
        }

        let unprobed = IntelXpuBackendHandle::new_unprobed(DeviceId(9));
        assert!(!unprobed.capability_axes().is_executable());
        let mut ctx = ExecutionContext::eager();
        assert!(matches!(
            unprobed.matmul_f32(&[1.0], &[1.0], 1, 1, 1, &mut ctx),
            Err(CoreError::Unsupported(_))
        ));
        let _report = probe_host_intel_xpu_runtime();
    }

    #[cfg(unix)]
    #[test]
    fn dynamic_dlopen_c11_mock_level_zero_executes_shared_and_device_usm_with_zeroize() {
        let c_src =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("c_tests/mock_level_zero_driver.c");
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let lib_path = std::env::temp_dir().join(format!(
            "libtv_mock_level_zero_driver_{}.{ext}",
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
        assert!(
            status.success(),
            "failed to compile mock_level_zero_driver.c"
        );

        let drv = Arc::new(DynamicLevelZeroDriver::open_path(&lib_path).unwrap());
        assert!(drv.has_xmx_matmul());
        assert!(drv.has_xmx_rmsnorm());

        let devices = drv.enumerate_devices().unwrap();
        assert_eq!(devices.len(), 2);
        assert!(devices[0].info.integrated_unified_memory);
        assert_eq!(devices[0].info.pci_device_id, 0x64A0);
        assert!(!devices[1].info.integrated_unified_memory);
        assert_eq!(devices[1].info.pci_device_id, 0xE20B);

        // Device 0: Core Ultra Series 2 Lunar Lake (zeMemAllocShared zero-copy unified memory)
        let lunar = IntelXpuBackendHandle::try_from_dynamic_driver(Arc::clone(&drv), 0).unwrap();
        assert_eq!(lunar.arch_profile(), IntelXeArchProfile::Xe2LpgLunarLake);
        assert_eq!(
            lunar.usm_placement_policy(),
            UsmPlacementPolicy::ZeroCopySharedUsm
        );
        assert_eq!(
            lunar.capability_axes().maturity_tier,
            CapabilityMaturityTier::HardwareMeasured
        );
        assert!(lunar.is_dynamic_driver_backed());

        // Device 1: Intel Arc B580 Battlemage (zeMemAllocDevice discrete GDDR6)
        let bmg = IntelXpuBackendHandle::try_from_dynamic_driver(Arc::clone(&drv), 1).unwrap();
        assert_eq!(bmg.arch_profile(), IntelXeArchProfile::Xe2HpgBattlemage);
        assert_eq!(
            bmg.usm_placement_policy(),
            UsmPlacementPolicy::ExplicitDeviceUsm
        );

        let mut ctx = ExecutionContext::eager();
        for backend in [&lunar, &bmg] {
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
        }

        // Direct Level Zero C ABI verification: Shared/Device alloc -> H2D -> Sync -> D2H -> Zeroize -> Verify 0
        let dev0 = &devices[0];
        let ze_ctx = drv.create_context(dev0).unwrap();
        let cmd_list = drv.create_immediate_command_list(ze_ctx, dev0).unwrap();
        let shared_buf = drv.alloc_shared(ze_ctx, dev0, 16, 64).unwrap();
        let device_buf = drv.alloc_device(ze_ctx, dev0, 16, 64).unwrap();

        let payload = [1.5_f32, -2.25, 3.75, 4.5];
        drv.memcpy_h2d_f32(cmd_list, shared_buf, &payload).unwrap();
        drv.memcpy_h2d_f32(cmd_list, device_buf, &payload).unwrap();
        drv.host_synchronize(cmd_list).unwrap();

        let mut readback = [0.0_f32; 4];
        drv.memcpy_d2h_f32(cmd_list, &mut readback, shared_buf)
            .unwrap();
        assert_eq!(readback, payload);

        drv.zeroize_mem(cmd_list, shared_buf, 16).unwrap();
        drv.zeroize_mem(cmd_list, device_buf, 16).unwrap();
        drv.host_synchronize(cmd_list).unwrap();

        drv.memcpy_d2h_f32(cmd_list, &mut readback, shared_buf)
            .unwrap();
        assert_eq!(readback, [0.0_f32; 4]);
        drv.memcpy_d2h_f32(cmd_list, &mut readback, device_buf)
            .unwrap();
        assert_eq!(readback, [0.0_f32; 4]);

        drv.free_mem(ze_ctx, shared_buf).unwrap();
        drv.free_mem(ze_ctx, device_buf).unwrap();
        drv.destroy_command_list(cmd_list).unwrap();
        drv.destroy_context(ze_ctx).unwrap();

        let _ = std::fs::remove_file(&lib_path);
    }

    #[cfg(unix)]
    #[test]
    fn dynamic_level_zero_missing_private_xmx_symbols_fails_closed_unsupported() {
        let c_src =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("c_tests/mock_level_zero_driver.c");
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let lib_path = std::env::temp_dir().join(format!(
            "libtv_mock_level_zero_no_xmx_{}.{ext}",
            std::process::id()
        ));

        let mut cmd = Command::new("cc");
        cmd.args([
            "-shared",
            "-fPIC",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-DMOCK_ZE_OMIT_PRIVATE_XMX",
        ])
        .arg(&c_src);
        if !cfg!(target_os = "macos") {
            cmd.arg("-lm");
        }
        let status = cmd.arg("-o").arg(&lib_path).status().unwrap();
        assert!(
            status.success(),
            "failed to compile no-XMX mock Level Zero driver"
        );

        let drv = Arc::new(DynamicLevelZeroDriver::open_path(&lib_path).unwrap());
        assert!(!drv.has_xmx_matmul());
        assert!(!drv.has_xmx_rmsnorm());

        let handle = IntelXpuBackendHandle::try_from_dynamic_driver(drv, 0).unwrap();
        let mut ctx = ExecutionContext::eager();
        assert!(matches!(
            handle.matmul_f32(&[1.0, 2.0], &[3.0, 4.0], 1, 2, 1, &mut ctx),
            Err(CoreError::Unsupported(_))
        ));
        assert!(matches!(
            handle.rmsnorm_f32(&[3.0, 4.0], &[1.0, 1.0], 1e-6, 2, &mut ctx),
            Err(CoreError::Unsupported(_))
        ));
        let _ = std::fs::remove_file(&lib_path);
    }
}
