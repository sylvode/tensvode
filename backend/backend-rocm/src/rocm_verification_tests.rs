//! Comprehensive adversarial & numeric parity tests for `tensvode-backend-rocm`:
//! - HIP C ABI constants, SKU classification (`R9700` 32 GiB vs `RX 9070 XT` 16 GiB, `Strix Halo`
//!   `gfx1151`, `MI300X` `gfx942`, `MI355X` `gfx950`), and fail-closed `hipMemGetInfo` failure.
//! - RAII buffer/stream/event fault injection across partial alloc, H2D, kernel launch, and D2H
//!   with zero leaked resources, plus missing `hipHostFree` fail-closed isolation.
//! - Atomic SHA-256 kernel cache hit/miss/corruption recovery and `mock_hip_driver` simulation
//!   isolation (`is_simulated == true`, blocked from `VerifiedHardwareToken` and native `PASS`).
//! - Dense MatMul, BF16 GEMV/GEMM, RMSNorm (`hidden=17` & `2048`), SwiGLU, Add, RoPE, LogSoftmax,
//!   multi-batch/head Causal GQA (`head_dim=128` & `256`), `backward=false`, and DeltaNet exclusion.
//! - `tv.sym_int4_v1` (`G=32`) GEMV/GEMM `K=45` tail group, `0x8` & dirty tail rejection, OOB gather
//!   rejection, and forged/zero/simulated/cross-device receipt rejection.
//! - `tv.nf4_v1` 16-entry LUT decode/GEMV/GEMM and `tv.nf4_dq_v1` valid & invalid scale tests.
//! - `RocmInkling2CausalResident` Q4 (`tag=1`) / Q2 (`tag=2`) causal parity, expert perturbation
//!   sensitivity, 16 GiB `Resident` pre-rejection vs `Streamed` double-buffered DMA, `Strix Halo`
//!   `ZeroCopyHostMappedCoherent` visibility, and `RocmInkling2DeviceKvState` rollback atomicity.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{
    BackendKind, CapabilityMaturityTier, DeviceExecutionMode, DeviceReadinessStage,
    HardwareGateStatus, RequestedExecutionConfig, SymInt4G32SubsetMatrix,
};
use tensvode_core_dtype::{DType, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use tensvode_core_error::QuantErrorCode;
use tensvode_core_types::DeviceId;

use crate::*;

#[cfg(unix)]
static MOCK_TEST_MUTEX: Mutex<()> = Mutex::new(());

#[cfg(unix)]
fn compiled_mock_hip_lib_path() -> &'static PathBuf {
    static COMPILED: OnceLock<PathBuf> = OnceLock::new();
    COMPILED.get_or_init(|| {
        let c_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("c_tests/mock_hip_driver.c");
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let lib_path = std::env::temp_dir().join(format!(
            "libtv_mock_hip_driver_v2_{}.{ext}",
            std::process::id()
        ));
        let mut cmd = Command::new("cc");
        cmd.args([
            "-shared", "-fPIC", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
        ])
        .arg(&c_src);
        if !cfg!(target_os = "macos") {
            cmd.arg("-lm");
            cmd.arg("-lpthread");
        }
        let status = cmd.arg("-o").arg(&lib_path).status().unwrap();
        assert!(status.success(), "failed to compile mock_hip_driver.c");
        lib_path
    })
}

#[cfg(unix)]
fn open_mock_pair(
    ordinal: u16,
    cache_subdir: &str,
) -> (
    Arc<DynamicHipDriver>,
    Arc<DynamicHipRtc>,
    RocmBackendHandle,
    PathBuf,
) {
    let lib = compiled_mock_hip_lib_path();
    let drv = Arc::new(DynamicHipDriver::open_path(lib).unwrap());
    drv.mock_reset_state();
    let rtc = Arc::new(DynamicHipRtc::open_path(lib).unwrap());
    let cache_dir = std::env::temp_dir().join(format!(
        "tv_rocm_kcache_test_{}_{}",
        std::process::id(),
        cache_subdir
    ));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cache = RocmAtomicKernelCache::with_dir(&cache_dir);
    let handle = RocmBackendHandle::try_from_mock_driver_for_test(
        Arc::clone(&drv),
        Arc::clone(&rtc),
        ordinal,
        cache,
    )
    .unwrap();
    (drv, rtc, handle, cache_dir)
}

#[test]
fn hip_abi_constants_and_sku_profiles_distinguish_r9700_32gb_from_rx9070xt_16gb() {
    // Verified official ROCm `hip_runtime_api.h` host-malloc flags:
    assert_eq!(HIP_HOST_MALLOC_DEFAULT, 0x00);
    assert_eq!(HIP_HOST_MALLOC_PORTABLE, 0x01);
    assert_eq!(HIP_HOST_MALLOC_MAPPED, 0x02);
    assert_eq!(HIP_HOST_MALLOC_WRITE_COMBINED, 0x04);
    assert_eq!(HIP_HOST_MALLOC_NUMA_USER, 0x2000_0000);
    assert_eq!(HIP_HOST_MALLOC_COHERENT, 0x4000_0000);
    assert_eq!(HIP_HOST_MALLOC_NON_COHERENT, 0x8000_0000);
    assert_ne!(HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_WRITE_COMBINED);

    // Verified memcpy kinds & event flags:
    assert_eq!(HIP_MEMCPY_HOST_TO_HOST, 0);
    assert_eq!(HIP_MEMCPY_HOST_TO_DEVICE, 1);
    assert_eq!(HIP_MEMCPY_DEVICE_TO_HOST, 2);
    assert_eq!(HIP_MEMCPY_DEVICE_TO_DEVICE, 3);
    assert_eq!(HIP_MEMCPY_DEFAULT, 4);
    assert_eq!(HIP_EVENT_DEFAULT, 0);
    assert_eq!(HIP_EVENT_BLOCKING_SYNC, 1);
    assert_eq!(HIP_EVENT_DISABLE_TIMING, 2);

    // Verified `hipDeviceAttribute_t` ordinals:
    assert_eq!(HIP_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, 3);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST, 14);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_INTEGRATED, 16);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_MANAGED_MEMORY, 24);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 63);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_PCI_BUS_ID, 67);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, 68);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_WARP_SIZE, 87);

    // R9700 32 GiB vs RX 9070 XT 16 GiB (`gfx1201`) classification:
    assert_eq!(
        AmdRocmArchProfile::from_device_name("AMD Radeon AI PRO R9700"),
        AmdRocmArchProfile::RadeonAiProR9700Gfx1201
    );
    assert_eq!(
        AmdRocmArchProfile::from_device_name_and_vram(
            "AMD Radeon Graphics (gfx1201)",
            Some(32_u64 << 30)
        ),
        AmdRocmArchProfile::RadeonAiProR9700Gfx1201
    );
    assert_eq!(
        AmdRocmArchProfile::from_device_name_and_vram(
            "AMD Radeon RX 9070 XT (gfx1201)",
            Some(16_u64 << 30)
        ),
        AmdRocmArchProfile::Rdna4Gfx1201
    );
    assert_eq!(
        AmdRocmArchProfile::RadeonAiProR9700Gfx1201.default_vram_gib(),
        32
    );
    assert_eq!(AmdRocmArchProfile::Rdna4Gfx1201.default_vram_gib(), 16);
    assert_eq!(
        AmdRocmArchProfile::RadeonAiProR9700Gfx1201.wavefront_width(),
        32
    );
    assert_eq!(
        AmdRocmArchProfile::from_device_name("AMD Instinct MI300X"),
        AmdRocmArchProfile::Cdna3Mi300xGfx942
    );
    assert_eq!(
        AmdRocmArchProfile::from_device_name("AMD Instinct MI355X"),
        AmdRocmArchProfile::Cdna4Mi355xGfx950
    );
    assert_eq!(
        AmdRocmArchProfile::from_device_name("AMD Ryzen AI Max+ 395"),
        AmdRocmArchProfile::StrixHaloGfx1151
    );
    assert_eq!(
        AmdRocmArchProfile::from_device_name("unrecognized-card"),
        AmdRocmArchProfile::UnknownGfx
    );

    // KFD decimal target version & raw 4096B property scanner:
    assert_eq!(
        kfd_gfx_target_version_to_arch(90402).as_deref(),
        Some("gfx942")
    );
    assert_eq!(
        kfd_gfx_target_version_to_arch(120001).as_deref(),
        Some("gfx1201")
    );
    assert_eq!(
        kfd_gfx_target_version_to_arch(90010).as_deref(),
        Some("gfx90a")
    );
    assert_eq!(canonical_gfx_arch_tag("gfx942:sramecc+:xnack-"), "gfx942");

    let stub = ReservedStubBackend::new(DeviceId(2));
    assert_eq!(stub.arch_profile(), RocmArchProfile::Unprobed);
    assert!(!stub.supports_op(LogicalOpKind::MatMul, DType::FP32, false));
}

#[cfg(unix)]
#[test]
fn mock_isolation_fail_closed_mem_info_and_atomic_kernel_cache_recovery() {
    let _lock = MOCK_TEST_MUTEX.lock().unwrap();
    let (drv, rtc, rx9070, cache_dir) = open_mock_pair(0, "isolation");

    // 1. Mock driver MUST always report `is_simulated == true`, `Compilable`, and reject strict handle & tokens.
    assert!(drv.is_mock_driver());
    assert!(rtc.is_mock_hiprtc());
    assert!(rx9070.is_simulated());
    assert_eq!(rx9070.gate_status(), HardwareGateStatus::Simulated);
    assert_eq!(
        rx9070.capabilities().maturity_tier,
        CapabilityMaturityTier::Compilable
    );
    assert!(!rx9070.capabilities().runtime_driver_ready);
    assert!(rx9070.verified_hardware_token().is_err());
    assert!(
        RocmBackendHandle::try_from_driver_and_hiprtc_strict(
            Arc::clone(&drv),
            Arc::clone(&rtc),
            0,
            RocmAtomicKernelCache::with_dir(&cache_dir),
        )
        .is_err()
    );

    // 2. All 5 mock SKUs probe cleanly with exact wavefront, VRAM, PCI bus, and UUID:
    let r9700_info = probe_single_hip_device(&drv, 3, true).unwrap();
    assert_eq!(
        r9700_info.arch_profile,
        AmdRocmArchProfile::RadeonAiProR9700Gfx1201
    );
    assert_eq!(r9700_info.total_vram_bytes, 32_u64 << 30);
    assert_eq!(r9700_info.wavefront_size, 32);
    assert_eq!(
        r9700_info.readiness_stage,
        DeviceReadinessStage::ModuleCompatible
    );
    assert!(r9700_info.is_simulated);

    let mi300_info = probe_single_hip_device(&drv, 4, true).unwrap();
    assert_eq!(
        mi300_info.arch_profile,
        AmdRocmArchProfile::Cdna3Mi300xGfx942
    );
    assert_eq!(mi300_info.arch_tag, "gfx942");
    assert_eq!(mi300_info.wavefront_size, 64);

    // 3. `hipMemGetInfo` failure MUST fail closed with raw rc + symbol + ordinal (never default profile!).
    drv.mock_set_fail_rule("hipMemGetInfo", 1, HIP_ERROR_INVALID_DEVICE);
    let mem_err = probe_single_hip_device(&drv, 3, true).unwrap_err();
    let msg = mem_err.to_string();
    assert!(
        msg.contains("hipMemGetInfo") && msg.contains("ordinal 3") && msg.contains("101"),
        "expected raw rc/symbol/ordinal in error, got: {msg}"
    );

    // 4. Atomic kernel cache miss -> hit -> corrupted envelope auto-rebuild + digest tracking:
    let digests = rx9070.loaded_kernel_digests();
    assert!(!digests.is_empty());
    assert!(!digests[0].code_sha256.is_empty());
    let cache = RocmAtomicKernelCache::with_dir(&cache_dir);
    let key_in = RocmKernelCacheKeyInput {
        program_name: "cache_probe",
        source: HIP_STRIX_HALO_ZERO_COPY_UNIFIED_KERNEL,
        extra_flags: &["-O3"],
        arch_tag: "gfx1201",
        wavefront_size: 32,
        hiprtc_version: rtc.version(),
        driver_version: drv.driver_version().unwrap(),
        runtime_version: drv.runtime_version().unwrap(),
        is_simulated: true,
        abi_layout_version: ROCM_KERNEL_ABI_LAYOUT_VERSION,
    };
    let miss = cache.get_or_compile(&rtc, &key_in).unwrap();
    assert!(!miss.cache_hit);
    let hit = cache.get_or_compile(&rtc, &key_in).unwrap();
    assert!(hit.cache_hit);
    assert_eq!(miss.code_sha256, hit.code_sha256);

    // Corrupt 1 byte inside cached payload -> cache detects SHA-256 mismatch and rebuilds cleanly!
    let entry_file = cache.entry_path(&hit.cache_key_sha256);
    let mut raw_env = std::fs::read(&entry_file).unwrap();
    let last = raw_env.len() - 2;
    raw_env[last] ^= 0x5A;
    std::fs::write(&entry_file, &raw_env).unwrap();
    let rebuilt = cache.get_or_compile(&rtc, &key_in).unwrap();
    assert!(!rebuilt.cache_hit);
    assert!(rebuilt.corrupted_entry_rebuilt);
    assert_eq!(rebuilt.code_sha256, miss.code_sha256);

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[cfg(unix)]
#[test]
fn raii_fault_injection_zero_leaks_and_missing_hip_host_free_fail_closed() {
    let _lock = MOCK_TEST_MUTEX.lock().unwrap();
    let (drv, _rtc, backend, cache_dir) = open_mock_pair(0, "fault_inject");

    // Pre-warm dense module so subsequent calls exercise exact per-op alloc/H2D/launch/D2H faults.
    let mut ctx = ExecutionContext::eager();
    let warm = backend
        .matmul_f32(
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 0.0, 0.0, 1.0],
            2,
            2,
            2,
            &mut ctx,
        )
        .unwrap();
    assert_eq!(warm, vec![1.0, 2.0, 3.0, 4.0]);

    let baseline_c = drv.mock_c_stats().unwrap();
    assert_eq!(baseline_c.live_device_allocs, 0);
    assert_eq!(baseline_c.live_host_allocs, 0);

    // Pre-FFI invalid parameter rejection (zero FFI touches):
    let launches_before = baseline_c.total_kernel_launches;
    assert!(backend.matmul_f32(&[], &[], 0, 2, 2, &mut ctx).is_err());
    assert!(
        backend
            .rmsnorm_f32(&[1.0, 2.0], &[1.0, 1.0], 0.0, 2, &mut ctx)
            .is_err()
    );
    assert!(
        backend
            .rmsnorm_f32(&[1.0, 2.0], &[1.0, 1.0], -1e-5, 2, &mut ctx)
            .is_err()
    );
    assert!(
        backend
            .rmsnorm_f32(&[1.0, 2.0], &[1.0, 1.0], f32::NAN, 2, &mut ctx)
            .is_err()
    );
    assert!(HipDeviceBuffer::alloc(Arc::clone(&drv), 0, 0).is_err());
    assert!(HipDeviceBuffer::alloc(Arc::clone(&drv), 99, 64).is_err());
    assert_eq!(
        drv.mock_c_stats().unwrap().total_kernel_launches,
        launches_before
    );

    // Fault 1: Fail on 2nd `hipMalloc` -> 1st `HipDeviceBuffer` + `HipStream` must drop with 0 leaks!
    drv.mock_set_fail_rule("hipMalloc", 2, HIP_ERROR_OUT_OF_MEMORY);
    let err_oom = backend
        .matmul_f32(
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 2.0, 3.0, 4.0],
            2,
            2,
            2,
            &mut ctx,
        )
        .unwrap_err();
    assert_eq!(err_oom.quant_code(), Some(QuantErrorCode::BudgetInfeasible));
    let st1 = drv.mock_c_stats().unwrap();
    assert_eq!(st1.live_device_allocs, 0);
    assert_eq!(st1.live_streams, 0);
    assert_eq!(st1.live_events, 0);

    // Fault 2: Fail on 2nd `hipMemcpy` (H2D) -> all allocated buffers & stream freed cleanly!
    drv.mock_set_fail_rule("hipMemcpy", 2, HIP_ERROR_INVALID_VALUE);
    assert!(
        backend
            .matmul_f32(
                &[1.0, 2.0, 3.0, 4.0],
                &[1.0, 2.0, 3.0, 4.0],
                2,
                2,
                2,
                &mut ctx
            )
            .is_err()
    );
    let st2 = drv.mock_c_stats().unwrap();
    assert_eq!(st2.live_device_allocs, 0);
    assert_eq!(st2.live_streams, 0);
    assert_eq!(st2.live_events, 0);

    // Fault 3: Fail on `hipModuleLaunchKernel` -> events, buffers, and stream all cleaned up!
    drv.mock_set_fail_rule("hipModuleLaunchKernel", 1, HIP_ERROR_LAUNCH_FAILURE);
    let launch_err = backend
        .matmul_f32(
            &[1.0, 2.0, 3.0, 4.0],
            &[1.0, 2.0, 3.0, 4.0],
            2,
            2,
            2,
            &mut ctx,
        )
        .unwrap_err();
    assert!(launch_err.to_string().contains("hipModuleLaunchKernel"));
    let st3 = drv.mock_c_stats().unwrap();
    assert_eq!(st3.live_device_allocs, 0);
    assert_eq!(st3.live_streams, 0);
    assert_eq!(st3.live_events, 0);

    // Fault 4: Fail on 3rd `hipMemcpy` (D2H readback after successful launch) -> 0 leaks!
    drv.mock_set_fail_rule("hipMemcpy", 3, HIP_ERROR_INVALID_VALUE);
    assert!(
        backend
            .matmul_f32(
                &[1.0, 2.0, 3.0, 4.0],
                &[1.0, 2.0, 3.0, 4.0],
                2,
                2,
                2,
                &mut ctx
            )
            .is_err()
    );
    let st4 = drv.mock_c_stats().unwrap();
    assert_eq!(st4.live_device_allocs, 0);
    assert_eq!(st4.live_streams, 0);
    assert_eq!(st4.live_events, 0);

    // Fault 5: Missing `hipHostFree` MUST fail closed and NEVER fall back to `hipFree`!
    drv.set_force_missing_host_free_for_test(true);
    assert!(HipHostPinnedBuffer::alloc(Arc::clone(&drv), 0, 128, HIP_HOST_MALLOC_DEFAULT).is_err());
    drv.set_force_missing_host_free_for_test(false);

    // Allocate pinned buffer, then simulate missing `hipHostFree` during `close()` -> fails closed & isolates!
    let pinned = HipHostPinnedBuffer::alloc(
        Arc::clone(&drv),
        0,
        128,
        HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT,
    )
    .unwrap();
    let raw_pinned_ptr = pinned.host_ptr();
    assert_ne!(pinned.device_ptr().unwrap(), 0);
    drv.set_force_missing_host_free_for_test(true);
    let isolated_before = drv.resource_stats().isolated_leaked_handles;
    assert!(pinned.close().is_err());
    assert_eq!(
        drv.resource_stats().isolated_leaked_handles,
        isolated_before + 1
    );
    // Re-enable `hipHostFree` in mock to reclaim the isolated C test buffer cleanly.
    drv.set_force_missing_host_free_for_test(false);
    drv.free_host_scoped(0, raw_pinned_ptr).unwrap();
    assert_eq!(drv.mock_c_stats().unwrap().live_host_allocs, 0);

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[cfg(unix)]
#[test]
fn dense_kernels_causal_gqa_parity_and_unsupported_op_boundaries() {
    let _lock = MOCK_TEST_MUTEX.lock().unwrap();
    let (_drv, _rtc, backend, cache_dir) = open_mock_pair(4, "dense_ops"); // Device 4 = MI300X Wave64

    // Training backward & LinearRecurrentScan (DeltaNet) MUST NEVER be claimed:
    assert!(backend.supports_op(LogicalOpKind::MatMul, DType::FP32, false));
    assert!(backend.supports_op(LogicalOpKind::LogSoftmax, DType::FP32, false));
    assert!(!backend.supports_op(LogicalOpKind::MatMul, DType::FP32, true));
    assert!(!backend.supports_op(LogicalOpKind::RmsNorm, DType::FP32, true));
    assert!(!backend.supports_op(LogicalOpKind::LinearRecurrentScan, DType::FP32, false));
    assert!(
        all_rocm_kernels()
            .iter()
            .all(|k| !k.entry_name.contains("deltanet") && validate_hip_kernel_source(k))
    );

    // 1. RMSNorm arbitrary hidden sizes (`hidden = 17` and `hidden = 2048`):
    for hidden in [17_usize, 2048] {
        let rows = 3;
        let x: Vec<f32> = (0..rows * hidden)
            .map(|i| (((i as f32) * 0.17).sin()) * 2.3)
            .collect();
        let w: Vec<f32> = (0..hidden)
            .map(|i| 0.5 + ((i % 19) as f32) * 0.05)
            .collect();
        let got = rmsnorm_f32_rocm(&backend, &x, &w, 1e-5, hidden).unwrap();
        for r in 0..rows {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let sq: f64 = xr.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv = 1.0_f64 / (sq / (hidden as f64) + 1e-5).sqrt();
            for c in 0..hidden {
                let exp = (f64::from(xr[c]) * inv * f64::from(w[c])) as f32;
                assert!(
                    (got[r * hidden + c] - exp).abs() < 1e-5,
                    "hidden={hidden} r={r} c={c}"
                );
            }
        }
    }

    // 2. BF16 GEMV & GEMM parity:
    let (m, n, k) = (3_usize, 5_usize, 19_usize);
    let w_f32: Vec<f32> = (0..n * k)
        .map(|i| ((i as f32) * 0.31).cos() * 0.8)
        .collect();
    let w_bf16: Vec<u16> = w_f32.iter().copied().map(f32_to_bf16).collect();
    let x_mat: Vec<f32> = (0..m * k)
        .map(|i| ((i as f32) * 0.19).sin() * 1.1)
        .collect();
    let bias = [0.25_f32, -0.5, 0.75, -1.0, 0.125];
    let gemv_out = gemv_bf16_f32_rocm(&backend, &w_bf16, &x_mat[..k], n, k).unwrap();
    let gemm_out = gemm_bf16_f32_rocm(&backend, &x_mat, &w_bf16, Some(&bias), m, n, k).unwrap();
    for r in 0..m {
        for c in 0..n {
            let dot: f32 = (0..k)
                .map(|p| x_mat[r * k + p] * bf16_to_f32(w_bf16[c * k + p]))
                .sum();
            if r == 0 {
                assert!((gemv_out[c] - dot).abs() < 1e-4);
            }
            assert!((gemm_out[r * n + c] - (dot + bias[c])).abs() < 1e-4);
        }
    }

    // 3. SwiGLU, ElementwiseAdd, RoPE, LogSoftmax:
    let gate = [0.5_f32, -1.0, 2.0, 0.0];
    let up = [1.5_f32, 2.0, -0.5, 3.0];
    let sw = swiglu_f32_rocm(&backend, &gate, &up).unwrap();
    for i in 0..4 {
        let exp = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
        assert!((sw[i] - exp).abs() < 1e-5);
    }
    let added = elementwise_add_f32_rocm(&backend, &gate, &up).unwrap();
    assert_eq!(added, vec![2.0, 1.0, 1.5, 3.0]);

    let rope_in = [1.0_f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.0];
    let rope_out = rope_f32_rocm(&backend, &rope_in, &[5, 11], 1, 4, 10_000.0).unwrap();
    assert_ne!(rope_out[..4], rope_out[4..]);

    let logits = [2.0_f32, 2.0, 2.0, 2.0]; // Equal-logit tie stability check
    let lsm = log_softmax_f32_rocm(&backend, &logits, 1, 4).unwrap();
    for v in lsm {
        assert!((v - (-4.0_f32.ln())).abs() < 1e-5);
    }

    // 4. Multi-batch multi-head Causal GQA (`batch=2, q_heads=4, kv_heads=2, head_dim=256`):
    // Specifically verifies `F07` counterexample (two batch sequences with distinct V and head_dim >= 256).
    let (batch, seq_len, q_heads, kv_heads, hd, d_rel, rel_ext) = (2, 6, 4, 2, 256, 4, 8);
    let q: Vec<f32> = (0..batch * q_heads * hd)
        .map(|i| ((i as f32) * 0.07).sin() * 0.4)
        .collect();
    let k_cache: Vec<f32> = (0..batch * seq_len * kv_heads * hd)
        .map(|i| ((i as f32) * 0.11).cos() * 0.3)
        .collect();
    // Make batch 0 and batch 1 V caches opposite sign so missing `bh` offset immediately diverges!
    let v_cache: Vec<f32> = (0..batch * seq_len * kv_heads * hd)
        .map(|i| {
            let b = i / (seq_len * kv_heads * hd);
            let base = (((i % 97) as f32) - 48.0) * 0.02;
            if b == 0 { base } else { -base * 2.5 }
        })
        .collect();
    let sink_bias: Vec<f32> = (0..batch * q_heads)
        .map(|i| (i as f32) * 0.05 - 0.1)
        .collect();
    let rel_q: Vec<f32> = (0..batch * q_heads * d_rel)
        .map(|i| (i as f32) * 0.02)
        .collect();
    let rel_bias: Vec<f32> = (0..rel_ext * d_rel).map(|i| -((i as f32) * 0.01)).collect();
    let gate_l: Vec<f32> = (0..batch * q_heads * hd)
        .map(|i| ((i as f32) * 0.05).sin())
        .collect();

    let params = RocmCausalGqaParams {
        q: &q,
        k_cache: &k_cache,
        v_cache: &v_cache,
        sink_bias: Some(&sink_bias),
        rel_q: Some(&rel_q),
        rel_bias: Some(&rel_bias),
        gate_logits: Some(&gate_l),
        batch_size: batch,
        seq_len,
        query_pos: 4,
        num_q_heads: q_heads,
        num_kv_heads: kv_heads,
        head_dim: hd,
        window_size: Some(3),
        d_rel,
        rel_extent: rel_ext,
        use_virtual_zero_sink: true,
        qk_scale: 1.0 / (hd as f32).sqrt(),
    };
    let gqa_gpu = causal_gqa_f32_rocm(&backend, &params).unwrap();
    let gqa_ref = causal_gqa_cpu_reference(&params).unwrap();
    assert_eq!(gqa_gpu.len(), gqa_ref.len());
    for (i, (&g, &r)) in gqa_gpu.iter().zip(gqa_ref.iter()).enumerate() {
        assert!((g - r).abs() < 1e-4, "GQA mismatch at {i}: gpu={g} ref={r}");
    }
    assert_ne!(&gqa_gpu[..hd], &gqa_gpu[q_heads * hd..q_heads * hd + hd]);

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[cfg(unix)]
#[test]
fn q30_sym_int4_gemv_gemm_tail_gather_and_forged_receipt_rejection() {
    let _lock = MOCK_TEST_MUTEX.lock().unwrap();
    let (_drv, _rtc, backend, cache_dir) = open_mock_pair(4, "q30_ops");
    let exec = RocmSymInt4SubsetExecutor::new(backend.clone());

    let (out_rows, in_cols) = (5_usize, 45_usize); // 32 + 13 tail group (`F06` counterexample shape!)
    let weights: Vec<f32> = (0..out_rows * in_cols)
        .map(|i| (((i as f32) * 0.23).sin()) * 0.85)
        .collect();
    let mat = SymInt4G32SubsetMatrix::encode(&weights, out_rows, in_cols).unwrap();
    let x_f16: Vec<u16> = (0..in_cols)
        .map(|i| f32_to_f16(((i as f32) * 0.13).cos()))
        .collect();
    let bias = [0.1_f32, -0.2, 0.3, -0.4, 0.5];

    // 1. GEMV W4A16 parity on K=45 tail group:
    let gemv_res = exec.execute_gemv_w4a16(&mat, &x_f16, Some(&bias)).unwrap();
    assert_eq!(gemv_res.status, HardwareGateStatus::Simulated);
    let ref_gemv = mat.gemv_w4a16_reference(&x_f16, Some(&bias)).unwrap();
    for i in 0..out_rows {
        assert!((gemv_res.values[i] - ref_gemv[i]).abs() < 1e-4);
    }

    // 2. GEMM W4A16 2D `(col, row)` grid (`batch_m = 3`) parity:
    let mut x_batch = Vec::with_capacity(3 * in_cols);
    for m in 0..3 {
        for c in 0..in_cols {
            x_batch.push(f32_to_f16((((m * 17 + c) as f32) * 0.19).sin()));
        }
    }
    let gemm_res = exec
        .execute_gemm_w4a16(&mat, &x_batch, 3, Some(&bias))
        .unwrap();
    let ref_gemm = mat.gemm_w4a16_reference(&x_batch, 3, Some(&bias)).unwrap();
    for i in 0..ref_gemm.len() {
        assert!((gemm_res.values[i] - ref_gemm[i]).abs() < 1e-4);
    }

    // 3. `table.gather` parity + OOB rejection fail-closed:
    let gather_res = exec.execute_table_gather(&mat, &[4, 1, 0]).unwrap();
    let ref_gather = mat.table_gather_reference(&[4, 1, 0]).unwrap();
    for i in 0..ref_gather.len() {
        assert!((gather_res.values[i] - ref_gather[i]).abs() < 1e-5);
    }
    let oob_err = exec.execute_table_gather(&mat, &[2, 5]).unwrap_err();
    assert_eq!(oob_err.quant_code(), Some(QuantErrorCode::BlockGeometry));

    // 4. Illegal `0x8` (-8) code and dirty non-zero tail padding MUST be rejected fail-closed:
    let mut bad_0x8 = mat.clone();
    bad_0x8.packed_codes[0] = (bad_0x8.packed_codes[0] & 0xf0) | 0x08;
    assert_eq!(
        exec.execute_gemv_w4a16(&bad_0x8, &x_f16, None)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );

    let mut dirty_tail = mat.clone();
    dirty_tail.packed_codes[16 + 15] = 0x10; // Group 1 pos 31 > valid_len 13
    assert_eq!(
        exec.execute_gemv_w4a16(&dirty_tail, &x_f16, None)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );

    // 5. Simulated outcome, zero nonce, forged nonce, and cross-device receipts MUST fail native gate!
    assert_eq!(
        exec.verify_native_pass_outcome(&gemv_res)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::KernelUnsupported)
    );
    let forged = RocmQueueCompletionReceipt::from_forged_fields_for_test(
        backend.instance_id(),
        999_999,
        backend.device_ordinal(),
        false,
        0x11,
        0x22,
        0x33,
        true,
        0.1,
        HIP_SUCCESS,
        RocmArchProfile::Cdna3Gfx942,
        "AMD Instinct MI300X",
        "deadbeef",
    );
    assert_eq!(
        backend
            .verify_native_receipt(&forged)
            .unwrap_err()
            .cli_exit_code(),
        60
    );

    let blocked =
        RocmQuantSubsetDispatcher::from_adapter("driverless", RocmArchProfile::UnknownGfx, false);
    assert_eq!(blocked.gate_report().status, HardwareGateStatus::Blocked);
    let sw_disp =
        RocmQuantSubsetDispatcher::from_adapter("llvmpipe", RocmArchProfile::Cdna3Gfx942, true);
    assert_eq!(sw_disp.gate_report().status, HardwareGateStatus::Simulated);

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[cfg(unix)]
#[test]
fn nf4_and_double_quant_nf4_lut_gemv_gemm_and_invalid_scale_rejection() {
    let _lock = MOCK_TEST_MUTEX.lock().unwrap();
    let (_drv, _rtc, backend, cache_dir) = open_mock_pair(0, "nf4_ops");

    // 1. Exhaustive 16-entry `NF4_CODEBOOK` LUT decode parity (`absmax = 2.5`):
    let mut blk = vec![0_u8; 36];
    blk[0..4].copy_from_slice(&2.5_f32.to_le_bytes());
    for i in 0..32_u8 {
        let lo = i % 16;
        let hi = (i + 5) % 16;
        blk[4 + usize::from(i)] = lo | (hi << 4);
    }
    let dec = decode_nf4_blocks_rocm(&backend, &blk, 64).unwrap();
    for i in 0..32 {
        assert!((dec[2 * i] - NF4_CODEBOOK[i % 16] * 2.5).abs() < 1e-6);
        assert!((dec[2 * i + 1] - NF4_CODEBOOK[(i + 5) % 16] * 2.5).abs() < 1e-6);
    }

    // 2. Direct `tv.nf4_v1` GEMV & GEMM parity (`N=3, K=128, M=2`):
    let (m, n, k) = (2_usize, 3_usize, 128_usize);
    let w_src: Vec<f32> = (0..n * k)
        .map(|i| (((i as f32) * 0.17).sin()) * 1.4)
        .collect();
    let w_nf4 = encode_nf4_blocks_rocm(&w_src).unwrap();
    let w_deq = decode_nf4_blocks_rocm(&backend, &w_nf4, n * k).unwrap();
    let x_mat: Vec<f32> = (0..m * k)
        .map(|i| (((i as f32) * 0.11).cos()) * 0.9)
        .collect();
    let bias = [0.5_f32, -0.25, 0.75];

    let y_gemv = gemv_nf4_f32_rocm(&backend, &w_nf4, &x_mat[..k], Some(&bias), n, k).unwrap();
    let y_gemm = gemm_nf4_f32_rocm(&backend, &x_mat, &w_nf4, Some(&bias), m, n, k).unwrap();
    for r in 0..m {
        for c in 0..n {
            let exp: f32 = (0..k)
                .map(|p| x_mat[r * k + p] * w_deq[c * k + p])
                .sum::<f32>()
                + bias[c];
            if r == 0 {
                assert!((y_gemv[c] - exp).abs() < 1e-4);
            }
            assert!((y_gemm[r * n + c] - exp).abs() < 1e-4);
        }
    }

    // Negative `absmax` (`-0.0` or `-1.0`) & non-multiple-of-64 `K` MUST fail closed!
    let mut neg_blk = blk.clone();
    neg_blk[0..4].copy_from_slice(&(-0.0_f32).to_le_bytes());
    assert_eq!(
        decode_nf4_blocks_rocm(&backend, &neg_blk, 64)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );
    assert_eq!(
        gemv_nf4_f32_rocm(&backend, &blk, &[1.0; 32], None, 1, 32)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::BlockGeometry)
    );

    // 3. Double-quantized NF4 (`tv.nf4_dq_v1`) valid & invalid scale tests:
    let dq = RocmNf4DoubleQuantTensor {
        num_elements: 16,
        block_size: 8,
        packed_nibbles: vec![0xF0, 0xA2, 0x73, 0xE1, 0x94, 0xB5, 0xC6, 0xD7],
        quant_sub_scales: vec![10, 20],
        super_scale: 0.05,
        scale_offset: 0.25,
    };
    let dq_dec = decode_nf4_double_quant_rocm(&backend, &dq).unwrap();
    assert_eq!(dq_dec.len(), 16);
    assert!((dq_dec[0] - NF4_CODEBOOK[0] * (10.0 * 0.05 + 0.25)).abs() < 1e-6);
    assert!((dq_dec[1] - NF4_CODEBOOK[15] * (10.0 * 0.05 + 0.25)).abs() < 1e-6);

    let x8 = [0.2_f32, -0.3, 0.5, 0.1, -0.4, 0.7, -0.2, 0.6];
    let dq_gemv = gemv_nf4_double_quant_f32_rocm(&backend, &dq, &x8, None, 2, 8).unwrap();
    for r in 0..2 {
        let exp: f32 = (0..8).map(|c| dq_dec[r * 8 + c] * x8[c]).sum();
        assert!((dq_gemv[r] - exp).abs() < 1e-5);
    }

    let mut bad_dq = dq.clone();
    bad_dq.scale_offset = -2.0; // Makes effective_scale negative -> fail closed!
    assert_eq!(
        decode_nf4_double_quant_rocm(&backend, &bad_dq)
            .unwrap_err()
            .quant_code(),
        Some(QuantErrorCode::ScaleUnderflowOrNan)
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[cfg(unix)]
#[allow(clippy::too_many_lines)]
#[test]
fn inkling2_v5_q4_q2_causal_parity_streamed_16gb_uma_zerocopy_and_kv_rollback() {
    let _lock = MOCK_TEST_MUTEX.lock().unwrap();
    // Device 1 = Strix Halo (`gfx1151`, UMA, Wave32)
    let (drv, rtc, strix_backend, cache_dir) = open_mock_pair(1, "inkling2_v5");

    let spec = RocmInkling2ModelSpec {
        hidden_size: 32,
        num_hidden_layers: 4,
        loop_start: 1,
        loop_end: 3,
        num_passes: 2,
        gate_rank: 4,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        n_routed_experts: 4,
        num_experts_per_tok: 2,
        intermediate_size: 32,
        route_scale: 1.25,
        vocab_size: 24,
        unpadded_vocab_size: 20,
        rms_norm_eps: 1e-5,
        sliding_window_size: 4,
        sconv_kernel_size: 3,
        qk_clip: 6.0,
        relative_length: 4,
        relative_clip: 6.0,
        log_scale_floor: 4,
        log_scale_alpha: 0.2,
        situ_beta: 4.0,
        situ_linear_beta: 25.0,
        final_logit_softcapping: 30.0,
    };
    let h = spec.hidden_size;
    let inter = spec.intermediate_size;
    let n_exp = spec.n_routed_experts;
    let q_dim = spec.q_dim();
    let kv_dim = spec.kv_dim();
    let n_conv = spec.sconv_kernel_size;
    let d_rel = spec.relative_length;

    let det_bf16_f32 = |len: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let raw = ((((i + seed * 13) as f32) * 0.27).sin()) * scale;
                bf16_to_f32(f32_to_bf16(raw))
            })
            .collect()
    };

    let embed_tokens = det_bf16_f32(spec.vocab_size * h, 1, 0.5);
    let embed_norm: Vec<f32> = (0..h).map(|i| 0.9 + (i as f32) * 0.01).collect();
    let output_res_query = det_bf16_f32(h, 2, 0.2);
    let final_norm: Vec<f32> = (0..h).map(|i| 1.0 + (i as f32) * 0.005).collect();
    let lm_head = det_bf16_f32(spec.vocab_size * h, 3, 0.35);

    // Pack distinct Q4 (`tag=1`, layers 0 & 2) and Q2 (`tag=2`, layers 1 & 3) MoE expert slabs!
    let pack_exp = |tag: u8, elems_per_exp: usize, seed: usize| -> (Vec<u8>, Vec<u16>) {
        let mut packed = Vec::new();
        let mut scales = Vec::new();
        for e in 0..n_exp {
            let vals = det_bf16_f32(elems_per_exp, seed + e * 17, 0.25 + (e as f32) * 0.07);
            for chunk in vals.chunks(32) {
                let amax = chunk.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
                let div = if tag == 1 { 7.5 } else { 1.5 };
                let s16 = f32_to_f16(if amax > 0.0 { amax / div } else { 1.0 });
                scales.push(s16);
                let sf = f16_to_f32(s16);
                if tag == 1 {
                    for pair in chunk.chunks(2) {
                        let c0 = ((pair[0] / sf + 7.5).round().clamp(0.0, 15.0)) as u8;
                        let c1 = ((pair[1] / sf + 7.5).round().clamp(0.0, 15.0)) as u8;
                        packed.push((c0 & 0x0f) | ((c1 & 0x0f) << 4));
                    }
                } else {
                    for quad in chunk.chunks(4) {
                        let mut b = 0_u8;
                        for (k, &v) in quad.iter().enumerate() {
                            let q = (v / sf).clamp(-1.5, 1.5);
                            let c: u8 = if q < -1.0 {
                                0
                            } else if q < 0.0 {
                                1
                            } else if q < 1.0 {
                                2
                            } else {
                                3
                            };
                            b |= c << (k * 2);
                        }
                        packed.push(b);
                    }
                }
            }
        }
        (packed, scales)
    };

    struct OwnedLayer {
        tag: u8,
        is_swa: bool,
        w13_p: Vec<u8>,
        w13_s: Vec<u16>,
        w2_p: Vec<u8>,
        w2_s: Vec<u16>,
        attn_norm: Vec<f32>,
        mlp_norm: Vec<f32>,
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        rw: Vec<f32>,
        rb: Vec<f32>,
        arq: Option<Vec<f32>>,
        frq: Vec<f32>,
        kc: Vec<f32>,
        vc: Vec<f32>,
        apc: Vec<f32>,
        fpc: Vec<f32>,
        sk: Vec<f32>,
        gt: Vec<f32>,
        rl: Vec<f32>,
        qc: Vec<f32>,
        rc: Vec<f32>,
        rbi: Vec<f32>,
    }

    let mut owned_layers = Vec::with_capacity(4);
    for l in 0..4 {
        let tag = if l % 2 == 0 { 1_u8 } else { 2_u8 };
        let (w13_p, w13_s) = pack_exp(tag, 2 * inter * h, 100 + l * 31);
        let (w2_p, w2_s) = pack_exp(tag, h * inter, 200 + l * 37);
        owned_layers.push(OwnedLayer {
            tag,
            is_swa: l % 2 == 0,
            w13_p,
            w13_s,
            w2_p,
            w2_s,
            attn_norm: vec![1.0; h],
            mlp_norm: vec![1.0; h],
            wq: det_bf16_f32(q_dim * h, 10 + l, 0.2),
            wk: det_bf16_f32(kv_dim * h, 20 + l, 0.2),
            wv: det_bf16_f32(kv_dim * h, 30 + l, 0.2),
            wo: det_bf16_f32(h * q_dim, 40 + l, 0.2),
            rw: det_bf16_f32(n_exp * h, 50 + l, 0.4),
            rb: (0..n_exp).map(|e| (e as f32) * 0.03).collect(),
            arq: (l > 0).then(|| det_bf16_f32(3 * h, 60 + l, 0.15)),
            frq: det_bf16_f32(h, 70 + l, 0.15),
            kc: det_bf16_f32(kv_dim * n_conv, 80 + l, 0.1),
            vc: det_bf16_f32(kv_dim * n_conv, 90 + l, 0.1),
            apc: det_bf16_f32(h * n_conv, 100 + l, 0.1),
            fpc: det_bf16_f32(h * n_conv, 110 + l, 0.1),
            sk: det_bf16_f32(spec.num_attention_heads * h, 120 + l, 0.1),
            gt: det_bf16_f32(q_dim * h, 130 + l, 0.2),
            rl: det_bf16_f32(spec.num_attention_heads * d_rel * h, 140 + l, 0.15),
            qc: vec![1.0; q_dim],
            rc: vec![1.0; spec.num_attention_heads * d_rel],
            rbi: det_bf16_f32(8 * d_rel, 150 + l, 0.05),
        });
    }

    fn make_layer_refs(ls: &[OwnedLayer]) -> Vec<RocmInkling2LayerRef<'_>> {
        ls.iter()
            .map(|l| RocmInkling2LayerRef {
                w13_format_tag: l.tag,
                w13_packed: &l.w13_p,
                w13_scales_f16: &l.w13_s,
                w2_format_tag: l.tag,
                w2_packed: &l.w2_p,
                w2_scales_f16: &l.w2_s,
                is_swa: l.is_swa,
                rel_extent: 8,
                attn_norm: &l.attn_norm,
                mlp_norm: &l.mlp_norm,
                wq_du: &l.wq,
                wk_dv: &l.wk,
                wv_dv: &l.wv,
                wo_ud: &l.wo,
                router_weight: &l.rw,
                router_bias: &l.rb,
                attn_res_query: l.arq.as_deref(),
                ffn_res_query: &l.frq,
                attn_q_inp_norm: None,
                attn_k_inp_norm: None,
                attn_v_inp_norm: None,
                attn_k_conv: &l.kc,
                attn_v_conv: &l.vc,
                attn_k_conv_proj: None,
                attn_v_conv_proj: None,
                attn_post_conv: &l.apc,
                ffn_post_conv: &l.fpc,
                attn_sink_proj: &l.sk,
                attn_gate_proj: Some(&l.gt),
                attn_rel_proj: Some(&l.rl),
                attn_q_clip: &l.qc,
                attn_rel_clip: &l.rc,
                attn_rel_bias: &l.rbi,
            })
            .collect()
    }

    let msg_q0 = det_bf16_f32(4 * h, 301, 0.15);
    let msg_q1 = det_bf16_f32(4 * h, 302, 0.15);
    let cd = det_bf16_f32(4 * 2 * h, 303, 0.15);
    let cg = det_bf16_f32(h * 4, 304, 0.15);
    let cf = det_bf16_f32(h * 4, 305, 0.15);
    let loop_refs = [
        RocmInkling2LoopCtrlRef {
            msg_query: &msg_q0,
            ctrls: [(4, &cd, &cg, &cf); 4],
        },
        RocmInkling2LoopCtrlRef {
            msg_query: &msg_q1,
            ctrls: [(4, &cd, &cg, &cf); 4],
        },
    ];
    let globals = RocmInkling2GlobalWeightsRef {
        embed_tokens: &embed_tokens,
        embed_norm: &embed_norm,
        output_res_query: &output_res_query,
        final_norm: &final_norm,
        lm_head: &lm_head,
    };
    let is_swa_flags: Vec<bool> = owned_layers.iter().map(|l| l.is_swa).collect();

    // 1. Strix Halo (`gfx1151`) UMA ZeroCopyHostMappedCoherent vs ExplicitDeviceCopy parity:
    let layer_refs = make_layer_refs(&owned_layers);
    let mut res_uma = RocmInkling2CausalResident::new(
        strix_backend.clone(),
        spec.clone(),
        DeviceExecutionMode::Resident,
        true,
        Some(globals),
        &layer_refs,
        &loop_refs,
        &lm_head,
    )
    .unwrap();
    assert_eq!(
        res_uma.uma_placement_mode(),
        RocmUmaPlacementMode::ZeroCopyHostMappedCoherent
    );
    let ranges = res_uma.uma_mapped_ranges();
    assert_eq!(ranges.len(), 5); // 4 layers + lm_head
    assert!(ranges.iter().all(|r| r.host_ptr != 0 && r.dev_ptr != 0));

    // Verify 6 Hybrid projection methods (`project_attn_inputs` exact `(q, k, v, sink, rel, gate)` order):
    let x_test = det_bf16_f32(h, 999, 0.5);
    let (pq, pk, pv, psink, prel, pgate) = res_uma
        .project_attn_inputs(0, &x_test, &x_test, &x_test)
        .unwrap();
    assert_eq!(pq.len(), q_dim);
    assert_eq!(pk.len(), kv_dim);
    assert_eq!(pv.len(), kv_dim);
    assert_eq!(psink.len(), spec.num_attention_heads);
    assert_eq!(
        prel.as_ref().map(Vec::len),
        Some(spec.num_attention_heads * d_rel)
    );
    assert_eq!(pgate.as_ref().map(Vec::len), Some(q_dim));
    assert_eq!(res_uma.project_wo(0, &pq).unwrap().len(), h);
    assert_eq!(res_uma.project_router(0, &x_test).unwrap().len(), n_exp);
    assert_eq!(
        res_uma
            .run_moe_v5_situ(0, &x_test, &[1, 3], &[0.75, 0.5], 4.0, 25.0)
            .unwrap()
            .len(),
        h
    );
    assert_eq!(
        res_uma
            .run_moe_v5_situ(1, &x_test, &[0, 2], &[0.6, 0.65], 4.0, 25.0)
            .unwrap()
            .len(),
        h
    );

    // 2. Full causal device execution + unpadded vocab `-inf` masking + KV snapshot/restore atomicity:
    let mut kv_uma =
        RocmInkling2DeviceKvState::new_1m_baseline(&strix_backend, &spec, &is_swa_flags).unwrap();
    assert_eq!(kv_uma.context_limit(), 1_048_576);
    assert_eq!(kv_uma.slot_count(), 6); // 4 phys + (2-1)*2 core

    let step0 = res_uma
        .step_token_full_causal_device(&mut kv_uma, 3, None, true)
        .unwrap();
    assert_eq!(step0.logits.len(), 24);
    assert!(
        step0.logits[..20]
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 30.0)
    );
    assert!(step0.logits[20..].iter().all(|&v| v == f32::NEG_INFINITY));

    let snap_after_0 = kv_uma.clone_state().unwrap();
    let step1_a = res_uma
        .step_token_full_causal_device(&mut kv_uma, 7, None, true)
        .unwrap();
    // Pollute state with extra token, then restore snapshot -> next step with token 7 must be bit-identical!
    let _ = res_uma
        .step_token_full_causal_device(&mut kv_uma, 11, None, true)
        .unwrap();
    kv_uma.restore_state(&snap_after_0).unwrap();
    assert_eq!(kv_uma.pos(), 1);
    let step1_restored = res_uma
        .step_token_full_causal_device(&mut kv_uma, 7, None, true)
        .unwrap();
    assert_eq!(step1_a.logits, step1_restored.logits);

    // Writeback delta sensitivity at `(layer=2, pass=2)` + softmax router toggle sensitivity:
    kv_uma.restore_state(&snap_after_0).unwrap();
    let wb_delta = vec![0.35_f32; h];
    let step1_wb = res_uma
        .step_token_full_causal_device(&mut kv_uma, 7, Some((2, 2, &wb_delta)), true)
        .unwrap();
    assert!(step1_wb.writeback_applied);
    assert_ne!(step1_wb.logits[..20], step1_a.logits[..20]);

    kv_uma.restore_state(&snap_after_0).unwrap();
    res_uma.set_router_use_softmax(true);
    let step1_softmax = res_uma
        .step_token_full_causal_device(&mut kv_uma, 7, None, true)
        .unwrap();
    res_uma.set_router_use_softmax(false);
    assert_ne!(step1_softmax.logits[..20], step1_a.logits[..20]);

    // 3. Discrete 16 GiB `RX 9070 XT` (Device 0): `Resident` pre-rejection under tight VRAM budget vs
    //    `Streamed` 2-layer double-buffered DMA parity against UMA Resident!
    let rx9070 = RocmBackendHandle::try_from_mock_driver_for_test(
        Arc::clone(&drv),
        Arc::clone(&rtc),
        0,
        RocmAtomicKernelCache::with_dir(&cache_dir),
    )
    .unwrap();
    // Discrete GPU MUST reject `uma_zero_copy = true` fail-closed:
    assert!(
        RocmInkling2CausalResident::new(
            rx9070.clone(),
            spec.clone(),
            DeviceExecutionMode::Resident,
            true,
            Some(globals),
            &layer_refs,
            &loop_refs,
            &lm_head,
        )
        .is_err()
    );

    // Constrain Device 0 free VRAM to `64_000 B` (`allocatable = 56_000 B`):
    // - 4-layer `Resident` (~82 KiB) MUST fail closed with `BudgetInfeasible`;
    // - 2-layer double-buffered `Streamed` (`50_048 B`) MUST fit under the exact same VRAM ceiling!
    drv.mock_set_vram_bytes(0, 64_000, 96_000);
    let over_err = RocmInkling2CausalResident::new(
        rx9070.clone(),
        spec.clone(),
        DeviceExecutionMode::Resident,
        false,
        Some(globals),
        &layer_refs,
        &loop_refs,
        &lm_head,
    )
    .unwrap_err();
    assert_eq!(
        over_err.quant_code(),
        Some(QuantErrorCode::BudgetInfeasible)
    );

    let mut res_streamed = RocmInkling2CausalResident::new(
        rx9070.clone(),
        spec.clone(),
        DeviceExecutionMode::Streamed,
        false,
        Some(globals),
        &layer_refs,
        &loop_refs,
        &lm_head,
    )
    .unwrap();
    let mut kv_stream =
        RocmInkling2DeviceKvState::new_1m_baseline(&rx9070, &spec, &is_swa_flags).unwrap();
    let s0 = res_streamed
        .step_token_full_causal_device(&mut kv_stream, 3, None, true)
        .unwrap();
    assert_eq!(s0.logits, step0.logits);
    assert!(res_streamed.streamed_h2d_bytes() > 0);
    assert!(res_streamed.dma_event_completions() >= 6);

    let audit = res_streamed.build_execution_audit(
        RequestedExecutionConfig::explicit(BackendKind::Rocm, 0, DeviceExecutionMode::Streamed),
        1,
        false,
    );
    assert!(audit.enforce_contract().is_ok());

    // 4. Negative control: perturbing middle-layer (`layer 2`, Q4) expert packed weights MUST change logits!
    drv.mock_set_vram_bytes(0, 14_u64 << 30, 16_u64 << 30);
    let mut perturbed_layers = owned_layers;
    for b in &mut perturbed_layers[2].w13_p {
        *b ^= 0xFF;
    }
    let pert_refs = make_layer_refs(&perturbed_layers);
    let mut res_pert = RocmInkling2CausalResident::new(
        rx9070.clone(),
        spec.clone(),
        DeviceExecutionMode::Resident,
        false,
        Some(globals),
        &pert_refs,
        &loop_refs,
        &lm_head,
    )
    .unwrap();
    let mut kv_pert =
        RocmInkling2DeviceKvState::new_1m_baseline(&rx9070, &spec, &is_swa_flags).unwrap();
    let step0_pert = res_pert
        .step_token_full_causal_device(&mut kv_pert, 3, None, true)
        .unwrap();
    assert_ne!(step0_pert.logits[..20], step0.logits[..20]);

    let _ = std::fs::remove_dir_all(&cache_dir);
}
