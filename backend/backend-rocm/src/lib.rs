//! `tensvode-backend-rocm` — Zero-SDK AMD ROCm / HIP compute backend supporting discrete GPUs
//! (`MI300X` `gfx942`, `MI355X` `gfx950`, `Radeon AI PRO R9700` 32 GiB `gfx1201`, `RX 9070 XT`
//! 16 GiB `gfx1201`, `RX 7900 XTX` `gfx1100`) and unified-memory APUs (`Ryzen AI Max+ 395 /
//! Radeon 8060S` `gfx1151`).
//!
//! Dynamically loads `libamdhip64.so` and `libhiprtc.so` at runtime without compile-time ROCm SDK
//! headers, enforces the 8-stage [`DeviceReadinessStage`] ladder, atomically caches compiled code
//! objects by SHA-256, isolates mock/software drivers from [`VerifiedHardwareToken`] and native
//! `PASS` receipts, and executes dense, `tv.sym_int4_v1` (`G=32`), `tv.nf4_v1` / `tv.nf4_dq_v1`,
//! and `Inkling-2` TVQPACK v5 causal kernels on device streams.

pub mod dense;
pub mod hip_abi;
pub mod hip_ffi;
pub mod hip_memory;
pub mod hip_module;
pub mod hip_probe;
pub mod hip_queue;
pub mod hiprtc;
pub mod hsaco_offline;
pub mod kernel_cache;
pub mod quant_subset;
pub mod rocm_gqa;
mod rocm_inkling2_causal_step;
mod rocm_inkling2_hybrid;
pub mod rocm_inkling2_kernels;
pub mod rocm_inkling2_kv;
mod rocm_inkling2_pack;
pub mod rocm_inkling2_resident;
pub mod rocm_kernels;
pub mod rocm_nf4;
pub mod rocm_stream_train;
pub mod rocm_uma;

#[cfg(test)]
mod rocm_verification_tests;

pub use dense::{
    ROCM_DENSE_KERNEL_NAMES, ROCM_DENSE_MODULE_LABEL, RocmCausalGqaParams,
    build_rocm_dense_kernels_source, causal_gqa_cpu_reference, encode_f32_slice_to_bf16_words,
};
#[cfg(unix)]
pub use dense::{
    causal_gqa_f32_rocm, elementwise_add_f32_rocm, gemm_bf16_f32_rocm, gemv_bf16_f32_rocm,
    log_softmax_f32_rocm, matmul_f32_rocm, rmsnorm_f32_rocm, rope_f32_rocm, swiglu_f32_rocm,
};
pub use hip_ffi::{
    DynamicHipDriver, HIP_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY,
    HIP_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, HIP_DEVICE_ATTRIBUTE_CLOCK_RATE,
    HIP_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS, HIP_DEVICE_ATTRIBUTE_CONCURRENT_MANAGED_ACCESS,
    HIP_DEVICE_ATTRIBUTE_DIRECT_MANAGED_MEM_ACCESS_FROM_HOST, HIP_DEVICE_ATTRIBUTE_ECC_ENABLED,
    HIP_DEVICE_ATTRIBUTE_INTEGRATED, HIP_DEVICE_ATTRIBUTE_MANAGED_MEMORY,
    HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, HIP_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS,
    HIP_DEVICE_ATTRIBUTE_PCI_BUS_ID, HIP_DEVICE_ATTRIBUTE_PCI_DEVICE_ID,
    HIP_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, HIP_DEVICE_ATTRIBUTE_WARP_SIZE, HIP_ERROR_DEINITIALIZED,
    HIP_ERROR_FILE_NOT_FOUND, HIP_ERROR_INVALID_CONTEXT, HIP_ERROR_INVALID_DEVICE,
    HIP_ERROR_INVALID_HANDLE, HIP_ERROR_INVALID_IMAGE, HIP_ERROR_INVALID_SOURCE,
    HIP_ERROR_INVALID_VALUE, HIP_ERROR_LAUNCH_FAILURE, HIP_ERROR_LAUNCH_OUT_OF_RESOURCES,
    HIP_ERROR_MAP_FAILED, HIP_ERROR_NO_DEVICE, HIP_ERROR_NOT_FOUND, HIP_ERROR_NOT_INITIALIZED,
    HIP_ERROR_NOT_READY, HIP_ERROR_NOT_SUPPORTED, HIP_ERROR_OUT_OF_MEMORY, HIP_ERROR_UNKNOWN,
    HIP_EVENT_BLOCKING_SYNC, HIP_EVENT_DEFAULT, HIP_EVENT_DISABLE_TIMING, HIP_EVENT_INTERPROCESS,
    HIP_HOST_MALLOC_COHERENT, HIP_HOST_MALLOC_DEFAULT, HIP_HOST_MALLOC_MAPPED,
    HIP_HOST_MALLOC_NON_COHERENT, HIP_HOST_MALLOC_NUMA_USER, HIP_HOST_MALLOC_PORTABLE,
    HIP_HOST_MALLOC_WRITE_COMBINED, HIP_MEMCPY_DEFAULT, HIP_MEMCPY_DEVICE_TO_DEVICE,
    HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_MEMCPY_HOST_TO_HOST, HIP_SUCCESS,
    HipDriverResourceStats, candidate_hip_library_paths, fallback_hip_error_name,
};
#[cfg(unix)]
pub use hip_memory::{HipDeviceBuffer, HipHostPinnedBuffer};
pub use hip_memory::{validate_positive_dim_u32, validate_positive_finite_eps};
#[cfg(unix)]
pub use hip_module::HipModule;
pub use hip_module::{HipKernelLaunchConfig, HipTimedKernelLaunch};
#[cfg(unix)]
pub use hip_probe::probe_single_hip_device;
pub use hip_probe::{
    AmdRocmArchProfile, RocmArchProfile, RocmDeviceProbeInfo, RocmHostProbeReport,
    RocmRuntimeProbe, canonical_gfx_arch_tag, extract_gfx_arch_token,
    kfd_gfx_target_version_to_arch, probe_host_rocm_runtime, probe_rocm_host,
    scan_raw_hip_device_prop_for_gcn_arch,
};
pub use hip_queue::combine_primary_and_cleanup;
#[cfg(unix)]
pub use hip_queue::{HipEvent, HipStream};
pub use hiprtc::{
    DynamicHipRtc, HIPRTC_ERROR_COMPILATION, HIPRTC_ERROR_INVALID_INPUT,
    HIPRTC_ERROR_INVALID_OPTION, HIPRTC_ERROR_INVALID_PROGRAM, HIPRTC_ERROR_OUT_OF_MEMORY,
    HIPRTC_ERROR_PROGRAM_CREATION_FAILURE, HIPRTC_SUCCESS, HipRtcCompiledObject,
    candidate_hiprtc_library_paths,
};
#[cfg(unix)]
pub use hsaco_offline::compile_and_verify_offline_hiprtc_suite;
pub use hsaco_offline::{
    AMDHSA_KERNEL_DESCRIPTOR_BYTES, EF_AMDGPU_MACH_AMDGCN_GFX942, EF_AMDGPU_MACH_AMDGCN_GFX1151,
    EF_AMDGPU_MACH_AMDGCN_GFX1201, EF_AMDGPU_MACH_MASK, ELFOSABI_AMDGPU_HSA, EM_AMDGPU,
    ROCM_CATALOG_TEMPLATES_KERNEL_NAMES, ROCM_CATALOG_TEMPLATES_MODULE_LABEL,
    ROCM_OFFLINE_PROVENANCE_TAG, ROCM_OFFLINE_TARGET_ARCHES, ROCM_TOTAL_PRODUCTION_KERNELS,
    RocmHsacoElfInspection, RocmOfflineCompiledArtifact, RocmOfflineHiprtcSuiteReport,
    RocmProductionModuleSpec, all_production_rocm_hip_modules, build_rocm_catalog_templates_source,
    expected_arch_wavefront_size, expected_ef_amdgpu_mach, extract_global_kernel_entry_names,
    inspect_amdgpu_hsaco_elf, verify_production_catalog_completeness,
};
pub use kernel_cache::{
    ROCM_KERNEL_ABI_LAYOUT_VERSION, RocmAtomicKernelCache, RocmCachedKernelArtifact,
    RocmKernelCacheKeyInput, RocmLoadedKernelDigest, default_rocm_kernel_cache_dir,
};
pub use quant_subset::{
    HipEventReceipt, ROCM_SYM_INT4_KERNEL_NAMES, ROCM_SYM_INT4_MODULE_LABEL, RocmQuantGateReport,
    RocmQuantSubsetDispatcher, RocmQuantSubsetOutcome, RocmQueueCompletionReceipt,
    RocmSymInt4SubsetExecutor, build_rocm_sym_int4_kernels_source,
};
pub use rocm_inkling2_kernels::{
    ROCM_INKLING2_CONTEXT_BASELINE_1M, ROCM_INKLING2_KERNEL_NAMES, ROCM_INKLING2_MODULE_LABEL,
    RocmInkling2CausalStepResult, RocmInkling2GlobalWeightsRef, RocmInkling2LayerRef,
    RocmInkling2LoopCtrlRef, RocmInkling2ModelSpec, build_rocm_inkling2_kernels_source,
    validate_v5_expert_format_geometry,
};
#[cfg(unix)]
pub use rocm_inkling2_kv::RocmInkling2DeviceKvState;
pub use rocm_inkling2_kv::RocmInkling2KvSnapshot;
#[cfg(unix)]
pub use rocm_inkling2_resident::RocmInkling2CausalResident;
pub use rocm_kernels::{
    HIP_CAUSAL_GQA_SWA_KERNEL, HIP_FUSED_RMSNORM_SWIGLU_KERNEL,
    HIP_STRIX_HALO_ZERO_COPY_UNIFIED_KERNEL, HIP_SYM_INT4_G32_GEMV_W4A16_KERNEL,
    ROCM_DEFAULT_LDS_BYTES, ROCM_DEVICE_PRELUDE_CPP, ROCM_SWA_RING_WINDOW, RocmKernelDescriptor,
    RocmKernelKind, RocmLaunchPlan, RocmMatrixInstruction, StrixHaloDispatchDecision,
    all_rocm_kernels, plan_fused_rmsnorm_swiglu, plan_paged_flash_attention_swa,
    plan_strix_halo_unified_dispatch, plan_sym_int4_g32_gemv, validate_hip_kernel_source,
};
pub use rocm_nf4::{
    NF4_BLOCK_BYTES, NF4_BLOCK_ELEMENTS, NF4_CODEBOOK, ROCM_NF4_KERNEL_NAMES,
    ROCM_NF4_MODULE_LABEL, RocmNf4DoubleQuantTensor, build_rocm_nf4_kernels_source,
    encode_nf4_blocks_rocm, nearest_nf4_nibble_rocm,
};
#[cfg(unix)]
pub use rocm_nf4::{
    decode_nf4_blocks_rocm, decode_nf4_double_quant_rocm, gemm_nf4_double_quant_f32_rocm,
    gemm_nf4_f32_rocm, gemv_nf4_double_quant_f32_rocm, gemv_nf4_f32_rocm,
};
pub use rocm_stream_train::{
    ROCM_STREAM_TRAIN_KERNEL_NAMES, ROCM_STREAM_TRAIN_MODULE_LABEL, RocmAsyncSymbolReport,
    RocmGatedBridgeBwdOutput, RocmLinearLoraBwdOutput, RocmStreamBackwardRegistration,
    RocmStreamExecutionMode, RocmStreamHardwareStatus, RocmStreamSlotLease,
    RocmStreamTimelineTracker, RocmStreamTrainConfig, RocmStreamTrainReceipt,
    build_rocm_stream_train_kernels_source, ensure_rocm_stream_backward_registered,
    probe_rocm_stream_hardware_status, rocm_cpu_ref_chunked_ce_lse_bwd_f32,
    rocm_cpu_ref_embedding_scatter_add_f32, rocm_cpu_ref_gated_bridge_bwd_f32,
    rocm_cpu_ref_linear_lora_bwd_f32, rocm_cpu_ref_rmsnorm_bwd_dx_dgamma_f32,
    verify_rocm_stream_train_kernel_source,
};
#[cfg(unix)]
pub use rocm_stream_train::{RocmStreamTrainSession, inspect_rocm_async_entrypoints};
#[cfg(unix)]
pub use rocm_uma::RocmUmaBuffer;
pub use rocm_uma::{RocmUmaMappedRange, RocmUmaPlacementMode, RocmUmaSharedBudget};

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tensvode_backend_core::{ComputeBackend, ExecutionContext, LogicalOpKind};
use tensvode_backend_device::{
    BackendKind, DeviceDescriptor, DeviceReadinessStage, ExecutionChannel, HardwareGateStatus,
    OrthogonalCapabilityAxes, VerifiedHardwareToken,
};
use tensvode_core_dtype::DType;
use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_types::DeviceId;

static NEXT_BACKEND_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
const MAX_LEDGER_NONCES: usize = 4096;

#[derive(Debug)]
struct NonceRecord {
    nonce: u64,
    ordinal: u16,
    code_sha256: String,
}

#[derive(Debug)]
struct RocmNonceLedger {
    next_nonce: AtomicU64,
    records: Mutex<VecDeque<NonceRecord>>,
}

impl RocmNonceLedger {
    fn new() -> Self {
        Self {
            next_nonce: AtomicU64::new(1),
            records: Mutex::new(VecDeque::with_capacity(128)),
        }
    }

    fn issue(&self, ordinal: u16, code_sha256: String) -> u64 {
        let nonce = self.next_nonce.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.records.lock() {
            if guard.len() >= MAX_LEDGER_NONCES {
                let _ = guard.pop_front();
            }
            guard.push_back(NonceRecord {
                nonce,
                ordinal,
                code_sha256,
            });
        }
        nonce
    }

    fn contains(&self, nonce: u64, ordinal: u16, code_sha256: &str) -> bool {
        if nonce == 0 || code_sha256.is_empty() {
            return false;
        }
        let Ok(guard) = self.records.lock() else {
            return false;
        };
        guard
            .iter()
            .any(|r| r.nonce == nonce && r.ordinal == ordinal && r.code_sha256 == code_sha256)
    }
}

#[derive(Debug)]
struct RocmBackendShared {
    instance_id: u64,
    driver: Option<Arc<DynamicHipDriver>>,
    hiprtc: Option<Arc<DynamicHipRtc>>,
    kernel_cache: RocmAtomicKernelCache,
    #[cfg(unix)]
    modules: Mutex<BTreeMap<String, Arc<HipModule>>>,
    kernel_digests: Mutex<Vec<RocmLoadedKernelDigest>>,
    nonce_ledger: RocmNonceLedger,
    queue_event_completions: AtomicU64,
}

impl RocmBackendShared {
    fn new(
        driver: Option<Arc<DynamicHipDriver>>,
        hiprtc: Option<Arc<DynamicHipRtc>>,
        kernel_cache: RocmAtomicKernelCache,
    ) -> Self {
        Self {
            instance_id: NEXT_BACKEND_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            driver,
            hiprtc,
            kernel_cache,
            #[cfg(unix)]
            modules: Mutex::new(BTreeMap::new()),
            kernel_digests: Mutex::new(Vec::new()),
            nonce_ledger: RocmNonceLedger::new(),
            queue_event_completions: AtomicU64::new(0),
        }
    }
}

/// AMD ROCm / HIP `ComputeBackend` handle supporting dynamic `libamdhip64` + `libhiprtc` module
/// execution, SHA-256 kernel caching, monotonic event-nonce verification, Strix Halo coherent
/// UMA zero-copy placement, opt-in CI simulation, and clean driverless fallback.
#[derive(Clone, Debug)]
pub struct RocmBackendHandle {
    desc: DeviceDescriptor,
    axes: OrthogonalCapabilityAxes,
    profile: RocmArchProfile,
    readiness_stage: DeviceReadinessStage,
    device_ordinal: u16,
    is_simulated: bool,
    is_integrated_apu: bool,
    can_map_host_memory: bool,
    allow_simulated_dispatch: bool,
    allow_host_simulation: bool,
    shared: Arc<RocmBackendShared>,
}

/// Ergonomic alias for [`RocmBackendHandle`].
pub type RocmBackend = RocmBackendHandle;

impl Default for RocmBackendHandle {
    fn default() -> Self {
        Self::new_auto()
    }
}

impl RocmBackendHandle {
    /// Probes the current host for a live non-simulated AMD ROCm GPU (`ordinal 0`), running the
    /// controlled bootstrap self-test if present and falling back cleanly to a non-executable
    /// driverless handle otherwise.
    #[must_use]
    pub fn new_auto() -> Self {
        #[cfg(unix)]
        if let Ok(handle) = Self::open_strict(0) {
            return handle;
        }
        Self::new_driverless(DeviceId(0))
    }

    /// Creates a driverless non-executable ROCm handle reporting `Unavailable` / `Compilable`.
    #[must_use]
    pub fn new_driverless(id: DeviceId) -> Self {
        let profile = RocmArchProfile::UnknownGfx;
        let stage = DeviceReadinessStage::Unavailable;
        Self {
            desc: profile.build_descriptor(id, None, Some(0)),
            axes: stage.to_capability_axes(false, false),
            profile,
            readiness_stage: stage,
            device_ordinal: id.0,
            is_simulated: false,
            is_integrated_apu: false,
            can_map_host_memory: false,
            allow_simulated_dispatch: false,
            allow_host_simulation: false,
            shared: Arc::new(RocmBackendShared::new(
                None,
                None,
                RocmAtomicKernelCache::new_default_dir(),
            )),
        }
    }

    /// Opens a live non-simulated AMD ROCm GPU on `ordinal` and runs the bootstrap self-test.
    /// Rejects mock/software drivers and `hipMemGetInfo` failures fail-closed.
    #[cfg(unix)]
    pub fn open_strict(ordinal: u16) -> CoreResult<Self> {
        let drv = Arc::new(DynamicHipDriver::open_system_or_env()?);
        let rtc = Arc::new(DynamicHipRtc::open_system_or_env()?);
        Self::try_from_driver_and_hiprtc_strict(
            drv,
            rtc,
            ordinal,
            RocmAtomicKernelCache::new_default_dir(),
        )
    }

    /// Strictly binds a live non-simulated `(DynamicHipDriver, DynamicHipRtc)` pair on `ordinal`
    /// and promotes the handle to `DeviceReadinessStage::SelfTestPassed` only after running and
    /// verifying a real `hipModuleLaunchKernel` + `HipEvent` self-test.
    #[cfg(unix)]
    pub fn try_from_driver_and_hiprtc_strict(
        driver: Arc<DynamicHipDriver>,
        hiprtc: Arc<DynamicHipRtc>,
        ordinal: u16,
        kernel_cache: RocmAtomicKernelCache,
    ) -> CoreResult<Self> {
        let info = probe_single_hip_device(&driver, ordinal, true)?;
        if info.is_simulated || hiprtc.is_mock_hiprtc() {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmBackendHandle::try_from_driver_and_hiprtc_strict",
                "mock or software HIP/HIPRTC driver rejected from strict hardware handle construction",
            ));
        }
        if info.readiness_stage < DeviceReadinessStage::ModuleCompatible {
            return Err(CoreError::Unsupported(
                "AMD ROCm device did not reach ModuleCompatible stage required for self-test",
            ));
        }
        let vram_usize = usize::try_from(info.total_vram_bytes).unwrap_or(usize::MAX);
        let mut desc = info.arch_profile.build_descriptor(
            DeviceId(ordinal),
            Some(info.name),
            Some(vram_usize),
        );
        desc.arch_tag = info.arch_tag;
        desc.warp_or_simd_width = info.wavefront_size;
        desc.unified_memory = info.is_integrated_apu;

        let mut handle = Self {
            desc,
            axes: info.readiness_stage.to_capability_axes(true, false),
            profile: info.arch_profile,
            readiness_stage: info.readiness_stage,
            device_ordinal: ordinal,
            is_simulated: false,
            is_integrated_apu: info.is_integrated_apu,
            can_map_host_memory: info.can_map_host_memory,
            allow_simulated_dispatch: false,
            allow_host_simulation: false,
            shared: Arc::new(RocmBackendShared::new(
                Some(driver),
                Some(hiprtc),
                kernel_cache,
            )),
        };

        let _ = dense::execute_bootstrap_self_test(&handle)?;
        handle.readiness_stage = DeviceReadinessStage::SelfTestPassed;
        handle.axes = DeviceReadinessStage::SelfTestPassed.to_capability_axes(true, false);
        Ok(handle)
    }

    /// Backwards-compatible constructor binding `DynamicHipDriver` on `ordinal`.
    ///
    /// Fails closed if `hipMemGetInfo` fails. When `driver.is_mock_driver()` is true, keeps
    /// `is_simulated = true` and caps maturity at `Compilable` (never falsely reporting
    /// `HardwareMeasured`).
    #[cfg(unix)]
    pub fn try_from_dynamic_driver(
        driver: Arc<DynamicHipDriver>,
        ordinal: usize,
    ) -> CoreResult<Self> {
        let ord_u16 = u16::try_from(ordinal)
            .map_err(|_| CoreError::InvalidLayout("HIP device ordinal exceeds u16"))?;
        let hiprtc_opt = DynamicHipRtc::open_system_or_env()
            .ok()
            .or_else(|| DynamicHipRtc::open_path(std::path::Path::new(driver.loaded_path())).ok())
            .map(Arc::new);
        let info = probe_single_hip_device(&driver, ord_u16, hiprtc_opt.is_some())?;
        let is_sim = info.is_simulated || hiprtc_opt.as_ref().is_some_and(|r| r.is_mock_hiprtc());
        if !is_sim && let Some(rtc) = hiprtc_opt {
            return Self::try_from_driver_and_hiprtc_strict(
                driver,
                rtc,
                ord_u16,
                RocmAtomicKernelCache::new_default_dir(),
            );
        }
        if let Some(rtc) = hiprtc_opt {
            return Self::try_from_mock_driver_for_test(
                driver,
                rtc,
                ord_u16,
                RocmAtomicKernelCache::new_default_dir(),
            );
        }

        let vram_usize = usize::try_from(info.total_vram_bytes).unwrap_or(usize::MAX);
        let mut desc = info.arch_profile.build_descriptor(
            DeviceId(ord_u16),
            Some(info.name),
            Some(vram_usize),
        );
        desc.arch_tag = info.arch_tag;
        desc.warp_or_simd_width = info.wavefront_size;
        desc.unified_memory = info.is_integrated_apu;

        Ok(Self {
            desc,
            axes: info.readiness_stage.to_capability_axes(true, is_sim),
            profile: info.arch_profile,
            readiness_stage: info.readiness_stage,
            device_ordinal: ord_u16,
            is_simulated: is_sim,
            is_integrated_apu: info.is_integrated_apu,
            can_map_host_memory: info.can_map_host_memory,
            allow_simulated_dispatch: false,
            allow_host_simulation: false,
            shared: Arc::new(RocmBackendShared::new(
                Some(driver),
                None,
                RocmAtomicKernelCache::new_default_dir(),
            )),
        })
    }

    /// Explicit opt-in CI/unit-test constructor backed by `mock_hip_driver`.
    ///
    /// Executes the full C11 `hiprtc -> hipModuleLoadData -> hipModuleLaunchKernel -> HipEvent`
    /// pipeline while permanently locking `is_simulated = true` and `Compilable` maturity so
    /// mock runs can NEVER mint a [`VerifiedHardwareToken`] or [`HardwareGateStatus::Pass`].
    #[cfg(unix)]
    pub fn try_from_mock_driver_for_test(
        driver: Arc<DynamicHipDriver>,
        hiprtc: Arc<DynamicHipRtc>,
        ordinal: u16,
        kernel_cache: RocmAtomicKernelCache,
    ) -> CoreResult<Self> {
        let info = probe_single_hip_device(&driver, ordinal, true)?;
        let vram_usize = usize::try_from(info.total_vram_bytes).unwrap_or(usize::MAX);
        let mut desc = info.arch_profile.build_descriptor(
            DeviceId(ordinal),
            Some(info.name),
            Some(vram_usize),
        );
        desc.arch_tag = info.arch_tag;
        desc.warp_or_simd_width = info.wavefront_size;
        desc.unified_memory = info.is_integrated_apu;

        let mut handle = Self {
            desc,
            axes: info.readiness_stage.to_capability_axes(true, true),
            profile: info.arch_profile,
            readiness_stage: info.readiness_stage,
            device_ordinal: ordinal,
            is_simulated: true,
            is_integrated_apu: info.is_integrated_apu,
            can_map_host_memory: info.can_map_host_memory,
            allow_simulated_dispatch: true,
            allow_host_simulation: false,
            shared: Arc::new(RocmBackendShared::new(
                Some(driver),
                Some(hiprtc),
                kernel_cache,
            )),
        };

        let _ = dense::execute_bootstrap_self_test(&handle)?;
        handle.readiness_stage = DeviceReadinessStage::SelfTestPassed;
        // `to_capability_axes(true, true)` keeps `runtime_driver_ready = false` & `Compilable`.
        handle.axes = DeviceReadinessStage::SelfTestPassed.to_capability_axes(true, true);
        Ok(handle)
    }

    /// Instantiates a pure host-simulated CI profile (`is_simulated = true`).
    /// Never mints [`VerifiedHardwareToken`] or `HardwareGateStatus::Pass`.
    #[must_use]
    pub fn new_simulated_for_ci(
        id: DeviceId,
        profile: RocmArchProfile,
        vram_gib_override: Option<usize>,
    ) -> Self {
        let vram_bytes = vram_gib_override.map(|gib| gib.saturating_mul(1_usize << 30));
        Self {
            desc: profile.build_descriptor(id, None, vram_bytes),
            axes: DeviceReadinessStage::SelfTestPassed.to_capability_axes(true, true),
            profile,
            readiness_stage: DeviceReadinessStage::SelfTestPassed,
            device_ordinal: id.0,
            is_simulated: true,
            is_integrated_apu: profile.is_unified_memory_apu(),
            can_map_host_memory: profile.is_unified_memory_apu(),
            allow_simulated_dispatch: false,
            allow_host_simulation: true,
            shared: Arc::new(RocmBackendShared::new(
                None,
                None,
                RocmAtomicKernelCache::new_default_dir(),
            )),
        }
    }

    #[must_use]
    pub fn instance_id(&self) -> u64 {
        self.shared.instance_id
    }

    #[must_use]
    pub const fn device_ordinal(&self) -> u16 {
        self.device_ordinal
    }

    #[must_use]
    pub fn arch_tag(&self) -> &str {
        &self.desc.arch_tag
    }

    #[must_use]
    pub const fn arch_profile(&self) -> RocmArchProfile {
        self.profile
    }

    #[must_use]
    pub const fn readiness_stage(&self) -> DeviceReadinessStage {
        self.readiness_stage
    }

    #[must_use]
    pub const fn is_simulated(&self) -> bool {
        self.is_simulated
    }

    #[must_use]
    pub const fn is_integrated_apu(&self) -> bool {
        self.is_integrated_apu
    }

    #[must_use]
    pub const fn can_map_host_memory(&self) -> bool {
        self.can_map_host_memory
    }

    #[must_use]
    pub const fn is_unified_zero_copy(&self) -> bool {
        self.is_integrated_apu && self.can_map_host_memory
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    #[must_use]
    pub const fn capabilities(&self) -> &OrthogonalCapabilityAxes {
        &self.axes
    }

    #[must_use]
    pub fn queue_event_completions(&self) -> u64 {
        self.shared.queue_event_completions.load(Ordering::Acquire)
    }

    #[must_use]
    pub const fn gate_status(&self) -> HardwareGateStatus {
        if self.is_simulated {
            HardwareGateStatus::Simulated
        } else if (self.readiness_stage as u8) >= (DeviceReadinessStage::SelfTestPassed as u8) {
            HardwareGateStatus::Pass
        } else {
            HardwareGateStatus::Blocked
        }
    }

    /// Returns all loaded HIP kernel module audit digests tracked separately from model weights.
    #[must_use]
    pub fn loaded_kernel_digests(&self) -> Vec<RocmLoadedKernelDigest> {
        self.shared
            .kernel_digests
            .lock()
            .map_or_else(|_| Vec::new(), |g| g.clone())
    }

    /// Flattens `(kernel_name, code_sha256_hex)` across all loaded HIP modules on this handle.
    #[must_use]
    pub fn loaded_kernel_sha256_pairs(&self) -> Vec<(String, String)> {
        let mut pairs = Vec::new();
        for d in self.loaded_kernel_digests() {
            for k in d.kernel_names {
                pairs.push((k, d.code_sha256.clone()));
            }
        }
        pairs
    }

    /// Mints a [`VerifiedHardwareToken`] only when this handle is non-simulated, passed live
    /// hardware self-test, and completed `>= 1` hardware event.
    pub fn verified_hardware_token(&self) -> CoreResult<VerifiedHardwareToken> {
        VerifiedHardwareToken::issue_non_simulated(
            BackendKind::Rocm,
            self.device_ordinal,
            self.arch_tag(),
            self.readiness_stage,
            self.is_simulated,
            self.queue_event_completions(),
        )
    }

    /// Verifies that `receipt` carries a genuine non-zero monotonic completion nonce issued by
    /// THIS live non-simulated `RocmBackendHandle` on the matching device ordinal.
    pub fn verify_native_receipt(
        &self,
        receipt: &RocmQueueCompletionReceipt,
    ) -> CoreResult<VerifiedHardwareToken> {
        if self.is_simulated || receipt.is_simulated() {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmBackendHandle::verify_native_receipt",
                "simulated or mock HIP receipt rejected from native hardware PASS",
            ));
        }
        if receipt.completion_nonce() == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmBackendHandle::verify_native_receipt",
                "zero completion_nonce rejected",
            ));
        }
        if receipt.backend_instance_id() != self.instance_id() {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmBackendHandle::verify_native_receipt",
                "receipt backend_instance_id does not match live RocmBackendHandle",
            ));
        }
        if receipt.device_ordinal() != self.device_ordinal {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmBackendHandle::verify_native_receipt",
                "receipt device_ordinal mismatch",
            ));
        }
        if !receipt.is_verified_hardware_completion()
            || !self.shared.nonce_ledger.contains(
                receipt.completion_nonce(),
                receipt.device_ordinal(),
                receipt.code_sha256_hex(),
            )
        {
            return Err(CoreError::quant(
                QuantErrorCode::KernelUnsupported,
                "RocmBackendHandle::verify_native_receipt",
                "forged or unrecorded HIP queue completion nonce rejected",
            ));
        }
        self.verified_hardware_token()
    }

    pub(crate) fn ensure_dispatch_permitted(&self, channel: ExecutionChannel) -> CoreResult<()> {
        channel.verify_stage_permitted(
            self.readiness_stage,
            self.is_simulated,
            self.allow_simulated_dispatch,
        )
    }

    #[cfg(unix)]
    pub fn live_driver(&self) -> CoreResult<&Arc<DynamicHipDriver>> {
        self.shared.driver.as_ref().ok_or(CoreError::Unsupported(
            "AMD ROCm backend has no live libamdhip64 driver bound",
        ))
    }

    #[cfg(unix)]
    pub fn live_hiprtc(&self) -> CoreResult<&Arc<DynamicHipRtc>> {
        self.shared.hiprtc.as_ref().ok_or(CoreError::Unsupported(
            "AMD ROCm backend has no live libhiprtc compiler bound",
        ))
    }

    #[cfg(unix)]
    pub fn get_or_load_module(
        &self,
        module_label: &str,
        source: &str,
        kernel_names: &[&str],
    ) -> CoreResult<Arc<HipModule>> {
        if let Ok(guard) = self.shared.modules.lock()
            && let Some(existing) = guard.get(module_label)
        {
            return Ok(Arc::clone(existing));
        }

        let drv = self.live_driver()?;
        let rtc = self.live_hiprtc()?;
        let wave = self.desc.warp_or_simd_width.max(32);
        let key_in = RocmKernelCacheKeyInput {
            program_name: module_label,
            source,
            extra_flags: &["-O3"],
            arch_tag: self.arch_tag(),
            wavefront_size: wave,
            hiprtc_version: rtc.version(),
            driver_version: drv.driver_version().unwrap_or(0),
            runtime_version: drv.runtime_version().unwrap_or(0),
            is_simulated: self.is_simulated,
            abi_layout_version: ROCM_KERNEL_ABI_LAYOUT_VERSION,
        };
        let cached = self.shared.kernel_cache.get_or_compile(rtc, &key_in)?;
        let loaded = Arc::new(HipModule::load(
            Arc::clone(drv),
            self.device_ordinal,
            module_label,
            self.arch_tag(),
            &cached.code_bytes,
            cached.cache_key_sha256,
            cached.code_sha256,
            cached.cache_hit,
            kernel_names,
        )?);
        let digest = loaded.audit_digest();

        if let Ok(mut d_guard) = self.shared.kernel_digests.lock() {
            d_guard.push(digest);
        }
        if let Ok(mut m_guard) = self.shared.modules.lock() {
            m_guard.insert(module_label.to_string(), Arc::clone(&loaded));
        }
        Ok(loaded)
    }

    pub(crate) fn record_timed_launch(
        &self,
        op_label: &'static str,
        launch: &HipTimedKernelLaunch,
    ) -> RocmQueueCompletionReceipt {
        self.shared
            .queue_event_completions
            .fetch_add(1, Ordering::AcqRel);
        let nonce = self
            .shared
            .nonce_ledger
            .issue(self.device_ordinal, launch.code_sha256_hex.clone());
        RocmQueueCompletionReceipt::new_live(
            self.instance_id(),
            nonce,
            self.device_ordinal,
            self.is_simulated,
            op_label,
            launch.kernel_name.clone(),
            launch.code_sha256_hex.clone(),
            launch.stream_handle,
            launch.start_event_handle,
            launch.end_event_handle,
            true,
            launch.elapsed_ms,
            HIP_SUCCESS,
            self.profile,
            self.desc.name.clone(),
        )
    }
}

fn validate_matmul_dims(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> CoreResult<()> {
    let _ = validate_positive_dim_u32(m, "matmul m must be non-zero u32")?;
    let _ = validate_positive_dim_u32(k, "matmul k must be non-zero u32")?;
    let _ = validate_positive_dim_u32(n, "matmul n must be non-zero u32")?;
    let expected_a = m
        .checked_mul(k)
        .ok_or(CoreError::InvalidLayout("matmul m*k overflow"))?;
    let expected_b = k
        .checked_mul(n)
        .ok_or(CoreError::InvalidLayout("matmul k*n overflow"))?;
    if a.len() != expected_a || b.len() != expected_b {
        return Err(CoreError::InvalidLayout(
            "matmul input slice lengths do not match (m, k) and (k, n)",
        ));
    }
    Ok(())
}

fn validate_rmsnorm_dims(x: &[f32], weight: &[f32], eps: f32, hidden: usize) -> CoreResult<()> {
    validate_positive_finite_eps(eps)?;
    let _ = validate_positive_dim_u32(hidden, "rmsnorm hidden must be non-zero u32")?;
    if x.is_empty() || !x.len().is_multiple_of(hidden) || weight.len() != hidden {
        return Err(CoreError::InvalidLayout(
            "rmsnorm input/weight dimensions are invalid",
        ));
    }
    let _ = validate_positive_dim_u32(x.len() / hidden, "rmsnorm rows exceeds u32")?;
    Ok(())
}

fn host_sim_matmul_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc += f64::from(a[row * k + p]) * f64::from(b[p * n + col]);
            }
            out[row * n + col] = acc as f32;
        }
    }
    out
}

fn host_sim_rmsnorm_f32(x: &[f32], weight: &[f32], eps: f32, hidden: usize) -> Vec<f32> {
    let rows = x.len() / hidden;
    let mut out = vec![0.0_f32; x.len()];
    for r in 0..rows {
        let base = r * hidden;
        let row_in = &x[base..base + hidden];
        let mut sum_sq = 0.0_f64;
        for &v in row_in {
            sum_sq += f64::from(v) * f64::from(v);
        }
        let inv_rms = 1.0_f64 / (sum_sq / (hidden as f64) + f64::from(eps)).sqrt();
        for c in 0..hidden {
            out[base + c] = (f64::from(row_in[c]) * inv_rms * f64::from(weight[c])) as f32;
        }
    }
    out
}

impl ComputeBackend for RocmBackendHandle {
    fn descriptor(&self) -> &DeviceDescriptor {
        &self.desc
    }

    fn supports_op(&self, op: LogicalOpKind, dtype: DType, backward: bool) -> bool {
        // ROCm backward/training and LinearRecurrentScan (DeltaNet) are strictly out of scope.
        if backward || matches!(op, LogicalOpKind::LinearRecurrentScan) {
            return false;
        }
        let can_exec = self.axes.is_executable()
            || self.allow_simulated_dispatch
            || self.allow_host_simulation;
        if !can_exec {
            return false;
        }
        let op_ok = matches!(
            op,
            LogicalOpKind::MatMul
                | LogicalOpKind::RmsNorm
                | LogicalOpKind::RoPE
                | LogicalOpKind::SwiGLU
                | LogicalOpKind::Attention
                | LogicalOpKind::LogSoftmax
                | LogicalOpKind::ElementwiseAdd
        );
        let dtype_ok = matches!(dtype, DType::FP32 | DType::BF16 | DType::FP16)
            && self.desc.supports_dtype(dtype);
        op_ok && dtype_ok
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
        validate_matmul_dims(a, b, m, k, n)?;
        if !self.axes.is_executable()
            && !self.allow_simulated_dispatch
            && !self.allow_host_simulation
        {
            return Err(CoreError::Unsupported(
                "AMD ROCm backend has no verified live libamdhip64 + libhiprtc runtime bound",
            ));
        }
        ctx.notify_op(LogicalOpKind::MatMul, &[1, 2], 3)?;

        #[cfg(unix)]
        if self.shared.driver.is_some() && self.shared.hiprtc.is_some() {
            return dense::matmul_f32_rocm(self, a, b, m, k, n);
        }

        if self.allow_host_simulation {
            return Ok(host_sim_matmul_f32(a, b, m, k, n));
        }

        Err(CoreError::Unsupported(
            "AMD ROCm backend requires both libamdhip64 and libhiprtc for HIP module execution",
        ))
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        validate_rmsnorm_dims(x, weight, eps, hidden)?;
        if !self.axes.is_executable()
            && !self.allow_simulated_dispatch
            && !self.allow_host_simulation
        {
            return Err(CoreError::Unsupported(
                "AMD ROCm backend has no verified live libamdhip64 + libhiprtc runtime bound",
            ));
        }
        ctx.notify_op(LogicalOpKind::RmsNorm, &[1, 2], 3)?;

        #[cfg(unix)]
        if self.shared.driver.is_some() && self.shared.hiprtc.is_some() {
            return dense::rmsnorm_f32_rocm(self, x, weight, eps, hidden);
        }

        if self.allow_host_simulation {
            return Ok(host_sim_rmsnorm_f32(x, weight, eps, hidden));
        }

        Err(CoreError::Unsupported(
            "AMD ROCm backend requires both libamdhip64 and libhiprtc for HIP module execution",
        ))
    }
}

/// Backwards-compatible wrapper preserving the `ReservedStubBackend` API for existing callers.
#[derive(Clone, Debug)]
pub struct ReservedStubBackend {
    inner: RocmBackendHandle,
}

impl ReservedStubBackend {
    #[must_use]
    pub fn new(id: DeviceId) -> Self {
        Self {
            inner: RocmBackendHandle::new_driverless(id),
        }
    }

    #[must_use]
    pub const fn capability_axes(&self) -> &OrthogonalCapabilityAxes {
        self.inner.capability_axes()
    }

    #[must_use]
    pub const fn arch_profile(&self) -> RocmArchProfile {
        self.inner.arch_profile()
    }

    #[must_use]
    pub const fn as_rocm_handle(&self) -> &RocmBackendHandle {
        &self.inner
    }
}

impl ComputeBackend for ReservedStubBackend {
    fn descriptor(&self) -> &DeviceDescriptor {
        self.inner.descriptor()
    }

    fn supports_op(&self, op: LogicalOpKind, dtype: DType, backward: bool) -> bool {
        self.inner.supports_op(op, dtype, backward)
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
        self.inner.matmul_f32(a, b, m, k, n, ctx)
    }

    fn rmsnorm_f32(
        &self,
        x: &[f32],
        weight: &[f32],
        eps: f32,
        hidden: usize,
        ctx: &mut ExecutionContext<'_>,
    ) -> CoreResult<Vec<f32>> {
        self.inner.rmsnorm_f32(x, weight, eps, hidden, ctx)
    }
}
