//! CUDA quantization capability provider, strict SM70..SM121 architecture gating, dual NVFP4
//! format separation (`ggml.nvfp4.g64_ue4m3_v1` vs `tv.nvfp4.g16_e4m3_global_v1`), Hopper TMA
//! `16B`/`128B` swizzle alignment guard, and `CUevent` buffer lease tracking (`Q29`, `Q51`, `Q75`).

use std::collections::{BTreeMap, BTreeSet};

use tensvode_core_error::{CoreError, CoreResult, QuantErrorCode};
use tensvode_core_types::DeviceId;
use tensvode_cuda_device::{CUDA_ERROR_NOT_READY, CUDA_SUCCESS, CudaDeviceProfile, SmVersion};
use tensvode_quant_codec::Ih4Rate;

use crate::cuda_ds_quant_src::{
    CUDA_DS_IH4_SWAR_GEMV_SOURCE, CUDA_DS_PAIR_GEMV_SOURCE, CUDA_GGML_NVFP4_G64_GEMV_SOURCE,
    CUDA_IQ2_S_GEMV_SOURCE, CUDA_MXFP4_UE8M0_GEMV_SOURCE, CUDA_SM70_W4A16_DP4A_SOURCE,
    CUDA_SM80_BF16_TC_SOURCE, verify_cuda_ih4_zero_shared_lut, verify_cuda_nvrtc_header_free,
    verify_cuda_pair_u16_index, verify_cuda_sm70_source_purity,
};

/// Canonical format identifier for GGML type-40 NVFP4 (`G=64`, `36 B`, `UE4M3 * 0.5`).
pub const FORMAT_GGML_NVFP4_G64: &str = "ggml.nvfp4.g64_ue4m3_v1";

/// Canonical format identifier for Blackwell `tcgen05` NVFP4 (`G=16`, `E4M3FN` + `FP32` global).
pub const FORMAT_TV_NVFP4_G16_BLACKWELL: &str = "tv.nvfp4.g16_e4m3_global_v1";

/// Minimum Hopper TMA global-memory address alignment (`16 B`).
pub const HOPPER_TMA_MIN_ALIGN_BYTES: usize = 16;

/// Hopper TMA 128B swizzle alignment requirement (`128 B`).
pub const HOPPER_TMA_SWIZZLE_128B: usize = 128;

/// Strict wire-format identity separating GGML `G=64` NVFP4 from Blackwell `tcgen05` `G=16` NVFP4 (`D05` / `Q51`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Nvfp4WireFormat {
    /// GGML type-40 `ggml.nvfp4.g64_ue4m3_v1` (`G=64`, `36 B` = 4 `UE4M3*0.5` + 32B nibbles).
    GgmlG64Ue4m3V1,
    /// Blackwell `tcgen05` `tv.nvfp4.g16_e4m3_global_v1` (`G=16`, `E4M3FN` + `FP32` global scale).
    TvBlackwellG16E4m3GlobalV1,
}

impl Nvfp4WireFormat {
    #[must_use]
    pub const fn format_id(self) -> &'static str {
        match self {
            Self::GgmlG64Ue4m3V1 => FORMAT_GGML_NVFP4_G64,
            Self::TvBlackwellG16E4m3GlobalV1 => FORMAT_TV_NVFP4_G16_BLACKWELL,
        }
    }

    #[must_use]
    pub const fn group_size(self) -> u32 {
        match self {
            Self::GgmlG64Ue4m3V1 => 64,
            Self::TvBlackwellG16E4m3GlobalV1 => 16,
        }
    }

    /// Parses a wire format ID string strictly without guessing between `G=64` and `G=16`.
    pub fn parse_format_id(format_id: &str) -> CoreResult<Self> {
        match format_id {
            FORMAT_GGML_NVFP4_G64 => Ok(Self::GgmlG64Ue4m3V1),
            FORMAT_TV_NVFP4_G16_BLACKWELL => Ok(Self::TvBlackwellG16E4m3GlobalV1),
            _ => Err(CoreError::quant(
                QuantErrorCode::UnknownFormat,
                "Nvfp4WireFormat::parse_format_id",
                format!("unknown NVFP4 format_id `{format_id}`"),
            )),
        }
    }
}

/// Requested execution target for an NVFP4 dispatch (`Q51` / D05).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Nvfp4ExecutionTarget {
    /// Native Blackwell `tcgen05` block-scaled MMA (`SM100/SM103/SM120/SM121`, `G=16` ONLY).
    Tcgen05Native,
    /// Software-unpack FP16/FP32 register path (valid on SM70+ for `G=64` or fallback).
    SoftwareUnpackFp16,
}

/// Enforces strict D05 / Q51 Blackwell NVFP4 format and SM capability separation.
///
/// - Rejects `Tcgen05Native` on any GPU with `SM < 100` with [`QuantErrorCode::KernelUnsupported`] (exit 60).
/// - Rejects mixing `ggml.nvfp4.g64_ue4m3_v1` (`G=64`) into `Tcgen05Native` (even on SM100/SM120)
///   with [`QuantErrorCode::DomainMismatch`] (exit 54).
/// - Rejects `group_size != wire_format.group_size()` with [`QuantErrorCode::DomainMismatch`] (exit 54).
pub fn validate_nvfp4_dispatch_format(
    profile: &CudaDeviceProfile,
    wire_format: Nvfp4WireFormat,
    declared_group_size: u32,
    target: Nvfp4ExecutionTarget,
) -> CoreResult<&'static str> {
    if declared_group_size != wire_format.group_size() {
        return Err(CoreError::quant(
            QuantErrorCode::DomainMismatch,
            "validate_nvfp4_dispatch_format",
            format!(
                "NVFP4 format `{}` requires group_size={}, got {declared_group_size}",
                wire_format.format_id(),
                wire_format.group_size()
            ),
        ));
    }
    match target {
        Nvfp4ExecutionTarget::Tcgen05Native => {
            if profile.sm < SmVersion::BLACKWELL_SM100 || !profile.has_native_nvfp4 {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "validate_nvfp4_dispatch_format",
                    format!(
                        "Blackwell tcgen05 NVFP4 requires SM100+ (got {})",
                        profile.sm.sm_arch_tag()
                    ),
                ));
            }
            if wire_format != Nvfp4WireFormat::TvBlackwellG16E4m3GlobalV1 {
                return Err(CoreError::quant(
                    QuantErrorCode::DomainMismatch,
                    "validate_nvfp4_dispatch_format",
                    format!(
                        "refusing to route GGML G=64 format `{}` into Blackwell tcgen05 (requires `{}` G=16 E4M3 + FP32)",
                        wire_format.format_id(),
                        FORMAT_TV_NVFP4_G16_BLACKWELL
                    ),
                ));
            }
            Ok("tv_cuda_sm100_gemm_nvfp4_tc")
        }
        Nvfp4ExecutionTarget::SoftwareUnpackFp16 => {
            if profile.sm < SmVersion::VOLTA_SM70 {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "validate_nvfp4_dispatch_format",
                    format!(
                        "CUDA NVFP4 software unpack requires SM70+ (got {})",
                        profile.sm.sm_arch_tag()
                    ),
                ));
            }
            match wire_format {
                // Dedicated G=64 GGML type-40 kernel (36B = 4 UE4M3*0.5 + 32B split-half nibbles),
                // NEVER routed into the Blackwell G=16 fallback kernel (A4-C2).
                Nvfp4WireFormat::GgmlG64Ue4m3V1 => {
                    verify_cuda_nvrtc_header_free(CUDA_GGML_NVFP4_G64_GEMV_SOURCE)?;
                    Ok("tv_cuda_ggml_nvfp4_g64_gemv")
                }
                Nvfp4WireFormat::TvBlackwellG16E4m3GlobalV1 => {
                    Ok("tv_cuda_sm100_gemm_nvfp4_fallback")
                }
            }
        }
    }
}

/// Execution tier for CUDA 2D `OutPair` (`b <= 6 => Fused`, `b >= 7 => DeviceTile`, `Q75`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CudaPairExecutionTier {
    Fused,
    DeviceTile,
}

/// Classifies CUDA `OutPair` bit width `b in 1..=9` and enforces 16-bit `uint16_t` index width.
pub fn classify_cuda_pair_tier(
    bits_per_pair: u8,
    index_bit_width: u8,
) -> CoreResult<CudaPairExecutionTier> {
    if !(1..=9).contains(&bits_per_pair) {
        return Err(CoreError::quant(
            QuantErrorCode::CodebookInvalid,
            "classify_cuda_pair_tier",
            format!("CUDA OutPair bits_per_pair must be in 1..=9, got {bits_per_pair}"),
        ));
    }
    if index_bit_width < 16 {
        return Err(CoreError::quant(
            QuantErrorCode::CodebookInvalid,
            "classify_cuda_pair_tier",
            format!(
                "CUDA OutPair b={bits_per_pair} requires 16-bit uint16_t index (got {index_bit_width}-bit)"
            ),
        ));
    }
    if bits_per_pair <= 6 {
        Ok(CudaPairExecutionTier::Fused)
    } else {
        Ok(CudaPairExecutionTier::DeviceTile)
    }
}

/// Validates Hopper SM90+ TMA `16 B` base alignment and `128 B` swizzle alignment (`Q29`).
pub fn validate_hopper_tma_alignment(
    profile: &CudaDeviceProfile,
    base_addr: usize,
    swizzle_bytes: usize,
) -> CoreResult<()> {
    if profile.sm < SmVersion::HOPPER_SM90 || !profile.has_tma_wgmma {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "validate_hopper_tma_alignment",
            format!(
                "Hopper WGMMA/TMA requires SM90+ (got {})",
                profile.sm.sm_arch_tag()
            ),
        ));
    }
    if !matches!(swizzle_bytes, 16 | 32 | 64 | 128) {
        return Err(CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "validate_hopper_tma_alignment",
            format!("invalid Hopper TMA swizzle_bytes {swizzle_bytes}; expected 16/32/64/128"),
        ));
    }
    if !base_addr.is_multiple_of(HOPPER_TMA_MIN_ALIGN_BYTES) {
        return Err(CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "validate_hopper_tma_alignment",
            format!("Hopper TMA base_addr 0x{base_addr:x} not 16B-aligned"),
        ));
    }
    if swizzle_bytes == HOPPER_TMA_SWIZZLE_128B
        && !base_addr.is_multiple_of(HOPPER_TMA_SWIZZLE_128B)
    {
        return Err(CoreError::quant(
            QuantErrorCode::IoAlignmentOrShortRead,
            "validate_hopper_tma_alignment",
            format!("Hopper TMA 128B swizzle requires 128B-aligned base_addr, got 0x{base_addr:x}"),
        ));
    }
    Ok(())
}

/// Quantized CUDA dispatch request gated strictly against SM70..SM121 capabilities (`Q29`, `Q51`, `Q75`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CudaQuantDispatchRequest {
    Fp16Unpack,
    VoltaDp4aW4,
    Ih4Swar {
        bits_per_4: u8,
    },
    OutPair {
        bits_per_pair: u8,
        index_bit_width: u8,
    },
    Mxfp4Ue8m0SoftwareFp16 {
        dynamic_fp8_act_quant: bool,
    },
    Iq2S,
    AmpereMarlin4Bit,
    NativeBf16,
    NativeFp8,
    HopperWgmmaTma {
        base_addr: usize,
        swizzle_bytes: usize,
    },
    Nvfp4 {
        wire_format: Nvfp4WireFormat,
        group_size: u32,
        target: Nvfp4ExecutionTarget,
    },
}

/// Verified CUDA quantized kernel selection produced by [`select_cuda_quant_dispatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaQuantDispatchDecision {
    pub sm: SmVersion,
    pub kernel_symbol: &'static str,
    pub min_sm: SmVersion,
    pub uses_software_fp16_unpack: bool,
    pub pair_tier: Option<CudaPairExecutionTier>,
}

impl CudaQuantDispatchDecision {
    /// Honestly reports whether `kernel_symbol` emits hardware `cp.async.bulk.tensor` TMA
    /// instructions (`false`: current SM90 WGMMA FP8 kernel stages tiles via 128B-aligned shared
    /// memory without `CUtensorMap` bulk-tensor TMA descriptors, `A4-H5`).
    #[must_use]
    pub const fn uses_hardware_tma_bulk_tensor(self) -> bool {
        false
    }
}

/// Strict SM capability guard routing quantized workloads across SM70, SM80, SM89, SM90, and SM100/SM120.
///
/// - **SM70 Volta**: allows `Fp16Unpack`, `VoltaDp4aW4`, `Ih4Swar`, `OutPair`, `Iq2S`,
///   `Mxfp4Ue8m0SoftwareFp16`, and `Nvfp4` software-unpack -> FP16; strictly REFUSES native `BF16`,
///   `Marlin4Bit`, `FP8`, `HopperWgmmaTma`, and `NVFP4 tcgen05` (`KernelUnsupported`, exit 60).
/// - **SM80 Ampere**: adds `AmpereMarlin4Bit` and `NativeBf16`.
/// - **SM89 Ada**: adds `NativeFp8`.
/// - **SM90 Hopper**: adds `HopperWgmmaTma` with `16B` / `128B` swizzle alignment guard.
/// - **SM100/SM120 Blackwell**: adds `tcgen05` strictly for `tv.nvfp4.g16_e4m3_global_v1` (`G=16`),
///   rejecting `ggml.nvfp4.g64_ue4m3_v1` (`G=64`) on `tcgen05` with `DomainMismatch` (exit 54).
pub fn select_cuda_quant_dispatch(
    profile: &CudaDeviceProfile,
    req: CudaQuantDispatchRequest,
) -> CoreResult<CudaQuantDispatchDecision> {
    if profile.sm < SmVersion::VOLTA_SM70 {
        return Err(CoreError::quant(
            QuantErrorCode::KernelUnsupported,
            "select_cuda_quant_dispatch",
            format!(
                "Tensvode CUDA quant provider requires SM70+ Volta or newer (got {})",
                profile.sm.sm_arch_tag()
            ),
        ));
    }

    match req {
        CudaQuantDispatchRequest::Fp16Unpack | CudaQuantDispatchRequest::VoltaDp4aW4 => {
            verify_cuda_sm70_source_purity(CUDA_SM70_W4A16_DP4A_SOURCE)?;
            Ok(CudaQuantDispatchDecision {
                sm: profile.sm,
                kernel_symbol: "tv_cuda_sm70_w4a16_dp4a",
                min_sm: SmVersion::VOLTA_SM70,
                uses_software_fp16_unpack: matches!(req, CudaQuantDispatchRequest::Fp16Unpack),
                pair_tier: None,
            })
        }
        CudaQuantDispatchRequest::Ih4Swar { bits_per_4 } => {
            let _ = Ih4Rate::from_bits_per_4(bits_per_4)?;
            verify_cuda_ih4_zero_shared_lut(CUDA_DS_IH4_SWAR_GEMV_SOURCE)?;
            Ok(CudaQuantDispatchDecision {
                sm: profile.sm,
                kernel_symbol: "tv_cuda_ds_ih4_swar_gemv",
                min_sm: SmVersion::VOLTA_SM70,
                uses_software_fp16_unpack: false,
                pair_tier: None,
            })
        }
        CudaQuantDispatchRequest::OutPair {
            bits_per_pair,
            index_bit_width,
        } => {
            let tier = classify_cuda_pair_tier(bits_per_pair, index_bit_width)?;
            verify_cuda_pair_u16_index(CUDA_DS_PAIR_GEMV_SOURCE)?;
            Ok(CudaQuantDispatchDecision {
                sm: profile.sm,
                kernel_symbol: "tv_cuda_ds_pair_gemv",
                min_sm: SmVersion::VOLTA_SM70,
                uses_software_fp16_unpack: false,
                pair_tier: Some(tier),
            })
        }
        CudaQuantDispatchRequest::Mxfp4Ue8m0SoftwareFp16 {
            dynamic_fp8_act_quant: _,
        } => {
            verify_cuda_nvrtc_header_free(CUDA_MXFP4_UE8M0_GEMV_SOURCE)?;
            Ok(CudaQuantDispatchDecision {
                sm: profile.sm,
                kernel_symbol: "tv_cuda_mxfp4_ue8m0_gemv",
                min_sm: SmVersion::VOLTA_SM70,
                uses_software_fp16_unpack: true,
                pair_tier: None,
            })
        }
        CudaQuantDispatchRequest::Iq2S => {
            verify_cuda_nvrtc_header_free(CUDA_IQ2_S_GEMV_SOURCE)?;
            Ok(CudaQuantDispatchDecision {
                sm: profile.sm,
                kernel_symbol: "tv_cuda_iq2_s_gemv",
                min_sm: SmVersion::VOLTA_SM70,
                uses_software_fp16_unpack: false,
                pair_tier: None,
            })
        }
        CudaQuantDispatchRequest::AmpereMarlin4Bit => {
            if profile.sm < SmVersion::AMPERE_SM80 || !profile.has_cp_async {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "select_cuda_quant_dispatch",
                    format!(
                        "Ampere Marlin 4-bit MMA requires SM80+ (got {})",
                        profile.sm.sm_arch_tag()
                    ),
                ));
            }
            Ok(CudaQuantDispatchDecision {
                sm: profile.sm,
                kernel_symbol: "tv_marlin_q4k_gemv_f32",
                min_sm: SmVersion::AMPERE_SM80,
                uses_software_fp16_unpack: false,
                pair_tier: None,
            })
        }
        CudaQuantDispatchRequest::NativeBf16 => {
            if profile.sm < SmVersion::AMPERE_SM80 || !profile.has_native_bf16 {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "select_cuda_quant_dispatch",
                    format!(
                        "native BF16 requires Ampere SM80+ (refused on {})",
                        profile.sm.sm_arch_tag()
                    ),
                ));
            }
            verify_cuda_nvrtc_header_free(CUDA_SM80_BF16_TC_SOURCE)?;
            Ok(CudaQuantDispatchDecision {
                sm: profile.sm,
                kernel_symbol: "tv_cuda_gemm_bf16_tc",
                min_sm: SmVersion::AMPERE_SM80,
                uses_software_fp16_unpack: false,
                pair_tier: None,
            })
        }
        CudaQuantDispatchRequest::NativeFp8 => {
            if profile.sm < SmVersion::ADA_SM89 || !profile.has_native_fp8 {
                return Err(CoreError::quant(
                    QuantErrorCode::KernelUnsupported,
                    "select_cuda_quant_dispatch",
                    format!(
                        "native FP8 requires Ada SM89+ (refused on {})",
                        profile.sm.sm_arch_tag()
                    ),
                ));
            }
            Ok(CudaQuantDispatchDecision {
                sm: profile.sm,
                kernel_symbol: "tv_cuda_sm90_gemm_fp8_e4m3_tc",
                min_sm: SmVersion::ADA_SM89,
                uses_software_fp16_unpack: false,
                pair_tier: None,
            })
        }
        CudaQuantDispatchRequest::HopperWgmmaTma {
            base_addr,
            swizzle_bytes,
        } => {
            validate_hopper_tma_alignment(profile, base_addr, swizzle_bytes)?;
            Ok(CudaQuantDispatchDecision {
                sm: profile.sm,
                kernel_symbol: "tv_cuda_sm90_gemm_fp8_e4m3_tc",
                min_sm: SmVersion::HOPPER_SM90,
                uses_software_fp16_unpack: false,
                pair_tier: None,
            })
        }
        CudaQuantDispatchRequest::Nvfp4 {
            wire_format,
            group_size,
            target,
        } => {
            let sym = validate_nvfp4_dispatch_format(profile, wire_format, group_size, target)?;
            let min_sm = match target {
                Nvfp4ExecutionTarget::Tcgen05Native => SmVersion::BLACKWELL_SM100,
                Nvfp4ExecutionTarget::SoftwareUnpackFp16 => SmVersion::VOLTA_SM70,
            };
            Ok(CudaQuantDispatchDecision {
                sm: profile.sm,
                kernel_symbol: sym,
                min_sm,
                uses_software_fp16_unpack: target == Nvfp4ExecutionTarget::SoftwareUnpackFp16,
                pair_tier: None,
            })
        }
    }
}

/// Active `CUevent` lease handle pinning a CUDA device buffer until the event completes (`Q29`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CudaEventLeaseHandle {
    pub lease_id: u64,
    pub buffer_id: u64,
    pub cu_event_id: u64,
    pub stream_id: u64,
}

#[derive(Clone, Debug)]
struct CudaEventState {
    stream_id: u64,
    completed: bool,
    pinned_buffers: BTreeSet<u64>,
}

/// Tracks CUDA device buffers pinned by in-flight `CUevent` recordings and strictly refuses
/// premature buffer reclamation with [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64).
#[derive(Clone, Debug, Default)]
pub struct CudaEventLeaseTracker {
    next_lease_id: u64,
    registered_buffers: BTreeMap<u64, usize>,
    events: BTreeMap<u64, CudaEventState>,
    active_leases: BTreeMap<u64, CudaEventLeaseHandle>,
}

impl CudaEventLeaseTracker {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a CUDA device buffer (`buffer_id`, `byte_len`).
    pub fn register_buffer(&mut self, buffer_id: u64, byte_len: usize) -> CoreResult<()> {
        if buffer_id == 0 || byte_len == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::BlockGeometry,
                "CudaEventLeaseTracker::register_buffer",
                "CUDA buffer_id and byte_len must be non-zero",
            ));
        }
        if self.registered_buffers.contains_key(&buffer_id) {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaEventLeaseTracker::register_buffer",
                format!("CUDA buffer_id {buffer_id} already registered"),
            ));
        }
        self.registered_buffers.insert(buffer_id, byte_len);
        Ok(())
    }

    /// Pins `buffer_id` to an in-flight `CUevent` handle recorded on `stream_id`.
    pub fn pin_buffer_until_event(
        &mut self,
        buffer_id: u64,
        cu_event_id: u64,
        stream_id: u64,
    ) -> CoreResult<CudaEventLeaseHandle> {
        if !self.registered_buffers.contains_key(&buffer_id) {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaEventLeaseTracker::pin_buffer_until_event",
                format!("cannot pin unregistered CUDA buffer_id {buffer_id}"),
            ));
        }
        if cu_event_id == 0 {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaEventLeaseTracker::pin_buffer_until_event",
                "CUevent handle must be non-zero",
            ));
        }
        let ev = self
            .events
            .entry(cu_event_id)
            .or_insert_with(|| CudaEventState {
                stream_id,
                completed: false,
                pinned_buffers: BTreeSet::new(),
            });
        if ev.stream_id != stream_id {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaEventLeaseTracker::pin_buffer_until_event",
                format!(
                    "CUevent {cu_event_id} bound to stream {}, cannot rebind to stream {stream_id}",
                    ev.stream_id
                ),
            ));
        }
        ev.completed = false;
        ev.pinned_buffers.insert(buffer_id);
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        let handle = CudaEventLeaseHandle {
            lease_id: self.next_lease_id,
            buffer_id,
            cu_event_id,
            stream_id,
        };
        self.active_leases.insert(handle.lease_id, handle);
        Ok(handle)
    }

    /// Processes a raw `cuEventQuery(cu_event_id)` driver status (`CUDA_SUCCESS` or `CUDA_ERROR_NOT_READY`).
    pub fn poll_event_query(&mut self, cu_event_id: u64, cu_result: i32) -> CoreResult<bool> {
        if !self.events.contains_key(&cu_event_id) {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaEventLeaseTracker::poll_event_query",
                format!("unknown CUevent {cu_event_id}"),
            ));
        }
        if cu_result == CUDA_ERROR_NOT_READY {
            return Ok(false);
        }
        if cu_result == CUDA_SUCCESS {
            let _ = self.mark_event_completed(cu_event_id)?;
            return Ok(true);
        }
        Err(CoreError::DeviceFault {
            device: DeviceId(0),
            reason: "cuEventQuery returned unexpected CUDA driver error code",
        })
    }

    /// Marks `cu_event_id` completed (after `cuEventQuery == CUDA_SUCCESS` or `cuEventSynchronize`)
    /// and retires all active buffer leases waiting on that event.
    pub fn mark_event_completed(&mut self, cu_event_id: u64) -> CoreResult<usize> {
        let Some(ev) = self.events.get_mut(&cu_event_id) else {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaEventLeaseTracker::mark_event_completed",
                format!("unknown CUevent {cu_event_id}"),
            ));
        };
        ev.completed = true;
        ev.pinned_buffers.clear();
        let retired: Vec<u64> = self
            .active_leases
            .iter()
            .filter(|(_, h)| h.cu_event_id == cu_event_id)
            .map(|(&id, _)| id)
            .collect();
        for id in &retired {
            self.active_leases.remove(id);
        }
        Ok(retired.len())
    }

    /// Returns `true` if `buffer_id` is pinned by at least one uncompleted `CUevent`.
    #[must_use]
    pub fn is_buffer_pinned(&self, buffer_id: u64) -> bool {
        self.events
            .values()
            .any(|ev| !ev.completed && ev.pinned_buffers.contains(&buffer_id))
    }

    /// Attempts to reclaim `buffer_id`. Fails with [`QuantErrorCode::SnapshotLeaseConflict`] (exit 64)
    /// whenever any uncompleted `CUevent` still pins `buffer_id`.
    pub fn try_reclaim_buffer(&mut self, buffer_id: u64) -> CoreResult<usize> {
        if let Some((&pending_ev, _)) = self
            .events
            .iter()
            .find(|(_, ev)| !ev.completed && ev.pinned_buffers.contains(&buffer_id))
        {
            return Err(CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaEventLeaseTracker::try_reclaim_buffer",
                format!(
                    "early reclaim refused for CUDA buffer {buffer_id}: CUevent {pending_ev} has not completed"
                ),
            ));
        }
        self.registered_buffers.remove(&buffer_id).ok_or_else(|| {
            CoreError::quant(
                QuantErrorCode::SnapshotLeaseConflict,
                "CudaEventLeaseTracker::try_reclaim_buffer",
                format!("CUDA buffer {buffer_id} not registered"),
            )
        })
    }

    #[must_use]
    pub fn active_lease_count(&self) -> usize {
        self.active_leases.len()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tensvode_quant_codec::{
        decode_blackwell_nvfp4_g16, decode_ds_mxfp4_block, decode_ggml_nvfp4_g64,
        encode_blackwell_nvfp4_g16, encode_ds_mxfp4_block, encode_ih4_swar, ih4_swar_dot_f32,
    };

    fn prof(sm: SmVersion) -> CudaDeviceProfile {
        CudaDeviceProfile::for_architecture(DeviceId(0), sm, 80)
    }

    #[test]
    fn t_q29_pos() {
        let sm70 = prof(SmVersion::VOLTA_SM70);
        let sm80 = prof(SmVersion::AMPERE_SM80);
        let sm89 = prof(SmVersion::ADA_SM89);
        let sm90 = prof(SmVersion::HOPPER_SM90);

        // 1) SM70 Volta allows FP16-unpack, dp4a, IH-4 SWAR, MXFP4 software unpack -> FP16, IQ2_S.
        let d_fp16 =
            select_cuda_quant_dispatch(&sm70, CudaQuantDispatchRequest::Fp16Unpack).unwrap();
        assert_eq!(d_fp16.kernel_symbol, "tv_cuda_sm70_w4a16_dp4a");
        assert!(d_fp16.uses_software_fp16_unpack);
        let d_dp4a =
            select_cuda_quant_dispatch(&sm70, CudaQuantDispatchRequest::VoltaDp4aW4).unwrap();
        assert_eq!(d_dp4a.kernel_symbol, "tv_cuda_sm70_w4a16_dp4a");
        let d_mxfp4 = select_cuda_quant_dispatch(
            &sm70,
            CudaQuantDispatchRequest::Mxfp4Ue8m0SoftwareFp16 {
                dynamic_fp8_act_quant: true,
            },
        )
        .unwrap();
        assert_eq!(d_mxfp4.kernel_symbol, "tv_cuda_mxfp4_ue8m0_gemv");
        assert!(d_mxfp4.uses_software_fp16_unpack);
        let d_iq2s = select_cuda_quant_dispatch(&sm70, CudaQuantDispatchRequest::Iq2S).unwrap();
        assert_eq!(d_iq2s.kernel_symbol, "tv_cuda_iq2_s_gemv");

        // Verify DS V4.1 MXFP4 codec parity (0xD5, 128 -> +6/-6).
        let (mx_p, mx_s) = encode_ds_mxfp4_block(&[6.0, -6.0, 2.0, -1.0], 1, 4).unwrap();
        let mx_d = decode_ds_mxfp4_block(&mx_p, &mx_s, 1, 4).unwrap();
        assert_eq!(mx_d, vec![6.0, -6.0, 2.0, -1.0]);

        // 2) SM80 Ampere adds Marlin 4-bit + native BF16; SM89 Ada adds native FP8.
        let d_marlin =
            select_cuda_quant_dispatch(&sm80, CudaQuantDispatchRequest::AmpereMarlin4Bit).unwrap();
        assert_eq!(d_marlin.kernel_symbol, "tv_marlin_q4k_gemv_f32");
        let d_bf16 =
            select_cuda_quant_dispatch(&sm80, CudaQuantDispatchRequest::NativeBf16).unwrap();
        assert_eq!(d_bf16.kernel_symbol, "tv_cuda_gemm_bf16_tc");
        let d_fp8 = select_cuda_quant_dispatch(&sm89, CudaQuantDispatchRequest::NativeFp8).unwrap();
        assert_eq!(d_fp8.kernel_symbol, "tv_cuda_sm90_gemm_fp8_e4m3_tc");

        // 3) SM90 Hopper adds WGMMA/TMA with 16B / 128B swizzle alignment.
        let d_tma = select_cuda_quant_dispatch(
            &sm90,
            CudaQuantDispatchRequest::HopperWgmmaTma {
                base_addr: 0x1000_0080,
                swizzle_bytes: 128,
            },
        )
        .unwrap();
        assert_eq!(d_tma.min_sm, SmVersion::HOPPER_SM90);

        // 4) CudaEventLeaseTracker enforces CUevent completion before buffer reclaim.
        let mut tracker = CudaEventLeaseTracker::new();
        tracker.register_buffer(1, 65_536).unwrap();
        let _lease = tracker.pin_buffer_until_event(1, 0xE001, 7).unwrap();
        assert!(tracker.is_buffer_pinned(1));
        assert!(
            !tracker
                .poll_event_query(0xE001, CUDA_ERROR_NOT_READY)
                .unwrap()
        );
        assert!(tracker.is_buffer_pinned(1));
        assert!(tracker.poll_event_query(0xE001, CUDA_SUCCESS).unwrap());
        assert!(!tracker.is_buffer_pinned(1));
        assert_eq!(tracker.try_reclaim_buffer(1).unwrap(), 65_536);
    }

    #[test]
    fn t_q29_neg() {
        let sm70 = prof(SmVersion::VOLTA_SM70);
        let sm80 = prof(SmVersion::AMPERE_SM80);
        let sm89 = prof(SmVersion::ADA_SM89);
        let sm90 = prof(SmVersion::HOPPER_SM90);

        // 1) SM70 Volta MUST refuse native BF16, Marlin, native FP8, WGMMA/TMA, and tcgen05 NVFP4 (exit 60).
        for req in [
            CudaQuantDispatchRequest::NativeBf16,
            CudaQuantDispatchRequest::AmpereMarlin4Bit,
            CudaQuantDispatchRequest::NativeFp8,
            CudaQuantDispatchRequest::HopperWgmmaTma {
                base_addr: 0x1000_0080,
                swizzle_bytes: 128,
            },
            CudaQuantDispatchRequest::Nvfp4 {
                wire_format: Nvfp4WireFormat::TvBlackwellG16E4m3GlobalV1,
                group_size: 16,
                target: Nvfp4ExecutionTarget::Tcgen05Native,
            },
        ] {
            let err = select_cuda_quant_dispatch(&sm70, req).unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
            assert_eq!(err.cli_exit_code(), 60);
        }

        // 2) SM80 refuses native FP8; SM89 refuses Hopper TMA (exit 60).
        assert_eq!(
            select_cuda_quant_dispatch(&sm80, CudaQuantDispatchRequest::NativeFp8)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );
        assert_eq!(
            select_cuda_quant_dispatch(
                &sm89,
                CudaQuantDispatchRequest::HopperWgmmaTma {
                    base_addr: 0x1000_0080,
                    swizzle_bytes: 128,
                }
            )
            .unwrap_err()
            .quant_code(),
            Some(QuantErrorCode::KernelUnsupported)
        );

        // 3) SM90 Hopper TMA rejects misaligned 16B / 128B swizzle address (exit 63).
        for (addr, swiz) in [(0x1000_0008, 16), (0x1000_0040, 128), (0x1000_0080, 96)] {
            let err = select_cuda_quant_dispatch(
                &sm90,
                CudaQuantDispatchRequest::HopperWgmmaTma {
                    base_addr: addr,
                    swizzle_bytes: swiz,
                },
            )
            .unwrap_err();
            assert_eq!(
                err.quant_code(),
                Some(QuantErrorCode::IoAlignmentOrShortRead)
            );
            assert_eq!(err.cli_exit_code(), 63);
        }

        // 4) Early CUDA buffer reclaim before CUevent completion -> SnapshotLeaseConflict (exit 64).
        let mut tracker = CudaEventLeaseTracker::new();
        tracker.register_buffer(42, 4096).unwrap();
        let _ = tracker.pin_buffer_until_event(42, 0xE002, 1).unwrap();
        let err = tracker.try_reclaim_buffer(42).unwrap_err();
        assert_eq!(
            err.quant_code(),
            Some(QuantErrorCode::SnapshotLeaseConflict)
        );
        assert_eq!(err.cli_exit_code(), 64);
    }

    #[test]
    fn t_q51_pos() {
        let sm70 = prof(SmVersion::VOLTA_SM70);
        let sm100 = prof(SmVersion::BLACKWELL_SM100);
        let sm120 = prof(SmVersion::BLACKWELL_SM120);

        // 1) Blackwell SM100 & SM120 accept tv.nvfp4.g16_e4m3_global_v1 (G=16) on tcgen05.
        for p in [&sm100, &sm120] {
            let dec = select_cuda_quant_dispatch(
                p,
                CudaQuantDispatchRequest::Nvfp4 {
                    wire_format: Nvfp4WireFormat::TvBlackwellG16E4m3GlobalV1,
                    group_size: 16,
                    target: Nvfp4ExecutionTarget::Tcgen05Native,
                },
            )
            .unwrap();
            assert_eq!(dec.kernel_symbol, "tv_cuda_sm100_gemm_nvfp4_tc");
            assert!(!dec.uses_software_fp16_unpack);
        }

        // 2) GGML ggml.nvfp4.g64_ue4m3_v1 (G=64) routes to dedicated G=64 kernel on SM70 & SM120
        //    (NEVER into the Blackwell G=16 fallback kernel, A4-C2).
        for p in [&sm70, &sm120] {
            let dec = select_cuda_quant_dispatch(
                p,
                CudaQuantDispatchRequest::Nvfp4 {
                    wire_format: Nvfp4WireFormat::GgmlG64Ue4m3V1,
                    group_size: 64,
                    target: Nvfp4ExecutionTarget::SoftwareUnpackFp16,
                },
            )
            .unwrap();
            assert_eq!(dec.kernel_symbol, "tv_cuda_ggml_nvfp4_g64_gemv");
            assert!(dec.uses_software_fp16_unpack);
        }

        // 3) Codec separation parity check: G=16 Blackwell vs G=64 GGML.
        let vals: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.1).collect();
        let bw = encode_blackwell_nvfp4_g16(&vals).unwrap();
        let bw_dec = decode_blackwell_nvfp4_g16(&bw).unwrap();
        assert_eq!(bw_dec.len(), 64);

        let mut ggml_raw = [0_u8; 36];
        ggml_raw[0..4].fill(0x38); // UE4M3 = 1.0 -> scale = 0.5
        ggml_raw[4..36].fill(0x22); // doubled E2M1 = 2 -> val = 1.0
        let ggml_dec = decode_ggml_nvfp4_g64(&ggml_raw, 64).unwrap();
        assert_eq!(ggml_dec.len(), 64);
        assert!((ggml_dec[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn t_q51_neg() {
        let sm70 = prof(SmVersion::VOLTA_SM70);
        let sm90 = prof(SmVersion::HOPPER_SM90);
        let sm100 = prof(SmVersion::BLACKWELL_SM100);
        let sm120 = prof(SmVersion::BLACKWELL_SM120);

        // 1) Mixing GGML G=64 (ggml.nvfp4.g64_ue4m3_v1) into tcgen05 on SM100/SM120 -> DomainMismatch (54).
        for p in [&sm100, &sm120] {
            let err = select_cuda_quant_dispatch(
                p,
                CudaQuantDispatchRequest::Nvfp4 {
                    wire_format: Nvfp4WireFormat::GgmlG64Ue4m3V1,
                    group_size: 64,
                    target: Nvfp4ExecutionTarget::Tcgen05Native,
                },
            )
            .unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::DomainMismatch));
            assert_eq!(err.cli_exit_code(), 54);
        }

        // 2) Sending tcgen05 NVFP4 to SM < 100 (SM70 / SM90) -> KernelUnsupported (60).
        for p in [&sm70, &sm90] {
            let err = select_cuda_quant_dispatch(
                p,
                CudaQuantDispatchRequest::Nvfp4 {
                    wire_format: Nvfp4WireFormat::TvBlackwellG16E4m3GlobalV1,
                    group_size: 16,
                    target: Nvfp4ExecutionTarget::Tcgen05Native,
                },
            )
            .unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
            assert_eq!(err.cli_exit_code(), 60);
        }

        // 3) Misstating group_size=64 for G=16 Blackwell format -> DomainMismatch (54).
        let err_g = validate_nvfp4_dispatch_format(
            &sm100,
            Nvfp4WireFormat::TvBlackwellG16E4m3GlobalV1,
            64,
            Nvfp4ExecutionTarget::Tcgen05Native,
        )
        .unwrap_err();
        assert_eq!(err_g.quant_code(), Some(QuantErrorCode::DomainMismatch));
        assert_eq!(err_g.cli_exit_code(), 54);
    }

    #[test]
    fn t_q75_cuda_pos() {
        let sm70 = prof(SmVersion::VOLTA_SM70);

        // 1) All 9 IH-4 rates dispatch cleanly to register-only zero-LUT tv_cuda_ds_ih4_swar_gemv.
        verify_cuda_ih4_zero_shared_lut(CUDA_DS_IH4_SWAR_GEMV_SOURCE).unwrap();
        let weights: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.19).sin() * 0.9).collect();
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.07).cos()).collect();
        for rate in Ih4Rate::ALL {
            let dec = select_cuda_quant_dispatch(
                &sm70,
                CudaQuantDispatchRequest::Ih4Swar {
                    bits_per_4: rate.bits_per_4(),
                },
            )
            .unwrap();
            assert_eq!(dec.kernel_symbol, "tv_cuda_ds_ih4_swar_gemv");
            let enc = encode_ih4_swar(&weights, rate, 32).unwrap();
            let dot = ih4_swar_dot_f32(&enc, &x).unwrap();
            assert!(dot.is_finite());
        }

        // 2) 2D OutPair b=1..=9 with uint16_t index (b<=6 Fused, b>=7 DeviceTile).
        verify_cuda_pair_u16_index(CUDA_DS_PAIR_GEMV_SOURCE).unwrap();
        for b in 1..=9_u8 {
            let dec = select_cuda_quant_dispatch(
                &sm70,
                CudaQuantDispatchRequest::OutPair {
                    bits_per_pair: b,
                    index_bit_width: 16,
                },
            )
            .unwrap();
            assert_eq!(dec.kernel_symbol, "tv_cuda_ds_pair_gemv");
            let expected_tier = if b <= 6 {
                CudaPairExecutionTier::Fused
            } else {
                CudaPairExecutionTier::DeviceTile
            };
            assert_eq!(dec.pair_tier, Some(expected_tier));
        }
    }

    #[test]
    fn t_q75_cuda_neg() {
        let sm70 = prof(SmVersion::VOLTA_SM70);

        // 1) Invalid IH-4 rate -> UnknownFormat (50).
        let err_ih4 =
            select_cuda_quant_dispatch(&sm70, CudaQuantDispatchRequest::Ih4Swar { bits_per_4: 7 })
                .unwrap_err();
        assert_eq!(err_ih4.quant_code(), Some(QuantErrorCode::UnknownFormat));
        assert_eq!(err_ih4.cli_exit_code(), 50);

        // 2) OutPair b=9 truncated to 8-bit index or b=10 -> CodebookInvalid (57).
        let err_trunc = select_cuda_quant_dispatch(
            &sm70,
            CudaQuantDispatchRequest::OutPair {
                bits_per_pair: 9,
                index_bit_width: 8,
            },
        )
        .unwrap_err();
        assert_eq!(
            err_trunc.quant_code(),
            Some(QuantErrorCode::CodebookInvalid)
        );
        assert_eq!(err_trunc.cli_exit_code(), 57);

        let err_b10 = select_cuda_quant_dispatch(
            &sm70,
            CudaQuantDispatchRequest::OutPair {
                bits_per_pair: 10,
                index_bit_width: 16,
            },
        )
        .unwrap_err();
        assert_eq!(err_b10.quant_code(), Some(QuantErrorCode::CodebookInvalid));

        // 3) Static SM70 purity guard refuses BF16/FP8/NVFP4 tokens on SM70 (exit 60).
        for polluted in [
            "extern \"C\" __global__ void k() { __nv_bfloat16 x; }",
            "extern \"C\" __global__ void k() { float fp8_e4m3 = 0.0f; }",
            "extern \"C\" __global__ void k() { /* tcgen05.mma */ }",
        ] {
            let err = verify_cuda_sm70_source_purity(polluted).unwrap_err();
            assert_eq!(err.quant_code(), Some(QuantErrorCode::KernelUnsupported));
            assert_eq!(err.cli_exit_code(), 60);
        }

        // 4) Static IH-4 guard refuses __shared__ LUT memory (DomainMismatch 54).
        let bad_ih4 =
            "extern \"C\" __global__ void tv_cuda_ds_ih4_swar_gemv() { __shared__ float lut[64]; }";
        assert_eq!(
            verify_cuda_ih4_zero_shared_lut(bad_ih4)
                .unwrap_err()
                .quant_code(),
            Some(QuantErrorCode::DomainMismatch)
        );
    }
}
