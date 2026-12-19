//! `tensvode-cuda-device` -- NVIDIA Compute Capability topology strictly distinguishing Volta V100
//! (`SM70` legacy CUDA 12.9 track: FP16 HMMA, NO `cp.async`, NO native BF16) from Ampere/Ada/Hopper (`SM80+`),
//! P2P interconnect matrix, and zero-SDK runtime driver probe.

pub mod build_identity;
pub mod cublas_ffi;
pub mod cublaslt_ffi;
pub mod driver_ffi;
pub mod nvrtc;
pub mod timing;

pub use build_identity::{
    CudaBuildCacheIdentity, atomic_install_cached_module, digest_bytes_hex,
    load_verified_cached_module,
};
pub use cublas_ffi::DynamicCublas;
pub use cublaslt_ffi::{
    CUBLASLT_FP8_ALIGNMENT, DynamicCublasLt, Fp8GemmPlan, Fp8MatmulOutputDtype,
};
pub use driver_ffi::{
    CUDA_ERROR_NOT_READY, CUDA_SUCCESS, DynamicCudaDriver, probe_cudarc_dynamic_init,
};
pub use nvrtc::{
    CompiledPtxModule, DynamicNvrtc, compile_cuda_source_to_ptx, nvrtc_arch_fallback_ladder,
};
pub use timing::{
    CudaHardwareClockReport, CudaRankTimingRecord, CudaTimingStatus, aggregate_cuda_clock_report,
    blocked_no_gpu_report,
};

use std::path::Path;
use tensvode_backend_device::{BackendKind, DeviceDescriptor};
use tensvode_core_dtype::DType;
use tensvode_core_types::{ByteSize, DeviceId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SmVersion {
    pub major: u8,
    pub minor: u8,
}

impl SmVersion {
    pub const VOLTA_SM70: Self = Self { major: 7, minor: 0 };
    pub const TURING_SM75: Self = Self { major: 7, minor: 5 };
    pub const AMPERE_SM80: Self = Self { major: 8, minor: 0 };
    pub const AMPERE_SM86: Self = Self { major: 8, minor: 6 };
    pub const AMPERE_SM87: Self = Self { major: 8, minor: 7 };
    pub const ADA_SM89: Self = Self { major: 8, minor: 9 };
    pub const HOPPER_SM90: Self = Self { major: 9, minor: 0 };
    pub const BLACKWELL_SM100: Self = Self {
        major: 10,
        minor: 0,
    };
    pub const BLACKWELL_SM103: Self = Self {
        major: 10,
        minor: 3,
    };
    pub const BLACKWELL_SM120: Self = Self {
        major: 12,
        minor: 0,
    };
    pub const BLACKWELL_SM121: Self = Self {
        major: 12,
        minor: 1,
    };

    #[must_use]
    pub const fn sm_code(self) -> u32 {
        (self.major as u32) * 10 + (self.minor as u32)
    }

    #[must_use]
    pub fn compute_arch_flag(self) -> String {
        format!("compute_{}{}", self.major, self.minor)
    }

    #[must_use]
    pub fn sm_arch_tag(self) -> String {
        format!("sm_{}{}", self.major, self.minor)
    }
}

/// Explicit CI & toolchain track separation between Volta SM70, Turing SM75, SM80+, and Blackwell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CudaGenerationTrack {
    VoltaSm70PinnedCuda12_9,
    TuringSm75Int8TensorCore,
    ModernSm80PlusAsyncMma,
    BlackwellSm100PlusNvfp4,
}

/// Multi-GPU peer-to-peer link capability between two `DeviceId`s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CudaP2pLinkKind {
    SelfLoopback,
    NvLinkHighBandwidth,
    PciePeerDirect,
    HostPinnedBounceRequired,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaP2pTopology {
    pub num_devices: usize,
    pub links: Vec<CudaP2pLinkKind>,
}

impl CudaP2pTopology {
    #[must_use]
    pub fn uniform_nvlink(num_devices: usize) -> Self {
        let n = num_devices.max(1);
        let mut links = Vec::with_capacity(n * n);
        for r in 0..n {
            for c in 0..n {
                links.push(if r == c {
                    CudaP2pLinkKind::SelfLoopback
                } else {
                    CudaP2pLinkKind::NvLinkHighBandwidth
                });
            }
        }
        Self {
            num_devices: n,
            links,
        }
    }

    #[must_use]
    pub fn link_between(&self, src: usize, dst: usize) -> CudaP2pLinkKind {
        if src >= self.num_devices || dst >= self.num_devices {
            return CudaP2pLinkKind::HostPinnedBounceRequired;
        }
        self.links[src * self.num_devices + dst]
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDriverProbeStatus {
    pub driver_library_found: bool,
    pub device_node_present: bool,
    pub probed_path: &'static str,
}

/// Zero-SDK runtime filesystem check for `libcuda.so.1` + `/dev/nvidiactl` on Linux hosts.
#[must_use]
pub fn probe_host_cuda_driver() -> CudaDriverProbeStatus {
    let candidates = [
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
        "/usr/local/cuda/lib64/stubs/libcuda.so",
    ];
    let mut found_path = "none";
    let mut lib_found = false;
    for &p in &candidates {
        if Path::new(p).exists() {
            lib_found = true;
            found_path = p;
            break;
        }
    }
    let dev_present = Path::new("/dev/nvidiactl").exists();
    CudaDriverProbeStatus {
        driver_library_found: lib_found,
        device_node_present: dev_present,
        probed_path: found_path,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceProfile {
    pub descriptor: DeviceDescriptor,
    pub sm: SmVersion,
    pub track: CudaGenerationTrack,
    pub max_shared_mem_per_block_optin: usize,
    pub max_registers_per_block: u32,
    pub has_tensor_cores_fp16: bool,
    pub has_native_bf16: bool,
    pub has_native_fp8: bool,
    pub has_native_nvfp4: bool,
    pub has_cp_async: bool,
    pub has_tma_wgmma: bool,
}

impl CudaDeviceProfile {
    #[must_use]
    pub fn for_architecture(device_id: DeviceId, sm: SmVersion, vram_gib: usize) -> Self {
        let is_sm80_plus = sm.major >= 8;
        let is_sm89_plus = sm.major > 8 || (sm.major == 8 && sm.minor >= 9);
        let is_sm90_plus = sm.major >= 9;
        let is_sm100_plus = sm.major >= 10;
        let mut dtypes = vec![DType::FP32, DType::FP16, DType::INT8, DType::INT32];
        if is_sm80_plus {
            dtypes.push(DType::BF16);
        }
        if is_sm89_plus {
            dtypes.push(DType::FP8E4M3);
            dtypes.push(DType::FP8E5M2);
        }
        let arch_tag = sm.sm_arch_tag();
        let (name, max_smem) = match (sm.major, sm.minor) {
            (7, 0) => ("NVIDIA Tesla V100 (Volta SM70)", 96 * 1024),
            (7, 5) => ("NVIDIA T4 (Turing SM75)", 64 * 1024),
            (8, 0) => ("NVIDIA A100 (Ampere SM80)", 163 * 1024),
            (8, 6) => (
                "NVIDIA A40 / A10 / RTX 3090 / 3060 (Ampere SM86)",
                99 * 1024,
            ),
            (8, 7) => ("NVIDIA Jetson Orin (Ampere SM87)", 163 * 1024),
            (8, 9) => (
                "NVIDIA L40S / L4 / RTX 4090 / 6000 Ada (Ada SM89)",
                99 * 1024,
            ),
            (9, 0) => ("NVIDIA H100 / H200 (Hopper SM90)", 227 * 1024),
            (10, 0) => ("NVIDIA B200 / B100 (Blackwell SM100)", 227 * 1024),
            (10, 3) => ("NVIDIA B300 (Blackwell Ultra SM103)", 227 * 1024),
            (12, 0) => (
                "NVIDIA RTX 5090 / 5080 / 5070 Ti / PRO 6000 Blackwell (Blackwell SM120)",
                227 * 1024,
            ),
            (12, 1) => ("NVIDIA DGX Spark GB10 (Blackwell SM121)", 227 * 1024),
            _ => ("NVIDIA CUDA GPU", 48 * 1024),
        };
        let track = if sm == SmVersion::VOLTA_SM70 {
            CudaGenerationTrack::VoltaSm70PinnedCuda12_9
        } else if sm.major == 7 {
            CudaGenerationTrack::TuringSm75Int8TensorCore
        } else if is_sm100_plus {
            CudaGenerationTrack::BlackwellSm100PlusNvfp4
        } else {
            CudaGenerationTrack::ModernSm80PlusAsyncMma
        };
        Self {
            descriptor: DeviceDescriptor {
                id: device_id,
                generation: 1,
                kind: BackendKind::Cuda,
                name: name.to_string(),
                arch_tag,
                unified_memory: false,
                total_memory: ByteSize(vram_gib * 1024 * 1024 * 1024),
                warp_or_simd_width: 32,
                supported_dtypes: dtypes,
            },
            sm,
            track,
            max_shared_mem_per_block_optin: max_smem,
            max_registers_per_block: 65_536,
            has_tensor_cores_fp16: sm.major >= 7,
            has_native_bf16: is_sm80_plus,
            has_native_fp8: is_sm89_plus,
            has_native_nvfp4: is_sm100_plus,
            has_cp_async: is_sm80_plus,
            has_tma_wgmma: is_sm90_plus,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volta_v100_sm70_disables_cp_async_and_bf16_while_ampere_and_hopper_enable_modern_tracks() {
        let v100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::VOLTA_SM70, 32);
        assert_eq!(v100.track, CudaGenerationTrack::VoltaSm70PinnedCuda12_9);
        assert!(v100.has_tensor_cores_fp16);
        assert!(!v100.has_cp_async);
        assert!(!v100.has_native_bf16);
        assert!(!v100.descriptor.supports_dtype(DType::BF16));

        let a100 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::AMPERE_SM80, 80);
        assert!(a100.has_cp_async);
        assert!(a100.has_native_bf16);
        assert!(!a100.has_native_fp8);

        let h100 = CudaDeviceProfile::for_architecture(DeviceId(1), SmVersion::HOPPER_SM90, 80);
        assert!(h100.has_tma_wgmma);
        assert!(h100.has_native_fp8);

        let topo = CudaP2pTopology::uniform_nvlink(4);
        assert_eq!(topo.link_between(0, 0), CudaP2pLinkKind::SelfLoopback);
        assert_eq!(
            topo.link_between(0, 3),
            CudaP2pLinkKind::NvLinkHighBandwidth
        );
    }

    #[test]
    fn expanded_sm86_sm87_sm89_sm103_sm121_profiles_and_capability_flags() {
        assert_eq!(SmVersion::AMPERE_SM86.sm_code(), 86);
        assert_eq!(SmVersion::AMPERE_SM87.sm_code(), 87);
        assert_eq!(SmVersion::ADA_SM89.sm_code(), 89);
        assert_eq!(SmVersion::HOPPER_SM90.sm_code(), 90);
        assert_eq!(SmVersion::BLACKWELL_SM100.sm_code(), 100);
        assert_eq!(SmVersion::BLACKWELL_SM103.sm_code(), 103);
        assert_eq!(SmVersion::BLACKWELL_SM120.sm_code(), 120);
        assert_eq!(SmVersion::BLACKWELL_SM121.sm_code(), 121);

        let sm86 = CudaDeviceProfile::for_architecture(DeviceId(0), SmVersion::AMPERE_SM86, 48);
        assert_eq!(sm86.track, CudaGenerationTrack::ModernSm80PlusAsyncMma);
        assert_eq!(sm86.max_shared_mem_per_block_optin, 99 * 1024);
        assert!(sm86.has_native_bf16);
        assert!(sm86.has_cp_async);
        assert!(!sm86.has_native_fp8);
        assert!(!sm86.has_tma_wgmma);
        assert!(!sm86.has_native_nvfp4);
        assert!(sm86.descriptor.name.contains("A40"));

        let sm87 = CudaDeviceProfile::for_architecture(DeviceId(1), SmVersion::AMPERE_SM87, 64);
        assert_eq!(sm87.track, CudaGenerationTrack::ModernSm80PlusAsyncMma);
        assert_eq!(sm87.max_shared_mem_per_block_optin, 163 * 1024);
        assert!(sm87.has_native_bf16);
        assert!(sm87.has_cp_async);
        assert!(!sm87.has_native_fp8);
        assert!(!sm87.has_tma_wgmma);
        assert!(!sm87.has_native_nvfp4);
        assert!(sm87.descriptor.name.contains("Orin"));

        let sm89 = CudaDeviceProfile::for_architecture(DeviceId(2), SmVersion::ADA_SM89, 48);
        assert_eq!(sm89.track, CudaGenerationTrack::ModernSm80PlusAsyncMma);
        assert_eq!(sm89.max_shared_mem_per_block_optin, 99 * 1024);
        assert!(sm89.has_native_fp8);
        assert!(!sm89.has_tma_wgmma);
        assert!(!sm89.has_native_nvfp4);
        assert!(sm89.descriptor.name.contains("L40S"));

        let sm103 =
            CudaDeviceProfile::for_architecture(DeviceId(3), SmVersion::BLACKWELL_SM103, 288);
        assert_eq!(sm103.track, CudaGenerationTrack::BlackwellSm100PlusNvfp4);
        assert_eq!(sm103.max_shared_mem_per_block_optin, 227 * 1024);
        assert!(sm103.has_native_fp8);
        assert!(sm103.has_tma_wgmma);
        assert!(sm103.has_native_nvfp4);
        assert_eq!(sm103.sm.sm_arch_tag(), "sm_103");
        assert!(sm103.descriptor.name.contains("B300"));

        let sm121 =
            CudaDeviceProfile::for_architecture(DeviceId(4), SmVersion::BLACKWELL_SM121, 128);
        assert_eq!(sm121.track, CudaGenerationTrack::BlackwellSm100PlusNvfp4);
        assert_eq!(sm121.max_shared_mem_per_block_optin, 227 * 1024);
        assert!(sm121.has_native_fp8);
        assert!(sm121.has_tma_wgmma);
        assert!(sm121.has_native_nvfp4);
        assert_eq!(sm121.sm.sm_arch_tag(), "sm_121");
        assert!(sm121.descriptor.name.contains("GB10"));
    }
}
